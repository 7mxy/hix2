//! GPU parity tests and roofline microbenchmarks for GGML IQ4_NL & IQ4_XS kernels
//! (`hix2_iq4_quant_a8`, `hix2_iq4_gemv_a8`, `hix2_iq4_gemv_a8_cta_sk4`, `hix2_iq4_gemm_a8`).

const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const arena_mod = @import("../mem/arena.zig");
const gguf = @import("../loader/gguf.zig");
const iq4 = @import("../loader/iq4.zig");

const nowNs = util.common.nowNs;
const xs32 = util.common.xs32;

pub const Iq4Kernels = struct {
    quant_a8: hal.KernelDesc,
    gemv_a8: hal.KernelDesc,
    gemv_a8_cta_sk4: hal.KernelDesc,
    gemm_a8: hal.KernelDesc,
};

pub fn loadIq4Kernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
) !Iq4Kernels {
    const mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "iq4.hsaco");
    return .{
        .quant_a8 = try device.getKernel(mod, "hix2_iq4_quant_a8"),
        .gemv_a8 = try device.getKernel(mod, "hix2_iq4_gemv_a8"),
        .gemv_a8_cta_sk4 = try device.getKernel(mod, "hix2_iq4_gemv_a8_cta_sk4"),
        .gemm_a8 = try device.getKernel(mod, "hix2_iq4_gemm_a8"),
    };
}

fn fillRandF16(dst: []u16, seed: u32) void {
    var rng = seed;
    for (dst) |*v| {
        const u = @as(i32, @intCast(xs32(&rng) % 2001)) - 1000;
        const f: f16 = @floatCast(@as(f32, @floatFromInt(u)) * 0.0025);
        v.* = @bitCast(f);
    }
}

fn buildRandIq4Raw(
    allocator: std.mem.Allocator,
    kind: iq4.Iq4Kind,
    r_total: u32,
    k_cols: u32,
    seed: u32,
) ![]u8 {
    var rng = seed;
    const row_bytes: usize = switch (kind) {
        .iq4_nl => (k_cols / iq4.IQ4_NL_BLOCK_ELEMS) * iq4.IQ4_NL_BLOCK_BYTES,
        .iq4_xs => (k_cols / iq4.IQ4_XS_BLOCK_ELEMS) * iq4.IQ4_XS_BLOCK_BYTES,
    };
    const raw = try allocator.alloc(u8, @as(usize, r_total) * row_bytes);
    errdefer allocator.free(raw);
    const w_f32 = try allocator.alloc(f32, k_cols);
    defer allocator.free(w_f32);

    for (0..r_total) |r| {
        for (w_f32) |*v| {
            const u = @as(i32, @intCast(xs32(&rng) % 2001)) - 1000;
            v.* = @as(f32, @floatFromInt(u)) * 0.002;
        }
        const dst = raw[r * row_bytes ..][0..row_bytes];
        switch (kind) {
            .iq4_nl => try iq4.quantizeRowIq4Nl(w_f32, dst),
            .iq4_xs => try iq4.quantizeRowIq4Xs(w_f32, dst),
        }
    }
    return raw;
}

const ErrStats = struct {
    rel_l2: f64,
    max_abs: f64,
    nan_count: usize,
};

fn computeErrF16(got_bits: []const u16, ref_f32: []const f32) ErrStats {
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var max_abs: f64 = 0.0;
    var nan_count: usize = 0;
    for (got_bits, ref_f32) |gb, rf| {
        const gf: f64 = @floatCast(iq4.f16BitsToF32(gb));
        const r64: f64 = @floatCast(rf);
        if (std.math.isNan(gf)) {
            nan_count += 1;
            continue;
        }
        const d = @abs(gf - r64);
        diff_sq += d * d;
        ref_sq += r64 * r64;
        max_abs = @max(max_abs, d);
    }
    const rel = if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else @sqrt(diff_sq);
    return .{ .rel_l2 = rel, .max_abs = max_abs, .nan_count = nan_count };
}

fn computeErrF32(got_f32: []const f32, ref_f32: []const f32) ErrStats {
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var max_abs: f64 = 0.0;
    var nan_count: usize = 0;
    for (got_f32, ref_f32) |gf32, rf| {
        const gf: f64 = @floatCast(gf32);
        const r64: f64 = @floatCast(rf);
        if (std.math.isNan(gf)) {
            nan_count += 1;
            continue;
        }
        const d = @abs(gf - r64);
        diff_sq += d * d;
        ref_sq += r64 * r64;
        max_abs = @max(max_abs, d);
    }
    const rel = if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else @sqrt(diff_sq);
    return .{ .rel_l2 = rel, .max_abs = max_abs, .nan_count = nan_count };
}

fn readKfdEvictedMs(io: std.Io, allocator: std.mem.Allocator) u64 {
    const pid = linux.getpid();
    var path_buf: [128]u8 = undefined;
    const proc_dir_path = std.fmt.bufPrint(&path_buf, "/sys/class/kfd/kfd/proc/{d}", .{pid}) catch return 0;
    var dir = std.Io.Dir.openDirAbsolute(io, proc_dir_path, .{ .iterate = true }) catch return 0;
    defer dir.close(io);

    var total: u64 = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (std.mem.startsWith(u8, entry.name, "stats_")) {
            var ev_path_buf: [256]u8 = undefined;
            const ev_path = std.fmt.bufPrint(&ev_path_buf, "{s}/{s}/evicted_ms", .{ proc_dir_path, entry.name }) catch continue;
            const data = std.Io.Dir.cwd().readFileAlloc(io, ev_path, allocator, .limited(256)) catch continue;
            defer allocator.free(data);
            const trimmed = std.mem.trim(u8, data, " \t\r\n");
            total += std.fmt.parseInt(u64, trimmed, 10) catch 0;
        }
    }
    return total;
}

fn testQuantA8Case(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Iq4Kernels,
    arena: *arena_mod.VramArena,
    m_tokens: u32,
    k_cols: u32,
    seed: u32,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, seed);

    const n_blk: u32 = k_cols / 32;
    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);
    const i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 256);
    const sc_dev = try arena.alloc(@as(usize, m_tokens) * n_blk * @sizeOf(f32), 256);

    const q_args = abi.Hix2Iq4QuantA8Args{
        .x_f16_va = x_dev.va,
        .x_i8_va = i8_dev.va,
        .x_sc_va = sc_dev.va,
        .m_tokens = m_tokens,
        .k_cols = k_cols,
        .x_stride = k_cols,
        .pad = 0,
    };
    const gx = (n_blk + 15) / 16;
    try device.submitKernel(q, k.quant_a8, .{ gx, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&q_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const got_i8 = try allocator.alloc(i8, @as(usize, m_tokens) * k_cols);
    defer allocator.free(got_i8);
    const got_sc = try allocator.alloc(f32, @as(usize, m_tokens) * n_blk);
    defer allocator.free(got_sc);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_i8), i8_dev);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_sc), sc_dev);

    const ref_i8 = try allocator.alloc(i8, @as(usize, m_tokens) * k_cols);
    defer allocator.free(ref_i8);
    const ref_sc = try allocator.alloc(f32, @as(usize, m_tokens) * n_blk);
    defer allocator.free(ref_sc);
    try iq4.quantizeActPer32Cpu(x_f16, m_tokens, k_cols, ref_i8, ref_sc);

    var max_i8_diff: i32 = 0;
    for (got_i8, ref_i8) |g, r| {
        const d: i32 = @intCast(@abs(@as(i32, g) - @as(i32, r)));
        max_i8_diff = @max(max_i8_diff, d);
    }
    var max_sc_rel: f64 = 0.0;
    for (got_sc, ref_sc) |g, r| {
        const rel = @abs(@as(f64, g) - @as(f64, r)) / @max(@abs(@as(f64, r)), 1e-12);
        max_sc_rel = @max(max_sc_rel, rel);
    }
    if (max_i8_diff > 1 or max_sc_rel > 1e-4) {
        try out.print("[FAIL] iq4_quant_a8 M={d} K={d}: max_i8_diff={d} max_sc_rel={e:.3}\n", .{
            m_tokens, k_cols, max_i8_diff, max_sc_rel,
        });
        return error.VerificationFailed;
    }
    try out.print("[PASS] iq4_quant_a8 (M={d}, K={d}): max_i8_diff={d} sc_rel={e:.3}\n", .{
        m_tokens, k_cols, max_i8_diff, max_sc_rel,
    });
}

fn testMatmulCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Iq4Kernels,
    arena: *arena_mod.VramArena,
    kind: iq4.Iq4Kind,
    r_total: u32,
    k_cols: u32,
    m_tokens: u32,
    out_f32: bool,
    use_gemm: bool,
    use_sk4: bool,
    seed: u32,
    label: []const u8,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const raw = try buildRandIq4Raw(allocator, kind, r_total, k_cols, seed);
    defer allocator.free(raw);

    // Bridge through synthetic GGUF v3 to test the end-to-end GGUF -> repack path.
    const ggml_t: gguf.GgmlType = switch (kind) {
        .iq4_nl => .iq4_nl,
        .iq4_xs => .iq4_xs,
    };
    const g_bytes = try gguf.buildSyntheticGgufForTest(allocator, 32, &.{}, &.{
        .{ .name = "blk.0.w", .dims = &.{ k_cols, r_total }, .ggml_type = ggml_t, .data = raw },
    });
    defer allocator.free(g_bytes);
    var gf = try gguf.GgufFile.parseSlice(allocator, g_bytes);
    defer gf.deinit();
    const t_info = gf.findTensor("blk.0.w").?;

    var rep = try iq4.repackFromGgufTensor(allocator, &gf, t_info);
    defer rep.deinit();

    const codes_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(rep.codes), 256);
    const scales_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(rep.scales), 256);
    const desc_host = rep.toDesc(codes_dev.va, scales_dev.va);
    const desc_dev = try arena.allocUpload(device, std.mem.asBytes(&desc_host), 256);

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, seed ^ 0xA5A5);

    const n_blk: u32 = k_cols / 32;
    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);
    const i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 256);
    const sc_dev = try arena.alloc(@as(usize, m_tokens) * n_blk * @sizeOf(f32), 256);

    const q_args = abi.Hix2Iq4QuantA8Args{
        .x_f16_va = x_dev.va,
        .x_i8_va = i8_dev.va,
        .x_sc_va = sc_dev.va,
        .m_tokens = m_tokens,
        .k_cols = k_cols,
        .x_stride = k_cols,
        .pad = 0,
    };
    try device.submitKernel(q, k.quant_a8, .{ (n_blk + 15) / 16, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&q_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const gpu_i8 = try allocator.alloc(i8, @as(usize, m_tokens) * k_cols);
    defer allocator.free(gpu_i8);
    const gpu_sc = try allocator.alloc(f32, @as(usize, m_tokens) * n_blk);
    defer allocator.free(gpu_sc);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_i8), i8_dev);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_sc), sc_dev);

    const out_stride: u32 = r_total;
    const out_elem_bytes: usize = if (out_f32) @sizeOf(f32) else @sizeOf(u16);
    const out_dev = try arena.alloc(@as(usize, m_tokens) * out_stride * out_elem_bytes, 256);

    const g_r: u32 = (r_total + iq4.ROW_GROUP - 1) / iq4.ROW_GROUP;
    if (use_gemm) {
        const g_args = abi.Hix2Iq4GemmA8Args{
            .desc_va = desc_dev.va,
            .x_i8_va = i8_dev.va,
            .x_sc_va = sc_dev.va,
            .out_va = out_dev.va,
            .m_tokens = m_tokens,
            .out_stride = out_stride,
            .out_f32 = @intFromBool(out_f32),
            .pad = 0,
        };
        const gy: u32 = (m_tokens + 63) / 64;
        try device.submitKernel(q, k.gemm_a8, .{ g_r, gy, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&g_args), sig);
    } else {
        const d_args = abi.Hix2Iq4GemvA8Args{
            .desc_va = desc_dev.va,
            .x_i8_va = i8_dev.va,
            .x_sc_va = sc_dev.va,
            .out_va = out_dev.va,
            .router_ids_va = 0,
            .m_tokens = m_tokens,
            .out_stride = out_stride,
            .out_f32 = @intFromBool(out_f32),
            .use_slc = 1,
            .expert_mod = 1,
            .x_src_div = 1,
            .pad0 = 0,
            .pad1 = 0,
        };
        const gy: u32 = (m_tokens + 3) / 4;
        if (use_sk4) {
            try device.submitKernel(q, k.gemv_a8_cta_sk4, .{ g_r, gy, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        } else {
            try device.submitKernel(q, k.gemv_a8, .{ g_r, gy, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        }
    }
    try device.waitSignal(q, sig, 5_000_000_000);

    const ref_a8 = try allocator.alloc(f32, @as(usize, m_tokens) * r_total);
    defer allocator.free(ref_a8);
    try iq4.refGemmA8F64(&rep, gpu_i8, gpu_sc, m_tokens, ref_a8);

    const ref_exact = try allocator.alloc(f32, @as(usize, m_tokens) * r_total);
    defer allocator.free(ref_exact);
    try iq4.refGemmExactF64(allocator, kind, raw, r_total, k_cols, x_f16, m_tokens, ref_exact);

    var err_a8: ErrStats = undefined;
    var err_ex: ErrStats = undefined;
    if (out_f32) {
        const got32 = try allocator.alloc(f32, @as(usize, m_tokens) * r_total);
        defer allocator.free(got32);
        try arena.copyOut(device, std.mem.sliceAsBytes(got32), out_dev);
        err_a8 = computeErrF32(got32, ref_a8);
        err_ex = computeErrF32(got32, ref_exact);
    } else {
        const got16 = try allocator.alloc(u16, @as(usize, m_tokens) * r_total);
        defer allocator.free(got16);
        try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
        err_a8 = computeErrF16(got16, ref_a8);
        err_ex = computeErrF16(got16, ref_exact);
    }

    const a8_thresh: f64 = if (out_f32) 1e-4 else 1e-3;
    if (err_a8.nan_count != 0 or err_a8.rel_l2 > a8_thresh or err_ex.rel_l2 > 1.5e-2) {
        try out.print("[FAIL] {s} (M={d}, R={d}, K={d}, f32={any}): rel_a8={e:.3} rel_exact={e:.3} nan={d}\n", .{
            label, m_tokens, r_total, k_cols, out_f32, err_a8.rel_l2, err_ex.rel_l2, err_a8.nan_count,
        });
        return error.VerificationFailed;
    }
    try out.print("[PASS] {s} (M={d}, R={d}, K={d}, f32={any}): rel_a8={e:.3} rel_exact={e:.3}\n", .{
        label, m_tokens, r_total, k_cols, out_f32, err_a8.rel_l2, err_ex.rel_l2,
    });
}

fn testRoutedMoeCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Iq4Kernels,
    arena: *arena_mod.VramArena,
    kind: iq4.Iq4Kind,
    num_experts: u32,
    m_tokens: u32,
    top_k: u32,
    r_total: u32,
    k_cols: u32,
    label: []const u8,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const pairs = m_tokens * top_k;
    var reps = try allocator.alloc(iq4.RepackedIq4Slice, num_experts);
    defer {
        for (0..num_experts) |e| reps[e].deinit();
        allocator.free(reps);
    }
    const descs = try allocator.alloc(abi.Hix2Iq4Desc, num_experts);
    defer allocator.free(descs);
    for (0..num_experts) |e| {
        const raw = try buildRandIq4Raw(allocator, kind, r_total, k_cols, @intCast(0x8000 + e * 131));
        defer allocator.free(raw);
        reps[e] = switch (kind) {
            .iq4_nl => try iq4.repackIq4Nl(allocator, raw, r_total, k_cols),
            .iq4_xs => try iq4.repackIq4Xs(allocator, raw, r_total, k_cols),
        };
        const c_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(reps[e].codes), 256);
        const s_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(reps[e].scales), 256);
        descs[e] = reps[e].toDesc(c_dev.va, s_dev.va);
    }
    const descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(descs), 256);

    const rids = try allocator.alloc(i32, pairs);
    defer allocator.free(rids);
    for (rids, 0..) |*rid, p| rid.* = @intCast((p * 3 + 1) % num_experts);
    const rids_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(rids), 128);

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, 0xCAFE1234);

    const n_blk: u32 = k_cols / 32;
    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);
    const i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 256);
    const sc_dev = try arena.alloc(@as(usize, m_tokens) * n_blk * @sizeOf(f32), 256);

    const q_args = abi.Hix2Iq4QuantA8Args{
        .x_f16_va = x_dev.va,
        .x_i8_va = i8_dev.va,
        .x_sc_va = sc_dev.va,
        .m_tokens = m_tokens,
        .k_cols = k_cols,
        .x_stride = k_cols,
        .pad = 0,
    };
    try device.submitKernel(q, k.quant_a8, .{ (n_blk + 15) / 16, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&q_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const gpu_i8 = try allocator.alloc(i8, @as(usize, m_tokens) * k_cols);
    defer allocator.free(gpu_i8);
    const gpu_sc = try allocator.alloc(f32, @as(usize, m_tokens) * n_blk);
    defer allocator.free(gpu_sc);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_i8), i8_dev);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_sc), sc_dev);

    const out_dev = try arena.alloc(@as(usize, pairs) * r_total * @sizeOf(u16), 256);
    const d_args = abi.Hix2Iq4GemvA8Args{
        .desc_va = descs_dev.va,
        .x_i8_va = i8_dev.va,
        .x_sc_va = sc_dev.va,
        .out_va = out_dev.va,
        .router_ids_va = rids_dev.va,
        .m_tokens = pairs,
        .out_stride = r_total,
        .out_f32 = 0,
        .use_slc = 1,
        .expert_mod = num_experts,
        .x_src_div = top_k,
        .pad0 = 0,
        .pad1 = 0,
    };
    const g_r: u32 = (r_total + iq4.ROW_GROUP - 1) / iq4.ROW_GROUP;
    try device.submitKernel(q, k.gemv_a8, .{ g_r, pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const got16 = try allocator.alloc(u16, @as(usize, pairs) * r_total);
    defer allocator.free(got16);
    try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);

    const ref_a8 = try allocator.alloc(f32, @as(usize, pairs) * r_total);
    defer allocator.free(ref_a8);
    for (0..pairs) |p| {
        const eid: usize = @intCast(rids[p]);
        const xrow = p / top_k;
        try iq4.refGemmA8F64(
            &reps[eid],
            gpu_i8[xrow * k_cols ..][0..k_cols],
            gpu_sc[xrow * n_blk ..][0..n_blk],
            1,
            ref_a8[p * r_total ..][0..r_total],
        );
    }

    const err_a8 = computeErrF16(got16, ref_a8);
    if (err_a8.nan_count != 0 or err_a8.rel_l2 > 1e-3) {
        try out.print("[FAIL] {s}: rel_a8={e:.3} nan={d}\n", .{ label, err_a8.rel_l2, err_a8.nan_count });
        return error.VerificationFailed;
    }
    try out.print("[PASS] {s} (E={d}, pairs={d}, x_div={d}, R={d}, K={d}): rel_a8={e:.3}\n", .{
        label, num_experts, pairs, top_k, r_total, k_cols, err_a8.rel_l2,
    });
}

fn benchShape(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Iq4Kernels,
    arena: *arena_mod.VramArena,
    kind: iq4.Iq4Kind,
    r_total: u32,
    k_cols: u32,
    iters: u32,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const raw = try buildRandIq4Raw(allocator, kind, r_total, k_cols, 0xB34C_0001 ^ r_total ^ k_cols);
    defer allocator.free(raw);
    var rep = switch (kind) {
        .iq4_nl => try iq4.repackIq4Nl(allocator, raw, r_total, k_cols),
        .iq4_xs => try iq4.repackIq4Xs(allocator, raw, r_total, k_cols),
    };
    defer rep.deinit();

    const codes_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(rep.codes), 256);
    const scales_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(rep.scales), 256);
    const desc_host = rep.toDesc(codes_dev.va, scales_dev.va);
    const desc_dev = try arena.allocUpload(device, std.mem.asBytes(&desc_host), 256);

    const m_prefill: u32 = 128;
    const x_f16 = try allocator.alloc(u16, @as(usize, m_prefill) * k_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, 0x9988);
    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);
    const n_blk: u32 = k_cols / 32;
    const i8_dev = try arena.alloc(@as(usize, m_prefill) * k_cols, 256);
    const sc_dev = try arena.alloc(@as(usize, m_prefill) * n_blk * @sizeOf(f32), 256);
    const out_dev = try arena.alloc(@as(usize, m_prefill) * r_total * @sizeOf(u16), 256);

    const q_args = abi.Hix2Iq4QuantA8Args{
        .x_f16_va = x_dev.va,
        .x_i8_va = i8_dev.va,
        .x_sc_va = sc_dev.va,
        .m_tokens = m_prefill,
        .k_cols = k_cols,
        .x_stride = k_cols,
        .pad = 0,
    };
    try device.submitKernel(q, k.quant_a8, .{ (n_blk + 15) / 16, m_prefill, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&q_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const g_r: u32 = (r_total + iq4.ROW_GROUP - 1) / iq4.ROW_GROUP;
    const weight_bytes_f64: f64 = @floatFromInt(rep.codes.len * 4 + rep.scales.len * 4);
    const warmup: u32 = 10;
    const n_it: u32 = @max(iters, 20);

    // Decode m=1 gemv_a8
    const d_args = abi.Hix2Iq4GemvA8Args{
        .desc_va = desc_dev.va,
        .x_i8_va = i8_dev.va,
        .x_sc_va = sc_dev.va,
        .out_va = out_dev.va,
        .router_ids_va = 0,
        .m_tokens = 1,
        .out_stride = r_total,
        .out_f32 = 0,
        .use_slc = 1,
        .expert_mod = 1,
        .x_src_div = 1,
        .pad0 = 0,
        .pad1 = 0,
    };
    for (0..warmup) |_| {
        try device.submitKernel(q, k.gemv_a8, .{ g_r, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const t0_dec = nowNs();
    for (0..n_it) |_| {
        try device.submitKernel(q, k.gemv_a8, .{ g_r, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const us_dec = @as(f64, @floatFromInt(nowNs() - t0_dec)) / (1000.0 * @as(f64, @floatFromInt(n_it)));
    const bw_dec = (weight_bytes_f64 + @as(f64, @floatFromInt(k_cols))) / (us_dec * 1000.0);

    // Decode m=1 gemv_a8_cta_sk4
    for (0..warmup) |_| {
        try device.submitKernel(q, k.gemv_a8_cta_sk4, .{ g_r, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const t0_sk4 = nowNs();
    for (0..n_it) |_| {
        try device.submitKernel(q, k.gemv_a8_cta_sk4, .{ g_r, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const us_sk4 = @as(f64, @floatFromInt(nowNs() - t0_sk4)) / (1000.0 * @as(f64, @floatFromInt(n_it)));
    const bw_sk4 = (weight_bytes_f64 + @as(f64, @floatFromInt(k_cols))) / (us_sk4 * 1000.0);

    // Prefill m=128 gemm_a8
    const g_args = abi.Hix2Iq4GemmA8Args{
        .desc_va = desc_dev.va,
        .x_i8_va = i8_dev.va,
        .x_sc_va = sc_dev.va,
        .out_va = out_dev.va,
        .m_tokens = m_prefill,
        .out_stride = r_total,
        .out_f32 = 0,
        .pad = 0,
    };
    const gy: u32 = (m_prefill + 63) / 64;
    for (0..warmup) |_| {
        try device.submitKernel(q, k.gemm_a8, .{ g_r, gy, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&g_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const t0_gemm = nowNs();
    for (0..n_it) |_| {
        try device.submitKernel(q, k.gemm_a8, .{ g_r, gy, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&g_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const us_gemm = @as(f64, @floatFromInt(nowNs() - t0_gemm)) / (1000.0 * @as(f64, @floatFromInt(n_it)));
    const tflops_gemm = (2.0 * @as(f64, @floatFromInt(m_prefill)) * @as(f64, @floatFromInt(r_total)) * @as(f64, @floatFromInt(k_cols))) / (us_gemm * 1e6);

    const kname = switch (kind) {
        .iq4_nl => "IQ4_NL",
        .iq4_xs => "IQ4_XS",
    };
    try out.print("[BENCH] {s} [{d}x{d}] gemv_m1={d:.1}us ({d:.1} GB/s) sk4_m1={d:.1}us ({d:.1} GB/s) gemm_m128={d:.1}us ({d:.2} TFLOPS)\n", .{
        kname, r_total, k_cols, us_dec, bw_dec, us_sk4, bw_sk4, us_gemm, tflops_gemm,
    });
}

pub fn runTestIq4(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    iters: u32,
    out: anytype,
) !void {
    const ev_start = readKfdEvictedMs(io, allocator);
    const k = try loadIq4Kernels(allocator, io, device, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 256 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    // 1. quant_a8 parity
    try testQuantA8Case(allocator, device, q, sig, k, &arena, 1, 256, 0x101, out);
    try testQuantA8Case(allocator, device, q, sig, k, &arena, 7, 1024, 0x102, out);

    // 2. IQ4_NL GEMV parity (m=1..4, aligned & unaligned R, odd K/32, sk4, routed MoE)
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_nl, 256, 512, 1, false, false, false, 0x201, "iq4_nl_gemv_m1", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_nl, 256, 512, 2, false, false, false, 0x202, "iq4_nl_gemv_m2", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_nl, 256, 512, 3, true, false, false, 0x203, "iq4_nl_gemv_m3_f32", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_nl, 77, 256, 4, false, false, false, 0x204, "iq4_nl_gemv_unalign_m4", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_nl, 130, 352, 1, true, false, false, 0x205, "iq4_nl_gemv_oddk_f32", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_nl, 256, 2560, 1, false, false, true, 0x206, "iq4_nl_sk4_m1", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_nl, 128, 256, 4, true, false, true, 0x207, "iq4_nl_sk4_m4_f32", out);
    try testRoutedMoeCase(allocator, device, q, sig, k, &arena, .iq4_nl, 4, 3, 2, 256, 512, "iq4_nl_routed_moe", out);

    // 3. IQ4_XS GEMV parity (m=1..4, aligned & unaligned R, sk4, routed MoE)
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_xs, 256, 512, 1, false, false, false, 0x301, "iq4_xs_gemv_m1", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_xs, 256, 512, 2, false, false, false, 0x302, "iq4_xs_gemv_m2", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_xs, 256, 512, 3, true, false, false, 0x303, "iq4_xs_gemv_m3_f32", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_xs, 77, 256, 4, false, false, false, 0x304, "iq4_xs_gemv_unalign_m4", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_xs, 256, 2560, 1, false, false, true, 0x305, "iq4_xs_sk4_m1", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_xs, 128, 256, 4, true, false, true, 0x306, "iq4_xs_sk4_m4_f32", out);
    try testRoutedMoeCase(allocator, device, q, sig, k, &arena, .iq4_xs, 4, 3, 2, 256, 512, "iq4_xs_routed_moe", out);

    // 4. IQ4_NL & IQ4_XS Prefill GEMM parity (M={16, 33, 64, 129}, aligned & unaligned R)
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_nl, 256, 512, 16, false, true, false, 0x401, "iq4_nl_gemm_m16", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_nl, 197, 512, 33, true, true, false, 0x402, "iq4_nl_gemm_m33_f32", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_nl, 256, 512, 64, false, true, false, 0x403, "iq4_nl_gemm_m64", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_nl, 197, 512, 129, false, true, false, 0x404, "iq4_nl_gemm_m129", out);

    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_xs, 256, 512, 16, false, true, false, 0x501, "iq4_xs_gemm_m16", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_xs, 197, 512, 33, true, true, false, 0x502, "iq4_xs_gemm_m33_f32", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_xs, 256, 512, 64, false, true, false, 0x503, "iq4_xs_gemm_m64", out);
    try testMatmulCase(allocator, device, q, sig, k, &arena, .iq4_xs, 197, 512, 129, false, true, false, 0x504, "iq4_xs_gemm_m129", out);

    // 5. Roofline microbenchmarks ([2560,2560], [10240,2560], [2560,10240])
    try benchShape(allocator, device, q, sig, k, &arena, .iq4_nl, 2560, 2560, iters, out);
    try benchShape(allocator, device, q, sig, k, &arena, .iq4_nl, 10240, 2560, iters, out);
    try benchShape(allocator, device, q, sig, k, &arena, .iq4_nl, 2560, 10240, iters, out);

    try benchShape(allocator, device, q, sig, k, &arena, .iq4_xs, 2560, 2560, iters, out);
    try benchShape(allocator, device, q, sig, k, &arena, .iq4_xs, 10240, 2560, iters, out);
    try benchShape(allocator, device, q, sig, k, &arena, .iq4_xs, 2560, 10240, iters, out);

    const ev_end = readKfdEvictedMs(io, allocator);
    try out.print("[SUMMARY] iq4 test suite PASS (kfd_evicted_ms_delta={d})\n", .{ev_end -| ev_start});
    try out.flush();
}
