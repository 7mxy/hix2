//! Unified GPU verification & roofline microbenchmark suite for HIX2-KIR GGML kernels
//! (`ggml_quant.hsaco`: IQ4_NL, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0 across quant_a8,
//! gemv_a8, gemv_a8_cta_sk4, gemv_a8_grouped, gemv_a8_cta_sk4_grouped, gemm_a8,
//! gemm_a8_splitk, and splitk_reduce).

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const arena_mod = @import("../mem/arena.zig");
const gguf = @import("../loader/gguf.zig");
const ggml = @import("../loader/ggml_quant.zig");
const ebpf_monitor = @import("../sched/ebpf_monitor.zig");

const nowNs = util.common.nowNs;
const xs32 = util.common.xs32;

const ALL_KINDS = [_]ggml.GgmlKind{ .iq4_nl, .iq4_xs, .q4_k, .q5_k, .q6_k, .q8_0 };

const KindKernels = struct {
    gemv_a8: hal.KernelDesc,
    gemv_a8_cta_sk4: hal.KernelDesc,
    gemv_a8_grouped: hal.KernelDesc,
    gemv_a8_cta_sk4_grouped: hal.KernelDesc,
    gemm_a8: hal.KernelDesc,
    gemm_a8_splitk: hal.KernelDesc,
    gemm_a8_bm16: hal.KernelDesc,
    gemm_a8_bm16_splitk: hal.KernelDesc,
    gemm_a8_bm64: hal.KernelDesc,
    gemm_a8_bm64_splitk: hal.KernelDesc,
};

const GgmlKernels = struct {
    quant_a8: hal.KernelDesc,
    splitk_reduce: hal.KernelDesc,
    by_kind: [ALL_KINDS.len]KindKernels,

    fn forKind(self: *const GgmlKernels, kind: ggml.GgmlKind) KindKernels {
        return self.by_kind[@intFromEnum(kind)];
    }
};

fn bufPrintZ(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]const u8 {
    if (buf.len == 0) return error.NoSpaceLeft;
    const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

fn loadGgmlKernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
) !GgmlKernels {
    const mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "ggml_quant.hsaco");
    const suffixes = [_][]const u8{ "iq4_nl", "iq4_xs", "q4_k", "q5_k", "q6_k", "q8_0" };
    var res: GgmlKernels = .{
        .quant_a8 = try device.getKernel(mod, "hix2_ggml_quant_a8"),
        .splitk_reduce = try device.getKernel(mod, "hix2_ggml_splitk_reduce"),
        .by_kind = undefined,
    };
    var buf: [64]u8 = undefined;
    for (suffixes, 0..) |sfx, i| {
        const k_gemv = try bufPrintZ(&buf, "hix2_ggml_{s}_gemv_a8", .{sfx});
        res.by_kind[i].gemv_a8 = try device.getKernel(mod, k_gemv);
        const k_sk4 = try bufPrintZ(&buf, "hix2_ggml_{s}_gemv_a8_cta_sk4", .{sfx});
        res.by_kind[i].gemv_a8_cta_sk4 = try device.getKernel(mod, k_sk4);
        const k_grp = try bufPrintZ(&buf, "hix2_ggml_{s}_gemv_a8_grouped", .{sfx});
        res.by_kind[i].gemv_a8_grouped = try device.getKernel(mod, k_grp);
        const k_grp_sk4 = try bufPrintZ(&buf, "hix2_ggml_{s}_gemv_a8_cta_sk4_grouped", .{sfx});
        res.by_kind[i].gemv_a8_cta_sk4_grouped = try device.getKernel(mod, k_grp_sk4);
        const k_gemm = try bufPrintZ(&buf, "hix2_ggml_{s}_gemm_a8", .{sfx});
        res.by_kind[i].gemm_a8 = try device.getKernel(mod, k_gemm);
        const k_gemm_sk = try bufPrintZ(&buf, "hix2_ggml_{s}_gemm_a8_splitk", .{sfx});
        res.by_kind[i].gemm_a8_splitk = try device.getKernel(mod, k_gemm_sk);
        const k_gemm_bm16 = try bufPrintZ(&buf, "hix2_ggml_{s}_gemm_a8_bm16", .{sfx});
        res.by_kind[i].gemm_a8_bm16 = try device.getKernel(mod, k_gemm_bm16);
        const k_gemm_bm16_sk = try bufPrintZ(&buf, "hix2_ggml_{s}_gemm_a8_bm16_splitk", .{sfx});
        res.by_kind[i].gemm_a8_bm16_splitk = try device.getKernel(mod, k_gemm_bm16_sk);
        const k_gemm_bm64 = try bufPrintZ(&buf, "hix2_ggml_{s}_gemm_a8_bm64", .{sfx});
        res.by_kind[i].gemm_a8_bm64 = try device.getKernel(mod, k_gemm_bm64);
        const k_gemm_bm64_sk = try bufPrintZ(&buf, "hix2_ggml_{s}_gemm_a8_bm64_splitk", .{sfx});
        res.by_kind[i].gemm_a8_bm64_splitk = try device.getKernel(mod, k_gemm_bm64_sk);
    }
    return res;
}

fn fillRandF16(dst: []u16, seed: u32) void {
    var st: u32 = seed;
    for (dst) |*v| {
        _ = xs32(&st);
        const f: f32 = (@as(f32, @floatFromInt(st & 0xFFFF)) / 65535.0 - 0.5) * 1.6;
        v.* = ggml.f32ToF16Bits(f);
    }
}

fn buildRandGgmlRaw(
    allocator: std.mem.Allocator,
    kind: ggml.GgmlKind,
    r_logical: u32,
    k_cols: u32,
    seed: u32,
) ![]u8 {
    const row_bytes = try kind.rowRawBytes(k_cols);
    const raw = try allocator.alloc(u8, @as(usize, r_logical) * row_bytes);
    errdefer allocator.free(raw);
    const row_f32 = try allocator.alloc(f32, k_cols);
    defer allocator.free(row_f32);

    var st: u32 = seed;
    for (0..r_logical) |r| {
        for (0..k_cols) |c| {
            _ = xs32(&st);
            row_f32[c] = (@as(f32, @floatFromInt(st & 0xFFFF)) / 65535.0 - 0.5) * 0.25;
        }
        try ggml.quantizeRow(kind, row_f32, raw[r * row_bytes ..][0..row_bytes]);
    }
    return raw;
}

const ErrStats = struct {
    max_abs: f64,
    rel_l2: f64,
    nan_count: usize,
};

fn computeErrF16(got_bits: []const u16, ref_f32: []const f32) ErrStats {
    var max_abs: f64 = 0.0;
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    var nans: usize = 0;
    for (got_bits, ref_f32) |gb, rf| {
        const gf: f64 = @floatCast(ggml.f16BitsToF32(gb));
        const r: f64 = @floatCast(rf);
        if (!std.math.isFinite(gf) or !std.math.isFinite(r)) {
            nans += 1;
            continue;
        }
        const d = @abs(gf - r);
        max_abs = @max(max_abs, d);
        num += d * d;
        den += r * r;
    }
    const rel = if (den > 0.0) @sqrt(num / den) else @sqrt(num);
    return .{ .max_abs = max_abs, .rel_l2 = rel, .nan_count = nans };
}

fn computeErrF32(got_f32: []const f32, ref_f32: []const f32) ErrStats {
    var max_abs: f64 = 0.0;
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    var nans: usize = 0;
    for (got_f32, ref_f32) |gf32, rf32| {
        const gf: f64 = @floatCast(gf32);
        const r: f64 = @floatCast(rf32);
        if (!std.math.isFinite(gf) or !std.math.isFinite(r)) {
            nans += 1;
            continue;
        }
        const d = @abs(gf - r);
        max_abs = @max(max_abs, d);
        num += d * d;
        den += r * r;
    }
    const rel = if (den > 0.0) @sqrt(num / den) else @sqrt(num);
    return .{ .max_abs = max_abs, .rel_l2 = rel, .nan_count = nans };
}

fn uploadSingleDesc(
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    rep: *const ggml.RepackedGgmlSlice,
) !arena_mod.VramSlice {
    const qs_d = try arena.allocUpload(device, rep.qs_bytes, 256);
    const d_d = try arena.allocUpload(device, rep.d_bytes, 256);
    const sc_va: u64 = if (rep.scales_bytes.len > 0) (try arena.allocUpload(device, rep.scales_bytes, 256)).va else 0;
    const aux_va: u64 = if (rep.aux_bytes.len > 0) (try arena.allocUpload(device, rep.aux_bytes, 256)).va else 0;
    const desc_host = abi.Hix2GgmlDesc{
        .qs_va = qs_d.va,
        .d_va = d_d.va,
        .scales_va = sc_va,
        .aux_va = aux_va,
        .r_total = rep.r_total,
        .k_cols = rep.k_cols,
        .kind = @intFromEnum(rep.kind),
        .flags = rep.flags,
        .pad = .{ 0, 0, 0, 0 },
    };
    return arena.allocUpload(device, std.mem.asBytes(&desc_host), 256);
}

const ActGpuBufs = struct {
    i8_dev: arena_mod.VramSlice,
    sc_dev: arena_mod.VramSlice,
    sum_dev: arena_mod.VramSlice,
    gpu_i8: []i8,
    gpu_sc: []f32,
    gpu_sum: []f32,

    fn deinit(self: *const ActGpuBufs, allocator: std.mem.Allocator) void {
        allocator.free(self.gpu_i8);
        allocator.free(self.gpu_sc);
        allocator.free(self.gpu_sum);
    }
};

fn runQuantA8(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: GgmlKernels,
    arena: *arena_mod.VramArena,
    x_f16: []const u16,
    m_tokens: u32,
    k_cols: u32,
    swiglu_mode: u32,
) !ActGpuBufs {
    const n_k32: u32 = k_cols / 32;
    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);
    const i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 256);
    const sc_dev = try arena.alloc(@as(usize, m_tokens) * n_k32 * @sizeOf(f32), 256);
    const sum_dev = try arena.alloc(@as(usize, m_tokens) * n_k32 * @sizeOf(f32), 256);

    const q_args = abi.Hix2GgmlQuantA8Args{
        .x_va = x_dev.va,
        .out_i8_va = i8_dev.va,
        .out_sc_va = sc_dev.va,
        .out_sum_va = sum_dev.va,
        .n_rows = m_tokens,
        .k_cols = k_cols,
        .swiglu_mode = swiglu_mode,
        .x_stride = if (swiglu_mode == 0) k_cols else 2 * k_cols,
    };
    const qx = (k_cols / 4 + 255) / 256;
    try device.submitKernel(q, k.quant_a8, .{ qx, m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const gpu_i8 = try allocator.alloc(i8, @as(usize, m_tokens) * k_cols);
    errdefer allocator.free(gpu_i8);
    const gpu_sc = try allocator.alloc(f32, @as(usize, m_tokens) * n_k32);
    errdefer allocator.free(gpu_sc);
    const gpu_sum = try allocator.alloc(f32, @as(usize, m_tokens) * n_k32);
    errdefer allocator.free(gpu_sum);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_i8), i8_dev);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_sc), sc_dev);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_sum), sum_dev);

    return .{
        .i8_dev = i8_dev,
        .sc_dev = sc_dev,
        .sum_dev = sum_dev,
        .gpu_i8 = gpu_i8,
        .gpu_sc = gpu_sc,
        .gpu_sum = gpu_sum,
    };
}

fn testQuantA8Case(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: GgmlKernels,
    arena: *arena_mod.VramArena,
    m_tokens: u32,
    k_cols: u32,
    swiglu_plain: bool,
    seed: u32,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const in_cols = if (swiglu_plain) 2 * k_cols else k_cols;
    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * in_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, seed);

    const act = try runQuantA8(
        allocator,
        device,
        q,
        sig,
        k,
        arena,
        x_f16,
        m_tokens,
        k_cols,
        if (swiglu_plain) abi.HIX2_ACT_SWIGLU_PLAIN else abi.HIX2_ACT_SWIGLU_NONE,
    );
    defer act.deinit(allocator);

    const eff_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(eff_f16);
    if (swiglu_plain) {
        for (0..m_tokens) |m| {
            for (0..k_cols) |c| {
                const g = ggml.f16BitsToF32(x_f16[m * in_cols + c]);
                const u = ggml.f16BitsToF32(x_f16[m * in_cols + k_cols + c]);
                const sig_g = 1.0 / (1.0 + @exp(-g));
                eff_f16[m * k_cols + c] = ggml.f32ToF16Bits((g * sig_g) * u);
            }
        }
    } else {
        @memcpy(eff_f16, x_f16);
    }

    const n_k32 = k_cols / 32;
    const ref_i8 = try allocator.alloc(i8, @as(usize, m_tokens) * k_cols);
    defer allocator.free(ref_i8);
    const ref_sc = try allocator.alloc(f32, @as(usize, m_tokens) * n_k32);
    defer allocator.free(ref_sc);
    const ref_sum = try allocator.alloc(f32, @as(usize, m_tokens) * n_k32);
    defer allocator.free(ref_sum);
    try ggml.quantizeActPer32Cpu(eff_f16, m_tokens, k_cols, ref_i8, ref_sc, ref_sum);

    var max_i8_diff: u32 = 0;
    for (act.gpu_i8, ref_i8) |g, r| max_i8_diff = @max(max_i8_diff, @abs(@as(i32, g) - @as(i32, r)));
    const sc_err = computeErrF32(act.gpu_sc, ref_sc);
    const sum_err = computeErrF32(act.gpu_sum, ref_sum);

    if (max_i8_diff > 1 or sc_err.rel_l2 > 1e-4 or sum_err.rel_l2 > 2e-3) {
        try out.print("[FAIL] ggml_quant_a8 M={d} K={d} swiglu={any}: i8_diff={d} sc_rel={e:.3} sum_rel={e:.3}\n", .{
            m_tokens, k_cols, swiglu_plain, max_i8_diff, sc_err.rel_l2, sum_err.rel_l2,
        });
        return error.VerificationFailed;
    }
    try out.print("[PASS] ggml_quant_a8 (M={d}, K={d}, swiglu={any}): max_i8_diff={d} sc_rel={e:.3} sum_rel={e:.3}\n", .{
        m_tokens, k_cols, swiglu_plain, max_i8_diff, sc_err.rel_l2, sum_err.rel_l2,
    });
}

fn testMatmulCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: GgmlKernels,
    arena: *arena_mod.VramArena,
    kind: ggml.GgmlKind,
    r_logical: u32,
    k_cols: u32,
    m_tokens: u32,
    out_f32: bool,
    use_gemm: bool,
    split_k_or_sk4: u32,
    seed: u32,
    label: []const u8,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const raw = try buildRandGgmlRaw(allocator, kind, r_logical, k_cols, seed);
    defer allocator.free(raw);
    var rep = try ggml.repack(allocator, kind, raw, r_logical, k_cols);
    defer rep.deinit(allocator);
    const r_total = rep.r_total;
    const desc_dev = try uploadSingleDesc(device, arena, &rep);

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, seed ^ 0xA5A5_1234);

    const act = try runQuantA8(allocator, device, q, sig, k, arena, x_f16, m_tokens, k_cols, abi.HIX2_ACT_SWIGLU_NONE);
    defer act.deinit(allocator);

    const elem_bytes: usize = if (out_f32) @sizeOf(f32) else @sizeOf(u16);
    const out_bytes = @as(usize, m_tokens) * r_total * elem_bytes;
    const out_dev = try arena.alloc(out_bytes, 256);
    const g_r: u32 = r_total / ggml.ROW_GROUP;
    const kk = k.forKind(kind);

    if (use_gemm) {
        const split_k = split_k_or_sk4;
        const use_bm16 = (m_tokens <= 16);
        const use_bm64 = (m_tokens > 32);
        const gx: u32 = if (use_bm16) (m_tokens + 15) / 16 else if (use_bm64) (m_tokens + 63) / 64 else (m_tokens + 31) / 32;
        const gy: u32 = if (use_bm16) (r_total + 127) / 128 else g_r;
        const nt: u32 = if (use_bm64) 256 else 128;
        if (split_k > 1) {
            const partial_dev = try arena.alloc(@as(usize, split_k) * m_tokens * r_total * @sizeOf(f32), 256);
            const g_args = abi.Hix2GgmlGemmA8Args{
                .x_i8_va = act.i8_dev.va,
                .x_sc_va = act.sc_dev.va,
                .x_sum_va = act.sum_dev.va,
                .sorted_ids_va = 0,
                .cta_info_va = 0,
                .num_ctas_va = 0,
                .descs_va = desc_dev.va,
                .out_va = partial_dev.va,
                .pairs = m_tokens,
                .x_src_div = 1,
                .out_stride = r_total,
                .expert_mod = 1,
                .out_f32 = 1,
                .split_k = split_k,
            };
            const kern = if (use_bm16) kk.gemm_a8_bm16_splitk else if (use_bm64) kk.gemm_a8_bm64_splitk else kk.gemm_a8_splitk;
            try device.submitKernel(q, kern, .{ gx, gy, split_k }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&g_args), null);
            const r_args = abi.Hix2V5SplitKReduceArgs{
                .partial_va = partial_dev.va,
                .row_scale_va = 0,
                .x_sc_va = 0,
                .out_va = out_dev.va,
                .m_tokens = m_tokens,
                .r_total = r_total,
                .out_stride = r_total,
                .split_k = split_k,
                .out_f32 = @intFromBool(out_f32),
                .pad = 0,
            };
            try device.submitKernel(q, k.splitk_reduce, .{ (r_total + 255) / 256, m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r_args), sig);
        } else {
            const g_args = abi.Hix2GgmlGemmA8Args{
                .x_i8_va = act.i8_dev.va,
                .x_sc_va = act.sc_dev.va,
                .x_sum_va = act.sum_dev.va,
                .sorted_ids_va = 0,
                .cta_info_va = 0,
                .num_ctas_va = 0,
                .descs_va = desc_dev.va,
                .out_va = out_dev.va,
                .pairs = m_tokens,
                .x_src_div = 1,
                .out_stride = r_total,
                .expert_mod = 1,
                .out_f32 = @intFromBool(out_f32),
                .split_k = 0,
            };
            const kern = if (use_bm16) kk.gemm_a8_bm16 else if (use_bm64) kk.gemm_a8_bm64 else kk.gemm_a8;
            try device.submitKernel(q, kern, .{ gx, gy, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&g_args), sig);
        }
    } else {
        const d_args = abi.Hix2GgmlGemvA8Args{
            .x_i8_va = act.i8_dev.va,
            .x_sc_va = act.sc_dev.va,
            .x_sum_va = act.sum_dev.va,
            .desc_va = desc_dev.va,
            .router_ids_va = 0,
            .out_va = out_dev.va,
            .m_tokens = m_tokens,
            .out_stride = r_total,
            .expert_mod = 1,
            .x_src_div = 1,
            .out_f32 = @intFromBool(out_f32),
            .use_slc = 1,
        };
        if (split_k_or_sk4 > 1) {
            try device.submitKernel(q, kk.gemv_a8_cta_sk4, .{ g_r, m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        } else {
            try device.submitKernel(q, kk.gemv_a8, .{ g_r, m_tokens, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        }
    }
    try device.waitSignal(q, sig, 5_000_000_000);

    const ref_a8 = try allocator.alloc(f32, @as(usize, m_tokens) * r_total);
    defer allocator.free(ref_a8);
    try ggml.refGemmA8F64(&rep, act.gpu_i8, act.gpu_sc, act.gpu_sum, m_tokens, ref_a8);

    const ref_exact = try allocator.alloc(f32, @as(usize, m_tokens) * r_logical);
    defer allocator.free(ref_exact);
    try ggml.refGemmExactF64(allocator, kind, raw, r_logical, k_cols, x_f16, m_tokens, ref_exact);

    var err_a8: ErrStats = undefined;
    var err_ex_max: f64 = 0.0;
    if (out_f32) {
        const got32 = try allocator.alloc(f32, @as(usize, m_tokens) * r_total);
        defer allocator.free(got32);
        try arena.copyOut(device, std.mem.sliceAsBytes(got32), out_dev);
        err_a8 = computeErrF32(got32, ref_a8);
        for (0..m_tokens) |m| {
            const e = computeErrF32(got32[m * r_total ..][0..r_logical], ref_exact[m * r_logical ..][0..r_logical]);
            err_ex_max = @max(err_ex_max, e.rel_l2);
        }
    } else {
        const got16 = try allocator.alloc(u16, @as(usize, m_tokens) * r_total);
        defer allocator.free(got16);
        try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
        err_a8 = computeErrF16(got16, ref_a8);
        for (0..m_tokens) |m| {
            const e = computeErrF16(got16[m * r_total ..][0..r_logical], ref_exact[m * r_logical ..][0..r_logical]);
            err_ex_max = @max(err_ex_max, e.rel_l2);
        }
    }

    const a8_thresh: f64 = if (out_f32) 1e-4 else 1.2e-3;
    const ex_thresh: f64 = if (kind == .iq4_nl or kind == .iq4_xs or kind == .q4_k) 2.5e-2 else 1.5e-2;
    if (err_a8.nan_count != 0 or err_a8.rel_l2 > a8_thresh or err_ex_max > ex_thresh) {
        try out.print("[FAIL] {s} ({s} M={d}, R={d}, K={d}, f32={any}): rel_a8={e:.3} rel_exact={e:.3} nan={d}\n", .{
            label, kind.name(), m_tokens, r_logical, k_cols, out_f32, err_a8.rel_l2, err_ex_max, err_a8.nan_count,
        });
        return error.VerificationFailed;
    }
    try out.print("[PASS] {s} (M={d}, R={d}, K={d}): rel_a8={e:.3} rel_exact={e:.3}\n", .{
        label, m_tokens, r_logical, k_cols, err_a8.rel_l2, err_ex_max,
    });
}

fn testMoeSuiteForKind(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: GgmlKernels,
    arena: *arena_mod.VramArena,
    kind: ggml.GgmlKind,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const num_experts: u32 = 4;
    const m_tokens: u32 = 3;
    const top_k: u32 = 2;
    const pairs: u32 = m_tokens * top_k;
    const r_total: u32 = 128;
    const k_cols: u32 = 256;

    var reps = try allocator.alloc(ggml.RepackedGgmlSlice, num_experts);
    defer {
        for (0..num_experts) |e| reps[e].deinit(allocator);
        allocator.free(reps);
    }
    for (0..num_experts) |e| {
        const raw = try buildRandGgmlRaw(allocator, kind, r_total, k_cols, @intCast(0x8000 + @intFromEnum(kind) * 97 + e * 131));
        defer allocator.free(raw);
        reps[e] = try ggml.repack(allocator, kind, raw, r_total, k_cols);
    }
    // Use GGMLBLB1 container to verify blob packing + Hix2GgmlDesc hydration too.
    const blob = try ggml.buildGgmlBlob(allocator, reps);
    defer allocator.free(blob);
    const blob_dev = try arena.allocUpload(device, blob, 256);
    const descs = try allocator.alloc(abi.Hix2GgmlDesc, num_experts);
    defer allocator.free(descs);
    _ = try ggml.fillGgmlDescsFromBlob(blob, blob_dev.va, descs);
    const descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(descs), 256);

    const rids = [_]i32{ 0, 2, 1, 0, 3, 2 };
    const rids_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&rids), 128);

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, 0xCAFE_1234 + @intFromEnum(kind));

    const act = try runQuantA8(allocator, device, q, sig, k, arena, x_f16, m_tokens, k_cols, abi.HIX2_ACT_SWIGLU_NONE);
    defer act.deinit(allocator);

    const n_k32: u32 = k_cols / 32;
    const ref_a8 = try allocator.alloc(f32, @as(usize, pairs) * r_total);
    defer allocator.free(ref_a8);
    for (0..pairs) |p| {
        const eid: usize = @intCast(rids[p]);
        const xrow = p / top_k;
        try ggml.refGemmA8F64(
            &reps[eid],
            act.gpu_i8[xrow * k_cols ..][0..k_cols],
            act.gpu_sc[xrow * n_k32 ..][0..n_k32],
            act.gpu_sum[xrow * n_k32 ..][0..n_k32],
            1,
            ref_a8[p * r_total ..][0..r_total],
        );
    }

    const kk = k.forKind(kind);
    const g_r: u32 = r_total / ggml.ROW_GROUP;
    const out_dev = try arena.alloc(@as(usize, pairs) * r_total * @sizeOf(u16), 256);
    const got16 = try allocator.alloc(u16, @as(usize, pairs) * r_total);
    defer allocator.free(got16);

    // 1. Routed gemv_a8
    const r_args = abi.Hix2GgmlGemvA8Args{
        .x_i8_va = act.i8_dev.va,
        .x_sc_va = act.sc_dev.va,
        .x_sum_va = act.sum_dev.va,
        .desc_va = descs_dev.va,
        .router_ids_va = rids_dev.va,
        .out_va = out_dev.va,
        .m_tokens = pairs,
        .out_stride = r_total,
        .expert_mod = num_experts,
        .x_src_div = top_k,
        .out_f32 = 0,
        .use_slc = 1,
    };
    try device.submitKernel(q, kk.gemv_a8, .{ g_r, pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&r_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
    const err_routed = computeErrF16(got16, ref_a8);
    if (err_routed.nan_count != 0 or err_routed.rel_l2 > 1.2e-3) return error.VerificationFailed;

    // 2. Grouped MoE gemv_a8_grouped + cta_sk4_grouped
    var groups: [num_experts]abi.Hix2MoeUniqueGroup = undefined;
    for (0..num_experts) |e| {
        groups[e] = .{ .eid = @intCast(e), .count = 0, .xrow = @splat(0), .out_pid = @splat(0) };
    }
    for (rids, 0..) |eid_i, p| {
        const eid: usize = @intCast(eid_i);
        const slot = groups[eid].count;
        groups[eid].xrow[slot] = @intCast(p / top_k);
        groups[eid].out_pid[slot] = @intCast(p);
        groups[eid].count += 1;
    }
    const n_uniq_host = [_]u32{num_experts};
    const grp_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&groups), 256);
    const n_uniq_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&n_uniq_host), 64);

    const grp_args = abi.Hix2GgmlGemvA8GroupedArgs{
        .x_i8_va = act.i8_dev.va,
        .x_sc_va = act.sc_dev.va,
        .x_sum_va = act.sum_dev.va,
        .desc_va = descs_dev.va,
        .groups_va = grp_dev.va,
        .num_uniq_va = n_uniq_dev.va,
        .out_va = out_dev.va,
        .out_stride = r_total,
        .out_f32 = 0,
        .use_slc = 1,
        .x_is_pid = 0,
    };
    try device.submitKernel(q, kk.gemv_a8_grouped, .{ g_r, num_experts, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&grp_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
    const err_grp = computeErrF16(got16, ref_a8);
    if (err_grp.nan_count != 0 or err_grp.rel_l2 > 1.2e-3) return error.VerificationFailed;

    try device.submitKernel(q, kk.gemv_a8_cta_sk4_grouped, .{ g_r, num_experts, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&grp_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
    const err_grp_sk4 = computeErrF16(got16, ref_a8);
    if (err_grp_sk4.nan_count != 0 or err_grp_sk4.rel_l2 > 1.2e-3) return error.VerificationFailed;

    // 3. Sorted MoE GEMM
    var sorted_ids: [pairs]u32 = undefined;
    var cta_infos: [num_experts]abi.Hix2MoeCtaInfo = undefined;
    var s_cursor: i32 = 0;
    for (0..num_experts) |e| {
        cta_infos[e] = .{ .eid = @intCast(e), .start = s_cursor, .count = @intCast(groups[e].count), .pad = 0 };
        for (0..groups[e].count) |idx| {
            sorted_ids[@intCast(s_cursor)] = groups[e].out_pid[idx];
            s_cursor += 1;
        }
    }
    const sorted_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&sorted_ids), 128);
    const cta_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&cta_infos), 128);
    const ncta_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&n_uniq_host), 64);

    const mm_args = abi.Hix2GgmlGemmA8Args{
        .x_i8_va = act.i8_dev.va,
        .x_sc_va = act.sc_dev.va,
        .x_sum_va = act.sum_dev.va,
        .sorted_ids_va = sorted_dev.va,
        .cta_info_va = cta_dev.va,
        .num_ctas_va = ncta_dev.va,
        .descs_va = descs_dev.va,
        .out_va = out_dev.va,
        .pairs = pairs,
        .x_src_div = top_k,
        .out_stride = r_total,
        .expert_mod = num_experts,
        .out_f32 = 0,
        .split_k = 0,
    };
    try device.submitKernel(q, kk.gemm_a8, .{ num_experts, g_r, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
    const err_sorted = computeErrF16(got16, ref_a8);
    if (err_sorted.nan_count != 0 or err_sorted.rel_l2 > 1.2e-3) return error.VerificationFailed;

    try out.print("[PASS] {s}_moe (routed={e:.2}, grp={e:.2}, grp_sk4={e:.2}, sorted_gemm={e:.2})\n", .{
        kind.name(), err_routed.rel_l2, err_grp.rel_l2, err_grp_sk4.rel_l2, err_sorted.rel_l2,
    });
}

fn benchShape(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: GgmlKernels,
    arena: *arena_mod.VramArena,
    kind: ggml.GgmlKind,
    r_total: u32,
    k_cols: u32,
    iters: u32,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const raw = try buildRandGgmlRaw(allocator, kind, r_total, k_cols, 0xB34C_0001 ^ r_total ^ k_cols);
    defer allocator.free(raw);
    var rep = try ggml.repack(allocator, kind, raw, r_total, k_cols);
    defer rep.deinit(allocator);
    const desc_dev = try uploadSingleDesc(device, arena, &rep);

    const m_prefill: u32 = 128;
    const x_f16 = try allocator.alloc(u16, @as(usize, m_prefill) * k_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, 0x9988);

    const act = try runQuantA8(allocator, device, q, sig, k, arena, x_f16, m_prefill, k_cols, abi.HIX2_ACT_SWIGLU_NONE);
    defer act.deinit(allocator);
    const out_dev = try arena.alloc(@as(usize, m_prefill) * r_total * @sizeOf(u16), 256);

    const g_r: u32 = r_total / ggml.ROW_GROUP;
    const weight_bytes_f64: f64 = @floatFromInt(rep.qs_bytes.len + rep.d_bytes.len + rep.scales_bytes.len + rep.aux_bytes.len);
    const warmup: u32 = 8;
    const n_it: u32 = @max(iters, 20);
    const kk = k.forKind(kind);

    const d_args = abi.Hix2GgmlGemvA8Args{
        .x_i8_va = act.i8_dev.va,
        .x_sc_va = act.sc_dev.va,
        .x_sum_va = act.sum_dev.va,
        .desc_va = desc_dev.va,
        .router_ids_va = 0,
        .out_va = out_dev.va,
        .m_tokens = 1,
        .out_stride = r_total,
        .expert_mod = 1,
        .x_src_div = 1,
        .out_f32 = 0,
        .use_slc = 1,
    };
    for (0..warmup) |_| {
        try device.submitKernel(q, kk.gemv_a8, .{ g_r, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const t0_dec = nowNs();
    for (0..n_it) |_| {
        try device.submitKernel(q, kk.gemv_a8, .{ g_r, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const us_dec = @as(f64, @floatFromInt(nowNs() - t0_dec)) / (1000.0 * @as(f64, @floatFromInt(n_it)));
    const bw_dec = (weight_bytes_f64 + @as(f64, @floatFromInt(k_cols))) / (us_dec * 1000.0);

    for (0..warmup) |_| {
        try device.submitKernel(q, kk.gemv_a8_cta_sk4, .{ g_r, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const t0_sk4 = nowNs();
    for (0..n_it) |_| {
        try device.submitKernel(q, kk.gemv_a8_cta_sk4, .{ g_r, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const us_sk4 = @as(f64, @floatFromInt(nowNs() - t0_sk4)) / (1000.0 * @as(f64, @floatFromInt(n_it)));
    const bw_sk4 = (weight_bytes_f64 + @as(f64, @floatFromInt(k_cols))) / (us_sk4 * 1000.0);

    const g_args = abi.Hix2GgmlGemmA8Args{
        .x_i8_va = act.i8_dev.va,
        .x_sc_va = act.sc_dev.va,
        .x_sum_va = act.sum_dev.va,
        .sorted_ids_va = 0,
        .cta_info_va = 0,
        .num_ctas_va = 0,
        .descs_va = desc_dev.va,
        .out_va = out_dev.va,
        .pairs = m_prefill,
        .x_src_div = 1,
        .out_stride = r_total,
        .expert_mod = 1,
        .out_f32 = 0,
        .split_k = 0,
    };
    const gx: u32 = (m_prefill + 63) / 64;
    for (0..warmup) |_| {
        try device.submitKernel(q, kk.gemm_a8_bm64, .{ gx, g_r, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&g_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const t0_gemm = nowNs();
    for (0..n_it) |_| {
        try device.submitKernel(q, kk.gemm_a8_bm64, .{ gx, g_r, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&g_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const us_gemm = @as(f64, @floatFromInt(nowNs() - t0_gemm)) / (1000.0 * @as(f64, @floatFromInt(n_it)));
    const tflops_gemm = (2.0 * @as(f64, @floatFromInt(m_prefill)) * @as(f64, @floatFromInt(r_total)) * @as(f64, @floatFromInt(k_cols))) / (us_gemm * 1e6);

    try out.print("[BENCH] {s} [{d}x{d}] gemv_m1={d:.1}us ({d:.1} GB/s) sk4_m1={d:.1}us ({d:.1} GB/s) gemm_m128={d:.1}us ({d:.2} TFLOPS)\n", .{
        kind.name(), r_total, k_cols, us_dec, bw_dec, us_sk4, bw_sk4, us_gemm, tflops_gemm,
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
    const ev_start = ebpf_monitor.readKfdEvictedMs();
    const k = try loadGgmlKernels(allocator, io, device, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 256 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    // 1. quant_a8 parity (dense + SwiGLU plain)
    try testQuantA8Case(allocator, device, q, sig, k, &arena, 1, 256, false, 0x101, out);
    try testQuantA8Case(allocator, device, q, sig, k, &arena, 7, 1024, false, 0x102, out);
    try testQuantA8Case(allocator, device, q, sig, k, &arena, 3, 512, true, 0x103, out);

    // 2. All 6 GGML formats: GEMV (m=1, unalign R+m=3 f32, sk4), GEMM (m=16, m=33 f32, m=65), split-K, and MoE
    for (ALL_KINDS, 0..) |kind, ki| {
        const sbase: u32 = 0x200 + @as(u32, @intCast(ki)) * 16;
        try testMatmulCase(allocator, device, q, sig, k, &arena, kind, 256, 512, 1, false, false, 1, sbase + 1, kind.name(), out);
        try testMatmulCase(allocator, device, q, sig, k, &arena, kind, 77, 256, 3, true, false, 1, sbase + 2, kind.name(), out);
        try testMatmulCase(allocator, device, q, sig, k, &arena, kind, 128, 512, 2, false, false, 2, sbase + 3, kind.name(), out);
        try testMatmulCase(allocator, device, q, sig, k, &arena, kind, 256, 512, 16, false, true, 1, sbase + 4, kind.name(), out);
        try testMatmulCase(allocator, device, q, sig, k, &arena, kind, 300, 512, 16, false, true, 1, sbase + 7, kind.name(), out);
        try testMatmulCase(allocator, device, q, sig, k, &arena, kind, 197, 512, 33, true, true, 1, sbase + 5, kind.name(), out);
        try testMatmulCase(allocator, device, q, sig, k, &arena, kind, 256, 512, 65, false, true, 1, sbase + 8, kind.name(), out);
        try testMatmulCase(allocator, device, q, sig, k, &arena, kind, 128, 512, 65, false, true, 2, sbase + 9, kind.name(), out);
        try testMatmulCase(allocator, device, q, sig, k, &arena, kind, 128, 512, 16, false, true, 2, sbase + 6, kind.name(), out);
        try testMoeSuiteForKind(allocator, device, q, sig, k, &arena, kind, out);
    }

    // 3. Roofline microbenchmarks across Qwen4-like shapes
    try benchShape(allocator, device, q, sig, k, &arena, .iq4_nl, 2048, 2048, iters, out);
    try benchShape(allocator, device, q, sig, k, &arena, .iq4_xs, 2048, 2048, iters, out);
    try benchShape(allocator, device, q, sig, k, &arena, .q4_k, 2048, 2048, iters, out);
    try benchShape(allocator, device, q, sig, k, &arena, .q5_k, 2048, 2048, iters, out);
    try benchShape(allocator, device, q, sig, k, &arena, .q6_k, 2048, 2048, iters, out);
    try benchShape(allocator, device, q, sig, k, &arena, .q8_0, 2048, 2048, iters, out);
    try benchShape(allocator, device, q, sig, k, &arena, .q4_k, 2048, 6144, iters, out);
    try benchShape(allocator, device, q, sig, k, &arena, .q8_0, 2048, 6144, iters, out);

    const ev_end = ebpf_monitor.readKfdEvictedMs();
    try out.print("[SUMMARY] ggml test suite PASS (kfd_evicted_ms_delta={d})\n", .{ev_end -| ev_start});
    try out.flush();
}
