//! Unified GPU verification & parity test suite for HIX2-KIR FITQ kernels
//! (`fitq2_quant.hsaco`: t2, t2p5, t3, t3p5, t4, t5, t6, and plain8 across quant_a8,
//! gemv_a8, gemv_a8_cta_sk4, gemv_a8_grouped, gemv_a8_cta_sk4_grouped, gemm_a8,
//! gemm_a8_splitk, splitk_reduce, unrot_out, and swiglu_quant_a8).

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const arena_mod = @import("../mem/arena.zig");
const fitq = @import("../loader/fitq.zig");
const types = @import("qwen4/types.zig");
const ebpf_monitor = @import("../sched/ebpf_monitor.zig");

const xs32 = util.common.xs32;
const nowNs = util.common.nowNs;

const ALL_CODES = [_]fitq.CodeType{ .t2, .t2p5, .t3, .t3p5, .t4, .t5, .t6 };

fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn fillRandF16(dst: []u16, seed: u32) void {
    var st: u32 = seed;
    for (dst) |*v| {
        _ = xs32(&st);
        const f: f32 = (@as(f32, @floatFromInt(st & 0xFFFF)) / 65535.0 - 0.5) * 2.0;
        v.* = f32ToF16Bits(f);
    }
}

fn fillRandWords(dst: []u32, seed: u32) void {
    var st: u32 = seed;
    for (dst) |*w| {
        _ = xs32(&st);
        const hi = st;
        _ = xs32(&st);
        w.* = (hi & 0xFFFF0000) | (st >> 16);
    }
}

const CosStats = struct {
    cos: f64,
    rel_l2: f64,
    nan_count: usize,
};

fn computeCosF64(got: []const f64, ref: []const f64) CosStats {
    var dot: f64 = 0.0;
    var gn: f64 = 0.0;
    var rn: f64 = 0.0;
    var err2: f64 = 0.0;
    var nans: usize = 0;
    for (got, ref) |g, r| {
        if (!std.math.isFinite(g) or !std.math.isFinite(r)) {
            nans += 1;
            continue;
        }
        dot += g * r;
        gn += g * g;
        rn += r * r;
        const d = g - r;
        err2 += d * d;
    }
    const denom = @sqrt(gn) * @sqrt(rn);
    const cos = if (denom > 0.0) dot / denom else 0.0;
    const rel = if (rn > 0.0) @sqrt(err2 / rn) else @sqrt(err2);
    return .{ .cos = cos, .rel_l2 = rel, .nan_count = nans };
}

fn f16BitsToF64Slice(allocator: std.mem.Allocator, bits: []const u16) ![]f64 {
    const out = try allocator.alloc(f64, bits.len);
    for (bits, 0..) |b, i| out[i] = @floatCast(fitq.f16ToF32(b));
    return out;
}

fn f32ToF64Slice(allocator: std.mem.Allocator, vals: []const f32) ![]f64 {
    const out = try allocator.alloc(f64, vals.len);
    for (vals, 0..) |v, i| out[i] = @floatCast(v);
    return out;
}

const SyntheticMatrix = struct {
    desc_host: abi.Hix2FitqDesc,
    desc_dev: arena_mod.VramSlice,
    w_unrot_f32: []f32,
    sign_in_words: ?[]u32,
    out_signs_words: ?[]u32,

    fn deinit(self: *const SyntheticMatrix, allocator: std.mem.Allocator) void {
        allocator.free(self.w_unrot_f32);
        if (self.sign_in_words) |s| allocator.free(s);
        if (self.out_signs_words) |s| allocator.free(s);
    }
};

fn buildSyntheticPackedMatrix(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    code_opt: ?fitq.CodeType,
    n_rows: u32,
    k_cols: u32,
    rot_in: u32,
    rot_out: u32,
    seed: u32,
) !SyntheticMatrix {
    const n_tot: usize = @as(usize, n_rows) * k_cols;
    const w_rot = try allocator.alloc(f32, n_tot);
    defer allocator.free(w_rot);

    var sign_in_words: ?[]u32 = null;
    errdefer if (sign_in_words) |s| allocator.free(s);
    var sign_in_va: u64 = 0;
    if (rot_in > 1) {
        const sw = try allocator.alloc(u32, k_cols / 32);
        fillRandWords(sw, seed ^ 0x1111_2222);
        sign_in_words = sw;
        sign_in_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(sw), 64)).va;
    }

    var out_signs_words: ?[]u32 = null;
    errdefer if (out_signs_words) |s| allocator.free(s);
    var out_signs_va: u64 = 0;
    if (rot_out > 1) {
        const ow = try allocator.alloc(u32, (n_rows + 31) / 32);
        fillRandWords(ow, seed ^ 0x3333_4444);
        out_signs_words = ow;
        out_signs_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(ow), 64)).va;
    }

    const eff_sc = try allocator.alloc(f32, n_rows);
    defer allocator.free(eff_sc);
    var st: u32 = seed ^ 0x5555_6666;
    const unit: f32 = 0.0625;
    for (0..n_rows) |r| {
        _ = xs32(&st);
        const srow_f: f32 = 0.5 + (@as(f32, @floatFromInt(st & 0x3FF)) / 1024.0);
        const srow_bits = f32ToF16Bits(srow_f);
        eff_sc[r] = if (code_opt != null) (unit * fitq.f16ToF32(srow_bits)) else (fitq.f16ToF32(srow_bits) / 127.0);
    }
    const eff_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(eff_sc), 64);

    var qdata_va: u64 = 0;
    var code_id: u32 = abi.HIX2_FITQ_CODE_PLAIN8;

    if (code_opt) |code| {
        code_id = @intFromEnum(code);
        const spec = code.spec();
        const nt_n = n_rows / 16;
        const nt_k = k_cols / 16;
        const n_tiles = @as(usize, nt_n) * nt_k;
        const streams = try allocator.alloc(u32, n_tiles * spec.w);
        defer allocator.free(streams);
        fillRandWords(streams, seed ^ 0x7777_8888);

        var q_buf: [256]u8 = undefined;
        for (0..nt_n) |ti| {
            for (0..nt_k) |tj| {
                const t_idx = ti * nt_k + tj;
                const tw = streams[t_idx * spec.w ..][0..spec.w];
                try fitq.decodeTile(code, tw, &q_buf);
                for (0..16) |lr| {
                    const r = ti * 16 + lr;
                    const es = eff_sc[r];
                    for (0..16) |lc| {
                        const c = tj * 16 + lc;
                        w_rot[r * k_cols + c] = (@as(f32, @floatFromInt(q_buf[lr * 16 + lc])) - spec.centreF32()) * es;
                    }
                }
            }
        }
        qdata_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(streams), 64)).va;
    } else {
        const u8_bytes = try allocator.alloc(u8, n_tot);
        defer allocator.free(u8_bytes);
        var pst: u32 = seed ^ 0x9999_AAAA;
        for (0..n_rows) |r| {
            const es = eff_sc[r];
            for (0..k_cols) |c| {
                _ = xs32(&pst);
                const q_u8: u8 = @intCast((pst >> 16) & 0xFF);
                u8_bytes[r * k_cols + c] = q_u8;
                w_rot[r * k_cols + c] = @as(f32, @floatFromInt(@as(i32, q_u8) - 128)) * es;
            }
        }
        qdata_va = (try arena.allocUpload(device, u8_bytes, 64)).va;
    }

    const w_unrot = try allocator.alloc(f32, n_tot);
    errdefer allocator.free(w_unrot);
    try fitq.unrotateMatrixF32(allocator, w_rot, n_rows, k_cols, rot_in, sign_in_words, rot_out, out_signs_words, w_unrot);

    const desc_host = abi.Hix2FitqDesc{
        .qdata_va = qdata_va,
        .eff_scale_va = eff_dev.va,
        .sign_in_va = sign_in_va,
        .out_signs_va = out_signs_va,
        .r_total = n_rows,
        .k_cols = k_cols,
        .code = code_id,
        .rot_in = rot_in,
        .rot_out = rot_out,
        .flags = if (rot_out > 1) abi.HIX2_FITQ_FLAG_OUT_ROT else 0,
        .pad = .{ 0, 0 },
    };
    const desc_dev = try arena.allocUpload(device, std.mem.asBytes(&desc_host), 64);

    return .{
        .desc_host = desc_host,
        .desc_dev = desc_dev,
        .w_unrot_f32 = w_unrot,
        .sign_in_words = sign_in_words,
        .out_signs_words = out_signs_words,
    };
}

fn refGemmMatmulF64(
    allocator: std.mem.Allocator,
    x_f16: []const u16,
    w_f32: []const f32,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
) ![]f64 {
    const out = try allocator.alloc(f64, @as(usize, m_tokens) * n_rows);
    for (0..m_tokens) |m| {
        const xr = x_f16[m * k_cols ..][0..k_cols];
        for (0..n_rows) |r| {
            const wr = w_f32[r * k_cols ..][0..k_cols];
            var acc: f64 = 0.0;
            for (0..k_cols) |c| {
                acc += @as(f64, @floatCast(fitq.f16ToF32(xr[c]))) * @as(f64, @floatCast(wr[c]));
            }
            out[m * n_rows + r] = acc;
        }
    }
    return out;
}

const MatmulMode = enum { gemv, gemv_cta_sk4, gemm, gemm_splitk, gemm_bm16, gemm_bm16_splitk, gemm_bm64, gemm_bm64_splitk };

fn testCodePipelineCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.FitqKernels,
    arena: *arena_mod.VramArena,
    code_opt: ?fitq.CodeType,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
    rot_in: u32,
    rot_out: u32,
    out_f32: bool,
    mode: MatmulMode,
    seed: u32,
    out: anytype,
) !void {
    const mat = try buildSyntheticPackedMatrix(allocator, device, arena, code_opt, n_rows, k_cols, rot_in, rot_out, seed);
    defer mat.deinit(allocator);

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, seed ^ 0xDEAD_BEEF);

    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 128);
    const x_i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 128);
    const x_sc_dev = try arena.alloc(@as(usize, m_tokens) * @sizeOf(f32), 64);
    const x_sum_dev = try arena.alloc(@as(usize, m_tokens) * @sizeOf(i32), 64);

    const q_args = abi.Hix2FitqQuantA8Args{
        .x_va = x_dev.va,
        .sign_in_va = mat.desc_host.sign_in_va,
        .out_i8_va = x_i8_dev.va,
        .out_sc_va = x_sc_dev.va,
        .out_sum_va = x_sum_dev.va,
        .n_rows = m_tokens,
        .k_cols = k_cols,
        .rot_in = rot_in,
        .x_stride = k_cols,
    };
    try device.submitKernel(q, fk.quant_a8, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_args), null);

    const elem_bytes: usize = if (out_f32) @sizeOf(f32) else @sizeOf(u16);
    const out_dev = try arena.alloc(@as(usize, m_tokens) * n_rows * elem_bytes, 256);
    const ck = fk.forCode(mat.desc_host.code);
    const g_r: u32 = (n_rows + 63) / 64;

    switch (mode) {
        .gemv, .gemv_cta_sk4 => {
            const d_args = abi.Hix2FitqGemvA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .x_sum_va = x_sum_dev.va,
                .desc_va = mat.desc_dev.va,
                .router_ids_va = 0,
                .out_va = out_dev.va,
                .m_tokens = m_tokens,
                .out_stride = n_rows,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = @intFromBool(out_f32),
                .use_slc = 1,
            };
            const kern = if (mode == .gemv_cta_sk4) ck.gemv_a8_cta_sk4 else ck.gemv_a8;
            const nt: u32 = if (mode == .gemv_cta_sk4) 256 else 64;
            try device.submitKernel(q, kern, .{ g_r, m_tokens, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&d_args), null);
        },
        .gemm, .gemm_bm16, .gemm_bm64 => {
            const is_bm16 = (mode == .gemm_bm16);
            const is_bm64 = (mode == .gemm_bm64);
            const gx: u32 = if (is_bm16) (m_tokens + 15) / 16 else if (is_bm64) (m_tokens + 63) / 64 else (m_tokens + 31) / 32;
            const gy: u32 = if (is_bm16) (n_rows + 127) / 128 else g_r;
            const mm_args = abi.Hix2FitqGemmA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .x_sum_va = x_sum_dev.va,
                .sorted_ids_va = 0,
                .cta_info_va = 0,
                .num_ctas_va = 0,
                .descs_va = mat.desc_dev.va,
                .out_va = out_dev.va,
                .pairs = m_tokens,
                .x_src_div = 1,
                .out_stride = n_rows,
                .expert_mod = 1,
                .out_f32 = @intFromBool(out_f32),
                .split_k = 0,
            };
            const kern = if (is_bm16) ck.gemm_a8_bm16 else if (is_bm64) ck.gemm_a8_bm64 else ck.gemm_a8;
            const nt: u32 = if (is_bm64) 256 else 128;
            try device.submitKernel(q, kern, .{ gx, gy, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&mm_args), null);
        },
        .gemm_splitk, .gemm_bm16_splitk, .gemm_bm64_splitk => {
            const is_bm16 = (mode == .gemm_bm16_splitk);
            const is_bm64 = (mode == .gemm_bm64_splitk);
            const split_k: u32 = 2;
            const gx: u32 = if (is_bm16) (m_tokens + 15) / 16 else if (is_bm64) (m_tokens + 63) / 64 else (m_tokens + 31) / 32;
            const gy: u32 = if (is_bm16) (n_rows + 127) / 128 else g_r;
            const part_dev = try arena.alloc(@as(usize, split_k) * m_tokens * n_rows * @sizeOf(f32), 256);
            const mm_args = abi.Hix2FitqGemmA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .x_sum_va = x_sum_dev.va,
                .sorted_ids_va = 0,
                .cta_info_va = 0,
                .num_ctas_va = 0,
                .descs_va = mat.desc_dev.va,
                .out_va = part_dev.va,
                .pairs = m_tokens,
                .x_src_div = 1,
                .out_stride = n_rows,
                .expert_mod = 1,
                .out_f32 = 1,
                .split_k = split_k,
            };
            const kern = if (is_bm16) ck.gemm_a8_bm16_splitk else if (is_bm64) ck.gemm_a8_bm64_splitk else ck.gemm_a8_splitk;
            const nt: u32 = if (is_bm64) 256 else 128;
            try device.submitKernel(q, kern, .{ gx, gy, split_k }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&mm_args), null);
            const r_args = abi.Hix2V5SplitKReduceArgs{
                .partial_va = part_dev.va,
                .row_scale_va = mat.desc_host.eff_scale_va,
                .x_sc_va = x_sc_dev.va,
                .out_va = out_dev.va,
                .m_tokens = m_tokens,
                .r_total = n_rows,
                .out_stride = n_rows,
                .split_k = split_k,
                .out_f32 = @intFromBool(out_f32),
                .pad = 0,
            };
            try device.submitKernel(q, fk.splitk_reduce, .{ (n_rows + 255) / 256, m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r_args), null);
        },
    }

    if (rot_out > 1) {
        const u_args = abi.Hix2FitqUnrotOutArgs{
            .y_va = out_dev.va,
            .out_signs_va = mat.desc_host.out_signs_va,
            .descs_va = 0,
            .eids_va = 0,
            .n_rows = m_tokens,
            .n_cols = n_rows,
            .rot_out = rot_out,
            .out_stride = n_rows,
            .expert_mod = 0,
            .is_f32 = @intFromBool(out_f32),
        };
        try device.submitKernel(q, fk.unrot_out, .{ (n_rows + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&u_args), sig);
    } else {
        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
    }
    try device.waitSignal(q, sig, 5_000_000_000);

    const ref_f64 = try refGemmMatmulF64(allocator, x_f16, mat.w_unrot_f32, m_tokens, n_rows, k_cols);
    defer allocator.free(ref_f64);

    const got_f64 = if (out_f32) blk: {
        const got32 = try allocator.alloc(f32, @as(usize, m_tokens) * n_rows);
        defer allocator.free(got32);
        try arena.copyOut(device, std.mem.sliceAsBytes(got32), out_dev);
        break :blk try f32ToF64Slice(allocator, got32);
    } else blk: {
        const got16 = try allocator.alloc(u16, @as(usize, m_tokens) * n_rows);
        defer allocator.free(got16);
        try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
        break :blk try f16BitsToF64Slice(allocator, got16);
    };
    defer allocator.free(got_f64);

    const stats = computeCosF64(got_f64, ref_f64);
    const cname = if (code_opt) |c| c.name() else "plain8";
    if (stats.nan_count != 0 or stats.cos < 0.999 or stats.rel_l2 > 0.05) {
        try out.print("[FAIL] fitq {s} {s} M={d} N={d} K={d} rot=({d},{d}) f32={any}: cos={d:.6} rel={e:.3} nan={d}\n", .{
            cname, @tagName(mode), m_tokens, n_rows, k_cols, rot_in, rot_out, out_f32, stats.cos, stats.rel_l2, stats.nan_count,
        });
        return error.VerificationFailed;
    }
    try out.print("[PASS] fitq {s} {s} (M={d}, N={d}, K={d}, rot={d}/{d}, f32={any}): cos={d:.6} rel={e:.3}\n", .{
        cname, @tagName(mode), m_tokens, n_rows, k_cols, rot_in, rot_out, out_f32, stats.cos, stats.rel_l2,
    });
}

fn testSwigluQuantAndEpMoe(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.FitqKernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    // Verify swiglu_quant_a8 with EP resolution (global n_exp=4, ep_world=2, ep_rank=1 => local experts 1,3)
    const pairs: u32 = 4;
    const inter: u32 = 512;
    const w13_rot_out: u32 = 128;
    const w2_rot_in: u32 = 256;
    const n_exp_global: u32 = 4;
    const ep_world: u32 = 2;
    const ep_rank: u32 = 1;
    const n_exp_local: u32 = n_exp_global / ep_world;

    const gu_f16 = try allocator.alloc(u16, @as(usize, pairs) * 2 * inter);
    defer allocator.free(gu_f16);
    fillRandF16(gu_f16, 0xFACE_0101);
    const gu_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(gu_f16), 128);

    // Pair 0 -> global eid 1 (local 0), Pair 1 -> global eid 2 (remote!), Pair 2 -> global eid 3 (local 1), Pair 3 -> global eid 0 (remote!)
    const rids = [_]i32{ 1, 2, 3, 0 };
    const rids_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&rids), 64);

    var w13_descs_host: [n_exp_local]abi.Hix2FitqDesc = undefined;
    var w2_descs_host: [n_exp_local]abi.Hix2FitqDesc = undefined;
    var osig_list: [n_exp_local][]u32 = undefined;
    var isig_list: [n_exp_local][]u32 = undefined;
    defer for (0..n_exp_local) |e| {
        allocator.free(osig_list[e]);
        allocator.free(isig_list[e]);
    };

    for (0..n_exp_local) |e| {
        osig_list[e] = try allocator.alloc(u32, (2 * inter) / 32);
        fillRandWords(osig_list[e], @intCast(0xAA00 + e * 17));
        const os_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(osig_list[e]), 64)).va;

        isig_list[e] = try allocator.alloc(u32, inter / 32);
        fillRandWords(isig_list[e], @intCast(0xBB00 + e * 29));
        const is_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(isig_list[e]), 64)).va;

        w13_descs_host[e] = std.mem.zeroes(abi.Hix2FitqDesc);
        w13_descs_host[e].r_total = 2 * inter;
        w13_descs_host[e].k_cols = 256;
        w13_descs_host[e].rot_in = 1;
        w13_descs_host[e].rot_out = w13_rot_out;
        w13_descs_host[e].out_signs_va = os_va;

        w2_descs_host[e] = std.mem.zeroes(abi.Hix2FitqDesc);
        w2_descs_host[e].r_total = 256;
        w2_descs_host[e].k_cols = inter;
        w2_descs_host[e].rot_in = w2_rot_in;
        w2_descs_host[e].rot_out = 1;
        w2_descs_host[e].sign_in_va = is_va;
    }

    const w13_descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&w13_descs_host), 64);
    const w2_descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&w2_descs_host), 64);
    const out_i8_dev = try arena.alloc(@as(usize, pairs) * inter, 128);
    const out_sc_dev = try arena.alloc(@as(usize, pairs) * @sizeOf(f32), 64);
    const out_sum_dev = try arena.alloc(@as(usize, pairs) * @sizeOf(i32), 64);

    const ep_mod = n_exp_global | (ep_world << 16) | (ep_rank << 24);
    const sw_args = abi.Hix2FitqSwigluQuantA8Args{
        .gate_up_va = gu_dev.va,
        .w13_descs_va = w13_descs_dev.va,
        .w2_descs_va = w2_descs_dev.va,
        .sorted_ids_va = rids_dev.va,
        .out_i8_va = out_i8_dev.va,
        .out_sc_va = out_sc_dev.va,
        .out_sum_va = out_sum_dev.va,
        .n_pairs = pairs,
        .k_cols = inter,
        .expert_mod = ep_mod,
        .gate_up_stride = 2 * inter,
    };
    try device.submitKernel(q, fk.swiglu_quant_a8, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const gpu_i8 = try allocator.alloc(i8, @as(usize, pairs) * inter);
    defer allocator.free(gpu_i8);
    const gpu_sc = try allocator.alloc(f32, pairs);
    defer allocator.free(gpu_sc);
    const gpu_sum = try allocator.alloc(i32, pairs);
    defer allocator.free(gpu_sum);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_i8), out_i8_dev);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_sc), out_sc_dev);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_sum), out_sum_dev);

    // Remote pairs (1 and 3) must have sc == 0 and sum == 0.
    if (gpu_sc[1] != 0.0 or gpu_sum[1] != 0 or gpu_sc[3] != 0.0 or gpu_sum[3] != 0) {
        try out.print("[FAIL] fitq swiglu EP skip failed: sc={any} sum={any}\n", .{ gpu_sc, gpu_sum });
        return error.VerificationFailed;
    }

    // CPU reference for local pairs 0 (local eid 0) and 2 (local eid 1)
    const g_vec = try allocator.alloc(f64, inter);
    defer allocator.free(g_vec);
    const u_vec = try allocator.alloc(f64, inter);
    defer allocator.free(u_vec);
    const sw_vec = try allocator.alloc(f64, inter);
    defer allocator.free(sw_vec);

    for ([_]usize{ 0, 2 }, 0..) |p, local_e| {
        const gp = gu_f16[p * 2 * inter ..][0..inter];
        const up = gu_f16[p * 2 * inter + inter ..][0..inter];
        for (0..inter) |c| {
            g_vec[c] = @floatCast(fitq.f16ToF32(gp[c]));
            u_vec[c] = @floatCast(fitq.f16ToF32(up[c]));
        }
        try fitq.hadamardBlocksInplaceF64(g_vec, w13_rot_out);
        try fitq.hadamardBlocksInplaceF64(u_vec, w13_rot_out);
        for (0..inter) |c| {
            const gbit = (osig_list[local_e][c >> 5] >> @intCast(c & 31)) & 1;
            if (gbit != 0) g_vec[c] = -g_vec[c];
            const uc = inter + c;
            const ubit = (osig_list[local_e][uc >> 5] >> @intCast(uc & 31)) & 1;
            if (ubit != 0) u_vec[c] = -u_vec[c];
            const gv = g_vec[c];
            const sigv = 1.0 / (1.0 + @exp(-gv));
            var v = (gv * sigv) * u_vec[c];
            const ibit = (isig_list[local_e][c >> 5] >> @intCast(c & 31)) & 1;
            if (ibit != 0) v = -v;
            sw_vec[c] = v;
        }
        try fitq.hadamardBlocksInplaceF64(sw_vec, w2_rot_in);

        const gpu_deq = try allocator.alloc(f64, inter);
        defer allocator.free(gpu_deq);
        for (0..inter) |c| {
            gpu_deq[c] = @as(f64, @floatFromInt(gpu_i8[p * inter + c])) * @as(f64, @floatCast(gpu_sc[p]));
        }
        const st = computeCosF64(gpu_deq, sw_vec);
        if (st.nan_count != 0 or st.cos < 0.999 or st.rel_l2 > 0.05) {
            try out.print("[FAIL] fitq swiglu_quant_a8 pair={d}: cos={d:.6} rel={e:.3}\n", .{ p, st.cos, st.rel_l2 });
            return error.VerificationFailed;
        }
        try out.print("[PASS] fitq swiglu_quant_a8 EP (pair={d}, local_e={d}): cos={d:.6} rel={e:.3}\n", .{ p, local_e, st.cos, st.rel_l2 });
    }
}

pub fn runTestFitq(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const ev_start = ebpf_monitor.readKfdEvictedMs();
    const fk = try types.FitqKernels.load(allocator, io, device, 0, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 256 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    // Test all 7 FITQ trellis codes across GEMV, SK4 GEMV, GEMM, Split-K GEMM, and rotations
    for (ALL_CODES, 0..) |code, ci| {
        const sbase: u32 = 0x4100 + @as(u32, @intCast(ci)) * 32;
        try testCodePipelineCase(allocator, device, q, sig, fk, &arena, code, 1, 256, 256, 256, 128, false, .gemv, sbase + 1, out);
        try testCodePipelineCase(allocator, device, q, sig, fk, &arena, code, 2, 128, 512, 512, 128, false, .gemv_cta_sk4, sbase + 2, out);
        try testCodePipelineCase(allocator, device, q, sig, fk, &arena, code, 16, 256, 256, 256, 128, false, .gemm_bm16, sbase + 3, out);
        try testCodePipelineCase(allocator, device, q, sig, fk, &arena, code, 16, 256, 256, 256, 128, false, .gemm_bm16_splitk, sbase + 5, out);
        try testCodePipelineCase(allocator, device, q, sig, fk, &arena, code, 33, 256, 256, 256, 128, false, .gemm, sbase + 6, out);
        try testCodePipelineCase(allocator, device, q, sig, fk, &arena, code, 19, 256, 512, 256, 128, true, .gemm_splitk, sbase + 4, out);
        try testCodePipelineCase(allocator, device, q, sig, fk, &arena, code, 67, 256, 256, 256, 128, false, .gemm_bm64, sbase + 7, out);
        try testCodePipelineCase(allocator, device, q, sig, fk, &arena, code, 65, 256, 512, 256, 128, true, .gemm_bm64_splitk, sbase + 8, out);
    }

    // Test plain8 including unrotated and K=2048 rotated paths
    try testCodePipelineCase(allocator, device, q, sig, fk, &arena, null, 1, 256, 2048, 2048, 128, false, .gemv, 0x5001, out);
    try testCodePipelineCase(allocator, device, q, sig, fk, &arena, null, 2, 256, 2048, 2048, 128, false, .gemv_cta_sk4, 0x5003, out);
    try testCodePipelineCase(allocator, device, q, sig, fk, &arena, null, 17, 256, 256, 1, 1, true, .gemm_splitk, 0x5002, out);
    try testCodePipelineCase(allocator, device, q, sig, fk, &arena, null, 67, 256, 256, 1, 1, false, .gemm_bm64, 0x5004, out);

    // Test grouped GEMV paths (regular & cta_sk4)
    try testGroupedGemvCase(allocator, device, q, sig, fk, &arena, .t4, false, 0x6001, out);
    try testGroupedGemvCase(allocator, device, q, sig, fk, &arena, .t4, true, 0x6002, out);
    try testGroupedGemvCase(allocator, device, q, sig, fk, &arena, null, false, 0x6003, out);
    try testGroupedGemvCase(allocator, device, q, sig, fk, &arena, null, true, 0x6004, out);

    // Test SwiGLU + FWHT + int8 quant + EP expert resolution
    try testSwigluQuantAndEpMoe(allocator, device, q, sig, fk, &arena, out);

    // Microbenchmarks across FITQ codes (pipelined submit + single waitSignal)
    try benchShape(allocator, device, q, sig, fk, &arena, .t3p5, 2048, 2048, 40, out);
    try benchShape(allocator, device, q, sig, fk, &arena, .t4, 2048, 2048, 40, out);
    try benchShape(allocator, device, q, sig, fk, &arena, .t4, 2048, 6144, 40, out);
    try benchShape(allocator, device, q, sig, fk, &arena, .t5, 2048, 2048, 40, out);
    try benchShape(allocator, device, q, sig, fk, &arena, .t6, 2048, 2048, 40, out);
    try benchShape(allocator, device, q, sig, fk, &arena, null, 2048, 6144, 40, out);

    const ev_end = ebpf_monitor.readKfdEvictedMs();
    try out.print("FITQ kernel suite ALL PASSED (kfd_evicted_ms_delta={d})\n", .{ev_end -| ev_start});
}

fn benchShape(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.FitqKernels,
    arena: *arena_mod.VramArena,
    code_opt: ?fitq.CodeType,
    n_rows: u32,
    k_cols: u32,
    iters: u32,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const mat = try buildSyntheticPackedMatrix(allocator, device, arena, code_opt, n_rows, k_cols, 1, 1, 0xF17C_0001 ^ n_rows ^ k_cols);
    defer mat.deinit(allocator);

    const m_prefill: u32 = 128;
    const x_f16 = try allocator.alloc(u16, @as(usize, m_prefill) * k_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, 0x7711);
    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 128);
    const x_i8_dev = try arena.alloc(@as(usize, m_prefill) * k_cols, 128);
    const x_sc_dev = try arena.alloc(@as(usize, m_prefill) * @sizeOf(f32), 64);
    const x_sum_dev = try arena.alloc(@as(usize, m_prefill) * @sizeOf(i32), 64);
    const out_dev = try arena.alloc(@as(usize, m_prefill) * n_rows * @sizeOf(u16), 256);

    const q_args = abi.Hix2FitqQuantA8Args{
        .x_va = x_dev.va,
        .sign_in_va = 0,
        .out_i8_va = x_i8_dev.va,
        .out_sc_va = x_sc_dev.va,
        .out_sum_va = x_sum_dev.va,
        .n_rows = m_prefill,
        .k_cols = k_cols,
        .rot_in = 1,
        .x_stride = k_cols,
    };
    try device.submitKernel(q, fk.quant_a8, .{ m_prefill, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const ck = fk.forCode(mat.desc_host.code);
    const g_r: u32 = (n_rows + 63) / 64;
    const qdata_bytes: usize = if (code_opt) |c|
        (@as(usize, n_rows / 16) * (k_cols / 16) * c.spec().w * 4)
    else
        @as(usize, n_rows) * k_cols;
    const weight_bytes_f64: f64 = @floatFromInt(qdata_bytes + @as(usize, n_rows) * 4);
    const warmup: u32 = 8;
    const n_it: u32 = @max(iters, 20);

    const d_args = abi.Hix2FitqGemvA8Args{
        .x_i8_va = x_i8_dev.va,
        .x_sc_va = x_sc_dev.va,
        .x_sum_va = x_sum_dev.va,
        .desc_va = mat.desc_dev.va,
        .router_ids_va = 0,
        .out_va = out_dev.va,
        .m_tokens = 1,
        .out_stride = n_rows,
        .expert_mod = 1,
        .x_src_div = 1,
        .out_f32 = 0,
        .use_slc = 1,
    };
    for (0..warmup) |i| {
        const s: ?*hal.Signal = if (i + 1 == warmup) sig else null;
        try device.submitKernel(q, ck.gemv_a8, .{ g_r, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), s);
    }
    try device.waitSignal(q, sig, 5_000_000_000);
    const t0_dec = nowNs();
    for (0..n_it) |i| {
        const s: ?*hal.Signal = if (i + 1 == n_it) sig else null;
        try device.submitKernel(q, ck.gemv_a8, .{ g_r, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), s);
    }
    try device.waitSignal(q, sig, 5_000_000_000);
    const us_dec = @as(f64, @floatFromInt(nowNs() - t0_dec)) / (1000.0 * @as(f64, @floatFromInt(n_it)));
    const bw_dec = (weight_bytes_f64 + @as(f64, @floatFromInt(k_cols))) / (us_dec * 1000.0);

    for (0..warmup) |i| {
        const s: ?*hal.Signal = if (i + 1 == warmup) sig else null;
        try device.submitKernel(q, ck.gemv_a8_cta_sk4, .{ g_r, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), s);
    }
    try device.waitSignal(q, sig, 5_000_000_000);
    const t0_sk4 = nowNs();
    for (0..n_it) |i| {
        const s: ?*hal.Signal = if (i + 1 == n_it) sig else null;
        try device.submitKernel(q, ck.gemv_a8_cta_sk4, .{ g_r, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), s);
    }
    try device.waitSignal(q, sig, 5_000_000_000);
    const us_sk4 = @as(f64, @floatFromInt(nowNs() - t0_sk4)) / (1000.0 * @as(f64, @floatFromInt(n_it)));
    const bw_sk4 = (weight_bytes_f64 + @as(f64, @floatFromInt(k_cols))) / (us_sk4 * 1000.0);

    const g_args = abi.Hix2FitqGemmA8Args{
        .x_i8_va = x_i8_dev.va,
        .x_sc_va = x_sc_dev.va,
        .x_sum_va = x_sum_dev.va,
        .sorted_ids_va = 0,
        .cta_info_va = 0,
        .num_ctas_va = 0,
        .descs_va = mat.desc_dev.va,
        .out_va = out_dev.va,
        .pairs = m_prefill,
        .x_src_div = 1,
        .out_stride = n_rows,
        .expert_mod = 1,
        .out_f32 = 0,
        .split_k = 0,
    };
    const gx: u32 = (m_prefill + 63) / 64;
    for (0..warmup) |i| {
        const s: ?*hal.Signal = if (i + 1 == warmup) sig else null;
        try device.submitKernel(q, ck.gemm_a8_bm64, .{ gx, g_r, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&g_args), s);
    }
    try device.waitSignal(q, sig, 5_000_000_000);
    const t0_gemm = nowNs();
    for (0..n_it) |i| {
        const s: ?*hal.Signal = if (i + 1 == n_it) sig else null;
        try device.submitKernel(q, ck.gemm_a8_bm64, .{ gx, g_r, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&g_args), s);
    }
    try device.waitSignal(q, sig, 5_000_000_000);
    const us_gemm = @as(f64, @floatFromInt(nowNs() - t0_gemm)) / (1000.0 * @as(f64, @floatFromInt(n_it)));
    const tflops_gemm = (2.0 * @as(f64, @floatFromInt(m_prefill)) * @as(f64, @floatFromInt(n_rows)) * @as(f64, @floatFromInt(k_cols))) / (us_gemm * 1e6);

    const cname = if (code_opt) |c| c.name() else "plain8";
    try out.print("[BENCH] fitq_{s} [{d}x{d}] gemv_m1={d:.1}us ({d:.1} GB/s) sk4_m1={d:.1}us ({d:.1} GB/s) gemm_m128={d:.1}us ({d:.2} TFLOPS)\n", .{
        cname, n_rows, k_cols, us_dec, bw_dec, us_sk4, bw_sk4, us_gemm, tflops_gemm,
    });
}

fn testGroupedGemvCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.FitqKernels,
    arena: *arena_mod.VramArena,
    code_opt: ?fitq.CodeType,
    use_sk4: bool,
    seed: u32,
    out: anytype,
) !void {
    const n_exp: u32 = 2;
    const m_tokens: u32 = 2;
    const n_rows: u32 = 128;
    const k_cols: u32 = 256;

    const m0 = try buildSyntheticPackedMatrix(allocator, device, arena, code_opt, n_rows, k_cols, 1, 1, seed);
    defer m0.deinit(allocator);
    const m1 = try buildSyntheticPackedMatrix(allocator, device, arena, code_opt, n_rows, k_cols, 1, 1, seed ^ 0x1020_3040);
    defer m1.deinit(allocator);

    const descs_host = [_]abi.Hix2FitqDesc{ m0.desc_host, m1.desc_host };
    const descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&descs_host), 64);

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, seed ^ 0xBEEF_CAFE);
    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 128);
    const x_i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 128);
    const x_sc_dev = try arena.alloc(@as(usize, m_tokens) * @sizeOf(f32), 64);
    const x_sum_dev = try arena.alloc(@as(usize, m_tokens) * @sizeOf(i32), 64);

    const q_args = abi.Hix2FitqQuantA8Args{
        .x_va = x_dev.va,
        .sign_in_va = 0,
        .out_i8_va = x_i8_dev.va,
        .out_sc_va = x_sc_dev.va,
        .out_sum_va = x_sum_dev.va,
        .n_rows = m_tokens,
        .k_cols = k_cols,
        .rot_in = 1,
        .x_stride = k_cols,
    };
    try device.submitKernel(q, fk.quant_a8, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_args), null);

    var groups: [n_exp]abi.Hix2MoeUniqueGroup = undefined;
    for (0..n_exp) |e| {
        groups[e] = .{ .eid = @intCast(e), .count = 1, .xrow = @splat(0), .out_pid = @splat(0) };
        groups[e].xrow[0] = @intCast(e);
        groups[e].out_pid[0] = @intCast(e);
    }
    const n_uniq_host = [_]u32{n_exp};
    const grp_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&groups), 256);
    const n_uniq_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&n_uniq_host), 64);
    const out_dev = try arena.alloc(@as(usize, m_tokens) * n_rows * @sizeOf(u16), 256);

    const ck = fk.forCode(m0.desc_host.code);
    const g_args = abi.Hix2FitqGemvA8GroupedArgs{
        .x_i8_va = x_i8_dev.va,
        .x_sc_va = x_sc_dev.va,
        .x_sum_va = x_sum_dev.va,
        .desc_va = descs_dev.va,
        .groups_va = grp_dev.va,
        .num_uniq_va = n_uniq_dev.va,
        .out_va = out_dev.va,
        .out_stride = n_rows,
        .out_f32 = 0,
        .use_slc = 1,
        .x_is_pid = 0,
    };
    const kern = if (use_sk4) ck.gemv_a8_cta_sk4_grouped else ck.gemv_a8_grouped;
    const nt: u32 = if (use_sk4) 256 else 64;
    try device.submitKernel(q, kern, .{ (n_rows + 63) / 64, n_exp, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&g_args), null);
    try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
    try device.waitSignal(q, sig, 5_000_000_000);

    const got16 = try allocator.alloc(u16, @as(usize, m_tokens) * n_rows);
    defer allocator.free(got16);
    try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
    const got_f64 = try f16BitsToF64Slice(allocator, got16);
    defer allocator.free(got_f64);

    const ref0 = try refGemmMatmulF64(allocator, x_f16[0..k_cols], m0.w_unrot_f32, 1, n_rows, k_cols);
    defer allocator.free(ref0);
    const ref1 = try refGemmMatmulF64(allocator, x_f16[k_cols .. 2 * k_cols], m1.w_unrot_f32, 1, n_rows, k_cols);
    defer allocator.free(ref1);

    const ref_all = try allocator.alloc(f64, @as(usize, m_tokens) * n_rows);
    defer allocator.free(ref_all);
    @memcpy(ref_all[0..n_rows], ref0);
    @memcpy(ref_all[n_rows .. 2 * n_rows], ref1);

    const st = computeCosF64(got_f64, ref_all);
    const cname = if (code_opt) |c| c.name() else "plain8";
    const mname = if (use_sk4) "gemv_cta_sk4_grouped" else "gemv_grouped";
    if (st.nan_count != 0 or st.cos < 0.999 or st.rel_l2 > 0.05) {
        try out.print("[FAIL] fitq {s} {s}: cos={d:.6} rel={e:.3} nan={d}\n", .{ cname, mname, st.cos, st.rel_l2, st.nan_count });
        return error.VerificationFailed;
    }
    try out.print("[PASS] fitq {s} {s} (M={d}, N={d}, K={d}): cos={d:.6} rel={e:.3}\n", .{ cname, mname, m_tokens, n_rows, k_cols, st.cos, st.rel_l2 });
}
