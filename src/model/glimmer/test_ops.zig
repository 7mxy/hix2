//! GPU-vs-CPU(f64) kernel parity tests (WMMA ON vs WMMA OFF vs FP32 reference)
//! and comprehensive host unit tests for Muse-Glimmer-1.5 & native `fractional_q4`.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const kv_pager = @import("../../mem/kv_pager.zig");
const model_config = @import("../../loader/model_config.zig");
const ggml_quant = @import("../../loader/ggml_quant.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");
const cfgm = @import("config.zig");
const types = @import("types.zig");
const dflash2_mod = @import("dflash2.zig");

const Arena = arena_mod.VramArena;

const Ctx = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const types.Kernels,
    arena: *Arena,
};

fn launch(c: Ctx, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
    try c.device.submitKernel(c.q, kd, grid, block, 0, std.mem.asBytes(&args), c.sig);
    try c.device.waitSignal(c.q, c.sig, 10_000_000_000);
}

fn report(out: anytype, name: []const u8, st: util.common.ErrorStats, tol: f64) !void {
    if (st.exceedsRel(tol)) {
        try out.print("[FAIL] {s}: rel_l2={e:.3} max_abs={e:.3} (tol {e:.1})\n", .{ name, st.rel_l2, st.max_abs, tol });
        try out.flush();
        return error.VerificationFailed;
    }
    try out.print("[PASS] {s}: rel_l2={e:.3} max_abs={e:.3}\n", .{ name, st.rel_l2, st.max_abs });
    try out.flush();
}

fn detF32(seed: u64, idx: usize, amp: f32) f32 {
    var x = seed ^ (@as(u64, idx) *% 0x9e3779b97f4a7c15);
    x ^= x >> 30;
    x *%= 0xbf58476d1ce4e5b9;
    x ^= x >> 27;
    x *%= 0x94d049bb133111eb;
    x ^= x >> 31;
    const u: f32 = @floatFromInt(x & 0xFFFF);
    return ((u / 32767.5) - 1.0) * amp;
}

fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn f16BitsToF64(b: u16) f64 {
    return @floatCast(@as(f16, @bitCast(b)));
}

fn compareF64(got: []const f64, ref: []const f64) util.common.ErrorStats {
    var max_err: f64 = 0.0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var ref_max: f64 = 0.0;
    for (got, ref) |g, r| {
        const d = @abs(g - r);
        if (d > max_err) max_err = d;
        if (@abs(r) > ref_max) ref_max = @abs(r);
        diff_sq += d * d;
        ref_sq += r * r;
    }
    return .{
        .max_abs = max_err,
        .rel_l2 = if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else @sqrt(diff_sq),
        .ref_max_abs = ref_max,
    };
}

/// CPU reference dequantization + matrix multiply for `fractional_q4` (group_size = 256).
fn fq4ReferenceMatmulF64(
    x_f16: []const u16,
    packed_u8: []const u8,
    scale_f16: []const u16,
    offset_f16: []const u16,
    m_tokens: usize,
    n_rows: usize,
    k_cols: usize,
    group_size: usize,
    out_f64: []f64,
) void {
    const n_grp = k_cols / group_size;
    const pk_row_bytes = k_cols / 2;
    for (0..m_tokens) |m| {
        for (0..n_rows) |r| {
            var acc: f64 = 0.0;
            for (0..n_grp) |g| {
                const sc: f64 = f16BitsToF64(scale_f16[r * n_grp + g]);
                const off: f64 = f16BitsToF64(offset_f16[r * n_grp + g]);
                const c0 = g * group_size;
                var col: usize = 0;
                while (col < group_size) : (col += 2) {
                    const pb = packed_u8[r * pk_row_bytes + (c0 + col) / 2];
                    const q0: f64 = @floatFromInt(pb & 0x0F);
                    const q1: f64 = @floatFromInt((pb >> 4) & 0x0F);
                    const w0 = (q0 + off) * sc;
                    const w1 = (q1 + off) * sc;
                    acc += f16BitsToF64(x_f16[m * k_cols + c0 + col]) * w0;
                    acc += f16BitsToF64(x_f16[m * k_cols + c0 + col + 1]) * w1;
                }
            }
            out_f64[m * n_rows + r] = acc;
        }
    }
}

/// CPU emulation of `fq4` quantized INT8 activation + group_sum_x trick:
/// y_g = scale_g * (a_scale * sum(a_k * q_k) + offset_g * sum(x_k))
fn fq4QuantA8GroupSumF64(
    x_f16: []const u16,
    packed_u8: []const u8,
    scale_f16: []const u16,
    offset_f16: []const u16,
    m_tokens: usize,
    n_rows: usize,
    k_cols: usize,
    group_size: usize,
    out_f64: []f64,
) void {
    const n_grp = k_cols / group_size;
    const pk_row_bytes = k_cols / 2;
    for (0..m_tokens) |m| {
        const x_row = x_f16[m * k_cols ..][0..k_cols];
        var amax: f32 = 0.0;
        for (x_row) |xh| {
            const v: f32 = @floatCast(@as(f16, @bitCast(xh)));
            amax = @max(amax, @abs(v));
        }
        const a_sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
        const inv_a: f32 = if (amax > 0.0) 127.0 / amax else 0.0;

        for (0..n_rows) |r| {
            var acc: f64 = 0.0;
            for (0..n_grp) |g| {
                var dot_i32: i32 = 0;
                var gsum_x: f32 = 0.0;
                const c0 = g * group_size;
                var col: usize = 0;
                while (col < group_size) : (col += 2) {
                    const x0: f32 = @floatCast(@as(f16, @bitCast(x_row[c0 + col])));
                    const x1: f32 = @floatCast(@as(f16, @bitCast(x_row[c0 + col + 1])));
                    gsum_x += x0 + x1;
                    const qx0: i32 = @intFromFloat(@round(x0 * inv_a));
                    const qx1: i32 = @intFromFloat(@round(x1 * inv_a));
                    const a0 = std.math.clamp(qx0, -127, 127);
                    const a1 = std.math.clamp(qx1, -127, 127);
                    const pb = packed_u8[r * pk_row_bytes + (c0 + col) / 2];
                    const qw0: i32 = @intCast(pb & 0x0F);
                    const qw1: i32 = @intCast((pb >> 4) & 0x0F);
                    dot_i32 += a0 * qw0 + a1 * qw1;
                }
                const w_sc: f32 = @floatCast(@as(f16, @bitCast(scale_f16[r * n_grp + g])));
                const w_off: f32 = @floatCast(@as(f16, @bitCast(offset_f16[r * n_grp + g])));
                acc += @as(f64, w_sc) * (@as(f64, a_sc) * @as(f64, @floatFromInt(dot_i32)) + @as(f64, w_off) * @as(f64, gsum_x));
            }
            out_f64[m * n_rows + r] = acc;
        }
    }
}

fn testFq4GpuKernels(c: Ctx, wmma_on: bool, out: anytype) !void {
    const M: u32 = 33;
    const N: u32 = 256;
    const K: u32 = 512;
    const GS: u32 = 256;
    const n_grp: usize = K / GS;

    const x_h = try c.allocator.alloc(u16, M * K);
    defer c.allocator.free(x_h);
    const pk_h = try c.allocator.alloc(u8, (N * K) / 2);
    defer c.allocator.free(pk_h);
    const sc_h = try c.allocator.alloc(u16, N * n_grp);
    defer c.allocator.free(sc_h);
    const off_h = try c.allocator.alloc(u16, N * n_grp);
    defer c.allocator.free(off_h);

    for (0..M * K) |i| x_h[i] = f32ToF16Bits(detF32(0x101, i, 1.5));
    for (0..N * n_grp) |i| {
        sc_h[i] = f32ToF16Bits(0.02 + 0.03 * @abs(detF32(0x202, i, 1.0)));
        off_h[i] = f32ToF16Bits(-7.5 + detF32(0x303, i, 1.0));
    }
    for (0..pk_h.len) |i| {
        const q0: u8 = @intCast((i * 7 + 3) & 15);
        const q1: u8 = @intCast((i * 11 + 5) & 15);
        pk_h[i] = q0 | (q1 << 4);
    }

    const x_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_h), 256);
    const pk_sl = try c.arena.allocUpload(c.device, pk_h, 256);
    const sc_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(sc_h), 256);
    const off_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(off_h), 256);

    const xi8_sl = try c.arena.alloc(M * K, 256);
    const xsc_sl = try c.arena.alloc(M * 4, 256);
    const xgs_sl = try c.arena.alloc(M * n_grp * 4, 256);
    const out_nowmma_sl = try c.arena.alloc(M * N * 4, 256);
    const out_wmma_sl = try c.arena.alloc(M * N * 4, 256);
    const out_gemv_sl = try c.arena.alloc(4 * N * 4, 256);
    const ids_h = [_]u32{ 0, 17, 255 };
    const ids_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&ids_h), 256);
    const emb_out_sl = try c.arena.alloc(3 * K * 2, 256);

    // 1) Embed lookup vs exact reference
    try launch(c, c.k.fq4_embed_lookup, .{ 3, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4EmbedLookupArgs{
        .packed_va = pk_sl.va,
        .scale_va = sc_sl.va,
        .offset_va = off_sl.va,
        .ids_va = ids_sl.va,
        .out_va = emb_out_sl.va,
        .vocab_size = N,
        .hidden_size = K,
        .m_tokens = 3,
        .group_size = GS,
        .scale_out = 1.0,
        .pad = 0,
    });
    const emb_gpu = try c.allocator.alloc(u16, 3 * K);
    defer c.allocator.free(emb_gpu);
    try c.device.copyD2H(std.mem.sliceAsBytes(emb_gpu), c.arena.buf, emb_out_sl.offset);
    var emb_ref_f64: [3 * 512]f64 = undefined;
    for (0..3) |ti| {
        const row = ids_h[ti];
        for (0..n_grp) |g| {
            const sc = f16BitsToF64(sc_h[row * n_grp + g]);
            const off = f16BitsToF64(off_h[row * n_grp + g]);
            var col: usize = 0;
            while (col < GS) : (col += 2) {
                const pb = pk_h[row * (K / 2) + (g * GS + col) / 2];
                emb_ref_f64[ti * K + g * GS + col] = (@as(f64, @floatFromInt(pb & 0x0F)) + off) * sc;
                emb_ref_f64[ti * K + g * GS + col + 1] = (@as(f64, @floatFromInt((pb >> 4) & 0x0F)) + off) * sc;
            }
        }
    }
    try report(out, "fq4_embed_lookup", util.common.compareF16VsF64(emb_gpu, &emb_ref_f64), 2.0e-3);

    // 2) Quant a8
    try launch(c, c.k.fq4_quant_a8, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4QuantA8Args{
        .x_va = x_sl.va,
        .out_i8_va = xi8_sl.va,
        .out_sc_va = xsc_sl.va,
        .out_gsum_va = xgs_sl.va,
        .n_rows = M,
        .k_cols = K,
        .x_stride = 0,
        .group_size = GS,
    });

    const ref_f64 = try c.allocator.alloc(f64, M * N);
    defer c.allocator.free(ref_f64);
    fq4ReferenceMatmulF64(x_h, pk_h, sc_h, off_h, M, N, K, GS, ref_f64);

    // 3) GEMV m=4 (sk4)
    try launch(c, c.k.fq4_gemv_a8_cta_sk4, .{ (N + 1) / 2, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemvA8Args{
        .packed_va = pk_sl.va,
        .scale_va = sc_sl.va,
        .offset_va = off_sl.va,
        .x_i8_va = xi8_sl.va,
        .x_sc_va = xsc_sl.va,
        .x_gsum_va = xgs_sl.va,
        .out_va = out_gemv_sl.va,
        .m_tokens = 4,
        .n_rows = N,
        .k_cols = K,
        .out_stride = N,
        .group_size = GS,
        .out_f32 = 1,
        .use_slc = 1,
        .out_mult = 1.0,
    });
    const gemv_f32 = try c.allocator.alloc(f32, 4 * N);
    defer c.allocator.free(gemv_f32);
    try c.device.copyD2H(std.mem.sliceAsBytes(gemv_f32), c.arena.buf, out_gemv_sl.offset);
    try report(out, "fq4_gemv_a8_cta_sk4(m=4)", util.common.compareF32VsF64(gemv_f32, ref_f64[0 .. 4 * N]), 2.5e-2);

    // 4) GEMM WMMA=0 (nowmma) vs reference
    try launch(c, c.k.fq4_gemm_a8_nowmma, .{ (M + 63) / 64, (N + 63) / 64, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
        .packed_va = pk_sl.va,
        .scale_va = sc_sl.va,
        .offset_va = off_sl.va,
        .x_i8_va = xi8_sl.va,
        .x_sc_va = xsc_sl.va,
        .x_gsum_va = xgs_sl.va,
        .out_va = out_nowmma_sl.va,
        .m_tokens = M,
        .n_rows = N,
        .k_cols = K,
        .out_stride = N,
        .group_size = GS,
        .out_f32 = 1,
        .use_slc = 0,
        .out_mult = 1.0,
    });
    const nowmma_f32 = try c.allocator.alloc(f32, M * N);
    defer c.allocator.free(nowmma_f32);
    try c.device.copyD2H(std.mem.sliceAsBytes(nowmma_f32), c.arena.buf, out_nowmma_sl.offset);
    try report(out, "fq4_gemm_a8_nowmma(m=33)", util.common.compareF32VsF64(nowmma_f32, ref_f64), 2.5e-2);

    // 5) On RDNA3 (gfx1100+) when WMMA is enabled: GEMM WMMA=1 vs WMMA=0 AND vs FP32 reference
    if (wmma_on) {
        try launch(c, c.k.fq4_gemm_a8_wmma, .{ (M + 63) / 64, (N + 63) / 64, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
            .packed_va = pk_sl.va,
            .scale_va = sc_sl.va,
            .offset_va = off_sl.va,
            .x_i8_va = xi8_sl.va,
            .x_sc_va = xsc_sl.va,
            .x_gsum_va = xgs_sl.va,
            .out_va = out_wmma_sl.va,
            .m_tokens = M,
            .n_rows = N,
            .k_cols = K,
            .out_stride = N,
            .group_size = GS,
            .out_f32 = 1,
            .use_slc = 0,
            .out_mult = 1.0,
        });
        const wmma_f32 = try c.allocator.alloc(f32, M * N);
        defer c.allocator.free(wmma_f32);
        try c.device.copyD2H(std.mem.sliceAsBytes(wmma_f32), c.arena.buf, out_wmma_sl.offset);
        try report(out, "fq4_gemm_a8_wmma(m=33) vs ref", util.common.compareF32VsF64(wmma_f32, ref_f64), 2.5e-2);
        try report(out, "fq4_gemm_a8 WMMA=1 vs WMMA=0", util.common.compareF32(nowmma_f32, wmma_f32), 1.0e-4);
    } else {
        try out.print("[SKIP] fq4_gemm_a8_wmma (gfxTarget={d} wmma=off)\n", .{c.device.gfxTarget(c.dev_idx)});
        try out.flush();
    }
}

fn testGlimmerOpsGpu(c: Ctx, out: anytype) !void {
    const M: u32 = 4;
    const H: u32 = 256;

    const x_h = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(x_h);
    const w_h = try c.allocator.alloc(f32, H);
    defer c.allocator.free(w_h);
    for (0..M * H) |i| x_h[i] = f32ToF16Bits(detF32(0x701, i, 2.0));
    for (0..H) |i| w_h[i] = 1.0 + detF32(0x702, i, 0.25);

    const x_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_h), 256);
    const w_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w_h), 256);
    const out_sl = try c.arena.alloc(M * H * 2, 256);

    try launch(c, c.k.rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2GlimmerRmsNormArgs{
        .x_va = x_sl.va,
        .w_va = w_sl.va,
        .resid_va = 0,
        .out_va = out_sl.va,
        .m_tokens = M,
        .hidden = H,
        .eps = 1.0e-5,
        .pad = 0,
    });
    const out_gpu = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(out_gpu);
    try c.device.copyD2H(std.mem.sliceAsBytes(out_gpu), c.arena.buf, out_sl.offset);

    const ref = try c.allocator.alloc(f64, M * H);
    defer c.allocator.free(ref);
    for (0..M) |m| {
        var sq: f64 = 0.0;
        for (0..H) |d| {
            const v = f16BitsToF64(x_h[m * H + d]);
            sq += v * v;
        }
        const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(H)) + 1.0e-5);
        for (0..H) |d| {
            ref[m * H + d] = f16BitsToF64(x_h[m * H + d]) * inv * @as(f64, w_h[d]);
        }
    }
    try report(out, "glimmer_rmsnorm_f16", util.common.compareF16VsF64(out_gpu, ref), 3.0e-3);

    // Logit scaling + softcap test
    const N_LOG: u32 = 256;
    const raw_l = try c.allocator.alloc(f32, N_LOG);
    defer c.allocator.free(raw_l);
    const ref_l = try c.allocator.alloc(f64, N_LOG);
    defer c.allocator.free(ref_l);
    const mult: f32 = 0.19611613513818404;
    const cap: f32 = 20.0;
    for (0..N_LOG) |i| {
        const v = detF32(0x888, i, 250.0);
        raw_l[i] = v;
        const scaled = @as(f64, v) * @as(f64, mult);
        ref_l[i] = std.math.tanh(scaled / @as(f64, cap)) * @as(f64, cap);
    }
    const l_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(raw_l), 256);
    try launch(c, c.k.logit_scale_softcap, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2GlimmerLogitScaleSoftcapArgs{
        .logits_va = l_sl.va,
        .n_elems = N_LOG,
        .output_multiplier = mult,
        .softcap = cap,
    });
    const got_l_f32 = try c.allocator.alloc(f32, N_LOG);
    defer c.allocator.free(got_l_f32);
    try c.device.copyD2H(std.mem.sliceAsBytes(got_l_f32), c.arena.buf, l_sl.offset);
    try report(out, "glimmer_logit_scale_softcap_f32", util.common.compareF32VsF64(got_l_f32, ref_l), 1.0e-5);
}

fn testFq4MultiGroupM24(c: Ctx, wmma_on: bool, out: anytype) !void {
    const M: u32 = 24;
    const N: u32 = 256;
    const K: u32 = 4096;
    const GS: u32 = 256;
    const n_grp: usize = K / GS;

    const x_h = try c.allocator.alloc(u16, M * K);
    defer c.allocator.free(x_h);
    const pk_h = try c.allocator.alloc(u8, (N * K) / 2);
    defer c.allocator.free(pk_h);
    const sc_h = try c.allocator.alloc(u16, N * n_grp);
    defer c.allocator.free(sc_h);
    const off_h = try c.allocator.alloc(u16, N * n_grp);
    defer c.allocator.free(off_h);

    for (0..M * K) |i| x_h[i] = f32ToF16Bits(detF32(0x1101, i, 1.5));
    for (0..N * n_grp) |i| {
        sc_h[i] = f32ToF16Bits(0.02 + 0.03 * @abs(detF32(0x1202, i, 1.0)));
        off_h[i] = f32ToF16Bits(-7.5 + detF32(0x1303, i, 1.0));
    }
    for (0..pk_h.len) |i| {
        const q0: u8 = @intCast((i * 5 + 1) & 15);
        const q1: u8 = @intCast((i * 13 + 7) & 15);
        pk_h[i] = q0 | (q1 << 4);
    }

    const x_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_h), 256);
    const pk_sl = try c.arena.allocUpload(c.device, pk_h, 256);
    const sc_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(sc_h), 256);
    const off_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(off_h), 256);

    const xi8_sl = try c.arena.alloc(M * K, 256);
    const xsc_sl = try c.arena.alloc(M * 4, 256);
    const xgs_sl = try c.arena.alloc(M * n_grp * 4, 256);
    const out_nowmma_sl = try c.arena.alloc(M * N * 2, 256);
    const out_wmma_sl = try c.arena.alloc(M * N * 2, 256);

    try launch(c, c.k.fq4_quant_a8, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4QuantA8Args{
        .x_va = x_sl.va,
        .out_i8_va = xi8_sl.va,
        .out_sc_va = xsc_sl.va,
        .out_gsum_va = xgs_sl.va,
        .n_rows = M,
        .k_cols = K,
        .x_stride = 0,
        .group_size = GS,
    });

    try launch(c, c.k.fq4_gemm_a8_nowmma, .{ (M + 63) / 64, (N + 63) / 64, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
        .packed_va = pk_sl.va,
        .scale_va = sc_sl.va,
        .offset_va = off_sl.va,
        .x_i8_va = xi8_sl.va,
        .x_sc_va = xsc_sl.va,
        .x_gsum_va = xgs_sl.va,
        .out_va = out_nowmma_sl.va,
        .m_tokens = M,
        .n_rows = N,
        .k_cols = K,
        .out_stride = N,
        .group_size = GS,
        .out_f32 = 0,
        .use_slc = 0,
        .out_mult = 1.0,
    });
    const nowmma_f16 = try c.allocator.alloc(u16, M * N);
    defer c.allocator.free(nowmma_f16);
    try c.device.copyD2H(std.mem.sliceAsBytes(nowmma_f16), c.arena.buf, out_nowmma_sl.offset);

    if (wmma_on) {
        try launch(c, c.k.fq4_gemm_a8_wmma, .{ (M + 63) / 64, (N + 63) / 64, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
            .packed_va = pk_sl.va,
            .scale_va = sc_sl.va,
            .offset_va = off_sl.va,
            .x_i8_va = xi8_sl.va,
            .x_sc_va = xsc_sl.va,
            .x_gsum_va = xgs_sl.va,
            .out_va = out_wmma_sl.va,
            .m_tokens = M,
            .n_rows = N,
            .k_cols = K,
            .out_stride = N,
            .group_size = GS,
            .out_f32 = 0,
            .use_slc = 0,
            .out_mult = 1.0,
        });
        const wmma_f16 = try c.allocator.alloc(u16, M * N);
        defer c.allocator.free(wmma_f16);
        try c.device.copyD2H(std.mem.sliceAsBytes(wmma_f16), c.arena.buf, out_wmma_sl.offset);

        const nowmma_f32 = try c.allocator.alloc(f32, M * N);
        defer c.allocator.free(nowmma_f32);
        const wmma_f32 = try c.allocator.alloc(f32, M * N);
        defer c.allocator.free(wmma_f32);
        for (0..M * N) |i| {
            nowmma_f32[i] = @floatCast(@as(f16, @bitCast(nowmma_f16[i])));
            wmma_f32[i] = @floatCast(@as(f16, @bitCast(wmma_f16[i])));
        }
        try report(out, "fq4_gemm_a8(m=24,k=4096) WMMA=1 vs WMMA=0", util.common.compareF32(nowmma_f32, wmma_f32), 1.0e-4);
    }
}

fn testGlimmerAttnTiledGpu(c: Ctx, wmma_on: bool, out: anytype) !void {
    const M: u32 = 24;
    const Q_HEADS: u32 = 32;
    const KV_HEADS: u32 = 2;
    const HD: u32 = 128;
    const PAGE_SIZE: u32 = 256;
    const G: u32 = Q_HEADS / KV_HEADS;
    const BQ: u32 = 64 / G;

    const q_h = try c.allocator.alloc(u16, M * Q_HEADS * HD);
    defer c.allocator.free(q_h);
    const gate_h = try c.allocator.alloc(u16, M * Q_HEADS * HD);
    defer c.allocator.free(gate_h);
    const kv_recs: usize = KV_HEADS * PAGE_SIZE;
    const kv_pool_h = try c.allocator.alloc(u16, 2 * kv_recs * HD);
    defer c.allocator.free(kv_pool_h);
    @memset(kv_pool_h, 0);

    for (0..q_h.len) |i| q_h[i] = f32ToF16Bits(detF32(0x2101, i, 1.0));
    for (0..gate_h.len) |i| gate_h[i] = f32ToF16Bits(detF32(0x2202, i, 2.0));
    for (0..M) |t| {
        for (0..KV_HEADS) |kvh| {
            for (0..HD) |d| {
                const k_idx = (kvh * PAGE_SIZE + t) * HD + d;
                const v_idx = kv_recs * HD + k_idx;
                kv_pool_h[k_idx] = f32ToF16Bits(detF32(0x2303, k_idx, 1.0));
                kv_pool_h[v_idx] = f32ToF16Bits(detF32(0x2404, k_idx, 1.0));
            }
        }
    }

    const bt_h = [_]i32{0};
    const q_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_h), 256);
    const gate_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(gate_h), 256);
    const kv_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(kv_pool_h), 256);
    const bt_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&bt_h), 256);
    const out_nowmma_sl = try c.arena.alloc(M * Q_HEADS * HD * 2, 256);
    const out_wmma_sl = try c.arena.alloc(M * Q_HEADS * HD * 2, 256);

    const ref = try c.allocator.alloc(f64, M * Q_HEADS * HD);
    defer c.allocator.free(ref);
    const scores = try c.allocator.alloc(f64, M);
    defer c.allocator.free(scores);
    const inv_sqrt_d: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(HD)));
    for (0..M) |t| {
        for (0..Q_HEADS) |h| {
            const kvh = h / G;
            var mx: f64 = -std.math.inf(f64);
            for (0..t + 1) |kp| {
                var dot: f64 = 0.0;
                for (0..HD) |d| {
                    const qv = f16BitsToF64(q_h[(t * Q_HEADS + h) * HD + d]);
                    const kv = f16BitsToF64(kv_pool_h[(kvh * PAGE_SIZE + kp) * HD + d]);
                    dot += qv * kv;
                }
                scores[kp] = dot * inv_sqrt_d;
                if (scores[kp] > mx) mx = scores[kp];
            }
            var l_sum: f64 = 0.0;
            for (0..t + 1) |kp| {
                scores[kp] = @exp(scores[kp] - mx);
                l_sum += scores[kp];
            }
            for (0..HD) |d| {
                var acc: f64 = 0.0;
                for (0..t + 1) |kp| {
                    const vv = f16BitsToF64(kv_pool_h[kv_recs * HD + (kvh * PAGE_SIZE + kp) * HD + d]);
                    acc += scores[kp] * vv;
                }
                const g_val = f16BitsToF64(gate_h[(t * Q_HEADS + h) * HD + d]);
                const sig = 1.0 / (1.0 + @exp(-g_val));
                ref[(t * Q_HEADS + h) * HD + d] = (acc / l_sum) * sig;
            }
        }
    }

    var args = abi.Hix2GlimmerAttnArgs{
        .q_va = q_sl.va,
        .kv_pool_va = kv_sl.va,
        .gate_va = gate_sl.va,
        .out_va = out_nowmma_sl.va,
        .block_table_va = bt_sl.va,
        .partial_va = 0,
        .batch_bt_va = 0,
        .batch_pos_va = 0,
        .page_size = PAGE_SIZE,
        .start_pos = 0,
        .n_q = Q_HEADS,
        .n_kv = KV_HEADS,
        .head_dim = HD,
        .window = 2048,
        .m_tokens = M,
        .n_splits = 1,
        .kv_mode = 0,
        .kv_ring_slots = 0,
    };
    try launch(c, c.k.attn_tiled_nowmma_f16, .{ (M + BQ - 1) / BQ, KV_HEADS, 1 }, .{ 256, 1, 1 }, args);
    const got_nowmma = try c.allocator.alloc(u16, M * Q_HEADS * HD);
    defer c.allocator.free(got_nowmma);
    try c.device.copyD2H(std.mem.sliceAsBytes(got_nowmma), c.arena.buf, out_nowmma_sl.offset);
    try report(out, "glimmer_attn_tiled_nowmma_f16(m=24)", util.common.compareF16VsF64(got_nowmma, ref), 3.0e-3);

    if (wmma_on) {
        args.out_va = out_wmma_sl.va;
        try launch(c, c.k.attn_tiled_f16, .{ (M + BQ - 1) / BQ, KV_HEADS, 1 }, .{ 256, 1, 1 }, args);
        const got_wmma = try c.allocator.alloc(u16, M * Q_HEADS * HD);
        defer c.allocator.free(got_wmma);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_wmma), c.arena.buf, out_wmma_sl.offset);
        try report(out, "glimmer_attn_tiled_f16(m=24)", util.common.compareF16VsF64(got_wmma, ref), 3.0e-3);
    }
}

pub fn runTestGlimmer(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    wmma_mode: util.common.WmmaMode,
    out: anytype,
) !void {
    const dev_idx: u32 = if (topo.num_gpus > 0) topo.gpus[0].dev_idx else 0;
    const gfx_target = device.gfxTarget(dev_idx);
    const wmma_on = try cfgm.resolveWmmaEnabled(gfx_target, wmma_mode);
    try out.print("[glimmer-test] gfxTarget={d} wmma_mode={s} wmma_enabled={}\n", .{ gfx_target, @tagName(wmma_mode), wmma_on });
    try out.flush();
    const k = try types.loadKernels(allocator, io, device, dev_idx, hsaco_dir, false, false, false, false);
    var arena = try Arena.init(device, dev_idx, 128 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const c = Ctx{
        .allocator = allocator,
        .device = device,
        .dev_idx = dev_idx,
        .q = q,
        .sig = sig,
        .k = &k,
        .arena = &arena,
    };
    try testFq4GpuKernels(c, wmma_on, out);
    try testFq4MultiGroupM24(c, wmma_on, out);
    try testGlimmerOpsGpu(c, out);
    try testGlimmerAttnTiledGpu(c, wmma_on, out);
}

// ---------------------------------------------------------------------------
// Comprehensive Host Unit Tests (no GPU required)
// ---------------------------------------------------------------------------

test "fq4 group-sum INT8 activation trick matches exact (q + offset)*scale matmul within INT8 quantization error" {
    const M: usize = 3;
    const N: usize = 16;
    const K: usize = 512;
    const GS: usize = 256;
    const n_grp = K / GS;

    var x_h: [M * K]u16 = undefined;
    var pk: [(N * K) / 2]u8 = undefined;
    var sc: [N * n_grp]u16 = undefined;
    var off: [N * n_grp]u16 = undefined;

    for (0..M * K) |i| x_h[i] = f32ToF16Bits(detF32(0x42, i, 2.0));
    for (0..N * n_grp) |i| {
        sc[i] = f32ToF16Bits(0.02 + 0.02 * @abs(detF32(0x43, i, 1.0)));
        off[i] = f32ToF16Bits(-7.5 + detF32(0x44, i, 0.5));
    }
    for (0..pk.len) |i| {
        const q0: u8 = @intCast((i * 5 + 1) & 15);
        const q1: u8 = @intCast((i * 13 + 7) & 15);
        pk[i] = q0 | (q1 << 4);
    }

    var ref_out: [M * N]f64 = undefined;
    var a8_out: [M * N]f64 = undefined;
    fq4ReferenceMatmulF64(&x_h, &pk, &sc, &off, M, N, K, GS, &ref_out);
    fq4QuantA8GroupSumF64(&x_h, &pk, &sc, &off, M, N, K, GS, &a8_out);

    const stats = compareF64(&a8_out, &ref_out);
    try std.testing.expect(!stats.exceedsRel(2.0e-2));
}

test "Muse-Glimmer-1.5 logit output_multiplier and final_logit_softcapping math" {
    const mult: f64 = 0.19611613513818404;
    const cap: f64 = 20.0;
    const raw: f64 = 1000.0;
    const scaled = raw * mult;
    const capped = std.math.tanh(scaled / cap) * cap;
    try std.testing.expect(capped < cap + 1.0e-6 and capped > 19.999);
    const small: f64 = 1.0;
    const capped_small = std.math.tanh((small * mult) / cap) * cap;
    try std.testing.expectApproxEqAbs(small * mult, capped_small, 1.0e-4);
}

test "Muse-Glimmer-1.5 hybrid KV footprint and GLP VRAM preflight across context tiers" {
    const mc = model_config.defaultsForArch(.muse_glimmer);
    var mc_fq4 = mc;
    mc_fq4.quant_format = .fractional_q4;

    const kv_64k = types.estimateKvBytes(&mc_fq4, .int8_per32, 65_536, 1);
    const kv_128k = types.estimateKvBytes(&mc_fq4, .int8_per32, 131_072, 1);
    const kv_200k = types.estimateKvBytes(&mc_fq4, .int8_per32, 200_000, 1);
    const kv_262k = types.estimateKvBytes(&mc_fq4, .int8_per32, 262_144, 1);
    const kv_1m = types.estimateKvBytes(&mc_fq4, .int8_per32, 1_048_576, 1);

    // SWA-2048 stays constant across 64K..1M while 13 global layers scale linearly.
    try std.testing.expectEqual(kv_64k.swa_bytes, kv_262k.swa_bytes);
    try std.testing.expectEqual(kv_262k.swa_bytes, kv_1m.swa_bytes);
    try std.testing.expectEqual(kv_64k.global_blocks * 2, kv_128k.global_blocks);
    try std.testing.expectEqual(
        kv_64k.global_bytes + kv_64k.global_blocks * kv_64k.global_per_block_bytes,
        kv_128k.global_bytes,
    );
    try std.testing.expect(kv_200k.global_bytes > kv_128k.global_bytes);

    // With DFlash-2 (~1.63 GiB) + GLP steering (~8 MiB), 262K INT8_PER32 fits comfortably inside 24 GiB.
    const br = types.estimateVramBreakdown(&mc_fq4, null, false, 1630 * 1024 * 1024, .{
        .max_seq_len = 262_144,
        .max_chunk = 512,
        .max_active_seqs = 1,
        .kv_mode = .int8_per32,
        .steer_file = "/tmp/dummy_steer.glp",
    });
    try std.testing.expect(br.steer_bytes > 0);
    try std.testing.expect(br.total_bytes < 20 * @as(u64, 1024 * 1024 * 1024));
}

test "Muse-Glimmer-1.5 DFlash-2 block_size=16 constants and selector constraints" {
    try std.testing.expectEqual(@as(usize, 15), dflash2_mod.MAX_GLIMMER_DFLASH2_DRAFT);
    try std.testing.expectEqual(@as(usize, 16), dflash2_mod.MAX_GLIMMER_DFLASH2_VERIFY);
    try std.testing.expectEqual(@as(usize, 16), dflash2_mod.MAX_TOPK);
}

test "glpHookTable suppresses next layer norm fusion and supports all 3 hook points" {
    const mc = model_config.defaultsForArch(.muse_glimmer);
    const tbl = types.glpHookTable(&mc);
    try std.testing.expect(tbl.suppresses_next_layer_norm_fuse);
    try std.testing.expectEqual(@as(u32, 1), tbl.hc_count);
    try std.testing.expect((tbl.supported_hooks_mask & glp.HookPoint.residual_stream_post_layer.bit()) != 0);
    try std.testing.expect((tbl.supported_hooks_mask & glp.HookPoint.attn_out_pre_residual.bit()) != 0);
    try std.testing.expect((tbl.supported_hooks_mask & glp.HookPoint.ffn_out_pre_residual.bit()) != 0);
    const max_glp_vram = glp_runtime.estimateMaxDeviceVramBytes(mc.num_hidden_layers, mc.hidden_size, 1);
    try std.testing.expect(max_glp_vram > 0 and max_glp_vram < 1024 * 1024 * 1024);
}
