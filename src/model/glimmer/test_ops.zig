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
const fq4_layout = @import("../../loader/fq4_layout.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");
const cfgm = @import("config.zig");
const types = @import("types.zig");
const dflash2_mod = @import("dflash2.zig");
const solospec_mod = @import("solospec.zig");
const spec = @import("../../spec/spec.zig");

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
        .layout = 0,
        .split_k = 1,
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
        .layout = 0,
        .split_k = 1,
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
            .layout = 0,
            .split_k = 1,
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

    // 6) Coalesced ktile32 layout (GEMV, nowmma GEMM, and WMMA 64x128 GEMM)
    const k32_desc = try fq4_layout.allocUploadKTile32(
        c.allocator,
        c.device,
        c.arena,
        pk_h,
        std.mem.sliceAsBytes(sc_h),
        std.mem.sliceAsBytes(off_h),
        N,
        K,
        GS,
        256,
    );
    try launch(c, c.k.fq4_gemv_a8_k32, .{ N / 32, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemvA8Args{
        .packed_va = k32_desc.packed_va,
        .scale_va = k32_desc.scale_va,
        .offset_va = k32_desc.offset_va,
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
        .layout = k32_desc.layout,
        .split_k = 1,
    });
    try c.device.copyD2H(std.mem.sliceAsBytes(gemv_f32), c.arena.buf, out_gemv_sl.offset);
    try report(out, "fq4_gemv_a8_k32(m=4)", util.common.compareF32VsF64(gemv_f32, ref_f64[0 .. 4 * N]), 2.5e-2);

    try launch(c, c.k.fq4_gemm_a8_nowmma_k32, .{ (M + 63) / 64, (N + 63) / 64, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
        .packed_va = k32_desc.packed_va,
        .scale_va = k32_desc.scale_va,
        .offset_va = k32_desc.offset_va,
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
        .use_slc = 1,
        .out_mult = 1.0,
        .layout = k32_desc.layout,
        .split_k = 1,
    });
    try c.device.copyD2H(std.mem.sliceAsBytes(nowmma_f32), c.arena.buf, out_nowmma_sl.offset);
    try report(out, "fq4_gemm_a8_nowmma_k32(m=33)", util.common.compareF32VsF64(nowmma_f32, ref_f64), 2.5e-2);

    if (wmma_on) {
        const tm = (M + 63) / 64;
        const tn = (N + 127) / 128;
        try launch(c, c.k.fq4_gemm_a8_wmma_k32, .{ tm * tn, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
            .packed_va = k32_desc.packed_va,
            .scale_va = k32_desc.scale_va,
            .offset_va = k32_desc.offset_va,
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
            .use_slc = 1,
            .out_mult = 1.0,
            .layout = k32_desc.layout,
            .split_k = 1,
        });
        const wmma_f32 = try c.allocator.alloc(f32, M * N);
        defer c.allocator.free(wmma_f32);
        try c.device.copyD2H(std.mem.sliceAsBytes(wmma_f32), c.arena.buf, out_wmma_sl.offset);
        try report(out, "fq4_gemm_a8_wmma_k32(m=33) vs ref", util.common.compareF32VsF64(wmma_f32, ref_f64), 2.5e-2);
        try report(out, "fq4_gemm_a8_k32 WMMA=1 vs WMMA=0", util.common.compareF32(nowmma_f32, wmma_f32), 1.0e-4);

        const tm128 = (M + 127) / 128;
        const tn128 = (N + 127) / 128;
        try launch(c, c.k.fq4_gemm_a8_wmma_128x128_k32, .{ tm128 * tn128, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
            .packed_va = k32_desc.packed_va,
            .scale_va = k32_desc.scale_va,
            .offset_va = k32_desc.offset_va,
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
            .layout = k32_desc.layout,
            .split_k = 1,
        });
        try c.device.copyD2H(std.mem.sliceAsBytes(wmma_f32), c.arena.buf, out_wmma_sl.offset);
        try report(out, "fq4_gemm_a8_wmma_128x128_k32(m=33) vs ref", util.common.compareF32VsF64(wmma_f32, ref_f64), 2.5e-2);
        try report(out, "fq4_gemm_a8_128x128_k32 WMMA=1 vs WMMA=0", util.common.compareF32(nowmma_f32, wmma_f32), 1.0e-4);
    }

    // 7) Specialized M=16 ktile32 verify kernels (single + multi4)
    const M16: u32 = 16;
    const m16_nowmma_sl = try c.arena.alloc(M16 * N * 4, 256);
    const m16_wmma_sl = try c.arena.alloc(M16 * N * 4, 256);
    try launch(c, c.k.fq4_gemm_a8_nowmma_m16_k32, .{ N / 32, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
        .packed_va = k32_desc.packed_va,
        .scale_va = k32_desc.scale_va,
        .offset_va = k32_desc.offset_va,
        .x_i8_va = xi8_sl.va,
        .x_sc_va = xsc_sl.va,
        .x_gsum_va = xgs_sl.va,
        .out_va = m16_nowmma_sl.va,
        .m_tokens = M16,
        .n_rows = N,
        .k_cols = K,
        .out_stride = N,
        .group_size = GS,
        .out_f32 = 1,
        .use_slc = 0,
        .out_mult = 1.0,
        .layout = k32_desc.layout,
        .split_k = 1,
    });
    const m16_nowmma_f32 = try c.allocator.alloc(f32, M16 * N);
    defer c.allocator.free(m16_nowmma_f32);
    try c.device.copyD2H(std.mem.sliceAsBytes(m16_nowmma_f32), c.arena.buf, m16_nowmma_sl.offset);
    try report(out, "fq4_gemm_a8_nowmma_m16_k32(m=16)", util.common.compareF32VsF64(m16_nowmma_f32, ref_f64[0 .. M16 * N]), 2.5e-2);

    if (wmma_on) {
        try launch(c, c.k.fq4_gemm_a8_wmma_m16_k32, .{ N / 32, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
            .packed_va = k32_desc.packed_va,
            .scale_va = k32_desc.scale_va,
            .offset_va = k32_desc.offset_va,
            .x_i8_va = xi8_sl.va,
            .x_sc_va = xsc_sl.va,
            .x_gsum_va = xgs_sl.va,
            .out_va = m16_wmma_sl.va,
            .m_tokens = M16,
            .n_rows = N,
            .k_cols = K,
            .out_stride = N,
            .group_size = GS,
            .out_f32 = 1,
            .use_slc = 0,
            .out_mult = 1.0,
            .layout = k32_desc.layout,
            .split_k = 1,
        });
        const m16_wmma_f32 = try c.allocator.alloc(f32, M16 * N);
        defer c.allocator.free(m16_wmma_f32);
        try c.device.copyD2H(std.mem.sliceAsBytes(m16_wmma_f32), c.arena.buf, m16_wmma_sl.offset);
        try report(out, "fq4_gemm_a8_wmma_m16_k32(m=16) vs ref", util.common.compareF32VsF64(m16_wmma_f32, ref_f64[0 .. M16 * N]), 2.5e-2);
        try report(out, "fq4_gemm_a8_m16_k32 WMMA=1 vs WMMA=0", util.common.compareF32(m16_nowmma_f32, m16_wmma_f32), 1.0e-4);
    }

    // Multi4 check splitting N=256 into [128, 32, 32, 64] (t32=[4, 1, 1, 2])
    const sub_t32 = [_]u32{ 4, 1, 1, 2 };
    const sub_off_t32 = [_]u32{ 0, 4, 5, 6 };
    var multi_out_sls: [4]arena_mod.VramSlice = undefined;
    var multi_args = abi.Hix2Fq4Multi4Args{
        .packed_va = .{ 0, 0, 0, 0 },
        .scale_va = .{ 0, 0, 0, 0 },
        .offset_va = .{ 0, 0, 0, 0 },
        .out_va = .{ 0, 0, 0, 0 },
        .t32_end = .{ 4, 5, 6, 8 },
        .x_i8_va = xi8_sl.va,
        .x_sc_va = xsc_sl.va,
        .x_gsum_va = xgs_sl.va,
        .m_tokens = M16,
        .k_cols = K,
        .group_size = GS,
        .out_f32 = 1,
        .use_slc = 0,
        .out_mult = 1.0,
    };
    const t32_pk_stride: u64 = @as(u64, n_grp) * 256 * 16;
    const t32_mt_stride: u64 = @as(u64, n_grp) * 32 * 2;
    for (0..4) |mi| {
        const rows_m = sub_t32[mi] * 32;
        multi_out_sls[mi] = try c.arena.alloc(M * rows_m * 4, 256);
        multi_args.packed_va[mi] = k32_desc.packed_va + @as(u64, sub_off_t32[mi]) * t32_pk_stride;
        multi_args.scale_va[mi] = k32_desc.scale_va + @as(u64, sub_off_t32[mi]) * t32_mt_stride;
        multi_args.offset_va[mi] = k32_desc.offset_va + @as(u64, sub_off_t32[mi]) * t32_mt_stride;
        multi_args.out_va[mi] = multi_out_sls[mi].va;
    }
    const multi_m16_kern = if (wmma_on) c.k.fq4_gemm_a8_wmma_m16_multi4_k32 else c.k.fq4_gemm_a8_nowmma_m16_multi4_k32;
    try launch(c, multi_m16_kern, .{ 8, 1, 1 }, .{ 256, 1, 1 }, multi_args);
    for (0..4) |mi| {
        const rows_m: usize = sub_t32[mi] * 32;
        const row0: usize = sub_off_t32[mi] * 32;
        const got_sub = try c.allocator.alloc(f32, M16 * rows_m);
        defer c.allocator.free(got_sub);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_sub), c.arena.buf, multi_out_sls[mi].offset);
        for (0..M16) |ti| {
            for (0..rows_m) |r| {
                const diff = @abs(got_sub[ti * rows_m + r] - m16_nowmma_f32[ti * N + row0 + r]);
                if (diff > 1.0e-3) return error.GpuParityFailed;
            }
        }
    }
    try out.print("[PASS] fq4_gemm_a8_m16_multi4_k32(m=16) exact 4-matrix match\n", .{});
    try out.flush();

    // Multi4 m=33 prefill GEMM check
    multi_args.m_tokens = M;
    const multi_pf_kern = if (wmma_on) c.k.fq4_gemm_a8_wmma_multi4_k32 else c.k.fq4_gemm_a8_nowmma_multi4_k32;
    const multi_pf_grid: [3]u32 = if (wmma_on)
        .{ ((M + 63) / 64) * ((8 + 3) / 4), 1, 1 }
    else
        .{ (M + 63) / 64, (8 + 1) / 2, 1 };
    try launch(c, multi_pf_kern, multi_pf_grid, .{ 256, 1, 1 }, multi_args);
    for (0..4) |mi| {
        const rows_m: usize = sub_t32[mi] * 32;
        const row0: usize = sub_off_t32[mi] * 32;
        const got_sub = try c.allocator.alloc(f32, M * rows_m);
        defer c.allocator.free(got_sub);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_sub), c.arena.buf, multi_out_sls[mi].offset);
        for (0..M) |ti| {
            for (0..rows_m) |r| {
                const diff = @abs(got_sub[ti * rows_m + r] - nowmma_f32[ti * N + row0 + r]);
                if (diff > 1.0e-3) return error.GpuParityFailed;
            }
        }
    }
    try out.print("[PASS] fq4_gemm_a8_multi4_k32(m=33) exact 4-matrix match\n", .{});
    try out.flush();

    // Multi4 m=4 GEMV check
    multi_args.m_tokens = 4;
    try launch(c, c.k.fq4_gemv_a8_multi4_k32, .{ 8, 1, 1 }, .{ 256, 1, 1 }, multi_args);
    for (0..4) |mi| {
        const rows_m: usize = sub_t32[mi] * 32;
        const row0: usize = sub_off_t32[mi] * 32;
        const got_sub = try c.allocator.alloc(f32, 4 * rows_m);
        defer c.allocator.free(got_sub);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_sub), c.arena.buf, multi_out_sls[mi].offset);
        for (0..4) |ti| {
            for (0..rows_m) |r| {
                const diff = @abs(got_sub[ti * rows_m + r] - gemv_f32[ti * N + row0 + r]);
                if (diff > 1.0e-3) return error.GpuParityFailed;
            }
        }
    }
    try out.print("[PASS] fq4_gemv_a8_multi4_k32(m=4) exact 4-matrix match\n", .{});
    try out.flush();

    // 8) Fused RMSNorm+Quant, PostAddRmsNorm+Quant, SwiGLU+Quant parity vs unfused
    const f_i8 = try c.arena.alloc(M16 * K, 256);
    const f_sc = try c.arena.alloc(M16 * 4, 256);
    const f_gs = try c.arena.alloc(M16 * n_grp * 4, 256);
    const u_f16 = try c.arena.alloc(M16 * K * 2, 256);
    const u_i8 = try c.arena.alloc(M16 * K, 256);
    const u_sc = try c.arena.alloc(M16 * 4, 256);
    const u_gs = try c.arena.alloc(M16 * n_grp * 4, 256);
    const nw_h = try c.allocator.alloc(f32, K);
    defer c.allocator.free(nw_h);
    for (0..K) |i| nw_h[i] = 1.0 + detF32(0x901, i, 0.25);
    const nw_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(nw_h), 256);

    try launch(c, c.k.rmsnorm, .{ M16, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2GlimmerRmsNormArgs{
        .x_va = x_sl.va,
        .w_va = nw_sl.va,
        .resid_va = 0,
        .out_va = u_f16.va,
        .m_tokens = M16,
        .hidden = K,
        .eps = 1e-5,
        .pad = 0,
    });
    try launch(c, c.k.fq4_quant_a8, .{ M16, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4QuantA8Args{
        .x_va = u_f16.va,
        .out_i8_va = u_i8.va,
        .out_sc_va = u_sc.va,
        .out_gsum_va = u_gs.va,
        .n_rows = M16,
        .k_cols = K,
        .x_stride = 0,
        .group_size = GS,
    });
    try launch(c, c.k.rmsnorm_quant_fq4, .{ M16, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2GlimmerRmsNormQuantArgs{
        .x_va = x_sl.va,
        .w_va = nw_sl.va,
        .out_i8_va = f_i8.va,
        .out_sc_va = f_sc.va,
        .out_gsum_va = f_gs.va,
        .m_tokens = M16,
        .hidden = K,
        .eps = 1e-5,
        .pad = 0,
    });
    // Compare via GEMM output so ±1 ULP rounding around half-even is evaluated in output space
    try launch(c, c.k.fq4_gemm_a8_nowmma_m16_k32, .{ N / 32, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
        .packed_va = k32_desc.packed_va,
        .scale_va = k32_desc.scale_va,
        .offset_va = k32_desc.offset_va,
        .x_i8_va = u_i8.va,
        .x_sc_va = u_sc.va,
        .x_gsum_va = u_gs.va,
        .out_va = m16_nowmma_sl.va,
        .m_tokens = M16,
        .n_rows = N,
        .k_cols = K,
        .out_stride = N,
        .group_size = GS,
        .out_f32 = 1,
        .use_slc = 0,
        .out_mult = 1.0,
        .layout = k32_desc.layout,
        .split_k = 1,
    });
    try launch(c, c.k.fq4_gemm_a8_nowmma_m16_k32, .{ N / 32, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
        .packed_va = k32_desc.packed_va,
        .scale_va = k32_desc.scale_va,
        .offset_va = k32_desc.offset_va,
        .x_i8_va = f_i8.va,
        .x_sc_va = f_sc.va,
        .x_gsum_va = f_gs.va,
        .out_va = m16_wmma_sl.va,
        .m_tokens = M16,
        .n_rows = N,
        .k_cols = K,
        .out_stride = N,
        .group_size = GS,
        .out_f32 = 1,
        .use_slc = 0,
        .out_mult = 1.0,
        .layout = k32_desc.layout,
        .split_k = 1,
    });
    const unfused_f32 = try c.allocator.alloc(f32, M16 * N);
    defer c.allocator.free(unfused_f32);
    const fused_f32 = try c.allocator.alloc(f32, M16 * N);
    defer c.allocator.free(fused_f32);
    try c.device.copyD2H(std.mem.sliceAsBytes(unfused_f32), c.arena.buf, m16_nowmma_sl.offset);
    try c.device.copyD2H(std.mem.sliceAsBytes(fused_f32), c.arena.buf, m16_wmma_sl.offset);
    const u_sc_h = try c.allocator.alloc(f32, M16);
    defer c.allocator.free(u_sc_h);
    const f_sc_h = try c.allocator.alloc(f32, M16);
    defer c.allocator.free(f_sc_h);
    try c.device.copyD2H(std.mem.sliceAsBytes(u_sc_h), c.arena.buf, u_sc.offset);
    try c.device.copyD2H(std.mem.sliceAsBytes(f_sc_h), c.arena.buf, f_sc.offset);
    try report(out, "glimmer_rmsnorm_quant_fq4 act_sc", util.common.compareF32(u_sc_h, f_sc_h), 1.0e-3);
    try report(out, "glimmer_rmsnorm_quant_fq4 vs unfused", util.common.compareF32(unfused_f32, fused_f32), 1.2e-2);

    // SwiGLU+Quant parity (using x_sl as gate and x_sl as up)
    try launch(c, c.k.swiglu_quant_fq4, .{ M16, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2GlimmerSwigluQuantArgs{
        .gate_va = x_sl.va,
        .up_va = x_sl.va,
        .out_i8_va = f_i8.va,
        .out_sc_va = f_sc.va,
        .out_gsum_va = f_gs.va,
        .m_tokens = M16,
        .hidden = K,
    });
    try launch(c, c.k.swiglu, .{ (M16 * K + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2GlimmerSwigluArgs{
        .gate_va = x_sl.va,
        .up_va = x_sl.va,
        .out_va = u_f16.va,
        .n = M16 * K,
    });
    try launch(c, c.k.fq4_quant_a8, .{ M16, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4QuantA8Args{
        .x_va = u_f16.va,
        .out_i8_va = u_i8.va,
        .out_sc_va = u_sc.va,
        .out_gsum_va = u_gs.va,
        .n_rows = M16,
        .k_cols = K,
        .x_stride = 0,
        .group_size = GS,
    });
    try launch(c, c.k.fq4_gemm_a8_nowmma_m16_k32, .{ N / 32, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
        .packed_va = k32_desc.packed_va,
        .scale_va = k32_desc.scale_va,
        .offset_va = k32_desc.offset_va,
        .x_i8_va = u_i8.va,
        .x_sc_va = u_sc.va,
        .x_gsum_va = u_gs.va,
        .out_va = m16_nowmma_sl.va,
        .m_tokens = M16,
        .n_rows = N,
        .k_cols = K,
        .out_stride = N,
        .group_size = GS,
        .out_f32 = 1,
        .use_slc = 0,
        .out_mult = 1.0,
        .layout = k32_desc.layout,
        .split_k = 1,
    });
    try launch(c, c.k.fq4_gemm_a8_nowmma_m16_k32, .{ N / 32, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
        .packed_va = k32_desc.packed_va,
        .scale_va = k32_desc.scale_va,
        .offset_va = k32_desc.offset_va,
        .x_i8_va = f_i8.va,
        .x_sc_va = f_sc.va,
        .x_gsum_va = f_gs.va,
        .out_va = m16_wmma_sl.va,
        .m_tokens = M16,
        .n_rows = N,
        .k_cols = K,
        .out_stride = N,
        .group_size = GS,
        .out_f32 = 1,
        .use_slc = 0,
        .out_mult = 1.0,
        .layout = k32_desc.layout,
        .split_k = 1,
    });
    try c.device.copyD2H(std.mem.sliceAsBytes(unfused_f32), c.arena.buf, m16_nowmma_sl.offset);
    try c.device.copyD2H(std.mem.sliceAsBytes(fused_f32), c.arena.buf, m16_wmma_sl.offset);
    try report(out, "glimmer_swiglu_quant_fq4 vs unfused", util.common.compareF32(unfused_f32, fused_f32), 1.2e-2);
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
        .layout = 0,
        .split_k = 1,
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
            .layout = 0,
            .split_k = 1,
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
    try testFq4MultiTileM139(c, wmma_on, out);
}

fn testFq4MultiTileM139(c: Ctx, wmma_on: bool, out: anytype) !void {
    const M: u32 = 139;
    const N: u32 = 256;
    const K: u32 = 1024;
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

    for (0..M * K) |i| x_h[i] = f32ToF16Bits(detF32(0x4101, i, 1.5));
    for (0..N * n_grp) |i| {
        sc_h[i] = f32ToF16Bits(0.02 + 0.03 * @abs(detF32(0x4202, i, 1.0)));
        off_h[i] = f32ToF16Bits(-7.5 + detF32(0x4303, i, 1.0));
    }
    for (0..pk_h.len) |i| {
        const q0: u8 = @intCast((i * 5 + 3) & 15);
        const q1: u8 = @intCast((i * 9 + 1) & 15);
        pk_h[i] = q0 | (q1 << 4);
    }

    const x_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_h), 256);
    const xi8_sl = try c.arena.alloc(M * K, 256);
    const xsc_sl = try c.arena.alloc(M * 4, 256);
    const xgs_sl = try c.arena.alloc(M * n_grp * 4, 256);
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

    const k32_desc = try fq4_layout.allocUploadKTile32(c.allocator, c.device, c.arena, pk_h, std.mem.sliceAsBytes(sc_h), std.mem.sliceAsBytes(off_h), N, K, GS, 256);
    const out_nowmma_sl = try c.arena.alloc(M * N * 4, 256);
    const out_wmma_sl = try c.arena.alloc(M * N * 4, 256);

    try launch(c, c.k.fq4_gemm_a8_nowmma_k32, .{ (M + 63) / 64, (N + 63) / 64, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
        .packed_va = k32_desc.packed_va,
        .scale_va = k32_desc.scale_va,
        .offset_va = k32_desc.offset_va,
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
        .layout = k32_desc.layout,
        .split_k = 1,
    });
    const nowmma_f32 = try c.allocator.alloc(f32, M * N);
    defer c.allocator.free(nowmma_f32);
    try c.device.copyD2H(std.mem.sliceAsBytes(nowmma_f32), c.arena.buf, out_nowmma_sl.offset);
    try report(out, "fq4_gemm_a8_nowmma_k32(m=139,k=1024)", util.common.compareF32VsF64(nowmma_f32, ref_f64), 2.5e-2);

    if (wmma_on) {
        const wmma_f32 = try c.allocator.alloc(f32, M * N);
        defer c.allocator.free(wmma_f32);
        try launch(c, c.k.fq4_gemm_a8_wmma_k32, .{ ((M + 63) / 64) * ((N + 127) / 128), 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
            .packed_va = k32_desc.packed_va,
            .scale_va = k32_desc.scale_va,
            .offset_va = k32_desc.offset_va,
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
            .use_slc = 1,
            .out_mult = 1.0,
            .layout = k32_desc.layout,
            .split_k = 1,
        });
        try c.device.copyD2H(std.mem.sliceAsBytes(wmma_f32), c.arena.buf, out_wmma_sl.offset);
        try report(out, "fq4_gemm_a8_k32(m=139,k=1024) WMMA=1 vs WMMA=0", util.common.compareF32(nowmma_f32, wmma_f32), 1.0e-4);

        try launch(c, c.k.fq4_gemm_a8_wmma_128x128_k32, .{ ((M + 127) / 128) * ((N + 127) / 128), 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Fq4GemmA8Args{
            .packed_va = k32_desc.packed_va,
            .scale_va = k32_desc.scale_va,
            .offset_va = k32_desc.offset_va,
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
            .layout = k32_desc.layout,
            .split_k = 1,
        });
        try c.device.copyD2H(std.mem.sliceAsBytes(wmma_f32), c.arena.buf, out_wmma_sl.offset);
        try report(out, "fq4_gemm_a8_128x128_k32(m=139,k=1024) WMMA=1 vs WMMA=0", util.common.compareF32(nowmma_f32, wmma_f32), 1.0e-4);
    }

    const sub_t32 = [_]u32{ 4, 1, 1, 2 };
    const sub_off_t32 = [_]u32{ 0, 4, 5, 6 };
    var multi_out_sls: [4]arena_mod.VramSlice = undefined;
    var multi_args = abi.Hix2Fq4Multi4Args{
        .packed_va = .{ 0, 0, 0, 0 },
        .scale_va = .{ 0, 0, 0, 0 },
        .offset_va = .{ 0, 0, 0, 0 },
        .out_va = .{ 0, 0, 0, 0 },
        .t32_end = .{ 4, 5, 6, 8 },
        .x_i8_va = xi8_sl.va,
        .x_sc_va = xsc_sl.va,
        .x_gsum_va = xgs_sl.va,
        .m_tokens = M,
        .k_cols = K,
        .group_size = GS,
        .out_f32 = 1,
        .use_slc = 0,
        .out_mult = 1.0,
    };
    const t32_pk_stride: u64 = @as(u64, n_grp) * 256 * 16;
    const t32_mt_stride: u64 = @as(u64, n_grp) * 32 * 2;
    for (0..4) |mi| {
        const rows_m = sub_t32[mi] * 32;
        multi_out_sls[mi] = try c.arena.alloc(M * rows_m * 4, 256);
        multi_args.packed_va[mi] = k32_desc.packed_va + @as(u64, sub_off_t32[mi]) * t32_pk_stride;
        multi_args.scale_va[mi] = k32_desc.scale_va + @as(u64, sub_off_t32[mi]) * t32_mt_stride;
        multi_args.offset_va[mi] = k32_desc.offset_va + @as(u64, sub_off_t32[mi]) * t32_mt_stride;
        multi_args.out_va[mi] = multi_out_sls[mi].va;
    }
    const multi_pf_kern = if (wmma_on) c.k.fq4_gemm_a8_wmma_multi4_k32 else c.k.fq4_gemm_a8_nowmma_multi4_k32;
    const multi_pf_grid: [3]u32 = if (wmma_on)
        .{ ((M + 63) / 64) * ((8 + 3) / 4), 1, 1 }
    else
        .{ (M + 63) / 64, (8 + 1) / 2, 1 };
    try launch(c, multi_pf_kern, multi_pf_grid, .{ 256, 1, 1 }, multi_args);
    for (0..4) |mi| {
        const rows_m: usize = sub_t32[mi] * 32;
        const row0: usize = sub_off_t32[mi] * 32;
        const got_sub = try c.allocator.alloc(f32, M * rows_m);
        defer c.allocator.free(got_sub);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_sub), c.arena.buf, multi_out_sls[mi].offset);
        for (0..M) |ti| {
            for (0..rows_m) |r| {
                const diff = @abs(got_sub[ti * rows_m + r] - nowmma_f32[ti * N + row0 + r]);
                if (diff > 1.0e-3) return error.GpuParityFailed;
            }
        }
    }
    try out.print("[PASS] fq4_gemm_a8_multi4_k32(m=139,k=1024) exact 4-matrix match\n", .{});
    try out.flush();
}

fn testGlimmerAttnTiledGpuForM(c: Ctx, wmma_on: bool, M: u32, start_pos: u32, page_size: u32, out: anytype) !void {
    const Q_HEADS: u32 = 32;
    const KV_HEADS: u32 = 2;
    const HD: u32 = 128;
    const PAGE_SIZE: u32 = page_size;
    const G: u32 = Q_HEADS / KV_HEADS;
    const BQ: u32 = 64 / G;
    const total_kv: u32 = start_pos + M;
    const n_blks: u32 = (total_kv + PAGE_SIZE - 1) / PAGE_SIZE;

    const q_h = try c.allocator.alloc(u16, M * Q_HEADS * HD);
    defer c.allocator.free(q_h);
    const gate_h = try c.allocator.alloc(u16, M * Q_HEADS * HD);
    defer c.allocator.free(gate_h);
    const kv_recs: usize = KV_HEADS * PAGE_SIZE;
    const kv_pool_h = try c.allocator.alloc(u16, n_blks * 2 * kv_recs * HD);
    defer c.allocator.free(kv_pool_h);
    @memset(kv_pool_h, 0);

    for (0..q_h.len) |i| q_h[i] = f32ToF16Bits(detF32(0x2101, i, 1.0));
    for (0..gate_h.len) |i| gate_h[i] = f32ToF16Bits(detF32(0x2202, i, 2.0));
    for (0..total_kv) |kp| {
        const blk = kp / PAGE_SIZE;
        const sl = kp % PAGE_SIZE;
        for (0..KV_HEADS) |kvh| {
            for (0..HD) |d| {
                const k_off = (blk * 2 * kv_recs + kvh * PAGE_SIZE + sl) * HD + d;
                const v_off = k_off + kv_recs * HD;
                kv_pool_h[k_off] = f32ToF16Bits(detF32(0x2303, kp * KV_HEADS * HD + kvh * HD + d, 1.0));
                kv_pool_h[v_off] = f32ToF16Bits(detF32(0x2404, kp * KV_HEADS * HD + kvh * HD + d, 1.0));
            }
        }
    }

    const bt_h = try c.allocator.alloc(i32, n_blks);
    defer c.allocator.free(bt_h);
    for (0..n_blks) |bi| bt_h[bi] = @intCast(n_blks - 1 - bi); // reversed block mapping!
    const q_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_h), 256);
    const gate_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(gate_h), 256);
    const kv_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(kv_pool_h), 256);
    const bt_sl = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(bt_h), 256);
    const out_nowmma_sl = try c.arena.alloc(M * Q_HEADS * HD * 2, 256);
    const out_wmma_sl = try c.arena.alloc(M * Q_HEADS * HD * 2, 256);

    const ref = try c.allocator.alloc(f64, M * Q_HEADS * HD);
    defer c.allocator.free(ref);
    const scores = try c.allocator.alloc(f64, total_kv);
    defer c.allocator.free(scores);
    const inv_sqrt_d: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(HD)));
    for (0..M) |t| {
        const pos = start_pos + t;
        for (0..Q_HEADS) |h| {
            const kvh = h / G;
            var mx: f64 = -std.math.inf(f64);
            for (0..pos + 1) |kp| {
                const blk: usize = @intCast(bt_h[kp / PAGE_SIZE]);
                const sl = kp % PAGE_SIZE;
                var dot: f64 = 0.0;
                for (0..HD) |d| {
                    const qv = f16BitsToF64(q_h[(t * Q_HEADS + h) * HD + d]);
                    const kv = f16BitsToF64(kv_pool_h[(blk * 2 * kv_recs + kvh * PAGE_SIZE + sl) * HD + d]);
                    dot += qv * kv;
                }
                scores[kp] = dot * inv_sqrt_d;
                if (scores[kp] > mx) mx = scores[kp];
            }
            var l_sum: f64 = 0.0;
            for (0..pos + 1) |kp| {
                scores[kp] = @exp(scores[kp] - mx);
                l_sum += scores[kp];
            }
            for (0..HD) |d| {
                var acc: f64 = 0.0;
                for (0..pos + 1) |kp| {
                    const blk: usize = @intCast(bt_h[kp / PAGE_SIZE]);
                    const sl = kp % PAGE_SIZE;
                    const vv = f16BitsToF64(kv_pool_h[(blk * 2 * kv_recs + kv_recs + kvh * PAGE_SIZE + sl) * HD + d]);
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
        .start_pos = start_pos,
        .n_q = Q_HEADS,
        .n_kv = KV_HEADS,
        .head_dim = HD,
        .window = 2048,
        .m_tokens = M,
        .n_splits = 1,
        .kv_mode = 0,
        .kv_ring_slots = if (start_pos > 0) 2048 else 0,
    };
    try launch(c, c.k.attn_tiled_nowmma_f16, .{ (M + BQ - 1) / BQ, KV_HEADS, 1 }, .{ 256, 1, 1 }, args);
    const got_nowmma = try c.allocator.alloc(u16, M * Q_HEADS * HD);
    defer c.allocator.free(got_nowmma);
    try c.device.copyD2H(std.mem.sliceAsBytes(got_nowmma), c.arena.buf, out_nowmma_sl.offset);
    var label_buf: [96]u8 = undefined;
    try report(out, try std.fmt.bufPrint(&label_buf, "glimmer_attn_tiled_nowmma_f16(m={d})", .{M}), util.common.compareF16VsF64(got_nowmma, ref), 3.0e-3);

    if (wmma_on) {
        args.out_va = out_wmma_sl.va;
        try launch(c, c.k.attn_tiled_f16, .{ (M + BQ - 1) / BQ, KV_HEADS, 1 }, .{ 128, 1, 1 }, args);
        const got_wmma = try c.allocator.alloc(u16, M * Q_HEADS * HD);
        defer c.allocator.free(got_wmma);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_wmma), c.arena.buf, out_wmma_sl.offset);
        try report(out, try std.fmt.bufPrint(&label_buf, "glimmer_attn_tiled_f16(m={d})", .{M}), util.common.compareF16VsF64(got_wmma, ref), 3.0e-3);

        const bq8: u32 = 128 / G;
        try launch(c, c.k.attn_tiled_bq8_f16, .{ (M + bq8 - 1) / bq8, KV_HEADS, 1 }, .{ 256, 1, 1 }, args);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_wmma), c.arena.buf, out_wmma_sl.offset);
        try report(out, try std.fmt.bufPrint(&label_buf, "glimmer_attn_tiled_bq8_f16(m={d})", .{M}), util.common.compareF16VsF64(got_wmma, ref), 3.0e-3);
    }

    const part_sl = try c.arena.alloc(4 * Q_HEADS * M * (HD + 2) * 4, 256);
    var sp_args = args;
    sp_args.partial_va = part_sl.va;
    sp_args.n_splits = 4;
    sp_args.out_va = out_nowmma_sl.va;
    try launch(c, c.k.attn_tiled_split_nowmma_f16, .{ (M + BQ - 1) / BQ, KV_HEADS, 4 }, .{ 256, 1, 1 }, sp_args);
    try launch(c, c.k.attn_combine, .{ M, Q_HEADS, 1 }, .{ 32, 1, 1 }, sp_args);
    try c.device.copyD2H(std.mem.sliceAsBytes(got_nowmma), c.arena.buf, out_nowmma_sl.offset);
    try report(out, try std.fmt.bufPrint(&label_buf, "glimmer_attn_tiled_split_nowmma_f16(m={d})", .{M}), util.common.compareF16VsF64(got_nowmma, ref), 3.0e-3);
    if (wmma_on) {
        sp_args.out_va = out_wmma_sl.va;
        try launch(c, c.k.attn_tiled_split_f16, .{ (M + BQ - 1) / BQ, KV_HEADS, 4 }, .{ 128, 1, 1 }, sp_args);
        try launch(c, c.k.attn_combine, .{ M, Q_HEADS, 1 }, .{ 32, 1, 1 }, sp_args);
        const got_wmma2 = try c.allocator.alloc(u16, M * Q_HEADS * HD);
        defer c.allocator.free(got_wmma2);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_wmma2), c.arena.buf, out_wmma_sl.offset);
        try report(out, try std.fmt.bufPrint(&label_buf, "glimmer_attn_tiled_split_f16(m={d})", .{M}), util.common.compareF16VsF64(got_wmma2, ref), 3.0e-3);

        const bq8: u32 = 128 / G;
        try launch(c, c.k.attn_tiled_split_bq8_f16, .{ (M + bq8 - 1) / bq8, KV_HEADS, 4 }, .{ 256, 1, 1 }, sp_args);
        try launch(c, c.k.attn_combine, .{ M, Q_HEADS, 1 }, .{ 32, 1, 1 }, sp_args);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_wmma2), c.arena.buf, out_wmma_sl.offset);
        try report(out, try std.fmt.bufPrint(&label_buf, "glimmer_attn_tiled_split_bq8_f16(m={d})", .{M}), util.common.compareF16VsF64(got_wmma2, ref), 3.0e-3);
    }

    // Also test int8_per32 KV tiled + split kernels against exact dequantized FP64 reference.
    const kv_i8_bytes = n_blks * 2 * kv_recs * 144;
    const kv_i8_h = try c.allocator.alloc(u8, kv_i8_bytes);
    defer c.allocator.free(kv_i8_h);
    @memset(kv_i8_h, 0);
    const kv_i8_deq = try c.allocator.alloc(f64, n_blks * 2 * kv_recs * HD);
    defer c.allocator.free(kv_i8_deq);
    @memset(kv_i8_deq, 0.0);
    for (0..total_kv) |kp| {
        const blk: usize = @intCast(bt_h[kp / PAGE_SIZE]);
        const sl = kp % PAGE_SIZE;
        for (0..KV_HEADS) |kvh| {
            const rec_idx = blk * 2 * kv_recs + kvh * PAGE_SIZE + sl;
            inline for (0..2) |is_v| {
                const base_rec = (rec_idx + is_v * kv_recs) * 144;
                const deq_base = (rec_idx + is_v * kv_recs) * HD;
                for (0..4) |grp| {
                    var mn: f64 = 1e30;
                    var mx_v: f64 = -1e30;
                    for (0..32) |j| {
                        const src_v = f16BitsToF64(kv_pool_h[(rec_idx + is_v * kv_recs) * HD + grp * 32 + j]);
                        if (src_v < mn) mn = src_v;
                        if (src_v > mx_v) mx_v = src_v;
                    }
                    const mid = 0.5 * (mn + mx_v);
                    const sc_f: f32 = @floatCast(@max(1.0e-5, (mx_v - mn) / 254.0));
                    const zp_f: f32 = @floatCast(mid);
                    const sc_h = f32ToF16Bits(sc_f);
                    const zp_h = f32ToF16Bits(zp_f);
                    const sc_eff = f16BitsToF64(sc_h);
                    const zp_eff = f16BitsToF64(zp_h);
                    const meta_u32: u32 = @as(u32, sc_h) | (@as(u32, zp_h) << 16);
                    std.mem.writeInt(u32, kv_i8_h[base_rec + 128 + grp * 4 ..][0..4], meta_u32, .little);
                    for (0..32) |j| {
                        const src_v = f16BitsToF64(kv_pool_h[(rec_idx + is_v * kv_recs) * HD + grp * 32 + j]);
                        const q_val: i32 = std.math.clamp(@as(i32, @intFromFloat(@round((src_v - zp_eff) / sc_eff))), -127, 127);
                        kv_i8_h[base_rec + grp * 32 + j] = @bitCast(@as(i8, @intCast(q_val)));
                        kv_i8_deq[deq_base + grp * 32 + j] = @as(f64, @floatFromInt(q_val)) * sc_eff + zp_eff;
                    }
                }
            }
        }
    }
    const kv_i8_sl = try c.arena.allocUpload(c.device, kv_i8_h, 256);
    for (0..M) |t| {
        const pos = start_pos + t;
        for (0..Q_HEADS) |h| {
            const kvh = h / G;
            var mx: f64 = -std.math.inf(f64);
            for (0..pos + 1) |kp| {
                const blk: usize = @intCast(bt_h[kp / PAGE_SIZE]);
                const sl = kp % PAGE_SIZE;
                var dot: f64 = 0.0;
                for (0..HD) |d| {
                    dot += f16BitsToF64(q_h[(t * Q_HEADS + h) * HD + d]) * kv_i8_deq[(blk * 2 * kv_recs + kvh * PAGE_SIZE + sl) * HD + d];
                }
                scores[kp] = dot * inv_sqrt_d;
                if (scores[kp] > mx) mx = scores[kp];
            }
            var l_sum: f64 = 0.0;
            for (0..pos + 1) |kp| {
                scores[kp] = @exp(scores[kp] - mx);
                l_sum += scores[kp];
            }
            for (0..HD) |d| {
                var acc: f64 = 0.0;
                for (0..pos + 1) |kp| {
                    const blk: usize = @intCast(bt_h[kp / PAGE_SIZE]);
                    const sl = kp % PAGE_SIZE;
                    acc += scores[kp] * kv_i8_deq[(blk * 2 * kv_recs + kv_recs + kvh * PAGE_SIZE + sl) * HD + d];
                }
                const sig = 1.0 / (1.0 + @exp(-f16BitsToF64(gate_h[(t * Q_HEADS + h) * HD + d])));
                ref[(t * Q_HEADS + h) * HD + d] = (acc / l_sum) * sig;
            }
        }
    }
    var i8_args = args;
    i8_args.kv_pool_va = kv_i8_sl.va;
    i8_args.kv_mode = 1;
    i8_args.out_va = out_nowmma_sl.va;
    try launch(c, c.k.attn_tiled_nowmma_i8, .{ (M + BQ - 1) / BQ, KV_HEADS, 1 }, .{ 256, 1, 1 }, i8_args);
    try c.device.copyD2H(std.mem.sliceAsBytes(got_nowmma), c.arena.buf, out_nowmma_sl.offset);
    try report(out, try std.fmt.bufPrint(&label_buf, "glimmer_attn_tiled_nowmma_i8(m={d})", .{M}), util.common.compareF16VsF64(got_nowmma, ref), 3.0e-3);
    if (wmma_on) {
        i8_args.out_va = out_wmma_sl.va;
        try launch(c, c.k.attn_tiled_i8, .{ (M + BQ - 1) / BQ, KV_HEADS, 1 }, .{ 128, 1, 1 }, i8_args);
        const got_wmma_i8 = try c.allocator.alloc(u16, M * Q_HEADS * HD);
        defer c.allocator.free(got_wmma_i8);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_wmma_i8), c.arena.buf, out_wmma_sl.offset);
        try report(out, try std.fmt.bufPrint(&label_buf, "glimmer_attn_tiled_i8(m={d})", .{M}), util.common.compareF16VsF64(got_wmma_i8, ref), 3.0e-3);

        const bq8: u32 = 128 / G;
        try launch(c, c.k.attn_tiled_bq8_i8, .{ (M + bq8 - 1) / bq8, KV_HEADS, 1 }, .{ 256, 1, 1 }, i8_args);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_wmma_i8), c.arena.buf, out_wmma_sl.offset);
        try report(out, try std.fmt.bufPrint(&label_buf, "glimmer_attn_tiled_bq8_i8(m={d})", .{M}), util.common.compareF16VsF64(got_wmma_i8, ref), 3.0e-3);
    }
    var i8_sp_args = i8_args;
    i8_sp_args.partial_va = part_sl.va;
    i8_sp_args.n_splits = 4;
    i8_sp_args.out_va = out_nowmma_sl.va;
    try launch(c, c.k.attn_tiled_split_nowmma_i8, .{ (M + BQ - 1) / BQ, KV_HEADS, 4 }, .{ 256, 1, 1 }, i8_sp_args);
    try launch(c, c.k.attn_combine, .{ M, Q_HEADS, 1 }, .{ 32, 1, 1 }, i8_sp_args);
    try c.device.copyD2H(std.mem.sliceAsBytes(got_nowmma), c.arena.buf, out_nowmma_sl.offset);
    try report(out, try std.fmt.bufPrint(&label_buf, "glimmer_attn_tiled_split_nowmma_i8(m={d})", .{M}), util.common.compareF16VsF64(got_nowmma, ref), 3.0e-3);
    if (wmma_on) {
        i8_sp_args.out_va = out_wmma_sl.va;
        try launch(c, c.k.attn_tiled_split_i8, .{ (M + BQ - 1) / BQ, KV_HEADS, 4 }, .{ 128, 1, 1 }, i8_sp_args);
        try launch(c, c.k.attn_combine, .{ M, Q_HEADS, 1 }, .{ 32, 1, 1 }, i8_sp_args);
        const got_wmma_sp_i8 = try c.allocator.alloc(u16, M * Q_HEADS * HD);
        defer c.allocator.free(got_wmma_sp_i8);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_wmma_sp_i8), c.arena.buf, out_wmma_sl.offset);
        try report(out, try std.fmt.bufPrint(&label_buf, "glimmer_attn_tiled_split_i8(m={d})", .{M}), util.common.compareF16VsF64(got_wmma_sp_i8, ref), 3.0e-3);

        const bq8: u32 = 128 / G;
        try launch(c, c.k.attn_tiled_split_bq8_i8, .{ (M + bq8 - 1) / bq8, KV_HEADS, 4 }, .{ 256, 1, 1 }, i8_sp_args);
        try launch(c, c.k.attn_combine, .{ M, Q_HEADS, 1 }, .{ 32, 1, 1 }, i8_sp_args);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_wmma_sp_i8), c.arena.buf, out_wmma_sl.offset);
        try report(out, try std.fmt.bufPrint(&label_buf, "glimmer_attn_tiled_split_bq8_i8(m={d})", .{M}), util.common.compareF16VsF64(got_wmma_sp_i8, ref), 3.0e-3);
    }
}

fn testGlimmerAttnTiledGpu(c: Ctx, wmma_on: bool, out: anytype) !void {
    try testGlimmerAttnTiledGpuForM(c, wmma_on, 24, 0, 256, out);
    try testGlimmerAttnTiledGpuForM(c, wmma_on, 139, 17, 16, out);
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

test "Muse-Glimmer-1.5 One-Pass SoloSpec VRAM budget and masked attention parity vs causal AR" {
    const mc = model_config.defaultsForArch(.muse_glimmer);
    const ss_vram = solospec_mod.estimateVramBytes(std.testing.allocator, std.testing.io, &mc, "/nonexistent_solospec_dir");
    // r=64 q/k/v/o across 52L + 32-row packed scratch arena must fit well under 1.5 GiB.
    try std.testing.expect(ss_vram > 64 * 1024 * 1024 and ss_vram < 1536 * 1024 * 1024);

    // Exact f64 reference check: One-Pass V=3, D=5, M=8 (Muse-Glimmer-1.5-30B-SoloSpec-MLX)
    // matches causal AR identically on verify rows 0..2, uses drop_p_prime logical RoPE/SWA
    // positions [base..base+2, base+1..base+5], and respects SWA wrapping at base=2048, window=2048.
    const prefix_len: usize = 6;
    const V: usize = 3;
    const D: usize = 5;
    const M: usize = V + D;
    const total_len: usize = prefix_len + M;
    const hd: usize = 8;
    const layout = try spec.solospec_core.OnePassBatchLayout.init(V, D, spec.solospec_core.MAX_ONEPASS_BATCH);
    var masks: [M]u64 = undefined;
    var positions: [M]u32 = undefined;
    try layout.buildIntraBlockMasks(&masks);
    try layout.buildPackedPositions(prefix_len, &positions);
    try std.testing.expectEqualSlices(u32, &.{ 6, 7, 8, 7, 8, 9, 10, 11 }, &positions);

    var q_mat: [M * hd]f64 = undefined;
    var k_mat: [total_len * hd]f64 = undefined;
    var v_mat: [total_len * hd]f64 = undefined;
    for (0..q_mat.len) |i| q_mat[i] = detF32(0xA1, i, 0.5);
    for (0..k_mat.len) |i| k_mat[i] = detF32(0xB2, i, 0.5);
    for (0..v_mat.len) |i| v_mat[i] = detF32(0xC3, i, 0.5);

    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
    // Verify rows 0..V-1 match standalone causal attention identically.
    for (0..V) |qr| {
        var o_mask: [hd]f64 = @splat(0.0);
        var o_caus: [hd]f64 = @splat(0.0);
        var m_mask: f64 = -std.math.inf(f64);
        var m_caus: f64 = -std.math.inf(f64);
        var s_mask: [total_len]f64 = @splat(-std.math.inf(f64));
        var s_caus: [total_len]f64 = @splat(-std.math.inf(f64));
        for (0..total_len) |kp| {
            var dot: f64 = 0.0;
            for (0..hd) |d| dot += q_mat[qr * hd + d] * k_mat[kp * hd + d];
            dot *= scale;
            if (layout.allowsAttention(&masks, &positions, prefix_len, qr, kp, 0)) {
                s_mask[kp] = dot;
                m_mask = @max(m_mask, dot);
            }
            if (kp <= prefix_len + qr) {
                s_caus[kp] = dot;
                m_caus = @max(m_caus, dot);
            }
        }
        var l_mask: f64 = 0.0;
        var l_caus: f64 = 0.0;
        for (0..total_len) |kp| {
            if (s_mask[kp] > -std.math.inf(f64)) {
                const w = @exp(s_mask[kp] - m_mask);
                l_mask += w;
                for (0..hd) |d| o_mask[d] += w * v_mat[kp * hd + d];
            }
            if (s_caus[kp] > -std.math.inf(f64)) {
                const w = @exp(s_caus[kp] - m_caus);
                l_caus += w;
                for (0..hd) |d| o_caus[d] += w * v_mat[kp * hd + d];
            }
        }
        for (0..hd) |d| {
            try std.testing.expectApproxEqAbs(o_caus[d] / l_caus, o_mask[d] / l_mask, 1e-12);
        }
    }
    // Draft rows V..M-1 strictly attend to the final draft token (kp = total_len - 1).
    for (V..M) |qr| {
        try std.testing.expect(layout.allowsAttention(&masks, &positions, prefix_len, qr, total_len - 1, 0));
    }
    // SWA wrap check at prefix_len=2048, window=2048: logical draft pos[3]=2049 drops kp=1, keeps kp=2.
    var swa_pos: [M]u32 = undefined;
    try layout.buildPackedPositions(2048, &swa_pos);
    try std.testing.expect(!layout.allowsAttention(&masks, &swa_pos, 2048, 0, 0, 2048));
    try std.testing.expect(layout.allowsAttention(&masks, &swa_pos, 2048, 0, 1, 2048));
    try std.testing.expect(!layout.allowsAttention(&masks, &swa_pos, 2048, 3, 1, 2048));
    try std.testing.expect(layout.allowsAttention(&masks, &swa_pos, 2048, 3, 2, 2048));
    try std.testing.expect(!layout.allowsAttention(&masks, &swa_pos, 2048, 7, 5, 2048));
    try std.testing.expect(layout.allowsAttention(&masks, &swa_pos, 2048, 7, 6, 2048));

    // Adapters with drop_p_prime=false require an extra P' row and must be rejected explicitly.
    const cfg_ok = @import("../../loader/solospec_adapter.zig").AdapterConfig{
        .r = 64,
        .lora_alpha = 128.0,
        .scaling = 2.0,
        .mode = .onepass,
        .drop_p_prime = true,
    };
    try solospec_mod.validateOnePassAdapterConfig(&cfg_ok);
    var cfg_bad = cfg_ok;
    cfg_bad.drop_p_prime = false;
    try std.testing.expectError(error.UnsupportedDropPPrimeFalse, solospec_mod.validateOnePassAdapterConfig(&cfg_bad));
    var cfg_two_pass = cfg_ok;
    cfg_two_pass.mode = .two_pass;
    try std.testing.expectError(error.UnsupportedSoloSpecMode, solospec_mod.validateOnePassAdapterConfig(&cfg_two_pass));
    try std.testing.expectEqual(@as(u32, 0), solospec_mod.draftLoraRowStartForConfig(&cfg_ok));
    var cfg_seed_off = cfg_ok;
    cfg_seed_off.lora_off_at_seed = true;
    try std.testing.expectEqual(@as(u32, 1), solospec_mod.draftLoraRowStartForConfig(&cfg_seed_off));
}
