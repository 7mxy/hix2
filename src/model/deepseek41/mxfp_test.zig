//! DeepSeek-V4.1 MXFP4/MXFP8 kernel numerical qualification on gfx1030.
//!
//! Dispatches the existing `mxfp_gemm.hsaco` kernels and compares each result
//! against an FP64/FP32 CPU oracle built from the exact host codecs in
//! `src/quant/mxfp.zig`. This is a test-only suite; it does not change any
//! runtime path.
//!
//! Run: `hix2 test deepseek-mxfp --backend kfd --gpus 0`

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const mxfp = @import("../../quant/mxfp.zig");

const VramArena = arena_mod.VramArena;

pub const CaseKind = enum {
    mxfp4_w4a16_gemm,
    mxfp4_w4a16_gemm_64x64,
    mxfp4_w4a16_gemm_64x128,
    mxfp4_w4a8_gemm,
    mxfp8_w8a16_gemm,
    mxfp8_w8a16_gemm_16x64,
    mxfp8_w8a16_gemm_64x64,
    mxfp8_w8a16_gemm_64x128,
    mxfp8_w8a16_gemm_64x128_gs16,
    mxfp4_w4a16_gemv,
    mxfp8_w8a16_gemv,
    mxfp8_w8a16_gemv_fast,
    mxfp8_w8a16_gemv_fast_w1,
    mxfp8_w8a16_gemv_m8,
    mxfp8_w8a16_gemv_m8_w1,
};

pub fn fillDetF32(buf: []f32, seed: u32, scale: f32) void {
    var s = seed;
    for (buf) |*v| {
        const r = @as(i32, @intCast(util.common.xs32(&s) % 199)) - 99;
        v.* = @as(f32, @floatFromInt(r)) * scale;
    }
}

fn f16ToF32(bits: u16) f32 {
    return util.common.f16BitsToF32(bits);
}

/// Quantize a row-major `[n, k]` f32 matrix to N-major MXFP4 `[n, k/2]` + `[n, k/32]`.
pub fn quantMxfp4NMajor(w: []const f32, n: usize, k: usize, q: []u8, s: []u8) void {
    for (0..n) |row| {
        for (0..k / 32) |g| {
            var block: [32]f32 = undefined;
            @memcpy(block[0..], w[row * k + g * 32 ..][0..32]);
            var packed_bytes: [16]u8 = undefined;
            var se: u8 = 0;
            mxfp.quantMxfp4Block32(&block, &packed_bytes, &se);
            @memcpy(q[row * (k / 2) + g * 16 ..][0..16], packed_bytes[0..]);
            s[row * (k / 32) + g] = se;
        }
    }
}

pub fn dequantMxfp4NMajor(q: []const u8, s: []const u8, n: usize, k: usize, out: []f32) void {
    for (0..n) |row| {
        for (0..k / 32) |g| {
            var packed_bytes: [16]u8 = undefined;
            @memcpy(packed_bytes[0..], q[row * (k / 2) + g * 16 ..][0..16]);
            var block: [32]f32 = undefined;
            mxfp.dequantMxfp4Block32(&packed_bytes, s[row * (k / 32) + g], &block);
            @memcpy(out[row * k + g * 32 ..][0..32], block[0..]);
        }
    }
}

/// Quantize a row-major `[n, k]` f32 matrix to N-major MXFP8 E4M3 `[n, k]` +
/// UE8M0 `[n, k/32]` scales using the production DeepSeek-V4.1 codec.
pub fn quantMxfp8NMajorUe8(w: []const f32, n: usize, k: usize, q: []u8, s: []u8) void {
    for (0..n) |row| {
        for (0..k / 32) |g| {
            var block: [32]f32 = undefined;
            @memcpy(block[0..], w[row * k + g * 32 ..][0..32]);
            var q_block: [32]u8 = undefined;
            const se = mxfp.packKvBlockE4m3Ue8m0_32(&block, &q_block);
            @memcpy(q[row * k + g * 32 ..][0..32], q_block[0..]);
            s[row * (k / 32) + g] = se;
        }
    }
}

pub fn dequantMxfp8NMajor(q: []const u8, s: []const u8, n: usize, k: usize, out: []f32) void {
    for (0..n) |row| {
        for (0..k / 32) |g| {
            var block: [32]f32 = undefined;
            mxfp.dequantMxfp8Block(q[row * k + g * 32 ..][0..32], @as(u16, s[row * (k / 32) + g]), .ue8m0_32, block[0..]);
            @memcpy(out[row * k + g * 32 ..][0..32], block[0..]);
        }
    }
}

/// Generate W4A8 activation inputs and per-32-element scales on the host.
/// The GEMM test consumes those inputs directly.
pub fn quantActW4A8(a: []const u16, m: usize, k: usize, q: []i8, s: []f32) void {
    for (0..m) |row| {
        for (0..k / 32) |g| {
            var amax: f32 = 0.0;
            for (0..32) |i| amax = @max(amax, @abs(f16ToF32(a[row * k + g * 32 + i])));
            const sc = @max(amax * (1.0 / 127.0), 1.0e-12);
            for (0..32) |i| {
                const v = f16ToF32(a[row * k + g * 32 + i]) / sc;
                const qi = std.math.clamp(@round(v), -127.0, 127.0);
                q[row * k + g * 32 + i] = @intFromFloat(qi);
            }
            s[row * (k / 32) + g] = sc;
        }
    }
}

fn denseOracle(
    kind: CaseKind,
    a_f16: []const u16,
    a_i8: []const i8,
    a_sc: []const f32,
    w_deq: []const f32,
    ref: []f32,
    m: usize,
    n: usize,
    k: usize,
) void {
    for (0..m) |row| {
        for (0..n) |col| {
            var acc: f64 = 0.0;
            for (0..k) |c| {
                const av: f64 = switch (kind) {
                    .mxfp4_w4a8_gemm => @as(f64, @floatFromInt(a_i8[row * k + c])) * @as(f64, a_sc[row * (k / 32) + c / 32]),
                    else => @as(f64, f16ToF32(a_f16[row * k + c])),
                };
                acc += av * @as(f64, w_deq[col * k + c]);
            }
            ref[row * n + col] = @floatCast(acc);
        }
    }
}

fn runCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    module: hal.ModuleHandle,
    mem_kind: hal.MemKind,
    out: anytype,
    kind: CaseKind,
    kern_name: [:0]const u8,
    m: u32,
    n: u32,
    k: u32,
) !void {
    const mu: usize = m;
    const nu: usize = n;
    const ku: usize = k;
    const gs: usize = if (kind == .mxfp8_w8a16_gemm_64x128_gs16) 16 else 32;
    const groups = ku / gs;
    const act_groups = ku / 32;
    const is_gemv = switch (kind) {
        .mxfp4_w4a16_gemv, .mxfp8_w8a16_gemv, .mxfp8_w8a16_gemv_fast, .mxfp8_w8a16_gemv_fast_w1, .mxfp8_w8a16_gemv_m8, .mxfp8_w8a16_gemv_m8_w1 => true,
        else => false,
    };
    const is_mxfp8 = switch (kind) {
        .mxfp8_w8a16_gemm, .mxfp8_w8a16_gemm_16x64, .mxfp8_w8a16_gemm_64x64, .mxfp8_w8a16_gemm_64x128, .mxfp8_w8a16_gemm_64x128_gs16, .mxfp8_w8a16_gemv, .mxfp8_w8a16_gemv_fast, .mxfp8_w8a16_gemv_fast_w1, .mxfp8_w8a16_gemv_m8, .mxfp8_w8a16_gemv_m8_w1 => true,
        else => false,
    };
    const is_w4a8 = kind == .mxfp4_w4a8_gemm;

    const a_f16 = try allocator.alloc(u16, mu * ku);
    defer allocator.free(a_f16);
    const a_i8 = try allocator.alloc(i8, mu * ku);
    defer allocator.free(a_i8);
    const a_sc = try allocator.alloc(f32, mu * act_groups);
    defer allocator.free(a_sc);
    const w_f32 = try allocator.alloc(f32, nu * ku);
    defer allocator.free(w_f32);
    const b_q = try allocator.alloc(u8, if (is_mxfp8) nu * ku else nu * (ku / 2));
    defer allocator.free(b_q);
    const b_sc = try allocator.alloc(u8, nu * groups);
    defer allocator.free(b_sc);
    const c = try allocator.alloc(f32, mu * nu);
    defer allocator.free(c);
    const ref = try allocator.alloc(f32, mu * nu);
    defer allocator.free(ref);

    util.common.fillDetF16(a_f16, 0x1234_5678, 0.01);
    fillDetF32(w_f32, 0x9ABC_DEF0, 0.02);
    // Initialize activation quantization buffers, including the scale buffer uploaded for A16 cases.
    @memset(a_i8, 0);
    @memset(a_sc, 0.0);
    @memset(c, 0.0);
    @memset(ref, 0.0);

    if (is_mxfp8) {
        if (gs == 16) {
            for (0..nu) |row| {
                for (0..groups) |g| {
                    var block: [16]f32 = undefined;
                    @memcpy(block[0..], w_f32[row * ku + g * 16 ..][0..16]);
                    var q_block: [16]u8 = undefined;
                    const se = mxfp.packKvBlockE4m3E4m3_16(&block, &q_block);
                    @memcpy(b_q[row * ku + g * 16 ..][0..16], q_block[0..]);
                    b_sc[row * groups + g] = se;
                }
            }
        } else {
            quantMxfp8NMajorUe8(w_f32, nu, ku, b_q, b_sc);
        }
    } else {
        quantMxfp4NMajor(w_f32, nu, ku, b_q, b_sc);
    }
    if (is_w4a8) {
        quantActW4A8(a_f16, mu, ku, a_i8, a_sc);
    }

    // Oracle uses the *dequantized* weights, so the comparison isolates kernel
    // arithmetic/accumulation from the lossy MXFP encode itself.
    const w_deq = try allocator.alloc(f32, nu * ku);
    defer allocator.free(w_deq);
    if (is_mxfp8) {
        if (gs == 16) {
            for (0..nu) |row| {
                for (0..groups) |g| {
                    var block: [16]f32 = undefined;
                    mxfp.dequantMxfp8Block(b_q[row * ku + g * 16 ..][0..16], @as(u16, b_sc[row * groups + g]), .e4m3_16, block[0..]);
                    @memcpy(w_deq[row * ku + g * 16 ..][0..16], block[0..]);
                }
            }
        } else {
            dequantMxfp8NMajor(b_q, b_sc, nu, ku, w_deq);
        }
    } else {
        dequantMxfp4NMajor(b_q, b_sc, nu, ku, w_deq);
    }
    denseOracle(kind, a_f16, a_i8, a_sc, w_deq, ref, mu, nu, ku);

    const a_bytes: []const u8 = if (is_w4a8) std.mem.sliceAsBytes(a_i8) else std.mem.sliceAsBytes(a_f16);
    const a_sc_bytes: []const u8 = std.mem.sliceAsBytes(a_sc);
    const b_q_bytes: []const u8 = b_q;
    const b_sc_bytes: []const u8 = b_sc;
    const c_bytes: []const u8 = std.mem.sliceAsBytes(c);

    const total = a_bytes.len + a_sc_bytes.len + b_q_bytes.len + b_sc_bytes.len + c_bytes.len + 6 * 256;
    var arena = try VramArena.init(device, 0, total, mem_kind);
    defer arena.deinit(device);

    const a_dev = try arena.allocUpload(device, a_bytes, 256);
    const a_sc_dev = try arena.allocUpload(device, a_sc_bytes, 256);
    const b_q_dev = try arena.allocUpload(device, b_q_bytes, 256);
    const b_sc_dev = try arena.allocUpload(device, b_sc_bytes, 256);
    const c_dev = try arena.allocUpload(device, c_bytes, 256);

    const kern = try device.getKernel(module, kern_name);

    const is_16x64 = (kind == .mxfp8_w8a16_gemm_16x64);
    const is_64x64 = switch (kind) {
        .mxfp4_w4a16_gemm_64x64, .mxfp8_w8a16_gemm_64x64 => true,
        else => false,
    };
    const is_64x128 = switch (kind) {
        .mxfp4_w4a16_gemm_64x128, .mxfp8_w8a16_gemm_64x128, .mxfp8_w8a16_gemm_64x128_gs16 => true,
        else => false,
    };
    const grid: [3]u32 = if (kind == .mxfp8_w8a16_gemv_fast)
        .{ (n + 7) / 8, 1, 1 }
    else if (kind == .mxfp8_w8a16_gemv_fast_w1)
        .{ (n + 1) / 2, 1, 1 }
    else if (kind == .mxfp8_w8a16_gemv_m8)
        .{ (n + 3) / 4, 1, 1 }
    else if (kind == .mxfp8_w8a16_gemv_m8_w1)
        .{ n, 1, 1 }
    else if (is_gemv)
        .{ (n + 1) / 2, (m + 3) / 4, 1 }
    else if (is_64x128)
        .{ (n + 127) / 128, (m + 63) / 64, 1 }
    else if (is_64x64)
        .{ (n + 63) / 64, (m + 63) / 64, 1 }
    else if (is_16x64)
        .{ (n + 63) / 64, (m + 15) / 16, 1 }
    else
        .{ (n + 63) / 64, (m + 31) / 32, 1 };
    const block: [3]u32 = if (kind == .mxfp8_w8a16_gemv_fast_w1 or kind == .mxfp8_w8a16_gemv_m8_w1)
        .{ 32, 1, 1 }
    else if (kind == .mxfp8_w8a16_gemv_fast or kind == .mxfp8_w8a16_gemv_m8)
        .{ 128, 1, 1 }
    else if (is_gemv)
        .{ 64, 1, 1 }
    else if (is_64x128)
        .{ 256, 1, 1 }
    else
        .{ 128, 1, 1 };

    if (is_mxfp8) {
        const args = abi.Hix2Mxfp8GemmArgs{
            .a_va = a_dev.va,
            .a_scale_va = 0,
            .b_q_va = b_q_dev.va,
            .b_scale_va = b_sc_dev.va,
            .c_va = c_dev.va,
            .m_tokens = m,
            .n_rows = n,
            .k_cols = k,
            .ldc = n,
            .group_size = @intCast(gs),
            .scale_mode = if (gs == 16) abi.HIX2_MXFP_SCALE_E4M3_16 else abi.HIX2_MXFP_SCALE_UE8M0_32,
            .a_scale_k_groups = 0,
            .out_f32 = 1,
            .use_slc = 0,
            .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
        };
        try device.submitKernel(q, kern, grid, block, 0, std.mem.asBytes(&args), sig);
    } else {
        const args = abi.Hix2Mxfp4GemmArgs{
            .a_va = a_dev.va,
            .a_scale_va = if (is_w4a8) a_sc_dev.va else 0,
            .b_q_va = b_q_dev.va,
            .b_scale_va = b_sc_dev.va,
            .c_va = c_dev.va,
            .m_tokens = m,
            .n_rows = n,
            .k_cols = k,
            .ldc = n,
            .out_f32 = 1,
            .use_slc = 0,
            .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
            .split_k = 1,
        };
        try device.submitKernel(q, kern, grid, block, 0, std.mem.asBytes(&args), sig);
    }
    try device.waitSignal(q, sig, 10_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(c), c_dev);

    const st = util.common.compareF32(c, ref);
    const label = switch (kind) {
        .mxfp4_w4a16_gemm => "mxfp4_w4a16_gemm",
        .mxfp4_w4a16_gemm_64x64 => "mxfp4_w4a16_gemm_64x64",
        .mxfp4_w4a16_gemm_64x128 => "mxfp4_w4a16_gemm_64x128",
        .mxfp4_w4a8_gemm => "mxfp4_w4a8_gemm",
        .mxfp8_w8a16_gemm => "mxfp8_w8a16_gemm",
        .mxfp8_w8a16_gemm_16x64 => "mxfp8_w8a16_gemm_16x64",
        .mxfp8_w8a16_gemm_64x64 => "mxfp8_w8a16_gemm_64x64",
        .mxfp8_w8a16_gemm_64x128 => "mxfp8_w8a16_gemm_64x128",
        .mxfp8_w8a16_gemm_64x128_gs16 => "mxfp8_w8a16_gemm_64x128_gs16",
        .mxfp4_w4a16_gemv => "mxfp4_w4a16_gemv",
        .mxfp8_w8a16_gemv => "mxfp8_w8a16_gemv",
        .mxfp8_w8a16_gemv_fast => "mxfp8_w8a16_gemv_fast",
        .mxfp8_w8a16_gemv_fast_w1 => "mxfp8_w8a16_gemv_fast_w1",
        .mxfp8_w8a16_gemv_m8 => "mxfp8_w8a16_gemv_m8",
        .mxfp8_w8a16_gemv_m8_w1 => "mxfp8_w8a16_gemv_m8_w1",
    };
    const rel_tol: f64 = 1.0e-5;
    const abs_tol: f64 = 1.0e-4;
    if (st.exceedsRel(rel_tol) or st.exceedsAbs(abs_tol)) {
        try out.print("[FAIL] deepseek_mxfp {s} M={d} N={d} K={d}: rel_l2={e:.4} max_abs={e:.4} (tol rel={e:.2} abs={e:.2})\n", .{
            label, m, n, k, st.rel_l2, st.max_abs, rel_tol, abs_tol,
        });
        return error.VerificationFailed;
    }
    try out.print("[PASS] deepseek_mxfp {s} M={d} N={d} K={d}: rel_l2={e:.4} max_abs={e:.4}\n", .{
        label, m, n, k, st.rel_l2, st.max_abs,
    });
}

pub fn runTestDeepSeekMxfp(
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
    try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp4_w4a16_gemm, "hix2_mxfp4_gemm_f16", 32, 64, 64);
    try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp4_w4a8_gemm, "hix2_mxfp4_w4a8_gemm", 32, 64, 64);
    try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemm, "hix2_mxfp8_w8a16_gemm", 32, 64, 64);
    try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp4_w4a16_gemv, "hix2_mxfp4_gemv_f16", 4, 64, 64);
    try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemv, "hix2_mxfp8_w8a16_gemv", 4, 64, 64);
    const is_metal = (device.gfxTarget(0) == hal.METAL_GFX_TARGET);
    try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp4_w4a16_gemm, "hix2_mxfp4_gemm_f16", 35, 65, 96);
    try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemm, "hix2_mxfp8_w8a16_gemm", 35, 65, 96);
    try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp4_w4a16_gemv, "hix2_mxfp4_gemv_f16", 3, 65, 96);
    try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemv, "hix2_mxfp8_w8a16_gemv", 3, 65, 96);
    if (is_metal) {
        if (device.getKernel(module, "hix2_mxfp4_gemm_64x64")) |_| {
            try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp4_w4a16_gemm_64x64, "hix2_mxfp4_gemm_64x64", 65, 65, 96);
            try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemm_64x64, "hix2_mxfp8_w8a16_gemm_64x64", 65, 65, 96);
        } else |_| {}
        if (device.getKernel(module, "hix2_mxfp8_w8a16_gemv_fast")) |_| {
            try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemv_fast, "hix2_mxfp8_w8a16_gemv_fast", 1, 65, 96);
            try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemv_fast, "hix2_mxfp8_w8a16_gemv_fast", 1, 64, 128);
            try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemv_fast_w1, "hix2_mxfp8_w8a16_gemv_fast_w1", 1, 65, 96);
            try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemv_fast_w1, "hix2_mxfp8_w8a16_gemv_fast_w1", 1, 64, 128);
            try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemv_m8, "hix2_mxfp8_w8a16_gemv_m8", 6, 65, 96);
            try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemv_m8_w1, "hix2_mxfp8_w8a16_gemv_m8_w1", 6, 65, 96);
            try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemm_16x64, "hix2_mxfp8_w8a16_gemm_16x64", 6, 65, 96);
        } else |_| {}
        if (device.getKernel(module, "hix2_mxfp4_gemm_64x128_f16")) |_| {
            try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp4_w4a16_gemm_64x128, "hix2_mxfp4_gemm_64x128_f16", 65, 131, 96);
        } else |_| {}
        if (device.getKernel(module, "hix2_mxfp8_w8a16_gemm_64x128")) |_| {
            try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemm_64x128, "hix2_mxfp8_w8a16_gemm_64x128", 65, 131, 96);
            try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemm_64x128_gs16, "hix2_mxfp8_w8a16_gemm_64x128", 65, 131, 96);
        } else |_| {}
    } else {
        try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp4_w4a16_gemm_64x128, "hix2_mxfp4_gemm_64x128_f16", 65, 131, 96);
        try runCase(allocator, device, q, sig, module, mem_kind, out, .mxfp8_w8a16_gemm_64x128, "hix2_mxfp8_w8a16_gemm_64x128", 65, 131, 96);
    }
    try out.print("[PASS] deepseek_mxfp: MXFP4/MXFP8 dense kernels within tolerance\n", .{});
}
