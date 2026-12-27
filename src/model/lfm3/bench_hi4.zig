//! Standalone 10-second unified HI4 vs FP16 silicon microbench (`hix2 bench hi4 [--iters I]`).
//! Benchmarks exact LFM3-1.7B shapes across M ∈ {1, 4, 8, 768, 4096} for g=32 and g=128 (sym + asym parity),
//! reports act_prep / kernel / total us, effective GB/s, effective TOPS, ratio vs FP16, and CPU FP32 parity.
const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const dense_gemm = @import("../dense_gemm.zig");
const hi4_dequant = @import("../../loader/hi4_dequant.zig");
const runner = @import("runner.zig");

const Shape = struct {
    name: []const u8,
    k: u32,
    n: u32,
    k_out: u32,
};

const lfm3_shapes = [_]Shape{
    .{ .name = "q_o_out", .k = 2048, .n = 2048, .k_out = 8 },
    .{ .name = "in_proj", .k = 2048, .n = 6144, .k_out = 8 },
    .{ .name = "w1_w3", .k = 2048, .n = 7680, .k_out = 8 },
    .{ .name = "w2", .k = 7680, .n = 2048, .k_out = 16 },
};

const m_list = [_]u32{ 1, 4, 8, 768, 4096 };
const g_list = [_]u32{ 32, 128 };

fn fwhtInPlace(buf: []f32, had_block: u32) void {
    const hb: usize = had_block;
    const norm: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hb)));
    var off: usize = 0;
    while (off < buf.len) : (off += hb) {
        var step: usize = 1;
        while (step < hb) : (step <<= 1) {
            var i: usize = 0;
            while (i < hb) : (i += step * 2) {
                var j: usize = 0;
                while (j < step) : (j += 1) {
                    const a = buf[off + i + j];
                    const b = buf[off + i + j + step];
                    buf[off + i + j] = a + b;
                    buf[off + i + j + step] = a - b;
                }
            }
        }
        for (buf[off .. off + hb]) |*v| v.* *= norm;
    }
}

fn clampI4(q: i32, lo: i32, hi: i32) i32 {
    return if (q < lo) lo else if (q > hi) hi else q;
}

fn roundF16(x: f32) f32 {
    const h: f16 = @floatCast(x);
    return @floatCast(h);
}

fn nibbleSigned(w: u32, j: u5) i32 {
    const raw: i32 = @intCast((w >> (j * 4)) & 0xF);
    return if (raw >= 8) raw - 16 else raw;
}

const ParityResult = struct {
    max_abs: f32,
    cos_sim: f64,
};

fn computeParity(
    allocator: std.mem.Allocator,
    x_h: []const f16,
    signs: []const i8,
    esc_cols: []const i32,
    wq: []const u32,
    s1: []const f16,
    s2: []const u8,
    sumq: []const i32,
    esc_cw8: []const i8,
    esc_cs: []const f16,
    gpu_out_h: []const f16,
    m: u32,
    n: u32,
    k: u32,
    g: u32,
    had_block: u32,
    k_out: u32,
    midrise16: bool,
    use_asym: bool,
) !ParityResult {
    const groups = k / g;
    const k_words = k / 8;
    const x_rot = try allocator.alloc(f32, k);
    defer allocator.free(x_rot);
    const aq = try allocator.alloc(i8, k);
    defer allocator.free(aq);
    const sa = try allocator.alloc(f32, groups);
    defer allocator.free(sa);
    const zp = try allocator.alloc(f32, groups);
    defer allocator.free(zp);
    const x_out = try allocator.alloc(f32, k_out);
    defer allocator.free(x_out);

    var max_abs: f32 = 0.0;
    var dot_ab: f64 = 0.0;
    var norm_a: f64 = 0.0;
    var norm_b: f64 = 0.0;
    const q_lo: i32 = if (use_asym) -8 else -7;

    // Sample up to 64 rows across N for fast (<50ms) CPU parity.
    const row_step: u32 = if (n > 64) n / 64 else 1;
    const check_m: u32 = @min(m, 8);
    for (0..check_m) |mi| {
        const xm = x_h[mi * k .. (mi + 1) * k];
        for (0..k) |c| x_rot[c] = @floatCast(xm[c]);
        for (0..k_out) |j| {
            const col: usize = @intCast(esc_cols[j]);
            x_out[j] = x_rot[col];
            x_rot[col] = 0.0;
        }
        for (0..k) |c| x_rot[c] *= @floatFromInt(signs[c]);
        fwhtInPlace(x_rot, had_block);

        for (0..groups) |gi| {
            const base = gi * g;
            var sa_f: f32 = 0.0;
            var zp_f: f32 = 0.0;
            var inv: f32 = 0.0;
            if (use_asym) {
                var vmin = x_rot[base];
                var vmax = x_rot[base];
                for (x_rot[base + 1 .. base + g]) |v| {
                    vmin = @min(vmin, v);
                    vmax = @max(vmax, v);
                }
                const span = vmax - vmin;
                if (span > 0.0 and std.math.isFinite(span)) {
                    sa_f = roundF16(@min(span / 15.0, 65504.0));
                    if (sa_f > 0.0 and std.math.isFinite(sa_f)) {
                        zp_f = roundF16(vmin + 8.0 * sa_f);
                        inv = 1.0 / sa_f;
                    }
                }
            } else {
                var amax: f32 = 0.0;
                for (x_rot[base .. base + g]) |v| amax = @max(amax, @abs(v));
                if (amax > 0.0 and std.math.isFinite(amax)) {
                    sa_f = roundF16(@min(amax / 7.0, 65504.0));
                    if (sa_f > 0.0 and std.math.isFinite(sa_f)) inv = 1.0 / sa_f;
                }
            }
            sa[gi] = sa_f;
            zp[gi] = zp_f;
            for (0..g) |off| {
                const c = base + off;
                if (inv > 0.0) {
                    const shifted = if (use_asym) x_rot[c] - zp_f else x_rot[c];
                    aq[c] = @intCast(clampI4(@intFromFloat(@round(shifted * inv)), q_lo, 7));
                } else {
                    aq[c] = 0;
                }
            }
        }

        var r: u32 = 0;
        while (r < n) : (r += row_step) {
            const wrow = wq[r * k_words .. (r + 1) * k_words];
            const s2row = s2[r * groups .. (r + 1) * groups];
            const sqrow = sumq[r * groups .. (r + 1) * groups];
            var acc: f32 = 0.0;
            for (0..groups) |gi| {
                const base = gi * g;
                var d: i32 = 0;
                var sum_a: i32 = 0;
                const g_words = g / 8;
                for (0..g_words) |gw| {
                    const w = wrow[gi * g_words + gw];
                    var j: u5 = 0;
                    while (j < 8) : (j += 1) {
                        const qa: i32 = aq[base + gw * 8 + j];
                        sum_a += qa;
                        d += qa * nibbleSigned(w, j);
                    }
                }
                const sa_sum: f32 = if (midrise16) roundF16(0.5 * @as(f32, @floatFromInt(sum_a)) * sa[gi]) else 0.0;
                var term = sa[gi] * @as(f32, @floatFromInt(d)) + sa_sum;
                if (use_asym) {
                    const sw_eff: f32 = @as(f32, @floatFromInt(sqrow[gi])) + (if (midrise16) 0.5 * @as(f32, @floatFromInt(g)) else 0.0);
                    term += zp[gi] * sw_eff;
                }
                acc += hi4_dequant.e4m3ToF32(s2row[gi]) * term;
            }
            var ref_v = acc * @as(f32, @floatCast(s1[r]));
            for (0..k_out) |j| {
                const ew: f32 = @as(f32, @floatFromInt(esc_cw8[r * k_out + j])) * @as(f32, @floatCast(esc_cs[j]));
                ref_v += x_out[j] * ew;
            }
            const got_v: f32 = @floatCast(gpu_out_h[mi * n + r]);
            const diff = @abs(got_v - ref_v);
            if (diff > max_abs) max_abs = diff;
            dot_ab += @as(f64, ref_v) * @as(f64, got_v);
            norm_a += @as(f64, ref_v) * @as(f64, ref_v);
            norm_b += @as(f64, got_v) * @as(f64, got_v);
        }
    }
    const denom = @sqrt(norm_a * norm_b);
    return .{
        .max_abs = max_abs,
        .cos_sim = if (denom > 0.0) dot_ab / denom else 0.0,
    };
}

fn syncWait(device: hal.DeviceHAL, q: hal.QueueHandle, sig: *hal.Signal) !void {
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 30_000_000_000);
}

fn usElapsed(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e3;
}

fn nextRand(state: *u64) f32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state.* = x;
    const u: f32 = @floatFromInt(x & 0xFFFF);
    return (u / 32767.5) - 1.0;
}

pub fn runBench(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    iters_in: u32,
    out: *std.Io.Writer,
) !void {
    const iters: u32 = if (iters_in == 0) 20 else @max(iters_in, 5);
    const k = try runner.loadKernels(allocator, io, device, hsaco_dir);
    const act_kern = k.hi4_act_prep orelse return error.MissingHi4Kernels;
    const tgt = device.gfxTarget(0);
    const is_rdna3 = tgt != hal.METAL_GFX_TARGET and tgt != hal.CPU_GFX_TARGET and tgt >= 110000;

    // Max dimensions across LFM3 shapes.
    const max_m: usize = 4096;
    const max_k: usize = 7680;
    const max_n: usize = 7680;
    const max_g: usize = 32;
    const max_k_out: usize = 16;

    const arena_bytes: usize = 640 * 1024 * 1024;
    var arena = try arena_mod.VramArena.init(device, 0, arena_bytes, mem_kind);
    defer arena.deinit(device);

    const x_sl = try arena.alloc(max_m * max_k * 2, 256);
    const wf16_sl = try arena.alloc(max_n * max_k * 2, 256);
    const wq_sl = try arena.alloc(max_n * (max_k / 8) * 4, 256);
    const s1_sl = try arena.alloc(max_n * 2, 256);
    const s2_sl = try arena.alloc(max_n * (max_k / max_g), 256);
    const sumq_sl = try arena.alloc(max_n * (max_k / max_g) * 4, 256);
    const signs_sl = try arena.alloc(max_k, 256);
    const esc_cols_sl = try arena.alloc(max_k_out * 4, 256);
    const esc_cw8_sl = try arena.alloc(max_n * max_k_out, 256);
    const esc_cs_sl = try arena.alloc(max_k_out * 2, 256);
    const aq_sl = try arena.alloc(max_m * (max_k / 8) * 4, 256);
    const sa_sl = try arena.alloc(max_m * (max_k / max_g) * 4, 256);
    const zp_sl = try arena.alloc(max_m * (max_k / max_g) * 2, 256);
    const x_out_sl = try arena.alloc(max_m * max_k_out * 2, 256);
    const out_sl = try arena.alloc(max_m * max_n * 2, 256);
    const out_f16_sl = try arena.alloc(max_m * max_n * 2, 256);
    const partial_bytes: usize = 32 * 1024 * 1024;
    const partial_sl = try arena.alloc(partial_bytes, 256);

    // Deterministic synthetic host buffers (realistic magnitudes).
    var rng: u64 = 0x123456789ABCDEF0;
    const x_host = try allocator.alloc(f16, max_m * max_k);
    defer allocator.free(x_host);
    for (x_host) |*v| v.* = @floatCast(nextRand(&rng) * 0.5);
    // Inject a few outlier spikes in columns 0..max_k
    for (0..8) |mi| {
        x_host[mi * max_k + 17] = @floatCast(6.0);
        x_host[mi * max_k + 503] = @floatCast(-5.5);
    }

    const wf16_host = try allocator.alloc(f16, 2048 * 7680);
    defer allocator.free(wf16_host);
    for (wf16_host) |*v| v.* = @floatCast(nextRand(&rng) * 0.05);

    const wq_host = try allocator.alloc(u32, max_n * (max_k / 8));
    defer allocator.free(wq_host);
    const s1_host = try allocator.alloc(f16, max_n);
    defer allocator.free(s1_host);
    const s2_host = try allocator.alloc(u8, max_n * (max_k / max_g));
    defer allocator.free(s2_host);
    const sumq_host = try allocator.alloc(i32, max_n * (max_k / max_g));
    defer allocator.free(sumq_host);
    const signs_host = try allocator.alloc(i8, max_k);
    defer allocator.free(signs_host);
    const esc_cols_host = [_]i32{ 17, 131, 259, 503, 701, 1029, 1311, 1705, 2113, 2501, 3077, 3601, 4123, 5009, 6147, 7103 };
    const esc_cw8_host = try allocator.alloc(i8, max_n * max_k_out);
    defer allocator.free(esc_cw8_host);
    const esc_cs_host = try allocator.alloc(f16, max_k_out);
    defer allocator.free(esc_cs_host);

    for (wq_host) |*w| {
        var x = rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        rng = x;
        w.* = @truncate(x);
    }
    for (s1_host) |*v| v.* = @floatCast(0.015 + @abs(nextRand(&rng)) * 0.025);
    for (s2_host) |*v| {
        var x = rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        rng = x;
        // Positive E4M3FN in reasonable scale range [0x20..0x46] (~0.0625..3.5)
        v.* = @intCast(0x20 + (x % 0x26));
    }
    for (signs_host) |*s| {
        var x = rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        rng = x;
        s.* = if ((x & 1) == 0) 1 else -1;
    }
    for (esc_cw8_host) |*e| {
        var x = rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        rng = x;
        e.* = @intCast(@as(i32, @intCast(x % 201)) - 100);
    }
    for (esc_cs_host) |*v| v.* = @floatCast(0.002 + @abs(nextRand(&rng)) * 0.004);

    try device.copyH2D(arena.buf, @intCast(x_sl.va - arena.buf.va), std.mem.sliceAsBytes(x_host));
    try device.copyH2D(arena.buf, @intCast(wf16_sl.va - arena.buf.va), std.mem.sliceAsBytes(wf16_host));
    try device.copyH2D(arena.buf, @intCast(wq_sl.va - arena.buf.va), std.mem.sliceAsBytes(wq_host));
    try device.copyH2D(arena.buf, @intCast(s1_sl.va - arena.buf.va), std.mem.sliceAsBytes(s1_host));
    try device.copyH2D(arena.buf, @intCast(s2_sl.va - arena.buf.va), std.mem.sliceAsBytes(s2_host));
    try device.copyH2D(arena.buf, @intCast(signs_sl.va - arena.buf.va), std.mem.sliceAsBytes(signs_host));
    try device.copyH2D(arena.buf, @intCast(esc_cols_sl.va - arena.buf.va), std.mem.sliceAsBytes(&esc_cols_host));
    try device.copyH2D(arena.buf, @intCast(esc_cw8_sl.va - arena.buf.va), std.mem.sliceAsBytes(esc_cw8_host));
    try device.copyH2D(arena.buf, @intCast(esc_cs_sl.va - arena.buf.va), std.mem.sliceAsBytes(esc_cs_host));

    const out_host = try allocator.alloc(f16, 8 * max_n);
    defer allocator.free(out_host);

    const pipe: hal.DispatchOpts = .{ .flush_doorbell = false };
    try out.print("[hi4-bench] arch_tgt={d} is_rdna3={} iters={d} (had_block=128, midrise16=1)\n", .{ tgt, is_rdna3, iters });
    try out.print("{s:<9} {s:>4} {s:>3} {s:>4} | {s:>7} {s:>7} {s:>7} | {s:>7} {s:>6} | {s:>7} {s:>6} | {s:>8} {s:>8} {s}\n", .{
        "shape", "M", "G", "Kout", "prep_us", "kern_us", "tot_us", "GB/s", "TOPS", "f16_us", "vs_f16", "max_err", "cos_sim", "route",
    });

    for (g_list) |g| {
        for (lfm3_shapes) |sh| {
            // Recompute sumq for current (n, k, g) for asym parity checks.
            const groups = sh.k / g;
            const g_words = g / 8;
            const k_words = sh.k / 8;
            for (0..sh.n) |r| {
                for (0..groups) |gi| {
                    var sw: i32 = 0;
                    for (0..g_words) |gw| {
                        const w = wq_host[r * k_words + gi * g_words + gw];
                        var j: u5 = 0;
                        while (j < 8) : (j += 1) sw += nibbleSigned(w, j);
                    }
                    sumq_host[r * groups + gi] = sw;
                }
            }
            try device.copyH2D(arena.buf, @intCast(sumq_sl.va - arena.buf.va), std.mem.sliceAsBytes(sumq_host[0 .. sh.n * groups]));

            const w_bytes: f64 = @floatFromInt(
                @as(usize, sh.n) * (sh.k / 2) +
                    @as(usize, sh.n) * groups +
                    @as(usize, sh.n) * 2 +
                    @as(usize, sh.n) * sh.k_out,
            );

            for (m_list) |m| {
                const h_meta = runner.Hi4Mat{
                    .wq = wq_sl.va,
                    .s1 = s1_sl.va,
                    .s2 = s2_sl.va,
                    .sumq = sumq_sl.va,
                    .signs = signs_sl.va,
                    .rows = sh.n,
                    .k = sh.k,
                    .group = g,
                    .esc_cols = esc_cols_sl.va,
                    .esc_col_w8 = esc_cw8_sl.va,
                    .esc_scale = esc_cs_sl.va,
                    .n_esc_cols = sh.k_out,
                    
                    
                    .use_asym_zp = false,
                    .had_block = 128,
                };
                const sel = runner.Runner.selectHi4GemmKernel(&k, h_meta, m, is_rdna3) orelse continue;

                const act_args = runner.Hi4ActPrepArgs{
                    .x_va = x_sl.va,
                    .rot_signs_va = signs_sl.va,
                    .esc_cols_va = esc_cols_sl.va,
                    .aq_va = aq_sl.va,
                    .sa_sum_va = sa_sl.va,
                    .zp_va = 0,
                    .x_out_va = x_out_sl.va,
                    .M = m,
                    .K = sh.k,
                    .had_block = 128,
                    .group_size = g,
                    .k_out = sh.k_out,
                    .flags = runner.HI4_FLAG_MIDRISE16,
                };
                const gemm_args = runner.Hi4GemmArgs{
                    .aq_va = aq_sl.va,
                    .sa_sum_va = sa_sl.va,
                    .zp_va = 0,
                    .wq_va = wq_sl.va,
                    .s1_va = s1_sl.va,
                    .s2_va = s2_sl.va,
                    .sumq_va = 0,
                    .x_out_va = x_out_sl.va,
                    .esc_cw8_va = esc_cw8_sl.va,
                    .esc_cs_va = esc_cs_sl.va,
                    .out_va = out_sl.va,
                    .M = m,
                    .N = sh.n,
                    .K = sh.k,
                    .out_stride = sh.n,
                    .k_out = sh.k_out,
                    .flags = runner.HI4_FLAG_MIDRISE16,
                };
                const act_grid = [3]u32{ (sh.k + 2047) / 2048, m, 1 };
                const gemm_grid = sel.grid(sh.n, m);

                // Warmup + parity check.
                try device.submitKernelEx(q, act_kern, act_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&act_args), null, pipe);
                try device.submitKernelEx(q, sel.kern, gemm_grid, .{ sel.threads, 1, 1 }, 0, std.mem.asBytes(&gemm_args), null, pipe);
                try syncWait(device, q, sig);

                const check_m: u32 = @min(m, 8);
                try device.copyD2H(std.mem.sliceAsBytes(out_host[0 .. @as(usize, check_m) * sh.n]), arena.buf, @intCast(out_sl.va - arena.buf.va));
                const parity = try computeParity(
                    allocator,
                    x_host,
                    signs_host,
                    &esc_cols_host,
                    wq_host,
                    s1_host,
                    s2_host,
                    sumq_host,
                    esc_cw8_host,
                    esc_cs_host,
                    out_host[0 .. @as(usize, check_m) * sh.n],
                    m,
                    sh.n,
                    sh.k,
                    g,
                    128,
                    sh.k_out,
                    true,
                    false,
                );

                // Time act_prep (best of batched loop for low launch jitter).
                const reps: u32 = if (m <= 8) iters else @max(@as(u32, 5), iters / 2);
                const t_prep0 = std.Io.Timestamp.now(io, .awake);
                for (0..reps) |_| {
                    try device.submitKernelEx(q, act_kern, act_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&act_args), null, pipe);
                }
                try syncWait(device, q, sig);
                const prep_us = usElapsed(io, t_prep0) / @as(f64, @floatFromInt(reps));

                // Time gemm/gemv alone.
                const t_k0 = std.Io.Timestamp.now(io, .awake);
                for (0..reps) |_| {
                    try device.submitKernelEx(q, sel.kern, gemm_grid, .{ sel.threads, 1, 1 }, 0, std.mem.asBytes(&gemm_args), null, pipe);
                }
                try syncWait(device, q, sig);
                const kern_us = usElapsed(io, t_k0) / @as(f64, @floatFromInt(reps));

                // Time total (act_prep + gemm/gemv back-to-back).
                const t_tot0 = std.Io.Timestamp.now(io, .awake);
                for (0..reps) |_| {
                    try device.submitKernelEx(q, act_kern, act_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&act_args), null, pipe);
                    try device.submitKernelEx(q, sel.kern, gemm_grid, .{ sel.threads, 1, 1 }, 0, std.mem.asBytes(&gemm_args), null, pipe);
                }
                try syncWait(device, q, sig);
                const tot_us = usElapsed(io, t_tot0) / @as(f64, @floatFromInt(reps));

                // Matching FP16 baseline.
                if (m < runner.gemm_min_m) {
                    const seg = [_]abi.Hix2BatchedDenseSeg{.{ .x_va = x_sl.va, .w_va = wf16_sl.va, .w_scale_va = 0, .out_va = out_f16_sl.va, .n_rows = sh.n, .ldx = sh.k, .ldo = sh.n, .out_f32 = 0 }};
                    try dense_gemm.submitBatchedMultiForArch(device, q, k.dense_multi, k.gemv_f16_multi, m, sh.k, &seg, null, pipe);
                } else {
                    const seg = [_]abi.Hix2DenseGemmSeg{.{ .x_va = x_sl.va, .w_va = wf16_sl.va, .out_va = out_f16_sl.va, .g_begin = 0, .g_end = 0, .n_rows = sh.n, .ldx = sh.k, .ldo = sh.n, .out_f32 = 0 }};
                    _ = try dense_gemm.submitExWithSplitK(device, q, q.dev_idx, k.gemm, m, sh.k, &seg, false, .{ .va = partial_sl.va, .bytes = partial_bytes }, null, pipe);
                }
                try syncWait(device, q, sig);

                const t_f0 = std.Io.Timestamp.now(io, .awake);
                for (0..reps) |_| {
                    if (m < runner.gemm_min_m) {
                        const seg = [_]abi.Hix2BatchedDenseSeg{.{ .x_va = x_sl.va, .w_va = wf16_sl.va, .w_scale_va = 0, .out_va = out_f16_sl.va, .n_rows = sh.n, .ldx = sh.k, .ldo = sh.n, .out_f32 = 0 }};
                        try dense_gemm.submitBatchedMultiForArch(device, q, k.dense_multi, k.gemv_f16_multi, m, sh.k, &seg, null, pipe);
                    } else {
                        const seg = [_]abi.Hix2DenseGemmSeg{.{ .x_va = x_sl.va, .w_va = wf16_sl.va, .out_va = out_f16_sl.va, .g_begin = 0, .g_end = 0, .n_rows = sh.n, .ldx = sh.k, .ldo = sh.n, .out_f32 = 0 }};
                        _ = try dense_gemm.submitExWithSplitK(device, q, q.dev_idx, k.gemm, m, sh.k, &seg, false, .{ .va = partial_sl.va, .bytes = partial_bytes }, null, pipe);
                    }
                }
                try syncWait(device, q, sig);
                const f16_us = usElapsed(io, t_f0) / @as(f64, @floatFromInt(reps));

                const gbps = w_bytes / (kern_us * 1.0e3);
                const flops: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(sh.n)) * @as(f64, @floatFromInt(sh.k));
                const tops = flops / (kern_us * 1.0e6);
                const vs_f16 = f16_us / tot_us;
                const route_name = if (sel.threads == 128 or sel.bm == 1 and sel.bn == 0) "gemv" else sel.tag;
                try out.print("{s:<9} {d:>4} {d:>3} {d:>4} | {d:>7.1} {d:>7.1} {d:>7.1} | {d:>7.1} {d:>6.2} | {d:>7.1} {d:>5.2}x | {d:>8.5} {d:>8.6} {s}\n", .{
                    sh.name, m, g, sh.k_out, prep_us, kern_us, tot_us, gbps, tops, f16_us, vs_f16, parity.max_abs, parity.cos_sim, route_name,
                });
            }
        }
        // Quick asym=true parity check on one representative shape (2048x2048, M=4).
        const sh = lfm3_shapes[0];
        const groups = sh.k / g;
        const g_words = g / 8;
        const k_words = sh.k / 8;
        for (0..sh.n) |r| {
            for (0..groups) |gi| {
                var sw: i32 = 0;
                for (0..g_words) |gw| {
                    const w = wq_host[r * k_words + gi * g_words + gw];
                    var j: u5 = 0;
                    while (j < 8) : (j += 1) sw += nibbleSigned(w, j);
                }
                sumq_host[r * groups + gi] = sw;
            }
        }
        try device.copyH2D(arena.buf, @intCast(sumq_sl.va - arena.buf.va), std.mem.sliceAsBytes(sumq_host[0 .. sh.n * groups]));
        for ([_]u32{ 1, 4, 768 }) |ma| {
            const hm = runner.Hi4Mat{
                .wq = wq_sl.va,
                .s1 = s1_sl.va,
                .s2 = s2_sl.va,
                .sumq = sumq_sl.va,
                .signs = signs_sl.va,
                .rows = sh.n,
                .k = sh.k,
                .group = g,
                .esc_cols = esc_cols_sl.va,
                .esc_col_w8 = esc_cw8_sl.va,
                .esc_scale = esc_cs_sl.va,
                .n_esc_cols = sh.k_out,
                
                
                .use_asym_zp = true,
                .had_block = 128,
            };
            const sel_a = runner.Runner.selectHi4GemmKernel(&k, hm, ma, is_rdna3) orelse continue;
            const aa = runner.Hi4ActPrepArgs{
                .x_va = x_sl.va,
                .rot_signs_va = signs_sl.va,
                .esc_cols_va = esc_cols_sl.va,
                .aq_va = aq_sl.va,
                .sa_sum_va = sa_sl.va,
                .zp_va = zp_sl.va,
                .x_out_va = x_out_sl.va,
                .M = ma,
                .K = sh.k,
                .had_block = 128,
                .group_size = g,
                .k_out = sh.k_out,
                .flags = runner.HI4_FLAG_MIDRISE16 | runner.HI4_FLAG_ASYM_ZP,
            };
            const ga = runner.Hi4GemmArgs{
                .aq_va = aq_sl.va,
                .sa_sum_va = sa_sl.va,
                .zp_va = zp_sl.va,
                .wq_va = wq_sl.va,
                .s1_va = s1_sl.va,
                .s2_va = s2_sl.va,
                .sumq_va = sumq_sl.va,
                .x_out_va = x_out_sl.va,
                .esc_cw8_va = esc_cw8_sl.va,
                .esc_cs_va = esc_cs_sl.va,
                .out_va = out_sl.va,
                .M = ma,
                .N = sh.n,
                .K = sh.k,
                .out_stride = sh.n,
                .k_out = sh.k_out,
                .flags = runner.HI4_FLAG_MIDRISE16 | runner.HI4_FLAG_ASYM_ZP,
            };
            try device.submitKernelEx(q, act_kern, .{ (sh.k + 2047) / 2048, ma, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&aa), null, pipe);
            try device.submitKernelEx(q, sel_a.kern, sel_a.grid(sh.n, ma), .{ sel_a.threads, 1, 1 }, 0, std.mem.asBytes(&ga), null, pipe);
            try syncWait(device, q, sig);
            const cm: u32 = @min(ma, 8);
            try device.copyD2H(std.mem.sliceAsBytes(out_host[0 .. @as(usize, cm) * sh.n]), arena.buf, @intCast(out_sl.va - arena.buf.va));
            const pa = try computeParity(
                allocator,
                x_host,
                signs_host,
                &esc_cols_host,
                wq_host,
                s1_host,
                s2_host,
                sumq_host,
                esc_cw8_host,
                esc_cs_host,
                out_host[0 .. @as(usize, cm) * sh.n],
                ma,
                sh.n,
                sh.k,
                g,
                128,
                sh.k_out,
                true,
                true,
            );
            try out.print("  [asym parity] M={d} G={d} N={d} K={d} max_err={d:.5} cos_sim={d:.6} route={s}\n", .{ ma, g, sh.n, sh.k, pa.max_abs, pa.cos_sim, sel_a.tag });
        }
    }
    try out.flush();
}
