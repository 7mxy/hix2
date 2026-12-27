//! CPU reference, ABI validation, and quality harness (cosine similarity & KLD)
//! for the opt-in W4A4 prefill GEMM (`kernels/hip/quant/w4a4_prefill.hip`).
const std = @import("std");
const abi = @import("abi");
const hi2_v7 = @import("../../quant/hi2_v7.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");

comptime {
    if (@sizeOf(abi.Hix2W4a4PackActArgs) != 48) @compileError("Hix2W4a4PackActArgs size mismatch");
    if (@sizeOf(abi.Hix2W4a4PackWArgs) != 56) @compileError("Hix2W4a4PackWArgs size mismatch");
    if (@sizeOf(abi.Hix2W4a4GemmArgs) != 88) @compileError("Hix2W4a4GemmArgs size mismatch");
    if (@sizeOf(abi.Hix2Ds41FwhtQuantStridedArgs) != 48) @compileError("Hix2Ds41FwhtQuantStridedArgs size mismatch");
    if (@sizeOf(abi.Hix2Hi2V7DecodeI4Args) != 48) @compileError("Hix2Hi2V7DecodeI4Args size mismatch");
    if (@sizeOf(abi.Hix2Hi2V7StripOutliersArgs) != 48) @compileError("Hix2Hi2V7StripOutliersArgs size mismatch");
}

fn clampI4(q: i32) i32 {
    if (q < -8) return -8;
    if (q > 7) return 7;
    return q;
}

fn nibbleSigned(w: u32, j: u5) i32 {
    const shift: u5 = j * 4;
    const raw: i32 = @intCast((w >> shift) & 0xF);
    return if (raw >= 8) raw - 16 else raw;
}

/// Exact integer reference matching `v_dot8_i32_i4` / `v_wmma_i32_16x16x16_iu4_w32`.
fn dot8I4Ref(a: u32, b: u32, c: i32) i32 {
    var acc: i32 = c;
    var j: u5 = 0;
    while (j < 8) : (j += 1) {
        acc += nibbleSigned(a, j) * nibbleSigned(b, j);
    }
    return acc;
}

fn f32ToF16Round(x: f32) f32 {
    const h: f16 = @floatCast(x);
    return @floatCast(h);
}

fn packGroup32ActAsym(src: []const f32, out_words: []u32) struct { sa: f32, zp: f32 } {
    var vmin: f32 = src[0];
    var vmax: f32 = src[0];
    for (src[1..32]) |v| {
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }
    const span = vmax - vmin;
    const sa: f32 = if (span > 0.0 and std.math.isFinite(span)) span * (1.0 / 15.0) else 0.0;
    const zp: f32 = if (sa > 0.0) vmin + 8.0 * sa else 0.0;
    const inv: f32 = if (sa > 0.0) 1.0 / sa else 0.0;
    @memset(out_words[0..4], 0);
    for (0..32) |i| {
        const q = if (sa > 0.0) clampI4(@intFromFloat(@round((src[i] - zp) * inv))) else 0;
        const nib: u32 = @as(u32, @bitCast(q)) & 0xF;
        out_words[i >> 3] |= nib << @intCast((i & 7) * 4);
    }
    return .{ .sa = sa, .zp = zp };
}

fn packGroup32WSym(src: []const f32, out_words: []u32) struct { ws: f32, sumq: i16 } {
    var amax: f32 = 0.0;
    for (src[0..32]) |v| amax = @max(amax, @abs(v));
    var ws: f32 = 0.0;
    var inv: f32 = 0.0;
    if (amax > 0.0 and std.math.isFinite(amax)) {
        const raw = @min(amax * (1.0 / 7.0), 65504.0);
        ws = f32ToF16Round(raw);
        if (ws > 0.0 and std.math.isFinite(ws)) inv = 1.0 / ws else ws = 0.0;
    }
    @memset(out_words[0..4], 0);
    var sq: i32 = 0;
    for (0..32) |i| {
        const q = if (inv > 0.0) clampI4(@intFromFloat(@round(src[i] * inv))) else 0;
        sq += q;
        const nib: u32 = @as(u32, @bitCast(q)) & 0xF;
        out_words[i >> 3] |= nib << @intCast((i & 7) * 4);
    }
    return .{ .ws = ws, .sumq = @intCast(sq) };
}

pub const QualityMetrics = struct {
    cosine: f64,
    sym_kld: f64,
    max_abs_err: f64,
};

pub fn evalW4a4Metrics(ref_y: []const f32, test_y: []const f32, rows: usize, cols: usize) QualityMetrics {
    var dot: f64 = 0.0;
    var nr: f64 = 0.0;
    var nt: f64 = 0.0;
    var max_err: f64 = 0.0;
    for (ref_y, test_y) |r, t| {
        dot += @as(f64, r) * @as(f64, t);
        nr += @as(f64, r) * @as(f64, r);
        nt += @as(f64, t) * @as(f64, t);
        max_err = @max(max_err, @abs(@as(f64, r) - @as(f64, t)));
    }
    const cos = if (nr > 0.0 and nt > 0.0) dot / (@sqrt(nr) * @sqrt(nt)) else 0.0;

    // Mean symmetric KL divergence over row-wise softmax distributions.
    var kld_sum: f64 = 0.0;
    for (0..rows) |m| {
        const r_row = ref_y[m * cols ..][0..cols];
        const t_row = test_y[m * cols ..][0..cols];
        var r_max: f64 = r_row[0];
        var t_max: f64 = t_row[0];
        for (1..cols) |c| {
            r_max = @max(r_max, r_row[c]);
            t_max = @max(t_max, t_row[c]);
        }
        var r_den: f64 = 0.0;
        var t_den: f64 = 0.0;
        for (0..cols) |c| {
            r_den += @exp(@as(f64, r_row[c]) - r_max);
            t_den += @exp(@as(f64, t_row[c]) - t_max);
        }
        var kl: f64 = 0.0;
        for (0..cols) |c| {
            const p = @max(@exp(@as(f64, r_row[c]) - r_max) / r_den, 1e-12);
            const q = @max(@exp(@as(f64, t_row[c]) - t_max) / t_den, 1e-12);
            kl += 0.5 * (p * @log(p / q) + q * @log(q / p));
        }
        kld_sum += kl;
    }
    return .{
        .cosine = cos,
        .sym_kld = kld_sum / @as(f64, @floatFromInt(rows)),
        .max_abs_err = max_err,
    };
}

test "W4A4 dot8 reference parity, cosine similarity, and KLD quality harness" {
    const alloc = std.testing.allocator;
    const M: usize = 8;
    const N: usize = 32;
    const K: usize = 128;
    const groups: usize = K / 32;
    const k_words: usize = K / 8;

    const x = try alloc.alloc(f32, M * K);
    defer alloc.free(x);
    const w = try alloc.alloc(f32, N * K);
    defer alloc.free(w);
    const ref_y = try alloc.alloc(f32, M * N);
    defer alloc.free(ref_y);
    const w4a4_y = try alloc.alloc(f32, M * N);
    defer alloc.free(w4a4_y);
    const aq = try alloc.alloc(u32, M * k_words);
    defer alloc.free(aq);
    const sa = try alloc.alloc(f32, M * groups);
    defer alloc.free(sa);
    const zp = try alloc.alloc(f32, M * groups);
    defer alloc.free(zp);
    const wq = try alloc.alloc(u32, N * k_words);
    defer alloc.free(wq);
    const ws = try alloc.alloc(f32, N * groups);
    defer alloc.free(ws);
    const sumq = try alloc.alloc(i16, N * groups);
    defer alloc.free(sumq);

    // Deterministic synthetic Gaussian-like + mild outlier matrix (rotated activation style).
    var rng = std.Random.DefaultPrng.init(0xD541_4A40);
    const r = rng.random();
    for (x, 0..) |*v, i| {
        const base = (r.float(f32) + r.float(f32) + r.float(f32) - 1.5) * 0.8;
        v.* = if (i % 79 == 0) base * 2.2 else base;
    }
    for (w, 0..) |*v, i| {
        const base = (r.float(f32) + r.float(f32) - 1.0) * 0.35;
        v.* = if (i % 67 == 0) base * 1.8 else base;
    }

    for (0..M) |m| {
        for (0..groups) |g| {
            const qm = packGroup32ActAsym(x[m * K + g * 32 ..][0..32], aq[m * k_words + g * 4 ..][0..4]);
            sa[m * groups + g] = qm.sa;
            zp[m * groups + g] = qm.zp;
        }
    }
    for (0..N) |n| {
        for (0..groups) |g| {
            const qw = packGroup32WSym(w[n * K + g * 32 ..][0..32], wq[n * k_words + g * 4 ..][0..4]);
            ws[n * groups + g] = qw.ws;
            sumq[n * groups + g] = qw.sumq;
            try std.testing.expect(qw.sumq >= -256 and qw.sumq <= 224);
        }
    }

    for (0..M) |m| {
        for (0..N) |n| {
            var rf: f32 = 0.0;
            var qf: f32 = 0.0;
            for (0..K) |k| {
                rf += x[m * K + k] * w[n * K + k];
            }
            for (0..groups) |g| {
                var d: i32 = 0;
                for (0..4) |wi| {
                    d = dot8I4Ref(aq[m * k_words + g * 4 + wi], wq[n * k_words + g * 4 + wi], d);
                }
                const wsg = ws[n * groups + g];
                const sqg: f32 = @floatFromInt(sumq[n * groups + g]);
                qf += wsg * (sa[m * groups + g] * @as(f32, @floatFromInt(d)) + zp[m * groups + g] * sqg);
            }
            ref_y[m * N + n] = rf;
            w4a4_y[m * N + n] = qf;
        }
    }

    // Verify exact equivalence against dequantized FP32 dot product.
    for (0..M) |m| {
        for (0..N) |n| {
            var dq: f32 = 0.0;
            for (0..groups) |g| {
                for (0..32) |i| {
                    const aw = aq[m * k_words + g * 4 + (i >> 3)];
                    const ww = wq[n * k_words + g * 4 + (i >> 3)];
                    const ai: f32 = @floatFromInt(nibbleSigned(aw, @intCast(i & 7)));
                    const wi: f32 = @floatFromInt(nibbleSigned(ww, @intCast(i & 7)));
                    dq += (sa[m * groups + g] * ai + zp[m * groups + g]) * (ws[n * groups + g] * wi);
                }
            }
            try std.testing.expectApproxEqAbs(dq, w4a4_y[m * N + n], 1e-3);
        }
    }

    const metrics = evalW4a4Metrics(ref_y, w4a4_y, M, N);
    try std.testing.expect(metrics.cosine > 0.98);
    try std.testing.expect(metrics.sym_kld < 0.05);
    try std.testing.expect(metrics.max_abs_err < 1.5);
}

test "W4A4 ABI sizes match C headers" {
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(abi.Hix2W4a4PackActArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(abi.Hix2W4a4PackWArgs));
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(abi.Hix2W4a4GemmArgs));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(abi.Hix2Ds41FwhtQuantStridedArgs));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(abi.Hix2Hi2V7DecodeI4Args));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(abi.Hix2Hi2V7StripOutliersArgs));
}

pub const Hix2Hi4V2ActPrepArgs = extern struct {
    x_va: u64,
    rot_signs_va: u64,
    esc_cols_va: u64,
    aq_va: u64,
    sa_sum_va: u64,
    zp_va: u64,
    x_out_va: u64,
    M: u32,
    K: u32,
    had_block: u32,
    group_size: u32,
    k_out: u32,
    flags: u32,
};

pub const Hix2Hi4V2GemmArgs = extern struct {
    aq_va: u64,
    sa_sum_va: u64,
    zp_va: u64,
    wq_va: u64,
    s1_va: u64,
    s2_va: u64,
    sumq_va: u64,
    x_out_va: u64,
    esc_cw8_va: u64,
    esc_cs_va: u64,
    out_va: u64,
    M: u32,
    N: u32,
    K: u32,
    out_stride: u32,
    k_out: u32,
    flags: u32,
};

comptime {
    if (@sizeOf(Hix2Hi4V2ActPrepArgs) != 80) @compileError("Hix2Hi4V2ActPrepArgs size mismatch");
    if (@sizeOf(Hix2Hi4V2GemmArgs) != 112) @compileError("Hix2Hi4V2GemmArgs size mismatch");
}

fn hi4V2FwhtBlock(v: []f32) void {
    const n = v.len;
    var step: usize = 1;
    while (step < n) : (step <<= 1) {
        var i: usize = 0;
        while (i < n) : (i += 2 * step) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    const norm: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(n)));
    for (v) |*x| x.* *= norm;
}

test "HI4 v2 fused 2-kernel math matches exact midrise16 x sym15/asym16 across had_block/G/K_out" {
    const alloc = std.testing.allocator;
    const hi4_dequant = @import("../../loader/hi4_dequant.zig");
    const M: usize = 4;
    const N: usize = 16;
    const K: usize = 256;

    var rng = std.Random.DefaultPrng.init(0x4142_F00D);
    const rand = rng.random();

    const w_words = K / 8;
    const wq = try alloc.alloc(u32, N * w_words);
    defer alloc.free(wq);
    for (wq) |*w| w.* = rand.int(u32);

    var s1_f16: [N]u16 = undefined;
    for (0..N) |r| s1_f16[r] = @bitCast(@as(f16, @floatCast(0.05 + rand.float(f32) * 0.1)));

    var signs: [K]i8 = undefined;
    for (&signs) |*s| s.* = if (rand.boolean()) 1 else -1;

    var x_raw: [M * K]f32 = undefined;
    for (&x_raw) |*x| x.* = (rand.float(f32) + rand.float(f32) - 1.0) * 1.1;

    for ([_]usize{ 32, 128 }) |had_block| {
        for ([_]usize{ 32, 128 }) |group_size| {
            const groups = K / group_size;
            const s2 = try alloc.alloc(u8, N * groups);
            defer alloc.free(s2);
            const sumq = try alloc.alloc(i16, N * groups);
            defer alloc.free(sumq);
            for (0..N) |r| {
                for (0..groups) |g| {
                    s2[r * groups + g] = @intCast(rand.intRangeAtMost(u8, 0x28, 0x3F));
                    var sw: i32 = 0;
                    for (0..group_size) |i| {
                        const word = wq[r * w_words + (g * group_size + i) / 8];
                        sw += nibbleSigned(word, @intCast(i & 7));
                    }
                    sumq[r * groups + g] = @intCast(sw);
                }
            }

            for ([_]usize{ 0, 8, 16 }) |k_out| {
                var esc_cols: [16]i32 = undefined;
                for (0..k_out) |j| esc_cols[j] = @intCast(j * 13 + 3);
                const esc_cw8 = try alloc.alloc(i8, N * k_out);
                defer alloc.free(esc_cw8);
                var esc_cs: [16]u16 = undefined;
                for (0..k_out) |j| esc_cs[j] = @bitCast(@as(f16, 0.25));
                for (esc_cw8) |*cw| cw.* = @intCast(rand.intRangeAtMost(i32, -64, 64));

                for ([_]bool{ false, true }) |use_asym| {
                    const w_dq_base = try hi4_dequant.dequantize(alloc, .{
                        .rows = N,
                        .cols = K,
                        .group = group_size,
                        .rotation = true,
                        .version = .v2,
                        .had_block = had_block,
                        .midrise16 = true,
                    }, .{
                        .weight = std.mem.sliceAsBytes(wq),
                        .row_scale = std.mem.sliceAsBytes(&s1_f16),
                        .group_scale = s2,
                        .rot_signs = std.mem.sliceAsBytes(&signs),
                    });
                    defer alloc.free(w_dq_base);

                    const aq = try alloc.alloc(u32, M * w_words);
                    defer alloc.free(aq);
                    const sa_arr = try alloc.alloc(f32, M * groups);
                    defer alloc.free(sa_arr);
                    const sa_sum_arr = try alloc.alloc(f32, M * groups);
                    defer alloc.free(sa_sum_arr);
                    const zp_arr = try alloc.alloc(f32, M * groups);
                    defer alloc.free(zp_arr);
                    var x_out: [M * 16]f32 = @splat(0.0);

                    for (0..M) |m| {
                        var row: [K]f32 = undefined;
                        @memcpy(&row, x_raw[m * K ..][0..K]);
                        for (0..k_out) |j| {
                            const c: usize = @intCast(esc_cols[j]);
                            x_out[m * 16 + j] = row[c];
                            row[c] = 0.0;
                        }
                        for (0..K) |c| row[c] *= @floatFromInt(signs[c]);
                        var b: usize = 0;
                        while (b < K) : (b += had_block) hi4V2FwhtBlock(row[b..][0..had_block]);

                        for (0..groups) |g| {
                            const slice = row[g * group_size ..][0..group_size];
                            @memset(aq[m * w_words + g * (group_size / 8) ..][0 .. group_size / 8], 0);
                            var sa: f32 = 0.0;
                            var zp: f32 = 0.0;
                            var sum_a: i32 = 0;
                            if (use_asym) {
                                var vmin = slice[0];
                                var vmax = slice[0];
                                for (slice[1..]) |xv| {
                                    vmin = @min(vmin, xv);
                                    vmax = @max(vmax, xv);
                                }
                                const span = vmax - vmin;
                                if (span > 0.0) {
                                    sa = f32ToF16Round(@min(span / 15.0, 65504.0));
                                    if (sa > 0.0) zp = f32ToF16Round(vmin + 8.0 * sa);
                                }
                                for (0..group_size) |i| {
                                    const q = if (sa > 0.0) clampI4(@intFromFloat(@round((slice[i] - zp) / sa))) else 0;
                                    sum_a += q;
                                    aq[m * w_words + g * (group_size / 8) + (i >> 3)] |= (@as(u32, @bitCast(q)) & 0xF) << @intCast((i & 7) * 4);
                                }
                            } else {
                                var amax: f32 = 0.0;
                                for (slice) |xv| amax = @max(amax, @abs(xv));
                                if (amax > 0.0) sa = f32ToF16Round(@min(amax / 7.0, 65504.0));
                                for (0..group_size) |i| {
                                    var q: i32 = if (sa > 0.0) @intFromFloat(@round(slice[i] / sa)) else 0;
                                    q = std.math.clamp(q, -7, 7);
                                    sum_a += q;
                                    aq[m * w_words + g * (group_size / 8) + (i >> 3)] |= (@as(u32, @bitCast(q)) & 0xF) << @intCast((i & 7) * 4);
                                }
                            }
                            sa_arr[m * groups + g] = sa;
                            sa_sum_arr[m * groups + g] = f32ToF16Round(0.5 * @as(f32, @floatFromInt(sum_a)) * sa);
                            zp_arr[m * groups + g] = zp;
                        }
                    }

                    for (0..M) |m| {
                        for (0..N) |r| {
                            const s1: f32 = @floatCast(@as(f16, @bitCast(s1_f16[r])));
                            var acc_k2: f32 = 0.0;
                            var acc_ref: f64 = 0.0;
                            for (0..groups) |g| {
                                const s2_f = hi4_dequant.e4m3ToF32(s2[r * groups + g]);
                                const sa = sa_arr[m * groups + g];
                                const sa_sum = sa_sum_arr[m * groups + g];
                                const zp = zp_arr[m * groups + g];
                                var d: i32 = 0;
                                for (0..group_size / 8) |wi| {
                                    d = dot8I4Ref(
                                        aq[m * w_words + g * (group_size / 8) + wi],
                                        wq[r * w_words + g * (group_size / 8) + wi],
                                        d,
                                    );
                                }
                                var term = sa * @as(f32, @floatFromInt(d)) + sa_sum;
                                if (use_asym) term += zp * (@as(f32, @floatFromInt(sumq[r * groups + g])) + 0.5 * @as(f32, @floatFromInt(group_size)));
                                acc_k2 += s2_f * term;

                                for (0..group_size) |i| {
                                    const aw = aq[m * w_words + g * (group_size / 8) + (i >> 3)];
                                    const ww = wq[r * w_words + g * (group_size / 8) + (i >> 3)];
                                    const w_eff = @as(f64, @floatFromInt(nibbleSigned(ww, @intCast(i & 7)))) + 0.5;
                                    const a_eff = @as(f64, sa) * @as(f64, @floatFromInt(nibbleSigned(aw, @intCast(i & 7)))) + @as(f64, zp);
                                    acc_ref += @as(f64, s2_f) * w_eff * a_eff;
                                }
                            }
                            var y_k2 = acc_k2 * s1;
                            var y_ref = acc_ref * @as(f64, s1);
                            for (0..k_out) |j| {
                                const cs: f32 = @floatCast(@as(f16, @bitCast(esc_cs[j])));
                                const ew = @as(f32, @floatFromInt(esc_cw8[r * k_out + j])) * cs;
                                y_k2 += x_out[m * 16 + j] * ew;
                                y_ref += @as(f64, x_out[m * 16 + j]) * @as(f64, ew);
                            }
                            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(y_ref)), y_k2, 0.05);
                        }
                    }
                }
            }
        }
    }
}

fn fwht128InPlaceF32(v: []f32) void {
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    const norm: f32 = 1.0 / @sqrt(128.0);
    for (v) |*x| x.* *= norm;
}

fn colSign(seed: u32, idx: u32) f32 {
    const h: u32 = (seed ^ idx) *% 2654435761;
    return if ((h >> 31) != 0) -1.0 else 1.0;
}

/// Exact CPU mirror of `hix2_hi2_v7_decode_to_i4_g32`.
fn refDecodeHi2V7ToI4G32(
    alloc: std.mem.Allocator,
    cid: u8,
    is_soa: bool,
    codes: []const u32,
    exp_u4: hi2_v7.MicroExpU4,
    draft_scale: ?[]const u16,
    draft_zp: ?[]const u16,
    rows: u32,
    cols: u32,
    w4nl_lut: ?[16]i8,
    wq: []u32,
    ws: []f32,
    sumq: []i16,
) !void {
    const groups: usize = cols / 32;
    const k_words: usize = cols / 8;
    const q_buf = try alloc.alloc(i8, @as(usize, rows) * cols);
    defer alloc.free(q_buf);
    try hi2_v7.decodeSliceToI8(cid, is_soa, codes, rows, cols, null, null, w4nl_lut, false, q_buf);

    var tmp: [32]f32 = undefined;
    if (cid == hi2_v7.V7_DRAFT_U2_CODE_ID) {
        const ds = draft_scale orelse return error.MissingDraftU2Params;
        const dz = draft_zp orelse return error.MissingDraftU2Params;
        const n_grp128: usize = cols / hi2_v7.DRAFT_U2_GROUP_SIZE;
        for (0..rows) |r| {
            for (0..groups) |g| {
                const sc: f32 = @floatCast(@as(f16, @bitCast(ds[r * n_grp128 + (g >> 2)])));
                const zp: f32 = @floatCast(@as(f16, @bitCast(dz[r * n_grp128 + (g >> 2)])));
                for (0..32) |i| {
                    tmp[i] = zp + sc * @as(f32, @floatFromInt(q_buf[r * cols + g * 32 + i]));
                }
                const qw = packGroup32WSym(&tmp, wq[r * k_words + g * 4 ..][0..4]);
                ws[r * groups + g] = qw.ws;
                sumq[r * groups + g] = qw.sumq;
            }
        }
    } else {
        const n_blk: usize = if (exp_u4.blk_k > 0) cols / exp_u4.blk_k else 0;
        const row_exp_bytes: usize = n_blk / 2;
        for (0..rows) |r| {
            for (0..groups) |g| {
                const p2: f32 = if (exp_u4.blk_k > 0) blk: {
                    const d = hi2_v7.MicroExpU4.unpack(exp_u4.packed_u4[r * row_exp_bytes ..][0..row_exp_bytes], (g * 32) / exp_u4.blk_k);
                    break :blk @bitCast((@as(u32, 127) - @as(u32, d)) << 23);
                } else 1.0;
                for (0..32) |i| {
                    tmp[i] = @as(f32, @floatFromInt(q_buf[r * cols + g * 32 + i])) * p2;
                }
                const qw = packGroup32WSym(&tmp, wq[r * k_words + g * 4 ..][0..4]);
                ws[r * groups + g] = qw.ws;
                sumq[r * groups + g] = qw.sumq;
            }
        }
    }
}

test "HI2 v7 decode_to_i4_g32 + w4a4_prefill + f64 oracle across v7 codecs" {
    const alloc = std.testing.allocator;
    const M: usize = 8;
    const rows: u32 = 32;
    const cols: u32 = 128;
    const groups: usize = cols / 32;
    const k_words: usize = cols / 8;

    const cids = [_]u8{
        hi2_v7.V7_W4NL_PERM_CODE_ID,
        hi2_v7.V7_MXFP_E2M1_K2_CODE_ID,
        hi2_v7.V7_MXFP_E2M1_K3_CODE_ID,
        hi2_v7.V7_DRAFT_U2_CODE_ID,
    };

    var rng = std.Random.DefaultPrng.init(0x7007_1414);
    const rand = rng.random();

    const x_rot = try alloc.alloc(f32, M * cols);
    defer alloc.free(x_rot);
    for (x_rot) |*v| v.* = (rand.float(f32) + rand.float(f32) + rand.float(f32) - 1.5) * 0.7;

    const aq = try alloc.alloc(u32, M * k_words);
    defer alloc.free(aq);
    const sa = try alloc.alloc(f32, M * groups);
    defer alloc.free(sa);
    const zp = try alloc.alloc(f32, M * groups);
    defer alloc.free(zp);
    for (0..M) |m| {
        for (0..groups) |g| {
            const qm = packGroup32ActAsym(x_rot[m * cols + g * 32 ..][0..32], aq[m * k_words + g * 4 ..][0..4]);
            sa[m * groups + g] = qm.sa;
            zp[m * groups + g] = qm.zp;
        }
    }

    const wq = try alloc.alloc(u32, rows * k_words);
    defer alloc.free(wq);
    const ws = try alloc.alloc(f32, rows * groups);
    defer alloc.free(ws);
    const sumq = try alloc.alloc(i16, rows * groups);
    defer alloc.free(sumq);
    const w_f64 = try alloc.alloc(f64, rows * cols);
    defer alloc.free(w_f64);
    const ref_y = try alloc.alloc(f32, M * rows);
    defer alloc.free(ref_y);
    const test_y = try alloc.alloc(f32, M * rows);
    defer alloc.free(test_y);

    for (cids) |cid| {
        const spec = try hi2_v7.codeSpecV7(cid);
        const n_rt: usize = rows / hi2_v7.TILE_H_V7;
        const n_kt: usize = cols / hi2_v7.TILE_W_V7;
        const codes = try alloc.alloc(u32, n_rt * n_kt * spec.n_words);
        defer alloc.free(codes);
        for (codes) |*c| c.* = rand.int(u32);

        const row_scale = try alloc.alloc(f32, rows);
        defer alloc.free(row_scale);
        const qad_mult = try alloc.alloc(f32, rows);
        defer alloc.free(qad_mult);
        for (0..rows) |r| {
            row_scale[r] = 0.02 + rand.float(f32) * 0.04;
            qad_mult[r] = 0.9 + rand.float(f32) * 0.2;
        }

        const blk_k: u32 = if (cid == hi2_v7.V7_DRAFT_U2_CODE_ID) 0 else 32;
        const exp_len: usize = if (blk_k > 0) @as(usize, rows) * (cols / blk_k) / 2 else 0;
        const exp_bytes = try alloc.alloc(u8, exp_len);
        defer alloc.free(exp_bytes);
        for (exp_bytes) |*eb| {
            eb.* = @as(u8, rand.intRangeAtMost(u8, 0, 3)) | (@as(u8, rand.intRangeAtMost(u8, 0, 3)) << 4);
        }
        const exp_u4 = hi2_v7.MicroExpU4{ .blk_k = blk_k, .packed_u4 = exp_bytes };

        const ds_len: usize = if (cid == hi2_v7.V7_DRAFT_U2_CODE_ID) @as(usize, rows) * (cols / 128) else 0;
        const draft_sc = try alloc.alloc(u16, ds_len);
        defer alloc.free(draft_sc);
        const draft_zp = try alloc.alloc(u16, ds_len);
        defer alloc.free(draft_zp);
        for (0..ds_len) |i| {
            draft_sc[i] = @bitCast(@as(f16, @floatCast(0.08 + rand.float(f32) * 0.12)));
            draft_zp[i] = @bitCast(@as(f16, @floatCast(-0.15 + rand.float(f32) * 0.05)));
        }

        const empty_strip = hi2_v7.OutlierStrip{ .k_out = 0, .idx = &.{}, .w = &.{}, .scale = &.{} };
        try hi2_v7.dequantSliceToF64(
            cid,
            false,
            codes,
            row_scale,
            qad_mult,
            exp_u4,
            empty_strip,
            if (ds_len > 0) draft_sc else null,
            if (ds_len > 0) draft_zp else null,
            rows,
            cols,
            128,
            null,
            null,
            null,
            false,
            alloc,
            w_f64,
        );

        try refDecodeHi2V7ToI4G32(
            alloc,
            cid,
            false,
            codes,
            exp_u4,
            if (ds_len > 0) draft_sc else null,
            if (ds_len > 0) draft_zp else null,
            rows,
            cols,
            null,
            wq,
            ws,
            sumq,
        );

        for (0..rows) |r| {
            for (0..groups) |g| {
                try std.testing.expect(sumq[r * groups + g] >= -256 and sumq[r * groups + g] <= 224);
            }
        }

        for (0..M) |m| {
            for (0..rows) |r| {
                var rf: f64 = 0.0;
                for (0..cols) |k| rf += @as(f64, x_rot[m * cols + k]) * w_f64[r * cols + k];
                ref_y[m * rows + r] = @floatCast(rf);

                var qf: f32 = 0.0;
                for (0..groups) |g| {
                    var d: i32 = 0;
                    for (0..4) |wi| d = dot8I4Ref(aq[m * k_words + g * 4 + wi], wq[r * k_words + g * 4 + wi], d);
                    const sqg: f32 = @floatFromInt(sumq[r * groups + g]);
                    qf += ws[r * groups + g] * (sa[m * groups + g] * @as(f32, @floatFromInt(d)) + zp[m * groups + g] * sqg);
                }
                const rs: f32 = if (cid == hi2_v7.V7_DRAFT_U2_CODE_ID) 1.0 else row_scale[r];
                test_y[m * rows + r] = qf * rs * qad_mult[r];
            }
        }

        const metrics = evalW4a4Metrics(ref_y, test_y, M, rows);
        try std.testing.expect(metrics.cosine > 0.96);
        try std.testing.expect(std.math.isFinite(metrics.max_abs_err));
    }
}

test "HI2 v7 K_out outlier strip protects W4A4 sa[m,g] and residual epilogue restores f64 oracle" {
    const alloc = std.testing.allocator;
    const M: usize = 8;
    const rows: u32 = 32;
    const cols: u32 = 128;
    const groups: usize = cols / 32;
    const k_words: usize = cols / 8;
    const out_idx = [_]u16{ 3, 29, 67, 113 };

    var rng = std.Random.DefaultPrng.init(0xC007_0040);
    const rand = rng.random();

    const spec = try hi2_v7.codeSpecV7(hi2_v7.V7_W4NL_PERM_CODE_ID);
    const codes = try alloc.alloc(u32, (rows / 16) * (cols / 16) * spec.n_words);
    defer alloc.free(codes);
    for (codes) |*c| c.* = rand.int(u32);

    var row_scale: [rows]f32 = undefined;
    var out_w: [rows * out_idx.len]i8 = undefined;
    var out_scale: [rows]u16 = undefined;
    for (0..rows) |r| {
        row_scale[r] = 0.02 + rand.float(f32) * 0.02;
        out_scale[r] = @bitCast(@as(f16, 0.25));
        for (0..out_idx.len) |j| out_w[r * out_idx.len + j] = @intCast(rand.intRangeAtMost(i32, -80, 80));
    }
    const strip = hi2_v7.OutlierStrip{ .k_out = out_idx.len, .idx = &out_idx, .w = &out_w, .scale = &out_scale };
    const empty_exp = hi2_v7.MicroExpU4{ .blk_k = 0, .packed_u4 = &.{} };

    // Build unrotated x_raw with huge 100x spikes on the 4 Tier-1 outlier columns.
    const x_raw = try alloc.alloc(f32, M * cols);
    defer alloc.free(x_raw);
    const x_clean = try alloc.alloc(f32, M * cols);
    defer alloc.free(x_clean);
    for (0..M) |m| {
        for (0..cols) |k| x_raw[m * cols + k] = (rand.float(f32) - 0.5) * 1.2;
        for (out_idx) |col| x_raw[m * cols + col] = if (rand.boolean()) 120.0 else -120.0;
    }
    @memcpy(x_clean, x_raw);
    for (0..M) |m| {
        for (out_idx) |col| x_clean[m * cols + col] = 0.0;
    }

    // Rotate base weights (matching HI2 v7 inner FWHT) in f64 oracle space.
    const w_rot_f64 = try alloc.alloc(f64, rows * cols);
    defer alloc.free(w_rot_f64);
    try hi2_v7.dequantSliceToF64(hi2_v7.V7_W4NL_PERM_CODE_ID, false, codes, &row_scale, null, empty_exp, .{ .k_out = 0, .idx = &.{}, .w = &.{}, .scale = &.{} }, null, null, rows, cols, 128, null, null, null, false, alloc, w_rot_f64);

    // FWHT rotate stripped activations vs naive unstripped activations.
    var rot_clean: [M * cols]f32 = undefined;
    var rot_naive: [M * cols]f32 = undefined;
    for (0..M) |m| {
        for (0..cols) |k| {
            const s = colSign(hi2_v7.SEED_COL, @intCast(k));
            rot_clean[m * cols + k] = x_clean[m * cols + k] * s;
            rot_naive[m * cols + k] = x_raw[m * cols + k] * s;
        }
        fwht128InPlaceF32(rot_clean[m * cols ..][0..cols]);
        fwht128InPlaceF32(rot_naive[m * cols ..][0..cols]);
    }

    var aq_c: [M * k_words]u32 = undefined;
    var sa_c: [M * groups]f32 = undefined;
    var zp_c: [M * groups]f32 = undefined;
    var aq_n: [M * k_words]u32 = undefined;
    var sa_n: [M * groups]f32 = undefined;
    var zp_n: [M * groups]f32 = undefined;
    var max_sa_clean: f32 = 0.0;
    var max_sa_naive: f32 = 0.0;
    for (0..M) |m| {
        for (0..groups) |g| {
            const qc = packGroup32ActAsym(rot_clean[m * cols + g * 32 ..][0..32], aq_c[m * k_words + g * 4 ..][0..4]);
            sa_c[m * groups + g] = qc.sa;
            zp_c[m * groups + g] = qc.zp;
            max_sa_clean = @max(max_sa_clean, qc.sa);
            const qn = packGroup32ActAsym(rot_naive[m * cols + g * 32 ..][0..32], aq_n[m * k_words + g * 4 ..][0..4]);
            sa_n[m * groups + g] = qn.sa;
            zp_n[m * groups + g] = qn.zp;
            max_sa_naive = @max(max_sa_naive, qn.sa);
        }
    }
    // Zeroing outlier columns before FWHT must prevent massive sa[m,g] inflation.
    try std.testing.expect(max_sa_naive > max_sa_clean * 10.0);

    var wq: [rows * k_words]u32 = undefined;
    var ws: [rows * groups]f32 = undefined;
    var sumq: [rows * groups]i16 = undefined;
    try refDecodeHi2V7ToI4G32(alloc, hi2_v7.V7_W4NL_PERM_CODE_ID, false, codes, empty_exp, null, null, rows, cols, null, &wq, &ws, &sumq);

    var ref_y: [M * rows]f32 = undefined;
    var clean_y: [M * rows]f32 = undefined;
    var naive_y: [M * rows]f32 = undefined;
    for (0..M) |m| {
        for (0..rows) |r| {
            var rf: f64 = 0.0;
            for (0..cols) |k| rf += @as(f64, rot_clean[m * cols + k]) * w_rot_f64[r * cols + k];
            const os_f: f64 = @floatCast(@as(f16, @bitCast(strip.scale[r])));
            var out_dot: f64 = 0.0;
            for (strip.idx, 0..) |col, j| {
                out_dot += @as(f64, x_raw[m * cols + col]) * @as(f64, @floatFromInt(strip.w[r * strip.k_out + j]));
            }
            ref_y[m * rows + r] = @floatCast(rf + out_dot * os_f);

            var qc_f: f32 = 0.0;
            var qn_f: f32 = 0.0;
            for (0..groups) |g| {
                var dc: i32 = 0;
                var dn: i32 = 0;
                for (0..4) |wi| {
                    dc = dot8I4Ref(aq_c[m * k_words + g * 4 + wi], wq[r * k_words + g * 4 + wi], dc);
                    dn = dot8I4Ref(aq_n[m * k_words + g * 4 + wi], wq[r * k_words + g * 4 + wi], dn);
                }
                const sqg: f32 = @floatFromInt(sumq[r * groups + g]);
                qc_f += ws[r * groups + g] * (sa_c[m * groups + g] * @as(f32, @floatFromInt(dc)) + zp_c[m * groups + g] * sqg);
                qn_f += ws[r * groups + g] * (sa_n[m * groups + g] * @as(f32, @floatFromInt(dn)) + zp_n[m * groups + g] * sqg);
            }
            clean_y[m * rows + r] = qc_f * row_scale[r] + @as(f32, @floatCast(out_dot * os_f));
            naive_y[m * rows + r] = qn_f * row_scale[r];
        }
    }

    const m_clean = evalW4a4Metrics(&ref_y, &clean_y, M, rows);
    const m_naive = evalW4a4Metrics(&ref_y, &naive_y, M, rows);
    try std.testing.expect(m_clean.cosine > 0.999);
    // Relative bound against the actual f64 oracle amplitude (base W4A4 error scales with dot product norm).
    var max_ref: f64 = 0.0;
    for (ref_y) |v| max_ref = @max(max_ref, @abs(@as(f64, v)));
    try std.testing.expect(m_clean.max_abs_err < max_ref * 0.05);
    try std.testing.expect(m_clean.max_abs_err * 5.0 < m_naive.max_abs_err);
    try std.testing.expect(m_clean.cosine > m_naive.cosine + 0.1);

    // Ensure opt-in gate stays strictly OFF when disabled.
    const mat = hi2_v7_loader.Hi2V7Mat{
        .desc_va = 0,
        .codes_va = 0,
        .row_scale_va = 0,
        .rows = rows,
        .cols = cols,
        .n_words = spec.n_words,
        .flags = 0,
        .blk_k = 0,
        .rot_in = 128,
        .rot_out = 1,
        .k_out = out_idx.len,
        .uniform_cid = hi2_v7.V7_W4NL_PERM_CODE_ID,
        .col_seed = hi2_v7.SEED_COL,
        .row_seed = hi2_v7.SEED_ROW_V6,
    };
    try std.testing.expect(!hi2_v7_loader.shouldUseW4a4Prefill(mat, 64, false));
    try std.testing.expect(hi2_v7_loader.shouldUseW4a4Prefill(mat, 64, true));
    try std.testing.expect(!hi2_v7_loader.shouldUseW4a4Prefill(mat, 1, true));
}
