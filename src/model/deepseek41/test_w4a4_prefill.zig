//! CPU reference, ABI validation, and quality harness (cosine similarity & KLD)
//! for the opt-in W4A4 prefill GEMM (`kernels/hip/quant/w4a4_prefill.hip`).
const std = @import("std");
const abi = @import("abi");

comptime {
    if (@sizeOf(abi.Hix2W4a4PackActArgs) != 48) @compileError("Hix2W4a4PackActArgs size mismatch");
    if (@sizeOf(abi.Hix2W4a4PackWArgs) != 56) @compileError("Hix2W4a4PackWArgs size mismatch");
    if (@sizeOf(abi.Hix2W4a4GemmArgs) != 88) @compileError("Hix2W4a4GemmArgs size mismatch");
    if (@sizeOf(abi.Hix2Ds41FwhtQuantStridedArgs) != 48) @compileError("Hix2Ds41FwhtQuantStridedArgs size mismatch");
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
}
