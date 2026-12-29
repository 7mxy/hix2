//! GPU-vs-CPU(f64) self-tests for the shared LFM block kernels (`kernels/hip/lfm3/lfm3_block.hip`).
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const kernel_bundle = @import("../../hal/kernel_bundle.zig");
const arena_mod = @import("../../mem/arena.zig");

const runner = @import("runner.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const hi2_v7 = @import("../../quant/hi2_v7.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const vision_mod = @import("vision.zig");
const image_prep = @import("image_prep.zig");
const audio_mod = @import("audio.zig");
const vcn = @import("../../hal/vcn.zig");
const vcn_pool = @import("../vcn_vision_pool.zig");
const Kernels = runner.Kernels;

const Ctx = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Kernels,
    arena: *arena_mod.VramArena,
};

fn launch(c: Ctx, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
    try c.device.submitKernel(c.q, kd, grid, block, 0, std.mem.asBytes(&args), c.sig);
    try c.device.waitSignal(c.q, c.sig, 5_000_000_000);
}

fn report(out: anytype, name: []const u8, st: util.common.ErrorStats, tol: f64) !void {
    if (st.exceedsRel(tol)) {
        try out.print("[FAIL] {s}: rel_l2={e:.3} max_abs={e:.3} (tol {e:.1})\n", .{ name, st.rel_l2, st.max_abs, tol });
        return error.VerificationFailed;
    }
    try out.print("[PASS] {s}: rel_l2={e:.3} max_abs={e:.3}\n", .{ name, st.rel_l2, st.max_abs });
}

fn testRmsNorm(c: Ctx, with_resid: bool, out: anytype) !void {
    const M = 3;
    const H = 2048;
    const eps: f32 = 1e-5;
    const x = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(x);
    const w = try c.allocator.alloc(u16, H);
    defer c.allocator.free(w);
    const r = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(r);
    util.common.fillDetF16(x, 11, 0.03);
    util.common.fillSmallF16(w, 12, 1.0, 0.01);
    util.common.fillDetF16(r, 13, 0.02);
    const m = c.arena.mark();
    defer c.arena.reset(m);
    const x_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x), 128);
    const w_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w), 128);
    const r_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(r), 128);
    const o_d = try c.arena.alloc(M * H * 2, 128);
    try launch(c, c.k.rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3RmsNormArgs{
        .x_va = x_d.va,
        .w_va = w_d.va,
        .resid_va = if (with_resid) r_d.va else 0,
        .out_va = o_d.va,
        .hidden = H,
        .eps = eps,
    });
    const got = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), o_d);
    const ref = try c.allocator.alloc(f64, M * H);
    defer c.allocator.free(ref);
    for (0..M) |t| {
        var sq: f64 = 0;
        for (0..H) |i| sq += util.common.f16BitsToF64(x[t * H + i]) * util.common.f16BitsToF64(x[t * H + i]);
        const inv = 1.0 / @sqrt(sq / H + @as(f64, eps));
        for (0..H) |i| {
            var y = util.common.f16BitsToF64(x[t * H + i]) * inv * util.common.f16BitsToF64(w[i]);
            if (with_resid) y += util.common.f16BitsToF64(r[t * H + i]);
            ref[t * H + i] = y;
        }
    }
    try report(out, if (with_resid) "lfm3_rmsnorm_resid" else "lfm3_rmsnorm", util.common.compareF16VsF64(got, ref), 2e-3);
}

fn testSwiglu(c: Ctx, out: anytype) !void {
    const n = 3 * 7680;
    const a = try c.allocator.alloc(u16, n);
    defer c.allocator.free(a);
    const b = try c.allocator.alloc(u16, n);
    defer c.allocator.free(b);
    util.common.fillDetF16(a, 21, 0.05);
    util.common.fillDetF16(b, 22, 0.04);
    const m = c.arena.mark();
    defer c.arena.reset(m);
    const a_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(a), 128);
    const b_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(b), 128);
    const o_d = try c.arena.alloc(n * 2, 128);
    try launch(c, c.k.swiglu, .{ (n + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3SwigluArgs{
        .a_va = a_d.va,
        .b_va = b_d.va,
        .out_va = o_d.va,
        .n = n,
    });
    const got = try c.allocator.alloc(u16, n);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), o_d);
    const ref = try c.allocator.alloc(f64, n);
    defer c.allocator.free(ref);
    for (0..n) |i| {
        const g = util.common.f16BitsToF64(a[i]);
        ref[i] = g / (1.0 + @exp(-g)) * util.common.f16BitsToF64(b[i]);
    }
    try report(out, "lfm3_swiglu", util.common.compareF16VsF64(got, ref), 2e-3);
}

fn testShortConv(c: Ctx, ksize: u32, hidden: u32, out: anytype) !void {
    const M_pre = 5;
    const M = M_pre + 3;
    const hist = ksize - 1;
    const bcx = try c.allocator.alloc(u16, M * 3 * hidden);
    defer c.allocator.free(bcx);
    const w = try c.allocator.alloc(u16, hidden * ksize);
    defer c.allocator.free(w);
    util.common.fillDetF16(bcx, 31, 0.03);
    util.common.fillDetF16(w, 32, 0.02);
    const m = c.arena.mark();
    defer c.arena.reset(m);
    const bcx_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(bcx), 128);
    const w_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w), 128);
    const st_d = try c.arena.alloc(hidden * hist * 2, 128);
    try c.arena.zeroSlice(c.allocator, c.device, st_d);
    const o_d = try c.arena.alloc(M * hidden * 2, 128);
    const chunks = [_][2]u32{ .{ 0, M_pre }, .{ M_pre, 1 }, .{ M_pre + 1, 1 }, .{ M_pre + 2, 1 } };
    for (chunks) |ch| {
        try launch(c, c.k.short_conv, .{ (hidden + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3ShortConvArgs{
            .bcx_va = bcx_d.va + @as(u64, ch[0]) * 3 * hidden * 2,
            .w_va = w_d.va,
            .state_va = st_d.va,
            .out_va = o_d.va + @as(u64, ch[0]) * hidden * 2,
            .hidden = hidden,
            .m_tokens = ch[1],
            .ksize = ksize,
            .update_state = 1,
            .desc_va = 0,
            .layer = 0,
            .pad = 0,
        });
    }
    const got = try c.allocator.alloc(u16, M * hidden);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), o_d);
    const ref = try c.allocator.alloc(f64, M * hidden);
    defer c.allocator.free(ref);
    for (0..hidden) |ch| {
        for (0..M) |t| {
            var acc: f64 = 0;
            for (0..ksize) |kk| {
                // tap kk multiplies u[t - (ksize-1) + kk]; zero before the sequence start
                const src: i64 = @as(i64, @intCast(t)) - @as(i64, @intCast(hist)) + @as(i64, @intCast(kk));
                if (src < 0) continue;
                const s: usize = @intCast(src);
                const b = util.common.f16BitsToF64(bcx[s * 3 * hidden + ch]);
                const x = util.common.f16BitsToF64(bcx[s * 3 * hidden + 2 * hidden + ch]);
                acc += util.common.f16BitsToF64(w[ch * ksize + kk]) * b * x;
            }
            ref[t * hidden + ch] = util.common.f16BitsToF64(bcx[t * 3 * hidden + hidden + ch]) * acc;
        }
    }
    var nbuf: [64]u8 = undefined;
    const name = try std.fmt.bufPrint(&nbuf, "lfm3_short_conv k={d} H={d} (prefill 5 + 3 decode)", .{ ksize, hidden });
    try report(out, name, util.common.compareF16VsF64(got, ref), 4e-3);
}

fn testShortConvTiled(c: Ctx, ksize: u32, hidden: u32, out: anytype) !void {
    const M_pre: usize = 200;
    const M_dec: usize = 3;
    const M: usize = M_pre + M_dec;
    const hist: usize = ksize - 1;

    const bcx = try c.allocator.alloc(u16, M * 3 * hidden);
    defer c.allocator.free(bcx);
    const w = try c.allocator.alloc(u16, hidden * ksize);
    defer c.allocator.free(w);
    const st_init = try c.allocator.alloc(u16, hidden * hist);
    defer c.allocator.free(st_init);
    @memset(st_init, 0);
    util.common.fillDetF16(bcx, 73, 0.05);
    util.common.fillDetF16(w, 74, 0.25);

    const m = c.arena.mark();
    defer c.arena.reset(m);
    const bcx_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(bcx), 128);
    const w_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w), 128);
    const st_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(st_init), 128);
    const out_d = try c.arena.alloc(M * hidden * 2, 128);

    const gx: u32 = (hidden + 127) / 128;
    const gy: u32 = @intCast((M_pre + 63) / 64);
    try launch(c, c.k.short_conv, .{ gx, gy, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3ShortConvArgs{
        .bcx_va = bcx_d.va,
        .w_va = w_d.va,
        .state_va = st_d.va,
        .out_va = out_d.va,
        .hidden = hidden,
        .m_tokens = M_pre,
        .ksize = ksize,
        .update_state = 1,
        .desc_va = 0,
        .layer = 0,
        .pad = 0,
    });
    for (0..M_dec) |di| {
        const t = M_pre + di;
        try launch(c, c.k.short_conv, .{ gx, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3ShortConvArgs{
            .bcx_va = bcx_d.va + @as(u64, t) * 3 * hidden * 2,
            .w_va = w_d.va,
            .state_va = st_d.va,
            .out_va = out_d.va + @as(u64, t) * hidden * 2,
            .hidden = hidden,
            .m_tokens = 1,
            .ksize = ksize,
            .update_state = 1,
            .desc_va = 0,
            .layer = 0,
            .pad = 0,
        });
    }

    const got = try c.allocator.alloc(u16, M * hidden);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), out_d);

    const ref = try c.allocator.alloc(f64, M * hidden);
    defer c.allocator.free(ref);
    for (0..hidden) |ch| {
        for (0..M) |t| {
            var acc: f64 = 0;
            for (0..ksize) |kk| {
                const src: i64 = @as(i64, @intCast(t)) - @as(i64, @intCast(hist)) + @as(i64, @intCast(kk));
                if (src < 0) continue;
                const s: usize = @intCast(src);
                const b = util.common.f16BitsToF64(bcx[s * 3 * hidden + ch]);
                const x = util.common.f16BitsToF64(bcx[s * 3 * hidden + 2 * hidden + ch]);
                acc += util.common.f16BitsToF64(w[ch * ksize + kk]) * b * x;
            }
            ref[t * hidden + ch] = util.common.f16BitsToF64(bcx[t * 3 * hidden + hidden + ch]) * acc;
        }
    }
    try report(out, "lfm3_short_conv_tiled k=7 H=2048 (prefill 200 + 3 decode)", util.common.compareF16VsF64(got, ref), 5e-3);
}

fn testMlpSwigluGemm(c: Ctx, out: anytype) !void {
    const mlp_k = c.k.mlp_swiglu_gemm orelse return;
    const M: usize = 135;
    const K: usize = 256;
    const N: usize = 192;
    const x = try c.allocator.alloc(u16, M * K);
    defer c.allocator.free(x);
    const w1 = try c.allocator.alloc(u16, N * K);
    defer c.allocator.free(w1);
    const w3 = try c.allocator.alloc(u16, N * K);
    defer c.allocator.free(w3);
    util.common.fillDetF16(x, 81, 0.005);
    util.common.fillDetF16(w1, 82, 0.004);
    util.common.fillDetF16(w3, 83, 0.004);

    const m = c.arena.mark();
    defer c.arena.reset(m);
    const x_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x), 128);
    const w1_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w1), 128);
    const w3_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w3), 128);
    const out_d = try c.arena.alloc(M * N * 2, 128);

    const ntm: u32 = @intCast((M + 63) / 64);
    const ntn: u32 = @intCast((N + 63) / 64);
    try launch(c, mlp_k, .{ ntm * ntn, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3MlpSwigluGemmArgs{
        .x_va = x_d.va,
        .w1_va = w1_d.va,
        .w3_va = w3_d.va,
        .out_va = out_d.va,
        .m_tokens = @intCast(M),
        .n_rows = @intCast(N),
        .k_cols = @intCast(K),
        .pad = 0,
    });

    const got = try c.allocator.alloc(u16, M * N);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), out_d);

    const ref = try c.allocator.alloc(f64, M * N);
    defer c.allocator.free(ref);
    for (0..M) |r| {
        for (0..N) |col| {
            var a: f64 = 0;
            var b: f64 = 0;
            for (0..K) |k| {
                const xv = util.common.f16BitsToF64(x[r * K + k]);
                a += xv * util.common.f16BitsToF64(w1[col * K + k]);
                b += xv * util.common.f16BitsToF64(w3[col * K + k]);
            }
            ref[r * N + col] = (a / (1.0 + @exp(-a))) * b;
        }
    }
    try report(out, "lfm3_mlp_swiglu_gemm_64x64 (M=135 K=256 N=192)", util.common.compareF16VsF64(got, ref), 5e-3);
}

const AttnCfg = struct { n_q: u32, n_kv: u32, hd: u32, rope_angles: u32, window: u32, theta: f32 };

fn testAttention(c: Ctx, cfg: AttnCfg, out: anytype) !void {
    const M_pre = 300;
    const M = M_pre + 7;
    const page: u32 = 16;
    const n_pages: u32 = (M + page - 1) / page;
    const nq: usize = cfg.n_q;
    const nkv: usize = cfg.n_kv;
    const hd: usize = cfg.hd;
    const eps: f32 = 1e-5;

    const q = try c.allocator.alloc(u16, M * nq * hd);
    defer c.allocator.free(q);
    const k = try c.allocator.alloc(u16, M * nkv * hd);
    defer c.allocator.free(k);
    const v = try c.allocator.alloc(u16, M * nkv * hd);
    defer c.allocator.free(v);
    const gate = try c.allocator.alloc(u16, M * nq);
    defer c.allocator.free(gate);
    const qw = try c.allocator.alloc(u16, hd);
    defer c.allocator.free(qw);
    const kw = try c.allocator.alloc(u16, hd);
    defer c.allocator.free(kw);
    util.common.fillDetF16(q, 41, 0.04);
    util.common.fillDetF16(k, 42, 0.04);
    util.common.fillDetF16(v, 43, 0.03);
    util.common.fillDetF16(gate, 44, 0.03);
    util.common.fillSmallF16(qw, 45, 1.0, 0.01);
    util.common.fillSmallF16(kw, 46, 1.0, 0.01);
    // scrambled physical pages: logical page i -> table[i]
    const phys_pages: usize = 32;
    var table: [phys_pages]i32 = undefined;
    for (&table, 0..) |*e, i| e.* = @intCast((i * 13 + 5) % phys_pages);

    const m = c.arena.mark();
    defer c.arena.reset(m);
    const q_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q), 128);
    const k_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k), 128);
    const v_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(v), 128);
    const g_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(gate), 128);
    const qw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(qw), 128);
    const kw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(kw), 128);
    const bt_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(table[0..n_pages]), 128);
    const qo_d = try c.arena.alloc(M * nq * hd * 2, 128);
    const kc_d = try c.arena.alloc(phys_pages * page * nkv * hd * 2, 128);
    const vc_d = try c.arena.alloc(phys_pages * page * nkv * hd * 2, 128);
    const o_d = try c.arena.alloc(M * nq * hd * 2, 128);
    const part_d = try c.arena.alloc(runner.attnPartialBytes(@min(M_pre, runner.tiled_split_max_m), cfg.n_q, cfg.hd), 128);

    const chunks = [_][2]u32{ .{ 0, M_pre }, .{ M_pre, 1 }, .{ M_pre + 1, 1 }, .{ M_pre + 2, 5 } };
    for (chunks) |ch| {
        const t0: u64 = ch[0];
        try launch(c, c.k.qk_prep, .{ ch[1], cfg.n_q + 2 * cfg.n_kv, 1 }, .{ 32, 1, 1 }, abi.Hix2Lfm3QkPrepArgs{
            .q_va = q_d.va + t0 * nq * hd * 2,
            .k_va = k_d.va + t0 * nkv * hd * 2,
            .v_va = v_d.va + t0 * nkv * hd * 2,
            .q_norm_w_va = qw_d.va,
            .k_norm_w_va = kw_d.va,
            .q_out_va = qo_d.va + t0 * nq * hd * 2,
            .k_cache_va = kc_d.va,
            .v_cache_va = vc_d.va,
            .block_table_va = bt_d.va,
            .page_size = page,
            .start_pos = ch[0],
            .n_q = cfg.n_q,
            .n_kv = cfg.n_kv,
            .head_dim = cfg.hd,
            .rope_angles = cfg.rope_angles,
            .rope_theta = cfg.theta,
            .eps = eps,
            .desc_va = 0,
            .layer = 0,
            .pad = 0,
        });
        try runner.launchAttn(c.device, c.q, c.k.*, abi.Hix2Lfm3AttnArgs{
            .q_va = qo_d.va + t0 * nq * hd * 2,
            .k_cache_va = kc_d.va,
            .v_cache_va = vc_d.va,
            .gate_va = g_d.va + t0 * nq * 2,
            .out_va = o_d.va + t0 * nq * hd * 2,
            .block_table_va = bt_d.va,
            .page_size = page,
            .start_pos = ch[0],
            .n_q = cfg.n_q,
            .n_kv = cfg.n_kv,
            .head_dim = cfg.hd,
            .window = cfg.window,
            .m_tokens = ch[1],
            .n_splits = 0,
            .partial_va = part_d.va,
            .desc_va = 0,
            .layer = 0,
            .pad = 0,
        }, c.sig);
        try c.device.waitSignal(c.q, c.sig, 5_000_000_000);
    }
    const got = try c.allocator.alloc(u16, M * nq * hd);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), o_d);

    // CPU reference (f64): norm -> rope -> attention -> gate
    const qn = try c.allocator.alloc(f64, M * nq * hd);
    defer c.allocator.free(qn);
    const kn = try c.allocator.alloc(f64, M * nkv * hd);
    defer c.allocator.free(kn);
    const ref = try c.allocator.alloc(f64, M * nq * hd);
    defer c.allocator.free(ref);
    const half = hd / 2;
    for (0..M) |t| {
        for (0..nq + nkv) |hh| {
            const is_q = hh < nq;
            const src = if (is_q) q[(t * nq + hh) * hd ..][0..hd] else k[(t * nkv + (hh - nq)) * hd ..][0..hd];
            const nw = if (is_q) qw else kw;
            const dst = if (is_q) qn[(t * nq + hh) * hd ..][0..hd] else kn[(t * nkv + (hh - nq)) * hd ..][0..hd];
            var sq: f64 = 0;
            for (src) |s| sq += util.common.f16BitsToF64(s) * util.common.f16BitsToF64(s);
            const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(hd)) + @as(f64, eps));
            var tmp: [128]f64 = undefined;
            for (0..hd) |d| tmp[d] = util.common.f16BitsToF64(src[d]) * inv * util.common.f16BitsToF64(nw[d]);
            for (0..hd) |d| {
                const i = if (d < half) d else d - half;
                var cs: f64 = 1;
                var sn: f64 = 0;
                if (i < cfg.rope_angles) {
                    const freq = std.math.pow(f64, @as(f64, cfg.theta), -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(hd)));
                    cs = @cos(@as(f64, @floatFromInt(t)) * freq);
                    sn = @sin(@as(f64, @floatFromInt(t)) * freq);
                }
                const rot = if (d < half) -tmp[d + half] else tmp[d - half];
                dst[d] = tmp[d] * cs + rot * sn;
            }
        }
    }
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
    for (0..M) |t| {
        const lo: usize = if (cfg.window != 0 and t + 1 > cfg.window) t + 1 - cfg.window else 0;
        for (0..nq) |h| {
            const kvh = h / (nq / nkv);
            var scores: [512]f64 = undefined;
            var mx: f64 = -std.math.inf(f64);
            for (lo..t + 1) |p| {
                var s: f64 = 0;
                for (0..hd) |d| s += qn[(t * nq + h) * hd + d] * kn[(p * nkv + kvh) * hd + d];
                scores[p - lo] = s * scale;
                mx = @max(mx, scores[p - lo]);
            }
            var l: f64 = 0;
            for (lo..t + 1) |p| {
                scores[p - lo] = @exp(scores[p - lo] - mx);
                l += scores[p - lo];
            }
            const g = 1.0 / (1.0 + @exp(-util.common.f16BitsToF64(gate[t * nq + h])));
            for (0..hd) |d| {
                var acc: f64 = 0;
                for (lo..t + 1) |p| acc += scores[p - lo] * util.common.f16BitsToF64(v[(p * nkv + kvh) * hd + d]);
                ref[(t * nq + h) * hd + d] = acc / l * g;
            }
        }
    }
    var nbuf: [96]u8 = undefined;
    const name = try std.fmt.bufPrint(&nbuf, "lfm3_attention hq={d} hkv={d} hd={d} win={d} (paged, 300+1+1+5)", .{ cfg.n_q, cfg.n_kv, cfg.hd, cfg.window });
    try report(out, name, util.common.compareF16VsF64(got, ref), 6e-3);

    const group = cfg.n_q / cfg.n_kv;
    if (cfg.hd == 128 and group != 0 and 32 % group == 0) {
        if (c.k.attn_tiled_split) |sp_k| {
            // Direct tiled Split-K parity check over the last 16 prefill tokens (t0=280, m=16, n_splits=4).
            const sp_t0: u32 = 280;
            const sp_m: u32 = 16;
            const sp_ns: u32 = 4;
            const bq: u32 = 32 / group;
            const sp_args = abi.Hix2Lfm3AttnArgs{
                .q_va = qo_d.va + @as(u64, sp_t0) * nq * hd * 2,
                .k_cache_va = kc_d.va,
                .v_cache_va = vc_d.va,
                .gate_va = g_d.va + @as(u64, sp_t0) * nq * 2,
                .out_va = o_d.va + @as(u64, sp_t0) * nq * hd * 2,
                .block_table_va = bt_d.va,
                .partial_va = part_d.va,
                .page_size = page,
                .start_pos = sp_t0,
                .n_q = cfg.n_q,
                .n_kv = cfg.n_kv,
                .head_dim = cfg.hd,
                .window = cfg.window,
                .m_tokens = sp_m,
                .n_splits = sp_ns,
                .desc_va = 0,
                .layer = 0,
                .pad = 0,
            };
            try launch(c, sp_k, .{ (sp_m + bq - 1) / bq, cfg.n_kv, sp_ns }, .{ 128, 1, 1 }, sp_args);
            try launch(c, c.k.attn_combine, .{ sp_m, cfg.n_q, 1 }, .{ 32, 1, 1 }, sp_args);
            try c.device.waitSignal(c.q, c.sig, 5_000_000_000);
            const got_sp = try c.allocator.alloc(u16, sp_m * nq * hd);
            defer c.allocator.free(got_sp);
            try c.device.copyD2H(std.mem.sliceAsBytes(got_sp), c.arena.buf, @intCast(sp_args.out_va - c.arena.buf.va));
            const sp_name = try std.fmt.bufPrint(&nbuf, "lfm3_attn_tiled_split_f16 hq={d} hkv={d} win={d} (m=16, ns=4)", .{ cfg.n_q, cfg.n_kv, cfg.window });
            try report(out, sp_name, util.common.compareF16VsF64(got_sp, ref[@as(usize, sp_t0) * nq * hd ..][0 .. sp_m * nq * hd]), 6e-3);
        }
    }
}

fn testSpotlight(c: Ctx, out: anytype) !void {
    const lse_k = c.k.spotlight_lse orelse return;
    const accum_k = c.k.spotlight_accum orelse return;

    const n_q: usize = 16;
    const n_kv: usize = 4;
    const hd: usize = 128;
    const page: usize = 16;
    const ctx_start: usize = 4;
    const ctx_len: usize = 36;
    const q_pos_start: usize = 40;
    const q_m: usize = 5;
    const total_k: usize = q_pos_start + q_m; // 45 tokens across 3 pages
    const n_pages: usize = 3;
    const group: usize = n_q / n_kv;

    const k_flat = try c.allocator.alloc(u16, total_k * n_kv * hd);
    defer c.allocator.free(k_flat);
    const q_queries = try c.allocator.alloc(u16, q_m * n_q * hd);
    defer c.allocator.free(q_queries);
    const k_paged = try c.allocator.alloc(u16, n_pages * page * n_kv * hd);
    defer c.allocator.free(k_paged);
    @memset(k_paged, 0);
    util.common.fillDetF16(k_flat, 901, 0.08);
    util.common.fillDetF16(q_queries, 902, 0.08);

    const bt = [_]i32{ 2, 0, 1 };
    for (0..total_k) |pos| {
        const blk_idx: usize = @intCast(bt[pos / page]);
        const slot = blk_idx * page + (pos % page);
        const src = k_flat[pos * n_kv * hd ..][0 .. n_kv * hd];
        const dst = k_paged[slot * n_kv * hd ..][0 .. n_kv * hd];
        @memcpy(dst, src);
    }

    var hw_host: [n_q]f32 = .{
        0.15, 0.0,  0.20, 0.0,
        0.05, 0.10, 0.0,  0.10,
        0.0,  0.15, 0.05, 0.0,
        0.10, 0.0,  0.05, 0.05,
    };
    const zero_ctx = try c.allocator.alloc(u8, @as(usize, @max(n_q * ctx_len, q_m * n_q)) * @sizeOf(f32));
    defer c.allocator.free(zero_ctx);
    @memset(zero_ctx, 0);

    const m_mark = c.arena.mark();
    defer c.arena.reset(m_mark);
    const q_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_queries), 128);
    const kc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k_paged), 128);
    const bt_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&bt), 128);
    const hw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&hw_host), 128);
    const lse_d = try c.arena.allocUpload(c.device, zero_ctx[0 .. q_m * n_q * @sizeOf(f32)], 128);
    const out_w_d = try c.arena.allocUpload(c.device, zero_ctx[0 .. ctx_len * @sizeOf(f32)], 128);
    const out_h_d = try c.arena.allocUpload(c.device, zero_ctx[0 .. n_q * ctx_len * @sizeOf(f32)], 128);

    const inv_q_total: f32 = 1.0 / @as(f32, @floatFromInt(q_m));
    const sa_w = abi.Hix2Lfm3SpotlightArgs{
        .q_va = q_d.va,
        .k_cache_va = kc_d.va,
        .block_table_va = bt_d.va,
        .lse_va = lse_d.va,
        .head_weights_va = hw_d.va,
        .out_scores_va = out_w_d.va,
        .page_size = page,
        .n_q = n_q,
        .n_kv = n_kv,
        .head_dim = hd,
        .q_m = q_m,
        .q_pos_start = q_pos_start,
        .ctx_start = ctx_start,
        .ctx_len = ctx_len,
        .inv_q_total = inv_q_total,
        .pad = 0,
    };
    var sa_h = sa_w;
    sa_h.head_weights_va = 0;
    sa_h.out_scores_va = out_h_d.va;

    try launch(c, lse_k, .{ q_m, n_q, 1 }, .{ 32, 1, 1 }, sa_w);
    const gx: u32 = @intCast((ctx_len + 31) / 32);
    try launch(c, accum_k, .{ gx, 1, 1 }, .{ 32, 1, 1 }, sa_w);
    try launch(c, accum_k, .{ gx, n_q, 1 }, .{ 32, 1, 1 }, sa_h);

    const got_w = try c.allocator.alloc(f32, ctx_len);
    defer c.allocator.free(got_w);
    try c.device.copyD2H(std.mem.sliceAsBytes(got_w), c.arena.buf, @intCast(out_w_d.va - c.arena.buf.va));

    const got_h = try c.allocator.alloc(f32, n_q * ctx_len);
    defer c.allocator.free(got_h);
    try c.device.copyD2H(std.mem.sliceAsBytes(got_h), c.arena.buf, @intCast(out_h_d.va - c.arena.buf.va));

    // Exact CPU f64 causal softmax attention-mass reference.
    const ref_w = try c.allocator.alloc(f64, ctx_len);
    defer c.allocator.free(ref_w);
    @memset(ref_w, 0.0);
    const ref_h = try c.allocator.alloc(f64, n_q * ctx_len);
    defer c.allocator.free(ref_h);
    @memset(ref_h, 0.0);

    const probs = try c.allocator.alloc(f64, total_k);
    defer c.allocator.free(probs);
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
    const inv_q_f64: f64 = 1.0 / @as(f64, @floatFromInt(q_m));

    for (0..n_q) |h| {
        const kvh = h / group;
        const hw: f64 = hw_host[h];
        for (0..q_m) |qi| {
            const kv_len = q_pos_start + qi + 1;
            var mx: f64 = -std.math.inf(f64);
            for (0..kv_len) |kp| {
                var dot: f64 = 0.0;
                for (0..hd) |d| {
                    const qv = util.common.f16BitsToF64(q_queries[(qi * n_q + h) * hd + d]);
                    const kv = util.common.f16BitsToF64(k_flat[(kp * n_kv + kvh) * hd + d]);
                    dot += qv * kv;
                }
                const sc = dot * scale;
                probs[kp] = sc;
                if (sc > mx) mx = sc;
            }
            var sum_e: f64 = 0.0;
            for (0..kv_len) |kp| {
                probs[kp] = @exp(probs[kp] - mx);
                sum_e += probs[kp];
            }
            for (0..ctx_len) |rel| {
                const kp = ctx_start + rel;
                const p = (probs[kp] / sum_e) * inv_q_f64;
                ref_h[h * ctx_len + rel] += p;
                ref_w[rel] += p * hw;
            }
        }
    }
    try report(out, "lfm3_spotlight_weighted_f16 (ctx=36 qm=5)", util.common.compareF32VsF64(got_w, ref_w), 2e-3);
    try report(out, "lfm3_spotlight_per_head_f16 (ctx=36 qm=5)", util.common.compareF32VsF64(got_h, ref_h), 2e-3);
}

fn d1RefAllowed(mode: u32, state_len: usize, q_pos: usize, k_pos: usize, groups: []const i32) bool {
    if (mode == abi.HIX2_LFM3_D1_MASK_PROMPT) return true;
    if (mode == abi.HIX2_LFM3_D1_MASK_SET) {
        return q_pos < state_len or k_pos < state_len or (groups[q_pos] > 0 and groups[q_pos] == groups[k_pos]);
    }
    return k_pos <= q_pos or (q_pos < state_len and k_pos < state_len);
}

fn testD1Attention(c: Ctx, mode: u32, out: anytype) !void {
    const attn_d1 = c.k.attn_d1 orelse return;
    const M: usize = 140;
    const S: usize = 45;
    const page: u32 = 16;
    const n_pages: u32 = (M + page - 1) / page;
    const nq: usize = 16;
    const nkv: usize = 4;
    const hd: usize = 128;
    const group: u32 = nq / nkv;
    const bq: u32 = 32 / group;
    const eps: f32 = 1e-5;
    const theta: f32 = 1.0e6;
    const rope_angles: u32 = 32;

    const q = try c.allocator.alloc(u16, M * nq * hd);
    defer c.allocator.free(q);
    const k = try c.allocator.alloc(u16, M * nkv * hd);
    defer c.allocator.free(k);
    const v = try c.allocator.alloc(u16, M * nkv * hd);
    defer c.allocator.free(v);
    const gate = try c.allocator.alloc(u16, M * nq);
    defer c.allocator.free(gate);
    const qw = try c.allocator.alloc(u16, hd);
    defer c.allocator.free(qw);
    const kw = try c.allocator.alloc(u16, hd);
    defer c.allocator.free(kw);
    const groups = try c.allocator.alloc(i32, M);
    defer c.allocator.free(groups);

    util.common.fillDetF16(q, 101, 0.04);
    util.common.fillDetF16(k, 102, 0.04);
    util.common.fillDetF16(v, 103, 0.03);
    util.common.fillDetF16(gate, 104, 0.03);
    util.common.fillSmallF16(qw, 105, 1.0, 0.01);
    util.common.fillSmallF16(kw, 106, 1.0, 0.01);
    for (0..M) |i| {
        groups[i] = if (i < S) -1 else if (i < 80) 1 else if (i < 115) 2 else 3;
    }

    const phys_pages: usize = 16;
    var table: [phys_pages]i32 = undefined;
    for (&table, 0..) |*e, i| e.* = @intCast((i * 7 + 3) % phys_pages);

    const m = c.arena.mark();
    defer c.arena.reset(m);
    const q_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q), 128);
    const k_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k), 128);
    const v_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(v), 128);
    const g_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(gate), 128);
    const qw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(qw), 128);
    const kw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(kw), 128);
    const grp_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(groups), 128);
    const bt_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(table[0..n_pages]), 128);
    const qo_d = try c.arena.alloc(M * nq * hd * 2, 128);
    const kc_d = try c.arena.alloc(phys_pages * page * nkv * hd * 2, 128);
    const vc_d = try c.arena.alloc(phys_pages * page * nkv * hd * 2, 128);
    const o_d = try c.arena.alloc(M * nq * hd * 2, 128);
    const part_d = try c.arena.alloc(runner.attnPartialBytes(@intCast(M), @intCast(nq), @intCast(hd)), 128);

    try launch(c, c.k.qk_prep, .{ @intCast(M), @intCast(nq + 2 * nkv), 1 }, .{ 32, 1, 1 }, abi.Hix2Lfm3QkPrepArgs{
        .q_va = q_d.va,
        .k_va = k_d.va,
        .v_va = v_d.va,
        .q_norm_w_va = qw_d.va,
        .k_norm_w_va = kw_d.va,
        .q_out_va = qo_d.va,
        .k_cache_va = kc_d.va,
        .v_cache_va = vc_d.va,
        .block_table_va = bt_d.va,
        .page_size = page,
        .start_pos = 0,
        .n_q = @intCast(nq),
        .n_kv = @intCast(nkv),
        .head_dim = @intCast(hd),
        .rope_angles = rope_angles,
        .rope_theta = theta,
        .eps = eps,
        .desc_va = 0,
        .layer = 0,
        .pad = 0,
    });

    const d1_args = abi.Hix2Lfm3D1AttnArgs{
        .q_va = qo_d.va,
        .k_cache_va = kc_d.va,
        .v_cache_va = vc_d.va,
        .gate_va = g_d.va,
        .out_va = o_d.va,
        .block_table_va = bt_d.va,
        .partial_va = part_d.va,
        .page_size = page,
        .start_pos = 0,
        .n_q = @intCast(nq),
        .n_kv = @intCast(nkv),
        .head_dim = @intCast(hd),
        .window = 0,
        .m_tokens = @intCast(M),
        .n_splits = 1,
        .desc_va = 0,
        .layer = 0,
        .pad = 0,
        .groups_va = grp_d.va,
        .state_len = @intCast(S),
        .mode = mode,
    };
    try launch(c, attn_d1, .{ (@as(u32, @intCast(M)) + bq - 1) / bq, @intCast(nkv), 1 }, .{ 128, 1, 1 }, d1_args);

    const got = try c.allocator.alloc(u16, M * nq * hd);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), o_d);

    const qn = try c.allocator.alloc(f64, M * nq * hd);
    defer c.allocator.free(qn);
    const kn = try c.allocator.alloc(f64, M * nkv * hd);
    defer c.allocator.free(kn);
    const ref = try c.allocator.alloc(f64, M * nq * hd);
    defer c.allocator.free(ref);
    const half = hd / 2;
    for (0..M) |t| {
        for (0..nq + nkv) |hh| {
            const is_q = hh < nq;
            const src = if (is_q) q[(t * nq + hh) * hd ..][0..hd] else k[(t * nkv + (hh - nq)) * hd ..][0..hd];
            const nw = if (is_q) qw else kw;
            const dst = if (is_q) qn[(t * nq + hh) * hd ..][0..hd] else kn[(t * nkv + (hh - nq)) * hd ..][0..hd];
            var sq: f64 = 0;
            for (src) |s| sq += util.common.f16BitsToF64(s) * util.common.f16BitsToF64(s);
            const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(hd)) + @as(f64, eps));
            var tmp: [128]f64 = undefined;
            for (0..hd) |d| tmp[d] = util.common.f16BitsToF64(src[d]) * inv * util.common.f16BitsToF64(nw[d]);
            for (0..hd) |d| {
                const i = if (d < half) d else d - half;
                var cs: f64 = 1;
                var sn: f64 = 0;
                if (i < rope_angles) {
                    const ang = @as(f64, @floatFromInt(t)) * std.math.pow(f64, @as(f64, theta), -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(hd)));
                    cs = @cos(ang);
                    sn = @sin(ang);
                }
                const rot = if (d < half) -tmp[d + half] else tmp[d - half];
                dst[d] = tmp[d] * cs + rot * sn;
            }
        }
    }
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
    for (0..M) |t| {
        for (0..nq) |h| {
            const kvh = h / group;
            var scores: [256]f64 = undefined;
            var mx: f64 = -std.math.inf(f64);
            for (0..M) |p| {
                if (!d1RefAllowed(mode, S, t, p, groups)) {
                    scores[p] = -std.math.inf(f64);
                    continue;
                }
                var s: f64 = 0;
                for (0..hd) |d| s += qn[(t * nq + h) * hd + d] * kn[(p * nkv + kvh) * hd + d];
                scores[p] = s * scale;
                mx = @max(mx, scores[p]);
            }
            var l: f64 = 0;
            for (0..M) |p| {
                if (scores[p] == -std.math.inf(f64)) {
                    scores[p] = 0;
                } else {
                    scores[p] = @exp(scores[p] - mx);
                    l += scores[p];
                }
            }
            const g = 1.0 / (1.0 + @exp(-util.common.f16BitsToF64(gate[t * nq + h])));
            for (0..hd) |d| {
                var acc: f64 = 0;
                for (0..M) |p| acc += scores[p] * util.common.f16BitsToF64(v[(p * nkv + kvh) * hd + d]);
                ref[(t * nq + h) * hd + d] = acc / l * g;
            }
        }
    }
    const mname: []const u8 = if (mode == abi.HIX2_LFM3_D1_MASK_PROMPT) "prompt" else if (mode == abi.HIX2_LFM3_D1_MASK_SET) "set" else "state";
    var nbuf: [96]u8 = undefined;
    const tname = try std.fmt.bufPrint(&nbuf, "lfm3_attn_d1_f16 mode={s} M={d} S={d}", .{ mname, M, S });
    try report(out, tname, util.common.compareF16VsF64(got, ref), 6e-3);

    if (c.k.attn_d1_split) |sp_k| {
        var sp_args = d1_args;
        sp_args.n_splits = 4;
        try launch(c, sp_k, .{ (@as(u32, @intCast(M)) + bq - 1) / bq, @intCast(nkv), 4 }, .{ 128, 1, 1 }, sp_args);
        try launch(c, c.k.attn_combine, .{ @intCast(M), @intCast(nq), 1 }, .{ 32, 1, 1 }, sp_args);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), o_d);
        const sname = try std.fmt.bufPrint(&nbuf, "lfm3_attn_d1_split_f16 mode={s} ns=4 M={d} S={d}", .{ mname, M, S });
        try report(out, sname, util.common.compareF16VsF64(got, ref), 6e-3);
    }
}

fn lfm3vYx(t: u32, grid_w: u32) struct { y: u32, x: u32 } {
    const blk = t >> 2;
    const r = t & 3;
    const bw = grid_w >> 1;
    return .{ .y = ((blk / bw) << 1) + (r >> 1), .x = ((blk % bw) << 1) + (r & 1) };
}

fn lfm3vToken(y: u32, x: u32, grid_w: u32) u32 {
    return ((((y >> 1) * (grid_w >> 1)) + (x >> 1)) << 2) + ((y & 1) << 1) + (x & 1);
}

fn runNv12ResizeAndPatchifyCheck(
    c: Ctx,
    vk: vision_mod.Kernels,
    y_va: u64,
    uv_va: u64,
    width: u32,
    height: u32,
    y_pitch: u32,
    uv_pitch: u32,
    is_gray: bool,
    out: anytype,
) !void {
    const sz = try image_prep.smartResize(height, width);
    const grid_h = sz.h / image_prep.patch;
    const grid_w = sz.w / image_prep.patch;
    const n_patches = grid_h * grid_w;

    const rgb_d = try c.arena.alloc(@as(usize, width) * height * 3, 256);
    const mid_d = try c.arena.alloc(@as(usize, sz.w) * height * 3, 256);
    const px_d = try c.arena.alloc(@as(usize, n_patches) * image_prep.patch_dim * 2, 256);

    try launch(c, vk.nv12, .{ (width * height + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3Nv12ToRgbArgs{
        .y_va = y_va,
        .uv_va = uv_va,
        .rgb_va = rgb_d.va,
        .width = width,
        .height = height,
        .y_pitch = y_pitch,
        .uv_pitch = uv_pitch,
        .is_gray = @intFromBool(is_gray),
        .pad = 0,
    });
    const rgb_gpu = try c.allocator.alloc(u8, @as(usize, width) * height * 3);
    defer c.allocator.free(rgb_gpu);
    try c.device.copyD2H(rgb_gpu, c.arena.buf, @intCast(rgb_d.va - c.arena.buf.va));

    try launch(c, vk.resize_h, .{ (sz.w * height + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3ResizeArgs{
        .src_va = rgb_d.va,
        .dst_va = mid_d.va,
        .in_w = width,
        .in_h = height,
        .out_w = sz.w,
        .out_h = sz.h,
        .t_mode = 0,
        .pad = 0,
    });
    try launch(c, vk.resize_v, .{ (sz.w * sz.h + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3ResizeArgs{
        .src_va = mid_d.va,
        .dst_va = px_d.va,
        .in_w = sz.w,
        .in_h = height,
        .out_w = sz.w,
        .out_h = sz.h,
        .t_mode = 0,
        .pad = 0,
    });
    const got_px = try c.allocator.alloc(u16, @as(usize, n_patches) * image_prep.patch_dim);
    defer c.allocator.free(got_px);
    try c.device.copyD2H(std.mem.sliceAsBytes(got_px), c.arena.buf, @intCast(px_d.va - c.arena.buf.va));

    const rs = try image_prep.resizeBicubic(c.allocator, rgb_gpu, width, height, sz.w, sz.h);
    defer c.allocator.free(rs);
    const ref_p = try image_prep.patchify(c.allocator, rs, sz.w, sz.h);
    defer c.allocator.free(ref_p.pixels);
    const ref64 = try c.allocator.alloc(f64, got_px.len);
    defer c.allocator.free(ref64);
    for (ref_p.pixels, ref64) |pv, *d| d.* = util.common.f16BitsToF64(pv);
    try report(out, "lfm3_vcn_420_nv12_resize_patchify (64x64 -> 256x256)", util.common.compareF16VsF64(got_px, ref64), 2e-3);
}

fn runGrayNv12Check(c: Ctx, vk: vision_mod.Kernels, y_va: u64, uv_va: u64, width: u32, height: u32, y_pitch: u32, uv_pitch: u32, out: anytype) !void {
    const rgb_d = try c.arena.alloc(@as(usize, width) * height * 3, 256);
    try launch(c, vk.nv12, .{ (width * height + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3Nv12ToRgbArgs{
        .y_va = y_va,
        .uv_va = uv_va,
        .rgb_va = rgb_d.va,
        .width = width,
        .height = height,
        .y_pitch = y_pitch,
        .uv_pitch = uv_pitch,
        .is_gray = 1,
        .pad = 0,
    });
    const gray_rgb = try c.allocator.alloc(u8, @as(usize, width) * height * 3);
    defer c.allocator.free(gray_rgb);
    try c.device.copyD2H(gray_rgb, c.arena.buf, @intCast(rgb_d.va - c.arena.buf.va));
    for (0..width * height) |px_i| {
        const r = gray_rgb[px_i * 3];
        if (r != gray_rgb[px_i * 3 + 1] or r != gray_rgb[px_i * 3 + 2] or @abs(@as(i32, r) - 200) > 15) {
            try out.print("[FAIL] lfm3_vcn_gray_nv12: px={d} rgb=({d},{d},{d})\n", .{ px_i, r, gray_rgb[px_i * 3 + 1], gray_rgb[px_i * 3 + 2] });
            return error.VerificationFailed;
        }
    }
    try out.print("[PASS] lfm3_vcn_gray_nv12 (64x64 is_gray=1): Y=200+-15 R=G=B\n", .{});
}

fn testLfm3VcnAndVisionPrep(c: Ctx, io: std.Io, hsaco_dir: []const u8, topo: hal.TopologyInfo, out: anytype) !void {
    const vk = try vision_mod.Kernels.load(c.allocator, io, c.device, hsaco_dir);
    var ran_vcn = false;
    if (topo.backend != .cpu and topo.backend != .metal and topo.gpus[0].drm_render_minor != 0) {
        if (vcn.VcnContext.openForRenderMinor(c.allocator, topo.gpus[0].drm_render_minor)) |vctx_val| {
            var vctx = vctx_val;
            defer vctx.deinit();
            if (!vctx.hasHardwareJpeg()) {
                try out.print("[SKIP] lfm3_vcn_vision_prep: hardware JPEG decode unavailable on renderD{d}\n", .{topo.gpus[0].drm_render_minor});
            } else {
                ran_vcn = true;
                var pool = try vcn_pool.VcnVisionPool.init(c.device, 0);
                defer pool.deinit(&vctx, c.q);

                // 1. VCN 4:2:0 JPEG -> nv12_to_rgb (is_gray=0) -> resize_h -> resize_v_patchify vs CPU image_prep
                {
                    const m = c.arena.mark();
                    defer c.arena.reset(m);
                    const view = try vctx.submitJpegToSlot(&pool.vcn_slots[0], &vcn.TEST_JPEG_64X64);
                    try vctx.waitSlot(&pool.vcn_slots[0]);
                    const kfd_buf = try pool.ensureKfdImport(0, view);
                    try runNv12ResizeAndPatchifyCheck(c, vk, kfd_buf.va, kfd_buf.va + view.uv_offset, view.width, view.height, view.y_pitch, view.uv_pitch, view.is_gray, out);
                }

                // 2. VCN Grayscale JPEG -> nv12_to_rgb (is_gray=1)
                {
                    const m = c.arena.mark();
                    defer c.arena.reset(m);
                    const view = try vctx.submitJpegToSlot(&pool.vcn_slots[1], &vcn.TEST_JPEG_GRAY_64X64);
                    try vctx.waitSlot(&pool.vcn_slots[1]);
                    if (!view.is_gray) return error.VerificationFailed;
                    const kfd_buf = try pool.ensureKfdImport(1, view);
                    try runGrayNv12Check(c, vk, kfd_buf.va, kfd_buf.va, view.width, view.height, view.y_pitch, view.uv_pitch, out);
                }
            }
        } else |err| {
            try out.print("[SKIP] lfm3_vcn_vision_prep: VCN open unavailable ({s})\n", .{@errorName(err)});
        }
    }
    if (!ran_vcn) {
        const m = c.arena.mark();
        defer c.arena.reset(m);
        const w: u32 = 64;
        const h: u32 = 64;
        var y_plane: [w * h]u8 = undefined;
        var uv_plane: [(w * h) / 2]u8 = undefined;
        for (0..h) |ry| {
            for (0..w) |rx| y_plane[ry * w + rx] = @intCast(32 + ry * 2 + rx);
        }
        for (0..uv_plane.len) |i| uv_plane[i] = if ((i & 1) == 0) 96 else 160;
        const y_d = try c.arena.allocUpload(c.device, &y_plane, 256);
        const uv_d = try c.arena.allocUpload(c.device, &uv_plane, 256);
        try runNv12ResizeAndPatchifyCheck(c, vk, y_d.va, uv_d.va, w, h, w, w, false, out);

        var y_gray: [w * h]u8 = @splat(200);
        const y_gray_d = try c.arena.allocUpload(c.device, &y_gray, 256);
        try runGrayNv12Check(c, vk, y_gray_d.va, y_gray_d.va, w, h, w, w, out);
    }

    // 3. Vision tower kernels: vconv_f16 + vqk_prep_f16 + vattn_f16 on 4x4 grid
    {
        const m = c.arena.mark();
        defer c.arena.reset(m);
        const grid_h: u32 = 4;
        const grid_w: u32 = 4;
        const T: u32 = grid_h * grid_w;
        const ch: u32 = vision_mod.hidden;
        const bcx = try c.allocator.alloc(u16, T * 3 * ch);
        defer c.allocator.free(bcx);
        const w = try c.allocator.alloc(u16, ch * 9);
        defer c.allocator.free(w);
        util.common.fillDetF16(bcx, 701, 0.01);
        util.common.fillDetF16(w, 702, 0.02);
        const bcx_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(bcx), 128);
        const w_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w), 128);
        const vo_d = try c.arena.alloc(T * ch * 2, 128);
        try launch(c, vk.vconv, .{ T, 1, 1 }, .{ ch / 8, 1, 1 }, abi.Hix2Lfm3VConvArgs{
            .bcx_va = bcx_d.va,
            .w_va = w_d.va,
            .out_va = vo_d.va,
            .channels = ch,
            .grid_h = grid_h,
            .grid_w = grid_w,
            .tokens_per_frame = T,
        });
        const got_vconv = try c.allocator.alloc(u16, T * ch);
        defer c.allocator.free(got_vconv);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_vconv), c.arena.buf, @intCast(vo_d.va - c.arena.buf.va));
        const ref_vconv = try c.allocator.alloc(f64, T * ch);
        defer c.allocator.free(ref_vconv);
        for (0..T) |t| {
            const yx = lfm3vYx(@intCast(t), grid_w);
            for (0..ch) |ci| {
                var acc: f64 = 0;
                for ([_]i32{ -1, 0, 1 }) |dy| {
                    for ([_]i32{ -1, 0, 1 }) |dx| {
                        const ny = @as(i32, @intCast(yx.y)) + dy;
                        const nx = @as(i32, @intCast(yx.x)) + dx;
                        if (ny < 0 or nx < 0 or ny >= grid_h or nx >= grid_w) continue;
                        const nt = lfm3vToken(@intCast(ny), @intCast(nx), grid_w);
                        const tap: usize = @intCast((dy + 1) * 3 + (dx + 1));
                        const bv = util.common.f16BitsToF64(bcx[nt * 3 * ch + ci]);
                        const xv = util.common.f16BitsToF64(bcx[nt * 3 * ch + 2 * ch + ci]);
                        acc += util.common.f16BitsToF64(w[ci * 9 + tap]) * util.common.roundF16(bv * xv);
                    }
                }
                const cv = util.common.f16BitsToF64(bcx[t * 3 * ch + ch + ci]);
                ref_vconv[t * ch + ci] = cv * util.common.roundF16(acc);
            }
        }
        try report(out, "lfm3_vconv_f16 (4x4 grid, ch=1024)", util.common.compareF16VsF64(got_vconv, ref_vconv), 6e-3);

        const nq = vision_mod.n_q;
        const nkv = vision_mod.n_kv;
        const hd = vision_mod.head_dim;
        const eps_v: f32 = 1e-5;
        const theta_v: f32 = 1e6;
        const qh = try c.allocator.alloc(u16, T * nq * hd);
        defer c.allocator.free(qh);
        const kh = try c.allocator.alloc(u16, T * nkv * hd);
        defer c.allocator.free(kh);
        const vh = try c.allocator.alloc(u16, T * nkv * hd);
        defer c.allocator.free(vh);
        const qnw = try c.allocator.alloc(u16, hd);
        defer c.allocator.free(qnw);
        const knw = try c.allocator.alloc(u16, hd);
        defer c.allocator.free(knw);
        util.common.fillDetF16(qh, 703, 0.02);
        util.common.fillDetF16(kh, 704, 0.02);
        util.common.fillDetF16(vh, 705, 0.02);
        util.common.fillSmallF16(qnw, 706, 1.0, 0.01);
        util.common.fillSmallF16(knw, 707, 1.0, 0.01);

        const q_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(qh), 128);
        const k_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(kh), 128);
        const v_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(vh), 128);
        const qnw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(qnw), 128);
        const knw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(knw), 128);
        const ao_d = try c.arena.alloc(T * nq * hd * 2, 128);
        try launch(c, vk.vqk, .{ T, nq + nkv, 1 }, .{ 32, 1, 1 }, abi.Hix2Lfm3VQkPrepArgs{
            .q_va = q_d.va,
            .k_va = k_d.va,
            .q_norm_w_va = qnw_d.va,
            .k_norm_w_va = knw_d.va,
            .n_q = nq,
            .n_kv = nkv,
            .head_dim = hd,
            .grid_h = grid_h,
            .grid_w = grid_w,
            .tokens_per_frame = T,
            .rope_theta = theta_v,
            .eps = eps_v,
        });
        try launch(c, vk.vattn, .{ (T + 127) / 128, nq, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3VAttnArgs{
            .q_va = q_d.va,
            .k_va = k_d.va,
            .v_va = v_d.va,
            .out_va = ao_d.va,
            .n_q = nq,
            .n_kv = nkv,
            .head_dim = hd,
            .tokens_per_frame = T,
        });
        const got_va = try c.allocator.alloc(u16, T * nq * hd);
        defer c.allocator.free(got_va);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_va), c.arena.buf, @intCast(ao_d.va - c.arena.buf.va));

        const qn = try c.allocator.alloc(f64, T * nq * hd);
        defer c.allocator.free(qn);
        const kn = try c.allocator.alloc(f64, T * nkv * hd);
        defer c.allocator.free(kn);
        const prep_head = struct {
            fn run(src: []const u16, nw: []const u16, dst: []f64, tok_n: u32, nh: u32, gw: u32, theta: f32, ep: f32) void {
                for (0..tok_n) |t| {
                    const yx = lfm3vYx(@intCast(t), gw);
                    for (0..nh) |h| {
                        const off = (t * nh + h) * 64;
                        var ss: f64 = 0;
                        for (0..64) |d| {
                            const v = util.common.f16BitsToF64(src[off + d]);
                            ss += v * v;
                        }
                        const inv = 1.0 / @sqrt(ss / 64.0 + ep);
                        var nv: [64]f64 = undefined;
                        for (0..64) |d| nv[d] = util.common.roundF16(util.common.roundF16(util.common.f16BitsToF64(src[off + d]) * inv) * util.common.f16BitsToF64(nw[d]));
                        for (0..32) |l| {
                            const pos: f64 = if (l < 16) @floatFromInt(yx.y) else @floatFromInt(yx.x);
                            const freq = 1.0 / std.math.pow(f64, @as(f64, theta), @as(f64, @floatFromInt(2 * (l & 15))) / 32.0);
                            const cs = @cos(pos * freq);
                            const sn = @sin(pos * freq);
                            dst[off + l] = nv[l] * cs - nv[l + 32] * sn;
                            dst[off + l + 32] = nv[l + 32] * cs + nv[l] * sn;
                        }
                    }
                }
            }
        }.run;
        prep_head(qh, qnw, qn, T, nq, grid_w, theta_v, eps_v);
        prep_head(kh, knw, kn, T, nkv, grid_w, theta_v, eps_v);

        const ref_va = try c.allocator.alloc(f64, T * nq * hd);
        defer c.allocator.free(ref_va);
        for (0..T) |t| {
            for (0..nq) |h| {
                const kvh = h / (nq / nkv);
                var scores: [16]f64 = undefined;
                var mx: f64 = -std.math.inf(f64);
                for (0..T) |j| {
                    var sc: f64 = 0;
                    for (0..hd) |d| sc += qn[(t * nq + h) * hd + d] * kn[(j * nkv + kvh) * hd + d];
                    scores[j] = sc * 0.125;
                    mx = @max(mx, scores[j]);
                }
                var lsum: f64 = 0;
                for (0..T) |j| {
                    scores[j] = @exp(scores[j] - mx);
                    lsum += scores[j];
                }
                for (0..hd) |d| {
                    var acc: f64 = 0;
                    for (0..T) |j| acc += scores[j] * util.common.f16BitsToF64(vh[(j * nkv + kvh) * hd + d]);
                    ref_va[(t * nq + h) * hd + d] = acc / lsum;
                }
            }
        }
        try report(out, "lfm3_vqk_vattn (4x4 grid, 16Q/8KV)", util.common.compareF16VsF64(got_va, ref_va), 6e-3);
    }
}

fn testLfm3AudioMel(c: Ctx, io: std.Io, hsaco_dir: []const u8, out: anytype) !void {
    const aud = try runner.loadModule(c.allocator, io, c.device, hsaco_dir, "lfm3_audio");
    const AudioTestKernels = struct {
        mel: hal.KernelDesc,
        repeat: hal.KernelDesc,
        cb_sum: hal.KernelDesc,
    };
    const tk = try kernel_bundle.loadRequired(AudioTestKernels, c.device, aud, .{
        .mel = "hix2_lfm3_mel_f16",
        .repeat = "hix2_lfm3_repeat_rows_f16",
        .cb_sum = "hix2_lfm3_codebook_sum_f16",
    });

    {
        const m = c.arena.mark();
        defer c.arena.reset(m);
        const pcm_len: usize = 1600;
        const F = audio_mod.frameCount(pcm_len);
        const padded: usize = (@as(usize, F) - 1) * audio_mod.hop + audio_mod.win;
        const pcm = try c.allocator.alloc(f32, padded);
        defer c.allocator.free(pcm);
        @memset(pcm, 0);
        for (0..pcm_len) |i| pcm[i] = @floatCast(0.5 * @sin(2.0 * std.math.pi * 440.0 * @as(f64, @floatFromInt(i)) / 16000.0));

        const dft = try c.allocator.alloc(f32, @as(usize, audio_mod.win) * 2 * audio_mod.n_bins);
        defer c.allocator.free(dft);
        audio_mod.buildDft(dft);
        const fb = try c.allocator.alloc(f32, @as(usize, audio_mod.n_mels) * audio_mod.n_bins);
        defer c.allocator.free(fb);
        audio_mod.buildMelFb(fb);

        const pcm_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(pcm), 128);
        const dft_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(dft), 128);
        const fb_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(fb), 128);
        const mel_d = try c.arena.alloc(@as(usize, F) * audio_mod.n_mels * 2, 128);

        try launch(c, tk.mel, .{ F, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3MelArgs{
            .pcm_va = pcm_d.va,
            .dft_va = dft_d.va,
            .fb_va = fb_d.va,
            .out_va = mel_d.va,
            .n_frames = F,
            .hop = audio_mod.hop,
            .win = audio_mod.win,
            .n_bins = audio_mod.n_bins,
            .n_mels = audio_mod.n_mels,
            .pad = 0,
        });
        const got_mel = try c.allocator.alloc(u16, @as(usize, F) * audio_mod.n_mels);
        defer c.allocator.free(got_mel);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_mel), c.arena.buf, @intCast(mel_d.va - c.arena.buf.va));

        const ref_mel = try c.allocator.alloc(f64, @as(usize, F) * audio_mod.n_mels);
        defer c.allocator.free(ref_mel);
        var pw: [audio_mod.n_bins]f64 = undefined;
        for (0..F) |f| {
            const base = f * audio_mod.hop;
            for (0..audio_mod.n_bins) |b| {
                var re: f64 = 0;
                var im: f64 = 0;
                for (0..audio_mod.win) |i| {
                    const s: f64 = pcm[base + i];
                    re += s * dft[i * 2 * audio_mod.n_bins + b];
                    im += s * dft[i * 2 * audio_mod.n_bins + audio_mod.n_bins + b];
                }
                pw[b] = re * re + im * im;
            }
            for (0..audio_mod.n_mels) |mi| {
                var acc: f64 = 0;
                for (0..audio_mod.n_bins) |b| acc += fb[mi * audio_mod.n_bins + b] * pw[b];
                ref_mel[f * audio_mod.n_mels + mi] = (@log10(@max(acc, 1e-12)) + 4.0) * 0.25;
            }
        }
        try report(out, "lfm3_mel_f16 (440Hz, 1600 samples -> 9x128)", util.common.compareF16VsF64(got_mel, ref_mel), 5e-3);
    }

    // Smoke-verify repeat_rows_f16 & codebook_sum_f16
    {
        const m = c.arena.mark();
        defer c.arena.reset(m);
        const rows: u32 = 4;
        const cols: u32 = 64;
        const rep: u32 = 3;
        const in_h = try c.allocator.alloc(u16, rows * cols);
        defer c.allocator.free(in_h);
        util.common.fillDetF16(in_h, 710, 0.05);
        const in_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(in_h), 128);
        const rep_d = try c.arena.alloc(rows * rep * cols * 2, 128);
        try launch(c, tk.repeat, .{ (rows * rep * cols + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3RepeatRowsArgs{
            .in_va = in_d.va,
            .out_va = rep_d.va,
            .rows = rows,
            .cols = cols,
            .rep = rep,
            .pad = 0,
        });
        const got_rep = try c.allocator.alloc(u16, rows * rep * cols);
        defer c.allocator.free(got_rep);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_rep), c.arena.buf, @intCast(rep_d.va - c.arena.buf.va));
        for (0..rows) |r| {
            for (0..rep) |j| {
                if (!std.mem.eql(u16, got_rep[(r * rep + j) * cols ..][0..cols], in_h[r * cols ..][0..cols])) return error.VerificationFailed;
            }
        }

        const n_cb: u32 = 8;
        const vocab: u32 = 16;
        const hidden: u32 = 256;
        const tab = try c.allocator.alloc(u16, n_cb * vocab * hidden);
        defer c.allocator.free(tab);
        util.common.fillDetF16(tab, 711, 0.02);
        const codes = [_]i32{ 1, 3, 5, 7, 2, 4, 6, 8 };
        const tab_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(tab), 128);
        const codes_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&codes), 128);
        const sum_d = try c.arena.alloc(hidden * 2, 128);
        try launch(c, tk.cb_sum, .{ (hidden + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3CodebookSumArgs{
            .table_va = tab_d.va,
            .codes_va = codes_d.va,
            .out_va = sum_d.va,
            .hidden = hidden,
            .n = n_cb,
            .vocab = vocab,
            .pad = 0,
        });
        const got_sum = try c.allocator.alloc(u16, hidden);
        defer c.allocator.free(got_sum);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_sum), c.arena.buf, @intCast(sum_d.va - c.arena.buf.va));
        var ref_sum: [hidden]f64 = undefined;
        for (0..hidden) |i| {
            var acc: f64 = 0;
            for (0..n_cb) |cb| acc += util.common.f16BitsToF64(tab[(@as(usize, @intCast(codes[cb])) + vocab * cb) * hidden + i]);
            ref_sum[i] = acc;
        }
        try report(out, "lfm3_repeat_and_codebook_sum", util.common.compareF16VsF64(got_sum, &ref_sum), 2e-3);
    }
}

fn roundEvenF64(x: f64) f64 {
    const f = @floor(x);
    if (x - f == 0.5) {
        const fi: i64 = @intFromFloat(f);
        return if ((fi & 1) == 0) f else f + 1.0;
    }
    return @round(x);
}

/// End-to-end synthetic `HI2BLOB7` pack -> `loadHi2V7FromPack` -> `fwht_quant_i8` -> `launchMatmul`
/// parity check against CPU reference (`hi2_v6.fwhtTileInplaceF64` + `hi2_v7.refGemmI8`).
fn testHi2V7Lfm3PackParity(c: Ctx, io: std.Io, out: anytype) !void {
    const kv7 = c.k.hi2_v7 orelse {
        try out.print("[SKIP] lfm3_hi2v7_pack_parity: hi2_v7 kernels unavailable\n", .{});
        return;
    };
    const a = c.allocator;
    const rows: u32 = 32;
    const cols: u32 = 256;
    const rot_in: u16 = 128;
    const n_rt: usize = rows / hi2_v7.TILE_H_V7;
    const n_kt: usize = cols / hi2_v7.TILE_W_V7;

    const cfgs = [_]struct {
        base: []const u8,
        cid: u8,
        is_soa: bool,
        blk_k: u32,
        k_out: u16,
        seed: u32,
    }{
        .{ .base = "model.layers.0.feed_forward.w1", .cid = hi2_v7.V7_W4NL_PERM_CODE_ID, .is_soa = false, .blk_k = 32, .k_out = 4, .seed = 0x7101 },
        .{ .base = "model.layers.0.self_attn.q_proj", .cid = hi2_v7.V7_MXFP_E2M1_K2_CODE_ID, .is_soa = true, .blk_k = 64, .k_out = 0, .seed = 0x7202 },
        .{ .base = "model.layers.0.self_attn.k_proj", .cid = hi2_v7.V7_DRAFT_U2_CODE_ID, .is_soa = false, .blk_k = 0, .k_out = 0, .seed = 0x7303 },
    };

    var blobs: [cfgs.len][]align(64) u8 = undefined;
    var codes_arr: [cfgs.len][]u32 = undefined;
    var rs_arr: [cfgs.len][]f32 = undefined;
    var qm_arr: [cfgs.len][]f32 = undefined;
    var exp_arr: [cfgs.len][]u8 = undefined;
    var ow_arr: [cfgs.len][]i8 = undefined;
    var os_arr: [cfgs.len][]u16 = undefined;
    var ds_arr: [cfgs.len][]u16 = undefined;
    var dz_arr: [cfgs.len][]u16 = undefined;
    var name_bufs: [cfgs.len * 4][192]u8 = undefined;
    const out_idx = [_]u16{ 3, 37, 129, 251 };

    var built_n: usize = 0;
    defer for (0..built_n) |i| {
        a.free(blobs[i]);
        a.free(codes_arr[i]);
        a.free(rs_arr[i]);
        a.free(qm_arr[i]);
        a.free(exp_arr[i]);
        a.free(ow_arr[i]);
        a.free(os_arr[i]);
        a.free(ds_arr[i]);
        a.free(dz_arr[i]);
    };

    var items = std.ArrayList(hix2pack.PackWriteItem).empty;
    defer items.deinit(a);

    const n_grp: usize = cols / hi2_v7.DRAFT_U2_GROUP_SIZE;
    for (cfgs, 0..) |cfg, idx| {
        const spec = try hi2_v7.codeSpecV7(cfg.cid);
        const nw: usize = spec.n_words;
        const codes = try a.alloc(u32, n_kt * n_rt * nw);
        codes_arr[idx] = codes;
        var rng: u32 = cfg.seed;
        for (0..n_kt) |kt| {
            for (0..n_rt) |rt| {
                const tid = hi2_v7.inputMajorTileIndex(rt, kt, n_rt, n_kt);
                for (0..nw) |w| {
                    const v = util.common.xs32(&rng);
                    if (cfg.is_soa) {
                        codes[hi2_v7.inputMajorSoaWordOffset(rt, kt, w, n_rt, nw)] = v;
                    } else {
                        codes[tid * nw + w] = v;
                    }
                }
            }
        }
        const rs = try a.alloc(f32, rows);
        rs_arr[idx] = rs;
        const qm = try a.alloc(f32, rows);
        qm_arr[idx] = qm;
        for (0..rows) |r| {
            rs[r] = 0.015 + @as(f32, @floatFromInt(util.common.xs32(&rng) % 20)) * 0.002;
            qm[r] = 0.90 + @as(f32, @floatFromInt(util.common.xs32(&rng) % 21)) * 0.01;
        }
        const exp_len: usize = if (cfg.blk_k > 0) @as(usize, rows) * (cols / cfg.blk_k) / 2 else 0;
        const exp_u4 = try a.alloc(u8, exp_len);
        exp_arr[idx] = exp_u4;
        for (exp_u4) |*eb| eb.* = @intCast((util.common.xs32(&rng) % 5) | ((util.common.xs32(&rng) % 5) << 4));

        const ow_len: usize = if (cfg.k_out > 0) @as(usize, rows) * cfg.k_out else 0;
        const ow = try a.alloc(i8, ow_len);
        ow_arr[idx] = ow;
        const os_len: usize = if (cfg.k_out > 0) rows else 0;
        const os = try a.alloc(u16, os_len);
        os_arr[idx] = os;
        if (cfg.k_out > 0) {
            for (0..rows) |r| {
                os[r] = @bitCast(@as(f16, 0.125));
                for (0..cfg.k_out) |j| ow[r * cfg.k_out + j] = @intCast(@as(i32, @intCast(util.common.xs32(&rng) % 61)) - 30);
            }
        }

        const is_draft = (cfg.cid == hi2_v7.V7_DRAFT_U2_CODE_ID);
        const ds_len: usize = if (is_draft) @as(usize, rows) * n_grp else 0;
        const ds = try a.alloc(u16, ds_len);
        ds_arr[idx] = ds;
        const dz = try a.alloc(u16, ds_len);
        dz_arr[idx] = dz;
        for (0..ds_len) |i| {
            ds[i] = @bitCast(@as(f16, @floatCast(0.0625 + @as(f32, @floatFromInt((util.common.xs32(&rng) % 6) + 1)) * 0.025)));
            dz[i] = @bitCast(@as(f16, @floatCast(-0.25 + @as(f32, @floatFromInt(util.common.xs32(&rng) % 6)) * 0.1)));
        }

        blobs[idx] = try hi2_v7_loader.buildBlobBytes(a, .{
            .rows = rows,
            .cols = cols,
            .uniform_cid = cfg.cid,
            .is_soa = cfg.is_soa,
            .rot_in = rot_in,
            .blk_k = cfg.blk_k,
            .codes = codes,
            .row_scale = rs,
            .exp_u4 = exp_u4,
            .out_idx = if (cfg.k_out > 0) &out_idx else &.{},
            .out_w = ow,
            .out_scale = os,
        });
        built_n = idx + 1;

        const bname = try std.fmt.bufPrint(&name_bufs[idx * 4 + 0], "{s}.hi2v7blob", .{cfg.base});
        try items.append(a, .{ .name = bname, .dtype = .u8, .shape = &.{blobs[idx].len}, .data = blobs[idx] });
        const qname = try std.fmt.bufPrint(&name_bufs[idx * 4 + 1], "{s}.hi2v7_scale_mult", .{cfg.base});
        try items.append(a, .{ .name = qname, .dtype = .f32, .shape = &.{rows}, .data = std.mem.sliceAsBytes(qm) });
        if (is_draft) {
            const dsn = try std.fmt.bufPrint(&name_bufs[idx * 4 + 2], "{s}.hi2v7_draft_scale", .{cfg.base});
            try items.append(a, .{ .name = dsn, .dtype = .f16, .shape = &.{ rows, n_grp }, .data = std.mem.sliceAsBytes(ds) });
            const dzn = try std.fmt.bufPrint(&name_bufs[idx * 4 + 3], "{s}.hi2v7_draft_zp", .{cfg.base});
            try items.append(a, .{ .name = dzn, .dtype = .f16, .shape = &.{ rows, n_grp }, .data = std.mem.sliceAsBytes(dz) });
        }
    }

    var path_buf: [128]u8 = undefined;
    const pack_path = try std.fmt.bufPrint(&path_buf, "/tmp/hix2_lfm3_hi2v7_test_{d}.hix2pack", .{@import("util").common.getPid()});
    _ = try hix2pack.writePackFile(a, pack_path, .{}, items.items);
    defer std.Io.Dir.cwd().deleteFile(io, pack_path) catch {};

    var pack = try hix2pack.Hix2PackStream.open(a, pack_path, false, true);
    defer pack.deinit();

    const mark = c.arena.mark();
    defer c.arena.reset(mark);

    const m_cases = [_]u32{ 1, 6 };
    for (cfgs, 0..) |cfg, idx| {
        const mat = (try hi2_v7_loader.loadHi2V7FromPack(a, c.device, c.arena, &pack, cfg.base, rows, cols)) orelse return error.MissingTensor;
        const is_draft = (cfg.cid == hi2_v7.V7_DRAFT_U2_CODE_ID);
        for (m_cases) |m_tokens| {
            const sub_mark = c.arena.mark();
            defer c.arena.reset(sub_mark);

            const x_h = try a.alloc(u16, @as(usize, m_tokens) * cols);
            defer a.free(x_h);
            const x_raw_f32 = try a.alloc(f32, @as(usize, m_tokens) * cols);
            defer a.free(x_raw_f32);
            util.common.fillDetF16(x_h, 0x900 + @as(u32, @intCast(idx)) * 16 + m_tokens, 0.04);
            for (x_h, x_raw_f32) |hv, *fv| fv.* = @floatCast(@as(f16, @bitCast(hv)));

            const x_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_h), 256);
            const x_i8_d = try c.arena.alloc(@as(usize, m_tokens) * cols, 256);
            const x_sc_d = try c.arena.alloc(@as(usize, m_tokens) * 4, 256);
            const f32_tmp_d = try c.arena.alloc(@as(usize, m_tokens) * rows * @sizeOf(f32), 256);
            const out_d = try c.arena.alloc(@as(usize, m_tokens) * rows * 2, 256);

            try hi2_v7_loader.launchFwhtQuantI8(c.device, c.q, kv7, x_d.va, mat.inv_col_scale_va, x_i8_d.va, x_sc_d.va, m_tokens, cols, mat.rot_in, mat.col_seed, .{});
            try hi2_v7_loader.launchMatmulWithScratch(c.device, c.q, kv7, mat, x_i8_d.va, x_sc_d.va, x_d.va, out_d.va, f32_tmp_d.va, f32_tmp_d.size, m_tokens, rows, cols, cols, false, false, true, .{});
            try c.device.submitBarrier(c.q, &.{}, c.sig);
            try c.device.waitSignal(c.q, c.sig, 5_000_000_000);

            const got_h = try a.alloc(u16, @as(usize, m_tokens) * rows);
            defer a.free(got_h);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_h), out_d);

            // CPU FWHT + i8 quant reference matching `hix2_v5_fwht_quant_i8`.
            const x_i8_ref = try a.alloc(i8, @as(usize, m_tokens) * cols);
            defer a.free(x_i8_ref);
            const x_sc_ref = try a.alloc(f32, m_tokens);
            defer a.free(x_sc_ref);
            var tile_buf: [rot_in]f64 = undefined;
            var x_rot: [cols]f64 = undefined;
            for (0..m_tokens) |mi| {
                for (0..cols / rot_in) |t| {
                    for (0..rot_in) |j| {
                        const col_i: u32 = @intCast(t * rot_in + j);
                        tile_buf[j] = util.common.f16BitsToF64(x_h[mi * cols + col_i]) * hi2_v6.pwSgnF64(col_i, hi2_v7.SEED_COL);
                    }
                    hi2_v6.fwhtTileInplaceF64(&tile_buf, rot_in);
                    @memcpy(x_rot[t * rot_in ..][0..rot_in], &tile_buf);
                }
                var amax: f64 = 0.0;
                for (x_rot) |v| amax = @max(amax, @abs(v));
                const sc: f64 = amax / 127.0;
                x_sc_ref[mi] = @floatCast(sc);
                const inv: f64 = if (amax > 0.0) 127.0 / amax else 0.0;
                for (0..cols) |ci| {
                    x_i8_ref[mi * cols + ci] = @intFromFloat(std.math.clamp(roundEvenF64(x_rot[ci] * inv), -127.0, 127.0));
                }
            }

            const ref_f32 = try a.alloc(f32, @as(usize, m_tokens) * rows);
            defer a.free(ref_f32);
            try hi2_v7.refGemmI8(
                cfg.cid,
                cfg.is_soa,
                codes_arr[idx],
                rs_arr[idx],
                qm_arr[idx],
                .{ .blk_k = cfg.blk_k, .packed_u4 = exp_arr[idx] },
                .{ .k_out = cfg.k_out, .idx = if (cfg.k_out > 0) &out_idx else &.{}, .w = ow_arr[idx], .scale = os_arr[idx] },
                if (is_draft) ds_arr[idx] else null,
                if (is_draft) dz_arr[idx] else null,
                x_i8_ref,
                x_sc_ref,
                x_raw_f32,
                m_tokens,
                rows,
                cols,
                rot_in,
                null,
                null,
                null,
                true,
                a,
                ref_f32,
            );
            const ref_f64 = try a.alloc(f64, ref_f32.len);
            defer a.free(ref_f64);
            for (ref_f32, ref_f64) |rv, *dv| dv.* = rv;
            var label_buf: [64]u8 = undefined;
            const label = try std.fmt.bufPrint(&label_buf, "lfm3_hi2v7_cid{d}_m{d}", .{ cfg.cid, m_tokens });
            try report(out, label, util.common.compareF16VsF64(got_h, ref_f64), 2e-2);
        }
    }

    try testHi2V7OuterSvhUnrotParity(c, io, out);
}

fn testHi2V7OuterSvhUnrotParity(c: Ctx, io: std.Io, out: anytype) !void {
    const kv7 = c.k.hi2_v7 orelse return;
    if (kv7.unrot_out_128 == null or kv7.f32_to_f16 == null) {
        try out.print("[SKIP] lfm3_hi2v7_outer_svh_rot128: unrot_out_128 or f32_to_f16 kernel unavailable\n", .{});
        return;
    }
    const a = c.allocator;
    const rows: u32 = 128;
    const cols: u32 = 128;
    const rot_in: u16 = 128;
    const n_rt: usize = rows / hi2_v7.TILE_H_V7;
    const n_kt: usize = cols / hi2_v7.TILE_W_V7;
    const spec = try hi2_v7.codeSpecV7(hi2_v7.V7_W4NL_PERM_CODE_ID);
    const codes = try a.alloc(u32, n_rt * n_kt * spec.n_words);
    defer a.free(codes);
    var rng: u32 = 0x7404;
    for (codes) |*cv| cv.* = util.common.xs32(&rng);

    const rs = try a.alloc(f32, rows);
    defer a.free(rs);
    const qm = try a.alloc(f32, rows);
    defer a.free(qm);
    const ones = try a.alloc(f32, rows);
    defer a.free(ones);
    for (0..rows) |r| {
        rs[r] = 0.015 + @as(f32, @floatFromInt(util.common.xs32(&rng) % 20)) * 0.002;
        qm[r] = 0.85 + @as(f32, @floatFromInt(util.common.xs32(&rng) % 31)) * 0.01;
        ones[r] = 1.0;
    }
    const exp_u4 = try a.alloc(u8, @as(usize, rows) * (cols / 32) / 2);
    defer a.free(exp_u4);
    for (exp_u4) |*eb| eb.* = @intCast((util.common.xs32(&rng) % 5) | ((util.common.xs32(&rng) % 5) << 4));

    const blob = try hi2_v7_loader.buildBlobBytes(a, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = hi2_v7.V7_W4NL_PERM_CODE_ID,
        .is_soa = false,
        .outer_svh = true,
        .rot_in = rot_in,
        .rot_out = 128,
        .blk_k = 32,
        .codes = codes,
        .row_scale = rs,
        .exp_u4 = exp_u4,
    });
    defer a.free(blob);

    var path_buf: [128]u8 = undefined;
    const pack_path = try std.fmt.bufPrint(&path_buf, "/tmp/hix2_lfm3_hi2v7_osvh_{d}.hix2pack", .{@import("util").common.getPid()});
    const base_no_qm = "model.layers.0.self_attn.o_proj";
    const base_qm = "model.layers.0.feed_forward.w2";
    const items = [_]hix2pack.PackWriteItem{
        .{ .name = base_no_qm ++ ".hi2v7blob", .dtype = .u8, .shape = &.{blob.len}, .data = blob },
        .{ .name = base_qm ++ ".hi2v7blob", .dtype = .u8, .shape = &.{blob.len}, .data = blob },
        .{ .name = base_qm ++ ".hi2v7_scale_mult", .dtype = .f32, .shape = &.{rows}, .data = std.mem.sliceAsBytes(qm) },
    };
    _ = try hix2pack.writePackFile(a, pack_path, .{}, &items);
    defer std.Io.Dir.cwd().deleteFile(io, pack_path) catch {};

    var pack = try hix2pack.Hix2PackStream.open(a, pack_path, false, true);
    defer pack.deinit();

    const mark = c.arena.mark();
    defer c.arena.reset(mark);

    const cases = [_]struct { base: []const u8, has_qm: bool, tag: []const u8 }{
        .{ .base = base_no_qm, .has_qm = false, .tag = "noqm" },
        .{ .base = base_qm, .has_qm = true, .tag = "qm" },
    };
    const m_cases = [_]u32{ 1, 6 };
    for (cases) |tc| {
        const mat = (try hi2_v7_loader.loadHi2V7FromPack(a, c.device, c.arena, &pack, tc.base, rows, cols)) orelse return error.MissingTensor;
        for (m_cases) |m_tokens| {
            const sub_mark = c.arena.mark();
            defer c.arena.reset(sub_mark);

            const x_h = try a.alloc(u16, @as(usize, m_tokens) * cols);
            defer a.free(x_h);
            util.common.fillDetF16(x_h, 0xA00 + m_tokens + @intFromBool(tc.has_qm), 0.04);

            const x_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_h), 256);
            const x_i8_d = try c.arena.alloc(@as(usize, m_tokens) * cols, 256);
            const x_sc_d = try c.arena.alloc(@as(usize, m_tokens) * 4, 256);
            const f32_tmp_d = try c.arena.alloc(@as(usize, m_tokens) * rows * @sizeOf(f32), 256);
            const out_d = try c.arena.alloc(@as(usize, m_tokens) * rows * 2, 256);

            try hi2_v7_loader.launchFwhtQuantI8(c.device, c.q, kv7, x_d.va, mat.inv_col_scale_va, x_i8_d.va, x_sc_d.va, m_tokens, cols, mat.rot_in, mat.col_seed, .{});
            try hi2_v7_loader.launchMatmulWithScratch(c.device, c.q, kv7, mat, x_i8_d.va, x_sc_d.va, x_d.va, out_d.va, f32_tmp_d.va, f32_tmp_d.size, m_tokens, rows, cols, cols, false, false, true, .{});
            try c.device.submitBarrier(c.q, &.{}, c.sig);
            try c.device.waitSignal(c.q, c.sig, 5_000_000_000);

            const got_h = try a.alloc(u16, @as(usize, m_tokens) * rows);
            defer a.free(got_h);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_h), out_d);

            const x_i8_ref = try a.alloc(i8, @as(usize, m_tokens) * cols);
            defer a.free(x_i8_ref);
            const x_sc_ref = try a.alloc(f32, m_tokens);
            defer a.free(x_sc_ref);
            var tile_buf: [rot_in]f64 = undefined;
            for (0..m_tokens) |mi| {
                for (0..rot_in) |j| {
                    const col_i: u32 = @intCast(j);
                    tile_buf[j] = util.common.f16BitsToF64(x_h[mi * cols + col_i]) * hi2_v6.pwSgnF64(col_i, hi2_v7.SEED_COL);
                }
                hi2_v6.fwhtTileInplaceF64(&tile_buf, rot_in);
                var amax: f64 = 0.0;
                for (tile_buf) |v| amax = @max(amax, @abs(v));
                x_sc_ref[mi] = @floatCast(amax / 127.0);
                const inv: f64 = if (amax > 0.0) 127.0 / amax else 0.0;
                for (0..cols) |ci| {
                    x_i8_ref[mi * cols + ci] = @intFromFloat(std.math.clamp(roundEvenF64(tile_buf[ci] * inv), -127.0, 127.0));
                }
            }

            // Compute pre-scale matmul, then inverse FWHT + row sign, then outer-SVH row_scale (* qad_scale_mult).
            const ref_pre = try a.alloc(f32, @as(usize, m_tokens) * rows);
            defer a.free(ref_pre);
            try hi2_v7.refGemmI8(
                hi2_v7.V7_W4NL_PERM_CODE_ID,
                false,
                codes,
                ones,
                null,
                .{ .blk_k = 32, .packed_u4 = exp_u4 },
                .{ .k_out = 0, .idx = &.{}, .w = &.{}, .scale = &.{} },
                null,
                null,
                x_i8_ref,
                x_sc_ref,
                null,
                m_tokens,
                rows,
                cols,
                rot_in,
                null,
                null,
                null,
                true,
                a,
                ref_pre,
            );
            const ref_f64 = try a.alloc(f64, ref_pre.len);
            defer a.free(ref_f64);
            var y_row: [rows]f64 = undefined;
            for (0..m_tokens) |mi| {
                for (0..rows) |r| y_row[r] = ref_pre[mi * rows + r];
                hi2_v6.fwhtTileInplaceF64(&y_row, 128);
                for (0..rows) |r| {
                    const sc = @as(f64, rs[r]) * (if (tc.has_qm) @as(f64, qm[r]) else 1.0);
                    ref_f64[mi * rows + r] = y_row[r] * hi2_v6.pwSgnF64(@intCast(r), hi2_v7.SEED_ROW_V6) * sc;
                }
            }
            var label_buf: [64]u8 = undefined;
            const label = try std.fmt.bufPrint(&label_buf, "lfm3_hi2v7_osvh_rot128_{s}_m{d}", .{ tc.tag, m_tokens });
            try report(out, label, util.common.compareF16VsF64(got_h, ref_f64), 2e-2);
        }
    }

    // Overflow regression: pre-scale matmul computes ~86,210 (> f16 max 65,504),
    // which must stay in f32 through unrot_out_128 + row_scale (~975.36 at idx 0, 0 elsewhere).
    {
        const sub_mark = c.arena.mark();
        defer c.arena.reset(sub_mark);
        const ov_codes = try a.alloc(u32, n_rt * n_kt * spec.n_words);
        defer a.free(ov_codes);
        @memset(ov_codes, 0);
        const ov_lut: [16]i8 = @splat(127);
        var ov_rs: [rows]f32 = @splat(0.001);
        const ov_blob = try hi2_v7_loader.buildBlobBytes(a, .{
            .rows = rows,
            .cols = cols,
            .uniform_cid = hi2_v7.V7_W4NL_PERM_CODE_ID,
            .is_soa = false,
            .outer_svh = true,
            .rot_in = rot_in,
            .rot_out = 128,
            .blk_k = 0,
            .codes = ov_codes,
            .row_scale = &ov_rs,
            .w4nl_lut = ov_lut,
        });
        defer a.free(ov_blob);
        const ov_mat = try hi2_v7_loader.uploadHi2V7Blob(c.device, c.arena, ov_blob, .{}, rows, cols);

        var x_h: [cols]u16 = undefined;
        for (0..cols) |ci| {
            const s: f32 = @floatCast(hi2_v6.pwSgnF64(@intCast(ci), hi2_v7.SEED_COL));
            x_h[ci] = @bitCast(@as(f16, @floatCast(60.0 * s)));
        }
        const x_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&x_h), 256);
        const x_i8_d = try c.arena.alloc(cols, 256);
        const x_sc_d = try c.arena.alloc(@sizeOf(f32), 256);
        const f32_tmp_d = try c.arena.alloc(@as(usize, rows) * @sizeOf(f32), 256);
        const out_d = try c.arena.alloc(@as(usize, rows) * @sizeOf(u16), 256);

        try hi2_v7_loader.launchFwhtQuantI8(c.device, c.q, kv7, x_d.va, 0, x_i8_d.va, x_sc_d.va, 1, cols, rot_in, hi2_v7.SEED_COL, .{});
        try hi2_v7_loader.launchMatmulWithScratch(c.device, c.q, kv7, ov_mat, x_i8_d.va, x_sc_d.va, x_d.va, out_d.va, f32_tmp_d.va, f32_tmp_d.size, 1, rows, cols, cols, false, false, true, .{});
        try c.device.submitBarrier(c.q, &.{}, c.sig);
        try c.device.waitSignal(c.q, c.sig, 5_000_000_000);

        var got_h: [rows]u16 = undefined;
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(&got_h), out_d);
        for (got_h) |hb| {
            const fv: f32 = @floatCast(@as(f16, @bitCast(hb)));
            if (!std.math.isFinite(fv)) {
                try out.print("[FAIL] lfm3_hi2v7_osvh_rot128_overflow: non-finite output {e:.3}\n", .{fv});
                return error.VerificationFailed;
            }
        }
        var ref_f64: [rows]f64 = @splat(0.0);
        ref_f64[0] = 60.0 * 127.0 * 128.0 * 0.001 * hi2_v6.pwSgnF64(0, hi2_v7.SEED_ROW_V6);
        try report(out, "lfm3_hi2v7_osvh_rot128_overflow", util.common.compareF16VsF64(&got_h, &ref_f64), 2e-2);
    }
}

fn testFitq2Lfm3Parity(c: Ctx, out: anytype) !void {
    if (!c.k.fitq2.loaded) {
        try out.print("[SKIP] lfm3_fitq2_parity: fitq2 kernel module not loaded\n", .{});
        return;
    }
    const a = c.allocator;
    const is_metal = (c.device.gfxTarget(c.q.dev_idx) == hal.METAL_GFX_TARGET);
    const fk = c.k.fitq2.forCode(abi.HIX2_FITQ_CODE_V2_PLAIN8);

    // 1. Standard plain8 rot_in=128 + rot_out=128 across gemv_sk4 (m=1), gemv_m4 (m=4), bm16 (m=16), bm64_bn128+unrot (m=64).
    {
        const M: u32 = 64;
        const R: u32 = 128;
        const K: u32 = 256;
        const k_blk: u32 = K / 128;
        const mark = c.arena.mark();
        defer c.arena.reset(mark);

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const w_u8 = try a.alloc(u8, R * K);
        defer a.free(w_u8);
        const w_sc = try a.alloc(f32, R);
        defer a.free(w_sc);
        util.common.fillDetF16(x_h, 0xF101, 0.04);
        for (0..R * K) |i| {
            const qi: i32 = @as(i32, @intCast((i * 11 + 5) % 199)) - 99;
            w_u8[i] = @as(u8, @bitCast(@as(i8, @intCast(qi)))) ^ 0x80;
        }
        for (0..R) |r| w_sc[r] = 0.01 + 0.0003 * @as(f32, @floatFromInt(r));
        var in_sig: [K / 32]u32 = @splat(0xA55A_3CC3);
        var out_sig: [R / 32]u32 = @splat(0x33CC_55AA);

        const x_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_h), 256);
        const w_d = try c.arena.allocUpload(c.device, w_u8, 256);
        const wsc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w_sc), 256);
        const isig_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&in_sig), 256);
        const osig_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&out_sig), 256);
        const xi8_d = try c.arena.alloc(M * K, 256);
        const xsc_d = try c.arena.alloc(M * k_blk * 4, 256);
        const xsum_d = try c.arena.alloc(M * k_blk * 4, 256);
        const out_d = try c.arena.alloc(M * R * 4, 256);

        const desc = abi.Hix2FitqDesc{
            .qdata_va = w_d.va,
            .eff_scale_va = wsc_d.va,
            .sign_in_va = isig_d.va,
            .out_signs_va = osig_d.va,
            .r_total = R,
            .k_cols = K,
            .code = abi.HIX2_FITQ_CODE_V2_PLAIN8,
            .rot_in = 128,
            .rot_out = 128,
            .flags = abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_OUT_ROT,
            .pad = .{ 0, 0 },
        };
        const desc_d = try c.arena.allocUpload(c.device, std.mem.asBytes(&desc), 64);
        const lds_q: u32 = if (is_metal) 0 else fitq_loader_common.quantDynLdsBytes(128);
        const qa = abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_d.va,
            .sign_in_va = isig_d.va,
            .out_i8_va = xi8_d.va,
            .out_sc_va = xsc_d.va,
            .out_sum_va = xsum_d.va,
            .n_rows = M,
            .k_cols = K,
            .rot_in = 128,
            .x_stride = 0,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        };
        try c.device.submitKernelEx(c.q, c.k.fitq2.quant_a8_blk128, .{ M, 1, 1 }, .{ 256, 1, 1 }, lds_q, std.mem.asBytes(&qa), c.sig, .{});
        try c.device.waitSignal(c.q, c.sig, 5_000_000_000);

        const xi8_h = try a.alloc(i8, M * K);
        defer a.free(xi8_h);
        const xsc_h = try a.alloc(f32, M * k_blk);
        defer a.free(xsc_h);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(xi8_h), xi8_d);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(xsc_h), xsc_d);

        // Build reference in f64 with inverse FWHT(128) + out_signs.
        const ref_f64 = try a.alloc(f64, M * R);
        defer a.free(ref_f64);
        var tile_r: [128]f64 = undefined;
        for (0..M) |m| {
            for (0..R) |r| {
                var acc: f64 = 0.0;
                for (0..k_blk) |b| {
                    var dot: i64 = 0;
                    for (0..128) |ci| {
                        const col = b * 128 + ci;
                        const wq: i64 = @as(i64, w_u8[r * K + col]) - 128;
                        dot += @as(i64, xi8_h[m * K + col]) * wq;
                    }
                    acc += @as(f64, @floatFromInt(dot)) * @as(f64, xsc_h[m * k_blk + b]);
                }
                tile_r[r] = acc * @as(f64, w_sc[r]);
            }
            hi2_v6.fwhtTileInplaceF64(&tile_r, 128);
            for (0..R) |r| {
                const bit = (out_sig[r >> 5] >> @intCast(r & 31)) & 1;
                ref_f64[m * R + r] = if (bit != 0) -tile_r[r] else tile_r[r];
            }
        }
        const got_f32 = try a.alloc(f32, M * R);
        defer a.free(got_f32);
        const ref_f32 = try a.alloc(f32, M * R);
        defer a.free(ref_f32);
        for (ref_f64, 0..) |rv, i| ref_f32[i] = @floatCast(rv);

        // m=1 gemv_cta_sk4 + unrot_out (out_f32=1, lm_head path)
        try launch(c, fk.gemv_a8_cta_sk4, .{ R / 64, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FitqGemvA8Args{
            .x_i8_va = xi8_d.va,
            .x_sc_va = xsc_d.va,
            .x_sum_va = xsum_d.va,
            .desc_va = desc_d.va,
            .router_ids_va = 0,
            .out_va = out_d.va,
            .m_tokens = 1,
            .out_stride = R,
            .expert_mod = 1,
            .x_src_div = 1,
            .out_f32 = 1,
            .use_slc = 0,
        });
        try launch(c, c.k.fitq2.unrot_out, .{ (R + 511) / 512, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2FitqUnrotOutArgs{
            .y_va = out_d.va,
            .out_signs_va = osig_d.va,
            .descs_va = desc_d.va,
            .eids_va = 0,
            .n_rows = 1,
            .n_cols = R,
            .rot_out = 128,
            .out_stride = R,
            .expert_mod = 1,
            .is_f32 = 1,
        });
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_f32[0..R]), out_d);
        try report(out, "lfm3_fitq2_plain8_sk4_unrot_f32", util.common.compareF32(got_f32[0..R], ref_f32[0..R]), 1.0e-3);

        // m=64 bm64_bn128 with fused unrot128 (out_f32=1)
        const bn_fk = c.k.fitq2.forCodeBm64Bn128(abi.HIX2_FITQ_CODE_V2_PLAIN8);
        try launch(c, bn_fk.gemm_a8_bm64_bn128, .{ M / 64, R / 128, 1 }, .{ 256, 1, 1 }, abi.Hix2FitqGemmA8Args{
            .x_i8_va = xi8_d.va,
            .x_sc_va = xsc_d.va,
            .x_sum_va = xsum_d.va,
            .sorted_ids_va = 0,
            .cta_info_va = 0,
            .num_ctas_va = 0,
            .descs_va = desc_d.va,
            .out_va = out_d.va,
            .pairs = M,
            .x_src_div = 1,
            .out_stride = R,
            .expert_mod = 1,
            .out_f32 = 1,
            .split_k = abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT,
        });
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_f32), out_d);
        try report(out, "lfm3_fitq2_plain8_bm64_bn128_fused_unrot", util.common.compareF32(got_f32, ref_f32), 1.0e-3);
    }

    // 2. gate_proj shape (r_total=16, k_cols=2048, rot_in=128, rot_out=16) non-multiple-of-64 row check.
    {
        const R: u32 = 16;
        const K: u32 = 2048;
        const k_blk: u32 = K / 128;
        const mark = c.arena.mark();
        defer c.arena.reset(mark);

        const x_h = try a.alloc(u16, K);
        defer a.free(x_h);
        const w_u8 = try a.alloc(u8, R * K);
        defer a.free(w_u8);
        const w_sc = try a.alloc(f32, R);
        defer a.free(w_sc);
        util.common.fillDetF16(x_h, 0xF202, 0.03);
        for (0..R * K) |i| w_u8[i] = @as(u8, @bitCast(@as(i8, @intCast(@as(i32, @intCast((i * 7 + 3) % 127)) - 63)))) ^ 0x80;
        for (0..R) |r| w_sc[r] = 0.02 + 0.001 * @as(f32, @floatFromInt(r));
        var out_sig: [1]u32 = .{0x5A3C};

        const x_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_h), 256);
        const w_d = try c.arena.allocUpload(c.device, w_u8, 256);
        const wsc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w_sc), 256);
        const osig_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&out_sig), 256);
        const xi8_d = try c.arena.alloc(K, 256);
        const xsc_d = try c.arena.alloc(k_blk * 4, 256);
        const xsum_d = try c.arena.alloc(k_blk * 4, 256);
        const out_d = try c.arena.alloc(R * 4, 256);
        const desc = abi.Hix2FitqDesc{
            .qdata_va = w_d.va,
            .eff_scale_va = wsc_d.va,
            .sign_in_va = 0,
            .out_signs_va = osig_d.va,
            .r_total = R,
            .k_cols = K,
            .code = abi.HIX2_FITQ_CODE_V2_PLAIN8,
            .rot_in = 1,
            .rot_out = 16,
            .flags = abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_OUT_ROT,
            .pad = .{ 0, 0 },
        };
        const desc_d = try c.arena.allocUpload(c.device, std.mem.asBytes(&desc), 64);

        try launch(c, c.k.fitq2.quant_a8_blk128, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_d.va,
            .sign_in_va = 0,
            .out_i8_va = xi8_d.va,
            .out_sc_va = xsc_d.va,
            .out_sum_va = xsum_d.va,
            .n_rows = 1,
            .k_cols = K,
            .rot_in = 1,
            .x_stride = 0,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        });
        try launch(c, fk.gemv_a8, .{ 1, 1, 1 }, .{ 64, 1, 1 }, abi.Hix2FitqGemvA8Args{
            .x_i8_va = xi8_d.va,
            .x_sc_va = xsc_d.va,
            .x_sum_va = xsum_d.va,
            .desc_va = desc_d.va,
            .router_ids_va = 0,
            .out_va = out_d.va,
            .m_tokens = 1,
            .out_stride = R,
            .expert_mod = 1,
            .x_src_div = 1,
            .out_f32 = 1,
            .use_slc = 0,
        });
        try launch(c, c.k.fitq2.unrot_out, .{ 1, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2FitqUnrotOutArgs{
            .y_va = out_d.va,
            .out_signs_va = osig_d.va,
            .descs_va = desc_d.va,
            .eids_va = 0,
            .n_rows = 1,
            .n_cols = R,
            .rot_out = 16,
            .out_stride = R,
            .expert_mod = 1,
            .is_f32 = 1,
        });

        const xi8_h = try a.alloc(i8, K);
        defer a.free(xi8_h);
        const xsc_h = try a.alloc(f32, k_blk);
        defer a.free(xsc_h);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(xi8_h), xi8_d);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(xsc_h), xsc_d);
        var tile16: [16]f64 = undefined;
        for (0..R) |r| {
            var acc: f64 = 0.0;
            for (0..k_blk) |b| {
                var dot: i64 = 0;
                for (0..128) |ci| {
                    const col = b * 128 + ci;
                    const wq: i64 = @as(i64, w_u8[r * K + col]) - 128;
                    dot += @as(i64, xi8_h[col]) * wq;
                }
                acc += @as(f64, @floatFromInt(dot)) * @as(f64, xsc_h[b]);
            }
            tile16[r] = acc * @as(f64, w_sc[r]);
        }
        hi2_v6.fwhtTileInplaceF64(&tile16, 16);
        var ref16: [16]f32 = undefined;
        for (0..R) |r| {
            const bit = (out_sig[0] >> @intCast(r)) & 1;
            ref16[r] = @floatCast(if (bit != 0) -tile16[r] else tile16[r]);
        }
        var got16: [16]f32 = undefined;
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(&got16), out_d);
        try report(out, "lfm3_fitq2_gate_proj_16x2048_unrot16", util.common.compareF32(&got16, &ref16), 1.0e-3);
    }
}

pub fn runTestLfm3Ops(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const k = try runner.loadKernels(allocator, io, device, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 64 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    const c = Ctx{ .allocator = allocator, .device = device, .q = q, .sig = sig, .k = &k, .arena = &arena };
    try testRmsNorm(c, false, out);
    try testRmsNorm(c, true, out);
    try testSwiglu(c, out);
    try testShortConv(c, 7, 2048, out);
    try testShortConv(c, 3, 768, out);
    try testShortConvTiled(c, 7, 2048, out);
    try testMlpSwigluGemm(c, out);
    // backbone full layer: hd 128, partial rope 0.5 -> 32 angles; SWA layer: window 8 (scaled down from 256)
    try testAttention(c, .{ .n_q = 16, .n_kv = 4, .hd = 128, .rope_angles = 32, .window = 0, .theta = 1.0e6 }, out);
    try testAttention(c, .{ .n_q = 16, .n_kv = 4, .hd = 128, .rope_angles = 64, .window = 8, .theta = 1.0e4 }, out);
    // depthformer: hd 32, 32Q/8KV
    try testAttention(c, .{ .n_q = 32, .n_kv = 8, .hd = 32, .rope_angles = 16, .window = 0, .theta = 1.0e6 }, out);
    try testSpotlight(c, out);
    try testD1Attention(c, abi.HIX2_LFM3_D1_MASK_PROMPT, out);
    try testD1Attention(c, abi.HIX2_LFM3_D1_MASK_SET, out);
    try testD1Attention(c, abi.HIX2_LFM3_D1_MASK_STATE, out);
    try testLfm3VcnAndVisionPrep(c, io, hsaco_dir, topo, out);
    try testLfm3AudioMel(c, io, hsaco_dir, out);
    try testHi2V7Lfm3PackParity(c, io, out);
    try testFitq2Lfm3Parity(c, out);
    try out.flush();
}
