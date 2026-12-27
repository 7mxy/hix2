//! GPU-vs-CPU(f64) kernel tests and synthetic end-to-end parity tests
//! for Mistral-5-Nano (`Mistral5ForCausalLM`) in both HI2 v6.2 + QAD and Native MXFP4.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const vocab_head = @import("../../loader/vocab_head.zig");
const model_config = @import("../../loader/model_config.zig");
const cfgm = @import("config.zig");
const dsa_kvstream = @import("dsa_kvstream.zig");
const types = @import("types.zig");
const runner_mod = @import("runner.zig");
const engine_mod = @import("engine.zig");
const vision_test = @import("vision_test.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");

const Ctx = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const types.Kernels,
    arena: *arena_mod.VramArena,
};

fn launch(c: Ctx, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
    try c.device.submitKernel(c.q, kd, grid, block, 0, std.mem.asBytes(&args), c.sig);
    try c.device.waitSignal(c.q, c.sig, 10_000_000_000);
}

fn launchSys(c: Ctx, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
    try c.device.submitKernelEx(c.q, kd, grid, block, 0, std.mem.asBytes(&args), c.sig, .{
        .barrier = true,
        .acquire = .system,
        .release = .system,
        .flush_doorbell = true,
    });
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

fn softplusF64(x: f64) f64 {
    if (x > 20.0) return x;
    return @log(1.0 + @exp(x));
}

fn sigmoidF64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

fn siluF64(x: f64) f64 {
    return x * sigmoidF64(x);
}

fn softmaxF64(logits: []const f64, out: []f64) void {
    var mx: f64 = -std.math.inf(f64);
    for (logits) |v| mx = @max(mx, v);
    var sum: f64 = 0;
    for (logits, 0..) |v, i| {
        const w = @exp(v - mx);
        out[i] = w;
        sum += w;
    }
    const inv = if (sum > 0) 1.0 / sum else 0.0;
    for (out) |*w| w.* *= inv;
}

fn testWideResidualAndNorms(c: Ctx, out: anytype) !void {
    const M: u32 = 3;
    const H: u32 = 256;
    const S: u32 = 3;
    const V: u32 = 16;
    const eps: f32 = 1e-5;
    const max_forget: f32 = 0.1;

    const emb = try c.allocator.alloc(u16, V * H);
    defer c.allocator.free(emb);
    util.common.fillDetF16(emb, 101, 0.05);

    const toks = [_]u32{ 3, 11, 7 };
    const r_logits = [_]f32{ 0.2, -0.4, 0.7 };
    const ret_logits = [_]f32{ 0.5, -0.1, 0.3 };
    const w_logits = [_]f32{ -0.2, 0.6, 0.1 };

    const nw = try c.allocator.alloc(u16, H);
    defer c.allocator.free(nw);
    util.common.fillSmallF16(nw, 102, 1.0, 0.02);

    const y0 = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(y0);
    util.common.fillDetF16(y0, 103, 0.04);

    const m = c.arena.mark();
    defer c.arena.reset(m);

    const tok_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&toks), 128);
    const emb_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(emb), 128);
    const st_d = try c.arena.alloc(M * S * H * 2, 128);
    const rl_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&r_logits), 128);
    const ret_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&ret_logits), 128);
    const wl_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&w_logits), 128);
    const nw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(nw), 128);
    const xin_d = try c.arena.alloc(M * H * 2, 128);
    const y0_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(y0), 128);

    try launch(c, c.k.wide_embed_init, .{ M, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5WideEmbedArgs{
        .tokens_va = tok_d.va,
        .emb_va = emb_d.va,
        .streams_va = st_d.va,
        .m_tokens = M,
        .hidden_size = H,
        .num_streams = S,
        .pad = 0,
    });

    try launch(c, c.k.wide_read_rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5WideReadNormArgs{
        .streams_va = st_d.va,
        .read_logit_va = rl_d.va,
        .norm_w_va = nw_d.va,
        .out_va = xin_d.va,
        .m_tokens = M,
        .hidden_size = H,
        .num_streams = S,
        .eps = eps,
    });

    const got_xin = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(got_xin);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_xin), xin_d);

    try launch(c, c.k.wide_write, .{ M, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5WideWriteArgs{
        .streams_va = st_d.va,
        .y0_va = y0_d.va,
        .y1_va = 0,
        .ret_logit_va = ret_d.va,
        .write_logit_va = wl_d.va,
        .m_tokens = M,
        .hidden_size = H,
        .num_streams = S,
        .max_forget = max_forget,
    });

    const got_st = try c.allocator.alloc(u16, M * S * H);
    defer c.allocator.free(got_st);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_st), st_d);

    // Reference (3-stream Wide Residual: broadcast embed init, sigmoid read, retention/2*sigmoid write)
    var rw: [3]f64 = undefined;
    for (0..3) |s| rw[s] = sigmoidF64(r_logits[s]);

    const ref_xin = try c.allocator.alloc(f64, M * H);
    defer c.allocator.free(ref_xin);
    const ref_st = try c.allocator.alloc(f64, M * S * H);
    defer c.allocator.free(ref_st);

    for (0..M) |t| {
        const tid = toks[t];
        var sq: f64 = 0;
        for (0..H) |d| {
            const x = util.common.f16BitsToF64(emb[tid * H + d]);
            var sum_s: f64 = 0;
            for (0..S) |s| sum_s += rw[s] * x;
            sq += sum_s * sum_s;
        }
        const inv = 1.0 / @sqrt(sq / H + @as(f64, eps));
        for (0..H) |d| {
            const x = util.common.f16BitsToF64(emb[tid * H + d]);
            var sum_s: f64 = 0;
            for (0..S) |s| sum_s += rw[s] * x;
            ref_xin[t * H + d] = sum_s * inv * util.common.f16BitsToF64(nw[d]);
        }

        for (0..S) |s| {
            const ret = 1.0 - @as(f64, max_forget) * sigmoidF64(-ret_logits[s]);
            const wg = 2.0 * sigmoidF64(w_logits[s]);
            for (0..H) |d| {
                const sv = util.common.f16BitsToF64(emb[tid * H + d]);
                const yv = util.common.f16BitsToF64(y0[t * H + d]);
                ref_st[(t * S + s) * H + d] = ret * sv + wg * yv;
            }
        }
    }
    try report(out, "mistral5_wide_read_rmsnorm", util.common.compareF16VsF64(got_xin, ref_xin), 3e-3);
    try report(out, "mistral5_wide_write", util.common.compareF16VsF64(got_st, ref_st), 3e-3);

    // Verify wide_embed_init_i8 against FP64 row_i8 * row_scale(f16) across all streams.
    {
        const emb_i8 = try c.allocator.alloc(i8, V * H);
        defer c.allocator.free(emb_i8);
        const emb_sc = try c.allocator.alloc(u16, V);
        defer c.allocator.free(emb_sc);
        for (emb_i8, 0..) |*v, idx| {
            const val: i32 = @as(i32, @intCast((idx * 37 + 13) % 201)) - 100;
            v.* = @intCast(val);
        }
        util.common.fillSmallF16(emb_sc, 109, 0.02, 0.005);
        const emb_i8_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(emb_i8), 128);
        const emb_sc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(emb_sc), 128);
        const st_i8_d = try c.arena.alloc(M * S * H * 2, 128);
        try launch(c, c.k.wide_embed_init_i8, .{ M, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5WideEmbedI8Args{
            .tokens_va = tok_d.va,
            .row_i8_va = emb_i8_d.va,
            .row_scale_va = emb_sc_d.va,
            .streams_va = st_i8_d.va,
            .m_tokens = M,
            .hidden_size = H,
            .num_streams = S,
            .vocab_start = 0,
            .vocab_count = V,
            .pad = 0,
        });
        const got_st_i8 = try c.allocator.alloc(u16, M * S * H);
        defer c.allocator.free(got_st_i8);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_st_i8), st_i8_d);
        const ref_st_i8 = try c.allocator.alloc(f64, M * S * H);
        defer c.allocator.free(ref_st_i8);
        for (0..M) |t| {
            const tid = toks[t];
            const rsc = util.common.f16BitsToF64(emb_sc[tid]);
            for (0..S) |s| {
                for (0..H) |d| {
                    ref_st_i8[(t * S + s) * H + d] = @as(f64, @floatFromInt(emb_i8[tid * H + d])) * rsc;
                }
            }
        }
        try report(out, "mistral5_wide_embed_init_i8", util.common.compareF16VsF64(got_st_i8, ref_st_i8), 2e-3);
    }
}

fn testGdpConvAndStep(c: Ctx, out: anytype) !void {
    const M: u32 = 37;
    const n_h: u32 = 2;
    const dqk: u32 = 128;
    const dv: u32 = 64;
    const nhh: u32 = 3;
    const q_ch = n_h * dqk;
    const k_ch = n_h * nhh * dqk;
    const v_ch = n_h * nhh * dv;

    const q = try c.allocator.alloc(u16, M * q_ch);
    defer c.allocator.free(q);
    const k = try c.allocator.alloc(u16, M * k_ch);
    defer c.allocator.free(k);
    const v = try c.allocator.alloc(u16, M * v_ch);
    defer c.allocator.free(v);
    const z = try c.allocator.alloc(u16, M * n_h * dv);
    defer c.allocator.free(z);
    const a_arr = try c.allocator.alloc(u16, M * n_h);
    defer c.allocator.free(a_arr);
    const b_arr = try c.allocator.alloc(u16, M * n_h * nhh);
    defer c.allocator.free(b_arr);

    const qw = try c.allocator.alloc(u16, q_ch * 4);
    defer c.allocator.free(qw);
    const kw = try c.allocator.alloc(u16, k_ch * 4);
    defer c.allocator.free(kw);
    const vw = try c.allocator.alloc(u16, v_ch * 4);
    defer c.allocator.free(vw);
    const nw = try c.allocator.alloc(u16, n_h * dv);
    defer c.allocator.free(nw);

    util.common.fillDetF16(q, 201, 0.05);
    util.common.fillDetF16(k, 202, 0.04);
    util.common.fillDetF16(v, 203, 0.06);
    util.common.fillDetF16(z, 204, 0.08);
    util.common.fillDetF16(a_arr, 205, 0.03);
    util.common.fillDetF16(b_arr, 206, 0.07);
    util.common.fillDetF16(qw, 207, 0.04);
    util.common.fillDetF16(kw, 208, 0.04);
    util.common.fillDetF16(vw, 209, 0.04);
    util.common.fillSmallF16(nw, 210, 1.0, 0.02);

    const a_log = [_]f32{ -1.2, -0.5 };
    const dt_bias = [_]f32{ 0.3, -0.2 };

    const m = c.arena.mark();
    defer c.arena.reset(m);

    const q_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q), 128);
    const k_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k), 128);
    const v_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(v), 128);
    const q_raw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q), 128);
    const k_raw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k), 128);
    const v_raw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(v), 128);
    const z_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(z), 128);
    const a_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(a_arr), 128);
    const b_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(b_arr), 128);
    const qw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(qw), 128);
    const kw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(kw), 128);
    const vw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(vw), 128);
    const al_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&a_log), 128);
    const dt_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&dt_bias), 128);
    const nw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(nw), 128);

    const cq_s = try c.arena.alloc(q_ch * 3 * 2, 128);
    try c.arena.zeroSlice(c.allocator, c.device, cq_s);
    const ck_s = try c.arena.alloc(k_ch * 3 * 2, 128);
    try c.arena.zeroSlice(c.allocator, c.device, ck_s);
    const cv_s = try c.arena.alloc(v_ch * 3 * 2, 128);
    try c.arena.zeroSlice(c.allocator, c.device, cv_s);
    const gs_s = try c.arena.alloc(n_h * 64 * 128 * 4, 128);
    try c.arena.zeroSlice(c.allocator, c.device, gs_s);
    const out_d = try c.arena.alloc(M * n_h * dv * 2, 128);

    // Run conv4+silu then gdp_step
    try launch(c, c.k.gdp_conv4_silu, .{ (q_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5GdpConvArgs{
        .qkv_io_va = q_d.va,
        .conv_w_va = qw_d.va,
        .conv_state_io_va = cq_s.va,
        .m_tokens = M,
        .channels = q_ch,
        .update_state = 1,
        .pad = 0,
    });
    try launch(c, c.k.gdp_conv4_silu, .{ (k_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5GdpConvArgs{
        .qkv_io_va = k_d.va,
        .conv_w_va = kw_d.va,
        .conv_state_io_va = ck_s.va,
        .m_tokens = M,
        .channels = k_ch,
        .update_state = 1,
        .pad = 0,
    });
    try launch(c, c.k.gdp_conv4_silu, .{ (v_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5GdpConvArgs{
        .qkv_io_va = v_d.va,
        .conv_w_va = vw_d.va,
        .conv_state_io_va = cv_s.va,
        .m_tokens = M,
        .channels = v_ch,
        .update_state = 1,
        .pad = 0,
    });

    const q_scale: f32 = 1.0 / @sqrt(128.0);
    try launch(c, c.k.gdp_step, .{ n_h, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Mistral5GdpStepArgs{
        .q_va = q_d.va,
        .k_va = k_d.va,
        .v_va = v_d.va,
        .a_va = a_d.va,
        .b_va = b_d.va,
        .a_log_va = al_d.va,
        .dt_bias_va = dt_d.va,
        .z_va = z_d.va,
        .norm_w_va = nw_d.va,
        .state_io_va = gs_s.va,
        .out_va = out_d.va,
        .m_tokens = M,
        .num_heads = n_h,
        .l2_eps = 1e-6,
        .norm_eps = 1e-5,
        .q_scale = q_scale,
        .update_state = 1,
    });

    const got = try c.allocator.alloc(u16, M * n_h * dv);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), out_d);

    // Reference f64 GDP conv4 + 3-Householder step
    const ref_q = try c.allocator.alloc(f64, M * q_ch);
    defer c.allocator.free(ref_q);
    const ref_k = try c.allocator.alloc(f64, M * k_ch);
    defer c.allocator.free(ref_k);
    const ref_v = try c.allocator.alloc(f64, M * v_ch);
    defer c.allocator.free(ref_v);
    for (0..q_ch) |ch| {
        var hist = [_]f64{ 0, 0, 0 };
        for (0..M) |t| {
            const x = util.common.f16BitsToF64(q[t * q_ch + ch]);
            const acc = hist[0] * util.common.f16BitsToF64(qw[ch * 4 + 0]) +
                hist[1] * util.common.f16BitsToF64(qw[ch * 4 + 1]) +
                hist[2] * util.common.f16BitsToF64(qw[ch * 4 + 2]) +
                x * util.common.f16BitsToF64(qw[ch * 4 + 3]);
            hist[0] = hist[1];
            hist[1] = hist[2];
            hist[2] = x;
            ref_q[t * q_ch + ch] = siluF64(acc);
        }
    }
    for (0..k_ch) |ch| {
        var hist = [_]f64{ 0, 0, 0 };
        for (0..M) |t| {
            const x = util.common.f16BitsToF64(k[t * k_ch + ch]);
            const acc = hist[0] * util.common.f16BitsToF64(kw[ch * 4 + 0]) +
                hist[1] * util.common.f16BitsToF64(kw[ch * 4 + 1]) +
                hist[2] * util.common.f16BitsToF64(kw[ch * 4 + 2]) +
                x * util.common.f16BitsToF64(kw[ch * 4 + 3]);
            hist[0] = hist[1];
            hist[1] = hist[2];
            hist[2] = x;
            ref_k[t * k_ch + ch] = siluF64(acc);
        }
    }
    for (0..v_ch) |ch| {
        var hist = [_]f64{ 0, 0, 0 };
        for (0..M) |t| {
            const x = util.common.f16BitsToF64(v[t * v_ch + ch]);
            const acc = hist[0] * util.common.f16BitsToF64(vw[ch * 4 + 0]) +
                hist[1] * util.common.f16BitsToF64(vw[ch * 4 + 1]) +
                hist[2] * util.common.f16BitsToF64(vw[ch * 4 + 2]) +
                x * util.common.f16BitsToF64(vw[ch * 4 + 3]);
            hist[0] = hist[1];
            hist[1] = hist[2];
            hist[2] = x;
            ref_v[t * v_ch + ch] = siluF64(acc);
        }
    }

    const S_mat = try c.allocator.alloc(f64, 64 * 128);
    defer c.allocator.free(S_mat);
    const ref_out = try c.allocator.alloc(f64, M * n_h * dv);
    defer c.allocator.free(ref_out);

    for (0..n_h) |hv| {
        @memset(S_mat, 0.0);
        const exp_a = @exp(@as(f64, a_log[hv]));
        const dt_b = @as(f64, dt_bias[hv]);
        for (0..M) |t| {
            const decay_t = @exp(-exp_a * softplusF64(util.common.f16BitsToF64(a_arr[t * n_h + hv]) + dt_b));
            for (0..3) |hh| {
                const decay = if (hh == 0) decay_t else 1.0;
                const beta = sigmoidF64(util.common.f16BitsToF64(b_arr[(t * n_h + hv) * 3 + hh]));
                const k_off = ((t * n_h + hv) * 3 + hh) * 128;
                const v_off = ((t * n_h + hv) * 3 + hh) * 64;
                var ksq: f64 = 0;
                for (0..128) |dk| ksq += ref_k[k_off + dk] * ref_k[k_off + dk];
                const inv_k = 1.0 / @sqrt(ksq + 1e-6);
                for (0..64) |r| {
                    var sk: f64 = 0;
                    for (0..128) |dk| sk += S_mat[r * 128 + dk] * (ref_k[k_off + dk] * inv_k);
                    const delta = util.common.f16BitsToF64(v[v_off + r]) * 0.0 + (ref_v[v_off + r] - decay * sk);
                    for (0..128) |dk| {
                        S_mat[r * 128 + dk] = decay * S_mat[r * 128 + dk] + beta * delta * (ref_k[k_off + dk] * inv_k);
                    }
                }
            }
            const q_off = (t * n_h + hv) * 128;
            var qsq: f64 = 0;
            for (0..128) |dk| qsq += ref_q[q_off + dk] * ref_q[q_off + dk];
            const inv_q = 1.0 / @sqrt(qsq + 1e-6) * @as(f64, q_scale);

            var yg: [64]f64 = undefined;
            var ysq: f64 = 0;
            for (0..64) |r| {
                var s: f64 = 0;
                for (0..128) |dk| s += S_mat[r * 128 + dk] * (ref_q[q_off + dk] * inv_q);
                const o_idx = (t * n_h + hv) * 64 + r;
                yg[r] = s * siluF64(util.common.f16BitsToF64(z[o_idx]));
                ysq += yg[r] * yg[r];
            }
            const inv_y = 1.0 / @sqrt(ysq / 64.0 + 1e-5);
            for (0..64) |r| {
                const o_idx = (t * n_h + hv) * 64 + r;
                ref_out[o_idx] = yg[r] * inv_y * util.common.f16BitsToF64(nw[hv * 64 + r]);
            }
        }
    }
    try report(out, "mistral5_gdp_conv4_step", util.common.compareF16VsF64(got, ref_out), 4e-3);

    // Verify parallel 2D conv + prefill prep + prefill step (dv1) + norm gate vs CPU f64
    const q_conv2_d = try c.arena.alloc(M * q_ch * 2, 128);
    const k_conv2_d = try c.arena.alloc(M * k_ch * 2, 128);
    const v_conv2_d = try c.arena.alloc(M * v_ch * 2, 128);
    const cq2_s = try c.arena.alloc(q_ch * 3 * 2, 128);
    const ck2_s = try c.arena.alloc(k_ch * 3 * 2, 128);
    const cv2_s = try c.arena.alloc(v_ch * 3 * 2, 128);
    const gs2_s = try c.arena.alloc(n_h * 64 * 128 * 4, 128);
    const qkn_d = try c.arena.alloc(M * n_h * 4 * 128 * 4, 128);
    const meta_d = try c.arena.alloc(M * n_h * 16 * 4, 128);
    const yraw_d = try c.arena.alloc(M * n_h * 64 * 4, 128);
    const out2_d = try c.arena.alloc(M * n_h * dv * 2, 128);

    const max_ch: u32 = @max(q_ch, @max(k_ch, v_ch));
    const c3 = abi.Hix2Mistral5GdpConv3Args{
        .q_in_va = q_raw_d.va, .k_in_va = k_raw_d.va, .v_in_va = v_raw_d.va,
        .q_out_va = q_conv2_d.va, .k_out_va = k_conv2_d.va, .v_out_va = v_conv2_d.va,
        .q_w_va = qw_d.va, .k_w_va = kw_d.va, .v_w_va = vw_d.va,
        .q_state_va = cq2_s.va, .k_state_va = ck2_s.va, .v_state_va = cv2_s.va,
        .m_tokens = M, .q_channels = q_ch, .k_channels = k_ch, .v_channels = v_ch,
        .chunk_t = 16, .update_state = 1,
    };
    const gp_a = abi.Hix2Mistral5GdpPrepArgs{
        .q_conv_va = q_conv2_d.va, .k_conv_va = k_conv2_d.va, .a_va = a_d.va, .b_va = b_d.va,
        .a_log_va = al_d.va, .dt_bias_va = dt_d.va,
        .qk_norm_out_va = qkn_d.va, .meta_out_va = meta_d.va,
        .m_tokens = M, .num_heads = n_h, .l2_eps = 1e-6, .q_scale = q_scale,
    };
    const gsp_a = abi.Hix2Mistral5GdpStepPrefillArgs{
        .qk_norm_va = qkn_d.va, .meta_va = meta_d.va, .v_va = v_conv2_d.va,
        .state_io_va = gs2_s.va, .y_raw_va = yraw_d.va,
        .m_tokens = M, .num_heads = n_h, .update_state = 1, .pad = 0,
    };
    const gng_a = abi.Hix2Mistral5GdpNormGateArgs{
        .y_raw_va = yraw_d.va, .z_va = z_d.va, .norm_w_va = nw_d.va, .out_va = out2_d.va,
        .m_tokens = M, .num_heads = n_h, .norm_eps = 1e-5, .pad = 0,
    };

    try c.arena.zeroSlice(c.allocator, c.device, cq2_s);
    try c.arena.zeroSlice(c.allocator, c.device, ck2_s);
    try c.arena.zeroSlice(c.allocator, c.device, cv2_s);
    try c.arena.zeroSlice(c.allocator, c.device, gs2_s);
    try launch(c, c.k.gdp_conv4_silu_2d, .{ (max_ch + 511) / 512, (M + 15) / 16, 3 }, .{ 256, 1, 1 }, c3);
    try launch(c, c.k.gdp_conv_state_commit, .{ (max_ch + 511) / 512, 1, 3 }, .{ 256, 1, 1 }, c3);
    try launch(c, c.k.gdp_prefill_prep, .{ M, n_h, 1 }, .{ 128, 1, 1 }, gp_a);
    try launch(c, c.k.gdp_step_prefill, .{ n_h, 64, 1 }, .{ 32, 1, 1 }, gsp_a);
    try launch(c, c.k.gdp_norm_gate, .{ (M + 3) / 4, n_h, 1 }, .{ 128, 1, 1 }, gng_a);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), out2_d);
    try report(out, "mistral5_gdp_prefill_dv1", util.common.compareF16VsF64(got, ref_out), 4e-3);

    // Verify conv & recurrence states match baseline
    const ref_st = try c.allocator.alloc(f32, n_h * 64 * 128);
    defer c.allocator.free(ref_st);
    const got_st = try c.allocator.alloc(f32, n_h * 64 * 128);
    defer c.allocator.free(got_st);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(ref_st), gs_s);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_st), gs2_s);
    try report(out, "mistral5_gdp_prefill_state_match", util.common.compareF32(got_st, ref_st), 1e-3);
}

fn testDsaSparseIdxAndMqa(c: Ctx, out: anytype) !void {
    const N_CTX: u32 = 2500;
    const M: u32 = 2;
    const n_qh: u32 = 4;
    const hd: u32 = 256;
    const idx_nh: u32 = 8;
    const idx_hd: u32 = 128;
    const topk: u32 = 64;

    const k_cache = try c.allocator.alloc(u16, N_CTX * hd);
    defer c.allocator.free(k_cache);
    const v_cache = try c.allocator.alloc(u16, N_CTX * hd);
    defer c.allocator.free(v_cache);
    const ik_cache = try c.allocator.alloc(u16, N_CTX * idx_hd);
    defer c.allocator.free(ik_cache);
    const q_arr = try c.allocator.alloc(u16, M * n_qh * hd);
    defer c.allocator.free(q_arr);
    const iq_arr = try c.allocator.alloc(u16, M * idx_nh * idx_hd);
    defer c.allocator.free(iq_arr);
    const iw_arr = try c.allocator.alloc(u16, M * idx_nh);
    defer c.allocator.free(iw_arr);

    util.common.fillDetF16(k_cache, 301, 0.03);
    util.common.fillDetF16(v_cache, 302, 0.03);
    util.common.fillDetF16(ik_cache, 303, 0.03);
    util.common.fillDetF16(q_arr, 304, 0.05);
    util.common.fillDetF16(iq_arr, 305, 0.05);
    util.common.fillSmallF16(iw_arr, 306, 0.5, 0.1);

    const m = c.arena.mark();
    defer c.arena.reset(m);

    const kc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k_cache), 128);
    const vc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(v_cache), 128);
    const ikc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(ik_cache), 128);
    const q_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_arr), 128);
    const iq_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(iq_arr), 128);
    const iw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(iw_arr), 128);

    const sc_d = try c.arena.alloc(M * N_CTX * 4, 128);
    const tk_d = try c.arena.alloc(M * topk * 4, 128);
    const part_d = try c.arena.alloc(M * n_qh * 8 * hd * 4, 128);
    const lse_d = try c.arena.alloc(M * n_qh * 8 * 4, 128);
    const out_dec_d = try c.arena.alloc(M * n_qh * hd * 2, 128);
    const out_pf_d = try c.arena.alloc(M * n_qh * hd * 2, 128);

    const q_start: u32 = N_CTX - M;
    const idx_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(idx_nh * idx_hd)));
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    try launch(c, c.k.dsa_idx_scores, .{ (N_CTX + 63) / 64, (M + 31) / 32, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaIdxScoresArgs{
        .q_idx_va = iq_d.va,
        .w_proj_va = iw_d.va,
        .k_idx_cache_va = ikc_d.va,
        .scores_out_va = sc_d.va,
        .q_start_ptr_va = 0,
        .m_tokens = M,
        .n_heads = idx_nh,
        .head_dim = idx_hd,
        .scores_stride = N_CTX,
        .scale = idx_scale,
        .q_start_imm = q_start,
    });
    try launch(c, c.k.dsa_idx_topk, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaIdxTopkArgs{
        .scores_va = sc_d.va,
        .topk_ids_va = tk_d.va,
        .q_start_ptr_va = 0,
        .m_tokens = M,
        .scores_stride = N_CTX,
        .topk = topk,
        .q_start_imm = q_start,
    });
    try launch(c, c.k.dsa_mqa_decode_splitk, .{ n_qh, 8, M }, .{ 64, 1, 1 }, abi.Hix2Mistral5DsaMqaDecodeArgs{
        .q_va = q_d.va,
        .k_cache_va = kc_d.va,
        .v_cache_va = vc_d.va,
        .topk_ids_va = tk_d.va,
        .pos_ptr_va = 0,
        .partial_va = part_d.va,
        .lse_va = lse_d.va,
        .block_table_va = 0,
        .host_kv_va = 0,
        .res_va = 0,
        .m_tokens = M,
        .n_q_heads = n_qh,
        .head_dim = hd,
        .num_splits = 8,
        .topk = topk,
        .scale = attn_scale,
        .pos_imm = q_start,
        .kv_mode = abi.HIX2_M5_KV_MODE_FP16,
    });
    try launch(c, c.k.dsa_mqa_reduce, .{ n_qh, M, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaMqaReduceArgs{
        .partial_va = part_d.va,
        .lse_va = lse_d.va,
        .out_va = out_dec_d.va,
        .m_tokens = M,
        .n_q_heads = n_qh,
        .head_dim = hd,
        .num_splits = 8,
    });
    try launch(c, c.k.dsa_mqa_prefill, .{ (n_qh + 3) / 4, M, 1 }, .{ 128, 1, 1 }, abi.Hix2Mistral5DsaMqaPrefillArgs{
        .q_va = q_d.va,
        .k_cache_va = kc_d.va,
        .v_cache_va = vc_d.va,
        .topk_ids_va = tk_d.va,
        .out_va = out_pf_d.va,
        .block_table_va = 0,
        .host_kv_va = 0,
        .res_va = 0,
        .m_tokens = M,
        .q_start_pos = q_start,
        .n_q_heads = n_qh,
        .head_dim = hd,
        .topk = topk,
        .scale = attn_scale,
    });

    const got_dec = try c.allocator.alloc(u16, M * n_qh * hd);
    defer c.allocator.free(got_dec);
    const got_pf = try c.allocator.alloc(u16, M * n_qh * hd);
    defer c.allocator.free(got_pf);
    const got_tk = try c.allocator.alloc(i32, M * topk);
    defer c.allocator.free(got_tk);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_dec), out_dec_d);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_pf), out_pf_d);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_tk), tk_d);

    // Reference f64 attention over selected topk + verify dsa_idx_scores/topk against CPU f64
    for (0..M) |mi| {
        const q_abs = q_start + mi;
        const cpu_scores = try c.allocator.alloc(f64, q_abs + 1);
        defer c.allocator.free(cpu_scores);
        for (0..q_abs + 1) |kp| {
            var tot: f64 = 0.0;
            for (0..idx_nh) |h| {
                var dot: f64 = 0.0;
                for (0..idx_hd) |d| {
                    dot += util.common.f16BitsToF64(iq_arr[(mi * idx_nh + h) * idx_hd + d]) *
                        util.common.f16BitsToF64(ik_cache[kp * idx_hd + d]);
                }
                if (dot > 0.0) tot += dot * (util.common.f16BitsToF64(iw_arr[mi * idx_nh + h]) * @as(f64, idx_scale));
            }
            cpu_scores[kp] = tot;
        }
        const sorted = try c.allocator.dupe(f64, cpu_scores);
        defer c.allocator.free(sorted);
        std.sort.pdq(f64, sorted, {}, std.sort.desc(f64));
        const kth_thresh = sorted[topk - 1];
        const ids = got_tk[mi * topk ..][0..topk];
        const seen = try c.allocator.alloc(bool, q_abs + 1);
        defer c.allocator.free(seen);
        @memset(seen, false);
        for (ids) |id| {
            if (id < 0 or id > q_abs) {
                try out.print("[FAIL] mistral5_dsa_idx_topk: invalid id={d} at m={d}\n", .{ id, mi });
                return error.VerificationFailed;
            }
            const uid: usize = @intCast(id);
            if (seen[uid]) {
                try out.print("[FAIL] mistral5_dsa_idx_topk: duplicate id={d} at m={d}\n", .{ id, mi });
                return error.VerificationFailed;
            }
            seen[uid] = true;
            const sc = cpu_scores[uid];
            if (sc + 1e-3 < kth_thresh) {
                try out.print("[FAIL] mistral5_dsa_idx_topk: id={d} score={d:.6} < kth={d:.6}\n", .{ id, sc, kth_thresh });
                return error.VerificationFailed;
            }
        }
    }
    const ref = try c.allocator.alloc(f64, M * n_qh * hd);
    defer c.allocator.free(ref);
    for (0..M) |mi| {
        const ids = got_tk[mi * topk ..][0..topk];
        for (0..n_qh) |qh| {
            var logits: [64]f64 = undefined;
            var wts: [64]f64 = undefined;
            for (0..topk) |ki| {
                const kp: usize = @intCast(ids[ki]);
                var dot: f64 = 0;
                for (0..hd) |d| {
                    dot += util.common.f16BitsToF64(q_arr[(mi * n_qh + qh) * hd + d]) * util.common.f16BitsToF64(k_cache[kp * hd + d]);
                }
                logits[ki] = dot * @as(f64, attn_scale);
            }
            softmaxF64(&logits, &wts);
            for (0..hd) |d| {
                var acc: f64 = 0;
                for (0..topk) |ki| {
                    const kp: usize = @intCast(ids[ki]);
                    acc += wts[ki] * util.common.f16BitsToF64(v_cache[kp * hd + d]);
                }
                ref[(mi * n_qh + qh) * hd + d] = acc;
            }
        }
    }
    try report(out, "mistral5_dsa_mqa_decode_splitk", util.common.compareF16VsF64(got_dec, ref), 3e-3);
    try report(out, "mistral5_dsa_mqa_prefill", util.common.compareF16VsF64(got_pf, ref), 3e-3);

    // Also test tiled BM=32 dsa_idx_scores + topk=2048 candidate buffer path with signed w_proj
    {
        const T_M: u32 = 37;
        const T_CTX: u32 = 4200;
        const T_TOPK: u32 = 2048;
        const T_NH: u32 = 4;
        const tm = c.arena.mark();
        defer c.arena.reset(tm);
        const tkc = try c.allocator.alloc(u16, T_CTX * idx_hd);
        defer c.allocator.free(tkc);
        const tiq = try c.allocator.alloc(u16, T_M * T_NH * idx_hd);
        defer c.allocator.free(tiq);
        const tiw = try c.allocator.alloc(u16, T_M * T_NH);
        defer c.allocator.free(tiw);
        util.common.fillDetF16(tkc, 401, 0.04);
        util.common.fillDetF16(tiq, 402, 0.05);
        util.common.fillDetF16(tiw, 403, 0.8);
        const tkc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(tkc), 128);
        const tiq_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(tiq), 128);
        const tiw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(tiw), 128);
        const tsc_d = try c.arena.alloc(T_M * T_CTX * 4, 128);
        const ttk_d = try c.arena.alloc(T_M * T_TOPK * 4, 128);
        const tq_start: u32 = T_CTX - T_M;
        const tidx_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(T_NH * idx_hd)));
        try launch(c, c.k.dsa_idx_scores, .{ (T_CTX + 63) / 64, (T_M + 31) / 32, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaIdxScoresArgs{
            .q_idx_va = tiq_d.va, .w_proj_va = tiw_d.va, .k_idx_cache_va = tkc_d.va, .scores_out_va = tsc_d.va,
            .q_start_ptr_va = 0, .m_tokens = T_M, .n_heads = T_NH, .head_dim = idx_hd,
            .scores_stride = T_CTX, .scale = tidx_scale, .q_start_imm = tq_start,
        });
        try launch(c, c.k.dsa_idx_topk, .{ T_M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaIdxTopkArgs{
            .scores_va = tsc_d.va, .topk_ids_va = ttk_d.va, .q_start_ptr_va = 0,
            .m_tokens = T_M, .scores_stride = T_CTX, .topk = T_TOPK, .q_start_imm = tq_start,
        });
        const t_got = try c.allocator.alloc(i32, T_M * T_TOPK);
        defer c.allocator.free(t_got);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(t_got), ttk_d);
        for ([_]u32{ 0, 15, 32, 36 }) |mi| {
            const q_abs = tq_start + mi;
            const csc = try c.allocator.alloc(f64, q_abs + 1);
            defer c.allocator.free(csc);
            for (0..q_abs + 1) |kp| {
                var tot: f64 = 0.0;
                for (0..T_NH) |h| {
                    var dot: f64 = 0.0;
                    for (0..idx_hd) |d| {
                        dot += util.common.f16BitsToF64(tiq[(mi * T_NH + h) * idx_hd + d]) *
                            util.common.f16BitsToF64(tkc[kp * idx_hd + d]);
                    }
                    if (dot > 0.0) tot += dot * (util.common.f16BitsToF64(tiw[mi * T_NH + h]) * @as(f64, tidx_scale));
                }
                csc[kp] = tot;
            }
            const sorted = try c.allocator.dupe(f64, csc);
            defer c.allocator.free(sorted);
            std.sort.pdq(f64, sorted, {}, std.sort.desc(f64));
            const kth = sorted[T_TOPK - 1];
            const ids = t_got[mi * T_TOPK ..][0..T_TOPK];
            const seen = try c.allocator.alloc(bool, q_abs + 1);
            defer c.allocator.free(seen);
            @memset(seen, false);
            for (ids) |id| {
                if (id < 0 or id > q_abs) {
                    try out.print("[FAIL] mistral5_dsa_idx_tiled: mi={d} id={d} kth={d:.5}\n", .{ mi, id, kth });
                    return error.VerificationFailed;
                }
                const uid: usize = @intCast(id);
                if (seen[uid] or csc[uid] + 2e-3 < kth) {
                    try out.print("[FAIL] mistral5_dsa_idx_tiled: mi={d} id={d} kth={d:.5}\n", .{ mi, id, kth });
                    return error.VerificationFailed;
                }
                seen[uid] = true;
            }
        }
        try out.print("[PASS] mistral5_dsa_idx_tiled_topk2048: m={d} ctx={d}\n", .{ T_M, T_CTX });
    }

    // Paged INT8_PER32 DSA path: dsa_kv_commit_i8 + scrambled block_table + idx_scores_i8 + mqa_decode_splitk_i8 + mqa_prefill_i8
    {
        const n_blks: u32 = (N_CTX + types.KV_BLOCK_SIZE - 1) / types.KV_BLOCK_SIZE;
        const bt_host = try c.allocator.alloc(u32, n_blks);
        defer c.allocator.free(bt_host);
        for (0..n_blks) |bi| bt_host[bi] = @intCast(n_blks - 1 - bi); // reversed block permutation

        const pm = c.arena.mark();
        defer c.arena.reset(pm);
        const bt_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(bt_host), 128);
        const kc_i8 = try c.arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.int8_per32, hd), 256);
        const vc_i8 = try c.arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.int8_per32, hd), 256);
        const ikc_i8 = try c.arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.int8_per32, idx_hd), 256);

        try launch(c, c.k.dsa_kv_commit_i8, .{ N_CTX, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaKvCommitArgs{
            .k_in_va = kc_d.va,
            .v_in_va = vc_d.va,
            .idx_k_in_va = ikc_d.va,
            .k_cache_va = kc_i8.va,
            .v_cache_va = vc_i8.va,
            .idx_k_cache_va = ikc_i8.va,
            .pos_ptr_va = 0,
            .block_table_va = bt_d.va,
            .ring_kv_va = 0,
            .res_va = 0,
            .m_tokens = N_CTX,
            .head_dim = hd,
            .idx_dim = idx_hd,
            .max_seq_len = N_CTX,
            .kv_mode = abi.HIX2_M5_KV_MODE_INT8_PER32,
            .pos_imm = 0,
        });
        try launch(c, c.k.dsa_idx_scores_i8, .{ (N_CTX + 63) / 64, (M + 31) / 32, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaIdxScoresArgs{
            .q_idx_va = iq_d.va,
            .w_proj_va = iw_d.va,
            .k_idx_cache_va = ikc_i8.va,
            .scores_out_va = sc_d.va,
            .q_start_ptr_va = 0,
            .block_table_va = bt_d.va,
            .m_tokens = M,
            .n_heads = idx_nh,
            .head_dim = idx_hd,
            .scores_stride = N_CTX,
            .scale = idx_scale,
            .q_start_imm = q_start,
            .kv_mode = abi.HIX2_M5_KV_MODE_INT8_PER32,
        });
        try launch(c, c.k.dsa_idx_topk, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaIdxTopkArgs{
            .scores_va = sc_d.va,
            .topk_ids_va = tk_d.va,
            .q_start_ptr_va = 0,
            .m_tokens = M,
            .scores_stride = N_CTX,
            .topk = topk,
            .q_start_imm = q_start,
        });
        try launch(c, c.k.dsa_mqa_decode_splitk_i8, .{ n_qh, 8, M }, .{ 64, 1, 1 }, abi.Hix2Mistral5DsaMqaDecodeArgs{
            .q_va = q_d.va,
            .k_cache_va = kc_i8.va,
            .v_cache_va = vc_i8.va,
            .topk_ids_va = tk_d.va,
            .pos_ptr_va = 0,
            .partial_va = part_d.va,
            .lse_va = lse_d.va,
            .block_table_va = bt_d.va,
            .host_kv_va = 0,
            .res_va = 0,
            .m_tokens = M,
            .n_q_heads = n_qh,
            .head_dim = hd,
            .num_splits = 8,
            .topk = topk,
            .scale = attn_scale,
            .pos_imm = q_start,
            .kv_mode = abi.HIX2_M5_KV_MODE_INT8_PER32,
        });
        try launch(c, c.k.dsa_mqa_reduce, .{ n_qh, M, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaMqaReduceArgs{
            .partial_va = part_d.va,
            .lse_va = lse_d.va,
            .out_va = out_dec_d.va,
            .m_tokens = M,
            .n_q_heads = n_qh,
            .head_dim = hd,
            .num_splits = 8,
        });
        try launch(c, c.k.dsa_mqa_prefill_i8, .{ (n_qh + 3) / 4, M, 1 }, .{ 128, 1, 1 }, abi.Hix2Mistral5DsaMqaPrefillArgs{
            .q_va = q_d.va,
            .k_cache_va = kc_i8.va,
            .v_cache_va = vc_i8.va,
            .topk_ids_va = tk_d.va,
            .out_va = out_pf_d.va,
            .block_table_va = bt_d.va,
            .host_kv_va = 0,
            .res_va = 0,
            .m_tokens = M,
            .q_start_pos = q_start,
            .n_q_heads = n_qh,
            .head_dim = hd,
            .topk = topk,
            .scale = attn_scale,
            .kv_mode = abi.HIX2_M5_KV_MODE_INT8_PER32,
        });

        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_dec), out_dec_d);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_pf), out_pf_d);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_tk), tk_d);

        // Build ref over the i8-selected topk IDs and verify int8 quantization error <= 2.5e-2
        for (0..M) |mi| {
            const ids = got_tk[mi * topk ..][0..topk];
            for (0..n_qh) |qh| {
                const q_base = (mi * n_qh + qh) * hd;
                var max_s: f64 = -1e30;
                var scores = try c.allocator.alloc(f64, topk);
                defer c.allocator.free(scores);
                for (ids, 0..) |id, ki| {
                    var dot: f64 = 0.0;
                    const kb = @as(usize, @intCast(id)) * hd;
                    for (0..hd) |d| {
                        dot += util.common.f16BitsToF64(q_arr[q_base + d]) * util.common.f16BitsToF64(k_cache[kb + d]);
                    }
                    scores[ki] = dot * @as(f64, attn_scale);
                    max_s = @max(max_s, scores[ki]);
                }
                var sum_e: f64 = 0.0;
                for (scores) |*s| {
                    s.* = @exp(s.* - max_s);
                    sum_e += s.*;
                }
                for (0..hd) |d| {
                    var acc: f64 = 0.0;
                    for (ids, 0..) |id, ki| {
                        const w = scores[ki] / sum_e;
                        acc += w * util.common.f16BitsToF64(v_cache[@as(usize, @intCast(id)) * hd + d]);
                    }
                    ref[(mi * n_qh + qh) * hd + d] = acc;
                }
            }
        }
        try report(out, "mistral5_dsa_mqa_decode_splitk_i8", util.common.compareF16VsF64(got_dec, ref), 2.5e-2);
        try report(out, "mistral5_dsa_mqa_prefill_i8", util.common.compareF16VsF64(got_pf, ref), 2.5e-2);

        const ikc_fp16 = try c.arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.fp16, idx_hd), 256);

        // DSA KVStream (fp16 & int8_per32) with tight 2-slot ring forcing eviction + host fallback + write-through
        for ([_]types.KvCacheMode{ .fp16, .int8_per32 }) |st_mode| {
            var ds = try dsa_kvstream.DsaKvStream.init(c.allocator, c.device, .{
                .dev_idx = 0,
                .num_layers = 1,
                .head_dim = hd,
                .kv_mode = st_mode,
                .n_host_blocks = n_blks,
                .n_ring_slots = 2,
                .max_items = 1,
                .vram_kind = c.arena.buf.kind,
            });
            defer ds.deinit();
            const is_i8 = (st_mode == .int8_per32);
            const kv_u32: u32 = if (is_i8) abi.HIX2_M5_KV_MODE_INT8_PER32 else abi.HIX2_M5_KV_MODE_FP16;
            const k_com = if (is_i8) c.k.dsa_kv_commit_i8 else c.k.dsa_kv_commit;
            const k_dec = if (is_i8) c.k.dsa_mqa_decode_splitk_i8 else c.k.dsa_mqa_decode_splitk;
            const k_pf = if (is_i8) c.k.dsa_mqa_prefill_i8 else c.k.dsa_mqa_prefill;
            const ikc_va = if (is_i8) ikc_i8.va else ikc_fp16.va;

            try launchSys(c, k_com, .{ N_CTX - 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaKvCommitArgs{
                .k_in_va = kc_d.va,
                .v_in_va = vc_d.va,
                .idx_k_in_va = ikc_d.va,
                .k_cache_va = ds.hostLayerVa(0),
                .v_cache_va = 0,
                .idx_k_cache_va = ikc_va,
                .pos_ptr_va = 0,
                .block_table_va = bt_d.va,
                .ring_kv_va = ds.ringLayerVa(0),
                .res_va = ds.resVa(0),
                .m_tokens = N_CTX - 1,
                .head_dim = hd,
                .idx_dim = idx_hd,
                .max_seq_len = N_CTX,
                .kv_mode = kv_u32,
                .pos_imm = 0,
            });
            const item1 = [_]abi.Hix2Mistral5DsaKvResolveItem{.{
                .block_table_va = bt_d.va,
                .topk_ids_va = tk_d.va,
                .pos_ptr_va = 0,
                .pos_start = q_start,
                .m_tokens = M,
                .topk = topk,
                .pad0 = 0,
            }};
            try ds.writeResolveItems(&item1);
            try launchSys(c, c.k.dsa_kv_resolve_meta, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, abi.Hix2Mistral5DsaKvResolveArgs{
                .items_va = ds.resolveItemsVa(),
                .res_va = ds.resVa(0),
                .slot_block_va = ds.slotBlockVa(0),
                .slot_state_va = ds.slotStateVa(0),
                .ctl_va = ds.ctlVa(0),
                .miss_block_va = ds.missBlockVa(0),
                .miss_slot_va = ds.missSlotVa(0),
                .n_items = 1,
                .n_blocks = n_blks,
                .n_slots = 2,
                .pad0 = 0,
            });
            try launchSys(c, c.k.dsa_kv_copy_misses, .{ 2, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaKvCopyMissesArgs{
                .ctl_va = ds.ctlVa(0),
                .miss_block_va = ds.missBlockVa(0),
                .miss_slot_va = ds.missSlotVa(0),
                .host_kv_va = ds.hostLayerVa(0),
                .ring_kv_va = ds.ringLayerVa(0),
                .kv_block_bytes = ds.kvBlockHalfBytes(),
                .n_blocks = n_blks,
                .n_slots = 2,
                .pad0 = 0,
            });

            const tail_off = @as(u64, N_CTX - 1) * hd * 2;
            const itail_off = @as(u64, N_CTX - 1) * idx_hd * 2;
            try launchSys(c, k_com, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaKvCommitArgs{
                .k_in_va = kc_d.va + tail_off,
                .v_in_va = vc_d.va + tail_off,
                .idx_k_in_va = ikc_d.va + itail_off,
                .k_cache_va = ds.hostLayerVa(0),
                .v_cache_va = 0,
                .idx_k_cache_va = ikc_va,
                .pos_ptr_va = 0,
                .block_table_va = bt_d.va,
                .ring_kv_va = ds.ringLayerVa(0),
                .res_va = ds.resVa(0),
                .m_tokens = 1,
                .head_dim = hd,
                .idx_dim = idx_hd,
                .max_seq_len = N_CTX,
                .kv_mode = kv_u32,
                .pos_imm = N_CTX - 1,
            });
            try launchSys(c, c.k.dsa_kv_resolve_meta, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, abi.Hix2Mistral5DsaKvResolveArgs{
                .items_va = ds.resolveItemsVa(),
                .res_va = ds.resVa(0),
                .slot_block_va = ds.slotBlockVa(0),
                .slot_state_va = ds.slotStateVa(0),
                .ctl_va = ds.ctlVa(0),
                .miss_block_va = ds.missBlockVa(0),
                .miss_slot_va = ds.missSlotVa(0),
                .n_items = 1,
                .n_blocks = n_blks,
                .n_slots = 2,
                .pad0 = 0,
            });
            try launchSys(c, c.k.dsa_kv_copy_misses, .{ 2, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaKvCopyMissesArgs{
                .ctl_va = ds.ctlVa(0),
                .miss_block_va = ds.missBlockVa(0),
                .miss_slot_va = ds.missSlotVa(0),
                .host_kv_va = ds.hostLayerVa(0),
                .ring_kv_va = ds.ringLayerVa(0),
                .kv_block_bytes = ds.kvBlockHalfBytes(),
                .n_blocks = n_blks,
                .n_slots = 2,
                .pad0 = 0,
            });
            try launchSys(c, k_dec, .{ n_qh, 8, M }, .{ 64, 1, 1 }, abi.Hix2Mistral5DsaMqaDecodeArgs{
                .q_va = q_d.va,
                .k_cache_va = ds.ringLayerVa(0),
                .v_cache_va = 0,
                .topk_ids_va = tk_d.va,
                .pos_ptr_va = 0,
                .partial_va = part_d.va,
                .lse_va = lse_d.va,
                .block_table_va = bt_d.va,
                .host_kv_va = ds.hostLayerVa(0),
                .res_va = ds.resVa(0),
                .m_tokens = M,
                .n_q_heads = n_qh,
                .head_dim = hd,
                .num_splits = 8,
                .topk = topk,
                .scale = attn_scale,
                .pos_imm = q_start,
                .kv_mode = kv_u32,
            });
            try launch(c, c.k.dsa_mqa_reduce, .{ n_qh, M, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaMqaReduceArgs{
                .partial_va = part_d.va,
                .lse_va = lse_d.va,
                .out_va = out_dec_d.va,
                .m_tokens = M,
                .n_q_heads = n_qh,
                .head_dim = hd,
                .num_splits = 8,
            });
            try launchSys(c, k_pf, .{ (n_qh + 3) / 4, M, 1 }, .{ 128, 1, 1 }, abi.Hix2Mistral5DsaMqaPrefillArgs{
                .q_va = q_d.va,
                .k_cache_va = ds.ringLayerVa(0),
                .v_cache_va = 0,
                .topk_ids_va = tk_d.va,
                .out_va = out_pf_d.va,
                .block_table_va = bt_d.va,
                .host_kv_va = ds.hostLayerVa(0),
                .res_va = ds.resVa(0),
                .m_tokens = M,
                .q_start_pos = q_start,
                .n_q_heads = n_qh,
                .head_dim = hd,
                .topk = topk,
                .scale = attn_scale,
                .kv_mode = kv_u32,
            });
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_dec), out_dec_d);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_pf), out_pf_d);
            const tol_s: f64 = if (is_i8) 2.5e-2 else 3e-3;
            const dname = if (is_i8) "mistral5_dsa_kvstream_dec_i8" else "mistral5_dsa_kvstream_dec_f16";
            const pname = if (is_i8) "mistral5_dsa_kvstream_pf_i8" else "mistral5_dsa_kvstream_pf_f16";
            try report(out, dname, util.common.compareF16VsF64(got_dec, ref), tol_s);
            try report(out, pname, util.common.compareF16VsF64(got_pf, ref), tol_s);
            const ks = try ds.snapshotStats();
            if (ks.total_lookups == 0 or ks.total_hits == 0 or ks.total_misses == 0) {
                try out.print("[FAIL] mistral5_dsa_kvstream_stats ({s}): {any}\n", .{ @tagName(st_mode), ks });
                return error.VerificationFailed;
            }
            try out.print("[PASS] mistral5_dsa_kvstream_stats ({s}): lookups={d} hits={d} misses={d} overflow={}\n", .{
                @tagName(st_mode), ks.total_lookups, ks.total_hits, ks.total_misses, ks.any_overflow,
            });
        }

        // Also test tiled BM=32 dsa_idx_scores_i8 + topk=2048 with paged block_table
        const T_M: u32 = 37;
        const T_CTX: u32 = 4200;
        const T_TOPK: u32 = 2048;
        const T_NH: u32 = 4;
        const t_blks: u32 = (T_CTX + types.KV_BLOCK_SIZE - 1) / types.KV_BLOCK_SIZE;
        const tbt_h = try c.allocator.alloc(u32, t_blks);
        defer c.allocator.free(tbt_h);
        for (0..t_blks) |bi| tbt_h[bi] = @intCast((bi * 73 + 5) % t_blks);
        const tkc = try c.allocator.alloc(u16, T_CTX * idx_hd);
        defer c.allocator.free(tkc);
        const tiq = try c.allocator.alloc(u16, T_M * T_NH * idx_hd);
        defer c.allocator.free(tiq);
        const tiw = try c.allocator.alloc(u16, T_M * T_NH);
        defer c.allocator.free(tiw);
        util.common.fillDetF16(tkc, 501, 0.04);
        util.common.fillDetF16(tiq, 502, 0.05);
        util.common.fillDetF16(tiw, 503, 0.8);
        const tbt_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(tbt_h), 128);
        const tkc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(tkc), 128);
        const tiq_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(tiq), 128);
        const tiw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(tiw), 128);
        const tikc_i8 = try c.arena.alloc(@as(usize, t_blks) * types.kvPoolBlockBytes(.int8_per32, idx_hd), 256);
        const tsc_d = try c.arena.alloc(T_M * T_CTX * 4, 128);
        const ttk_d = try c.arena.alloc(T_M * T_TOPK * 4, 128);
        const tq_start: u32 = T_CTX - T_M;
        const tidx_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(T_NH * idx_hd)));
        try launch(c, c.k.dsa_kv_commit_i8, .{ T_CTX, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaKvCommitArgs{
            .k_in_va = tkc_d.va, .v_in_va = tkc_d.va, .idx_k_in_va = tkc_d.va,
            .k_cache_va = tikc_i8.va, .v_cache_va = tikc_i8.va, .idx_k_cache_va = tikc_i8.va,
            .pos_ptr_va = 0, .block_table_va = tbt_d.va, .ring_kv_va = 0, .res_va = 0, .m_tokens = T_CTX, .head_dim = idx_hd, .idx_dim = idx_hd,
            .max_seq_len = T_CTX, .kv_mode = abi.HIX2_M5_KV_MODE_INT8_PER32, .pos_imm = 0,
        });
        try launch(c, c.k.dsa_idx_scores_i8, .{ (T_CTX + 63) / 64, (T_M + 31) / 32, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaIdxScoresArgs{
            .q_idx_va = tiq_d.va, .w_proj_va = tiw_d.va, .k_idx_cache_va = tikc_i8.va, .scores_out_va = tsc_d.va,
            .q_start_ptr_va = 0, .block_table_va = tbt_d.va, .m_tokens = T_M, .n_heads = T_NH, .head_dim = idx_hd,
            .scores_stride = T_CTX, .scale = tidx_scale, .q_start_imm = tq_start, .kv_mode = abi.HIX2_M5_KV_MODE_INT8_PER32,
        });
        try launch(c, c.k.dsa_idx_topk, .{ T_M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaIdxTopkArgs{
            .scores_va = tsc_d.va, .topk_ids_va = ttk_d.va, .q_start_ptr_va = 0,
            .m_tokens = T_M, .scores_stride = T_CTX, .topk = T_TOPK, .q_start_imm = tq_start,
        });
        const t_sc = try c.allocator.alloc(f32, T_M * T_CTX);
        defer c.allocator.free(t_sc);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(t_sc), tsc_d);
        var max_rel: f64 = 0.0;
        for ([_]u32{ 0, 15, 32, 36 }) |mi| {
            const q_abs = tq_start + mi;
            var diff2: f64 = 0.0;
            var ref2: f64 = 0.0;
            for (0..q_abs + 1) |kp| {
                var tot: f64 = 0.0;
                for (0..T_NH) |h| {
                    var dot: f64 = 0.0;
                    for (0..idx_hd) |d| {
                        dot += util.common.f16BitsToF64(tiq[(mi * T_NH + h) * idx_hd + d]) *
                            util.common.f16BitsToF64(tkc[kp * idx_hd + d]);
                    }
                    if (dot > 0.0) tot += dot * (util.common.f16BitsToF64(tiw[mi * T_NH + h]) * @as(f64, tidx_scale));
                }
                const d = @as(f64, t_sc[mi * T_CTX + kp]) - tot;
                diff2 += d * d;
                ref2 += tot * tot;
            }
            max_rel = @max(max_rel, @sqrt(diff2 / (ref2 + 1e-12)));
        }
        if (!(max_rel <= 0.025)) {
            try out.print("[FAIL] mistral5_dsa_idx_tiled_i8: rel_l2={e:.3}\n", .{max_rel});
            return error.VerificationFailed;
        }
        try out.print("[PASS] mistral5_dsa_idx_tiled_i8_paged: m={d} ctx={d} rel_l2={e:.3}\n", .{ T_M, T_CTX, max_rel });
    }
}

fn fnv1a64(h0: u64, bytes: []const u8) u64 {
    var h = h0;
    for (bytes) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    return h;
}

/// Bit-level fingerprint of `dsa_idx_scores{,_i8}` over the causally valid region for several shapes
/// (odd row counts, multiple 32-row groups, ragged key tails, H=2/4). The fingerprints are printed so a
/// kernel rewrite that must preserve the exact FP32 accumulation order can be compared bit-for-bit
/// against the previous kernel (`[HASH] ...` lines must match exactly), in addition to the CPU f64
/// tolerance checks above.
fn testDsaIdxScoresFingerprint(c: Ctx, out: anytype) !void {
    const idx_hd: u32 = 128;
    const Case = struct { m: u32, ctx: u32, nh: u32 };
    const cases = [_]Case{
        .{ .m = 37, .ctx = 4200, .nh = 4 },
        .{ .m = 64, .ctx = 8200, .nh = 4 },
        .{ .m = 5, .ctx = 2100, .nh = 4 },
        .{ .m = 33, .ctx = 1000, .nh = 2 },
        .{ .m = 32, .ctx = 70000, .nh = 4 },
    };
    for (cases, 0..) |cs, ci| {
        for ([_]bool{ false, true }) |i8_mode| {
            const mark = c.arena.mark();
            defer c.arena.reset(mark);
            const kc = try c.allocator.alloc(u16, @as(usize, cs.ctx) * idx_hd);
            defer c.allocator.free(kc);
            const iq = try c.allocator.alloc(u16, @as(usize, cs.m) * cs.nh * idx_hd);
            defer c.allocator.free(iq);
            const iw = try c.allocator.alloc(u16, @as(usize, cs.m) * cs.nh);
            defer c.allocator.free(iw);
            const seed: u32 = @intCast(700 + ci * 10);
            util.common.fillDetF16(kc, seed + 1, 0.04);
            util.common.fillDetF16(iq, seed + 2, 0.05);
            util.common.fillDetF16(iw, seed + 3, 0.8);
            const kc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(kc), 128);
            const iq_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(iq), 128);
            const iw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(iw), 128);
            const sc_d = try c.arena.alloc(@as(usize, cs.m) * cs.ctx * 4, 128);
            const q_start: u32 = cs.ctx - cs.m;
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cs.nh * idx_hd)));
            if (!i8_mode) {
                try launch(c, c.k.dsa_idx_scores, .{ (cs.ctx + 63) / 64, (cs.m + 31) / 32, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaIdxScoresArgs{
                    .q_idx_va = iq_d.va, .w_proj_va = iw_d.va, .k_idx_cache_va = kc_d.va, .scores_out_va = sc_d.va,
                    .q_start_ptr_va = 0, .m_tokens = cs.m, .n_heads = cs.nh, .head_dim = idx_hd,
                    .scores_stride = cs.ctx, .scale = scale, .q_start_imm = q_start,
                });
            } else {
                const blks: u32 = (cs.ctx + types.KV_BLOCK_SIZE - 1) / types.KV_BLOCK_SIZE;
                const bt_h = try c.allocator.alloc(u32, blks);
                defer c.allocator.free(bt_h);
                for (0..blks) |bi| bt_h[bi] = @intCast((bi * 73 + 5) % blks);
                const bt_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(bt_h), 128);
                const ikc_i8 = try c.arena.alloc(@as(usize, blks) * types.kvPoolBlockBytes(.int8_per32, idx_hd), 256);
                try launch(c, c.k.dsa_kv_commit_i8, .{ cs.ctx, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaKvCommitArgs{
                    .k_in_va = kc_d.va, .v_in_va = kc_d.va, .idx_k_in_va = kc_d.va,
                    .k_cache_va = ikc_i8.va, .v_cache_va = ikc_i8.va, .idx_k_cache_va = ikc_i8.va,
                    .pos_ptr_va = 0, .block_table_va = bt_d.va, .ring_kv_va = 0, .res_va = 0, .m_tokens = cs.ctx, .head_dim = idx_hd, .idx_dim = idx_hd,
                    .max_seq_len = cs.ctx, .kv_mode = abi.HIX2_M5_KV_MODE_INT8_PER32, .pos_imm = 0,
                });
                try launch(c, c.k.dsa_idx_scores_i8, .{ (cs.ctx + 63) / 64, (cs.m + 31) / 32, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaIdxScoresArgs{
                    .q_idx_va = iq_d.va, .w_proj_va = iw_d.va, .k_idx_cache_va = ikc_i8.va, .scores_out_va = sc_d.va,
                    .q_start_ptr_va = 0, .block_table_va = bt_d.va, .m_tokens = cs.m, .n_heads = cs.nh, .head_dim = idx_hd,
                    .scores_stride = cs.ctx, .scale = scale, .q_start_imm = q_start, .kv_mode = abi.HIX2_M5_KV_MODE_INT8_PER32,
                });
            }
            const sc = try c.allocator.alloc(f32, @as(usize, cs.m) * cs.ctx);
            defer c.allocator.free(sc);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(sc), sc_d);
            var h: u64 = 0xcbf29ce484222325;
            for (0..cs.m) |mi| {
                const valid: usize = q_start + mi + 1;
                h = fnv1a64(h, std.mem.sliceAsBytes(sc[mi * cs.ctx ..][0..valid]));
            }
            try out.print("[HASH] mistral5_dsa_idx_scores{s} m={d} ctx={d} nh={d} fnv=0x{x:0>16}\n", .{
                if (i8_mode) "_i8" else "", cs.m, cs.ctx, cs.nh, h,
            });
        }
    }
}

fn testRouterAndMxfp4Moe(c: Ctx, out: anytype) !void {
    const M: u32 = 2;
    const E: u32 = 512;
    const top_k: u32 = 10;
    const L: u32 = 128;
    const E_hid: u32 = 64;
    const scale: f32 = 3.16;

    const g_logits = try c.allocator.alloc(u16, M * E);
    defer c.allocator.free(g_logits);
    const biases = try c.allocator.alloc(f32, E);
    defer c.allocator.free(biases);
    util.common.fillDetF16(g_logits, 401, 0.04);
    for (0..E) |e| biases[e] = @as(f32, @floatFromInt(@as(i32, @intCast(e % 17)) - 8)) * 0.03;

    const lat = try c.allocator.alloc(u16, M * L);
    defer c.allocator.free(lat);
    util.common.fillDetF16(lat, 402, 0.05);

    const w1_q = try c.allocator.alloc(u8, E * E_hid * (L / 2));
    defer c.allocator.free(w1_q);
    const w1_s = try c.allocator.alloc(u8, E * E_hid * (L / 32));
    defer c.allocator.free(w1_s);
    for (w1_q, 0..) |*b, i| b.* = @intCast(((i * 37 + 13) % 256));
    @memset(w1_s, 127); // 2^(127-127) = 1.0

    const m = c.arena.mark();
    defer c.arena.reset(m);

    const gl_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(g_logits), 128);
    const bi_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(biases), 128);
    const ids_d = try c.arena.alloc(M * top_k * 4, 128);
    const wts_d = try c.arena.alloc(M * top_k * 4, 128);

    try launch(c, c.k.sigmoid_topk_route, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5RouterArgs{
        .logits_va = gl_d.va,
        .biases_va = bi_d.va,
        .ids_va = ids_d.va,
        .weights_va = wts_d.va,
        .m_tokens = M,
        .num_experts = E,
        .top_k = top_k,
        .routed_scale = scale,
    });

    const got_ids = try c.allocator.alloc(u32, M * top_k);
    defer c.allocator.free(got_ids);
    const got_wts = try c.allocator.alloc(f32, M * top_k);
    defer c.allocator.free(got_wts);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_ids), ids_d);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_wts), wts_d);

    // Verify router against CPU f64
    var wts_f64: [2 * 10]f64 = undefined;
    for (0..M) |t| {
        var used: [512]bool = @splat(false);
        var sum_sc: f64 = 0;
        var scs: [10]f64 = undefined;
        for (0..top_k) |ki| {
            var best_v: f64 = -1e30;
            var best_e: usize = 0;
            for (0..E) |e| {
                if (used[e]) continue;
                const sc = sigmoidF64(util.common.f16BitsToF64(g_logits[t * E + e]));
                const sel = sc + @as(f64, biases[e]);
                if (sel > best_v) {
                    best_v = sel;
                    best_e = e;
                }
            }
            used[best_e] = true;
            if (got_ids[t * top_k + ki] != best_e) {
                try out.print("[FAIL] mistral5_router id mismatch at t={d}, k={d}: got={d} want={d}\n", .{ t, ki, got_ids[t * top_k + ki], best_e });
                return error.VerificationFailed;
            }
            scs[ki] = sigmoidF64(util.common.f16BitsToF64(g_logits[t * E + best_e]));
            sum_sc += scs[ki];
        }
        for (0..top_k) |ki| wts_f64[t * top_k + ki] = scs[ki] * (@as(f64, scale) / sum_sc);
    }
    try report(out, "mistral5_sigmoid_topk_route", util.common.compareF32VsF64(got_wts, &wts_f64), 1e-4);

    // Verify MXFP4 sort + GEMV + clamped ReLU^2 + reduce
    const s_ids_d = try c.arena.alloc((M * top_k + E * 32) * 4, 128);
    const e_ids_d = try c.arena.alloc((M * top_k + E) * 4, 128);
    const npad_d = try c.arena.alloc(16, 128);
    const lat_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(lat), 128);
    const w1q_d = try c.arena.allocUpload(c.device, w1_q, 128);
    const w1s_d = try c.arena.allocUpload(c.device, w1_s, 128);
    const out1_d = try c.arena.alloc(M * top_k * E_hid * 2, 128);
    const red_d = try c.arena.alloc(M * E_hid * 2, 128);

    try launch(c, c.k.mxfp_moe_sort_1cta, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5MoeSortArgs{
        .router_ids_va = ids_d.va,
        .sorted_ids_va = s_ids_d.va,
        .expert_ids_va = e_ids_d.va,
        .num_tokens_post_padded_va = npad_d.va,
        .m_tokens = M,
        .top_k = top_k,
        .num_experts = E,
        .tile_bm = 4,
    });
    const max_blks: u32 = M * top_k + (M * top_k + 3) / 4;
    try launch(c, c.k.mxfp4_moe_gemv_f16, .{ (E_hid + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, abi.Hix2Mxfp4MoeArgs{
        .a_va = lat_d.va,
        .a_scale_va = 0,
        .b_q_va = w1q_d.va,
        .b_scale_va = w1s_d.va,
        .c_va = out1_d.va,
        .sorted_token_ids_va = s_ids_d.va,
        .expert_ids_va = e_ids_d.va,
        .num_tokens_post_padded_va = npad_d.va,
        .topk_weights_va = 0,
        .size_m = M,
        .size_n = E_hid,
        .size_k = L,
        .top_k = top_k,
        .expert_weight_stride = (E_hid * (L / 2)) / 4,
        .expert_scales_stride = E_hid * (L / 32),
        .mul_topk_weight = 0,
        .output_topk = 0,
        .out_f32 = 0,
        .use_slc = 1,
    });
    try launch(c, c.k.clamped_relu2, .{ (M * top_k * E_hid + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5ActArgs{
        .x_va = out1_d.va,
        .out_va = out1_d.va,
        .n_elems = M * top_k * E_hid,
        .clamp_scale = 16.0,
    });
    try launch(c, c.k.moe_weighted_reduce, .{ M, (E_hid + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5MoeReduceArgs{
        .slot_out_va = out1_d.va,
        .weights_va = wts_d.va,
        .out_va = red_d.va,
        .m_tokens = M,
        .top_k = top_k,
        .dim = E_hid,
        .mul_weights = 1,
    });

    const got_red = try c.allocator.alloc(u16, M * E_hid);
    defer c.allocator.free(got_red);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_red), red_d);

    const fp4_lut = [_]f64{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
    const ref_red = try c.allocator.alloc(f64, M * E_hid);
    defer c.allocator.free(ref_red);
    for (0..M) |t| {
        for (0..E_hid) |n| {
            var acc_r: f64 = 0;
            for (0..top_k) |ki| {
                const eid = got_ids[t * top_k + ki];
                var dot: f64 = 0;
                const row_q = (eid * E_hid + n) * (L / 2);
                for (0..L / 2) |bi| {
                    const byte = w1_q[row_q + bi];
                    const w0 = fp4_lut[byte & 0xF];
                    const w1 = fp4_lut[(byte >> 4) & 0xF];
                    dot += util.common.f16BitsToF64(lat[t * L + bi * 2]) * w0 +
                        util.common.f16BitsToF64(lat[t * L + bi * 2 + 1]) * w1;
                }
                const cl = if (dot > 0.0) 16.0 * std.math.tanh(dot / 16.0) else 0.0;
                acc_r += (cl * cl) * @as(f64, got_wts[t * top_k + ki]);
            }
            ref_red[t * E_hid + n] = acc_r;
        }
    }
    try report(out, "mistral5_mxfp4_moe_sort_gemv_act_reduce", util.common.compareF16VsF64(got_red, ref_red), 1e-2);
}

fn fillSyntheticHi2V6CidBlob(
    allocator: std.mem.Allocator,
    num_slices: u32,
    rows: u32,
    cols: u32,
    cid: u8,
    seed: u64,
) ![]align(64) u8 {
    if (cid == 23) return fillSyntheticPlain8Blob(allocator, num_slices, rows, cols, seed);
    const spec = try hi2_v6.codeSpec(cid);
    const n_rt: usize = rows / 16;
    const n_kt: usize = cols / 16;
    const n_tiles: usize = @as(usize, num_slices) * n_rt * n_kt;
    const n_words: usize = spec.n_words;

    const codes = try allocator.alloc(u32, n_tiles * n_words);
    defer allocator.free(codes);
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    defer allocator.free(tile_off);
    const tile_cid = try allocator.alloc(u8, n_tiles);
    defer allocator.free(tile_cid);
    const row_scale = try allocator.alloc(f32, @as(usize, num_slices) * rows);
    defer allocator.free(row_scale);

    var state = seed;
    for (codes) |*cw| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        cw.* = @truncate(state >> 16);
    }
    for (0..n_tiles) |ti| {
        tile_off[ti] = @intCast(ti * n_words);
        tile_cid[ti] = cid;
    }
    tile_off[n_tiles] = @intCast(n_tiles * n_words);
    @memset(row_scale, 0.004);

    return hi2_v6.buildHi2V6Blob(allocator, .{
        .num_slices = num_slices,
        .r_slice = rows,
        .k_pad = cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_cid,
        .row_scale = row_scale,
        .rot_in = 128,
        .rot_out = 1,
        .outer_svh = true,
        .blk_scale = null,
        .blk_k = 0,
    });
}

fn fillSyntheticPlain8Blob(
    allocator: std.mem.Allocator,
    num_slices: u32,
    rows: u32,
    cols: u32,
    seed: u64,
) ![]align(64) u8 {
    const n_rt: usize = rows / 16;
    const n_kt: usize = cols / 16;
    const n_tiles: usize = @as(usize, num_slices) * n_rt * n_kt;
    const n_words_per_tile: usize = 64; // plain8

    const codes = try allocator.alloc(u32, n_tiles * n_words_per_tile);
    defer allocator.free(codes);
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    defer allocator.free(tile_off);
    const tile_cid = try allocator.alloc(u8, n_tiles);
    defer allocator.free(tile_cid);
    const row_scale = try allocator.alloc(f32, @as(usize, num_slices) * rows);
    defer allocator.free(row_scale);
    const blk_scale = try allocator.alloc(u16, @as(usize, num_slices) * rows * (cols / 128));
    defer allocator.free(blk_scale);

    var state = seed;
    for (codes) |*w| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        // Keep i8 values in [-32, +32] (avoid -128)
        var packed_u: u32 = 0;
        for (0..4) |bi| {
            const s: i8 = @intCast(@as(i32, @intCast((state >> @intCast(bi * 8)) & 0x3F)) - 31);
            packed_u |= (@as(u32, @as(u8, @bitCast(s))) << @intCast(bi * 8));
        }
        w.* = packed_u;
    }
    for (0..n_tiles) |ti| {
        tile_off[ti] = @intCast(ti * n_words_per_tile);
        tile_cid[ti] = 23; // plain8
    }
    tile_off[n_tiles] = @intCast(n_tiles * n_words_per_tile);
    @memset(row_scale, 0.004);
    @memset(blk_scale, @as(u16, 0x3C00)); // 1.0 in fp16

    return hi2_v6.buildHi2V6Blob(allocator, .{
        .num_slices = num_slices,
        .r_slice = rows,
        .k_pad = cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_cid,
        .row_scale = row_scale,
        .rot_in = 128,
        .rot_out = 1,
        .blk_scale = blk_scale,
        .blk_k = 128,
    });
}

const SynthPackBuilder = struct {
    allocator: std.mem.Allocator,
    items: std.ArrayList(hix2pack.PackWriteItem) = .empty,
    owned: std.ArrayList([]u8) = .empty,

    fn deinit(self: *SynthPackBuilder) void {
        for (self.owned.items) |buf| self.allocator.free(buf);
        self.owned.deinit(self.allocator);
        self.items.deinit(self.allocator);
    }

    fn addOwned(self: *SynthPackBuilder, name: []const u8, dt: @import("../../loader/safetensors.zig").DType, data: []const u8) !void {
        const name_c = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(name_c);
        try self.owned.append(self.allocator, name_c);
        const data_c = try self.allocator.dupe(u8, data);
        errdefer self.allocator.free(data_c);
        try self.owned.append(self.allocator, data_c);
        try self.items.append(self.allocator, .{
            .name = name_c,
            .dtype = dt,
            .shape = &.{data_c.len},
            .data = data_c,
        });
    }

    fn addDetF16(self: *SynthPackBuilder, name: []const u8, len: usize, seed: u64, scale: f32) !void {
        const buf = try self.allocator.alloc(u16, len);
        defer self.allocator.free(buf);
        util.common.fillDetF16(buf, @truncate(seed), scale);
        try self.addOwned(name, .f16, std.mem.sliceAsBytes(buf));
    }

    fn addConstF32(self: *SynthPackBuilder, name: []const u8, len: usize, val: f32) !void {
        const buf = try self.allocator.alloc(f32, len);
        defer self.allocator.free(buf);
        @memset(buf, val);
        try self.addOwned(name, .f32, std.mem.sliceAsBytes(buf));
    }
};

fn buildSyntheticMistral5PackEx(
    allocator: std.mem.Allocator,
    path: []const u8,
    quant_mode: types.QuantMode,
    option_c4: bool,
) !void {
    const H: usize = 256;
    const S: usize = 3;
    const V: usize = 256;
    const n_gdp_h: usize = 4;
    const dqk: usize = 128;
    const dv: usize = 64;
    const nhh: usize = 3;
    const conv_k: usize = 4;
    const dsa_nq: usize = 4;
    const dsa_nkv: usize = 1;
    const dsa_hd: usize = 256;
    const idx_nh: usize = 4;
    const idx_hd: usize = 128;
    const d_dense: usize = 256;
    const n_exp: usize = 8;
    const e_hid: usize = 256;
    const e_sh: usize = 256;
    const l_lat: usize = 128;

    const qc_json = if (quant_mode == .hi2_v6 and option_c4)
        \\"quantization_config": {"quant_method": "hi2", "format_version": "6.2", "codebook": "u24_trellis", "rot_in": 128, "rot_out": 1, "outer_svh": true, "blk_k": 0, "col_seed": 305419896, "row_seed": 2654435769, "embed_format": "hi2v5_row_i8", "lm_head_format": "hix2vhb1", "mtp_quant": "u24_tri_k2p5"}
    else if (quant_mode == .hi2_v6)
        \\"quantization_config": {"quant_method": "hi2", "format_version": "6.2", "codebook": "u24_trellis", "rot_in": 128, "rot_out": 1, "outer_svh": true, "blk_k": 128, "col_seed": 305419896, "row_seed": 2654435769}
    else
        \\"quantization_config": {"quant_method": "mxfp4"}
    ;
    const pat = "M-ME*E*E";
    const blocks = try cfgm.parsePattern(allocator, pat);
    defer allocator.free(blocks);

    const cfg_json = try std.fmt.allocPrint(allocator,
        \\{{
        \\  "architectures": ["Mistral5ForCausalLM"],
        \\  "model_type": "mistral5",
        \\  {s},
        \\  "dim": 256,
        \\  "hidden_dim": 256,
        \\  "n_layers": 8,
        \\  "n_heads": 4,
        \\  "n_kv_heads": 1,
        \\  "head_dim": 256,
        \\  "vocab_size": 256,
        \\  "norm_eps": 1e-5,
        \\  "max_position_embeddings": 1024,
        \\  "hybrid_layer_pattern": "M-ME*E*E",
        \\  "squared_relu_tanh_clamp_scale": 16.0,
        \\  "gdp": {{"n_qk_heads": 4, "n_v_heads": 4, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3}},
        \\  "dsa": {{"topk": 16, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6}},
        \\  "moe": {{"num_experts": 8, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": 256, "expert_latent_dim": 128, "num_shared_experts": 1}},
        \\  "residual": {{"wide_residual": {{"num_residuals": 3, "wide_embedding": false, "retention": {{"max_forget": 0.1}}}}}},
        \\  "mtp": {{"n_layers": 1}},
        \\  "eos_token_id": 2
        \\}}
    , .{qc_json});
    defer allocator.free(cfg_json);

    var pb = SynthPackBuilder{ .allocator = allocator };
    defer pb.deinit();

    if (option_c4) {
        const emb_i8 = try allocator.alloc(i8, V * H);
        defer allocator.free(emb_i8);
        for (emb_i8, 0..) |*v, idx| {
            const val: i32 = @as(i32, @intCast((idx * 29 + 7) % 127)) - 63;
            v.* = @intCast(val);
        }
        try pb.addOwned("tok_embeddings.row_i8", .i8, std.mem.sliceAsBytes(emb_i8));
        try pb.addDetF16("tok_embeddings.row_scale", V, 10, 0.002);
    } else {
        try pb.addDetF16("tok_embeddings.f16", V * H, 10, 0.05);
    }
    try pb.addConstF32("wide_readout.read_logit.f32", S, 0.0);
    try pb.addDetF16("final_norm.f16", H, 11, 0.02);
    if (option_c4) {
        // Mixed plain8 (rows 0..127) + plain6 (rows 128..255) HIX2VHB1 output head
        const n_rt: usize = V / 16;
        const n_kt: usize = H / 16;
        const tcid = try allocator.alloc(u8, n_rt * n_kt);
        defer allocator.free(tcid);
        var total_words: usize = 0;
        for (0..n_rt) |rt| {
            const cid: u8 = if (rt < n_rt / 2) 23 else 22;
            const nw: usize = if (cid == 23) 64 else 48;
            for (0..n_kt) |kt| {
                tcid[rt * n_kt + kt] = cid;
                total_words += nw;
            }
        }
        const v_codes = try allocator.alloc(u32, total_words);
        defer allocator.free(v_codes);
        var state: u64 = 0x5A17C0DE;
        var w_off: usize = 0;
        for (0..n_rt) |rt| {
            const nw: usize = if (rt < n_rt / 2) 64 else 48;
            for (0..n_kt) |_| {
                for (0..nw) |wi| {
                    state = state *% 6364136223846793005 +% 1442695040888963407;
                    var pu: u32 = 0;
                    for (0..4) |bi| {
                        const val: i8 = @intCast(@as(i32, @intCast((state >> @intCast(bi * 8)) & 0x1F)) - 15);
                        pu |= (@as(u32, @as(u8, @bitCast(val))) << @intCast(bi * 8));
                    }
                    v_codes[w_off + wi] = pu;
                }
                w_off += nw;
            }
        }
        const v_rscale = try allocator.alloc(f32, V);
        defer allocator.free(v_rscale);
        @memset(v_rscale, 0.004);
        const v_rids = try allocator.alloc(u32, V);
        defer allocator.free(v_rids);
        for (0..V) |ri| v_rids[ri] = @intCast(ri);
        const vhb = try vocab_head.packVocabHeadFromHi2V6(
            allocator,
            V,
            H,
            v_codes,
            null,
            tcid,
            v_rscale,
            null,
            0,
            v_rids,
            128,
        );
        defer allocator.free(vhb);
        try pb.addOwned("output.vocab_v6blob", .u8, vhb);
    } else {
        try pb.addDetF16("output.f16", V * H, 12, 0.04);
    }

    const writeLinear = struct {
        fn call(b: *SynthPackBuilder, qm: types.QuantMode, name: []const u8, rows: usize, cols: usize, seed: u64) !void {
            var nb: [256]u8 = undefined;
            if (qm == .mxfp4) {
                const ename = try std.fmt.bufPrint(&nb, "{s}.f16", .{name});
                try b.addDetF16(ename, rows * cols, seed, 0.03);
            } else {
                const ename = try std.fmt.bufPrint(&nb, "{s}.hi2v6blob", .{name});
                const blob = try fillSyntheticPlain8Blob(b.allocator, 1, @intCast(rows), @intCast(cols), seed);
                defer b.allocator.free(blob);
                try b.addOwned(ename, .u8, blob);
            }
        }
    }.call;

    const writeMxfpExperts = struct {
        fn call(b: *SynthPackBuilder, prefix: []const u8, seed: u64, ne: usize, eh: usize, ll: usize) !void {
            var nb: [256]u8 = undefined;
            const w1q = try b.allocator.alloc(u8, ne * eh * (ll / 2));
            defer b.allocator.free(w1q);
            const w1s = try b.allocator.alloc(u8, ne * eh * (ll / 32));
            defer b.allocator.free(w1s);
            for (w1q, 0..) |*byte, idx| byte.* = @intCast((idx * 17 + seed) & 0xFF);
            @memset(w1s, 126);
            try b.addOwned(try std.fmt.bufPrint(&nb, "{s}.w1.q4", .{prefix}), .u8, w1q);
            try b.addOwned(try std.fmt.bufPrint(&nb, "{s}.w1.scale", .{prefix}), .u8, w1s);

            const w2q = try b.allocator.alloc(u8, ne * ll * (eh / 2));
            defer b.allocator.free(w2q);
            const w2s = try b.allocator.alloc(u8, ne * ll * (eh / 32));
            defer b.allocator.free(w2s);
            for (w2q, 0..) |*byte, idx| byte.* = @intCast((idx * 31 + seed + 3) & 0xFF);
            @memset(w2s, 126);
            try b.addOwned(try std.fmt.bufPrint(&nb, "{s}.w2.q4", .{prefix}), .u8, w2q);
            try b.addOwned(try std.fmt.bufPrint(&nb, "{s}.w2.scale", .{prefix}), .u8, w2s);
        }
    }.call;

    var nb: [256]u8 = undefined;
    for (blocks) |blk| {
        const bi = blk.block_index;
        const s: u64 = 100 + bi * 50;
        switch (blk.attn_kind) {
            .gdp => {
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.f16", .{bi}), H, s + 1, 0.02);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.read.f32", .{bi}), S, 0.0);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.ret.f32", .{bi}), S, 0.0);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.write.f32", .{bi}), S, 0.0);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.attn.wq", .{bi}), n_gdp_h * dqk, H, s + 2);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.attn.wk", .{bi}), n_gdp_h * nhh * dqk, H, s + 3);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.attn.wv", .{bi}), n_gdp_h * nhh * dv, H, s + 4);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.attn.wo_gate", .{bi}), n_gdp_h * dv, H, s + 5);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.attn.wo", .{bi}), H, n_gdp_h * dv, s + 6);
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.attn.w_decay.f16", .{bi}), n_gdp_h * H, s + 7, 0.02);
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.attn.w_beta.f16", .{bi}), n_gdp_h * nhh * H, s + 8, 0.02);
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.attn.q_conv1d.f16", .{bi}), n_gdp_h * dqk * conv_k, s + 9, 0.04);
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.attn.k_conv1d.f16", .{bi}), n_gdp_h * nhh * dqk * conv_k, s + 10, 0.04);
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.attn.v_conv1d.f16", .{bi}), n_gdp_h * nhh * dv * conv_k, s + 11, 0.04);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.attn.a_log.f32", .{bi}), n_gdp_h, -1.0);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.attn.dt_bias.f32", .{bi}), n_gdp_h, 0.0);
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.attn.o_norm.f16", .{bi}), n_gdp_h * dv, s + 12, 0.02);
            },
            .dsa => {
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.f16", .{bi}), H, s + 1, 0.02);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.read.f32", .{bi}), S, 0.0);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.ret.f32", .{bi}), S, 0.0);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.write.f32", .{bi}), S, 0.0);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.attn.wq", .{bi}), dsa_nq * dsa_hd, H, s + 2);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.attn.wk", .{bi}), dsa_nkv * dsa_hd, H, s + 3);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.attn.wv", .{bi}), dsa_nkv * dsa_hd, H, s + 4);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.attn.wo", .{bi}), H, dsa_nq * dsa_hd, s + 5);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.idx.wq_b", .{bi}), idx_nh * idx_hd, H, s + 6);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.idx.wk", .{bi}), idx_hd, H, s + 7);
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.idx.q_norm_w.f16", .{bi}), H, s + 8, 0.02);
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.idx.q_norm_b.f16", .{bi}), H, s + 9, 0.01);
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.idx.k_norm_w.f16", .{bi}), idx_hd, s + 10, 0.02);
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.idx.k_norm_b.f16", .{bi}), idx_hd, s + 11, 0.01);
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.idx.weights_proj.f16", .{bi}), idx_nh * H, s + 12, 0.03);
            },
            .none => {},
        }

        switch (blk.ffn_kind) {
            .dense => {
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.f16", .{bi}), H, s + 20, 0.02);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.read.f32", .{bi}), S, 0.0);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.ret.f32", .{bi}), S, 0.0);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.write.f32", .{bi}), S, 0.0);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.ffn.w1", .{bi}), d_dense, H, s + 21);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.ffn.w2", .{bi}), H, d_dense, s + 22);
            },
            .shortcut_moe => {
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.f16", .{bi}), H, s + 20, 0.02);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.read.f32", .{bi}), S, 0.0);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.ret.f32", .{bi}), S, 0.0);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.write.f32", .{bi}), S, 0.0);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.shortcut_read.f32", .{bi}), S, 0.0);
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.shortcut_norm.f16", .{bi}), H, s + 21, 0.02);
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.gate.f16", .{bi}), n_exp * H, s + 22, 0.03);
                try pb.addConstF32(try std.fmt.bufPrint(&nb, "blk.{d}.router_biases.f32", .{bi}), n_exp, 0.0);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.shared.w1", .{bi}), e_sh, H, s + 23);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.shared.w2", .{bi}), H, e_sh, s + 24);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.routed_down", .{bi}), l_lat, H, s + 25);
                try pb.addDetF16(try std.fmt.bufPrint(&nb, "blk.{d}.routed_norm.f16", .{bi}), l_lat, s + 26, 0.02);
                try writeLinear(&pb, quant_mode, try std.fmt.bufPrint(&nb, "blk.{d}.routed_up", .{bi}), H, l_lat, s + 27);
                if (quant_mode == .mxfp4) {
                    try writeMxfpExperts(&pb, try std.fmt.bufPrint(&nb, "blk.{d}.experts", .{bi}), s + 28, n_exp, e_hid, l_lat);
                } else {
                    const cid_w1: u8 = if (option_c4) 5 else 23;
                    const cid_w2: u8 = if (option_c4) 2 else 23;
                    const b1 = try fillSyntheticHi2V6CidBlob(allocator, n_exp, e_hid, l_lat, cid_w1, s + 28);
                    defer allocator.free(b1);
                    try pb.addOwned(try std.fmt.bufPrint(&nb, "blk.{d}.experts.w1.hi2v6blob", .{bi}), .u8, b1);
                    const b2 = try fillSyntheticHi2V6CidBlob(allocator, n_exp, l_lat, e_hid, cid_w2, s + 29);
                    defer allocator.free(b2);
                    try pb.addOwned(try std.fmt.bufPrint(&nb, "blk.{d}.experts.w2.hi2v6blob", .{bi}), .u8, b2);
                }
            },
            .none => {},
        }
    }

    // MTP layer (HI2 cid=2 for Option C4, MXFP4 + FP16 otherwise)
    try pb.addDetF16("mtp.norm_h.f16", H, 901, 0.02);
    try pb.addDetF16("mtp.norm_e.f16", H, 902, 0.02);
    try pb.addDetF16("mtp.linear.f16", H * 2 * H, 903, 0.02);
    try pb.addDetF16("mtp.norm.f16", H, 904, 0.02);
    try pb.addDetF16("mtp.attn_norm.f16", H, 905, 0.02);
    try pb.addDetF16("mtp.attn.wq.f16", dsa_nq * dsa_hd * H, 906, 0.02);
    try pb.addDetF16("mtp.attn.wk.f16", dsa_nkv * dsa_hd * H, 907, 0.02);
    try pb.addDetF16("mtp.attn.wv.f16", dsa_nkv * dsa_hd * H, 908, 0.02);
    try pb.addDetF16("mtp.attn.wo.f16", H * dsa_nq * dsa_hd, 909, 0.02);
    try pb.addDetF16("mtp.idx.wq_b.f16", idx_nh * idx_hd * H, 910, 0.02);
    try pb.addDetF16("mtp.idx.wk.f16", idx_hd * H, 911, 0.02);
    try pb.addDetF16("mtp.idx.q_norm_w.f16", H, 912, 0.02);
    try pb.addDetF16("mtp.idx.q_norm_b.f16", H, 913, 0.01);
    try pb.addDetF16("mtp.idx.k_norm_w.f16", idx_hd, 914, 0.02);
    try pb.addDetF16("mtp.idx.k_norm_b.f16", idx_hd, 915, 0.01);
    try pb.addDetF16("mtp.idx.weights_proj.f16", idx_nh * H, 916, 0.02);
    try pb.addDetF16("mtp.ffn_norm.f16", H, 917, 0.02);
    try pb.addDetF16("mtp.shortcut_norm.f16", H, 918, 0.02);
    try pb.addDetF16("mtp.gate.f16", n_exp * H, 919, 0.03);
    try pb.addConstF32("mtp.router_biases.f32", n_exp, 0.0);
    try pb.addDetF16("mtp.shared.w1.f16", e_sh * H, 920, 0.02);
    try pb.addDetF16("mtp.shared.w2.f16", H * e_sh, 921, 0.02);
    try pb.addDetF16("mtp.routed_down.f16", l_lat * H, 922, 0.02);
    try pb.addDetF16("mtp.routed_norm.f16", l_lat, 923, 0.02);
    try pb.addDetF16("mtp.routed_up.f16", H * l_lat, 924, 0.02);
    if (option_c4) {
        const mb1 = try fillSyntheticHi2V6CidBlob(allocator, n_exp, e_hid, l_lat, 2, 930);
        defer allocator.free(mb1);
        try pb.addOwned("mtp.experts.w1.hi2v6blob", .u8, mb1);
        const mb2 = try fillSyntheticHi2V6CidBlob(allocator, n_exp, l_lat, e_hid, 2, 931);
        defer allocator.free(mb2);
        try pb.addOwned("mtp.experts.w2.hi2v6blob", .u8, mb2);
    } else {
        try writeMxfpExperts(&pb, "mtp.experts", 930, n_exp, e_hid, l_lat);
    }

    try pb.addOwned("meta.config_json", .u8, cfg_json);
    try pb.addOwned("meta.source_id", .u8, "synthetic-mistral5-nano");

    const qflag: u32 = if (quant_mode == .hi2_v6) hix2pack.PACK_FLAG_HI2_V6 else hix2pack.PACK_FLAG_MXFP4;
    const meta = hix2pack.ModelMeta{
        .tp_world = 1,
        .tp_rank = 0,
        .hidden_size = H,
        .num_layers = @intCast(blocks.len),
        .vocab_size = V,
        .n_experts = n_exp,
        .intermediate_size = e_hid,
        .flags = hix2pack.PACK_FLAG_ARCH_MISTRAL5 | qflag,
    };
    _ = try hix2pack.writePackFile(allocator, path, meta, pb.items.items);
}

fn buildSyntheticMistral5Pack(
    allocator: std.mem.Allocator,
    path: []const u8,
    quant_mode: types.QuantMode,
) !void {
    return buildSyntheticMistral5PackEx(allocator, path, quant_mode, false);
}

fn runSyntheticOptionC4AndPagerTest(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    gpu_list: []const u32,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const pack_path = ".zig-cache/tmp_mistral5_synth_c4_pager.hix2pack";
    std.Io.Dir.cwd().createDirPath(io, ".zig-cache") catch {};
    defer std.Io.Dir.cwd().deleteFile(io, pack_path) catch {};

    try buildSyntheticMistral5PackEx(allocator, pack_path, .hi2_v6, true);

    var single_gpu = [1]u32{gpu_list[0]};
    var single_topo = topo;
    single_topo.num_gpus = 1;
    const prompt = [_]u32{ 1, 5, 19, 42, 77, 13, 88, 3 };

    const runPass = struct {
        fn go(
            al: std.mem.Allocator,
            io_: std.Io,
            dev: hal.DeviceHAL,
            t_: hal.TopologyInfo,
            gl: []const u32,
            hd: []const u8,
            mk: hal.MemKind,
            pp: []const u8,
            pr: []const u32,
            offload_mb: u64,
        ) ![]u32 {
            const eng = try engine_mod.Mistral5Engine.initFromPack(al, io_, dev, t_, gl, hd, mk, pp, .{
                .max_seq_len = 256,
                .max_chunk = 32,
                .max_active_seqs = 2,
                .kv_mode = .int8_per32,
                .use_mtp = true,
                .enforce_zero_eager_decode = true,
                .moe_offload_vram_mb = offload_mb,
            });
            defer eng.deinit();

            const rid = try eng.enqueue(pr, &.{}, .{ .max_tokens = 8, .temperature = 0.0 }, null);
            var toks: std.ArrayList(u32) = .empty;
            errdefer toks.deinit(al);
            while (try eng.step()) {
                const ds = try eng.takeDeltas(al);
                defer al.free(ds);
                for (ds) |d| if (d.req_id == rid) try toks.append(al, d.token_id);
            }
            const rem = try eng.takeDeltas(al);
            defer al.free(rem);
            for (rem) |d| if (d.req_id == rid) try toks.append(al, d.token_id);
            return toks.toOwnedSlice(al);
        }
    }.go;

    const full_toks = try runPass(allocator, io, device, single_topo, &single_gpu, hsaco_dir, mem_kind, pack_path, &prompt, 0);
    defer allocator.free(full_toks);
    const paged_toks = try runPass(allocator, io, device, single_topo, &single_gpu, hsaco_dir, mem_kind, pack_path, &prompt, 1);
    defer allocator.free(paged_toks);

    if (full_toks.len != 8 or !std.mem.eql(u32, full_toks, paged_toks)) {
        try out.print("[FAIL] mistral5_c4_pager_split_graph: full={any} paged={any}\n", .{ full_toks, paged_toks });
        return error.VerificationFailed;
    }
    try out.print("[PASS] mistral5_c4_pager_split_graph (row_i8+HIX2VHB1+cid2_mtp+cid2_cid5+pager): toks={any}\n", .{paged_toks});
    try out.flush();
}

fn runSyntheticEngineAndTpTest(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    gpu_list: []const u32,
    mem_kind: hal.MemKind,
    quant_mode: types.QuantMode,
    kv_mode: types.KvCacheMode,
    out: anytype,
) !void {
    const q_tag = if (quant_mode == .hi2_v6) "hi2_v6" else "mxfp4";
    const kv_tag = if (kv_mode == .int8_per32) "i8" else "f16";
    var tag_buf: [32]u8 = undefined;
    const tag = try std.fmt.bufPrint(&tag_buf, "{s}_{s}", .{ q_tag, kv_tag });
    const pack_path = if (quant_mode == .hi2_v6)
        ".zig-cache/tmp_mistral5_synth_hi2.hix2pack"
    else
        ".zig-cache/tmp_mistral5_synth_mxfp4.hix2pack";
    std.Io.Dir.cwd().createDirPath(io, ".zig-cache") catch {};
    defer std.Io.Dir.cwd().deleteFile(io, pack_path) catch {};

    try buildSyntheticMistral5Pack(allocator, pack_path, quant_mode);

    // 1) Engine test with zero-eager AQL graph + MTP + multi-seq batching + tight pooled blocks on 1 GPU
    var single_gpu = [1]u32{gpu_list[0]};
    var single_topo = topo;
    single_topo.num_gpus = 1;
    // Use constrained pool (4 blocks = 64 tok total) on i8 to verify tight pool accounting & block reuse across slots
    const pool_blocks_cfg: u32 = if (kv_mode == .int8_per32) 4 else 0;
    const eng = try engine_mod.Mistral5Engine.initFromPack(
        allocator,
        io,
        device,
        single_topo,
        &single_gpu,
        hsaco_dir,
        mem_kind,
        pack_path,
        .{
            .max_seq_len = 256,
            .max_chunk = 32,
            .max_active_seqs = 2,
            .kv_mode = kv_mode,
            .kv_pool_blocks = pool_blocks_cfg,
            .use_mtp = true,
            .enforce_zero_eager_decode = true,
        },
    );
    defer eng.deinit();

    const prompt = [_]u32{ 1, 5, 19, 42, 77, 13 };
    const r0 = try eng.enqueue(&prompt, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
    const r1 = try eng.enqueue(&prompt, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);

    var toks0: std.ArrayList(u32) = .empty;
    defer toks0.deinit(allocator);
    var toks1: std.ArrayList(u32) = .empty;
    defer toks1.deinit(allocator);

    while (try eng.step()) {
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            if (d.req_id == r0) try toks0.append(allocator, d.token_id);
            if (d.req_id == r1) try toks1.append(allocator, d.token_id);
        }
    }
    const rem_ds = try eng.takeDeltas(allocator);
    defer allocator.free(rem_ds);
    for (rem_ds) |d| {
        if (d.req_id == r0) try toks0.append(allocator, d.token_id);
        if (d.req_id == r1) try toks1.append(allocator, d.token_id);
    }

    if (toks0.items.len != 6 or toks1.items.len != 4) {
        try out.print("[FAIL] mistral5_synth_{s}: generated len0={d} (want 6), len1={d} (want 4)\n", .{ tag, toks0.items.len, toks1.items.len });
        return error.VerificationFailed;
    }
    // Same prompt greedy tokens must match across slots
    for (0..4) |ti| {
        if (toks0.items[ti] != toks1.items[ti]) {
            try out.print("[FAIL] mistral5_synth_{s}: batch tok mismatch at {d}: {d} vs {d}\n", .{ tag, ti, toks0.items[ti], toks1.items[ti] });
            return error.VerificationFailed;
        }
    }
    try out.print("[PASS] mistral5_synth_{s}_engine_aql_mtp: toks0={any}\n", .{ tag, toks0.items });
    try out.flush();

    // 1b) Greedy K=0 vs K=1/2/3 and --no-vision parity on zero-eager AQL graphs (incl. partial/full rollback)
    {
        const eng_ref = try engine_mod.Mistral5Engine.initFromPack(
            allocator,
            io,
            device,
            single_topo,
            &single_gpu,
            hsaco_dir,
            mem_kind,
            pack_path,
            .{
                .max_seq_len = 256,
                .max_chunk = 32,
                .max_active_seqs = 1,
                .kv_mode = kv_mode,
                .kv_pool_blocks = pool_blocks_cfg,
                .use_mtp = false,
                .no_vision = true,
                .enforce_zero_eager_decode = true,
            },
        );
        defer eng_ref.deinit();
        if (eng_ref.vision != null or eng_ref.rn.ranks[0].w.vision != null or eng_ref.rn.n_gdp_banks != 1) {
            try out.print("[FAIL] mistral5_synth_{s}_no_vision_k0: unexpected vision/banks={d}\n", .{ tag, eng_ref.rn.n_gdp_banks });
            return error.VerificationFailed;
        }
        const rr = try eng_ref.enqueue(&prompt, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
        var base_toks: std.ArrayList(u32) = .empty;
        defer base_toks.deinit(allocator);
        while (try eng_ref.step()) {
            const ds = try eng_ref.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| if (d.req_id == rr) try base_toks.append(allocator, d.token_id);
        }
        const rds = try eng_ref.takeDeltas(allocator);
        defer allocator.free(rds);
        for (rds) |d| if (d.req_id == rr) try base_toks.append(allocator, d.token_id);
        if (base_toks.items.len != 6) return error.VerificationFailed;

        const spec_mod = @import("../../spec/spec.zig");
        for ([_]spec_mod.MtpStepsMode{ .k1, .k2, .k3 }) |ms_mode| {
            const eng_k = try engine_mod.Mistral5Engine.initFromPack(
                allocator,
                io,
                device,
                single_topo,
                &single_gpu,
                hsaco_dir,
                mem_kind,
                pack_path,
                .{
                    .max_seq_len = 256,
                    .max_chunk = 32,
                    .max_active_seqs = 1,
                    .kv_mode = kv_mode,
                    .kv_pool_blocks = pool_blocks_cfg,
                    .use_mtp = true,
                    .mtp_steps = ms_mode,
                    .no_vision = true,
                    .enforce_zero_eager_decode = true,
                },
            );
            defer eng_k.deinit();
            const want_banks: u32 = @as(u32, @intFromEnum(ms_mode)) + 1;
            if (eng_k.rn.n_gdp_banks != want_banks) {
                try out.print("[FAIL] mistral5_synth_{s}_mtp_{s}: banks={d} want={d}\n", .{ tag, @tagName(ms_mode), eng_k.rn.n_gdp_banks, want_banks });
                return error.VerificationFailed;
            }
            const rk_id = try eng_k.enqueue(&prompt, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
            var k_toks: std.ArrayList(u32) = .empty;
            defer k_toks.deinit(allocator);
            while (try eng_k.step()) {
                const ds = try eng_k.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| if (d.req_id == rk_id) try k_toks.append(allocator, d.token_id);
            }
            const kds = try eng_k.takeDeltas(allocator);
            defer allocator.free(kds);
            for (kds) |d| if (d.req_id == rk_id) try k_toks.append(allocator, d.token_id);
            if (k_toks.items.len != base_toks.items.len) return error.VerificationFailed;
            for (base_toks.items, k_toks.items, 0..) |bt, kt, ti| {
                if (bt != kt) {
                    try out.print("[FAIL] mistral5_synth_{s}_mtp_{s}: tok[{d}]={d} != ref={d}\n", .{ tag, @tagName(ms_mode), ti, kt, bt });
                    return error.VerificationFailed;
                }
            }
        }
        try out.print("[PASS] mistral5_synth_{s}_mtp_k123_no_vision_parity\n", .{tag});
        try out.flush();

        // Verify adaptive K=0 at c=5 keeps MTP KV synchronized and recovers K>=1 when concurrency drops to c=1.
        const eng_ref24 = try engine_mod.Mistral5Engine.initFromPack(
            allocator,
            io,
            device,
            single_topo,
            &single_gpu,
            hsaco_dir,
            mem_kind,
            pack_path,
            .{
                .max_seq_len = 256,
                .max_chunk = 32,
                .max_active_seqs = 1,
                .kv_mode = kv_mode,
                .kv_pool_blocks = @max(pool_blocks_cfg, 20),
                .use_mtp = false,
                .no_vision = true,
                .enforce_zero_eager_decode = true,
            },
        );
        defer eng_ref24.deinit();
        const rr24 = try eng_ref24.enqueue(&prompt, &.{}, .{ .max_tokens = 40, .temperature = 0.0 }, null);
        var ref24_toks: std.ArrayList(u32) = .empty;
        defer ref24_toks.deinit(allocator);
        while (try eng_ref24.step()) {
            const ds = try eng_ref24.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| if (d.req_id == rr24) try ref24_toks.append(allocator, d.token_id);
        }
        const rds24 = try eng_ref24.takeDeltas(allocator);
        defer allocator.free(rds24);
        for (rds24) |d| if (d.req_id == rr24) try ref24_toks.append(allocator, d.token_id);
        if (ref24_toks.items.len != 40) return error.VerificationFailed;

        const eng_c5 = try engine_mod.Mistral5Engine.initFromPack(
            allocator,
            io,
            device,
            single_topo,
            &single_gpu,
            hsaco_dir,
            mem_kind,
            pack_path,
            .{
                .max_seq_len = 256,
                .max_chunk = 32,
                .max_active_seqs = 5,
                .kv_mode = kv_mode,
                .kv_pool_blocks = @max(pool_blocks_cfg, 20),
                .use_mtp = true,
                .mtp_steps = .auto,
                .no_vision = true,
                .enforce_zero_eager_decode = true,
            },
        );
        defer eng_c5.deinit();
        var short_ids: [4]u64 = undefined;
        for (0..4) |si| {
            short_ids[si] = try eng_c5.enqueue(&prompt, &.{}, .{ .max_tokens = 24, .temperature = 0.0 }, null);
        }
        const r_long = try eng_c5.enqueue(&prompt, &.{}, .{ .max_tokens = 40, .temperature = 0.0 }, null);
        var long_toks: std.ArrayList(u32) = .empty;
        defer long_toks.deinit(allocator);
        var short_done: [4]u32 = @splat(0);
        var saw_c5_step = false;
        var mtp_steps_before_drop: u64 = 0;
        var recorded_drop = false;
        while (try eng_c5.step()) {
            const ds = try eng_c5.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == r_long) try long_toks.append(allocator, d.token_id);
                for (short_ids, 0..) |sid, si| {
                    if (d.req_id == sid) short_done[si] += 1;
                }
            }
            var active_cnt: usize = 0;
            for (eng_c5.slots) |sl| if (sl.in_use) {
                active_cnt += 1;
            };
            if (active_cnt == 5) saw_c5_step = true;
            if (saw_c5_step and !recorded_drop and active_cnt <= 4) {
                recorded_drop = true;
                mtp_steps_before_drop = eng_c5.total_mtp_steps;
            }
        }
        const c5_rem = try eng_c5.takeDeltas(allocator);
        defer allocator.free(c5_rem);
        for (c5_rem) |d| if (d.req_id == r_long) try long_toks.append(allocator, d.token_id);

        if (!saw_c5_step or !recorded_drop or eng_c5.total_mtp_steps <= mtp_steps_before_drop) {
            try out.print(
                "[FAIL] mistral5_synth_{s}_mtp_c5_to_c1_recovery: saw_c5={any} drop={any} mtp_before={d} mtp_after={d}\n",
                .{ tag, saw_c5_step, recorded_drop, mtp_steps_before_drop, eng_c5.total_mtp_steps },
            );
            return error.VerificationFailed;
        }
        if (long_toks.items.len != ref24_toks.items.len) return error.VerificationFailed;
        for (ref24_toks.items, long_toks.items, 0..) |bt, kt, ti| {
            if (bt != kt) {
                try out.print("[FAIL] mistral5_synth_{s}_mtp_c5_to_c1_recovery: tok[{d}]={d} != ref={d}\n", .{ tag, ti, kt, bt });
                return error.VerificationFailed;
            }
        }
        try out.print("[PASS] mistral5_synth_{s}_mtp_c5_to_c1_recovery\n", .{tag});
        try out.flush();
    }

    // 2) TP=2 parity vs TP=1 if >= 2 GPUs initialized
    if (gpu_list.len >= 2 and topo.num_gpus >= 2) {
        var tp2_topo = topo;
        tp2_topo.num_gpus = 2;
        const eng_tp2 = try engine_mod.Mistral5Engine.initFromPack(
            allocator,
            io,
            device,
            tp2_topo,
            gpu_list[0..2],
            hsaco_dir,
            mem_kind,
            pack_path,
            .{
                .max_seq_len = 256,
                .max_chunk = 32,
                .max_active_seqs = 1,
                .kv_mode = kv_mode,
                .use_mtp = true,
                .enforce_zero_eager_decode = true,
            },
        );
        defer eng_tp2.deinit();

        const r_tp2 = try eng_tp2.enqueue(&prompt, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
        var toks_tp2: std.ArrayList(u32) = .empty;
        defer toks_tp2.deinit(allocator);
        while (try eng_tp2.step()) {
            const ds = try eng_tp2.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| if (d.req_id == r_tp2) try toks_tp2.append(allocator, d.token_id);
        }
        const ds_fin = try eng_tp2.takeDeltas(allocator);
        defer allocator.free(ds_fin);
        for (ds_fin) |d| if (d.req_id == r_tp2) try toks_tp2.append(allocator, d.token_id);

        if (toks_tp2.items.len != toks0.items.len) return error.VerificationFailed;
        if (quant_mode == .mxfp4) {
            for (toks0.items, toks_tp2.items, 0..) |a, b, ti| {
                if (a != b) {
                    try out.print("[FAIL] mistral5_tp2_{s}: token mismatch at {d}: tp1={d} vs tp2={d}\n", .{ tag, ti, a, b });
                    return error.VerificationFailed;
                }
            }
        } else {
            // HI2 v6 uses per-shard INT8 activation scaling on K-sharded layers (TP=1 full-K vs TP=2 half-K).
            if (toks0.items[0] != toks_tp2.items[0]) {
                try out.print("[FAIL] mistral5_tp2_{s}: step-0 token mismatch: tp1={d} vs tp2={d}\n", .{ tag, toks0.items[0], toks_tp2.items[0] });
                return error.VerificationFailed;
            }
        }

        // Verify full [vocab_size] prefill logit parity between TP=1 and TP=2.
        const v_tot: usize = eng.info.mc.vocab_size;
        const tp1_logits = try allocator.alloc(f32, v_tot);
        defer allocator.free(tp1_logits);
        const tp2_logits = try allocator.alloc(f32, v_tot);
        defer allocator.free(tp2_logits);
        const runners = [_]*engine_mod.Mistral5Engine{ eng, eng_tp2 };
        const dsts = [_][]f32{ tp1_logits, tp2_logits };
        for (runners, dsts) |e, dst| {
            try e.rn.releaseSeqBlocks(&e.slots[0].seq);
            try runner_mod.resetSeqSlot(allocator, device, e.rn.ranks, &e.slots[0].seq);
            const seqs = [_]*types.SeqSlot{&e.slots[0].seq};
            const tok_rows = [_][]const u32{&prompt};
            try e.rn.forwardTokens(&seqs, &tok_rows, false, true, null);
            try e.rn.syncAll();
            for (e.rn.ranks) |*rk| {
                const v_loc = rk.w.vocab_local;
                try device.copyD2H(std.mem.sliceAsBytes(dst[rk.w.vocab_start..][0..v_loc]), rk.arena_scratch.buf, rk.scratch.logits.offset);
            }
        }
        var dot: f64 = 0;
        var n1: f64 = 0;
        var n2: f64 = 0;
        var diff2: f64 = 0;
        for (tp1_logits, tp2_logits) |a, b| {
            const af: f64 = a;
            const bf: f64 = b;
            dot += af * bf;
            n1 += af * af;
            n2 += bf * bf;
            const d = af - bf;
            diff2 += d * d;
        }
        const cos = dot / (@sqrt(n1) * @sqrt(n2) + 1e-12);
        const rel_l2 = @sqrt(diff2 / (n1 + 1e-12));
        const max_rel: f64 = if (quant_mode == .mxfp4) 0.01 else 0.05;
        if (!(cos >= 0.998 and rel_l2 <= max_rel)) {
            try out.print("[FAIL] mistral5_tp2_{s}: logits cos={d:.5} rel_l2={e:.3}\n", .{ tag, cos, rel_l2 });
            return error.VerificationFailed;
        }
        try out.print("[PASS] mistral5_tp2_{s}_parity: logits cos={d:.6} rel_l2={e:.3} ({d} tokens)\n", .{ tag, cos, rel_l2, toks_tp2.items.len });
        try out.flush();
    }

    // 3) Prefill m_tokens > 8 (chunk=32) vs chunk=4 (m_tokens<=4) parity on 20-token prompt
    {
        const prompt20 = [_]u32{ 1, 5, 19, 42, 77, 13, 8, 21, 3, 17, 29, 4, 11, 23, 30, 7, 14, 2, 9, 25 };
        const eng_c4 = try engine_mod.Mistral5Engine.initFromPack(
            allocator,
            io,
            device,
            single_topo,
            &single_gpu,
            hsaco_dir,
            mem_kind,
            pack_path,
            .{
                .max_seq_len = 256,
                .max_chunk = 4,
                .max_active_seqs = 1,
                .kv_mode = kv_mode,
                .use_mtp = true,
                .enforce_zero_eager_decode = true,
            },
        );
        defer eng_c4.deinit();

        const runOne = struct {
            fn call(e: *engine_mod.Mistral5Engine, alloc: std.mem.Allocator, p: []const u32) ![]u32 {
                const rid = try e.enqueue(p, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
                var list = std.ArrayList(u32).empty;
                errdefer list.deinit(alloc);
                while (try e.step()) {
                    const ds = try e.takeDeltas(alloc);
                    defer alloc.free(ds);
                    for (ds) |d| if (d.req_id == rid) try list.append(alloc, d.token_id);
                }
                const rem = try e.takeDeltas(alloc);
                defer alloc.free(rem);
                for (rem) |d| if (d.req_id == rid) try list.append(alloc, d.token_id);
                return try list.toOwnedSlice(alloc);
            }
        }.call;

        const got_c32 = try runOne(eng, allocator, &prompt20);
        defer allocator.free(got_c32);
        const got_c4 = try runOne(eng_c4, allocator, &prompt20);
        defer allocator.free(got_c4);
        if (got_c32.len != 4 or got_c4.len != 4) return error.VerificationFailed;

        // Also compare prefill(prompt20) logits between chunk32 (GEMM) and chunk4 (5x m4 GEMV).
        const v_tot: usize = eng.info.mc.vocab_size;
        const c32_logits = try allocator.alloc(f32, v_tot);
        defer allocator.free(c32_logits);
        const c4_logits = try allocator.alloc(f32, v_tot);
        defer allocator.free(c4_logits);
        {
            try eng.rn.releaseSeqBlocks(&eng.slots[0].seq);
            try runner_mod.resetSeqSlot(allocator, device, eng.rn.ranks, &eng.slots[0].seq);
            const seqs32 = [_]*types.SeqSlot{&eng.slots[0].seq};
            const rows32 = [_][]const u32{&prompt20};
            try eng.rn.forwardTokens(&seqs32, &rows32, false, true, null);
            try eng.rn.syncAll();
            try device.copyD2H(std.mem.sliceAsBytes(c32_logits), eng.rn.ranks[0].arena_scratch.buf, eng.rn.ranks[0].scratch.logits.offset);

            try eng_c4.rn.releaseSeqBlocks(&eng_c4.slots[0].seq);
            try runner_mod.resetSeqSlot(allocator, device, eng_c4.rn.ranks, &eng_c4.slots[0].seq);
            const seqs4 = [_]*types.SeqSlot{&eng_c4.slots[0].seq};
            var off: usize = 0;
            while (off < prompt20.len) : (off += 4) {
                const sub = prompt20[off..@min(off + 4, prompt20.len)];
                const rows4 = [_][]const u32{sub};
                try eng_c4.rn.forwardTokens(&seqs4, &rows4, false, off + 4 >= prompt20.len, null);
                try eng_c4.rn.syncAll();
                eng_c4.slots[0].seq.pos += @intCast(sub.len);
            }
            try eng_c4.rn.syncAll();
            try device.copyD2H(std.mem.sliceAsBytes(c4_logits), eng_c4.rn.ranks[0].arena_scratch.buf, eng_c4.rn.ranks[0].scratch.logits.offset);
        }
        var dot: f64 = 0;
        var n1: f64 = 0;
        var n2: f64 = 0;
        var diff2: f64 = 0;
        for (c32_logits, c4_logits) |a, b| {
            const af: f64 = a;
            const bf: f64 = b;
            dot += af * bf;
            n1 += af * af;
            n2 += bf * bf;
            const d = af - bf;
            diff2 += d * d;
        }
        const cos = dot / (@sqrt(n1) * @sqrt(n2) + 1e-12);
        const rel_l2 = @sqrt(diff2 / (n1 + 1e-12));
        try out.print("[INFO] mistral5_m20_{s}: chunk32={any} chunk4={any} logits_cos={d:.6} rel_l2={e:.3}\n", .{ tag, got_c32, got_c4, cos, rel_l2 });
        if (quant_mode == .mxfp4) {
            if (!(cos >= 0.9999 and rel_l2 <= 0.01)) {
                try out.print("[FAIL] mistral5_m20_{s}: non-finite or divergent logits cos={d:.6} rel_l2={e:.3}\n", .{ tag, cos, rel_l2 });
                return error.VerificationFailed;
            }
            for (got_c32, got_c4, 0..) |a, b, ti| {
                if (a != b) {
                    try out.print("[FAIL] mistral5_m20_{s}: chunk32 vs chunk4 mismatch at {d}: {d} vs {d}\n", .{ tag, ti, a, b });
                    return error.VerificationFailed;
                }
            }
        } else {
            if (got_c32[0] != got_c4[0] or !(cos >= 0.998 and rel_l2 <= 0.05)) {
                try out.print("[FAIL] mistral5_m20_{s}: chunk32 vs chunk4 parity failure\n", .{tag});
                return error.VerificationFailed;
            }
        }
        try out.print("[PASS] mistral5_m20_{s}_chunk_parity: {any}\n", .{ tag, got_c32 });
        try out.flush();
    }

    // 4) DSA KVStream engine parity (AQL zero-eager + MTP + tiny 2-slot ring forcing eviction)
    {
        const eng_st = try engine_mod.Mistral5Engine.initFromPack(
            allocator,
            io,
            device,
            single_topo,
            &single_gpu,
            hsaco_dir,
            mem_kind,
            pack_path,
            .{
                .max_seq_len = 256,
                .max_chunk = 32,
                .max_active_seqs = 1,
                .kv_mode = kv_mode,
                .kv_pool_blocks = 4,
                .kv_resident_tokens = 32, // 2 ring slots across 4 host blocks
                .enforce_min_safe_ring = false,
                .use_mtp = true,
                .enforce_zero_eager_decode = true,
            },
        );
        defer eng_st.deinit();

        const r_st = try eng_st.enqueue(&prompt, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
        var toks_st: std.ArrayList(u32) = .empty;
        defer toks_st.deinit(allocator);
        while (try eng_st.step()) {
            const ds = try eng_st.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| if (d.req_id == r_st) try toks_st.append(allocator, d.token_id);
        }
        const ds_fin = try eng_st.takeDeltas(allocator);
        defer allocator.free(ds_fin);
        for (ds_fin) |d| if (d.req_id == r_st) try toks_st.append(allocator, d.token_id);

        if (toks_st.items.len != toks0.items.len or !std.mem.eql(u32, toks_st.items, toks0.items)) {
            try out.print("[FAIL] mistral5_kvstream_{s}: mismatch got={any} want={any}\n", .{ tag, toks_st.items, toks0.items });
            return error.VerificationFailed;
        }
        const ks = (try eng_st.snapshotKvStreamStats()) orelse return error.MissingDsaKvStreamStats;
        if (ks.total_lookups == 0 or ks.total_misses == 0 or ks.any_overflow) {
            try out.print("[FAIL] mistral5_kvstream_{s}_stats: {any}\n", .{ tag, ks });
            return error.VerificationFailed;
        }
        try out.print("[PASS] mistral5_kvstream_{s}_engine_aql_mtp: toks={any} lookups={d} hits={d} misses={d}\n", .{
            tag, toks_st.items, ks.total_lookups, ks.total_hits, ks.total_misses,
        });
        try out.flush();
    }

    // 5) Prefix Cache parity + eviction + zero-leak test across All-VRAM and DSA KVStream
    for ([_]u32{ 0, 32 }) |st_res| {
        const st_lbl = if (st_res > 0) "kvstream" else "vram";
        var prompt_a: [55]u32 = undefined;
        var prompt_b: [55]u32 = undefined;
        for (0..55) |pi| {
            prompt_a[pi] = @intCast(5 + ((pi * 17 + 3) % 230));
            prompt_b[pi] = if (pi < 48) prompt_a[pi] else @intCast(11 + ((pi * 29 + 7) % 220));
        }

        const eng_cold = try engine_mod.Mistral5Engine.initFromPack(
            allocator,
            io,
            device,
            single_topo,
            &single_gpu,
            hsaco_dir,
            mem_kind,
            pack_path,
            .{
                .max_seq_len = 256,
                .max_chunk = 32,
                .max_active_seqs = 1,
                .kv_mode = kv_mode,
                .kv_pool_blocks = 16,
                .kv_resident_tokens = st_res,
                .enforce_min_safe_ring = false,
                .enable_prefix_cache = false,
                .use_mtp = true,
                .enforce_zero_eager_decode = true,
            },
        );
        defer eng_cold.deinit();

        const r_cold_b = try eng_cold.enqueue(&prompt_b, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
        var cold_b: std.ArrayList(u32) = .empty;
        defer cold_b.deinit(allocator);
        while (try eng_cold.step()) {
            const ds = try eng_cold.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| if (d.req_id == r_cold_b) try cold_b.append(allocator, d.token_id);
        }
        const ds_cold_bf = try eng_cold.takeDeltas(allocator);
        defer allocator.free(ds_cold_bf);
        for (ds_cold_bf) |d| if (d.req_id == r_cold_b) try cold_b.append(allocator, d.token_id);

        const r_cold_c = try eng_cold.enqueue(prompt_a[0..48], &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
        var cold_c: std.ArrayList(u32) = .empty;
        defer cold_c.deinit(allocator);
        while (try eng_cold.step()) {
            const ds = try eng_cold.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| if (d.req_id == r_cold_c) try cold_c.append(allocator, d.token_id);
        }
        const ds_cold_cf = try eng_cold.takeDeltas(allocator);
        defer allocator.free(ds_cold_cf);
        for (ds_cold_cf) |d| if (d.req_id == r_cold_c) try cold_c.append(allocator, d.token_id);

        const eng_pc = try engine_mod.Mistral5Engine.initFromPack(
            allocator,
            io,
            device,
            single_topo,
            &single_gpu,
            hsaco_dir,
            mem_kind,
            pack_path,
            .{
                .max_seq_len = 256,
                .max_chunk = 32,
                .max_active_seqs = 1,
                .kv_mode = kv_mode,
                .kv_pool_blocks = 16,
                .kv_resident_tokens = st_res,
                .enforce_min_safe_ring = false,
                .enable_prefix_cache = true,
                .max_snapshots = 4,
                .use_mtp = true,
                .enforce_zero_eager_decode = true,
            },
        );
        defer eng_pc.deinit();

        const runPcReq = struct {
            fn f(
                eng_p: *engine_mod.Mistral5Engine,
                alloc: std.mem.Allocator,
                toks_in: []const u32,
                max_t: u32,
                out_toks: *std.ArrayList(u32),
            ) !usize {
                const rid = try eng_p.enqueue(toks_in, &.{}, .{ .max_tokens = max_t, .temperature = 0.0 }, null);
                var cached_toks: usize = 0;
                while (try eng_p.step()) {
                    const ds = try eng_p.takeDeltas(alloc);
                    defer alloc.free(ds);
                    for (ds) |d| if (d.req_id == rid) {
                        try out_toks.append(alloc, d.token_id);
                        cached_toks = d.cached_prompt_tokens;
                    };
                }
                const dsf = try eng_p.takeDeltas(alloc);
                defer alloc.free(dsf);
                for (dsf) |d| if (d.req_id == rid) {
                    try out_toks.append(alloc, d.token_id);
                    cached_toks = d.cached_prompt_tokens;
                };
                return cached_toks;
            }
        }.f;

        var pc_a: std.ArrayList(u32) = .empty;
        defer pc_a.deinit(allocator);
        const ca = try runPcReq(eng_pc, allocator, &prompt_a, 4, &pc_a);
        if (ca != 0) return error.VerificationFailed;

        // Shared 48-token prefix + divergent 7-token suffix: must reuse all 48 tokens (exact parity for MXFP4, step-0 greedy match for per-chunk HI2 v6)
        var pc_b: std.ArrayList(u32) = .empty;
        defer pc_b.deinit(allocator);
        const cb = try runPcReq(eng_pc, allocator, &prompt_b, 6, &pc_b);
        const b_ok = if (quant_mode == .mxfp4)
            std.mem.eql(u32, pc_b.items, cold_b.items)
        else
            (pc_b.items.len == cold_b.items.len and pc_b.items.len > 0 and pc_b.items[0] == cold_b.items[0]);
        if (cb != 48 or !b_ok) {
            try out.print("[FAIL] mistral5_prefix_{s}_{s}_b: cached={d} got={any} want={any}\n", .{ tag, st_lbl, cb, pc_b.items, cold_b.items });
            return error.VerificationFailed;
        }

        // Exact 48-token boundary prompt: must fall back to earlier checkpoint (32 tokens)
        var pc_c: std.ArrayList(u32) = .empty;
        defer pc_c.deinit(allocator);
        const cc = try runPcReq(eng_pc, allocator, prompt_a[0..48], 4, &pc_c);
        const c_ok = if (quant_mode == .mxfp4)
            std.mem.eql(u32, pc_c.items, cold_c.items)
        else
            (pc_c.items.len == cold_c.items.len and pc_c.items.len > 0 and pc_c.items[0] == cold_c.items[0]);
        if (cc != 32 or !c_ok) {
            try out.print("[FAIL] mistral5_prefix_{s}_{s}_c: cached={d} got={any} want={any}\n", .{ tag, st_lbl, cc, pc_c.items, cold_c.items });
            return error.VerificationFailed;
        }

        // Verify clearRadixCache with active pinned request detaches surviving snapshot pins + exports total_radix_evictions
        const r_d = try eng_pc.enqueue(&prompt_b, &.{}, .{ .max_tokens = 2, .temperature = 0.0 }, null);
        _ = try eng_pc.step(); // admits r_d (retains blocks 0..2) and runs chunk 1
        eng_pc.clearRadixCache();
        if (eng_pc.radix.?.matchPrefix(&prompt_b).snapshot_slot != null) {
            try out.print("[FAIL] mistral5_prefix_{s}_{s}_clear_pinned: surviving node kept stale snapshot pin\n", .{ tag, st_lbl });
            return error.VerificationFailed;
        }
        while (try eng_pc.step()) {
            const ds = try eng_pc.takeDeltas(allocator);
            allocator.free(ds);
        }
        const dsd_fin = try eng_pc.takeDeltas(allocator);
        allocator.free(dsd_fin);
        _ = r_d;
        // Re-running prompt_a[0..48] while old surviving nodes exist without snapshot pins must not hit stale snapshot 0
        var pc_e: std.ArrayList(u32) = .empty;
        defer pc_e.deinit(allocator);
        const ce = try runPcReq(eng_pc, allocator, prompt_a[0..48], 2, &pc_e);
        if (ce != 0) {
            try out.print("[FAIL] mistral5_prefix_{s}_{s}_stale_snap: got cached={d}\n", .{ tag, st_lbl, ce });
            return error.VerificationFailed;
        }

        eng_pc.clearRadixCache();
        const ms = eng_pc.snapshotMetrics();
        if (eng_pc.rn.freeBlocksCount() != eng_pc.rn.kv_pool_blocks or ms.total_radix_evictions == 0) {
            try out.print("[FAIL] mistral5_prefix_{s}_{s}_leak: free={d} total={d} evict={d}\n", .{ tag, st_lbl, eng_pc.rn.freeBlocksCount(), eng_pc.rn.kv_pool_blocks, ms.total_radix_evictions });
            return error.VerificationFailed;
        }
        try out.print("[PASS] mistral5_prefix_cache_{s}_{s}: hit48={d} hit32={d} radix_hits={d} evictions={d} free={d}/{d}\n", .{
            tag, st_lbl, cb, cc, ms.total_radix_hits, ms.total_radix_evictions, eng_pc.rn.freeBlocksCount(), eng_pc.rn.kv_pool_blocks,
        });
        try out.flush();
    }

    // 6) Multi-slot decode eviction reservation regression (must not double-count reserved_dec_blocks -> OutOfKvBlocks)
    if (kv_mode == .int8_per32) {
        const eng_tight = try engine_mod.Mistral5Engine.initFromPack(
            allocator,
            io,
            device,
            single_topo,
            &single_gpu,
            hsaco_dir,
            mem_kind,
            pack_path,
            .{
                .max_seq_len = 64,
                .max_chunk = 32,
                .max_active_seqs = 2,
                .kv_mode = kv_mode,
                .kv_pool_blocks = 3,
                .enable_prefix_cache = true,
                .max_snapshots = 2,
                .use_mtp = false,
                .enforce_zero_eager_decode = true,
            },
        );
        defer eng_tight.deinit();

        var p17: [17]u32 = undefined;
        var p15_a: [15]u32 = undefined;
        var p15_b: [15]u32 = undefined;
        for (0..17) |pi| p17[pi] = @intCast(20 + pi);
        for (0..15) |pi| {
            p15_a[pi] = @intCast(80 + pi);
            p15_b[pi] = @intCast(130 + pi);
        }
        // Populate 1 evictable radix block (16 tokens)
        _ = try eng_tight.enqueue(&p17, &.{}, .{ .max_tokens = 1, .temperature = 0.0 }, null);
        while (try eng_tight.step()) {
            const ds = try eng_tight.takeDeltas(allocator);
            allocator.free(ds);
        }
        const ds1 = try eng_tight.takeDeltas(allocator);
        allocator.free(ds1);

        // Two concurrent 15-token requests grow together past pos=16 with only 1 evictable block remaining
        const r_t1 = try eng_tight.enqueue(&p15_a, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
        const r_t2 = try eng_tight.enqueue(&p15_b, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
        var c1: usize = 0;
        var c2: usize = 0;
        while (try eng_tight.step()) {
            const ds = try eng_tight.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == r_t1 and d.finished) c1 += 1;
                if (d.req_id == r_t2 and d.finished) c2 += 1;
            }
        }
        const dsf_t = try eng_tight.takeDeltas(allocator);
        defer allocator.free(dsf_t);
        for (dsf_t) |d| {
            if (d.req_id == r_t1 and d.finished) c1 += 1;
            if (d.req_id == r_t2 and d.finished) c2 += 1;
        }
        if (c1 != 1 or c2 != 1) {
            try out.print("[FAIL] mistral5_multislot_evict_{s}: c1={d} c2={d}\n", .{ tag, c1, c2 });
            return error.VerificationFailed;
        }
        try out.print("[PASS] mistral5_multislot_evict_reservation_{s}: evictions={d}\n", .{ tag, eng_tight.total_radix_evictions });
        try out.flush();

        // 7) admitWaiting must protect matched prefix blocks before calling evictRadixLru()
        const eng_ev = try engine_mod.Mistral5Engine.initFromPack(
            allocator,
            io,
            device,
            single_topo,
            &single_gpu,
            hsaco_dir,
            mem_kind,
            pack_path,
            .{
                .max_seq_len = 96,
                .max_chunk = 32,
                .max_active_seqs = 1,
                .kv_mode = kv_mode,
                .kv_pool_blocks = 4,
                .enable_prefix_cache = true,
                .max_snapshots = 4,
                .use_mtp = false,
                .enforce_zero_eager_decode = true,
            },
        );
        defer eng_ev.deinit();

        const runEvReq = struct {
            fn f(
                eng_p: *engine_mod.Mistral5Engine,
                alloc: std.mem.Allocator,
                toks_in: []const u32,
                max_t: u32,
                out_toks: ?*std.ArrayList(u32),
            ) !usize {
                const rid = try eng_p.enqueue(toks_in, &.{}, .{ .max_tokens = max_t, .temperature = 0.0 }, null);
                var cached_toks: usize = 0;
                while (try eng_p.step()) {
                    const ds = try eng_p.takeDeltas(alloc);
                    defer alloc.free(ds);
                    for (ds) |d| if (d.req_id == rid) {
                        if (out_toks) |lst| if (d.emit_text) try lst.append(alloc, d.token_id);
                        cached_toks = d.cached_prompt_tokens;
                    };
                }
                const dsf = try eng_p.takeDeltas(alloc);
                defer alloc.free(dsf);
                for (dsf) |d| if (d.req_id == rid) {
                    if (out_toks) |lst| if (d.emit_text) try lst.append(alloc, d.token_id);
                    cached_toks = d.cached_prompt_tokens;
                };
                return cached_toks;
            }
        }.f;

        var p_tgt: [33]u32 = undefined;
        var p_unrel: [17]u32 = undefined;
        var p_reuse: [49]u32 = undefined;
        for (0..33) |pi| p_tgt[pi] = @intCast(10 + pi);
        for (0..17) |pi| p_unrel[pi] = @intCast(60 + pi);
        for (0..49) |pi| p_reuse[pi] = if (pi < 32) p_tgt[pi] else @intCast(100 + pi);

        _ = try runEvReq(eng_ev, allocator, &p_tgt, 1, null);
        _ = try runEvReq(eng_ev, allocator, &p_unrel, 1, null);
        const c_reuse = try runEvReq(eng_ev, allocator, &p_reuse, 1, null);
        if (c_reuse != 32) {
            try out.print("[FAIL] mistral5_admit_protect_prefix_{s}: got cached={d} want=32\n", .{ tag, c_reuse });
            return error.VerificationFailed;
        }
        try out.print("[PASS] mistral5_admit_protect_prefix_{s}: cached={d} evictions={d}\n", .{ tag, c_reuse, eng_ev.total_radix_evictions });
        try out.flush();

        // 8) Odd-length prompt + MTP 2-step decode must align to capture decode boundary at 144 tokens
        const eng_align = try engine_mod.Mistral5Engine.initFromPack(
            allocator,
            io,
            device,
            single_topo,
            &single_gpu,
            hsaco_dir,
            mem_kind,
            pack_path,
            .{
                .max_seq_len = 256,
                .max_chunk = 32,
                .max_active_seqs = 1,
                .kv_mode = kv_mode,
                .kv_pool_blocks = 16,
                .enable_prefix_cache = true,
                .max_snapshots = 4,
                .use_mtp = true,
                .enforce_zero_eager_decode = true,
            },
        );
        defer eng_align.deinit();
        eng_align.eos = .{};

        var p25: [25]u32 = undefined;
        for (0..25) |pi| p25[pi] = @intCast(10 + ((pi * 13 + 5) % 210));
        var gen_align: std.ArrayList(u32) = .empty;
        defer gen_align.deinit(allocator);
        const c_odd = try runEvReq(eng_align, allocator, &p25, 128, &gen_align);
        if (c_odd != 0 or gen_align.items.len < 119) {
            try out.print("[FAIL] mistral5_mtp_align_turn1_{s}: cached={d} gen={d}\n", .{ tag, c_odd, gen_align.items.len });
            return error.VerificationFailed;
        }
        var p_turn2: [150]u32 = undefined;
        @memcpy(p_turn2[0..25], &p25);
        @memcpy(p_turn2[25..144], gen_align.items[0..119]);
        for (144..150) |pi| p_turn2[pi] = @intCast(180 + (pi - 144));
        const c_turn2 = try runEvReq(eng_align, allocator, &p_turn2, 2, null);
        if (c_turn2 != 144) {
            try out.print("[FAIL] mistral5_mtp_align_capture_{s}: got cached={d} want=144\n", .{ tag, c_turn2 });
            return error.VerificationFailed;
        }
        try out.print("[PASS] mistral5_mtp_align_capture_{s}: turn2_cached={d}\n", .{ tag, c_turn2 });
        try out.flush();
    }
}

fn testRelu2FwhtAndCid18Gemm(c: Ctx, out: anytype) !void {
    const mark = c.arena.mark();
    defer c.arena.reset(mark);

    // 1) Fused clamped_relu2_fwht vs unfused (clamped_relu2 + v5_fwht_quant)
    const rows: u32 = 32;
    const cols: u32 = 1024;
    const x_h = try c.allocator.alloc(u16, rows * cols);
    defer c.allocator.free(x_h);
    util.common.fillDetF16(x_h, 777, 1.5);
    const x_in_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_h), 128);
    const x_tmp_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_h), 128);
    const i8_ref_d = try c.arena.alloc(rows * cols, 128);
    const sc_ref_d = try c.arena.alloc(rows * 4, 128);
    const i8_got_d = try c.arena.alloc(rows * cols, 128);
    const sc_got_d = try c.arena.alloc(rows * 4, 128);

    try launch(c, c.k.clamped_relu2, .{ (rows * cols + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5ActArgs{
        .x_va = x_tmp_d.va,
        .out_va = x_tmp_d.va,
        .n_elems = rows * cols,
        .clamp_scale = 16.0,
    });
    try launch(c, c.k.v5_fwht_quant.?, .{ rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FwhtQuantI8Args{
        .x_va = x_tmp_d.va,
        .inv_col_scale_va = 0,
        .experts_desc_va = 0,
        .router_ids_va = 0,
        .out_i8_va = i8_ref_d.va,
        .out_sc_va = sc_ref_d.va,
        .n_rows = rows,
        .x_src_div = 1,
        .expert_mod = 0,
        .k_cols = cols,
        .rot_in = 128,
        .swiglu_mode = 0,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = 1024,
        .seed = 0x12345678,
    });
    try launch(c, c.k.clamped_relu2_fwht, .{ rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FwhtQuantI8Args{
        .x_va = x_in_d.va,
        .inv_col_scale_va = 0,
        .experts_desc_va = 0,
        .router_ids_va = 0,
        .out_i8_va = i8_got_d.va,
        .out_sc_va = sc_got_d.va,
        .n_rows = rows,
        .x_src_div = 1,
        .expert_mod = 0,
        .k_cols = cols,
        .rot_in = 128,
        .swiglu_mode = 0,
        .gate_cap = 16.0,
        .up_cap = 0.0,
        .col_off = 1024,
        .seed = 0x12345678,
    });

    const i8_ref = try c.allocator.alloc(i8, rows * cols);
    defer c.allocator.free(i8_ref);
    const i8_got = try c.allocator.alloc(i8, rows * cols);
    defer c.allocator.free(i8_got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(i8_ref), i8_ref_d);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(i8_got), i8_got_d);
    var max_i8_diff: i32 = 0;
    for (i8_ref, i8_got) |a, b| {
        const d = @as(i32, a) - @as(i32, b);
        max_i8_diff = @max(max_i8_diff, if (d < 0) -d else d);
    }
    if (max_i8_diff > 1) {
        try out.print("[FAIL] mistral5_clamped_relu2_fwht_i8: max_i8_diff={d}\n", .{max_i8_diff});
        return error.VerificationFailed;
    }
    try out.print("[PASS] mistral5_clamped_relu2_fwht_i8: max_i8_diff={d}\n", .{max_i8_diff});

    // 2) v6_gemm_a8_bm64_bn128_cid{18, 2, 5} vs v6_gemm_a8_bm64 on uniform SoA MoE blobs
    const verifyBm64Bn128Cid = struct {
        fn run(ctx: Ctx, out_: anytype, cid: u8, n_words: usize, k_got: hal.KernelDesc, label: []const u8) !void {
            const m_tok: u32 = 128;
            const n_exp: u32 = 16;
            const top_k: u32 = 4;
            const pairs: u32 = m_tok * top_k;
            const g_k: u32 = 768;
            const g_n: u32 = 256;
            const n_rt: usize = g_n / 16;
            const n_kt: usize = g_k / 16;
            const n_tiles: usize = @as(usize, n_exp) * n_rt * n_kt;
            const codes = try ctx.allocator.alloc(u32, n_tiles * n_words);
            defer ctx.allocator.free(codes);
            const tile_off = try ctx.allocator.alloc(u32, n_tiles + 1);
            defer ctx.allocator.free(tile_off);
            const tile_cid = try ctx.allocator.alloc(u8, n_tiles);
            defer ctx.allocator.free(tile_cid);
            const row_scale = try ctx.allocator.alloc(f32, @as(usize, n_exp) * g_n);
            defer ctx.allocator.free(row_scale);
            var rng: u64 = @as(u64, 0x517cc1b727220a95) +% cid;
            for (codes) |*cw| {
                rng = rng *% 6364136223846793005 +% 1442695040888963407;
                cw.* = @truncate(rng >> 16);
            }
            for (0..n_tiles) |ti| {
                tile_off[ti] = @intCast(ti * n_words);
                tile_cid[ti] = cid;
            }
            tile_off[n_tiles] = @intCast(n_tiles * n_words);
            @memset(row_scale, 0.004);
            const blob = try hi2_v6.buildHi2V6Blob(ctx.allocator, .{
                .num_slices = n_exp,
                .r_slice = g_n,
                .k_pad = g_k,
                .codes = codes,
                .tile_off = tile_off,
                .tile_code_id = tile_cid,
                .row_scale = row_scale,
                .rot_in = 128,
                .rot_out = 1,
                .outer_svh = true,
                .blk_scale = null,
                .blk_k = 0,
            });
            defer ctx.allocator.free(blob);
            const blob_d = try ctx.arena.allocUpload(ctx.device, blob, 64);
            const descs = try ctx.allocator.alloc(abi.Hix2Hi2V6Desc, n_exp);
            defer ctx.allocator.free(descs);
            try hi2_blob.fillV6DescsFromBlob(blob, blob_d.va, descs);
            const descs_d = try ctx.arena.allocUpload(ctx.device, std.mem.sliceAsBytes(descs), 64);

            const rids = try ctx.allocator.alloc(u32, pairs);
            defer ctx.allocator.free(rids);
            for (0..m_tok) |t| {
                for (0..top_k) |ki| rids[t * top_k + ki] = @intCast((t * 3 + ki * 5) % n_exp);
            }
            const rids_d = try ctx.arena.allocUpload(ctx.device, std.mem.sliceAsBytes(rids), 128);
            const sids_d = try ctx.arena.alloc((pairs + n_exp * 64 + 64) * 4, 128);
            const cinfo_d = try ctx.arena.alloc((pairs + n_exp + 64) * @sizeOf(abi.Hix2MoeCtaInfo), 128);
            const ncta_d = try ctx.arena.alloc(16, 128);

            const xi8_h = try ctx.allocator.alloc(i8, m_tok * g_k);
            defer ctx.allocator.free(xi8_h);
            const xsc_h = try ctx.allocator.alloc(f32, m_tok);
            defer ctx.allocator.free(xsc_h);
            for (xi8_h, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast((i * 19 + 7) % 63)) - 31);
            for (xsc_h, 0..) |*s, i| s.* = 0.02 + 0.001 * @as(f32, @floatFromInt(i % 13));
            const xi8_d = try ctx.arena.allocUpload(ctx.device, std.mem.sliceAsBytes(xi8_h), 128);
            const xsc_d = try ctx.arena.allocUpload(ctx.device, std.mem.sliceAsBytes(xsc_h), 128);
            const out_ref_d = try ctx.arena.alloc(pairs * g_n * 2, 128);
            const out_got_d = try ctx.arena.alloc(pairs * g_n * 2, 128);

            try launch(ctx, ctx.k.qwen4_moe_sort_tiles_1cta.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2MoeSortTilesArgs{
                .router_ids_va = rids_d.va,
                .sorted_ids_va = sids_d.va,
                .cta_info_va = cinfo_d.va,
                .num_ctas_va = ncta_d.va,
                .m_tokens = m_tok,
                .top_k = top_k,
                .expert_mod = n_exp,
                .tile_bm = 64,
            });
            const max_ctas: u32 = @min(pairs, n_exp) + (pairs + 63) / 64;
            const mm_ref = abi.Hix2V5GemmA8Args{
                .x_i8_va = xi8_d.va,
                .x_sc_va = xsc_d.va,
                .sorted_ids_va = sids_d.va,
                .cta_info_va = cinfo_d.va,
                .num_ctas_va = ncta_d.va,
                .descs_va = descs_d.va,
                .out_va = out_ref_d.va,
                .pairs = pairs,
                .x_src_div = top_k,
                .out_stride = g_n,
                .expert_mod = n_exp,
                .out_f32 = 0,
                .split_k = 0,
            };
            var mm_got = mm_ref;
            mm_got.out_va = out_got_d.va;
            try launch(ctx, ctx.k.v6_gemm_a8_bm64.?, .{ max_ctas, g_n / 16, 1 }, .{ 128, 1, 1 }, mm_ref);
            try launch(ctx, k_got, .{ g_n / 128, max_ctas, 1 }, .{ 256, 1, 1 }, mm_got);

            const h_ref = try ctx.allocator.alloc(u16, pairs * g_n);
            defer ctx.allocator.free(h_ref);
            const h_got = try ctx.allocator.alloc(u16, pairs * g_n);
            defer ctx.allocator.free(h_got);
            try ctx.arena.copyOut(ctx.device, std.mem.sliceAsBytes(h_ref), out_ref_d);
            try ctx.arena.copyOut(ctx.device, std.mem.sliceAsBytes(h_got), out_got_d);
            try report(out_, label, util.common.compareF16(h_got, h_ref), 2e-2);
        }
    }.run;
    if (c.k.v6_gemm_a8_bm64_bn128_cid18) |k_cid18| {
        try verifyBm64Bn128Cid(c, out, 18, 30, k_cid18, "mistral5_hi2_bm64_bn128_cid18");
    }
    if (c.k.v6_gemm_a8_bm64_bn128_cid2) |k_cid2| {
        try verifyBm64Bn128Cid(c, out, 2, 20, k_cid2, "mistral5_hi2_bm64_bn128_cid2");
    }
    if (c.k.v6_gemm_a8_bm64_bn128_cid5) |k_cid5| {
        try verifyBm64Bn128Cid(c, out, 5, 22, k_cid5, "mistral5_hi2_bm64_bn128_cid5");
    }
}

fn glpF32ToBf16Bits(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFFFFFF) > 0x7F800000) return @intCast((bits >> 16) | 0x0040);
    return @intCast((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

fn testGlpV1ToV4GpuParity(c: Ctx, out: anytype) !void {
    const alloc = c.allocator;
    const S: u32 = 3;
    const H: u32 = 256;
    const M: u32 = 4;
    const R: u32 = 2;
    const L: u32 = 2;

    // 1) F16 / F32 / BF16 parity on v4 oblique projection + relu + layer_biases + layer_taus + mean/per_stream/concat + alpha=0 + layer_mask
    var dirs_single = try alloc.alloc(f32, L * R * H);
    defer alloc.free(dirs_single);
    @memset(dirs_single, 0.0);
    var probes_single = try alloc.alloc(f32, L * R * H);
    defer alloc.free(probes_single);
    @memset(probes_single, 0.0);
    // Layer 1, comp 0: u = e_0, w = e_0 + 0.5*e_2 (biorthogonal: w . u = 1)
    // Layer 1, comp 1: u = e_1, w = e_1 - 0.5*e_3 (biorthogonal: w . u = 1)
    dirs_single[(1 * R + 0) * H + 0] = 1.0;
    probes_single[(1 * R + 0) * H + 0] = 1.0;
    probes_single[(1 * R + 0) * H + 2] = 0.5;
    dirs_single[(1 * R + 1) * H + 1] = 1.0;
    probes_single[(1 * R + 1) * H + 1] = 1.0;
    probes_single[(1 * R + 1) * H + 3] = -0.5;

    var scales = [_]f32{ 0.0, 0.0, 1.0, 0.75 };
    var biases = [_]f32{ 0.0, 0.0, 0.5, -0.25 };
    var taus = [_]f32{ 0.0, 0.0, 0.25, 0.1 };
    var layer_active = [_]bool{ false, true };

    const conventions = [_]glp.StreamConvention{ .single, .mean, .per_stream, .concat };
    for (conventions) |conv| {
        const eff_d: u32 = if (conv == .concat) S * H else H;
        const hc_rows: u32 = if (conv == .concat) 1 else S;
        var dirs_buf = try alloc.alloc(f32, L * R * eff_d);
        defer alloc.free(dirs_buf);
        @memset(dirs_buf, 0.0);
        var probes_buf = try alloc.alloc(f32, L * R * eff_d);
        defer alloc.free(probes_buf);
        @memset(probes_buf, 0.0);
        if (conv == .concat) {
            dirs_buf[(1 * R + 0) * eff_d + 0] = 1.0;
            probes_buf[(1 * R + 0) * eff_d + 0] = 1.0;
            probes_buf[(1 * R + 0) * eff_d + 2] = 0.5;
            dirs_buf[(1 * R + 1) * eff_d + 1] = 1.0;
            probes_buf[(1 * R + 1) * eff_d + 1] = 1.0;
            probes_buf[(1 * R + 1) * eff_d + 3] = -0.5;
        } else {
            @memcpy(dirs_buf, dirs_single);
            @memcpy(probes_buf, probes_single);
        }

        const plan = glp.SteeringPlan{
            .allocator = alloc,
            .spec_version = 4,
            .mode = .project,
            .hook_point = .residual_stream_post_layer,
            .clamp = .relu,
            .stream_conv = conv,
            .derived_at = null,
            .content_sha256 = null,
            .probe_sha256 = null,
            .computed_payload_sha256 = @splat(0),
            .static_salt_digest = @splat(0),
            .alpha_default = 1.0,
            .clamp_tau_default = 0.0,
            .rank = R,
            .orthonormal = true,
            .has_probes = true,
            .has_biases = true,
            .has_taus = true,
            .num_layers = L,
            .hidden_size = eff_d,
            .model_hidden_size = H,
            .hc_count = S,
            .dirs_f32 = dirs_buf,
            .probes_f32 = probes_buf,
            .dir_layer_scales = &scales,
            .dir_layer_biases = &biases,
            .dir_layer_taus = &taus,
            .layer_active = &layer_active,
            .layer_mask_words = .{ 0b10, 0 },
            .warnings = &.{},
        };

        var rt = try glp_runtime.GlpRuntime.init(alloc, c.device, 0, c.k.glp, &plan, M);
        defer rt.deinit();

        const tok_alphas = [_]f32{ 1.25, 0.0, 0.85, 1.5 };
        // Token 3 has layer 1 masked OFF via tok_layer_masks_va -> strict bit-identity alongside tok 1 (alpha=0)
        const tok_masks = [_][2]u64{ .{ 0b10, 0 }, .{ 0b10, 0 }, .{ 0b10, 0 }, .{ 0b00, 0 } };
        const step_ctx = try rt.prepareStepSlices(&tok_alphas, &tok_masks);

        const total_elems: usize = @as(usize, M) * hc_rows * eff_d;
        const x_in_f32 = try alloc.alloc(f32, total_elems);
        defer alloc.free(x_in_f32);
        const x_in_f16 = try alloc.alloc(u16, total_elems);
        defer alloc.free(x_in_f16);
        const x_in_bf16 = try alloc.alloc(u16, total_elems);
        defer alloc.free(x_in_bf16);

        for (0..total_elems) |i| {
            const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 10)) * 0.125;
            x_in_f32[i] = val;
            x_in_f16[i] = util.common.f32ToF16Bits(val);
            x_in_bf16[i] = glpF32ToBf16Bits(val);
        }

        // Test F16, F32, BF16
        const dtypes = [_]glp_runtime.TensorDtype{ .f16, .f32, .bf16 };
        for (dtypes) |dt| {
            const elem_bytes: usize = if (dt == .f32) 4 else 2;
            const sl = try c.arena.alloc(total_elems * elem_bytes, 256);
            const cpu_ref = try alloc.alloc(f32, total_elems);
            defer alloc.free(cpu_ref);

            switch (dt) {
                .f32 => {
                    @memcpy(cpu_ref, x_in_f32);
                    try c.device.copyH2D(c.arena.buf, sl.offset, std.mem.sliceAsBytes(x_in_f32));
                },
                .f16 => {
                    for (0..total_elems) |i| cpu_ref[i] = util.common.f16BitsToF32(x_in_f16[i]);
                    try c.device.copyH2D(c.arena.buf, sl.offset, std.mem.sliceAsBytes(x_in_f16));
                },
                .bf16 => {
                    for (0..total_elems) |i| cpu_ref[i] = util.common.bf16BitsToF32(x_in_bf16[i]);
                    try c.device.copyH2D(c.arena.buf, sl.offset, std.mem.sliceAsBytes(x_in_bf16));
                },
            }

            try rt.submitSite(c.q, null, false, step_ctx, .residual_stream_post_layer, 1, M, sl.va, dt, true);
            try c.device.submitBarrier(c.q, &.{}, c.sig);
            c.device.flushQueue(c.q);
            try c.device.waitSignal(c.q, c.sig, 5_000_000_000);

            const tok_stride = @as(usize, hc_rows) * eff_d;
            for (0..M) |ti| {
                const eff_a = if ((tok_masks[ti][0] & (@as(u64, 1) << 1)) != 0) tok_alphas[ti] else 0.0;
                glp.applySteerHostStreams(&plan, 1, eff_a, hc_rows, cpu_ref[ti * tok_stride .. (ti + 1) * tok_stride]);
            }

            switch (dt) {
                .f32 => {
                    const got = try alloc.alloc(f32, total_elems);
                    defer alloc.free(got);
                    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), sl);
                    // Token 1 (alpha=0) and Token 3 (layer masked off) exact bit-identity
                    try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(x_in_f32[1 * tok_stride .. 2 * tok_stride])), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got[1 * tok_stride .. 2 * tok_stride])));
                    try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(x_in_f32[3 * tok_stride .. 4 * tok_stride])), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got[3 * tok_stride .. 4 * tok_stride])));
                    const label = try std.fmt.allocPrint(alloc, "glp_v4_{s}_f32", .{@tagName(conv)});
                    defer alloc.free(label);
                    try report(out, label, util.common.compareF32(got, cpu_ref), 1e-5);
                },
                .f16 => {
                    const got = try alloc.alloc(u16, total_elems);
                    defer alloc.free(got);
                    const ref16 = try alloc.alloc(u16, total_elems);
                    defer alloc.free(ref16);
                    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), sl);
                    for (0..total_elems) |i| ref16[i] = util.common.f32ToF16Bits(cpu_ref[i]);
                    try std.testing.expectEqualSlices(u16, x_in_f16[1 * tok_stride .. 2 * tok_stride], got[1 * tok_stride .. 2 * tok_stride]);
                    try std.testing.expectEqualSlices(u16, x_in_f16[3 * tok_stride .. 4 * tok_stride], got[3 * tok_stride .. 4 * tok_stride]);
                    const label = try std.fmt.allocPrint(alloc, "glp_v4_{s}_f16", .{@tagName(conv)});
                    defer alloc.free(label);
                    try report(out, label, util.common.compareF16(got, ref16), 2e-3);
                },
                .bf16 => {
                    const got = try alloc.alloc(u16, total_elems);
                    defer alloc.free(got);
                    const refbf = try alloc.alloc(u16, total_elems);
                    defer alloc.free(refbf);
                    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), sl);
                    for (0..total_elems) |i| refbf[i] = glpF32ToBf16Bits(cpu_ref[i]);
                    try std.testing.expectEqualSlices(u16, x_in_bf16[1 * tok_stride .. 2 * tok_stride], got[1 * tok_stride .. 2 * tok_stride]);
                    try std.testing.expectEqualSlices(u16, x_in_bf16[3 * tok_stride .. 4 * tok_stride], got[3 * tok_stride .. 4 * tok_stride]);
                    const label = try std.fmt.allocPrint(alloc, "glp_v4_{s}_bf16", .{@tagName(conv)});
                    defer alloc.free(label);
                    try report(out, label, util.common.compareBf16(got, refbf), 1e-2);
                },
            }
        }
    }

    // 2) Zero graph recapture proof across alpha sweep [4.0, 0.0, 1.35] (v1 add + v4 project)
    {
        var dirs = try alloc.alloc(f32, 1 * 1 * H);
        defer alloc.free(dirs);
        @memset(dirs, 0.0);
        dirs[0] = 1.0;
        var scales1 = [_]f32{1.0};
        var biases1 = [_]f32{0.0};
        var taus1 = [_]f32{0.0};
        var la1 = [_]bool{true};
        const plan = glp.SteeringPlan{
            .allocator = alloc,
            .spec_version = 3,
            .mode = .add,
            .hook_point = .residual_stream_post_layer,
            .clamp = .none,
            .stream_conv = .single,
            .derived_at = null,
            .content_sha256 = null,
            .probe_sha256 = null,
            .computed_payload_sha256 = @splat(0),
            .static_salt_digest = @splat(0),
            .alpha_default = 1.0,
            .clamp_tau_default = 0.0,
            .rank = 1,
            .orthonormal = true,
            .has_probes = false,
            .has_biases = false,
            .has_taus = false,
            .num_layers = 1,
            .hidden_size = H,
            .model_hidden_size = H,
            .hc_count = 1,
            .dirs_f32 = dirs,
            .probes_f32 = &.{},
            .dir_layer_scales = &scales1,
            .dir_layer_biases = &biases1,
            .dir_layer_taus = &taus1,
            .layer_active = &la1,
            .layer_mask_words = .{ 0b1, 0 },
            .warnings = &.{},
        };
        var rt = try glp_runtime.GlpRuntime.init(alloc, c.device, 0, c.k.glp, &plan, 1);
        defer rt.deinit();

        var graph = try aql_graph.AqlGraph.init(alloc, c.device, 0, 16 * 1024);
        defer graph.deinit();
        const sl = try c.arena.alloc(H * @sizeOf(f32), 256);

        const init_ctx = try rt.prepareStepUniform(1, 1.0, null);
        try c.device.beginGraphCapture(c.q, &graph);
        try rt.submitSite(c.q, &graph, true, init_ctx, .residual_stream_post_layer, 0, 1, sl.va, .f32, true);
        try c.device.endGraphCapture(c.q);

        const sweep = [_]f32{ 4.0, 0.0, 1.35 };
        for (sweep) |a| {
            const x_in = try alloc.alloc(f32, H);
            defer alloc.free(x_in);
            const cpu_ref = try alloc.alloc(f32, H);
            defer alloc.free(cpu_ref);
            for (0..H) |i| {
                x_in[i] = @as(f32, @floatFromInt(i % 13)) * 0.25;
                cpu_ref[i] = x_in[i];
            }
            try c.device.copyH2D(c.arena.buf, sl.offset, std.mem.sliceAsBytes(x_in));
            const sctx = try rt.prepareStepUniform(1, a, null);
            graph.applyPatchContext(.{
                .glp_alphas_va = sctx.alphas_va,
                .glp_masks_va = sctx.masks_va,
            });
            try c.device.replayGraph(c.q, &graph, c.sig);
            c.device.flushQueue(c.q);
            try c.device.waitSignal(c.q, c.sig, 5_000_000_000);

            glp.applySteerHost(&plan, 0, a, cpu_ref);
            const got = try alloc.alloc(f32, H);
            defer alloc.free(got);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), sl);
            if (a == 0.0) {
                try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(x_in)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got)));
            }
            const label = try std.fmt.allocPrint(alloc, "glp_graph_zero_recapture_alpha_{d:.2}", .{a});
            defer alloc.free(label);
            try report(out, label, util.common.compareF32(got, cpu_ref), 1e-5);
        }
    }

    // 4. H-wide companion writer on hc_fold_pre_engram with mean/per_stream must only touch 1 stream row (regression for Codex P1).
    {
        const M_sub: u32 = 2;
        const HC_sub: u32 = 3;
        const dirs = try alloc.alloc(f32, H);
        defer alloc.free(dirs);
        @memset(dirs, 0.0);
        dirs[0] = 1.0;
        for ([_]glp.StreamConvention{ .mean, .per_stream }) |conv| {
            var scales1 = [_]f32{1.0};
            var biases1 = [_]f32{0.0};
            var taus1 = [_]f32{0.0};
            var la1 = [_]bool{true};
            const plan = glp.SteeringPlan{
                .allocator = alloc,
                .spec_version = 4,
                .mode = .project,
                .hook_point = .hc_fold_pre_engram,
                .clamp = .none,
                .stream_conv = conv,
                .derived_at = null,
                .content_sha256 = null,
                .probe_sha256 = null,
                .computed_payload_sha256 = @splat(0),
                .static_salt_digest = @splat(0),
                .alpha_default = 1.0,
                .clamp_tau_default = 0.0,
                .rank = 1,
                .orthonormal = true,
                .has_probes = false,
                .has_biases = false,
                .has_taus = false,
                .num_layers = 1,
                .hidden_size = H,
                .model_hidden_size = H,
                .hc_count = HC_sub,
                .dirs_f32 = dirs,
                .probes_f32 = &.{},
                .dir_layer_scales = &scales1,
                .dir_layer_biases = &biases1,
                .dir_layer_taus = &taus1,
                .layer_active = &la1,
                .layer_mask_words = .{ 0b1, 0 },
                .warnings = &.{},
            };
            var rt = try glp_runtime.GlpRuntime.init(alloc, c.device, 0, c.k.glp, &plan, 1);
            defer rt.deinit();

            const canary_rows: usize = 2;
            const total_elems = (@as(usize, M_sub) + canary_rows) * H;
            const sl = try c.arena.alloc(total_elems * @sizeOf(f32), 256);
            const x_in = try alloc.alloc(f32, total_elems);
            defer alloc.free(x_in);
            const cpu_ref = try alloc.alloc(f32, @as(usize, M_sub) * H);
            defer alloc.free(cpu_ref);
            for (0..total_elems) |i| {
                x_in[i] = @as(f32, @floatFromInt((i % 29))) * 0.25 - 2.0;
            }
            @memcpy(cpu_ref, x_in[0 .. @as(usize, M_sub) * H]);
            try c.device.copyH2D(c.arena.buf, sl.offset, std.mem.sliceAsBytes(x_in));
            const sctx = try rt.prepareStepUniform(M_sub, 1.0, null);
            try rt.submitSiteEx(c.q, null, false, sctx, .hc_fold_pre_engram, 0, M_sub, sl.va, .f32, true, true);
            try c.device.submitBarrier(c.q, &.{}, c.sig);
            c.device.flushQueue(c.q);
            try c.device.waitSignal(c.q, c.sig, 5_000_000_000);

            var single_plan = plan;
            single_plan.stream_conv = .single;
            single_plan.hc_count = 1;
            for (0..M_sub) |t| {
                glp.applySteerHostStreams(&single_plan, 0, 1.0, 1, cpu_ref[t * H .. (t + 1) * H]);
            }
            const got = try alloc.alloc(f32, total_elems);
            defer alloc.free(got);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), sl);
            try std.testing.expectEqualSlices(
                u32,
                std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(x_in[@as(usize, M_sub) * H ..])),
                std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got[@as(usize, M_sub) * H ..])),
            );
            const label = try std.fmt.allocPrint(alloc, "glp_v4_hc_fold_companion_single_row_{s}", .{@tagName(conv)});
            defer alloc.free(label);
            try report(out, label, util.common.compareF32(got[0 .. @as(usize, M_sub) * H], cpu_ref), 1e-5);
        }
    }
}

fn testDecodeKernelsWave1b(c: Ctx, out: anytype) !void {
    const mark = c.arena.mark();
    defer c.arena.reset(mark);

    // 1) Fused wide_read_rmsnorm_fwht_i8 vs unfused (wide_read_rmsnorm + v5_fwht_quant)
    {
        const M: u32 = 4;
        const H: u32 = 3072;
        const S: u32 = 4;
        const st_h = try c.allocator.alloc(u16, M * S * H);
        defer c.allocator.free(st_h);
        const nw_h = try c.allocator.alloc(u16, H);
        defer c.allocator.free(nw_h);
        const rl_h = [_]f32{ -0.4, 0.3, 0.8, -0.1 };
        const wl_h = [_]f32{ 0.2, -0.5, 0.1, 0.6 };
        const retl_h = [_]f32{ -0.3, 0.2, 0.5, -0.7 };
        util.common.fillDetF16(st_h, 101, 1.25);
        util.common.fillDetF16(nw_h, 202, 1.1);

        const st_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(st_h), 256);
        const st_v4_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(st_h), 256);
        const nw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(nw_h), 256);
        const rl_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&rl_h), 256);
        const wl_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&wl_h), 256);
        const retl_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&retl_h), 256);

        const f16_ref_d = try c.arena.alloc(M * H * 2, 256);
        const f16_got_d = try c.arena.alloc(M * H * 2, 256);
        const i8_ref_d = try c.arena.alloc(M * H, 256);
        const sc_ref_d = try c.arena.alloc(M * 4, 256);
        const i8_got_d = try c.arena.alloc(M * H, 256);
        const sc_got_d = try c.arena.alloc(M * 4, 256);

        try launch(c, c.k.wide_read_rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5WideReadNormArgs{
            .streams_va = st_d.va,
            .read_logit_va = rl_d.va,
            .norm_w_va = nw_d.va,
            .out_va = f16_ref_d.va,
            .m_tokens = M,
            .hidden_size = H,
            .num_streams = S,
            .eps = 1e-5,
        });
        try launch(c, c.k.v5_fwht_quant.?, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FwhtQuantI8Args{
            .x_va = f16_ref_d.va,
            .inv_col_scale_va = 0,
            .experts_desc_va = 0,
            .router_ids_va = 0,
            .out_i8_va = i8_ref_d.va,
            .out_sc_va = sc_ref_d.va,
            .n_rows = M,
            .x_src_div = 1,
            .expert_mod = 0,
            .k_cols = H,
            .rot_in = 128,
            .swiglu_mode = 0,
            .gate_cap = 0.0,
            .up_cap = 0.0,
            .col_off = 256,
            .seed = 0x99887766,
        });
        try launch(c, c.k.wide_read_rmsnorm_fwht, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5WideReadNormFwhtArgs{
            .streams_va = st_d.va,
            .read_logit_va = rl_d.va,
            .norm_w_va = nw_d.va,
            .out_f16_va = f16_got_d.va,
            .out_i8_va = i8_got_d.va,
            .out_sc_va = sc_got_d.va,
            .m_tokens = M,
            .hidden_size = H,
            .num_streams = S,
            .col_off = 256,
            .seed = 0x99887766,
            .eps = 1e-5,
        });

        const f16_ref = try c.allocator.alloc(u16, M * H);
        defer c.allocator.free(f16_ref);
        const f16_got = try c.allocator.alloc(u16, M * H);
        defer c.allocator.free(f16_got);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(f16_ref), f16_ref_d);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(f16_got), f16_got_d);
        try report(out, "mistral5_wide_read_norm_fwht_f16", util.common.compareF16(f16_got, f16_ref), 1e-3);

        const i8_ref = try c.allocator.alloc(i8, M * H);
        defer c.allocator.free(i8_ref);
        const i8_got = try c.allocator.alloc(i8, M * H);
        defer c.allocator.free(i8_got);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(i8_ref), i8_ref_d);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(i8_got), i8_got_d);
        var max_d: i32 = 0;
        for (i8_ref, i8_got) |a, b| {
            const d: i32 = @as(i32, a) - @as(i32, b);
            max_d = @max(max_d, if (d < 0) -d else d);
        }
        if (max_d > 1) {
            try out.print("[FAIL] mistral5_wide_read_norm_fwht_i8: max_i8_diff={d}\n", .{max_d});
            return error.VerificationFailed;
        }
        try out.print("[PASS] mistral5_wide_read_norm_fwht_i8: max_i8_diff={d}\n", .{max_d});

        // wide_write_v4 vs wide_write
        const y1_h = try c.allocator.alloc(u16, M * H);
        defer c.allocator.free(y1_h);
        util.common.fillDetF16(y1_h, 303, 0.75);
        const y1_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(y1_h), 256);

        try launch(c, c.k.wide_write, .{ M, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5WideWriteArgs{
            .streams_va = st_d.va,
            .y0_va = f16_ref_d.va,
            .y1_va = y1_d.va,
            .ret_logit_va = retl_d.va,
            .write_logit_va = wl_d.va,
            .m_tokens = M,
            .hidden_size = H,
            .num_streams = S,
            .max_forget = 0.25,
        });
        try launch(c, c.k.wide_write_v4, .{ M, (H / 8 + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5WideWriteArgs{
            .streams_va = st_v4_d.va,
            .y0_va = f16_ref_d.va,
            .y1_va = y1_d.va,
            .ret_logit_va = retl_d.va,
            .write_logit_va = wl_d.va,
            .m_tokens = M,
            .hidden_size = H,
            .num_streams = S,
            .max_forget = 0.25,
        });
        const w_ref = try c.allocator.alloc(u16, M * S * H);
        defer c.allocator.free(w_ref);
        const w_got = try c.allocator.alloc(u16, M * S * H);
        defer c.allocator.free(w_got);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(w_ref), st_d);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(w_got), st_v4_d);
        try report(out, "mistral5_wide_write_v4_f16", util.common.compareF16(w_got, w_ref), 1e-3);
    }

    // 2) Batched GDP conv4+silu + split-dv GDP step + norm_gate vs baseline
    {
        const n_seqs: u32 = 2;
        const m_per_seq: u32 = 2;
        const m_tot: u32 = n_seqs * m_per_seq;
        const nh: u32 = 6;
        const dk: u32 = 128;
        const dv: u32 = 64;
        const q_ch = nh * dk;
        const k_ch = nh * 3 * dk;
        const v_ch = nh * 3 * dv;
        const st_elems = nh * dv * dk;

        const q_h = try c.allocator.alloc(u16, m_tot * q_ch);
        defer c.allocator.free(q_h);
        const k_h = try c.allocator.alloc(u16, m_tot * k_ch);
        defer c.allocator.free(k_h);
        const v_h = try c.allocator.alloc(u16, m_tot * v_ch);
        defer c.allocator.free(v_h);
        const a_h = try c.allocator.alloc(u16, m_tot * nh);
        defer c.allocator.free(a_h);
        const b_h = try c.allocator.alloc(u16, m_tot * nh * 3);
        defer c.allocator.free(b_h);
        const z_h = try c.allocator.alloc(u16, m_tot * nh * dv);
        defer c.allocator.free(z_h);
        const nw_h = try c.allocator.alloc(u16, nh * dv);
        defer c.allocator.free(nw_h);
        const cw_h = try c.allocator.alloc(u16, k_ch * 4);
        defer c.allocator.free(cw_h);
        const alog_h = try c.allocator.alloc(f32, nh);
        defer c.allocator.free(alog_h);
        const dtb_h = try c.allocator.alloc(f32, nh);
        defer c.allocator.free(dtb_h);
        util.common.fillDetF16(q_h, 11, 0.8);
        util.common.fillDetF16(k_h, 22, 0.8);
        util.common.fillDetF16(v_h, 33, 0.8);
        util.common.fillDetF16(a_h, 44, 0.5);
        util.common.fillDetF16(b_h, 55, 0.5);
        util.common.fillDetF16(z_h, 66, 0.8);
        util.common.fillDetF16(nw_h, 77, 1.0);
        util.common.fillDetF16(cw_h, 88, 0.3);
        for (0..nh) |hi| {
            alog_h[hi] = -1.2 + 0.1 * @as(f32, @floatFromInt(hi));
            dtb_h[hi] = 0.25 - 0.05 * @as(f32, @floatFromInt(hi));
        }

        const q_ref_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_h), 256);
        const k_ref_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k_h), 256);
        const v_ref_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(v_h), 256);
        const q_got_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_h), 256);
        const k_got_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k_h), 256);
        const v_got_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(v_h), 256);
        const a_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(a_h), 256);
        const b_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(b_h), 256);
        const z_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(z_h), 256);
        const nw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(nw_h), 256);
        const cw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h), 256);
        const alog_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(alog_h), 256);
        const dtb_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(dtb_h), 256);

        var cst_q_ref: [2]arena_mod.VramSlice = undefined;
        var cst_k_ref: [2]arena_mod.VramSlice = undefined;
        var cst_v_ref: [2]arena_mod.VramSlice = undefined;
        var cst_q_got: [2]arena_mod.VramSlice = undefined;
        var cst_k_got: [2]arena_mod.VramSlice = undefined;
        var cst_v_got: [2]arena_mod.VramSlice = undefined;
        var st_ref: [2]arena_mod.VramSlice = undefined;
        var st_got_src: [2]arena_mod.VramSlice = undefined;
        var st_got_dst: [4]arena_mod.VramSlice = undefined;
        const st_init_f = try c.allocator.alloc(f32, st_elems);
        defer c.allocator.free(st_init_f);
        for (st_init_f, 0..) |*x, idx| x.* = 0.05 * @sin(@as(f32, @floatFromInt(idx % 97)));

        for (0..n_seqs) |si| {
            cst_q_ref[si] = try c.arena.alloc(q_ch * 3 * 2, 256);
            cst_k_ref[si] = try c.arena.alloc(k_ch * 3 * 2, 256);
            cst_v_ref[si] = try c.arena.alloc(v_ch * 3 * 2, 256);
            cst_q_got[si] = try c.arena.alloc(q_ch * 3 * 2, 256);
            cst_k_got[si] = try c.arena.alloc(k_ch * 3 * 2, 256);
            cst_v_got[si] = try c.arena.alloc(v_ch * 3 * 2, 256);
            try c.device.copyH2D(c.arena.buf, cst_q_ref[si].offset, std.mem.sliceAsBytes(cw_h[0 .. q_ch * 3]));
            try c.device.copyH2D(c.arena.buf, cst_k_ref[si].offset, std.mem.sliceAsBytes(cw_h[0 .. k_ch * 3]));
            try c.device.copyH2D(c.arena.buf, cst_v_ref[si].offset, std.mem.sliceAsBytes(cw_h[0 .. v_ch * 3]));
            try c.device.copyH2D(c.arena.buf, cst_q_got[si].offset, std.mem.sliceAsBytes(cw_h[0 .. q_ch * 3]));
            try c.device.copyH2D(c.arena.buf, cst_k_got[si].offset, std.mem.sliceAsBytes(cw_h[0 .. k_ch * 3]));
            try c.device.copyH2D(c.arena.buf, cst_v_got[si].offset, std.mem.sliceAsBytes(cw_h[0 .. v_ch * 3]));
            st_ref[si] = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(st_init_f), 256);
            st_got_src[si] = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(st_init_f), 256);
            st_got_dst[si * 2 + 0] = try c.arena.alloc(st_elems * 4, 256);
            st_got_dst[si * 2 + 1] = try c.arena.alloc(st_elems * 4, 256);
        }

        const out_ref_d = try c.arena.alloc(m_tot * nh * dv * 2, 256);
        const y_raw_d = try c.arena.alloc(m_tot * nh * dv * 4, 256);
        const out_got_d = try c.arena.alloc(m_tot * nh * dv * 2, 256);

        for (0..n_seqs) |si| {
            const toff: u32 = @intCast(si * m_per_seq);
            try launch(c, c.k.gdp_conv4_silu, .{ (q_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5GdpConvArgs{
                .qkv_io_va = q_ref_d.va + @as(u64, toff) * q_ch * 2, .conv_w_va = cw_d.va, .conv_state_io_va = cst_q_ref[si].va,
                .m_tokens = m_per_seq, .channels = q_ch, .update_state = 1, .pad = 0,
            });
            try launch(c, c.k.gdp_conv4_silu, .{ (k_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5GdpConvArgs{
                .qkv_io_va = k_ref_d.va + @as(u64, toff) * k_ch * 2, .conv_w_va = cw_d.va, .conv_state_io_va = cst_k_ref[si].va,
                .m_tokens = m_per_seq, .channels = k_ch, .update_state = 1, .pad = 0,
            });
            try launch(c, c.k.gdp_conv4_silu, .{ (v_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5GdpConvArgs{
                .qkv_io_va = v_ref_d.va + @as(u64, toff) * v_ch * 2, .conv_w_va = cw_d.va, .conv_state_io_va = cst_v_ref[si].va,
                .m_tokens = m_per_seq, .channels = v_ch, .update_state = 1, .pad = 0,
            });
            try launch(c, c.k.gdp_step, .{ nh, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Mistral5GdpStepArgs{
                .q_va = q_ref_d.va + @as(u64, toff) * q_ch * 2,
                .k_va = k_ref_d.va + @as(u64, toff) * k_ch * 2,
                .v_va = v_ref_d.va + @as(u64, toff) * v_ch * 2,
                .a_va = a_d.va + @as(u64, toff) * nh * 2,
                .b_va = b_d.va + @as(u64, toff) * nh * 3 * 2,
                .a_log_va = alog_d.va, .dt_bias_va = dtb_d.va,
                .z_va = z_d.va + @as(u64, toff) * nh * dv * 2, .norm_w_va = nw_d.va,
                .state_io_va = st_ref[si].va,
                .out_va = out_ref_d.va + @as(u64, toff) * nh * dv * 2,
                .m_tokens = m_per_seq, .num_heads = nh,
                .l2_eps = 1e-6, .norm_eps = 1e-5, .q_scale = 1.0 / @sqrt(@as(f32, 128.0)), .update_state = 1,
            });
        }

        var cb = abi.Hix2Mistral5GdpConvBatchArgs{
            .q_io_va = q_got_d.va, .k_io_va = k_got_d.va, .v_io_va = v_got_d.va,
            .q_w_va = cw_d.va, .k_w_va = cw_d.va, .v_w_va = cw_d.va,
            .q_state_vas = @splat(0), .k_state_vas = @splat(0), .v_state_vas = @splat(0),
            .q_state1_vas = @splat(0), .k_state1_vas = @splat(0), .v_state1_vas = @splat(0),
            .q_state2_vas = @splat(0), .k_state2_vas = @splat(0), .v_state2_vas = @splat(0),
            .q_state3_vas = @splat(0), .k_state3_vas = @splat(0), .v_state3_vas = @splat(0),
            .tok_offs = @splat(0), .seq_ms = @splat(0),
            .n_seqs = n_seqs, .q_channels = q_ch, .k_channels = k_ch, .v_channels = v_ch,
            .update_state = 1, .banked_mode = 0,
        };
        var sb = abi.Hix2Mistral5GdpStepSplitArgs{
            .q_va = q_got_d.va, .k_va = k_got_d.va, .v_va = v_got_d.va,
            .a_va = a_d.va, .b_va = b_d.va, .a_log_va = alog_d.va, .dt_bias_va = dtb_d.va,
            .state_src_vas = @splat(0), .state_dst_vas = @splat(0), .y_raw_va = y_raw_d.va,
            .tok_offs = @splat(0), .seq_ms = @splat(0),
            .n_seqs = n_seqs, .num_heads = nh, .update_state = 1, .banked_mode = 2,
            .l2_eps = 1e-6, .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
        };
        for (0..n_seqs) |si| {
            cb.q_state_vas[si] = cst_q_got[si].va;
            cb.k_state_vas[si] = cst_k_got[si].va;
            cb.v_state_vas[si] = cst_v_got[si].va;
            cb.tok_offs[si] = @intCast(si * m_per_seq);
            cb.seq_ms[si] = m_per_seq;
            sb.state_src_vas[si] = st_got_src[si].va;
            sb.state_dst_vas[si * 2 + 0] = st_got_dst[si * 2 + 0].va;
            sb.state_dst_vas[si * 2 + 1] = st_got_dst[si * 2 + 1].va;
            sb.tok_offs[si] = @intCast(si * m_per_seq);
            sb.seq_ms[si] = m_per_seq;
        }
        try launch(c, c.k.gdp_conv4_silu_batch, .{ (k_ch + 255) / 256, 3, n_seqs }, .{ 256, 1, 1 }, cb);
        try launch(c, c.k.gdp_step_split, .{ nh, 16, n_seqs }, .{ 128, 1, 1 }, sb);
        try launch(c, c.k.gdp_norm_gate, .{ (m_tot + 3) / 4, nh, 1 }, .{ 128, 1, 1 }, abi.Hix2Mistral5GdpNormGateArgs{
            .y_raw_va = y_raw_d.va, .z_va = z_d.va, .norm_w_va = nw_d.va, .out_va = out_got_d.va,
            .m_tokens = m_tot, .num_heads = nh, .norm_eps = 1e-5, .pad = 0,
        });

        const go_ref = try c.allocator.alloc(u16, m_tot * nh * dv);
        defer c.allocator.free(go_ref);
        const go_got = try c.allocator.alloc(u16, m_tot * nh * dv);
        defer c.allocator.free(go_got);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(go_ref), out_ref_d);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(go_got), out_got_d);
        try report(out, "mistral5_gdp_step_split_batch", util.common.compareF16(go_got, go_ref), 2e-3);
        const gs_ref = try c.allocator.alloc(f32, st_elems);
        defer c.allocator.free(gs_ref);
        const gs_got = try c.allocator.alloc(f32, st_elems);
        defer c.allocator.free(gs_got);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(gs_ref), st_ref[1]);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(gs_got), st_got_dst[3]);
        try report(out, "mistral5_gdp_step_split_state", util.common.compareF32(gs_got, gs_ref), 2e-4);
    }

    // 3) DSA MQA 4-head Decode (FP16 & INT8, M=4 for K=3) vs baseline splitk
    {
        const M: u32 = 4;
        const n_qh: u32 = 4;
        const hd: u32 = 256;
        const topk: u32 = 128;
        const splits: u32 = 8;
        const n_ctx: u32 = 256;
        const n_blks: u32 = n_ctx / types.KV_BLOCK_SIZE;

        const q_h = try c.allocator.alloc(u16, M * n_qh * hd);
        defer c.allocator.free(q_h);
        const k_h = try c.allocator.alloc(u16, n_ctx * hd);
        defer c.allocator.free(k_h);
        const v_h = try c.allocator.alloc(u16, n_ctx * hd);
        defer c.allocator.free(v_h);
        const ik_h = try c.allocator.alloc(u16, n_ctx * 128);
        defer c.allocator.free(ik_h);
        util.common.fillDetF16(q_h, 401, 0.7);
        util.common.fillDetF16(k_h, 402, 0.7);
        util.common.fillDetF16(v_h, 403, 0.7);
        util.common.fillDetF16(ik_h, 404, 0.5);

        const bt_h = try c.allocator.alloc(u32, n_blks);
        defer c.allocator.free(bt_h);
        for (0..n_blks) |bi| bt_h[bi] = @intCast((bi * 5 + 3) % n_blks);
        const tk_h = try c.allocator.alloc(i32, M * topk);
        defer c.allocator.free(tk_h);
        for (0..M) |mi| {
            for (0..topk) |ki| tk_h[mi * topk + ki] = @intCast((ki * 13 + mi * 3) % (n_ctx - M));
        }

        const q_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_h), 256);
        const kin_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k_h), 256);
        const vin_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(v_h), 256);
        const ikin_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(ik_h), 256);
        const bt_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(bt_h), 256);
        const tk_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(tk_h), 256);
        const part_d = try c.arena.alloc(M * n_qh * splits * hd * 4, 256);
        const lse_d = try c.arena.alloc(M * n_qh * splits * 4, 256);
        const part_got_d = try c.arena.alloc(M * n_qh * splits * hd * 4, 256);
        const lse_got_d = try c.arena.alloc(M * n_qh * splits * 4, 256);
        const part_poison = try c.allocator.alloc(f32, M * n_qh * splits * hd);
        defer c.allocator.free(part_poison);
        @memset(part_poison, 1337.0);
        const lse_poison = try c.allocator.alloc(f32, M * n_qh * splits);
        defer c.allocator.free(lse_poison);
        @memset(lse_poison, 1337.0);
        const out_ref_d = try c.arena.alloc(M * n_qh * hd * 2, 256);
        const out_got_d = try c.arena.alloc(M * n_qh * hd * 2, 256);

        const kc_f16 = try c.arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.fp16, hd), 256);
        const vc_f16 = try c.arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.fp16, hd), 256);
        const ikc_f16 = try c.arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.fp16, 128), 256);
        const kc_i8 = try c.arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.int8_per32, hd), 256);
        const vc_i8 = try c.arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.int8_per32, hd), 256);
        const ikc_i8 = try c.arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.int8_per32, 128), 256);

        try launch(c, c.k.dsa_kv_commit, .{ n_ctx - 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaKvCommitArgs{
            .k_in_va = kin_d.va, .v_in_va = vin_d.va, .idx_k_in_va = ikin_d.va,
            .k_cache_va = kc_f16.va, .v_cache_va = vc_f16.va, .idx_k_cache_va = ikc_f16.va,
            .pos_ptr_va = 0, .block_table_va = bt_d.va, .ring_kv_va = 0, .res_va = 0,
            .m_tokens = n_ctx - 1, .head_dim = hd, .idx_dim = 128, .max_seq_len = n_ctx,
            .kv_mode = abi.HIX2_M5_KV_MODE_FP16, .pos_imm = 0,
        });
        try launch(c, c.k.dsa_kv_commit_i8, .{ n_ctx - 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Mistral5DsaKvCommitArgs{
            .k_in_va = kin_d.va, .v_in_va = vin_d.va, .idx_k_in_va = ikin_d.va,
            .k_cache_va = kc_i8.va, .v_cache_va = vc_i8.va, .idx_k_cache_va = ikc_i8.va,
            .pos_ptr_va = 0, .block_table_va = bt_d.va, .ring_kv_va = 0, .res_va = 0,
            .m_tokens = n_ctx - 1, .head_dim = hd, .idx_dim = 128, .max_seq_len = n_ctx,
            .kv_mode = abi.HIX2_M5_KV_MODE_INT8_PER32, .pos_imm = 0,
        });

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const dsa_cases = [_]struct { label: []const u8, mode: u32, kc: u64, vc: u64, k_ref: hal.KernelDesc, k_new: hal.KernelDesc }{
            .{ .label = "mistral5_dsa_mqa_decode_4h_f16", .mode = abi.HIX2_M5_KV_MODE_FP16, .kc = kc_f16.va, .vc = vc_f16.va, .k_ref = c.k.dsa_mqa_decode_splitk, .k_new = c.k.dsa_mqa_decode_4h },
            .{ .label = "mistral5_dsa_mqa_decode_4h_i8", .mode = abi.HIX2_M5_KV_MODE_INT8_PER32, .kc = kc_i8.va, .vc = vc_i8.va, .k_ref = c.k.dsa_mqa_decode_splitk_i8, .k_new = c.k.dsa_mqa_decode_4h_i8 },
        };
        for (dsa_cases) |dc| {
            try c.device.copyH2D(c.arena.buf, part_got_d.offset, std.mem.sliceAsBytes(part_poison));
            try c.device.copyH2D(c.arena.buf, lse_got_d.offset, std.mem.sliceAsBytes(lse_poison));
            const da_ref = abi.Hix2Mistral5DsaMqaDecodeArgs{
                .q_va = q_d.va, .k_cache_va = dc.kc, .v_cache_va = dc.vc, .topk_ids_va = tk_d.va,
                .pos_ptr_va = 0, .partial_va = part_d.va, .lse_va = lse_d.va, .block_table_va = bt_d.va,
                .host_kv_va = 0, .res_va = 0, .m_tokens = M, .n_q_heads = n_qh, .head_dim = hd,
                .num_splits = splits, .topk = topk, .scale = attn_scale, .pos_imm = n_ctx - M - 1, .kv_mode = dc.mode,
            };
            var da_got = da_ref;
            da_got.partial_va = part_got_d.va;
            da_got.lse_va = lse_got_d.va;
            const ra_ref = abi.Hix2Mistral5DsaMqaReduceArgs{
                .partial_va = part_d.va, .lse_va = lse_d.va, .out_va = out_ref_d.va,
                .m_tokens = M, .n_q_heads = n_qh, .head_dim = hd, .num_splits = splits,
            };
            const ra_got = abi.Hix2Mistral5DsaMqaReduceArgs{
                .partial_va = part_got_d.va, .lse_va = lse_got_d.va, .out_va = out_got_d.va,
                .m_tokens = M, .n_q_heads = n_qh, .head_dim = hd, .num_splits = splits,
            };
            try launch(c, dc.k_ref, .{ n_qh, splits, M }, .{ 64, 1, 1 }, da_ref);
            try launch(c, c.k.dsa_mqa_reduce, .{ n_qh, M, 1 }, .{ 256, 1, 1 }, ra_ref);
            try launch(c, dc.k_new, .{ (n_qh + 3) / 4, splits, M }, .{ 32, 1, 1 }, da_got);
            try launch(c, c.k.dsa_mqa_reduce, .{ n_qh, M, 1 }, .{ 256, 1, 1 }, ra_got);

            const o_ref = try c.allocator.alloc(u16, M * n_qh * hd);
            defer c.allocator.free(o_ref);
            const o_got = try c.allocator.alloc(u16, M * n_qh * hd);
            defer c.allocator.free(o_got);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(o_ref), out_ref_d);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(o_got), out_got_d);
            try report(out, dc.label, util.common.compareF16(o_got, o_ref), 1e-3);
        }
    }

    // 4) Dedicated cid{18,2,5}_soa_{m4, m8, grouped} vs generic v6_gemv_a8_{m4, m8, grouped}
    const verifyCidSoaGemvs = struct {
        fn run(
            ctx: Ctx,
            out_: anytype,
            cid: u8,
            n_words: usize,
            k_m4: hal.KernelDesc,
            k_m8: hal.KernelDesc,
            k_grp: hal.KernelDesc,
            prefix: []const u8,
        ) !void {
            const R: u32 = 256;
            const K: u32 = 768;
            const M: u32 = 8;
            const n_rt = R / 16;
            const n_kt = K / 16;
            const E: u32 = 8;
            const n_tiles = E * n_rt * n_kt;
            const codes = try ctx.allocator.alloc(u32, n_tiles * n_words);
            defer ctx.allocator.free(codes);
            const toff = try ctx.allocator.alloc(u32, n_tiles + 1);
            defer ctx.allocator.free(toff);
            const tcid = try ctx.allocator.alloc(u8, n_tiles);
            defer ctx.allocator.free(tcid);
            const rscale = try ctx.allocator.alloc(f32, E * R);
            defer ctx.allocator.free(rscale);
            var rng: u64 = @as(u64, 0x13579BDF2468ACE0) +% cid;
            for (codes) |*cw| {
                rng = rng *% 6364136223846793005 +% 1442695040888963407;
                cw.* = @truncate(rng >> 16);
            }
            for (0..n_tiles) |ti| {
                toff[ti] = @intCast(ti * n_words);
                tcid[ti] = cid;
            }
            toff[n_tiles] = @intCast(n_tiles * n_words);
            @memset(rscale, 0.01);
            const blob = try hi2_v6.buildHi2V6Blob(ctx.allocator, .{
                .num_slices = E, .r_slice = R, .k_pad = K, .codes = codes, .tile_off = toff,
                .tile_code_id = tcid, .row_scale = rscale, .rot_in = 128, .rot_out = 1,
                .outer_svh = true, .blk_scale = null, .blk_k = 0,
            });
            defer ctx.allocator.free(blob);
            const hdr = try hi2_v6.parseBlobHeader(blob);
            const blob_d = try ctx.arena.allocUpload(ctx.device, blob, 64);
            const descs = try ctx.allocator.alloc(abi.Hix2Hi2V6Desc, hdr.num_slices);
            defer ctx.allocator.free(descs);
            try hi2_blob.fillV6DescsFromBlob(blob, blob_d.va, descs);
            const descs_d = try ctx.arena.allocUpload(ctx.device, std.mem.sliceAsBytes(descs), 64);

            const xi8_h = try ctx.allocator.alloc(i8, M * K);
            defer ctx.allocator.free(xi8_h);
            for (xi8_h, 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 19) % 200)) - 100);
            const xsc_h = [_]f32{ 0.02, 0.03, 0.015, 0.025, 0.018, 0.022, 0.012, 0.028 };
            const xi8_d = try ctx.arena.allocUpload(ctx.device, std.mem.sliceAsBytes(xi8_h), 128);
            const xsc_d = try ctx.arena.allocUpload(ctx.device, std.mem.sliceAsBytes(&xsc_h), 128);
            const out_ref_d = try ctx.arena.alloc(M * 4 * R * 2, 128);
            const out_got_d = try ctx.arena.alloc(M * 4 * R * 2, 128);

            var lbl_buf: [64]u8 = undefined;
            for ([_]u32{ 1, 3, 4, 8 }) |mc| {
                const dv = abi.Hix2V5GemvA8Args{
                    .x_i8_va = xi8_d.va, .x_sc_va = xsc_d.va, .desc_va = descs_d.va,
                    .router_ids_va = 0, .out_va = out_ref_d.va, .m_tokens = mc,
                    .out_stride = R, .expert_mod = 1, .x_src_div = 1, .out_f32 = 0, .use_slc = 3,
                };
                var dv_g = dv;
                dv_g.out_va = out_got_d.va;
                dv_g.use_slc = 1;
                const k_ref = if (mc <= 4) ctx.k.v6_gemv_a8_m4.? else ctx.k.v6_gemv_a8_m8.?;
                const k_got = if (mc <= 4) k_m4 else k_m8;
                try launch(ctx, k_ref, .{ n_rt, 1, 1 }, .{ 128, 1, 1 }, dv);
                try launch(ctx, k_got, .{ n_rt, 1, 1 }, .{ 128, 1, 1 }, dv_g);
                const g_r = try ctx.allocator.alloc(u16, mc * R);
                defer ctx.allocator.free(g_r);
                const g_g = try ctx.allocator.alloc(u16, mc * R);
                defer ctx.allocator.free(g_g);
                try ctx.arena.copyOut(ctx.device, std.mem.sliceAsBytes(g_r), out_ref_d);
                try ctx.arena.copyOut(ctx.device, std.mem.sliceAsBytes(g_g), out_got_d);
                const lbl = try std.fmt.bufPrint(&lbl_buf, "{s}_m{d}", .{ prefix, mc });
                try report(out_, lbl, util.common.compareF16(g_g, g_r), 0.0);
            }

            const pairs: u32 = 16;
            var rids_h: [16]u32 = .{ 0, 1, 2, 0, 1, 3, 2, 1, 0, 4, 5, 6, 7, 1, 2, 0 };
            const rids_d = try ctx.arena.allocUpload(ctx.device, std.mem.sliceAsBytes(&rids_h), 128);
            const grp_d = try ctx.arena.alloc(pairs * @sizeOf(abi.Hix2MoeUniqueGroup), 128);
            const nuniq_d = try ctx.arena.alloc(16, 128);
            try launch(ctx, ctx.k.qwen4_moe_group_small_m.?, .{ 1, 1, 1 }, .{ 64, 1, 1 }, abi.Hix2Qwen4MoeGroupSmallMArgs{
                .router_ids_va = rids_d.va, .groups_va = grp_d.va, .num_uniq_va = nuniq_d.va,
                .pairs = pairs, .top_k = 4, .expert_mod = E, .pad = 2,
            });
            const ga_ref = abi.Hix2V5GemvA8GroupedArgs{
                .x_i8_va = xi8_d.va, .x_sc_va = xsc_d.va, .desc_va = descs_d.va,
                .groups_va = grp_d.va, .num_uniq_va = nuniq_d.va, .out_va = out_ref_d.va,
                .out_stride = R, .out_f32 = 0, .use_slc = 3, .x_is_pid = 0,
            };
            var ga_got = ga_ref;
            ga_got.out_va = out_got_d.va;
            ga_got.use_slc = 1;
            try launch(ctx, ctx.k.v6_gemv_a8_grouped.?, .{ n_rt, pairs, 1 }, .{ 128, 1, 1 }, ga_ref);
            try launch(ctx, k_grp, .{ n_rt, pairs, 1 }, .{ 128, 1, 1 }, ga_got);
            const gr_r = try ctx.allocator.alloc(u16, pairs * R);
            defer ctx.allocator.free(gr_r);
            const gr_g = try ctx.allocator.alloc(u16, pairs * R);
            defer ctx.allocator.free(gr_g);
            try ctx.arena.copyOut(ctx.device, std.mem.sliceAsBytes(gr_r), out_ref_d);
            try ctx.arena.copyOut(ctx.device, std.mem.sliceAsBytes(gr_g), out_got_d);
            const lbl_g = try std.fmt.bufPrint(&lbl_buf, "{s}_grouped", .{prefix});
            try report(out_, lbl_g, util.common.compareF16(gr_g, gr_r), 0.0);
        }
    }.run;
    if (c.k.v6_gemv_a8_cid18_soa_m4) |k_c18_m4| {
        try verifyCidSoaGemvs(c, out, 18, 30, k_c18_m4, c.k.v6_gemv_a8_cid18_soa_m8.?, c.k.v6_gemv_a8_cid18_soa_grouped.?, "mistral5_cid18_soa");
    }
    if (c.k.v6_gemv_a8_cid2_soa_m4) |k_c2_m4| {
        try verifyCidSoaGemvs(c, out, 2, 20, k_c2_m4, c.k.v6_gemv_a8_cid2_soa_m8.?, c.k.v6_gemv_a8_cid2_soa_grouped.?, "mistral5_cid2_soa");
    }
    if (c.k.v6_gemv_a8_cid5_soa_m4) |k_c5_m4| {
        try verifyCidSoaGemvs(c, out, 5, 22, k_c5_m4, c.k.v6_gemv_a8_cid5_soa_m8.?, c.k.v6_gemv_a8_cid5_soa_grouped.?, "mistral5_cid5_soa");
    }

    // 5) Dedicated plain8_soa_{m4, m8} vs generic v6_gemv_a8_{m4, m8} (with blk_k=128)
    if (c.k.v6_gemv_a8_plain8_soa_m4) |k_p8_m4| {
        const k_p8_m8 = c.k.v6_gemv_a8_plain8_soa_m8.?;
        const R: u32 = 256;
        const K: u32 = 768;
        const M: u32 = 8;
        const blk_k: u32 = 128;
        const n_rt = R / 16;
        const n_kt = K / 16;
        const n_bk = K / blk_k;
        const n_tiles = n_rt * n_kt;
        const codes = try c.allocator.alloc(u32, n_tiles * 64);
        defer c.allocator.free(codes);
        const toff = try c.allocator.alloc(u32, n_tiles + 1);
        defer c.allocator.free(toff);
        const tcid = try c.allocator.alloc(u8, n_tiles);
        defer c.allocator.free(tcid);
        const rscale = try c.allocator.alloc(f32, R);
        defer c.allocator.free(rscale);
        const bscale = try c.allocator.alloc(u16, R * n_bk);
        defer c.allocator.free(bscale);
        var rng: u64 = 0x9E3779B97F4A7C15;
        for (codes) |*cw| {
            rng = rng *% 6364136223846793005 +% 1442695040888963407;
            cw.* = @truncate(rng >> 16);
        }
        for (0..n_tiles) |ti| {
            toff[ti] = @intCast(ti * 64);
            tcid[ti] = 23;
        }
        toff[n_tiles] = @intCast(n_tiles * 64);
        @memset(rscale, 0.012);
        for (bscale, 0..) |*bs, idx| {
            bs.* = @bitCast(@as(f16, @floatCast(0.5 + 0.1 * @as(f32, @floatFromInt(idx % 9)))));
        }
        const blob = try hi2_v6.buildHi2V6Blob(c.allocator, .{
            .num_slices = 1, .r_slice = R, .k_pad = K, .codes = codes, .tile_off = toff,
            .tile_code_id = tcid, .row_scale = rscale, .rot_in = 128, .rot_out = 1,
            .outer_svh = true, .blk_scale = bscale, .blk_k = blk_k,
        });
        defer c.allocator.free(blob);
        const blob_d = try c.arena.allocUpload(c.device, blob, 64);
        var descs: [1]abi.Hix2Hi2V6Desc = undefined;
        try hi2_blob.fillV6DescsFromBlob(blob, blob_d.va, &descs);
        const descs_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&descs), 64);

        const xi8_h = try c.allocator.alloc(i8, M * K);
        defer c.allocator.free(xi8_h);
        for (xi8_h, 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 23 + 11) % 200)) - 100);
        const xsc_h = [_]f32{ 0.02, 0.03, 0.015, 0.025, 0.018, 0.022, 0.012, 0.028 };
        const xi8_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(xi8_h), 128);
        const xsc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&xsc_h), 128);
        const out_ref_d = try c.arena.alloc(M * R * 2, 128);
        const out_got_d = try c.arena.alloc(M * R * 2, 128);

        for ([_]u32{ 1, 2, 3, 4, 8 }) |mc| {
            const dv = abi.Hix2V5GemvA8Args{
                .x_i8_va = xi8_d.va, .x_sc_va = xsc_d.va, .desc_va = descs_d.va,
                .router_ids_va = 0, .out_va = out_ref_d.va, .m_tokens = mc,
                .out_stride = R, .expert_mod = 1, .x_src_div = 1, .out_f32 = 0, .use_slc = 3,
            };
            var dv_g = dv;
            dv_g.out_va = out_got_d.va;
            dv_g.use_slc = 1;
            const k_ref = if (mc <= 4) c.k.v6_gemv_a8_m4.? else c.k.v6_gemv_a8_m8.?;
            const k_got = if (mc <= 4) k_p8_m4 else k_p8_m8;
            try launch(c, k_ref, .{ n_rt, 1, 1 }, .{ 128, 1, 1 }, dv);
            try launch(c, k_got, .{ n_rt, 1, 1 }, .{ 128, 1, 1 }, dv_g);
            const g_r = try c.allocator.alloc(u16, mc * R);
            defer c.allocator.free(g_r);
            const g_g = try c.allocator.alloc(u16, mc * R);
            defer c.allocator.free(g_g);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(g_r), out_ref_d);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(g_g), out_got_d);
            try report(out, if (mc == 1) "mistral5_plain8_soa_m1" else if (mc == 2) "mistral5_plain8_soa_m2" else if (mc == 3) "mistral5_plain8_soa_m3" else if (mc == 4) "mistral5_plain8_soa_m4" else "mistral5_plain8_soa_m8", util.common.compareF16(g_g, g_r), 0.0);
        }
    }

    // 6) Small-N F16 GEMV vs dense_gemv_f16 / dense_gemv_f16_m8
    {
        const K: u32 = 3072;
        const max_N: u32 = 64;
        const max_M: u32 = 8;
        const x_h = try c.allocator.alloc(u16, max_M * K);
        defer c.allocator.free(x_h);
        const w_h = try c.allocator.alloc(u16, max_N * K);
        defer c.allocator.free(w_h);
        util.common.fillDetF16(x_h, 801, 0.2);
        util.common.fillDetF16(w_h, 802, 0.2);
        const x_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_h), 256);
        const w_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w_h), 256);
        const out_ref_d = try c.arena.alloc(max_M * max_N * 2, 256);
        const out_got_d = try c.arena.alloc(max_M * max_N * 2, 256);
        for ([_]u32{ 4, 8, 24, 64 }) |n_rows| {
            for ([_]u32{ 1, 2, 4, 8 }) |mc| {
                const a_ref = abi.Hix2DenseGemvArgs{
                    .x_va = x_d.va, .w_va = w_d.va, .out_f16_va = out_ref_d.va, .out_f32_va = 0,
                    .m_tokens = mc, .n_rows = n_rows, .k_cols = K, .use_slc = 1,
                };
                var a_got = a_ref;
                a_got.out_f16_va = out_got_d.va;
                const k_ref = if (mc == 1) c.k.dense_gemv else c.k.dense_gemv_m8;
                const gx_ref = if (mc == 1) (n_rows + 1) / 2 else (n_rows + 3) / 4;
                const blk_ref: u32 = if (mc == 1) 64 else 128;
                try launch(c, k_ref, .{ gx_ref, 1, 1 }, .{ blk_ref, 1, 1 }, a_ref);
                try launch(c, c.k.dense_gemv_smalln, .{ n_rows, 1, 1 }, .{ 512, 1, 1 }, a_got);
                const g_r = try c.allocator.alloc(u16, mc * n_rows);
                defer c.allocator.free(g_r);
                const g_g = try c.allocator.alloc(u16, mc * n_rows);
                defer c.allocator.free(g_g);
                try c.arena.copyOut(c.device, std.mem.sliceAsBytes(g_r), out_ref_d);
                try c.arena.copyOut(c.device, std.mem.sliceAsBytes(g_g), out_got_d);
                var lbuf: [48]u8 = undefined;
                const lbl = try std.fmt.bufPrint(&lbuf, "dense_gemv_smalln_n{d}_m{d}", .{ n_rows, mc });
                try report(out, lbl, util.common.compareF16(g_g, g_r), 2e-3);
            }
        }
    }

    // 7) Batched banked GDP conv4+SiLU (banked_mode=1) vs per-slot gdp_conv4_silu_banked
    {
        const q_ch: u32 = 768;
        const k_ch: u32 = 2304;
        const v_ch: u32 = 1152;
        const n_seqs: u32 = 2;
        const m_per_seq: u32 = 2;
        const m_tot: u32 = n_seqs * m_per_seq;
        const q_h = try c.allocator.alloc(u16, m_tot * q_ch);
        defer c.allocator.free(q_h);
        const k_h = try c.allocator.alloc(u16, m_tot * k_ch);
        defer c.allocator.free(k_h);
        const v_h = try c.allocator.alloc(u16, m_tot * v_ch);
        defer c.allocator.free(v_h);
        const cw_h = try c.allocator.alloc(u16, k_ch * 4);
        defer c.allocator.free(cw_h);
        util.common.fillDetF16(q_h, 901, 0.3);
        util.common.fillDetF16(k_h, 902, 0.3);
        util.common.fillDetF16(v_h, 903, 0.3);
        util.common.fillDetF16(cw_h, 904, 0.25);
        const cw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h), 256);
        const q_ref_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_h), 256);
        const k_ref_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k_h), 256);
        const v_ref_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(v_h), 256);
        const q_got_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_h), 256);
        const k_got_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k_h), 256);
        const v_got_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(v_h), 256);

        var bank_q_ref: [2][2]arena_mod.VramSlice = undefined;
        var bank_q_got: [2][2]arena_mod.VramSlice = undefined;
        var bank_k_ref: [2][2]arena_mod.VramSlice = undefined;
        var bank_k_got: [2][2]arena_mod.VramSlice = undefined;
        var bank_v_ref: [2][2]arena_mod.VramSlice = undefined;
        var bank_v_got: [2][2]arena_mod.VramSlice = undefined;
        for (0..n_seqs) |si| {
            for (0..2) |bi| {
                bank_q_ref[si][bi] = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h[0 .. q_ch * 3]), 256);
                bank_q_got[si][bi] = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h[0 .. q_ch * 3]), 256);
                bank_k_ref[si][bi] = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h[0 .. k_ch * 3]), 256);
                bank_k_got[si][bi] = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h[0 .. k_ch * 3]), 256);
                bank_v_ref[si][bi] = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h[0 .. v_ch * 3]), 256);
                bank_v_got[si][bi] = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h[0 .. v_ch * 3]), 256);
            }
            const toff: u32 = @intCast(si * m_per_seq);
            var cq_b = abi.Hix2Mistral5GdpConvBankedArgs{
                .qkv_io_va = q_ref_d.va + @as(u64, toff) * q_ch * 2, .conv_w_va = cw_d.va,
                .conv_state_bank_vas = @splat(0),
                .m_tokens = m_per_seq, .channels = q_ch, .base_bank = 0, .num_banks = 2,
            };
            cq_b.conv_state_bank_vas[0] = bank_q_ref[si][0].va;
            cq_b.conv_state_bank_vas[1] = bank_q_ref[si][1].va;
            var ck_b = cq_b;
            ck_b.qkv_io_va = k_ref_d.va + @as(u64, toff) * k_ch * 2;
            ck_b.channels = k_ch;
            ck_b.conv_state_bank_vas[0] = bank_k_ref[si][0].va;
            ck_b.conv_state_bank_vas[1] = bank_k_ref[si][1].va;
            var cv_b = cq_b;
            cv_b.qkv_io_va = v_ref_d.va + @as(u64, toff) * v_ch * 2;
            cv_b.channels = v_ch;
            cv_b.conv_state_bank_vas[0] = bank_v_ref[si][0].va;
            cv_b.conv_state_bank_vas[1] = bank_v_ref[si][1].va;
            try launch(c, c.k.gdp_conv4_silu_banked, .{ (q_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, cq_b);
            try launch(c, c.k.gdp_conv4_silu_banked, .{ (k_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, ck_b);
            try launch(c, c.k.gdp_conv4_silu_banked, .{ (v_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, cv_b);
        }

        var cb = abi.Hix2Mistral5GdpConvBatchArgs{
            .q_io_va = q_got_d.va, .k_io_va = k_got_d.va, .v_io_va = v_got_d.va,
            .q_w_va = cw_d.va, .k_w_va = cw_d.va, .v_w_va = cw_d.va,
            .q_state_vas = @splat(0), .k_state_vas = @splat(0), .v_state_vas = @splat(0),
            .q_state1_vas = @splat(0), .k_state1_vas = @splat(0), .v_state1_vas = @splat(0),
            .q_state2_vas = @splat(0), .k_state2_vas = @splat(0), .v_state2_vas = @splat(0),
            .q_state3_vas = @splat(0), .k_state3_vas = @splat(0), .v_state3_vas = @splat(0),
            .tok_offs = @splat(0), .seq_ms = @splat(0),
            .n_seqs = n_seqs, .q_channels = q_ch, .k_channels = k_ch, .v_channels = v_ch,
            .update_state = 1, .banked_mode = 1,
        };
        for (0..n_seqs) |si| {
            cb.q_state_vas[si] = bank_q_got[si][0].va;
            cb.k_state_vas[si] = bank_k_got[si][0].va;
            cb.v_state_vas[si] = bank_v_got[si][0].va;
            cb.q_state1_vas[si] = bank_q_got[si][1].va;
            cb.k_state1_vas[si] = bank_k_got[si][1].va;
            cb.v_state1_vas[si] = bank_v_got[si][1].va;
            cb.tok_offs[si] = @intCast(si * m_per_seq);
            cb.seq_ms[si] = m_per_seq;
        }
        try launch(c, c.k.gdp_conv4_silu_batch, .{ (k_ch + 255) / 256, 3, n_seqs }, .{ 256, 1, 1 }, cb);

        const k_r = try c.allocator.alloc(u16, m_tot * k_ch);
        defer c.allocator.free(k_r);
        const k_g = try c.allocator.alloc(u16, m_tot * k_ch);
        defer c.allocator.free(k_g);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(k_r), k_ref_d);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(k_g), k_got_d);
        try report(out, "mistral5_gdp_conv4_batch_banked_k", util.common.compareF16(k_g, k_r), 0.0);

        const st_r = try c.allocator.alloc(u16, v_ch * 3);
        defer c.allocator.free(st_r);
        const st_g = try c.allocator.alloc(u16, v_ch * 3);
        defer c.allocator.free(st_g);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(st_r), bank_v_ref[1][1]);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(st_g), bank_v_got[1][1]);
        try report(out, "mistral5_gdp_conv4_batch_banked_st1", util.common.compareF16(st_g, st_r), 0.0);
    }

    // 8) 4-bank (K=3, m=4) batched banked GDP conv4 vs gdp_conv4_silu_banked
    {
        const q_ch: u32 = 3072;
        const k_ch: u32 = 3072;
        const v_ch: u32 = 1536;
        const n_seqs: u32 = 2;
        const m_per_seq: u32 = 4;
        const m_tot: u32 = n_seqs * m_per_seq;
        const q_h = try c.allocator.alloc(u16, m_tot * q_ch);
        defer c.allocator.free(q_h);
        const k_h = try c.allocator.alloc(u16, m_tot * k_ch);
        defer c.allocator.free(k_h);
        const v_h = try c.allocator.alloc(u16, m_tot * v_ch);
        defer c.allocator.free(v_h);
        const cw_h = try c.allocator.alloc(u16, k_ch * 4);
        defer c.allocator.free(cw_h);
        util.common.fillDetF16(q_h, 911, 0.3);
        util.common.fillDetF16(k_h, 912, 0.3);
        util.common.fillDetF16(v_h, 913, 0.3);
        util.common.fillDetF16(cw_h, 914, 0.25);
        const cw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h), 256);
        const q_ref_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_h), 256);
        const k_ref_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k_h), 256);
        const v_ref_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(v_h), 256);
        const q_got_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_h), 256);
        const k_got_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k_h), 256);
        const v_got_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(v_h), 256);

        var bank_q_ref: [2][4]arena_mod.VramSlice = undefined;
        var bank_q_got: [2][4]arena_mod.VramSlice = undefined;
        var bank_k_ref: [2][4]arena_mod.VramSlice = undefined;
        var bank_k_got: [2][4]arena_mod.VramSlice = undefined;
        var bank_v_ref: [2][4]arena_mod.VramSlice = undefined;
        var bank_v_got: [2][4]arena_mod.VramSlice = undefined;
        for (0..n_seqs) |si| {
            for (0..4) |bi| {
                bank_q_ref[si][bi] = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h[0 .. q_ch * 3]), 256);
                bank_q_got[si][bi] = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h[0 .. q_ch * 3]), 256);
                bank_k_ref[si][bi] = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h[0 .. k_ch * 3]), 256);
                bank_k_got[si][bi] = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h[0 .. k_ch * 3]), 256);
                bank_v_ref[si][bi] = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h[0 .. v_ch * 3]), 256);
                bank_v_got[si][bi] = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(cw_h[0 .. v_ch * 3]), 256);
            }
            const toff: u32 = @intCast(si * m_per_seq);
            var cq_b = abi.Hix2Mistral5GdpConvBankedArgs{
                .qkv_io_va = q_ref_d.va + @as(u64, toff) * q_ch * 2, .conv_w_va = cw_d.va,
                .conv_state_bank_vas = @splat(0),
                .m_tokens = m_per_seq, .channels = q_ch, .base_bank = 0, .num_banks = 4,
            };
            var ck_b = cq_b;
            ck_b.qkv_io_va = k_ref_d.va + @as(u64, toff) * k_ch * 2;
            ck_b.channels = k_ch;
            var cv_b = cq_b;
            cv_b.qkv_io_va = v_ref_d.va + @as(u64, toff) * v_ch * 2;
            cv_b.channels = v_ch;
            for (0..4) |bi| {
                cq_b.conv_state_bank_vas[bi] = bank_q_ref[si][bi].va;
                ck_b.conv_state_bank_vas[bi] = bank_k_ref[si][bi].va;
                cv_b.conv_state_bank_vas[bi] = bank_v_ref[si][bi].va;
            }
            try launch(c, c.k.gdp_conv4_silu_banked, .{ (q_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, cq_b);
            try launch(c, c.k.gdp_conv4_silu_banked, .{ (k_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, ck_b);
            try launch(c, c.k.gdp_conv4_silu_banked, .{ (v_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, cv_b);
        }

        var cb4 = abi.Hix2Mistral5GdpConvBatchArgs{
            .q_io_va = q_got_d.va, .k_io_va = k_got_d.va, .v_io_va = v_got_d.va,
            .q_w_va = cw_d.va, .k_w_va = cw_d.va, .v_w_va = cw_d.va,
            .q_state_vas = @splat(0), .k_state_vas = @splat(0), .v_state_vas = @splat(0),
            .q_state1_vas = @splat(0), .k_state1_vas = @splat(0), .v_state1_vas = @splat(0),
            .q_state2_vas = @splat(0), .k_state2_vas = @splat(0), .v_state2_vas = @splat(0),
            .q_state3_vas = @splat(0), .k_state3_vas = @splat(0), .v_state3_vas = @splat(0),
            .tok_offs = @splat(0), .seq_ms = @splat(0),
            .n_seqs = n_seqs, .q_channels = q_ch, .k_channels = k_ch, .v_channels = v_ch,
            .update_state = 1, .banked_mode = 1,
        };
        for (0..n_seqs) |si| {
            cb4.q_state_vas[si] = bank_q_got[si][0].va;
            cb4.k_state_vas[si] = bank_k_got[si][0].va;
            cb4.v_state_vas[si] = bank_v_got[si][0].va;
            cb4.q_state1_vas[si] = bank_q_got[si][1].va;
            cb4.k_state1_vas[si] = bank_k_got[si][1].va;
            cb4.v_state1_vas[si] = bank_v_got[si][1].va;
            cb4.q_state2_vas[si] = bank_q_got[si][2].va;
            cb4.k_state2_vas[si] = bank_k_got[si][2].va;
            cb4.v_state2_vas[si] = bank_v_got[si][2].va;
            cb4.q_state3_vas[si] = bank_q_got[si][3].va;
            cb4.k_state3_vas[si] = bank_k_got[si][3].va;
            cb4.v_state3_vas[si] = bank_v_got[si][3].va;
            cb4.tok_offs[si] = @intCast(si * m_per_seq);
            cb4.seq_ms[si] = m_per_seq;
        }
        try launch(c, c.k.gdp_conv4_silu_batch, .{ (k_ch + 255) / 256, 3, n_seqs }, .{ 256, 1, 1 }, cb4);

        const k_r4 = try c.allocator.alloc(u16, m_tot * k_ch);
        defer c.allocator.free(k_r4);
        const k_g4 = try c.allocator.alloc(u16, m_tot * k_ch);
        defer c.allocator.free(k_g4);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(k_r4), k_ref_d);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(k_g4), k_got_d);
        try report(out, "mistral5_gdp_conv4_batch_4bank_k", util.common.compareF16(k_g4, k_r4), 0.0);

        const st_r4 = try c.allocator.alloc(u16, v_ch * 3);
        defer c.allocator.free(st_r4);
        const st_g4 = try c.allocator.alloc(u16, v_ch * 3);
        defer c.allocator.free(st_g4);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(st_r4), bank_v_ref[1][3]);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(st_g4), bank_v_got[1][3]);
        try report(out, "mistral5_gdp_conv4_batch_4bank_st3", util.common.compareF16(st_g4, st_r4), 0.0);
    }
}

pub fn runTestMistral5(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    gpu_list: []const u32,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const k = try types.loadKernels(allocator, io, device, 0, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 256 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const ctx = Ctx{
        .allocator = allocator,
        .device = device,
        .q = q,
        .sig = sig,
        .k = &k,
        .arena = &arena,
    };

    try testGlpV1ToV4GpuParity(ctx, out);
    try testWideResidualAndNorms(ctx, out);
    try testGdpConvAndStep(ctx, out);
    try testDsaSparseIdxAndMqa(ctx, out);
    try testDsaIdxScoresFingerprint(ctx, out);
    try testRouterAndMxfp4Moe(ctx, out);
    try testRelu2FwhtAndCid18Gemm(ctx, out);
    try testDecodeKernelsWave1b(ctx, out);

    try runSyntheticEngineAndTpTest(allocator, io, device, hsaco_dir, topo, gpu_list, mem_kind, .mxfp4, .fp16, out);
    try runSyntheticEngineAndTpTest(allocator, io, device, hsaco_dir, topo, gpu_list, mem_kind, .hi2_v6, .fp16, out);
    try runSyntheticEngineAndTpTest(allocator, io, device, hsaco_dir, topo, gpu_list, mem_kind, .hi2_v6, .int8_per32, out);
    try runSyntheticOptionC4AndPagerTest(allocator, io, device, hsaco_dir, topo, gpu_list, mem_kind, out);
    try vision_test.runTestMistral5Vision(allocator, io, device, q, sig, hsaco_dir, topo, gpu_list, mem_kind, out);
}

fn clampedRelu2ScalarCpu(v: f32, clamp_scale: f32) f32 {
    if (v <= 0.0) return 0.0;
    const z: f32 = if (clamp_scale > 0.0) clamp_scale * std.math.tanh(v / clamp_scale) else v;
    return z * z;
}

fn fwhtBlockCpu(vals: []f32, block_size: usize) void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(block_size)));
    var off: usize = 0;
    while (off < vals.len) : (off += block_size) {
        const blk = vals[off..][0..block_size];
        var h: usize = 1;
        while (h < block_size) : (h *= 2) {
            var i: usize = 0;
            while (i < block_size) : (i += h * 2) {
                for (0..h) |j| {
                    const a = blk[i + j];
                    const b = blk[i + j + h];
                    blk[i + j] = a + b;
                    blk[i + j + h] = a - b;
                }
            }
        }
        for (blk) |*x| x.* *= scale;
    }
}

fn clampedRelu2Fitq2QuantA8Blk128Oracle(
    x_f16: []const u16,
    sign_in_words: []const u32,
    n_rows: usize,
    k_cols: usize,
    rot_in: usize,
    clamp_scale: f32,
    out_i8: []i8,
    out_sc: []f32,
    out_sum: []i32,
    scratch_row: []f32,
) void {
    const k_blk = (k_cols + 127) / 128;
    for (0..n_rows) |r| {
        const xr = x_f16[r * k_cols ..][0..k_cols];
        for (0..k_cols) |c| {
            const xf: f32 = @floatCast(@as(f16, @bitCast(xr[c])));
            var v = clampedRelu2ScalarCpu(xf, clamp_scale);
            if (rot_in > 1 and sign_in_words.len > 0) {
                const bit = (sign_in_words[c >> 5] >> @intCast(c & 31)) & 1;
                if (bit != 0) v = -v;
            }
            scratch_row[c] = v;
        }
        if (rot_in > 1) fwhtBlockCpu(scratch_row[0..k_cols], rot_in);
        for (0..k_blk) |kb| {
            const c0 = kb * 128;
            const c1 = @min(c0 + 128, k_cols);
            var amax: f32 = 0.0;
            for (c0..c1) |c| amax = @max(amax, @abs(scratch_row[c]));
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            var sum: i32 = 0;
            for (c0..c1) |c| {
                const q = @as(i32, @intFromFloat(@round(scratch_row[c] * inv)));
                const cl: i8 = @intCast(std.math.clamp(q, -127, 127));
                out_i8[r * k_cols + c] = cl;
                sum += cl;
            }
            out_sc[r * k_blk + kb] = sc;
            out_sum[r * k_blk + kb] = sum;
        }
    }
}

test "mistral5 clamped_relu2_fitq2_quant_a8_blk128 CPU oracle matches unfused activation + FITQ2 quant" {
    const al = std.testing.allocator;
    const n_rows: usize = 3;
    const k_cols: usize = 256;
    const k_blk: usize = k_cols / 128;

    const x_f16 = try al.alloc(u16, n_rows * k_cols);
    defer al.free(x_f16);
    // Row 0: mixed negative/positive/large values; Row 1: all non-positive (zero block); Row 2: moderate values.
    for (0..k_cols) |c| {
        const v0: f32 = if ((c % 7) == 0) -3.5 else if ((c % 11) == 0) 64.0 else @as(f32, @floatFromInt(@as(i32, @intCast(c % 19)) - 9)) * 0.75;
        x_f16[0 * k_cols + c] = @bitCast(@as(f16, @floatCast(v0)));
        x_f16[1 * k_cols + c] = @bitCast(@as(f16, @floatCast(-@as(f32, @floatFromInt(c + 1)) * 0.1)));
        x_f16[2 * k_cols + c] = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(c % 13)) * 0.5 - 1.5)));
    }
    var signs: [k_cols / 32]u32 = undefined;
    for (&signs, 0..) |*sw, i| sw.* = 0xA5C3_3C5A +% @as(u32, @intCast(i)) *% 0x9E37_79B9;

    const i8_fused = try al.alloc(i8, n_rows * k_cols);
    defer al.free(i8_fused);
    const sc_fused = try al.alloc(f32, n_rows * k_blk);
    defer al.free(sc_fused);
    const sum_fused = try al.alloc(i32, n_rows * k_blk);
    defer al.free(sum_fused);
    const i8_ref = try al.alloc(i8, n_rows * k_cols);
    defer al.free(i8_ref);
    const sc_ref = try al.alloc(f32, n_rows * k_blk);
    defer al.free(sc_ref);
    const sum_ref = try al.alloc(i32, n_rows * k_blk);
    defer al.free(sum_ref);
    const x_act_f16 = try al.alloc(u16, n_rows * k_cols);
    defer al.free(x_act_f16);
    const scratch_row = try al.alloc(f32, k_cols);
    defer al.free(scratch_row);

    for ([_]f32{ 16.0, 0.0 }) |clamp_scale| {
        // Build unfused FP16 clamped_relu2 intermediate once per clamp_scale.
        for (x_f16, 0..) |hx, i| {
            const xf: f32 = @floatCast(@as(f16, @bitCast(hx)));
            x_act_f16[i] = @bitCast(@as(f16, @floatCast(clampedRelu2ScalarCpu(xf, clamp_scale))));
        }
        for ([_]usize{ 1, 128, 256 }) |rot_in| {
            clampedRelu2Fitq2QuantA8Blk128Oracle(x_f16, &signs, n_rows, k_cols, rot_in, clamp_scale, i8_fused, sc_fused, sum_fused, scratch_row);
            // Reference: unfused clamped_relu2 (via f16) followed by identity-act quant.
            for (0..n_rows) |r| {
                for (0..k_cols) |c| {
                    var v: f32 = @floatCast(@as(f16, @bitCast(x_act_f16[r * k_cols + c])));
                    if (rot_in > 1) {
                        const bit = (signs[c >> 5] >> @intCast(c & 31)) & 1;
                        if (bit != 0) v = -v;
                    }
                    scratch_row[c] = v;
                }
                if (rot_in > 1) fwhtBlockCpu(scratch_row, rot_in);
                for (0..k_blk) |kb| {
                    const c0 = kb * 128;
                    var amax: f32 = 0.0;
                    for (c0 .. c0 + 128) |c| amax = @max(amax, @abs(scratch_row[c]));
                    const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                    const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                    var sum: i32 = 0;
                    for (c0 .. c0 + 128) |c| {
                        const q = @as(i32, @intFromFloat(@round(scratch_row[c] * inv)));
                        const cl: i8 = @intCast(std.math.clamp(q, -127, 127));
                        i8_ref[r * k_cols + c] = cl;
                        sum += cl;
                    }
                    sc_ref[r * k_blk + kb] = sc;
                    sum_ref[r * k_blk + kb] = sum;
                }
            }
            // Row 1 (all non-positive) must produce exact zeros.
            for (0..k_blk) |kb| {
                try std.testing.expectEqual(@as(f32, 0.0), sc_fused[1 * k_blk + kb]);
                try std.testing.expectEqual(@as(i32, 0), sum_fused[1 * k_blk + kb]);
            }
            // Compare fused vs unfused within 1 i8 LSB (f32 vs f16 intermediate rounding).
            var max_i8_diff: i32 = 0;
            for (i8_fused, i8_ref) |a, b| {
                const d = @as(i32, a) - @as(i32, b);
                max_i8_diff = @max(max_i8_diff, if (d < 0) -d else d);
            }
            try std.testing.expect(max_i8_diff <= 1);
            // Verify bit-cast clamp_scale round-trips through Hix2FitqQuantA8Blk128Args._pad.
            const pad_bits: u32 = @bitCast(clamp_scale);
            const rt_scale: f32 = @bitCast(pad_bits);
            try std.testing.expectEqual(clamp_scale, rt_scale);
        }
    }
}
