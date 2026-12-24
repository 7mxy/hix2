//! DeepSeek-V4.1 Engram & DSpark/MTP GPU Silicon Parity Gate (`--test deepseek-engram-mtp`).
//!
//! Dispatches `dsv41_engram_mtp.hsaco` and `mxfp_gemm.hsaco` identically on both
//! AMD RDNA (`hix2-kir` / KFD) and Apple Silicon (`hix2-kir-metal` / Metal 4)
//! and verifies every kernel against CPU `f64` oracles (and optionally validates
//! real checkpoint tokenizer + NVMe pread Engram tensors when `--model` is passed).

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const mxfp = @import("../../quant/mxfp.zig");
const model_config = @import("../../loader/model_config.zig");
const st_dir_mod = @import("../../loader/safetensors_dir.zig");
const tokenizer_mod = @import("../../loader/tokenizer.zig");
const engram_mod = @import("engram.zig");
const mtp_mod = @import("mtp.zig");

const VramArena = arena_mod.VramArena;

fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn f16BitsToF64(bits: u16) f64 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

fn f32ToBf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate(u >> 16);
}

fn bf16BitsToF64(bits: u16) f64 {
    const u: u32 = @as(u32, bits) << 16;
    return @floatCast(@as(f32, @bitCast(u)));
}

fn encodeF8E4M3Approx(v: f32) u8 {
    // Small deterministic positive/negative test encoder using existing LUT decode check.
    var best_b: u8 = 0;
    var best_err: f64 = 1.0e30;
    for (0..256) |bi| {
        const b: u8 = @intCast(bi);
        if ((b & 0x7F) == 0x7F) continue;
        const d = @abs(@as(f64, mxfp.fp8E4m3ToF32(b)) - @as(f64, v));
        if (d < best_err) {
            best_err = d;
            best_b = b;
        }
    }
    return best_b;
}

fn encodeE2M1Nib(idx: usize) u8 {
    // Exact 4-bit E2M1 pattern from [0, 0.5, 1, 1.5, 2, 3, 4, 6] + signs.
    return @intCast(idx & 0xF);
}

fn e2m1ToF64(nib: u8) f64 {
    const mag_lut = [8]f64{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const mag = mag_lut[nib & 7];
    return if ((nib & 8) != 0) -mag else mag;
}

fn submitAndSync(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    kd: hal.KernelDesc,
    grid: [3]u32,
    block: [3]u32,
    args: anytype,
) !void {
    try device.submitKernelEx(q, kd, grid, block, 0, std.mem.asBytes(&args), sig, .{});
    try device.waitSignal(q, sig, 10_000_000_000);
}

pub fn runTestDeepSeekEngramMtp(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    gpu_list: []const u32,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    model_dir_opt: ?[]const u8,
    mc_opt: ?model_config.ModelConfig,
    tokenizer_opt: ?[]const u8,
    out: anytype,
) !void {
    const primary_dev: u32 = if (gpu_list.len > 0) gpu_list[0] else 0;
    const mk = try mtp_mod.MtpKernels.load(allocator, io, device, primary_dev, hsaco_dir);
    const em_mod = try device.loadHsacoFile(allocator, io, primary_dev, hsaco_dir, "dsv41_engram_mtp.hsaco");
    const engram_dequant_k = try device.getKernel(em_mod, "hix2_ds41_engram_dequant_f8_to_f16");
    const engram_gate_k = try device.getKernel(em_mod, "hix2_ds41_engram_gate_add");

    var arena = try VramArena.init(device, primary_dev, 16 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    try out.print("[deepseek-engram-mtp] running GPU vs CPU f64 parity gates...\n", .{});

    // 1. Engram MXFP8 row dequantize (with token_mask)
    {
        const m: usize = 3;
        const n_cols: usize = 4;
        const hd: usize = 64;
        const n_sc: usize = hd / 32;
        const total_rows = m * n_cols;

        var raw_q: [total_rows * hd]u8 = undefined;
        var raw_sc: [total_rows * n_sc]u8 = undefined;
        const mask = [m]u8{ 1, 0, 1 };
        for (0..total_rows) |r| {
            for (0..n_sc) |g| raw_sc[r * n_sc + g] = @intCast(124 + ((r + g) % 6));
            for (0..hd) |d| raw_q[r * hd + d] = encodeF8E4M3Approx(@as(f32, @floatFromInt(@as(i32, @intCast((r + d) % 7)) - 3)) * 0.5);
        }
        const raw_q_s = try arena.allocUpload(device, &raw_q, 256);
        const raw_sc_s = try arena.allocUpload(device, &raw_sc, 256);
        const mask_s = try arena.allocUpload(device, &mask, 64);
        const out_s = try arena.alloc(total_rows * hd * 2, 256);

        try submitAndSync(device, q, sig, engram_dequant_k, .{ total_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EngramDequantArgs{
            .raw_q_va = raw_q_s.va,
            .raw_sc_va = raw_sc_s.va,
            .out_f16_va = out_s.va,
            .token_mask_va = mask_s.va,
            .m_tokens = m,
            .n_hash_cols = n_cols,
            .head_dim = hd,
            .pad0 = 0,
        });

        var got: [total_rows * hd]u16 = undefined;
        try arena.copyOut(device, std.mem.sliceAsBytes(&got), out_s);
        var ref_row: [hd]f64 = undefined;
        var max_err: f64 = 0.0;
        for (0..m) |mi| {
            for (0..n_cols) |ci| {
                const r = mi * n_cols + ci;
                if (mask[mi] == 0) {
                    @memset(&ref_row, 0.0);
                } else {
                    engram_mod.dequantMxfp8RowF64(raw_q[r * hd ..][0..hd], raw_sc[r * n_sc ..][0..n_sc], &ref_row);
                }
                for (0..hd) |d| {
                    const gv = f16BitsToF64(got[r * hd + d]);
                    if (!std.math.isFinite(gv)) return error.ParityMismatch;
                    const diff = @abs(gv - ref_row[d]);
                    if (diff > max_err) max_err = diff;
                }
            }
        }
        if (!(max_err < 2e-2)) return error.ParityMismatch;
        try out.print("  [1/8] engram_dequant_f8_to_f16 PASS (max_err={e:.2})\n", .{max_err});
    }

    // 2. MXFP8 2D-32 scale GEMV (M=2) and GEMM (M=5, M=16)
    for ([_]usize{ 2, 5, 16 }) |m| {
        const n: usize = 64;
        const k: usize = 128;
        const n_blk_n = n / 32;
        const n_blk_k = k / 32;
        const a_h = try allocator.alloc(u16, m * k);
        defer allocator.free(a_h);
        const w_q = try allocator.alloc(u8, n * k);
        defer allocator.free(w_q);
        const w_sc = try allocator.alloc(u8, n_blk_n * n_blk_k);
        defer allocator.free(w_sc);

        for (0..m * k) |i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.125;
            a_h[i] = f32ToF16Bits(v);
        }
        for (0..n * k) |i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 9)) - 4)) * 0.25;
            w_q[i] = encodeF8E4M3Approx(v);
        }
        for (0..n_blk_n * n_blk_k) |i| w_sc[i] = @intCast(125 + (i % 4));

        const a_s = try arena.allocUpload(device, std.mem.sliceAsBytes(a_h), 256);
        const wq_s = try arena.allocUpload(device, w_q, 256);
        const ws_s = try arena.allocUpload(device, w_sc, 256);
        const c_s = try arena.alloc(m * n * 2, 256);

        const mat = mtp_mod.Mxfp8MatrixGpu{
            .q_va = wq_s.va,
            .sc_va = ws_s.va,
            .n_rows = n,
            .k_cols = k,
            .group_size = 32,
            .scale_2d32 = true,
        };
        try mtp_mod.launchMxfp8Matmul(device, q, &mk, mat, a_s.va, @intCast(m), c_s.va);
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const got = try allocator.alloc(u16, m * n);
        defer allocator.free(got);
        try arena.copyOut(device, std.mem.sliceAsBytes(got), c_s);

        var max_err: f64 = 0.0;
        for (0..m) |mi| {
            for (0..n) |ni| {
                var ref: f64 = 0.0;
                for (0..k) |ki| {
                    const av = f16BitsToF64(a_h[mi * k + ki]);
                    const sc = @as(f64, mxfp.ue8m0OcpToF32(w_sc[(ni / 32) * n_blk_k + (ki / 32)]));
                    const wv = @as(f64, mxfp.fp8E4m3ToF32(w_q[ni * k + ki])) * sc;
                    ref += av * wv;
                }
                const gv = f16BitsToF64(got[mi * n + ni]);
                if (!std.math.isFinite(gv)) return error.ParityMismatch;
                const diff = @abs(gv - ref);
                if (diff > max_err) max_err = diff;
            }
        }
        if (!(max_err < 5e-2)) return error.ParityMismatch;
        try out.print("  [2/8] mxfp8_2d32_matmul M={d} PASS (max_err={e:.2})\n", .{ m, max_err });
    }

    // 3. Engram gate_add
    {
        const m: usize = 3;
        const hc: usize = 4;
        const h: usize = 256;
        const res_h = try allocator.alloc(u16, m * hc * h);
        defer allocator.free(res_h);
        const res_f64 = try allocator.alloc(f64, m * hc * h);
        defer allocator.free(res_f64);
        const kv_h = try allocator.alloc(u16, m * (hc + 1) * h);
        defer allocator.free(kv_h);
        const kv_f64 = try allocator.alloc(f64, m * (hc + 1) * h);
        defer allocator.free(kv_f64);
        const qk_f32 = try allocator.alloc(f32, hc * h);
        defer allocator.free(qk_f32);
        const qk_f64 = try allocator.alloc(f64, hc * h);
        defer allocator.free(qk_f64);

        for (res_h, 0..) |*p, i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.1;
            p.* = f32ToF16Bits(v);
            res_f64[i] = f16BitsToF64(p.*);
        }
        for (kv_h, 0..) |*p, i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 15)) - 7)) * 0.08;
            p.* = f32ToF16Bits(v);
            kv_f64[i] = f16BitsToF64(p.*);
        }
        for (qk_f32, 0..) |*p, i| {
            p.* = 0.5 + @as(f32, @floatFromInt(i % 7)) * 0.15;
            qk_f64[i] = p.*;
        }
        const mask = [m]u8{ 1, 0, 1 };
        const mask_bool = [m]bool{ true, false, true };

        const res_s = try arena.allocUpload(device, std.mem.sliceAsBytes(res_h), 256);
        const kv_s = try arena.allocUpload(device, std.mem.sliceAsBytes(kv_h), 256);
        const qk_s = try arena.allocUpload(device, std.mem.sliceAsBytes(qk_f32), 256);
        const mask_s = try arena.allocUpload(device, &mask, 64);

        try submitAndSync(device, q, sig, engram_gate_k, .{ m, hc, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EngramGateArgs{
            .res_va = res_s.va,
            .kv_va = kv_s.va,
            .qk_weight_va = qk_s.va,
            .token_mask_va = mask_s.va,
            .m_tokens = m,
            .hc_mult = hc,
            .hidden = h,
            .res_is_f32 = 0,
            .rms_eps = 1e-6,
            .clamp_value = 1e-6,
            .inv_sqrt_dim = 1.0 / @sqrt(@as(f32, @floatFromInt(h))),
            .pad1 = 0,
        });

        engram_mod.engramGateAddF64(res_f64, kv_f64, qk_f64, &mask_bool, m, hc, h, 1e-6, 1e-6);
        const got = try allocator.alloc(u16, m * hc * h);
        defer allocator.free(got);
        try arena.copyOut(device, std.mem.sliceAsBytes(got), res_s);
        var max_err: f64 = 0.0;
        for (got, res_f64) |g, r| {
            const gv = f16BitsToF64(g);
            if (!std.math.isFinite(gv)) return error.ParityMismatch;
            const diff = @abs(gv - r);
            if (diff > max_err) max_err = diff;
        }
        if (!(max_err < 1e-2)) return error.ParityMismatch;
        try out.print("  [3/8] engram_gate_add PASS (max_err={e:.2})\n", .{max_err});
    }

    // 4. DSpark concat_taps
    {
        const m: usize = 4;
        const hc: usize = 4;
        const h: usize = 128;
        const n_taps: usize = 3;
        const res_h = try allocator.alloc(u16, m * hc * h);
        defer allocator.free(res_h);
        const res_f64 = try allocator.alloc(f64, m * hc * h);
        defer allocator.free(res_f64);
        for (res_h, 0..) |*p, i| {
            p.* = f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.125);
            res_f64[i] = f16BitsToF64(p.*);
        }
        const res_s = try arena.allocUpload(device, std.mem.sliceAsBytes(res_h), 256);
        const out_s = try arena.alloc(m * n_taps * h * 2, 256);

        for (0..n_taps) |ti| {
            try submitAndSync(device, q, sig, mk.concat_taps, .{ m, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkTapsArgs{
                .res_va = res_s.va,
                .out_va = out_s.va,
                .m_tokens = m,
                .hc_mult = hc,
                .hidden = h,
                .tap_idx = @intCast(ti),
                .n_taps = n_taps,
                .io_flags = 0,
            });
        }
        const ref_taps = try allocator.alloc(f64, m * n_taps * h);
        defer allocator.free(ref_taps);
        for (0..m) |mi| {
            for (0..n_taps) |ti| {
                mtp_mod.dsparkConcatTapsF64(res_f64[mi * hc * h ..][0 .. hc * h], hc, h, ref_taps[(mi * n_taps + ti) * h ..][0..h]);
            }
        }

        const got = try allocator.alloc(u16, m * n_taps * h);
        defer allocator.free(got);
        try arena.copyOut(device, std.mem.sliceAsBytes(got), out_s);
        var max_err: f64 = 0.0;
        for (got, ref_taps) |g, r| {
            const gv = f16BitsToF64(g);
            if (!std.math.isFinite(gv)) return error.ParityMismatch;
            const diff = @abs(gv - r);
            if (diff > max_err) max_err = diff;
        }
        if (!(max_err < 5e-3)) return error.ParityMismatch;
        try out.print("  [4/8] dspark_concat_taps PASS (max_err={e:.2})\n", .{max_err});
    }

    // 5. DSpark kv_commit + sparse_attn (matches exact DSV4.1 Flash dimensions: n_heads=64, win_cap=128, main_pos=4 and wrap main_pos=140)
    for ([_]struct { nh: usize, wc: usize, mp: usize }{
        .{ .nh = 4, .wc = 16, .mp = 11 },
        .{ .nh = 64, .wc = 128, .mp = 4 },
        .{ .nh = 64, .wc = 128, .mp = 140 },
    }) |sp| {
        const n_heads: usize = sp.nh;
        const block_size: usize = 5;
        const hd: usize = 512;
        const win_cap: usize = sp.wc;
        const main_pos: usize = sp.mp;
        const n_seed = main_pos + 1;

        const main_kv = try allocator.alloc(u16, n_seed * hd);
        defer allocator.free(main_kv);
        const draft_kv = try allocator.alloc(u16, block_size * hd);
        defer allocator.free(draft_kv);
        const q_h = try allocator.alloc(u16, block_size * n_heads * hd);
        defer allocator.free(q_h);
        const sinks = try allocator.alloc(f32, n_heads);
        defer allocator.free(sinks);
        for (sinks, 0..) |*sv, hi| sv.* = @as(f32, @floatFromInt(@as(i32, @intCast(hi % 7)) - 3)) * 0.4;

        for (main_kv, 0..) |*p, i| p.* = f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.06);
        for (draft_kv, 0..) |*p, i| p.* = f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.07);
        for (q_h, 0..) |*p, i| p.* = f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.05);

        const mkv_s = try arena.allocUpload(device, std.mem.sliceAsBytes(main_kv), 256);
        const dkv_s = try arena.allocUpload(device, std.mem.sliceAsBytes(draft_kv), 256);
        const q_s = try arena.allocUpload(device, std.mem.sliceAsBytes(q_h), 256);
        const win_s = try arena.alloc(win_cap * hd * 2, 256);
        const sink_s = try arena.allocUpload(device, std.mem.sliceAsBytes(sinks), 64);
        const out_s = try arena.alloc(block_size * n_heads * hd * 2, 256);

        try submitAndSync(device, q, sig, mk.kv_commit, .{ @intCast(n_seed), (hd + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkKvCommitArgs{
            .kv_va = mkv_s.va,
            .window_va = win_s.va,
            .m_tokens = @intCast(n_seed),
            .start_pos = 0,
            .head_dim = hd,
            .window_cap = @intCast(win_cap),
        });
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        try submitAndSync(device, q, sig, mk.sparse_attn, .{ @intCast(n_heads), block_size, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41DsparkSparseAttnArgs{
            .q_va = q_s.va,
            .window_va = win_s.va,
            .draft_kv_va = dkv_s.va,
            .sink_va = sink_s.va,
            .out_va = out_s.va,
            .block_size = block_size,
            .start_pos = @intCast(main_pos),
            .n_heads = @intCast(n_heads),
            .head_dim = hd,
            .window_cap = @intCast(win_cap),
            .scale = scale,
        });

        const got = try allocator.alloc(u16, block_size * n_heads * hd);
        defer allocator.free(got);
        try arena.copyOut(device, std.mem.sliceAsBytes(got), out_s);

        var max_err: f64 = 0.0;
        const win_cnt = @min(main_pos + 1, win_cap);
        const base_pos = (main_pos + 1) - win_cnt;
        const tot_keys = win_cnt + block_size;
        const scores_f64 = try allocator.alloc(f64, tot_keys);
        defer allocator.free(scores_f64);
        for (0..block_size) |bi| {
            for (0..n_heads) |hi| {
                const qp = q_h[(bi * n_heads + hi) * hd ..][0..hd];
                var mx: f64 = @floatCast(sinks[hi]);
                for (0..tot_keys) |ki| {
                    const kp = if (ki < win_cnt) main_kv[(base_pos + ki) * hd ..][0..hd] else draft_kv[(ki - win_cnt) * hd ..][0..hd];
                    var dot: f64 = 0.0;
                    for (0..hd) |d| dot += f16BitsToF64(qp[d]) * f16BitsToF64(kp[d]);
                    scores_f64[ki] = dot * @as(f64, scale);
                    if (scores_f64[ki] > mx) mx = scores_f64[ki];
                }
                var denom: f64 = @exp(@as(f64, sinks[hi]) - mx);
                for (0..tot_keys) |ki| denom += @exp(scores_f64[ki] - mx);
                for (0..hd) |d| {
                    var acc: f64 = 0.0;
                    for (0..tot_keys) |ki| {
                        const kp = if (ki < win_cnt) main_kv[(base_pos + ki) * hd ..][0..hd] else draft_kv[(ki - win_cnt) * hd ..][0..hd];
                        acc += @exp(scores_f64[ki] - mx) * f16BitsToF64(kp[d]);
                    }
                    const ref = acc / denom;
                    const gv = f16BitsToF64(got[(bi * n_heads + hi) * hd + d]);
                    if (!std.math.isFinite(gv)) return error.ParityMismatch;
                    const diff = @abs(gv - ref);
                    if (diff > max_err) max_err = diff;
                }
            }
        }
        if (!(max_err < 1e-2)) return error.ParityMismatch;
        try out.print("  [5/8] dspark_kv_commit + sparse_attn (nh={d},mp={d}) PASS (max_err={e:.2})\n", .{ n_heads, main_pos, max_err });

        if (mk.sparse_attn_mqa) |mqa_k| {
            try arena.zeroSlice(allocator, device, out_s);
            try submitAndSync(device, q, sig, mqa_k, .{ (@as(u32, @intCast(n_heads)) + 7) / 8, block_size, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkSparseAttnArgs{
                .q_va = q_s.va,
                .window_va = win_s.va,
                .draft_kv_va = dkv_s.va,
                .sink_va = sink_s.va,
                .out_va = out_s.va,
                .block_size = block_size,
                .start_pos = @intCast(main_pos),
                .n_heads = @intCast(n_heads),
                .head_dim = hd,
                .window_cap = @intCast(win_cap),
                .scale = scale,
            });
            const got_mqa = try allocator.alloc(u16, block_size * n_heads * hd);
            defer allocator.free(got_mqa);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_mqa), out_s);
            var mqa_err: f64 = 0.0;
            for (got, got_mqa) |rv, gv| {
                const rf = f16BitsToF64(rv);
                const gf = f16BitsToF64(gv);
                if (!std.math.isFinite(rf) or !std.math.isFinite(gf)) return error.ParityMismatch;
                const diff = @abs(rf - gf);
                if (diff > mqa_err) mqa_err = diff;
            }
            if (!(mqa_err < 1e-3)) return error.ParityMismatch;
            try out.print("  [5b/8] dspark_sparse_attn_mqa (nh={d},mp={d}) PASS (max_err={e:.2})\n", .{ n_heads, main_pos, mqa_err });
        }
    }

    // 6. DSpark markov_bias (BF16)
    {
        const vocab: usize = 32;
        const rank: usize = 64;
        const tok_id: u32 = 5;
        const emb_bf = try allocator.alloc(u16, vocab * rank);
        defer allocator.free(emb_bf);
        const head_bf = try allocator.alloc(u16, vocab * rank);
        defer allocator.free(head_bf);
        const emb_f64 = try allocator.alloc(f64, vocab * rank);
        defer allocator.free(emb_f64);
        const head_f64 = try allocator.alloc(f64, vocab * rank);
        defer allocator.free(head_f64);
        const logits_in = try allocator.alloc(f32, vocab);
        defer allocator.free(logits_in);
        const logits_f64 = try allocator.alloc(f64, vocab);
        defer allocator.free(logits_f64);

        for (emb_bf, 0..) |*p, i| {
            p.* = f32ToBf16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.1);
            emb_f64[i] = bf16BitsToF64(p.*);
        }
        for (head_bf, 0..) |*p, i| {
            p.* = f32ToBf16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.15);
            head_f64[i] = bf16BitsToF64(p.*);
        }
        for (logits_in, 0..) |*p, i| {
            p.* = @as(f32, @floatFromInt(i)) * 0.25 - 2.0;
            logits_f64[i] = p.*;
        }
        const emb_s = try arena.allocUpload(device, std.mem.sliceAsBytes(emb_bf), 256);
        const hd_s = try arena.allocUpload(device, std.mem.sliceAsBytes(head_bf), 256);
        const log_s = try arena.allocUpload(device, std.mem.sliceAsBytes(logits_in), 256);
        const out_e_s = try arena.alloc(rank * 2, 256);

        try submitAndSync(device, q, sig, mk.markov_bias, .{ (vocab + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41DsparkMarkovArgs{
            .markov_embed_va = emb_s.va,
            .markov_head_va = hd_s.va,
            .logits_va = log_s.va,
            .out_embed_va = out_e_s.va,
            .token_id = tok_id,
            .vocab = vocab,
            .rank = rank,
            .w_is_bf16 = 1,
            .out_embed_f16 = 1,
            .pad0 = 0,
        });

        const ref_emb = try allocator.alloc(f64, rank);
        defer allocator.free(ref_emb);
        mtp_mod.dsparkMarkovLogitBiasF64(emb_f64, head_f64, tok_id, vocab, rank, logits_f64, ref_emb);

        const got_log = try allocator.alloc(f32, vocab);
        defer allocator.free(got_log);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_log), log_s);
        var max_err: f64 = 0.0;
        for (got_log, logits_f64) |g, r| {
            if (!std.math.isFinite(g)) return error.ParityMismatch;
            const diff = @abs(@as(f64, g) - r);
            if (diff > max_err) max_err = diff;
        }
        if (!(max_err < 1e-4)) return error.ParityMismatch;
        try out.print("  [6/8] dspark_markov_bias PASS (max_err={e:.2})\n", .{max_err});

        if (mk.markov_bias_step) |step_k| {
            const svocab: usize = 64;
            const srank: usize = 256;
            const stoks = [_]u32{ 3, 27 };
            const semb_bf = try allocator.alloc(u16, svocab * srank);
            defer allocator.free(semb_bf);
            const shd_bf = try allocator.alloc(u16, svocab * srank);
            defer allocator.free(shd_bf);
            const semb_f64 = try allocator.alloc(f64, svocab * srank);
            defer allocator.free(semb_f64);
            const shd_f64 = try allocator.alloc(f64, svocab * srank);
            defer allocator.free(shd_f64);
            const slog_in = try allocator.alloc(f32, svocab);
            defer allocator.free(slog_in);
            const slog_f64 = try allocator.alloc(f64, svocab);
            defer allocator.free(slog_f64);
            for (semb_bf, 0..) |*p, i| {
                p.* = f32ToBf16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.08);
                semb_f64[i] = bf16BitsToF64(p.*);
            }
            for (shd_bf, 0..) |*p, i| {
                p.* = f32ToBf16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.11);
                shd_f64[i] = bf16BitsToF64(p.*);
            }
            for (slog_in, 0..) |*p, i| {
                p.* = @as(f32, @floatFromInt(i)) * 0.2 - 3.0;
                slog_f64[i] = p.*;
            }
            const se_s = try arena.allocUpload(device, std.mem.sliceAsBytes(semb_bf), 256);
            const sh_s = try arena.allocUpload(device, std.mem.sliceAsBytes(shd_bf), 256);
            const sl_s = try arena.allocUpload(device, std.mem.sliceAsBytes(slog_in), 256);
            const st_s = try arena.allocUpload(device, std.mem.sliceAsBytes(&stoks), 64);
            const soe_s = try arena.alloc(srank * 2, 256);
            try submitAndSync(device, q, sig, step_k, .{ (svocab + 15) / 16, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41DsparkMarkovStepArgs{
                .markov_embed_va = se_s.va,
                .markov_head_va = sh_s.va,
                .logits_va = sl_s.va,
                .out_embed_va = soe_s.va,
                .tok_ids_va = st_s.va,
                .tok_idx = 1,
                .vocab = svocab,
                .rank = srank,
                .w_is_bf16 = 1,
                .out_embed_f16 = 1,
            });
            const sref_e = try allocator.alloc(f64, srank);
            defer allocator.free(sref_e);
            mtp_mod.dsparkMarkovLogitBiasF64(semb_f64, shd_f64, stoks[1], svocab, srank, slog_f64, sref_e);
            const sgot = try allocator.alloc(f32, svocab);
            defer allocator.free(sgot);
            try arena.copyOut(device, std.mem.sliceAsBytes(sgot), sl_s);
            var serr: f64 = 0.0;
            for (sgot, slog_f64) |g, r| {
                const gf: f64 = g;
                if (!std.math.isFinite(gf) or !std.math.isFinite(r)) return error.ParityMismatch;
                const diff = @abs(gf - r);
                if (diff > serr) serr = diff;
            }
            if (!(serr < 1e-3)) return error.ParityMismatch;
            try out.print("  [6b/8] dspark_markov_bias_step PASS (max_err={e:.2})\n", .{serr});
        }
    }

    // 7. DSpark confidence head (BF16 weights)
    {
        const b: usize = 3;
        const h: usize = 128;
        const r: usize = 64;
        const hid_h = try allocator.alloc(u16, b * h);
        defer allocator.free(hid_h);
        const me_h = try allocator.alloc(u16, b * r);
        defer allocator.free(me_h);
        const pw_bf = try allocator.alloc(u16, h + r);
        defer allocator.free(pw_bf);

        for (hid_h, 0..) |*p, i| p.* = f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.1);
        for (me_h, 0..) |*p, i| p.* = f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.2);
        for (pw_bf, 0..) |*p, i| p.* = f32ToBf16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.05);

        const hid_s = try arena.allocUpload(device, std.mem.sliceAsBytes(hid_h), 256);
        const me_s = try arena.allocUpload(device, std.mem.sliceAsBytes(me_h), 256);
        const pw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(pw_bf), 256);
        const out_s = try arena.alloc(b * 4, 256);

        try submitAndSync(device, q, sig, mk.confidence, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkConfidenceArgs{
            .hidden_va = hid_s.va,
            .markov_embed_va = me_s.va,
            .proj_w_va = pw_s.va,
            .out_conf_va = out_s.va,
            .block_size = b,
            .hidden = h,
            .rank = r,
            .w_dtype = 1,
        });
        var got: [b]f32 = undefined;
        try arena.copyOut(device, std.mem.sliceAsBytes(&got), out_s);
        var max_err: f64 = 0.0;
        for (0..b) |bi| {
            var ref: f64 = 0.0;
            for (0..h) |d| ref += f16BitsToF64(hid_h[bi * h + d]) * bf16BitsToF64(pw_bf[d]);
            for (0..r) |d| ref += f16BitsToF64(me_h[bi * r + d]) * bf16BitsToF64(pw_bf[h + d]);
            if (!std.math.isFinite(got[bi])) return error.ParityMismatch;
            const diff = @abs(@as(f64, got[bi]) - ref);
            if (diff > max_err) max_err = diff;
        }
        if (!(max_err < 1e-2)) return error.ParityMismatch;
        try out.print("  [7/8] dspark_confidence PASS (max_err={e:.2})\n", .{max_err});
    }

    // 8. DSpark mxfp_moe_sort + mxfp4_moe_gemv/gemm
    {
        const m: usize = 3;
        const n_exp: usize = 8;
        const tk: usize = 3;
        const n: usize = 64;
        const k: usize = 128;
        const pairs = m * tk;
        const eids = [pairs]u32{ 2, 0, 5, 5, 1, 2, 7, 2, 0 };

        const a_h = try allocator.alloc(u16, m * k);
        defer allocator.free(a_h);
        const w_q = try allocator.alloc(u8, n_exp * n * (k / 2));
        defer allocator.free(w_q);
        const w_sc = try allocator.alloc(u8, n_exp * n * (k / 32));
        defer allocator.free(w_sc);

        for (0..m * k) |i| a_h[i] = f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.25);
        for (0..w_q.len) |i| {
            const lo = encodeE2M1Nib(i * 3);
            const hi = encodeE2M1Nib(i * 5 + 1);
            w_q[i] = lo | (hi << 4);
        }
        for (0..w_sc.len) |i| w_sc[i] = @intCast(125 + (i % 4));

        const eids_s = try arena.allocUpload(device, std.mem.sliceAsBytes(&eids), 256);
        const sorted_s = try arena.alloc((pairs + n_exp * 4) * 4, 256);
        const exp_ids_s = try arena.alloc((pairs + n_exp) * 4, 256);
        const npad_s = try arena.alloc(64, 64);
        const a_s = try arena.allocUpload(device, std.mem.sliceAsBytes(a_h), 256);
        const wq_s = try arena.allocUpload(device, w_q, 256);
        const ws_s = try arena.allocUpload(device, w_sc, 256);
        const c_s = try arena.alloc(pairs * n * 2, 256);

        try submitAndSync(device, q, sig, mk.mxfp_moe_sort, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MxfpMoeSortArgs{
            .eids_va = eids_s.va,
            .sorted_token_ids_va = sorted_s.va,
            .expert_ids_va = exp_ids_s.va,
            .num_tokens_post_padded_va = npad_s.va,
            .size_m = m,
            .top_k = tk,
            .n_experts = n_exp,
            .block_m = 4,
            .identity_routes = 0,
            .pad0 = 0,
        });
        const pairs_u32: u32 = pairs;
        const n_exp_u32: u32 = n_exp;
        const max_blocks: u32 = (@as(u32, pairs_u32) + @as(u32, @min(pairs_u32, n_exp_u32)) * @as(u32, 3)) / 4 + 1;
        const w_stride: u32 = n * (k / 2);
        const w_stride_u32: u32 = w_stride / 4;
        const s_stride: u32 = n * (k / 32);
        try submitAndSync(device, q, sig, mk.mxfp4_moe_gemv, .{ (n + 1) / 2, max_blocks, 1 }, .{ 64, 1, 1 }, abi.Hix2Mxfp4MoeArgs{
            .a_va = a_s.va,
            .a_scale_va = 0,
            .c_va = c_s.va,
            .b_q_va = wq_s.va,
            .b_scale_va = ws_s.va,
            .topk_weights_va = 0,
            .sorted_token_ids_va = sorted_s.va,
            .expert_ids_va = exp_ids_s.va,
            .num_tokens_post_padded_va = npad_s.va,
            .size_m = m,
            .size_n = n,
            .size_k = k,
            .top_k = tk,
            .expert_weight_stride = w_stride_u32,
            .expert_scales_stride = s_stride,
            .mul_topk_weight = 0,
            .output_topk = 0,
            .use_slc = 0,
            .out_f32 = 0,
        });

        const got = try allocator.alloc(u16, pairs * n);
        defer allocator.free(got);
        try arena.copyOut(device, std.mem.sliceAsBytes(got), c_s);
        var max_err: f64 = 0.0;
        for (0..m) |mi| {
            for (0..tk) |ti| {
                const p_idx = mi * tk + ti;
                const eid = eids[p_idx];
                for (0..n) |ni| {
                    var ref: f64 = 0.0;
                    for (0..k) |ki| {
                        const qb = w_q[@as(usize, eid) * w_stride + ni * (k / 2) + (ki / 2)];
                        const nib: u8 = if ((ki & 1) == 0) (qb & 0xF) else (qb >> 4);
                        const sc = @as(f64, mxfp.ue8m0OcpToF32(w_sc[@as(usize, eid) * s_stride + ni * (k / 32) + (ki / 32)]));
                        ref += f16BitsToF64(a_h[mi * k + ki]) * e2m1ToF64(nib) * sc;
                    }
                    const gv = f16BitsToF64(got[p_idx * n + ni]);
                    if (!std.math.isFinite(gv)) return error.ParityMismatch;
                    const diff = @abs(gv - ref);
                    if (diff > max_err) max_err = diff;
                }
            }
        }
        if (!(max_err < 5e-2)) return error.ParityMismatch;
        try out.print("  [8/8] dspark mxfp_moe_sort + mxfp4_moe_gemv PASS (max_err={e:.2})\n", .{max_err});
    }

    // Optional real checkpoint validation: tokenizer map, layout primes, zero-mmap pread & GPU dequant
    if (model_dir_opt) |model_dir| {
        if (mc_opt) |mc| {
            if (mc.engram_layer_mask != 0 or mc.engram_layer_ids_len > 0) {
                const def_tok = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{model_dir});
                defer allocator.free(def_tok);
                var tok = try tokenizer_mod.BpeTokenizer.loadFromFile(allocator, tokenizer_opt orelse def_tok);
                defer tok.deinit();
                var tmap = try engram_mod.buildCompressedTokenMap(allocator, &tok);
                defer tmap.deinit(allocator);
                const layout = try engram_mod.EngramLayout.fromConfig(&mc, &tmap);

                var dir = try st_dir_mod.SafetensorsDir.open(allocator, model_dir);
                defer dir.deinit();
                var nvme = engram_mod.EngramNvmeStore.init(allocator);
                defer nvme.deinit();
                var nb: [256]u8 = undefined;
                for (0..layout.n_layers) |ei| {
                    const lid = layout.layers[ei].layer_id;
                    var w_loc = (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.embed.weight", .{lid}))) orelse
                        return error.MissingEngramWeights;
                    defer w_loc.deinit(allocator);
                    var s_loc = (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.embed.scale", .{lid}))) orelse
                        return error.MissingEngramWeights;
                    defer s_loc.deinit(allocator);
                    try nvme.registerLayerTable(
                        ei,
                        w_loc.shard_path,
                        w_loc.file_offset,
                        s_loc.shard_path,
                        s_loc.file_offset,
                        @intCast(w_loc.shape[0]),
                        @intCast(w_loc.shape[1]),
                        @intCast(s_loc.shape[1]),
                    );
                }

                // Gather real Engram rows for a sample token sequence and verify GPU dequant parity
                var hs = engram_mod.NgramHashState.init(allocator);
                defer hs.deinit();
                const sample_toks = [_]u32{ 100, 200, 300, 400 };
                const n_cols = layout.layers[0].n_hash_cols;
                const row_ids = try allocator.alloc(u64, sample_toks.len * n_cols);
                defer allocator.free(row_ids);
                try hs.computeLayerHashes(&layout, &tmap, &sample_toks, 0, null, 0, row_ids);

                const hd = nvme.tables[0].?.head_dim;
                const ns = nvme.tables[0].?.n_scales;
                const rq = try allocator.alloc(u8, row_ids.len * hd);
                defer allocator.free(rq);
                const rsc = try allocator.alloc(u8, row_ids.len * ns);
                defer allocator.free(rsc);
                try nvme.gatherRows(0, row_ids, rq, rsc);

                const rq_s = try arena.allocUpload(device, rq, 256);
                const rsc_s = try arena.allocUpload(device, rsc, 256);
                const out_s = try arena.alloc(row_ids.len * hd * 2, 256);
                try submitAndSync(device, q, sig, engram_dequant_k, .{ @intCast(row_ids.len), 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EngramDequantArgs{
                    .raw_q_va = rq_s.va,
                    .raw_sc_va = rsc_s.va,
                    .out_f16_va = out_s.va,
                    .token_mask_va = 0,
                    .m_tokens = sample_toks.len,
                    .n_hash_cols = @intCast(n_cols),
                    .head_dim = hd,
                    .pad0 = 0,
                });
                const got = try allocator.alloc(u16, row_ids.len * hd);
                defer allocator.free(got);
                try arena.copyOut(device, std.mem.sliceAsBytes(got), out_s);
                const ref_row = try allocator.alloc(f64, hd);
                defer allocator.free(ref_row);
                var max_err: f64 = 0.0;
                for (0..row_ids.len) |ri| {
                    engram_mod.dequantMxfp8RowF64(rq[ri * hd ..][0..hd], rsc[ri * ns ..][0..ns], ref_row);
                    for (0..hd) |d| {
                        const gv = f16BitsToF64(got[ri * hd + d]);
                        if (!std.math.isFinite(gv)) return error.ParityMismatch;
                        const diff = @abs(gv - ref_row[d]);
                        if (diff > max_err) max_err = diff;
                    }
                }
                if (!(max_err < 2e-2)) return error.ParityMismatch;
                try out.print("  [real-ckpt] compressed_vocab={d} engram_layers={d} row0={d} dequant_max_err={e:.2} PASS\n", .{
                    tmap.compressed_vocab_size,
                    layout.n_layers,
                    layout.layers[0].num_embeddings,
                    max_err,
                });
            }
        }
    }

    // 9. F32 residual Engram + concat_taps + safe_scale (> 65504 BOS outlier test)
    {
        const m: usize = 2;
        const hc: usize = 4;
        const h: usize = 128;
        const n_taps: usize = 3;
        const res_f32 = try allocator.alloc(f32, m * hc * h);
        defer allocator.free(res_f32);
        for (res_f32, 0..) |*p, i| {
            p.* = if (i == 0) 150000.0 else @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 2.5;
        }
        const res_s = try arena.allocUpload(device, std.mem.sliceAsBytes(res_f32), 256);
        const taps_s = try arena.alloc(m * n_taps * h * 4, 256);
        const f16_s = try arena.alloc(m * n_taps * h * 2, 256);
        for (0..n_taps) |ti| {
            try submitAndSync(device, q, sig, mk.concat_taps, .{ m, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkTapsArgs{
                .res_va = res_s.va,
                .out_va = taps_s.va,
                .m_tokens = m,
                .hc_mult = hc,
                .hidden = h,
                .tap_idx = @intCast(ti),
                .n_taps = n_taps,
                .io_flags = 3,
            });
        }
        try submitAndSync(device, q, sig, mk.safe_scale_f32_to_f16, .{ m, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41SafeScaleF32ToF16Args{
            .src_va = taps_s.va,
            .dst_va = f16_s.va,
            .m_tokens = m,
            .row_elems = n_taps * h,
            .max_abs_target = 16384.0,
            .pad0 = 0,
        });
        const got = try allocator.alloc(u16, m * n_taps * h);
        defer allocator.free(got);
        try arena.copyOut(device, std.mem.sliceAsBytes(got), f16_s);
        // Row 0 max is 37500.0 (> 16384.0 -> scaled to 16384.0), row 1 is <= 27.5 (unscaled)
        for (got) |bits| {
            const v = f16BitsToF64(bits);
            if (!std.math.isFinite(v)) return error.ParityMismatch;
        }
        const diff0 = @abs(f16BitsToF64(got[0]) - 16384.0);
        if (!(diff0 < 16.0)) return error.ParityMismatch;
        try out.print("  [9/9] f32_res_safe_scale PASS (row0_d0={d:.1})\n", .{f16BitsToF64(got[0])});
    }

    // 10. Wave 5C batched m<=8 MXFP8, MXFP4, and contiguous 8-group wo_a parity
    if (mk.mxfp8_gemv_m8 != null and mk.mxfp4_gemv_m8 != null and mk.mxfp8_wo_a_gemv != null) {
        const bm: usize = 5;
        const bn: usize = 64;
        const bk: usize = 128;
        const a_h = try allocator.alloc(u16, bm * bk);
        defer allocator.free(a_h);
        for (a_h, 0..) |*p, i| p.* = f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.15);
        const w8_q = try allocator.alloc(u8, bn * bk);
        defer allocator.free(w8_q);
        for (w8_q, 0..) |*p, i| p.* = @intCast(((i * 17 + 5) % 90) | (if ((i & 1) != 0) @as(usize, 0x80) else 0));
        const w8_sc = try allocator.alloc(u8, bn * (bk / 32));
        defer allocator.free(w8_sc);
        for (w8_sc, 0..) |*p, i| p.* = @intCast(125 + (i % 5));
        const w4_q = try allocator.alloc(u8, bn * (bk / 2));
        defer allocator.free(w4_q);
        for (w4_q, 0..) |*p, i| p.* = encodeE2M1Nib(i * 3) | (encodeE2M1Nib(i * 5 + 2) << 4);

        const a_s = try arena.allocUpload(device, std.mem.sliceAsBytes(a_h), 256);
        const w8q_s = try arena.allocUpload(device, w8_q, 256);
        const w8s_s = try arena.allocUpload(device, w8_sc, 256);
        const w4q_s = try arena.allocUpload(device, w4_q, 256);
        const out_ref = try arena.alloc(bm * bn * 2, 256);
        const out_got = try arena.alloc(bm * bn * 2, 256);
        const ref_h = try allocator.alloc(u16, bm * bn);
        defer allocator.free(ref_h);
        const got_h = try allocator.alloc(u16, bm * bn);
        defer allocator.free(got_h);

        var a8 = abi.Hix2Mxfp8GemmArgs{
            .a_va = a_s.va,
            .a_scale_va = 0,
            .b_q_va = w8q_s.va,
            .b_scale_va = w8s_s.va,
            .c_va = out_ref.va,
            .m_tokens = bm,
            .n_rows = bn,
            .k_cols = bk,
            .ldc = bn,
            .group_size = 32,
            .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
            .a_scale_k_groups = 0,
            .out_f32 = 0,
            .use_slc = 0,
            .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
        };
        try submitAndSync(device, q, sig, mk.mxfp8_gemv, .{ (bn + 1) / 2, bm, 1 }, .{ 64, 1, 1 }, a8);
        a8.c_va = out_got.va;
        try submitAndSync(device, q, sig, mk.mxfp8_gemv_m8.?, .{ (bn + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, a8);
        try arena.copyOut(device, std.mem.sliceAsBytes(ref_h), out_ref);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_h), out_got);
        var e8: f64 = 0.0;
        for (ref_h, got_h) |r, g| e8 = @max(e8, @abs(f16BitsToF64(r) - f16BitsToF64(g)));
        if (!(e8 < 1e-3)) {
            try out.print("  [10/10] FAIL e8={e:.2}\n", .{e8});
            return error.ParityMismatch;
        }
        const mxfp_mod_p = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "mxfp_gemm.hsaco");
        if (device.getKernel(mxfp_mod_p, "hix2_mxfp8_w8a16_gemv_m8_16t") catch null) |k_16t| {
            try submitAndSync(device, q, sig, k_16t, .{ (bn + 7) / 8, 1, 1 }, .{ 128, 1, 1 }, a8);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_h), out_got);
            var e16t: f64 = 0.0;
            for (ref_h, got_h) |r, g| e16t = @max(e16t, @abs(f16BitsToF64(r) - f16BitsToF64(g)));
            if (!(e16t < 1e-3)) {
                try out.print("  [10/10] FAIL m8_16t e={e:.2}\n", .{e16t});
                return error.ParityMismatch;
            }
        }
        if (device.getKernel(mxfp_mod_p, "hix2_mxfp8_w13_swiglu_m8") catch null) |k_w13_sw| {
            const k_w13_sw_w1 = try device.getKernel(mxfp_mod_p, "hix2_mxfp8_w13_swiglu_m8_w1");
            const out_up_ref = try arena.alloc(bm * bn * 2, 256);
            const up_h = try allocator.alloc(u16, bm * bn);
            defer allocator.free(up_h);
            var a8_3 = a8;
            a8_3.b_q_va = w8q_s.va;
            a8_3.b_scale_va = w8s_s.va;
            a8_3.c_va = out_up_ref.va;
            try submitAndSync(device, q, sig, mk.mxfp8_gemv_m8.?, .{ (bn + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, a8_3);
            try arena.copyOut(device, std.mem.sliceAsBytes(up_h), out_up_ref);
            const sw_a = abi.Hix2Mxfp8W13SwigluArgs{
                .a_va = a_s.va,
                .w1_q_va = w8q_s.va,
                .w1_scale_va = w8s_s.va,
                .w3_q_va = w8q_s.va,
                .w3_scale_va = w8s_s.va,
                .c_va = out_got.va,
                .m_tokens = bm,
                .n_rows = bn,
                .k_cols = bk,
                .ldc = bn,
                .group_size = 32,
                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
                .limit = 10.0,
            };
            for ([_]hal.KernelDesc{ k_w13_sw, k_w13_sw_w1 }, [_]u32{ (bn + 3) / 4, bn }, [_]u32{ 128, 32 }) |ks, gx, bx| {
                try submitAndSync(device, q, sig, ks, .{ gx, 1, 1 }, .{ bx, 1, 1 }, sw_a);
                try arena.copyOut(device, std.mem.sliceAsBytes(got_h), out_got);
                var sum_sq_err: f64 = 0.0;
                var sum_sq_ref: f64 = 0.0;
                var esw: f64 = 0.0;
                for (ref_h, up_h, got_h) |rg, ru, got_v| {
                    var gv = f16BitsToF64(rg);
                    var uv = f16BitsToF64(ru);
                    if (gv > 10.0) gv = 10.0;
                    uv = @max(-10.0, @min(10.0, uv));
                    const ref_sw: f64 = @floatCast(@as(f16, @floatCast((gv / (1.0 + @exp(-gv))) * uv)));
                    const d = ref_sw - f16BitsToF64(got_v);
                    sum_sq_err += d * d;
                    sum_sq_ref += ref_sw * ref_sw;
                    esw = @max(esw, @abs(d));
                }
                const rel_l2 = if (sum_sq_ref > 0.0) @sqrt(sum_sq_err / sum_sq_ref) else @sqrt(sum_sq_err);
                if (!(rel_l2 < 1e-3 and esw <= 5e-2)) {
                    try out.print("  [10/10] FAIL w13_swiglu rel_l2={e:.2} max_abs={e:.2}\n", .{ rel_l2, esw });
                    return error.ParityMismatch;
                }
            }
        }

        var a4 = abi.Hix2Mxfp4GemmArgs{
            .a_va = a_s.va,
            .a_scale_va = 0,
            .b_q_va = w4q_s.va,
            .b_scale_va = w8s_s.va,
            .c_va = out_ref.va,
            .m_tokens = bm,
            .n_rows = bn,
            .k_cols = bk,
            .ldc = bn,
            .out_f32 = 0,
            .use_slc = 0,
            .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
            .split_k = 0,
        };
        try submitAndSync(device, q, sig, mk.mxfp4_gemv, .{ (bn + 1) / 2, bm, 1 }, .{ 64, 1, 1 }, a4);
        a4.c_va = out_got.va;
        try submitAndSync(device, q, sig, mk.mxfp4_gemv_m8.?, .{ (bn + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, a4);
        try arena.copyOut(device, std.mem.sliceAsBytes(ref_h), out_ref);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_h), out_got);
        var e4: f64 = 0.0;
        for (ref_h, got_h) |r, g| e4 = @max(e4, @abs(f16BitsToF64(r) - f16BitsToF64(g)));
        if (!(e4 < 1e-3)) {
            try out.print("  [10/10] FAIL e4={e:.2}\n", .{e4});
            return error.ParityMismatch;
        }

        // Batched 4-group wo_a (group_k=32, group_n=16 => total_k=128, total_n=64)
        const og: usize = 4;
        const gn: usize = 16;
        const gk: usize = 32;
        const woa_a = abi.Hix2Ds41Mxfp8WoAArgs{
            .a_va = a_s.va,
            .b_q_va = w8q_s.va,
            .b_scale_va = w8s_s.va,
            .c_va = out_got.va,
            .m_tokens = bm,
            .o_groups = og,
            .group_n = gn,
            .group_k = gk,
            .q_stride = gn * gk,
            .sc_stride = gn * (gk / 32),
            .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
            .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
        };
        try submitAndSync(device, q, sig, mk.mxfp8_wo_a_gemv.?, .{ (gn + 3) / 4, og, 1 }, .{ 128, 1, 1 }, woa_a);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_h), out_got);
        var ew: f64 = 0.0;
        for (0..bm) |mi| {
            for (0..og) |gi| {
                for (0..gn) |ni| {
                    const sc_val: f64 = @floatCast(mxfp.ue8m0OcpToF32(w8_sc[gi * gn + ni]));
                    var acc: f64 = 0.0;
                    for (0..gk) |ki| {
                        const qb = w8_q[gi * gn * gk + ni * gk + ki];
                        acc += f16BitsToF64(a_h[mi * bk + gi * gk + ki]) * (@as(f64, mxfp.fp8E4m3ToF32(qb)) * sc_val);
                    }
                    const diff = @abs(f16BitsToF64(got_h[mi * bn + gi * gn + ni]) - acc);
                    ew = @max(ew, diff);
                    if (!(diff <= @max(1e-2, @abs(acc) * 2e-3))) {
                        try out.print("  [10/10] FAIL ew={e:.2} acc={e:.2}\n", .{ diff, acc });
                        return error.ParityMismatch;
                    }
                }
            }
        }
        try out.print("  [10/10] w5c mxfp8_m8/mxfp4_m8/wo_a_gemv PASS (e8={e:.2}, e4={e:.2}, ewoa={e:.2})\n", .{ e8, e4, ew });
        if (mk.mxfp8_wo_a_gemm) |k_woa_gemm| {
            const gm: u32 = 65;
            const gog: u32 = 2;
            const ggn: u32 = 32;
            const ggk: u32 = 64;
            const ga_h = try allocator.alloc(u16, gm * gog * ggk);
            defer allocator.free(ga_h);
            const ggot_h = try allocator.alloc(u16, gm * gog * ggn);
            defer allocator.free(ggot_h);
            for (ga_h, 0..) |*p, i| p.* = f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast((i * 7 + 3) % 17)) - 8)) * 0.12);
            const ga_s = try arena.allocUpload(device, std.mem.sliceAsBytes(ga_h), 256);
            const gout_s = try arena.alloc(@as(usize, gm) * gog * ggn * 2, 256);
            const woa_gm = abi.Hix2Ds41Mxfp8WoAArgs{
                .a_va = ga_s.va,
                .b_q_va = w8q_s.va,
                .b_scale_va = w8s_s.va,
                .c_va = gout_s.va,
                .m_tokens = gm,
                .o_groups = gog,
                .group_n = ggn,
                .group_k = ggk,
                .q_stride = ggn * ggk,
                .sc_stride = ggn * (ggk / 32),
                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
            };
            try submitAndSync(device, q, sig, k_woa_gemm, .{ (ggn + 63) / 64, (gm + 63) / 64, gog }, .{ 128, 1, 1 }, woa_gm);
            try arena.copyOut(device, std.mem.sliceAsBytes(ggot_h), gout_s);
            var ewg: f64 = 0.0;
            for (0..gm) |mi| {
                for (0..gog) |gi| {
                    for (0..ggn) |ni| {
                        var acc: f64 = 0.0;
                        for (0..ggk) |ki| {
                            const gidx = ki / 32;
                            const sc_val: f64 = @floatCast(mxfp.ue8m0OcpToF32(w8_sc[(gi * ggn + ni) * (ggk / 32) + gidx]));
                            const qb = w8_q[gi * ggn * ggk + ni * ggk + ki];
                            acc += f16BitsToF64(ga_h[mi * (gog * ggk) + gi * ggk + ki]) * (@as(f64, mxfp.fp8E4m3ToF32(qb)) * sc_val);
                        }
                        const diff = @abs(f16BitsToF64(ggot_h[mi * (gog * ggn) + gi * ggn + ni]) - acc);
                        ewg = @max(ewg, diff);
                        if (!(diff <= @max(1e-2, @abs(acc) * 2e-3))) {
                            try out.print("  [10b/10] FAIL wo_a_gemm e={e:.2} acc={e:.2}\n", .{ diff, acc });
                            return error.ParityMismatch;
                        }
                    }
                }
            }
            try out.print("  [10b/10] mxfp8_wo_a_gemm (M={d} G={d} N={d} K={d}) PASS (err={e:.2})\n", .{ gm, gog, ggn, ggk, ewg });
        }
    }

    // 11. Multi-GPU Engram per-rank module ownership + concurrent dispatch parity (when --gpus lists >1 GPU)
    if (gpu_list.len > 1) {
        const m: usize = 3;
        const n_cols: usize = 4;
        const emb_hd: usize = 64;
        const k_in: usize = n_cols * emb_hd;
        const hc: usize = 4;
        const h: usize = 128;
        const out_rows: usize = (hc + 1) * h;

        const raw_q = try allocator.alloc(u8, m * n_cols * emb_hd);
        defer allocator.free(raw_q);
        const raw_sc = try allocator.alloc(u8, m * n_cols * (emb_hd / 32));
        defer allocator.free(raw_sc);
        const wkv_q = try allocator.alloc(u8, out_rows * k_in);
        defer allocator.free(wkv_q);
        const wkv_sc = try allocator.alloc(u8, out_rows * (k_in / 32));
        defer allocator.free(wkv_sc);
        const res_init = try allocator.alloc(u16, m * hc * h);
        defer allocator.free(res_init);
        const qk_w = try allocator.alloc(f32, hc * h);
        defer allocator.free(qk_w);

        for (raw_q, 0..) |*p, i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.125;
            p.* = encodeF8E4M3Approx(v);
        }
        @memset(raw_sc, 127);
        for (wkv_q, 0..) |*p, i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 5) % 11)) - 5)) * 0.0625;
            p.* = encodeF8E4M3Approx(v);
        }
        @memset(wkv_sc, 127);
        for (res_init, 0..) |*p, i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.25;
            p.* = f32ToF16Bits(v);
        }
        for (qk_w, 0..) |*p, i| {
            p.* = 0.75 + @as(f32, @floatFromInt(i % 5)) * 0.125;
        }

        const RankCtx = struct {
            dev_idx: u32,
            owns_q_sig: bool,
            q: hal.QueueHandle,
            sig: hal.Signal,
            sig_ptr: *hal.Signal,
            arena: VramArena,
            res_s: arena_mod.VramSlice,
        };
        const r_ctxs = try allocator.alloc(RankCtx, gpu_list.len);
        defer allocator.free(r_ctxs);
        var inited: usize = 0;
        defer {
            for (r_ctxs[0..inited]) |*rc| {
                rc.arena.deinit(device);
                if (rc.owns_q_sig) {
                    device.freeSignal(rc.dev_idx, rc.sig);
                    device.destroyQueue(rc.q);
                }
            }
        }

        for (gpu_list, 0..) |dev_i, ri| {
            const owns = (ri > 0);
            var own_local = true;
            const r_q = if (owns) try device.createQueue(dev_i, .normal) else q;
            errdefer if (owns and own_local) device.destroyQueue(r_q);
            var r_sig: hal.Signal = undefined;
            if (owns) r_sig = try device.allocSignal(dev_i);
            errdefer if (owns and own_local) device.freeSignal(dev_i, r_sig);

            const r_mk = try mtp_mod.MtpKernels.load(allocator, io, device, dev_i, hsaco_dir);
            const r_em = try device.loadHsacoFile(allocator, io, dev_i, hsaco_dir, "dsv41_engram_mtp.hsaco");
            const r_deq = try device.getKernel(r_em, "hix2_ds41_engram_dequant_f8_to_f16");
            const r_gate = try device.getKernel(r_em, "hix2_ds41_engram_gate_add");

            var r_arena = try VramArena.init(device, dev_i, 2 * 1024 * 1024, mem_kind);
            errdefer if (own_local) r_arena.deinit(device);

            const raw_q_s = try r_arena.allocUpload(device, raw_q, 256);
            const raw_sc_s = try r_arena.allocUpload(device, raw_sc, 256);
            const wkv_q_s = try r_arena.allocUpload(device, wkv_q, 256);
            const wkv_sc_s = try r_arena.allocUpload(device, wkv_sc, 256);
            const res_s = try r_arena.allocUpload(device, std.mem.sliceAsBytes(res_init), 256);
            const qk_s = try r_arena.allocUpload(device, std.mem.sliceAsBytes(qk_w), 256);
            const emb_s = try r_arena.alloc(m * k_in * 2, 256);
            const kv_s = try r_arena.alloc(m * out_rows * 2, 256);

            r_ctxs[ri] = .{
                .dev_idx = dev_i,
                .owns_q_sig = owns,
                .q = r_q,
                .sig = r_sig,
                .sig_ptr = undefined,
                .arena = r_arena,
                .res_s = res_s,
            };
            r_ctxs[ri].sig_ptr = if (owns) &r_ctxs[ri].sig else sig;
            inited += 1;
            own_local = false;

            try device.submitKernelEx(r_q, r_deq, .{ m * n_cols, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41EngramDequantArgs{
                .raw_q_va = raw_q_s.va,
                .raw_sc_va = raw_sc_s.va,
                .out_f16_va = emb_s.va,
                .token_mask_va = 0,
                .m_tokens = @intCast(m),
                .n_hash_cols = @intCast(n_cols),
                .head_dim = @intCast(emb_hd),
                .pad0 = 0,
            }), null, .{ .flush_doorbell = false });
            try mtp_mod.launchMxfp8Matmul(device, r_q, &r_mk, .{
                .q_va = wkv_q_s.va,
                .sc_va = wkv_sc_s.va,
                .n_rows = @intCast(out_rows),
                .k_cols = @intCast(k_in),
            }, emb_s.va, @intCast(m), kv_s.va);
            try device.submitKernelEx(r_q, r_gate, .{ m, hc, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41EngramGateArgs{
                .res_va = res_s.va,
                .kv_va = kv_s.va,
                .qk_weight_va = qk_s.va,
                .token_mask_va = 0,
                .m_tokens = @intCast(m),
                .hc_mult = @intCast(hc),
                .hidden = @intCast(h),
                .res_is_f32 = 0,
                .rms_eps = 1e-6,
                .clamp_value = 1e-6,
                .inv_sqrt_dim = 1.0 / @sqrt(@as(f32, @floatFromInt(h))),
                .pad1 = 0,
            }), r_ctxs[ri].sig_ptr, .{});
        }

        const ref_out = try allocator.alloc(u16, m * hc * h);
        defer allocator.free(ref_out);
        const rank_out = try allocator.alloc(u16, m * hc * h);
        defer allocator.free(rank_out);
        for (r_ctxs[0..inited], 0..) |*rc, ri| {
            try device.waitSignal(rc.q, rc.sig_ptr, 10_000_000_000);
            try rc.arena.copyOut(device, std.mem.sliceAsBytes(rank_out), rc.res_s);
            for (rank_out) |bits| {
                if (!std.math.isFinite(f16BitsToF64(bits))) return error.ParityMismatch;
            }
            if (ri == 0) {
                @memcpy(ref_out, rank_out);
                if (std.mem.eql(u16, ref_out, res_init)) return error.ParityMismatch;
            } else {
                if (!std.mem.eql(u16, ref_out, rank_out)) return error.ParityMismatch;
            }
        }
        try out.print("  [11/11] multi_gpu_engram_dispatch PASS (tp={d}, bit_exact=true)\n", .{gpu_list.len});
    }

    try out.print("[deepseek-engram-mtp] ALL PARITY GATES PASSED\n", .{});
    try out.flush();
}
