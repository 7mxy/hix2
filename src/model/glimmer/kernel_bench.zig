//! Standalone 10-second single-kernel microbench suite for Muse-Glimmer-1.5 + DFlash-2.
//! Usage: `hix2 bench glimmer-kernels --gpus 0 [--wmma auto|on|off] [--iters 15]`
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const kv_pager = @import("../../mem/kv_pager.zig");
const cfgm = @import("config.zig");
const types = @import("types.zig");

const Arena = arena_mod.VramArena;
const nowNs = util.common.nowNs;

const ShapeSpec = struct {
    name: []const u8,
    n: u32,
    k: u32,
    layers: u32,
};

const BenchStats = struct {
    avg_us: f64,
    best_us: f64,
    wall_avg_us: f64,
    has_gpu_ts: bool,
};

const SignalPool = struct {
    device: hal.DeviceHAL,
    dev_idx: u32,
    sigs: []hal.Signal,

    fn init(allocator: std.mem.Allocator, device: hal.DeviceHAL, dev_idx: u32, count: usize) !SignalPool {
        const sigs = try allocator.alloc(hal.Signal, count);
        errdefer allocator.free(sigs);
        var allocated: usize = 0;
        errdefer for (0..allocated) |i| device.freeSignal(dev_idx, sigs[i]);
        for (0..count) |i| {
            sigs[i] = try device.allocSignal(dev_idx);
            allocated += 1;
        }
        return .{ .device = device, .dev_idx = dev_idx, .sigs = sigs };
    }

    fn deinit(self: *SignalPool, allocator: std.mem.Allocator) void {
        for (self.sigs) |s| self.device.freeSignal(self.dev_idx, s);
        allocator.free(self.sigs);
    }
};

const KernelDispatch = struct {
    kern: hal.KernelDesc,
    grid: [3]u32,
    block: [3]u32,
    args_bytes: []const u8,
};

fn batchDispatchOpts(is_last: bool) hal.DispatchOpts {
    return .{
        .barrier = true,
        .release = if (is_last) .system else .agent,
        .suppress_doorbell = !is_last,
        .flush_doorbell = is_last,
    };
}

fn ticksToUs(ticks: u64, sys_freq: u64) f64 {
    return @as(f64, @floatFromInt(ticks)) * 1.0e6 / @as(f64, @floatFromInt(sys_freq));
}

fn benchKernelList(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    warmup_sig: *hal.Signal,
    pool: *SignalPool,
    sys_freq: u64,
    iters: u32,
    dispatches: []const KernelDispatch,
) !BenchStats {
    const warmup_iters: u32 = 3;
    for (0..warmup_iters) |wi| {
        const is_last_w = (wi + 1 == warmup_iters);
        for (dispatches, 0..) |d, di| {
            const s: ?*hal.Signal = if (is_last_w and di + 1 == dispatches.len) warmup_sig else null;
            try device.submitKernelEx(q, d.kern, d.grid, d.block, 0, d.args_bytes, s, .{ .barrier = true, .flush_doorbell = s != null });
        }
    }
    try device.waitSignal(q, warmup_sig, 30_000_000_000);

    const k_cnt = dispatches.len;
    const per_iter_ts = (@as(usize, iters) * k_cnt <= pool.sigs.len);

    const wall_t0 = nowNs();
    var wait_sig: *hal.Signal = undefined;
    for (0..iters) |it| {
        const is_last_iter = (it + 1 == iters);
        for (dispatches, 0..) |d, di| {
            const is_last_pkt = is_last_iter and (di + 1 == k_cnt);
            const s: ?*hal.Signal = if (per_iter_ts)
                &pool.sigs[it * k_cnt + di]
            else if (it == 0 and di == 0)
                &pool.sigs[0]
            else if (is_last_pkt)
                &pool.sigs[1]
            else
                null;
            if (is_last_pkt) wait_sig = s.?;
            try device.submitKernelEx(q, d.kern, d.grid, d.block, 0, d.args_bytes, s, batchDispatchOpts(is_last_pkt));
        }
    }
    try device.waitSignal(q, wait_sig, 60_000_000_000);
    const wall_t1 = nowNs();
    const wall_avg_us = @as(f64, @floatFromInt(wall_t1 - wall_t0)) / (1000.0 * @as(f64, @floatFromInt(iters)));

    if (per_iter_ts) {
        var gpu_sum_us: f64 = 0.0;
        var gpu_best_us: f64 = std.math.inf(f64);
        var valid_cnt: usize = 0;
        for (0..iters) |it| {
            const ts0 = device.readSignalTs(&pool.sigs[it * k_cnt]);
            const ts1 = device.readSignalTs(&pool.sigs[it * k_cnt + k_cnt - 1]);
            if (ts0.start_ts != 0 and ts1.end_ts > ts0.start_ts) {
                const us = ticksToUs(ts1.end_ts - ts0.start_ts, sys_freq);
                gpu_sum_us += us;
                gpu_best_us = @min(gpu_best_us, us);
                valid_cnt += 1;
            }
        }
        if (valid_cnt == iters) {
            return .{
                .avg_us = gpu_sum_us / @as(f64, @floatFromInt(iters)),
                .best_us = gpu_best_us,
                .wall_avg_us = wall_avg_us,
                .has_gpu_ts = true,
            };
        }
    }
    return .{
        .avg_us = wall_avg_us,
        .best_us = wall_avg_us,
        .wall_avg_us = wall_avg_us,
        .has_gpu_ts = false,
    };
}

fn fq4WeightBytes(n: u64, k: u64) f64 {
    const ng = k / 256;
    return @floatFromInt((n * k) / 2 + 2 * n * ng * 2);
}

pub fn runBenchGlimmerKernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    wmma_mode: util.common.WmmaMode,
    iters_in: u32,
    out: anytype,
) !void {
    const t_all0 = nowNs();
    const dev_idx: u32 = if (topo.num_gpus > 0) topo.gpus[0].dev_idx else 0;
    const gfx_target = device.gfxTarget(dev_idx);
    const wmma_on = try cfgm.resolveWmmaEnabled(gfx_target, wmma_mode);
    const iters: u32 = if (iters_in >= 200) 16 else @max(iters_in, 1);
    const sys_freq: u64 = if (device.getClockCounters(dev_idx)) |ck|
        (if (ck.system_freq > 0) ck.system_freq else 100_000_000)
    else |_|
        100_000_000;

    try out.print(
        "[glimmer-kernels] gfxTarget={d} wmma={} iters={d} sys_freq={d}Hz\n",
        .{ gfx_target, wmma_on, iters, sys_freq },
    );
    try out.flush();

    const k = try types.loadKernels(allocator, io, device, dev_idx, hsaco_dir, false, false, true, false);
    var pool = try SignalPool.init(allocator, device, dev_idx, @as(usize, iters) * 4);
    defer pool.deinit(allocator);

    // Total arena ~1.13 GiB: largest linear weight (lm_head 202048x6656 = 673 MiB) + 128K i8 KV pool (~75 MiB) + scratch
    var arena = try Arena.init(device, dev_idx, 1160 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const H: u32 = cfgm.GlimmerDefaults.hidden_size; // 6656
    const I: u32 = cfgm.GlimmerDefaults.intermediate_size; // 19968
    const Q_heads: u32 = cfgm.GlimmerDefaults.num_attention_heads; // 32
    const KV_heads: u32 = cfgm.GlimmerDefaults.num_key_value_heads; // 2
    const hd: u32 = cfgm.GlimmerDefaults.head_dim; // 128
    const V: u32 = cfgm.GlimmerDefaults.vocab_size; // 202048
    const max_m: u32 = 1024;
    const max_k: u32 = I;
    const max_grp: u32 = max_k / 256;

    const w_packed = try arena.alloc(@as(usize, V) * (H / 2), 256);
    const w_scale = try arena.alloc(@as(usize, V) * (H / 256) * 2, 256);
    const w_offset = try arena.alloc(@as(usize, V) * (H / 256) * 2, 256);
    const x_f16 = try arena.alloc(@as(usize, max_m) * max_k * 2, 256);
    const r_f16 = try arena.alloc(@as(usize, max_m) * H * 2, 256);
    const n_w = try arena.alloc(@as(usize, H) * 4, 256);
    const x_i8 = try arena.alloc(@as(usize, max_m) * max_k, 256);
    const x_sc = try arena.alloc(@as(usize, max_m) * 4, 256);
    const x_gsum = try arena.alloc(@as(usize, max_m) * max_grp * 4, 256);
    const y_out = try arena.alloc(48 * 1024 * 1024, 256); // >= max(16*V*4, max_m*I*2)
    const part_val = try arena.alloc(16 * 64 * 4, 256);
    const part_idx = try arena.alloc(16 * 64 * 4, 256);
    const out_tok = try arena.alloc(16 * 4, 256);
    const out_tval = try arena.alloc(16 * 4, 256);
    const q_buf = try arena.alloc(@as(usize, max_m) * Q_heads * hd * 2, 256);
    const q_prep = try arena.alloc(@as(usize, max_m) * Q_heads * hd * 2, 256);
    const gate_buf = try arena.alloc(@as(usize, max_m) * Q_heads * hd * 2, 256);
    const k_buf = try arena.alloc(@as(usize, max_m) * KV_heads * hd * 2, 256);
    const v_buf = try arena.alloc(@as(usize, max_m) * KV_heads * hd * 2, 256);
    const mlp_up = try arena.alloc(@as(usize, max_m) * I * 2, 256);
    const part_buf = try arena.alloc(64 * Q_heads * 16 * (hd + 2) * 4, 256);
    const df_q = try arena.alloc(16 * H * 2, 256);
    const df_k = try arena.alloc(16 * 8 * hd * 2, 256);

    // 262,144 tokens KV pool (16,384 blocks * 2 * 2 * 16 * 144B = 151 MiB -> cap at 131,072 unique blocks = 75 MiB, cyclic above 128K!)
    const phys_kv_blks: u32 = 8192; // 131,072 tokens of real INT8 KV blocks (~75.5 MiB)
    const blk_bytes = kv_pager.bytesPerBlock(.int8_per32, KV_heads, hd, 16);
    const kv_pool = try arena.alloc(@as(usize, phys_kv_blks) * blk_bytes, 256);
    const max_bt_entries: u32 = 16384; // 262,144 tokens
    const bt_host = try allocator.alloc(u32, max_bt_entries);
    defer allocator.free(bt_host);
    for (0..max_bt_entries) |bi| bt_host[bi] = @intCast(bi % phys_kv_blks);
    const bt_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(bt_host), 256);
    _ = df_q;
    _ = df_k;

    const shapes = [_]ShapeSpec{
        .{ .name = "q_proj   (4096x6656)", .n = 4096, .k = 6656, .layers = 52 },
        .{ .name = "k_proj   (256x6656) ", .n = 256, .k = 6656, .layers = 52 },
        .{ .name = "v_proj   (256x6656) ", .n = 256, .k = 6656, .layers = 52 },
        .{ .name = "gate_pr  (4096x6656)", .n = 4096, .k = 6656, .layers = 52 },
        .{ .name = "o_proj   (6656x4096)", .n = 6656, .k = 4096, .layers = 52 },
        .{ .name = "mlp_gate (19968x6656)", .n = 19968, .k = 6656, .layers = 52 },
        .{ .name = "mlp_up   (19968x6656)", .n = 19968, .k = 6656, .layers = 52 },
        .{ .name = "mlp_down (6656x19968)", .n = 6656, .k = 19968, .layers = 52 },
        .{ .name = "lm_head  (202Kx6656)", .n = V, .k = 6656, .layers = 1 },
    };

    // -----------------------------------------------------------------------
    // 1. Activation Quantizer (fq4_quant_a8)
    // -----------------------------------------------------------------------
    try out.print("\n=== 1. fq4_quant_a8 ===\n", .{});
    for ([_]u32{ 1, 16, 512 }) |m| {
        for ([_]u32{ 4096, 6656, 19968 }) |kc| {
            const qa = abi.Hix2Fq4QuantA8Args{
                .x_va = x_f16.va,
                .out_i8_va = x_i8.va,
                .out_sc_va = x_sc.va,
                .out_gsum_va = x_gsum.va,
                .n_rows = m,
                .k_cols = kc,
                .x_stride = 0,
                .group_size = 256,
            };
            const st = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = k.fq4_quant_a8,
                .grid = .{ m, 1, 1 },
                .block = .{ 256, 1, 1 },
                .args_bytes = std.mem.asBytes(&qa),
            }});
            const rw_bytes: f64 = @floatFromInt(@as(u64, m) * kc * 3); // 2B read + 1B write
            const gbps = rw_bytes / (st.avg_us * 1e3);
            try out.print("  quant_a8 m={d:<3} K={d:<5}: avg={d:7.2}us best={d:7.2}us  bw={d:6.1} GB/s\n", .{ m, kc, st.avg_us, st.best_us, gbps });
        }
    }

    // -----------------------------------------------------------------------
    // 2. Decode GEMV (m=1, 4) across production shapes
    // -----------------------------------------------------------------------
    try out.print("\n=== 2. fq4_gemv (CtaSk=4 vs CtaSk=1) ===\n", .{});
    var dec1_gemv_ms: f64 = 0.0;
    for ([_]u32{ 1, 4 }) |m| {
        var total_m_ms: f64 = 0.0;
        for (shapes) |sh| {
            const use_sk4 = (sh.n <= 32768 and (sh.n & 1) == 0);
            const ga = abi.Hix2Fq4GemvA8Args{
                .packed_va = w_packed.va,
                .scale_va = w_scale.va,
                .offset_va = w_offset.va,
                .x_i8_va = x_i8.va,
                .x_sc_va = x_sc.va,
                .x_gsum_va = x_gsum.va,
                .out_va = y_out.va,
                .m_tokens = m,
                .n_rows = sh.n,
                .k_cols = sh.k,
                .out_stride = sh.n,
                .group_size = 256,
                .out_f32 = @intFromBool(sh.layers == 1),
                .use_slc = 1,
                .out_mult = 1.0,
                .layout = 0,
                .split_k = 1,
            };
            const kern = if (use_sk4) k.fq4_gemv_a8_cta_sk4 else k.fq4_gemv_a8;
            const gx: u32 = if (use_sk4) (sh.n + 1) / 2 else (sh.n + 3) / 4;
            const blk: u32 = if (use_sk4) 256 else 128;
            const st = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = kern,
                .grid = .{ gx, 1, 1 },
                .block = .{ blk, 1, 1 },
                .args_bytes = std.mem.asBytes(&ga),
            }});
            const wbytes = fq4WeightBytes(sh.n, sh.k);
            const gbps = wbytes / (st.avg_us * 1e3);
            const tot_ms = (st.avg_us * @as(f64, @floatFromInt(sh.layers))) / 1000.0;
            total_m_ms += tot_ms;
            try out.print(
                "  m={d} {s} ({s}): avg={d:7.2}us  bw={d:6.1} GB/s ({d:4.1}%)  x{d}={d:5.2}ms\n",
                .{ m, sh.name, if (use_sk4) "sk4" else "sk1", st.avg_us, gbps, gbps / 9.60, sh.layers, tot_ms },
            );
        }
        try out.print("  --> total linear weights m={d}: {d:.2} ms\n", .{ m, total_m_ms });
        if (m == 1) dec1_gemv_ms = total_m_ms;
    }

    try out.print("\n=== 2b. fq4_gemv_k32 (ktile32 uint4 coalesced) ===\n", .{});
    for ([_]u32{ 1, 4 }) |m| {
        var total_m_ms: f64 = 0.0;
        for (shapes) |sh| {
            var ga = abi.Hix2Fq4GemvA8Args{
                .packed_va = w_packed.va,
                .scale_va = w_scale.va,
                .offset_va = w_offset.va,
                .x_i8_va = x_i8.va,
                .x_sc_va = x_sc.va,
                .x_gsum_va = x_gsum.va,
                .out_va = y_out.va,
                .m_tokens = m,
                .n_rows = sh.n,
                .k_cols = sh.k,
                .out_stride = sh.n,
                .group_size = 256,
                .out_f32 = @intFromBool(sh.layers == 1),
                .use_slc = 1,
                .out_mult = 1.0,
                .layout = abi.HIX2_FQ4_LAYOUT_KTILE32,
                .split_k = 1,
            };
            const st = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = k.fq4_gemv_a8_k32,
                .grid = .{ sh.n / 32, 1, 1 },
                .block = .{ 256, 1, 1 },
                .args_bytes = std.mem.asBytes(&ga),
            }});
            const wbytes = fq4WeightBytes(sh.n, sh.k);
            const gbps = wbytes / (st.avg_us * 1e3);
            const tot_ms = (st.avg_us * @as(f64, @floatFromInt(sh.layers))) / 1000.0;
            total_m_ms += tot_ms;
            try out.print(
                "  m={d} {s} (k32): avg={d:7.2}us  bw={d:6.1} GB/s ({d:4.1}%)  x{d}={d:5.2}ms\n",
                .{ m, sh.name, st.avg_us, gbps, gbps / 9.60, sh.layers, tot_ms },
            );
        }
        try out.print("  --> total k32 linear weights m={d}: {d:.2} ms\n", .{ m, total_m_ms });
        if (m == 1) dec1_gemv_ms = @min(dec1_gemv_ms, total_m_ms);
        const qkvg_a = abi.Hix2Fq4Multi4Args{
            .packed_va = .{ w_packed.va, w_packed.va, w_packed.va, w_packed.va },
            .scale_va = .{ w_scale.va, w_scale.va, w_scale.va, w_scale.va },
            .offset_va = .{ w_offset.va, w_offset.va, w_offset.va, w_offset.va },
            .out_va = .{ y_out.va, y_out.va, y_out.va, y_out.va },
            .t32_end = .{ 128, 136, 144, 272 },
            .x_i8_va = x_i8.va,
            .x_sc_va = x_sc.va,
            .x_gsum_va = x_gsum.va,
            .m_tokens = m,
            .k_cols = H,
            .group_size = 256,
            .out_f32 = 0,
            .use_slc = 1,
            .out_mult = 1.0,
        };
        const st_qkvg = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
            .kern = k.fq4_gemv_a8_multi4_k32,
            .grid = .{ 272, 1, 1 },
            .block = .{ 256, 1, 1 },
            .args_bytes = std.mem.asBytes(&qkvg_a),
        }});
        try out.print("  m={d} QKVGate_multi4: avg={d:7.2}us  x52={d:5.2}ms\n", .{ m, st_qkvg.avg_us, (st_qkvg.avg_us * 52.0) / 1000.0 });
    }

    // -----------------------------------------------------------------------
    // 3. M=16 DFlash-2 Verify & Prefill GEMM (m=16, 512, 1024)
    // -----------------------------------------------------------------------
    try out.print("\n=== 3. fq4_gemm legacy vs k32 vs m16_k32 (wmma={}) ===\n", .{wmma_on});
    const gemm_kern = if (wmma_on) k.fq4_gemm_a8_wmma else k.fq4_gemm_a8_nowmma;
    const gemm_k32_kern = if (wmma_on) k.fq4_gemm_a8_wmma_k32 else k.fq4_gemm_a8_nowmma_k32;
    const gemm_m16_kern = if (wmma_on) k.fq4_gemm_a8_wmma_m16_k32 else k.fq4_gemm_a8_nowmma_m16_k32;
    var m16_gemm_ms: f64 = 0.0;
    var m512_gemm_ms: f64 = 0.0;
    for ([_]u32{ 16, 512, 1024 }) |m| {
        var total_m_ms: f64 = 0.0;
        var total_k32_slc0_ms: f64 = 0.0;
        var total_k32_128_ms: f64 = 0.0;
        var total_m16_ms: f64 = 0.0;
        for (shapes) |sh| {
            if (m >= 512 and sh.layers == 1) continue; // lm_head only computes final row on prefill
            const ma = abi.Hix2Fq4GemmA8Args{
                .packed_va = w_packed.va,
                .scale_va = w_scale.va,
                .offset_va = w_offset.va,
                .x_i8_va = x_i8.va,
                .x_sc_va = x_sc.va,
                .x_gsum_va = x_gsum.va,
                .out_va = y_out.va,
                .m_tokens = m,
                .n_rows = sh.n,
                .k_cols = sh.k,
                .out_stride = sh.n,
                .group_size = 256,
                .out_f32 = @intFromBool(sh.layers == 1),
                .use_slc = 0,
                .out_mult = 1.0,
                .layout = 0,
                .split_k = 1,
            };
            const st = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = gemm_kern,
                .grid = .{ (m + 63) / 64, (sh.n + 63) / 64, 1 },
                .block = .{ 256, 1, 1 },
                .args_bytes = std.mem.asBytes(&ma),
            }});
            const tm = (m + 63) / 64;
            const tn_k32 = if (wmma_on) (sh.n + 127) / 128 else (sh.n + 63) / 64;
            const g_k32: [3]u32 = if (wmma_on) .{ tm * tn_k32, 1, 1 } else .{ tm, tn_k32, 1 };
            var ma_k32_0 = ma;
            ma_k32_0.layout = abi.HIX2_FQ4_LAYOUT_KTILE32;
            ma_k32_0.use_slc = 0;
            const st0 = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = gemm_k32_kern,
                .grid = g_k32,
                .block = .{ 256, 1, 1 },
                .args_bytes = std.mem.asBytes(&ma_k32_0),
            }});
            const tot_ms = (st.avg_us * @as(f64, @floatFromInt(sh.layers))) / 1000.0;
            const tot0_ms = (st0.avg_us * @as(f64, @floatFromInt(sh.layers))) / 1000.0;
            total_m_ms += tot_ms;
            total_k32_slc0_ms += tot0_ms;

            const ops = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(sh.n)) * @as(f64, @floatFromInt(sh.k));
            const tops0 = ops / (st0.avg_us * 1e6);
            const wbytes = fq4WeightBytes(sh.n, sh.k);

            if (m == 16) {
                const st_m16 = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                    .kern = gemm_m16_kern,
                    .grid = .{ sh.n / 32, 1, 1 },
                    .block = .{ 256, 1, 1 },
                    .args_bytes = std.mem.asBytes(&ma_k32_0),
                }});
                const tot_m16 = (st_m16.avg_us * @as(f64, @floatFromInt(sh.layers))) / 1000.0;
                total_m16_ms += tot_m16;
                const gbps_m16 = wbytes / (st_m16.avg_us * 1e3);
                try out.print(
                    "  m={d:<4} {s}: leg={d:6.1}us | k32={d:6.1}us({d:5.1}T) | m16_k32={d:6.1}us({d:5.1}GB/s) x{d}={d:5.2}ms\n",
                    .{ m, sh.name, st.avg_us, st0.avg_us, tops0, st_m16.avg_us, gbps_m16, sh.layers, tot_m16 },
                );
            } else if (wmma_on) {
                const tm128 = (m + 127) / 128;
                const tn128 = (sh.n + 127) / 128;
                const st_128 = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                    .kern = k.fq4_gemm_a8_wmma_128x128_k32,
                    .grid = .{ tm128 * tn128, 1, 1 },
                    .block = .{ 256, 1, 1 },
                    .args_bytes = std.mem.asBytes(&ma_k32_0),
                }});
                const tot128_ms = (st_128.avg_us * @as(f64, @floatFromInt(sh.layers))) / 1000.0;
                total_k32_128_ms += tot128_ms;
                const tops128 = ops / (st_128.avg_us * 1e6);
                try out.print(
                    "  m={d:<4} {s}: leg={d:6.1}us | k32_64={d:6.1}us({d:5.1}T) | k32_128={d:6.1}us({d:5.1}T) x{d}={d:5.2}ms\n",
                    .{ m, sh.name, st.avg_us, st0.avg_us, tops0, st_128.avg_us, tops128, sh.layers, tot128_ms },
                );
            } else {
                try out.print(
                    "  m={d:<4} {s}: leg={d:6.1}us | k32={d:6.1}us({d:5.1}T) x{d}={d:5.2}ms\n",
                    .{ m, sh.name, st.avg_us, st0.avg_us, tops0, sh.layers, tot0_ms },
                );
            }
        }
        if (m == 16) {
            const qkvg16_a = abi.Hix2Fq4Multi4Args{
                .packed_va = .{ w_packed.va, w_packed.va, w_packed.va, w_packed.va },
                .scale_va = .{ w_scale.va, w_scale.va, w_scale.va, w_scale.va },
                .offset_va = .{ w_offset.va, w_offset.va, w_offset.va, w_offset.va },
                .out_va = .{ y_out.va, y_out.va, y_out.va, y_out.va },
                .t32_end = .{ 128, 136, 144, 272 },
                .x_i8_va = x_i8.va,
                .x_sc_va = x_sc.va,
                .x_gsum_va = x_gsum.va,
                .m_tokens = 16,
                .k_cols = H,
                .group_size = 256,
                .out_f32 = 0,
                .use_slc = 0,
                .out_mult = 1.0,
            };
            const qkvg16_k = if (wmma_on) k.fq4_gemm_a8_wmma_m16_multi4_k32 else k.fq4_gemm_a8_nowmma_m16_multi4_k32;
            const st_qkvg16 = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = qkvg16_k,
                .grid = .{ 272, 1, 1 },
                .block = .{ 256, 1, 1 },
                .args_bytes = std.mem.asBytes(&qkvg16_a),
            }});
            try out.print("  m=16   QKVGate_multi4: avg={d:6.1}us x52={d:5.2}ms\n", .{ st_qkvg16.avg_us, (st_qkvg16.avg_us * 52.0) / 1000.0 });
            try out.print("  --> total GEMM m=16: leg={d:.2}ms | k32={d:.2}ms | m16_k32={d:.2}ms\n", .{ total_m_ms, total_k32_slc0_ms, total_m16_ms });
            m16_gemm_ms = total_m16_ms;
        } else {
            if (m == 512) {
                const qkvg512_a = abi.Hix2Fq4Multi4Args{
                    .packed_va = .{ w_packed.va, w_packed.va, w_packed.va, w_packed.va },
                    .scale_va = .{ w_scale.va, w_scale.va, w_scale.va, w_scale.va },
                    .offset_va = .{ w_offset.va, w_offset.va, w_offset.va, w_offset.va },
                    .out_va = .{ y_out.va, y_out.va, y_out.va, y_out.va },
                    .t32_end = .{ 128, 136, 144, 272 },
                    .x_i8_va = x_i8.va,
                    .x_sc_va = x_sc.va,
                    .x_gsum_va = x_gsum.va,
                    .m_tokens = 512,
                    .k_cols = H,
                    .group_size = 256,
                    .out_f32 = 0,
                    .use_slc = 0,
                    .out_mult = 1.0,
                };
                const qkvg512_k = if (wmma_on) k.fq4_gemm_a8_wmma_multi4_k32 else k.fq4_gemm_a8_nowmma_multi4_k32;
                const qkvg512_g: [3]u32 = if (wmma_on) .{ 8 * 68, 1, 1 } else .{ 8, 136, 1 };
                const st_qkvg512 = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                    .kern = qkvg512_k,
                    .grid = qkvg512_g,
                    .block = .{ 256, 1, 1 },
                    .args_bytes = std.mem.asBytes(&qkvg512_a),
                }});
                try out.print("  m=512  QKVGate_multi4: avg={d:6.1}us x52={d:5.2}ms\n", .{ st_qkvg512.avg_us, (st_qkvg512.avg_us * 52.0) / 1000.0 });
            }
            if (wmma_on) {
                try out.print("  --> total GEMM m={d}: leg={d:.2}ms | k32_64={d:.2}ms | k32_128={d:.2}ms\n", .{ m, total_m_ms, total_k32_slc0_ms, total_k32_128_ms });
                if (m == 512) m512_gemm_ms = @min(total_k32_slc0_ms, total_k32_128_ms);
            } else {
                try out.print("  --> total GEMM m={d}: leg={d:.2}ms | k32={d:.2}ms\n", .{ m, total_m_ms, total_k32_slc0_ms });
                if (m == 512) m512_gemm_ms = total_k32_slc0_ms;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 4. Norms / SwiGLU / QK-Prep / Softcap+Argmax
    // -----------------------------------------------------------------------
    try out.print("\n=== 4. Non-GEMM Ops (m=1, 16, 512) ===\n", .{});
    var dec1_misc_ms: f64 = 0.0;
    var m16_misc_ms: f64 = 0.0;
    var m512_misc_ms: f64 = 0.0;
    for ([_]u32{ 1, 16, 512 }) |m| {
        const rn_a = abi.Hix2GlimmerRmsNormArgs{
            .x_va = x_f16.va,
            .w_va = n_w.va,
            .resid_va = r_f16.va,
            .out_va = x_f16.va,
            .m_tokens = m,
            .hidden = H,
            .eps = 1e-5,
            .pad = 0,
        };
        const st_rn = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
            .kern = k.rmsnorm,
            .grid = .{ m, 1, 1 },
            .block = .{ 256, 1, 1 },
            .args_bytes = std.mem.asBytes(&rn_a),
        }});

        const pa_a = abi.Hix2GlimmerPostAddRmsNormArgs{
            .x_va = x_f16.va,
            .w_post_va = n_w.va,
            .resid_va = r_f16.va,
            .w_next_va = n_w.va,
            .out_next_va = x_f16.va,
            .m_tokens = m,
            .hidden = H,
            .eps_post = 1e-8,
            .eps_next = 1e-5,
        };
        const st_pa = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
            .kern = k.post_add_rmsnorm,
            .grid = .{ m, 1, 1 },
            .block = .{ 256, 1, 1 },
            .args_bytes = std.mem.asBytes(&pa_a),
        }});

        const n_mlp: u64 = @as(u64, m) * I;
        const sg_a = abi.Hix2GlimmerSwigluArgs{ .gate_va = x_f16.va, .up_va = mlp_up.va, .out_va = x_f16.va, .n = n_mlp };
        const st_sg = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
            .kern = k.swiglu,
            .grid = .{ @intCast((n_mlp + 255) / 256), 1, 1 },
            .block = .{ 256, 1, 1 },
            .args_bytes = std.mem.asBytes(&sg_a),
        }});

        const qk_a = abi.Hix2GlimmerQkPrepArgs{
            .q_va = q_buf.va,
            .k_va = k_buf.va,
            .v_va = v_buf.va,
            .q_norm_w_va = 0,
            .k_norm_w_va = 0,
            .q_out_va = q_prep.va,
            .kv_pool_va = kv_pool.va,
            .block_table_va = bt_dev.va,
            .batch_bt_va = 0,
            .batch_pos_va = 0,
            .m_tokens = m,
            .pos_start = 0,
            .num_q_heads = Q_heads,
            .num_kv_heads = KV_heads,
            .head_dim = hd,
            .window_size = 2048,
            .block_size = 16,
            .kv_mode = 1,
            .rope_theta = 500_000.0,
            .eps = 1e-5,
            .q_scale = 3.87,
            .kv_ring_slots = 2560,
        };
        const st_qk = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
            .kern = k.qk_prep,
            .grid = .{ m, Q_heads + KV_heads, 1 },
            .block = .{ 64, 1, 1 },
            .args_bytes = std.mem.asBytes(&qk_a),
        }});

        const rnq_a = abi.Hix2GlimmerRmsNormQuantArgs{
            .x_va = x_f16.va,
            .w_va = n_w.va,
            .out_i8_va = x_i8.va,
            .out_sc_va = x_sc.va,
            .out_gsum_va = x_gsum.va,
            .m_tokens = m,
            .hidden = H,
            .eps = 1e-5,
            .pad = 0,
        };
        const st_rnq = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
            .kern = k.rmsnorm_quant_fq4,
            .grid = .{ m, 1, 1 },
            .block = .{ 256, 1, 1 },
            .args_bytes = std.mem.asBytes(&rnq_a),
        }});

        const paq_a = abi.Hix2GlimmerPostAddRmsNormQuantArgs{
            .x_va = x_f16.va,
            .w_post_va = n_w.va,
            .resid_va = r_f16.va,
            .w_next_va = n_w.va,
            .out_i8_va = x_i8.va,
            .out_sc_va = x_sc.va,
            .out_gsum_va = x_gsum.va,
            .m_tokens = m,
            .hidden = H,
            .eps_post = 1e-8,
            .eps_next = 1e-5,
        };
        const st_paq = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
            .kern = k.post_add_rmsnorm_quant_fq4,
            .grid = .{ m, 1, 1 },
            .block = .{ 256, 1, 1 },
            .args_bytes = std.mem.asBytes(&paq_a),
        }});

        const sgq_a = abi.Hix2GlimmerSwigluQuantArgs{
            .gate_va = x_f16.va,
            .up_va = mlp_up.va,
            .out_i8_va = x_i8.va,
            .out_sc_va = x_sc.va,
            .out_gsum_va = x_gsum.va,
            .m_tokens = m,
            .hidden = I,
        };
        const st_sgq = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
            .kern = k.swiglu_quant_fq4,
            .grid = .{ m, 1, 1 },
            .block = .{ 256, 1, 1 },
            .args_bytes = std.mem.asBytes(&sgq_a),
        }});

        const misc_ms = (st_rn.avg_us * 2.0 + st_pa.avg_us + st_sg.avg_us + st_qk.avg_us) * 52.0 / 1000.0;
        const fused_misc_ms = (st_rn.avg_us + st_rnq.avg_us + st_paq.avg_us + st_sgq.avg_us + st_qk.avg_us) * 52.0 / 1000.0;
        if (m == 1) dec1_misc_ms = fused_misc_ms;
        if (m == 16) m16_misc_ms = fused_misc_ms;
        if (m == 512) m512_misc_ms = fused_misc_ms;
        try out.print(
            "  m={d:<3}: rms={d:6.2}us post_add={d:6.2}us swiglu={d:6.2}us qk_prep={d:6.2}us (unfused x52={d:5.2}ms) | fused: rms_q={d:5.2}us pa_q={d:5.2}us sg_q={d:5.2}us (x52={d:5.2}ms)\n",
            .{ m, st_rn.avg_us, st_pa.avg_us, st_sg.avg_us, st_qk.avg_us, misc_ms, st_rnq.avg_us, st_paq.avg_us, st_sgq.avg_us, fused_misc_ms },
        );
    }

    // -----------------------------------------------------------------------
    // 5. Hybrid Attention (39 SWA-2048 + 13 Global NoPE, int8_per32)
    // -----------------------------------------------------------------------
    try out.print("\n=== 5. Attention int8_per32 (39 SWA + 13 Global) ===\n", .{});
    const tiled_i8 = if (wmma_on) k.attn_tiled_i8 else k.attn_tiled_nowmma_i8;
    const tiled_split_i8 = if (wmma_on) k.attn_tiled_split_i8 else k.attn_tiled_split_nowmma_i8;
    const tiled_blk: u32 = if (wmma_on) 128 else 256;
    for ([_]u32{ 2048, 16384, 65536, 262144 }) |ctx_len| {
        const is_swa = (ctx_len == 2048);
        const splits: u32 = if (ctx_len > 131072) 48 else if (ctx_len > 32768) 32 else if (ctx_len > 4096) 16 else 8;
        const aa1 = abi.Hix2GlimmerAttnArgs{
            .q_va = q_prep.va,
            .kv_pool_va = kv_pool.va,
            .gate_va = gate_buf.va,
            .out_va = q_buf.va,
            .block_table_va = bt_dev.va,
            .partial_va = part_buf.va,
            .batch_bt_va = 0,
            .batch_pos_va = 0,
            .page_size = 16,
            .start_pos = ctx_len - 1,
            .n_q = Q_heads,
            .n_kv = KV_heads,
            .head_dim = hd,
            .window = if (is_swa) 2048 else 0,
            .m_tokens = 1,
            .n_splits = splits,
            .kv_mode = 1,
            .kv_ring_slots = if (is_swa) 2560 else 0,
        };
        const st_m1 = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
            .{ .kern = k.attn_split_i8, .grid = .{ splits, KV_heads, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&aa1) },
            .{ .kern = k.attn_combine, .grid = .{ 1, Q_heads, 1 }, .block = .{ 32, 1, 1 }, .args_bytes = std.mem.asBytes(&aa1) },
        });

        var aa16 = aa1;
        aa16.m_tokens = 16;
        aa16.start_pos = ctx_len - 16;
        const st_m16 = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
            .{ .kern = tiled_split_i8, .grid = .{ (16 + 3) / 4, KV_heads, splits }, .block = .{ tiled_blk, 1, 1 }, .args_bytes = std.mem.asBytes(&aa16) },
            .{ .kern = k.attn_combine, .grid = .{ 16, Q_heads, 1 }, .block = .{ 32, 1, 1 }, .args_bytes = std.mem.asBytes(&aa16) },
        });
        const st_m16_bq8 = if (wmma_on)
            try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                .{ .kern = k.attn_tiled_split_bq8_i8, .grid = .{ (16 + 7) / 8, KV_heads, splits }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&aa16) },
                .{ .kern = k.attn_combine, .grid = .{ 16, Q_heads, 1 }, .block = .{ 32, 1, 1 }, .args_bytes = std.mem.asBytes(&aa16) },
            })
        else
            st_m16;

        var aa512 = aa1;
        aa512.m_tokens = 512;
        aa512.start_pos = ctx_len - 512;
        const st_m512_bq4 = try benchKernelList(device, q, sig, &pool, sys_freq, @min(iters, 8), &.{.{
            .kern = tiled_i8,
            .grid = .{ (512 + 3) / 4, KV_heads, 1 },
            .block = .{ tiled_blk, 1, 1 },
            .args_bytes = std.mem.asBytes(&aa512),
        }});
        const st_m512_bq8 = if (wmma_on)
            try benchKernelList(device, q, sig, &pool, sys_freq, @min(iters, 8), &.{.{
                .kern = k.attn_tiled_bq8_i8,
                .grid = .{ (512 + 7) / 8, KV_heads, 1 },
                .block = .{ 256, 1, 1 },
                .args_bytes = std.mem.asBytes(&aa512),
            }})
        else
            st_m512_bq4;
        var aa1024 = aa1;
        aa1024.m_tokens = 1024;
        aa1024.start_pos = ctx_len - 1024;
        const st_m1024_bq8 = if (wmma_on)
            try benchKernelList(device, q, sig, &pool, sys_freq, @min(iters, 8), &.{.{
                .kern = k.attn_tiled_bq8_i8,
                .grid = .{ (1024 + 7) / 8, KV_heads, 1 },
                .block = .{ 256, 1, 1 },
                .args_bytes = std.mem.asBytes(&aa1024),
            }})
        else
            st_m512_bq4;

        const mult_l: f64 = if (is_swa) 39.0 else 13.0;
        try out.print(
            "  kv={d:<6} ({s} x{d:.0}): m=1:{d:6.1}us({d:4.2}ms) | m=16_bq4:{d:6.1}us({d:4.2}ms) m16_bq8:{d:6.1}us({d:4.2}ms) | m=512_bq4:{d:7.1}us m512_bq8:{d:7.1}us({d:5.2}ms) m1024_bq8:{d:7.1}us({d:5.2}ms)\n",
            .{
                ctx_len,
                if (is_swa) "SWA" else "GLB",
                mult_l,
                st_m1.avg_us,
                st_m1.avg_us * mult_l / 1000.0,
                st_m16.avg_us,
                st_m16.avg_us * mult_l / 1000.0,
                st_m16_bq8.avg_us,
                st_m16_bq8.avg_us * mult_l / 1000.0,
                st_m512_bq4.avg_us,
                st_m512_bq8.avg_us,
                st_m512_bq8.avg_us * mult_l / 1000.0,
                st_m1024_bq8.avg_us,
                st_m1024_bq8.avg_us * mult_l / 1000.0,
            },
        );
    }

    // -----------------------------------------------------------------------
    // 5b. Logit Softcap + Argmax (m=1, 16)
    // -----------------------------------------------------------------------
    var lm_tail_m1_ms: f64 = 0.0;
    var lm_tail_m16_ms: f64 = 0.0;
    for ([_]u32{ 1, 16 }) |m| {
        const ls = abi.Hix2GlimmerLogitScaleSoftcapArgs{
            .logits_va = y_out.va,
            .n_elems = @as(u64, m) * V,
            .output_multiplier = 0.19611613513818404,
            .softcap = 20.0,
        };
        const ls_gx: u32 = @intCast(@min(@as(u64, 4096), (@as(u64, m) * V + 255) / 256));
        const st_ls = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
            .kern = k.logit_scale_softcap,
            .grid = .{ ls_gx, 1, 1 },
            .block = .{ 256, 1, 1 },
            .args_bytes = std.mem.asBytes(&ls),
        }});
        const pa = abi.Hix2SoftcapArgmaxPartArgs{
            .logits_va = y_out.va,
            .part_val_va = part_val.va,
            .part_idx_va = part_idx.va,
            .vocab_size = V,
            .softcap = 0.0,
        };
        const fa = abi.Hix2SoftcapArgmaxFinalArgs{
            .part_val_va = part_val.va,
            .part_idx_va = part_idx.va,
            .out_tok_va = out_tok.va,
            .out_val_va = out_tval.va,
            .num_parts = 64,
            .pad = 0,
        };
        const st_am = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
            .{ .kern = k.argmax_part, .grid = .{ 64, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&pa) },
            .{ .kern = k.argmax_final, .grid = .{ 1, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&fa) },
        });
        const tot_tail_ms = (st_ls.avg_us + st_am.avg_us * @as(f64, @floatFromInt(m))) / 1000.0;
        if (m == 1) lm_tail_m1_ms = tot_tail_ms else lm_tail_m16_ms = tot_tail_ms;
        try out.print("  logit_tail m={d:<2}: softcap={d:6.1}us argmax_1row={d:6.1}us -> total={d:4.2}ms\n", .{ m, st_ls.avg_us, st_am.avg_us, tot_tail_ms });
    }

    // -----------------------------------------------------------------------
    // 6. Roofline Summary
    // -----------------------------------------------------------------------
    try out.print("\n=== 6. Kernel-Sum Step Estimate (excl. quant & graph overhead) ===\n", .{});
    try out.print("  m=1   linear={d:5.2}ms + misc={d:4.2}ms + tail={d:4.2}ms -> {d:5.2}ms (~{d:5.1} tok/s kernel ceil)\n", .{
        dec1_gemv_ms, dec1_misc_ms, lm_tail_m1_ms, dec1_gemv_ms + dec1_misc_ms + lm_tail_m1_ms, 1000.0 / (dec1_gemv_ms + dec1_misc_ms + lm_tail_m1_ms),
    });
    try out.print("  m=16  linear={d:5.2}ms + misc={d:4.2}ms + tail={d:4.2}ms -> {d:5.2}ms verify\n", .{
        m16_gemm_ms, m16_misc_ms, lm_tail_m16_ms, m16_gemm_ms + m16_misc_ms + lm_tail_m16_ms,
    });
    try out.print("  m=512 linear={d:5.2}ms + misc={d:4.2}ms -> {d:5.2}ms/512tok (~{d:6.1} tok/s GEMM+misc)\n", .{
        m512_gemm_ms, m512_misc_ms, m512_gemm_ms + m512_misc_ms, 512_000.0 / (m512_gemm_ms + m512_misc_ms),
    });

    const total_s = @as(f64, @floatFromInt(nowNs() - t_all0)) / 1.0e9;
    try out.print("\n[PASS] glimmer-kernels complete in {d:.2} s\n", .{total_s});
    try out.flush();
}
