//! Standalone single-kernel microbench suite for Mistral-5-Nano (`TP=4` per-GPU prefill shapes).
//! Usage: `hix2 bench mistral5-kernels --gpus 1 [--iters 15]`
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const dsa_kvstream = @import("dsa_kvstream.zig");
const types = @import("types.zig");

const nowNs = util.common.nowNs;

const M5Tp4 = struct {
    const h: u32 = 3072;
    const gdp_heads: u32 = 6;
    const gdp_dk: u32 = 128;
    const gdp_dv: u32 = 64;
    const gdp_nhh: u32 = 3;

    const dsa_qh: u32 = 4;
    const dsa_hd: u32 = 256;
    const idx_nh: u32 = 4;
    const idx_hd: u32 = 128;
    const dsa_topk: u32 = 2048;

    const n_exp: u32 = 512;
    const top_k: u32 = 10;
    const l_lat: u32 = 768;
    const e_hid_loc: u32 = 1024;
};

const BenchStats = struct {
    avg_us: f64,
    best_us: f64,
    wall_avg_us: f64,
    has_gpu_ts: bool,
};

const SignalPool = struct {
    device: hal.DeviceHAL,
    sigs: []hal.Signal,

    fn init(allocator: std.mem.Allocator, device: hal.DeviceHAL, count: usize) !SignalPool {
        const sigs = try allocator.alloc(hal.Signal, count);
        errdefer allocator.free(sigs);
        var allocated: usize = 0;
        errdefer for (0..allocated) |i| device.freeSignal(0, sigs[i]);
        for (0..count) |i| {
            sigs[i] = try device.allocSignal(0);
            allocated += 1;
        }
        return .{ .device = device, .sigs = sigs };
    }

    fn deinit(self: *SignalPool, allocator: std.mem.Allocator) void {
        for (self.sigs) |s| self.device.freeSignal(0, s);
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

fn fillSyntheticSoaBlob(
    allocator: std.mem.Allocator,
    num_slices: u32,
    rows: u32,
    cols: u32,
    cid: u8,
    n_words: u32,
    seed: u64,
) ![]align(64) u8 {
    const n_rt: usize = rows / 16;
    const n_kt: usize = cols / 16;
    const n_tiles: usize = @as(usize, num_slices) * n_rt * n_kt;
    const codes = try allocator.alloc(u32, n_tiles * n_words);
    defer allocator.free(codes);
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    defer allocator.free(tile_off);
    const tile_cid = try allocator.alloc(u8, n_tiles);
    defer allocator.free(tile_cid);
    const row_scale = try allocator.alloc(f32, @as(usize, num_slices) * rows);
    defer allocator.free(row_scale);

    var state = seed;
    for (codes) |*w| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        w.* = @truncate(state >> 16);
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

fn uploadHi2Descs(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    blob: []const u8,
) !struct { desc_va: u64, desc0: abi.Hix2Hi2V6Desc } {
    const hdr = try hi2_v6.parseBlobHeader(blob);
    const blob_sl = try arena.allocUpload(device, blob, 64);
    const descs = try allocator.alloc(abi.Hix2Hi2V6Desc, hdr.num_slices);
    defer allocator.free(descs);
    try hi2_blob.fillV6DescsFromBlob(blob, blob_sl.va, descs);
    const desc_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(descs), 64);
    return .{ .desc_va = desc_sl.va, .desc0 = descs[0] };
}

fn printLine(out: anytype, name: []const u8, st: BenchStats, extra: []const u8) !void {
    try out.print("  {s:<40} avg={d:9.1} us  best={d:9.1} us  {s}\n", .{
        name, st.avg_us, st.best_us, extra,
    });
    try out.flush();
}

pub fn runBenchMistral5Kernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    gpu_list: []const u32,
    iters_in: u32,
    out: anytype,
) !void {
    _ = gpu_list;
    const t_all0 = nowNs();
    const iters: u32 = @min(@max(iters_in, 5), 25);
    const g = topo.gpus[0];
    const sys_freq: u64 = hal.GPU_TICK_HZ;

    try out.print("[mistral5-kernels] gfx_target={d} cu={d} iters={d} (TP=4 production shapes)\n", .{
        g.gfx_target, g.simd_count / 2, iters,
    });
    try out.flush();

    const k = try types.loadKernels(allocator, io, device, 0, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 2048 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    var pool = try SignalPool.init(allocator, device, @as(usize, iters) * 8);
    defer pool.deinit(allocator);

    // -----------------------------------------------------------------------
    // 1) DSA Indexer Scores + TopK Select (ctx=64K & 128K, batch=32 / 64 / 512)
    // -----------------------------------------------------------------------
    try out.print("\n[1. DSA Indexer Scores & Top-K Select]\n", .{});
    {
        const mark = arena.mark();
        defer arena.reset(mark);

        const max_ctx: u32 = 262144;
        const max_m: u32 = 512;
        const ik_d = try arena.alloc(max_ctx * M5Tp4.idx_hd * 2, 256);
        const iq_d = try arena.alloc(max_m * M5Tp4.idx_nh * M5Tp4.idx_hd * 2, 256);
        const iw_d = try arena.alloc(max_m * M5Tp4.idx_nh * 2, 256);
        const sc_d = try arena.alloc(@as(usize, 128) * max_ctx * 4, 256);
        const tk_d = try arena.alloc(max_m * M5Tp4.dsa_topk * 4, 256);

        // Fill deterministic non-zero data so topk radix passes do real work
        {
            const tmp_k = try allocator.alloc(u16, max_ctx * M5Tp4.idx_hd);
            defer allocator.free(tmp_k);
            util.common.fillDetF16(tmp_k, 101, 0.05);
            try device.copyH2D(arena.buf, ik_d.offset, std.mem.sliceAsBytes(tmp_k));

            const tmp_q = try allocator.alloc(u16, max_m * M5Tp4.idx_nh * M5Tp4.idx_hd);
            defer allocator.free(tmp_q);
            util.common.fillDetF16(tmp_q, 202, 0.05);
            try device.copyH2D(arena.buf, iq_d.offset, std.mem.sliceAsBytes(tmp_q));

            const tmp_w = try allocator.alloc(u16, max_m * M5Tp4.idx_nh);
            defer allocator.free(tmp_w);
            util.common.fillSmallF16(tmp_w, 303, 0.5, 0.1);
            try device.copyH2D(arena.buf, iw_d.offset, std.mem.sliceAsBytes(tmp_w));
        }

        const idx_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(M5Tp4.idx_nh * M5Tp4.idx_hd)));
        for ([_]u32{ 65536, 131072, 262144 }) |ctx| {
            for ([_]u32{ 32, 64, 128 }) |bm| {
                const sc_a = abi.Hix2Mistral5DsaIdxScoresArgs{
                    .q_idx_va = iq_d.va,
                    .w_proj_va = iw_d.va,
                    .k_idx_cache_va = ik_d.va,
                    .scores_out_va = sc_d.va,
                    .q_start_ptr_va = 0,
                    .m_tokens = bm,
                    .n_heads = M5Tp4.idx_nh,
                    .head_dim = M5Tp4.idx_hd,
                    .scores_stride = ctx,
                    .scale = idx_scale,
                    .q_start_imm = ctx - bm,
                };
                const st_sc = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                    .kern = k.dsa_idx_scores,
                    .grid = .{ (ctx + 63) / 64, (bm + 31) / 32, 1 },
                    .block = .{ 256, 1, 1 },
                    .args_bytes = std.mem.asBytes(&sc_a),
                }});
                var eb: [64]u8 = undefined;
                try printLine(out, try std.fmt.bufPrint(&eb, "dsa_idx_scores bm={d} ctx={d}", .{ bm, ctx }), st_sc, try std.fmt.bufPrint(eb[32..], "(x{d}/512tok={d:.2}ms)", .{ 512 / bm, st_sc.avg_us * @as(f64, @floatFromInt(512 / bm)) / 1000.0 }));

                const tk_a = abi.Hix2Mistral5DsaIdxTopkArgs{
                    .scores_va = sc_d.va,
                    .topk_ids_va = tk_d.va,
                    .q_start_ptr_va = 0,
                    .m_tokens = bm,
                    .scores_stride = ctx,
                    .topk = M5Tp4.dsa_topk,
                    .q_start_imm = ctx - bm,
                };
                const st_tk = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                    .kern = k.dsa_idx_topk,
                    .grid = .{ bm, 1, 1 },
                    .block = .{ 256, 1, 1 },
                    .args_bytes = std.mem.asBytes(&tk_a),
                }});
                try printLine(out, try std.fmt.bufPrint(&eb, "dsa_idx_topk   bm={d} ctx={d}", .{ bm, ctx }), st_tk, try std.fmt.bufPrint(eb[32..], "(x{d}/512tok={d:.2}ms)", .{ 512 / bm, st_tk.avg_us * @as(f64, @floatFromInt(512 / bm)) / 1000.0 }));
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2) DSA MQA Prefill (M=512, 1024; n_qh=4, hd=256, topk=2048, ctx=131072)
    // -----------------------------------------------------------------------
    try out.print("\n[2. DSA MQA Sparse Prefill]\n", .{});
    {
        const mark = arena.mark();
        defer arena.reset(mark);

        const max_ctx: u32 = 131072;
        const max_m: u32 = 1024;
        const kc_d = try arena.alloc(max_ctx * M5Tp4.dsa_hd * 2, 256);
        const vc_d = try arena.alloc(max_ctx * M5Tp4.dsa_hd * 2, 256);
        const q_d = try arena.alloc(max_m * M5Tp4.dsa_qh * M5Tp4.dsa_hd * 2, 256);
        const tk_d = try arena.alloc(max_m * M5Tp4.dsa_topk * 4, 256);
        const out_d = try arena.alloc(max_m * M5Tp4.dsa_qh * M5Tp4.dsa_hd * 2, 256);

        {
            const tmp_tk = try allocator.alloc(i32, max_m * M5Tp4.dsa_topk);
            defer allocator.free(tmp_tk);
            for (0..max_m) |mi| {
                for (0..M5Tp4.dsa_topk) |ki| {
                    tmp_tk[mi * M5Tp4.dsa_topk + ki] = @intCast((ki * 61 + mi * 7) % (max_ctx - max_m));
                }
            }
            try device.copyH2D(arena.buf, tk_d.offset, std.mem.sliceAsBytes(tmp_tk));
        }

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(M5Tp4.dsa_hd)));
        for ([_]u32{ 512, 1024 }) |m| {
            const pf_a = abi.Hix2Mistral5DsaMqaPrefillArgs{
                .q_va = q_d.va,
                .k_cache_va = kc_d.va,
                .v_cache_va = vc_d.va,
                .topk_ids_va = tk_d.va,
                .out_va = out_d.va,
                .block_table_va = 0,
                .host_kv_va = 0,
                .res_va = 0,
                .m_tokens = m,
                .q_start_pos = max_ctx - m,
                .n_q_heads = M5Tp4.dsa_qh,
                .head_dim = M5Tp4.dsa_hd,
                .topk = M5Tp4.dsa_topk,
                .scale = attn_scale,
                .kv_mode = abi.HIX2_M5_KV_MODE_FP16,
            };
            const st = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = k.dsa_mqa_prefill,
                .grid = .{ (M5Tp4.dsa_qh + 3) / 4, m, 1 },
                .block = .{ 128, 1, 1 },
                .args_bytes = std.mem.asBytes(&pf_a),
            }});
            var eb: [64]u8 = undefined;
            try printLine(out, try std.fmt.bufPrint(&eb, "dsa_mqa_prefill m={d} h={d}", .{ m, M5Tp4.dsa_qh }), st, "");
        }
    }

    // -----------------------------------------------------------------------
    // 2b) DSA KV Paged FP16 vs INT8_PER32 (ctx=131072, m=1024 prefill / m=1 decode)
    // -----------------------------------------------------------------------
    try out.print("\n[2b. DSA KV Paged FP16 vs INT8_PER32 (ctx=131072)]\n", .{});
    {
        const mark = arena.mark();
        defer arena.reset(mark);

        const max_ctx: u32 = 131072;
        const max_m: u32 = 1024;
        const n_blks: u32 = max_ctx / types.KV_BLOCK_SIZE;
        const bt_d = try arena.alloc(n_blks * 4, 256);
        {
            const bt_h = try allocator.alloc(u32, n_blks);
            defer allocator.free(bt_h);
            for (0..n_blks) |bi| bt_h[bi] = @intCast((bi * 97 + 13) % n_blks);
            try device.copyH2D(arena.buf, bt_d.offset, std.mem.sliceAsBytes(bt_h));
        }

        const k_in_d = try arena.alloc(max_m * M5Tp4.dsa_hd * 2, 256);
        const v_in_d = try arena.alloc(max_m * M5Tp4.dsa_hd * 2, 256);
        const ik_in_d = try arena.alloc(max_m * M5Tp4.idx_hd * 2, 256);
        const q_d = try arena.alloc(max_m * M5Tp4.dsa_qh * M5Tp4.dsa_hd * 2, 256);
        const iq_d = try arena.alloc(32 * M5Tp4.idx_nh * M5Tp4.idx_hd * 2, 256);
        const iw_d = try arena.alloc(32 * M5Tp4.idx_nh * 2, 256);
        const sc_d = try arena.alloc(@as(usize, 32) * max_ctx * 4, 256);
        const tk_d = try arena.alloc(max_m * M5Tp4.dsa_topk * 4, 256);
        const part_d = try arena.alloc(M5Tp4.dsa_qh * 16 * M5Tp4.dsa_hd * 4, 256);
        const lse_d = try arena.alloc(M5Tp4.dsa_qh * 16 * 4, 256);
        const out_d = try arena.alloc(max_m * M5Tp4.dsa_qh * M5Tp4.dsa_hd * 2, 256);

        {
            const tmp_tk = try allocator.alloc(i32, max_m * M5Tp4.dsa_topk);
            defer allocator.free(tmp_tk);
            for (0..max_m) |mi| {
                for (0..M5Tp4.dsa_topk) |ki| {
                    tmp_tk[mi * M5Tp4.dsa_topk + ki] = @intCast((ki * 61 + mi * 7) % (max_ctx - max_m));
                }
            }
            try device.copyH2D(arena.buf, tk_d.offset, std.mem.sliceAsBytes(tmp_tk));
        }

        const kc_f16 = try arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.fp16, M5Tp4.dsa_hd), 256);
        const vc_f16 = try arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.fp16, M5Tp4.dsa_hd), 256);
        const ikc_f16 = try arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.fp16, M5Tp4.idx_hd), 256);
        const kc_i8 = try arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.int8_per32, M5Tp4.dsa_hd), 256);
        const vc_i8 = try arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.int8_per32, M5Tp4.dsa_hd), 256);
        const ikc_i8 = try arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.int8_per32, M5Tp4.idx_hd), 256);

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(M5Tp4.dsa_hd)));
        const idx_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(M5Tp4.idx_nh * M5Tp4.idx_hd)));
        const modes = [_]struct {
            name: []const u8,
            mode: types.KvCacheMode,
            kc: u64,
            vc: u64,
            ikc: u64,
            k_com: hal.KernelDesc,
            k_sc: hal.KernelDesc,
            k_dec: hal.KernelDesc,
            k_pf: hal.KernelDesc,
        }{
            .{ .name = "fp16_pg", .mode = .fp16, .kc = kc_f16.va, .vc = vc_f16.va, .ikc = ikc_f16.va, .k_com = k.dsa_kv_commit, .k_sc = k.dsa_idx_scores, .k_dec = k.dsa_mqa_decode_splitk, .k_pf = k.dsa_mqa_prefill },
            .{ .name = "i8_pg  ", .mode = .int8_per32, .kc = kc_i8.va, .vc = vc_i8.va, .ikc = ikc_i8.va, .k_com = k.dsa_kv_commit_i8, .k_sc = k.dsa_idx_scores_i8, .k_dec = k.dsa_mqa_decode_splitk_i8, .k_pf = k.dsa_mqa_prefill_i8 },
        };
        for (modes) |md| {
            const kv_mode_u32: u32 = if (md.mode == .int8_per32) abi.HIX2_M5_KV_MODE_INT8_PER32 else abi.HIX2_M5_KV_MODE_FP16;
            // Populate all logical positions [0..max_ctx) so topk readers never touch uninitialized cache lines.
            var fill_pos: u32 = 0;
            while (fill_pos < max_ctx) : (fill_pos += max_m) {
                const fill_a = abi.Hix2Mistral5DsaKvCommitArgs{
                    .k_in_va = k_in_d.va, .v_in_va = v_in_d.va, .idx_k_in_va = ik_in_d.va,
                    .k_cache_va = md.kc, .v_cache_va = md.vc, .idx_k_cache_va = md.ikc,
                    .pos_ptr_va = 0, .block_table_va = bt_d.va, .ring_kv_va = 0, .res_va = 0,
                    .m_tokens = max_m, .head_dim = M5Tp4.dsa_hd, .idx_dim = M5Tp4.idx_hd,
                    .max_seq_len = max_ctx, .kv_mode = kv_mode_u32, .pos_imm = fill_pos,
                };
                try device.submitKernel(q, md.k_com, .{ max_m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fill_a), null);
            }
            const com_a = abi.Hix2Mistral5DsaKvCommitArgs{
                .k_in_va = k_in_d.va, .v_in_va = v_in_d.va, .idx_k_in_va = ik_in_d.va,
                .k_cache_va = md.kc, .v_cache_va = md.vc, .idx_k_cache_va = md.ikc,
                .pos_ptr_va = 0, .block_table_va = bt_d.va, .ring_kv_va = 0, .res_va = 0,
                .m_tokens = max_m, .head_dim = M5Tp4.dsa_hd, .idx_dim = M5Tp4.idx_hd,
                .max_seq_len = max_ctx, .kv_mode = kv_mode_u32, .pos_imm = max_ctx - max_m,
            };
            const st_com = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = md.k_com, .grid = .{ max_m, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&com_a),
            }});
            const sc_a = abi.Hix2Mistral5DsaIdxScoresArgs{
                .q_idx_va = iq_d.va, .w_proj_va = iw_d.va, .k_idx_cache_va = md.ikc, .scores_out_va = sc_d.va,
                .q_start_ptr_va = 0, .block_table_va = bt_d.va, .m_tokens = 32, .n_heads = M5Tp4.idx_nh,
                .head_dim = M5Tp4.idx_hd, .scores_stride = max_ctx, .scale = idx_scale,
                .q_start_imm = max_ctx - 32, .kv_mode = kv_mode_u32,
            };
            const st_sc = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = md.k_sc, .grid = .{ (max_ctx + 63) / 64, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&sc_a),
            }});
            const dec_a = abi.Hix2Mistral5DsaMqaDecodeArgs{
                .q_va = q_d.va, .k_cache_va = md.kc, .v_cache_va = md.vc, .topk_ids_va = tk_d.va,
                .pos_ptr_va = 0, .partial_va = part_d.va, .lse_va = lse_d.va, .block_table_va = bt_d.va,
                .host_kv_va = 0, .res_va = 0,
                .m_tokens = 1, .n_q_heads = M5Tp4.dsa_qh, .head_dim = M5Tp4.dsa_hd, .num_splits = 16,
                .topk = M5Tp4.dsa_topk, .scale = attn_scale, .pos_imm = max_ctx - 1, .kv_mode = kv_mode_u32,
            };
            const st_dec = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = md.k_dec, .grid = .{ M5Tp4.dsa_qh, 16, 1 }, .block = .{ 64, 1, 1 }, .args_bytes = std.mem.asBytes(&dec_a),
            }});
            const pf_a = abi.Hix2Mistral5DsaMqaPrefillArgs{
                .q_va = q_d.va, .k_cache_va = md.kc, .v_cache_va = md.vc, .topk_ids_va = tk_d.va,
                .out_va = out_d.va, .block_table_va = bt_d.va, .host_kv_va = 0, .res_va = 0,
                .m_tokens = max_m, .q_start_pos = max_ctx - max_m,
                .n_q_heads = M5Tp4.dsa_qh, .head_dim = M5Tp4.dsa_hd, .topk = M5Tp4.dsa_topk,
                .scale = attn_scale, .kv_mode = kv_mode_u32,
            };
            const st_pf = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = md.k_pf, .grid = .{ (M5Tp4.dsa_qh + 3) / 4, max_m, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&pf_a),
            }});
            var eb: [64]u8 = undefined;
            try printLine(out, try std.fmt.bufPrint(&eb, "{s} kv_commit m=1024", .{md.name}), st_com, "");
            try printLine(out, try std.fmt.bufPrint(&eb, "{s} idx_score bm=32 ", .{md.name}), st_sc, "");
            try printLine(out, try std.fmt.bufPrint(&eb, "{s} mqa_dec   m=1   ", .{md.name}), st_dec, "");
            try printLine(out, try std.fmt.bufPrint(&eb, "{s} mqa_pf    m=1024", .{md.name}), st_pf, "");
        }

        // 2c) DSA KVStream (resolve_meta + copy_misses + ring MQA decode @ 100% hit vs cold miss)
        try out.print("\n[2c. DSA KVStream Resolve + CopyMisses + Ring Decode (ctx=131072, topk=2048)]\n", .{});
        for ([_]types.KvCacheMode{ .fp16, .int8_per32 }) |kv_m| {
            const s_blks: usize = max_ctx / types.KV_BLOCK_SIZE;
            var ds = try dsa_kvstream.DsaKvStream.init(allocator, device, .{
                .dev_idx = 0,
                .num_layers = 1,
                .head_dim = M5Tp4.dsa_hd,
                .kv_mode = kv_m,
                .n_host_blocks = s_blks,
                .n_ring_slots = 4096,
                .max_items = 1,
                .vram_kind = mem_kind,
            });
            defer ds.deinit();
            const kv_mode_u32: u32 = if (kv_m == .int8_per32) abi.HIX2_M5_KV_MODE_INT8_PER32 else abi.HIX2_M5_KV_MODE_FP16;
            const com_s = abi.Hix2Mistral5DsaKvCommitArgs{
                .k_in_va = k_in_d.va, .v_in_va = v_in_d.va, .idx_k_in_va = 0,
                .k_cache_va = ds.hostLayerVa(0), .v_cache_va = 0, .idx_k_cache_va = 0,
                .pos_ptr_va = 0, .block_table_va = bt_d.va, .ring_kv_va = ds.ringLayerVa(0), .res_va = ds.resVa(0),
                .m_tokens = max_m, .head_dim = M5Tp4.dsa_hd, .idx_dim = M5Tp4.idx_hd,
                .max_seq_len = max_ctx, .kv_mode = kv_mode_u32, .pos_imm = 0,
            };
            const item = [_]abi.Hix2Mistral5DsaKvResolveItem{.{
                .block_table_va = bt_d.va,
                .topk_ids_va = tk_d.va,
                .pos_ptr_va = 0,
                .pos_start = max_ctx - 1,
                .m_tokens = 1,
                .topk = M5Tp4.dsa_topk,
                .pad0 = 0,
            }};
            try ds.writeResolveItems(&item);
            const r_a = abi.Hix2Mistral5DsaKvResolveArgs{
                .items_va = ds.resolveItemsVa(),
                .res_va = ds.resVa(0),
                .slot_block_va = ds.slotBlockVa(0),
                .slot_state_va = ds.slotStateVa(0),
                .ctl_va = ds.ctlVa(0),
                .miss_block_va = ds.missBlockVa(0),
                .miss_slot_va = ds.missSlotVa(0),
                .n_items = 1,
                .n_blocks = @intCast(s_blks),
                .n_slots = 4096,
                .pad0 = 0,
            };
            const c_a = abi.Hix2Mistral5DsaKvCopyMissesArgs{
                .ctl_va = ds.ctlVa(0),
                .miss_block_va = ds.missBlockVa(0),
                .miss_slot_va = ds.missSlotVa(0),
                .host_kv_va = ds.hostLayerVa(0),
                .ring_kv_va = ds.ringLayerVa(0),
                .kv_block_bytes = ds.kvBlockHalfBytes(),
                .n_blocks = @intCast(s_blks),
                .n_slots = 4096,
                .pad0 = 0,
            };
            const k_com = if (kv_m == .int8_per32) k.dsa_kv_commit_i8 else k.dsa_kv_commit;
            const k_dec = if (kv_m == .int8_per32) k.dsa_mqa_decode_splitk_i8 else k.dsa_mqa_decode_splitk;
            const dec_s = abi.Hix2Mistral5DsaMqaDecodeArgs{
                .q_va = q_d.va, .k_cache_va = ds.ringLayerVa(0), .v_cache_va = 0, .topk_ids_va = tk_d.va,
                .pos_ptr_va = 0, .partial_va = part_d.va, .lse_va = lse_d.va, .block_table_va = bt_d.va,
                .host_kv_va = ds.hostLayerVa(0), .res_va = ds.resVa(0),
                .m_tokens = 1, .n_q_heads = M5Tp4.dsa_qh, .head_dim = M5Tp4.dsa_hd, .num_splits = 16,
                .topk = M5Tp4.dsa_topk, .scale = attn_scale, .pos_imm = max_ctx - 1, .kv_mode = kv_mode_u32,
            };
            // Warm ring once so steady-state decode measures 100% ring-hit latency.
            const sys_opts = hal.DispatchOpts{ .barrier = true, .acquire = .system, .release = .system, .flush_doorbell = true };
            try device.submitKernelEx(q, k.dsa_kv_resolve_meta, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, std.mem.asBytes(&r_a), null, sys_opts);
            try device.submitKernelEx(q, k.dsa_kv_copy_misses, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&c_a), sig, sys_opts);
            try device.waitSignal(q, sig, 10_000_000_000);

            const st_com_s = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = k_com, .grid = .{ max_m, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&com_s),
            }});
            const st_hit = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                .{ .kern = k.dsa_kv_resolve_meta, .grid = .{ 1, 1, 1 }, .block = .{ 1024, 1, 1 }, .args_bytes = std.mem.asBytes(&r_a) },
                .{ .kern = k.dsa_kv_copy_misses, .grid = .{ 64, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&c_a) },
                .{ .kern = k_dec, .grid = .{ M5Tp4.dsa_qh, 16, 1 }, .block = .{ 64, 1, 1 }, .args_bytes = std.mem.asBytes(&dec_s) },
            });
            try ds.resetAllLayers();
            const c_t0 = nowNs();
            try device.submitKernelEx(q, k.dsa_kv_resolve_meta, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, std.mem.asBytes(&r_a), null, sys_opts);
            try device.submitKernelEx(q, k.dsa_kv_copy_misses, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&c_a), sig, sys_opts);
            try device.waitSignal(q, sig, 10_000_000_000);
            const c_us: f64 = @as(f64, @floatFromInt(nowNs() - c_t0)) / 1000.0;
            const cold_st = try ds.snapshotStats();

            var eb: [64]u8 = undefined;
            const tag = @tagName(kv_m);
            try printLine(out, try std.fmt.bufPrint(&eb, "{s} stream_com m=1024", .{tag}), st_com_s, "");
            try printLine(out, try std.fmt.bufPrint(&eb, "{s} stream_hit m=1   ", .{tag}), st_hit, "");
            try out.print("  {s} cold_miss r+c   : wall={d:7.1} us (misses={d} placed={d} ov={})\n", .{
                tag, c_us, cold_st.total_misses, cold_st.total_placed, cold_st.any_overflow,
            });
        }
    }

    // -----------------------------------------------------------------------
    // 3) GDP Conv4+SiLU & Recurrence (M=512, 1024, 2048; n_heads=6)
    // -----------------------------------------------------------------------
    try out.print("\n[3. GDP Conv4+SiLU & 3-HH Recurrence]\n", .{});
    {
        const mark = arena.mark();
        defer arena.reset(mark);

        const max_m: u32 = 2048;
        const q_ch = M5Tp4.gdp_heads * M5Tp4.gdp_dk; // 768
        const k_ch = M5Tp4.gdp_heads * M5Tp4.gdp_nhh * M5Tp4.gdp_dk; // 2304
        const v_ch = M5Tp4.gdp_heads * M5Tp4.gdp_nhh * M5Tp4.gdp_dv; // 1152

        const q_d = try arena.alloc(max_m * q_ch * 2, 256);
        const k_d = try arena.alloc(max_m * k_ch * 2, 256);
        const v_d = try arena.alloc(max_m * v_ch * 2, 256);
        const a_d = try arena.alloc(max_m * M5Tp4.gdp_heads * 2, 256);
        const b_d = try arena.alloc(max_m * M5Tp4.gdp_heads * M5Tp4.gdp_nhh * 2, 256);
        const z_d = try arena.alloc(max_m * M5Tp4.gdp_heads * M5Tp4.gdp_dv * 2, 256);
        const out_d = try arena.alloc(max_m * M5Tp4.gdp_heads * M5Tp4.gdp_dv * 2, 256);
        const cw_d = try arena.alloc(k_ch * 4 * 2, 256);
        const cst_q_d = try arena.alloc(q_ch * 3 * 2, 256);
        const cst_k_d = try arena.alloc(k_ch * 3 * 2, 256);
        const cst_v_d = try arena.alloc(v_ch * 3 * 2, 256);
        {
            const zeros = try allocator.alloc(u16, k_ch * 3);
            defer allocator.free(zeros);
            @memset(zeros, 0);
            try device.copyH2D(arena.buf, cst_q_d.offset, std.mem.sliceAsBytes(zeros[0 .. q_ch * 3]));
            try device.copyH2D(arena.buf, cst_k_d.offset, std.mem.sliceAsBytes(zeros[0 .. k_ch * 3]));
            try device.copyH2D(arena.buf, cst_v_d.offset, std.mem.sliceAsBytes(zeros[0 .. v_ch * 3]));
        }
        const alog_d = try arena.alloc(M5Tp4.gdp_heads * 4, 256);
        const dtb_d = try arena.alloc(M5Tp4.gdp_heads * 4, 256);
        const nw_d = try arena.alloc(M5Tp4.gdp_heads * M5Tp4.gdp_dv * 2, 256);
        const st_d = try arena.alloc(M5Tp4.gdp_heads * M5Tp4.gdp_dv * M5Tp4.gdp_dk * 4, 256);
        const q2_d = try arena.alloc(max_m * q_ch * 2, 256);
        const k2_d = try arena.alloc(max_m * k_ch * 2, 256);
        const v2_d = try arena.alloc(max_m * v_ch * 2, 256);
        const qkn_d = try arena.alloc(max_m * M5Tp4.gdp_heads * 4 * M5Tp4.gdp_dk * 4, 256);
        const meta_d = try arena.alloc(max_m * M5Tp4.gdp_heads * 16 * 4, 256);
        const yraw_d = try arena.alloc(max_m * M5Tp4.gdp_heads * M5Tp4.gdp_dv * 4, 256);

        for ([_]u32{ 512, 1024, 2048 }) |m| {
            const cq = abi.Hix2Mistral5GdpConvArgs{ .qkv_io_va = q_d.va, .conv_w_va = cw_d.va, .conv_state_io_va = cst_q_d.va, .m_tokens = m, .channels = q_ch, .update_state = 1, .pad = 0 };
            const ck = abi.Hix2Mistral5GdpConvArgs{ .qkv_io_va = k_d.va, .conv_w_va = cw_d.va, .conv_state_io_va = cst_k_d.va, .m_tokens = m, .channels = k_ch, .update_state = 1, .pad = 0 };
            const cv = abi.Hix2Mistral5GdpConvArgs{ .qkv_io_va = v_d.va, .conv_w_va = cw_d.va, .conv_state_io_va = cst_v_d.va, .m_tokens = m, .channels = v_ch, .update_state = 1, .pad = 0 };
            const st_conv = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                .{ .kern = k.gdp_conv4_silu, .grid = .{ (q_ch + 255) / 256, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&cq) },
                .{ .kern = k.gdp_conv4_silu, .grid = .{ (k_ch + 255) / 256, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&ck) },
                .{ .kern = k.gdp_conv4_silu, .grid = .{ (v_ch + 255) / 256, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&cv) },
            });
            var eb: [64]u8 = undefined;
            try printLine(out, try std.fmt.bufPrint(&eb, "gdp_conv4_silu (q+k+v) m={d}", .{m}), st_conv, "");

            const c3 = abi.Hix2Mistral5GdpConv3Args{
                .q_in_va = q_d.va, .k_in_va = k_d.va, .v_in_va = v_d.va,
                .q_out_va = q2_d.va, .k_out_va = k2_d.va, .v_out_va = v2_d.va,
                .q_w_va = cw_d.va, .k_w_va = cw_d.va, .v_w_va = cw_d.va,
                .q_state_va = cst_q_d.va, .k_state_va = cst_k_d.va, .v_state_va = cst_v_d.va,
                .m_tokens = m, .q_channels = q_ch, .k_channels = k_ch, .v_channels = v_ch,
                .chunk_t = 32, .update_state = 1,
            };
            const max_ch: u32 = @max(q_ch, @max(k_ch, v_ch));
            const st_conv2d = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                .{ .kern = k.gdp_conv4_silu_2d, .grid = .{ (max_ch + 511) / 512, (m + 31) / 32, 3 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&c3) },
                .{ .kern = k.gdp_conv_state_commit, .grid = .{ (max_ch + 511) / 512, 1, 3 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&c3) },
            });
            try printLine(out, try std.fmt.bufPrint(&eb, "gdp_conv4_2d+commit m={d}", .{m}), st_conv2d, "");

            const gs_a = abi.Hix2Mistral5GdpStepArgs{
                .q_va = q_d.va,
                .k_va = k_d.va,
                .v_va = v_d.va,
                .a_va = a_d.va,
                .b_va = b_d.va,
                .a_log_va = alog_d.va,
                .dt_bias_va = dtb_d.va,
                .z_va = z_d.va,
                .norm_w_va = nw_d.va,
                .state_io_va = st_d.va,
                .out_va = out_d.va,
                .m_tokens = m,
                .num_heads = M5Tp4.gdp_heads,
                .l2_eps = 1e-6,
                .norm_eps = 1e-5,
                .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
                .update_state = 1,
            };
            const st_gdp = try benchKernelList(device, q, sig, &pool, sys_freq, @min(iters, 8), &.{.{
                .kern = k.gdp_step,
                .grid = .{ M5Tp4.gdp_heads, 1, 1 },
                .block = .{ 128, 1, 1 },
                .args_bytes = std.mem.asBytes(&gs_a),
            }});
            try printLine(out, try std.fmt.bufPrint(&eb, "gdp_step_f32 m={d} nh={d}", .{ m, M5Tp4.gdp_heads }), st_gdp, "");

            const gp_a = abi.Hix2Mistral5GdpPrepArgs{
                .q_conv_va = q2_d.va, .k_conv_va = k2_d.va, .a_va = a_d.va, .b_va = b_d.va,
                .a_log_va = alog_d.va, .dt_bias_va = dtb_d.va,
                .qk_norm_out_va = qkn_d.va, .meta_out_va = meta_d.va,
                .m_tokens = m, .num_heads = M5Tp4.gdp_heads,
                .l2_eps = 1e-6, .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
            };
            const gsp_a = abi.Hix2Mistral5GdpStepPrefillArgs{
                .qk_norm_va = qkn_d.va, .meta_va = meta_d.va, .v_va = v2_d.va,
                .state_io_va = st_d.va, .y_raw_va = yraw_d.va,
                .m_tokens = m, .num_heads = M5Tp4.gdp_heads, .update_state = 1, .pad = 0,
            };
            const gng_a = abi.Hix2Mistral5GdpNormGateArgs{
                .y_raw_va = yraw_d.va, .z_va = z_d.va, .norm_w_va = nw_d.va, .out_va = out_d.va,
                .m_tokens = m, .num_heads = M5Tp4.gdp_heads, .norm_eps = 1e-5, .pad = 0,
            };
            const st_gdp_dv1 = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                .{ .kern = k.gdp_prefill_prep, .grid = .{ m, M5Tp4.gdp_heads, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&gp_a) },
                .{ .kern = k.gdp_step_prefill, .grid = .{ M5Tp4.gdp_heads, 64, 1 }, .block = .{ 32, 1, 1 }, .args_bytes = std.mem.asBytes(&gsp_a) },
                .{ .kern = k.gdp_norm_gate, .grid = .{ (m + 3) / 4, M5Tp4.gdp_heads, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&gng_a) },
            });
            try printLine(out, try std.fmt.bufPrint(&eb, "gdp_step_prefill_dv1 m={d}", .{m}), st_gdp_dv1, "");
        }
    }

    // -----------------------------------------------------------------------
    // 4) Routed MoE HI2 v6.2 (cid=18 SoA, E=512, top_k=10, L=768, E_hid_loc=1024)
    // -----------------------------------------------------------------------
    try out.print("\n[4. Routed MoE HI2 v6.2 (cid=18 SoA, E=512, top_k=10)]\n", .{});
    {
        const mark = arena.mark();
        defer arena.reset(mark);

        const max_m: u32 = 2048;
        const max_pairs: u32 = max_m * M5Tp4.top_k;
        const rids_d = try arena.alloc(max_pairs * 4, 256);
        const sids_d = try arena.alloc((max_pairs + M5Tp4.n_exp * 64) * 4, 256);
        const cinfo_d = try arena.alloc((max_pairs + M5Tp4.n_exp) * 8, 256);
        const ncta_d = try arena.alloc(16, 256);
        const xi8_d = try arena.alloc(max_pairs * M5Tp4.e_hid_loc, 256);
        const xsc_d = try arena.alloc(max_pairs * 4, 256);
        const w1out_d = try arena.alloc(max_pairs * M5Tp4.e_hid_loc * 2, 256);
        const w2out_d = try arena.alloc(max_pairs * M5Tp4.l_lat * 2, 256);

        // Deterministic diverse routing across all 512 experts
        {
            const tmp_r = try allocator.alloc(u32, max_pairs);
            defer allocator.free(tmp_r);
            var rng: u64 = 0x9E3779B97F4A7C15;
            for (0..max_m) |t| {
                for (0..M5Tp4.top_k) |ki| {
                    rng = rng *% 6364136223846793005 +% 1442695040888963407;
                    tmp_r[t * M5Tp4.top_k + ki] = @intCast(((rng >> 32) +% ki * 53) % M5Tp4.n_exp);
                }
            }
            try device.copyH2D(arena.buf, rids_d.offset, std.mem.sliceAsBytes(tmp_r));
        }

        const w1_blob = try fillSyntheticSoaBlob(allocator, M5Tp4.n_exp, M5Tp4.e_hid_loc, M5Tp4.l_lat, 18, 30, 501);
        defer allocator.free(w1_blob);
        const w1_up = try uploadHi2Descs(allocator, device, &arena, w1_blob);

        const w2_blob = try fillSyntheticSoaBlob(allocator, M5Tp4.n_exp, M5Tp4.l_lat, M5Tp4.e_hid_loc, 18, 30, 502);
        defer allocator.free(w2_blob);
        const w2_up = try uploadHi2Descs(allocator, device, &arena, w2_blob);

        // Compare unfused (clamped_relu2 + v5_fwht_quant) vs fused (clamped_relu2_fwht)
        for ([_]u32{ 512, 1024, 2048 }) |m| {
            const pairs = m * M5Tp4.top_k;
            const act_u = abi.Hix2Mistral5ActArgs{
                .x_va = w1out_d.va,
                .out_va = w1out_d.va,
                .n_elems = pairs * M5Tp4.e_hid_loc,
                .clamp_scale = 16.0,
            };
            const qa_u = abi.Hix2FwhtQuantI8Args{
                .x_va = w1out_d.va,
                .inv_col_scale_va = 0,
                .experts_desc_va = 0,
                .router_ids_va = 0,
                .out_i8_va = xi8_d.va,
                .out_sc_va = xsc_d.va,
                .n_rows = pairs,
                .x_src_div = 1,
                .expert_mod = 0,
                .k_cols = M5Tp4.e_hid_loc,
                .rot_in = 128,
                .swiglu_mode = 0,
                .gate_cap = 16.0,
                .up_cap = 0.0,
                .col_off = 0,
                .seed = 0,
            };
            const st_unfused = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                .{ .kern = k.clamped_relu2, .grid = .{ (act_u.n_elems + 255) / 256, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&act_u) },
                .{ .kern = k.v5_fwht_quant.?, .grid = .{ pairs, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&qa_u) },
            });
            const st_fused = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                .{ .kern = k.clamped_relu2_fwht, .grid = .{ pairs, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&qa_u) },
            });
            var eb: [64]u8 = undefined;
            try printLine(out, try std.fmt.bufPrint(&eb, "relu2+fwht unfused pairs={d}", .{pairs}), st_unfused, "");
            try printLine(out, try std.fmt.bufPrint(&eb, "relu2+fwht fused   pairs={d}", .{pairs}), st_fused, "");
        }

        const is_rdna2 = hal.isRdna2GfxTarget(g.gfx_target);
        const bm32_nt: u32 = if (is_rdna2) 64 else 128;
        for ([_]u32{ 512, 1024, 2048 }) |m| {
            const pairs = m * M5Tp4.top_k;
            const variants = [_]struct { label: []const u8, tile_bm: u32, kern: hal.KernelDesc, grid_x_mul: u32, nt: u32 }{
                .{ .label = "bm16", .tile_bm = 16, .kern = k.v6_gemm_a8_bm16.?, .grid_x_mul = 1, .nt = 64 },
                .{ .label = "bm32", .tile_bm = 32, .kern = k.v6_gemm_a8.?, .grid_x_mul = 1, .nt = bm32_nt },
                .{ .label = "bm64", .tile_bm = 64, .kern = k.v6_gemm_a8_bm64.?, .grid_x_mul = 1, .nt = 128 },
                .{ .label = "cid18", .tile_bm = 64, .kern = k.v6_gemm_a8_bm64_bn128_cid18.?, .grid_x_mul = 2, .nt = 256 },
            };
            for (variants) |v| {
                const sa = abi.Hix2MoeSortTilesArgs{
                    .router_ids_va = rids_d.va,
                    .sorted_ids_va = sids_d.va,
                    .cta_info_va = cinfo_d.va,
                    .num_ctas_va = ncta_d.va,
                    .m_tokens = m,
                    .top_k = M5Tp4.top_k,
                    .expert_mod = M5Tp4.n_exp,
                    .tile_bm = v.tile_bm,
                };
                const max_ctas: u32 = @min(pairs, M5Tp4.n_exp) + (pairs + v.tile_bm - 1) / v.tile_bm;
                const mm1 = abi.Hix2V5GemmA8Args{
                    .x_i8_va = xi8_d.va,
                    .x_sc_va = xsc_d.va,
                    .sorted_ids_va = sids_d.va,
                    .cta_info_va = cinfo_d.va,
                    .num_ctas_va = ncta_d.va,
                    .descs_va = w1_up.desc_va,
                    .out_va = w1out_d.va,
                    .pairs = pairs,
                    .x_src_div = M5Tp4.top_k,
                    .out_stride = M5Tp4.e_hid_loc,
                    .expert_mod = M5Tp4.n_exp,
                    .out_f32 = 0,
                    .split_k = 0,
                };
                const mm2 = abi.Hix2V5GemmA8Args{
                    .x_i8_va = xi8_d.va,
                    .x_sc_va = xsc_d.va,
                    .sorted_ids_va = sids_d.va,
                    .cta_info_va = cinfo_d.va,
                    .num_ctas_va = ncta_d.va,
                    .descs_va = w2_up.desc_va,
                    .out_va = w2out_d.va,
                    .pairs = pairs,
                    .x_src_div = 1,
                    .out_stride = M5Tp4.l_lat,
                    .expert_mod = M5Tp4.n_exp,
                    .out_f32 = 0,
                    .split_k = 0,
                };
                const g1: [3]u32 = if (v.grid_x_mul == 2)
                    .{ (M5Tp4.e_hid_loc + 127) / 128, max_ctas, 1 }
                else
                    .{ max_ctas, (M5Tp4.e_hid_loc + 15) / 16, 1 };
                const g2: [3]u32 = if (v.grid_x_mul == 2)
                    .{ (M5Tp4.l_lat + 127) / 128, max_ctas, 1 }
                else
                    .{ max_ctas, (M5Tp4.l_lat + 15) / 16, 1 };
                const st_moe = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                    .{ .kern = k.qwen4_moe_sort_tiles_1cta.?, .grid = .{ 1, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&sa) },
                    .{ .kern = v.kern, .grid = g1, .block = .{ v.nt, 1, 1 }, .args_bytes = std.mem.asBytes(&mm1) },
                    .{ .kern = v.kern, .grid = g2, .block = .{ v.nt, 1, 1 }, .args_bytes = std.mem.asBytes(&mm2) },
                });
                var eb: [64]u8 = undefined;
                try printLine(out, try std.fmt.bufPrint(&eb, "moe_hi2 m={d} {s}", .{ m, v.label }), st_moe, try std.fmt.bufPrint(eb[32..], "(per_tok={d:.2}us)", .{st_moe.avg_us / @as(f64, @floatFromInt(m))}));
            }
        }
    }

    // -----------------------------------------------------------------------
    // 5) Decode & MTP Kernels (m=1..8, exact TP=4 shapes)
    // -----------------------------------------------------------------------
    try out.print("\n[5. Decode & MTP Kernels (m=1..8)]\n", .{});
    {
        const mark = arena.mark();
        defer arena.reset(mark);

        const max_m: u32 = 8;
        const max_pairs: u32 = max_m * M5Tp4.top_k;
        const n_streams: u32 = 4;
        const vocab_loc: u32 = 32768;

        // 5a) Dense HI2 v6 cid=18 SoA GEMV (4096x3072, 3072x3072, 768x3072) & Grouped MoE (w1: 1024x768, w2: 768x1024)
        const d4096_blob = try fillSyntheticSoaBlob(allocator, 1, 4096, M5Tp4.h, 18, 30, 601);
        defer allocator.free(d4096_blob);
        const d4096_up = try uploadHi2Descs(allocator, device, &arena, d4096_blob);

        const d3072_blob = try fillSyntheticSoaBlob(allocator, 1, M5Tp4.h, M5Tp4.h, 18, 30, 602);
        defer allocator.free(d3072_blob);
        const d3072_up = try uploadHi2Descs(allocator, device, &arena, d3072_blob);

        const w1_blob = try fillSyntheticSoaBlob(allocator, M5Tp4.n_exp, M5Tp4.e_hid_loc, M5Tp4.l_lat, 18, 30, 603);
        defer allocator.free(w1_blob);
        const w1_up = try uploadHi2Descs(allocator, device, &arena, w1_blob);

        const w2_blob = try fillSyntheticSoaBlob(allocator, M5Tp4.n_exp, M5Tp4.l_lat, M5Tp4.e_hid_loc, 18, 30, 604);
        defer allocator.free(w2_blob);
        const w2_up = try uploadHi2Descs(allocator, device, &arena, w2_blob);

        const rids_d = try arena.alloc(max_pairs * 4, 256);
        const rwts_d = try arena.alloc(max_pairs * 4, 256);
        const grp_d = try arena.alloc(max_pairs * @sizeOf(abi.Hix2MoeUniqueGroup), 256);
        const nuniq_d = try arena.alloc(16, 256);
        const xi8_d = try arena.alloc(max_pairs * M5Tp4.h, 256);
        const xsc_d = try arena.alloc(max_pairs * 4, 256);
        const gout_d = try arena.alloc(max_pairs * 4096 * 2, 256);
        const moe_w1_d = try arena.alloc(max_pairs * M5Tp4.e_hid_loc * 2, 256);
        const moe_w2_d = try arena.alloc(max_pairs * M5Tp4.l_lat * 2, 256);
        const moe_red_d = try arena.alloc(max_m * M5Tp4.l_lat * 2, 256);

        {
            const tmp_r = try allocator.alloc(u32, max_pairs);
            defer allocator.free(tmp_r);
            var rng: u64 = 0xD1B54A32D192ED03;
            for (0..max_m) |t| {
                for (0..M5Tp4.top_k) |ki| {
                    rng = rng *% 6364136223846793005 +% 1442695040888963407;
                    tmp_r[t * M5Tp4.top_k + ki] = @intCast(((rng >> 32) +% ki * 41) % M5Tp4.n_exp);
                }
            }
            try device.copyH2D(arena.buf, rids_d.offset, std.mem.sliceAsBytes(tmp_r));
        }

        const p4096_blob = try fillSyntheticSoaBlob(allocator, 1, 4096, M5Tp4.h, 23, 64, 611);
        defer allocator.free(p4096_blob);
        const p4096_up = try uploadHi2Descs(allocator, device, &arena, p4096_blob);

        const p3072_blob = try fillSyntheticSoaBlob(allocator, 1, M5Tp4.h, M5Tp4.h, 23, 64, 612);
        defer allocator.free(p3072_blob);
        const p3072_up = try uploadHi2Descs(allocator, device, &arena, p3072_blob);

        const gemv_shapes = [_]struct { label: []const u8, desc_va: u64, rows: u32, is_plain8: bool }{
            .{ .label = "cid18 4096x3072", .desc_va = d4096_up.desc_va, .rows = 4096, .is_plain8 = false },
            .{ .label = "cid18 3072x3072", .desc_va = d3072_up.desc_va, .rows = 3072, .is_plain8 = false },
            .{ .label = "plain8 4096x3072", .desc_va = p4096_up.desc_va, .rows = 4096, .is_plain8 = true },
            .{ .label = "plain8 3072x3072", .desc_va = p3072_up.desc_va, .rows = 3072, .is_plain8 = true },
        };
        for (gemv_shapes) |gs| {
            for ([_]u32{ 1, 2, 4, 8 }) |m| {
                const dv = abi.Hix2V5GemvA8Args{
                    .x_i8_va = xi8_d.va,
                    .x_sc_va = xsc_d.va,
                    .desc_va = gs.desc_va,
                    .router_ids_va = 0,
                    .out_va = gout_d.va,
                    .m_tokens = m,
                    .out_stride = gs.rows,
                    .expert_mod = 1,
                    .x_src_div = 1,
                    .out_f32 = 0,
                    .use_slc = 1,
                };
                const kern = if (m == 1) k.v6_gemv_a8_cta_sk4.? else if (m <= 4) k.v6_gemv_a8_m4.? else k.v6_gemv_a8_m8.?;
                const st = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                    .kern = kern,
                    .grid = .{ (gs.rows + 15) / 16, 1, 1 },
                    .block = .{ 128, 1, 1 },
                    .args_bytes = std.mem.asBytes(&dv),
                }});
                var eb: [64]u8 = undefined;
                try printLine(out, try std.fmt.bufPrint(&eb, "v6_gemv {s} m={d}", .{ gs.label, m }), st, "");
                if (!gs.is_plain8) {
                    if (k.v6_gemv_a8_cid18_soa_m4) |kc4| {
                        const kspec = if (m <= 4) kc4 else k.v6_gemv_a8_cid18_soa_m8.?;
                        const st_sp = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                            .kern = kspec,
                            .grid = .{ (gs.rows + 15) / 16, 1, 1 },
                            .block = .{ 128, 1, 1 },
                            .args_bytes = std.mem.asBytes(&dv),
                        }});
                        try printLine(out, try std.fmt.bufPrint(&eb, "cid18_soa {s} m={d}", .{ gs.label, m }), st_sp, "");
                    }
                } else {
                    if (k.v6_gemv_a8_plain8_soa_m4) |kp4| {
                        const kspec = if (m <= 4) kp4 else k.v6_gemv_a8_plain8_soa_m8.?;
                        const st_sp = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                            .kern = kspec,
                            .grid = .{ (gs.rows + 15) / 16, 1, 1 },
                            .block = .{ 128, 1, 1 },
                            .args_bytes = std.mem.asBytes(&dv),
                        }});
                        try printLine(out, try std.fmt.bufPrint(&eb, "plain8_soa {s} m={d}", .{ gs.label, m }), st_sp, "");
                    }
                }
            }
        }

        for ([_]u32{ 1, 2, 4, 8 }) |m| {
            const pairs = m * M5Tp4.top_k;
            const ga = abi.Hix2Qwen4MoeGroupSmallMArgs{
                .router_ids_va = rids_d.va,
                .groups_va = grp_d.va,
                .num_uniq_va = nuniq_d.va,
                .pairs = pairs,
                .top_k = M5Tp4.top_k,
                .expert_mod = M5Tp4.n_exp,
                .pad = 2,
            };
            const g1 = abi.Hix2V5GemvA8GroupedArgs{
                .x_i8_va = xi8_d.va, .x_sc_va = xsc_d.va, .desc_va = w1_up.desc_va,
                .groups_va = grp_d.va, .num_uniq_va = nuniq_d.va, .out_va = moe_w1_d.va,
                .out_stride = M5Tp4.e_hid_loc, .out_f32 = 0, .use_slc = 1, .x_is_pid = 0,
            };
            const fq = abi.Hix2FwhtQuantI8Args{
                .x_va = moe_w1_d.va, .inv_col_scale_va = 0, .experts_desc_va = 0, .router_ids_va = 0,
                .out_i8_va = xi8_d.va, .out_sc_va = xsc_d.va, .n_rows = pairs,
                .x_src_div = 1, .expert_mod = 0, .k_cols = M5Tp4.e_hid_loc, .rot_in = 128,
                .swiglu_mode = 0, .gate_cap = 16.0, .up_cap = 0.0, .col_off = 0, .seed = 0,
            };
            const g2 = abi.Hix2V5GemvA8GroupedArgs{
                .x_i8_va = xi8_d.va, .x_sc_va = xsc_d.va, .desc_va = w2_up.desc_va,
                .groups_va = grp_d.va, .num_uniq_va = nuniq_d.va, .out_va = moe_w2_d.va,
                .out_stride = M5Tp4.l_lat, .out_f32 = 0, .use_slc = 1, .x_is_pid = 1,
            };
            const red = abi.Hix2Mistral5MoeReduceArgs{
                .slot_out_va = moe_w2_d.va, .weights_va = rwts_d.va, .out_va = moe_red_d.va,
                .m_tokens = m, .top_k = M5Tp4.top_k, .dim = M5Tp4.l_lat, .mul_weights = 1,
            };
            const st_w1 = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                .{ .kern = k.qwen4_moe_group_small_m.?, .grid = .{ 1, 1, 1 }, .block = .{ 64, 1, 1 }, .args_bytes = std.mem.asBytes(&ga) },
                .{ .kern = k.v6_gemv_a8_grouped.?, .grid = .{ (M5Tp4.e_hid_loc + 15) / 16, pairs, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&g1) },
            });
            const st_all = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                .{ .kern = k.qwen4_moe_group_small_m.?, .grid = .{ 1, 1, 1 }, .block = .{ 64, 1, 1 }, .args_bytes = std.mem.asBytes(&ga) },
                .{ .kern = k.v6_gemv_a8_grouped.?, .grid = .{ (M5Tp4.e_hid_loc + 15) / 16, pairs, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&g1) },
                .{ .kern = k.clamped_relu2_fwht, .grid = .{ pairs, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&fq) },
                .{ .kern = k.v6_gemv_a8_grouped.?, .grid = .{ (M5Tp4.l_lat + 15) / 16, pairs, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&g2) },
                .{ .kern = k.moe_weighted_reduce, .grid = .{ m, (M5Tp4.l_lat + 255) / 256, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&red) },
            });
            var eb: [64]u8 = undefined;
            try printLine(out, try std.fmt.bufPrint(&eb, "moe_grouped cid18 w1  m={d}", .{m}), st_w1, "");
            try printLine(out, try std.fmt.bufPrint(&eb, "moe_grouped cid18 all m={d}", .{m}), st_all, "");
            if (k.v6_gemv_a8_cid18_soa_grouped) |kcg| {
                const st_w1_sp = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                    .{ .kern = k.qwen4_moe_group_small_m.?, .grid = .{ 1, 1, 1 }, .block = .{ 64, 1, 1 }, .args_bytes = std.mem.asBytes(&ga) },
                    .{ .kern = kcg, .grid = .{ (M5Tp4.e_hid_loc + 15) / 16, pairs, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&g1) },
                });
                const st_all_sp = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                    .{ .kern = k.qwen4_moe_group_small_m.?, .grid = .{ 1, 1, 1 }, .block = .{ 64, 1, 1 }, .args_bytes = std.mem.asBytes(&ga) },
                    .{ .kern = kcg, .grid = .{ (M5Tp4.e_hid_loc + 15) / 16, pairs, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&g1) },
                    .{ .kern = k.clamped_relu2_fwht, .grid = .{ pairs, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&fq) },
                    .{ .kern = kcg, .grid = .{ (M5Tp4.l_lat + 15) / 16, pairs, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&g2) },
                    .{ .kern = k.moe_weighted_reduce, .grid = .{ m, (M5Tp4.l_lat + 255) / 256, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&red) },
                });
                try printLine(out, try std.fmt.bufPrint(&eb, "moe_cid18_128 w1      m={d}", .{m}), st_w1_sp, "");
                try printLine(out, try std.fmt.bufPrint(&eb, "moe_cid18_128 all     m={d}", .{m}), st_all_sp, "");
            }
        }

        // 5b) Wide Residual + RMSNorm + FWHT Quant + WideWrite
        const streams_d = try arena.alloc(max_m * n_streams * M5Tp4.h * 2, 256);
        const rlog_d = try arena.alloc(max_m * n_streams * 4, 256);
        const nw_d = try arena.alloc(M5Tp4.h * 2, 256);
        const norm_out_d = try arena.alloc(max_m * M5Tp4.h * 2, 256);
        const y0_d = try arena.alloc(max_m * M5Tp4.h * 2, 256);
        const y1_d = try arena.alloc(max_m * M5Tp4.h * 2, 256);
        const retl_d = try arena.alloc(max_m * n_streams * 4, 256);
        const wlog_d = try arena.alloc(max_m * n_streams * 4, 256);

        for ([_]u32{ 1, 2, 4, 8 }) |m| {
            const wr_a = abi.Hix2Mistral5WideReadNormArgs{
                .streams_va = streams_d.va, .read_logit_va = rlog_d.va, .norm_w_va = nw_d.va,
                .out_va = norm_out_d.va, .m_tokens = m, .hidden_size = M5Tp4.h, .num_streams = n_streams, .eps = 1e-5,
            };
            const fq_a = abi.Hix2FwhtQuantI8Args{
                .x_va = norm_out_d.va, .inv_col_scale_va = 0, .experts_desc_va = 0, .router_ids_va = 0,
                .out_i8_va = xi8_d.va, .out_sc_va = xsc_d.va, .n_rows = m,
                .x_src_div = 1, .expert_mod = 0, .k_cols = M5Tp4.h, .rot_in = 128,
                .swiglu_mode = 0, .gate_cap = 0.0, .up_cap = 0.0, .col_off = 0, .seed = 0,
            };
            const ww_a = abi.Hix2Mistral5WideWriteArgs{
                .streams_va = streams_d.va, .y0_va = y0_d.va, .y1_va = y1_d.va,
                .ret_logit_va = retl_d.va, .write_logit_va = wlog_d.va,
                .m_tokens = m, .hidden_size = M5Tp4.h, .num_streams = n_streams, .max_forget = 0.0,
            };
            const fq_grid: u32 = if (m > 1) (m + 1) / 2 else m;
            const st_wr = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                .{ .kern = k.wide_read_rmsnorm, .grid = .{ m, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&wr_a) },
                .{ .kern = if (m > 1) k.v5_fwht_quant_multirow.? else k.v5_fwht_quant.?, .grid = .{ fq_grid, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&fq_a) },
            });
            const st_ww = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = k.wide_write, .grid = .{ m, (M5Tp4.h + 255) / 256, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&ww_a),
            }});
            const wrf_a = abi.Hix2Mistral5WideReadNormFwhtArgs{
                .streams_va = streams_d.va, .read_logit_va = rlog_d.va, .norm_w_va = nw_d.va,
                .out_f16_va = 0, .out_i8_va = xi8_d.va, .out_sc_va = xsc_d.va,
                .m_tokens = m, .hidden_size = M5Tp4.h, .num_streams = n_streams,
                .col_off = 0, .seed = 0, .eps = 1e-5,
            };
            const st_wrf = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = k.wide_read_rmsnorm_fwht, .grid = .{ m, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&wrf_a),
            }});
            const st_ww4 = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = k.wide_write_v4, .grid = .{ m, (M5Tp4.h / 8 + 255) / 256, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&ww_a),
            }});
            var eb: [64]u8 = undefined;
            try printLine(out, try std.fmt.bufPrint(&eb, "wide_read_norm+fwht m={d}", .{m}), st_wr, "");
            try printLine(out, try std.fmt.bufPrint(&eb, "wide_read_fused     m={d}", .{m}), st_wrf, "");
            try printLine(out, try std.fmt.bufPrint(&eb, "wide_write          m={d}", .{m}), st_ww, "");
            try printLine(out, try std.fmt.bufPrint(&eb, "wide_write_v4       m={d}", .{m}), st_ww4, "");
        }

        // 5c) GDP Step Decode (m=1, 2, 4 + banked m=2)
        const q_ch = M5Tp4.gdp_heads * M5Tp4.gdp_dk;
        const k_ch = M5Tp4.gdp_heads * M5Tp4.gdp_nhh * M5Tp4.gdp_dk;
        const v_ch = M5Tp4.gdp_heads * M5Tp4.gdp_nhh * M5Tp4.gdp_dv;
        const gq_d = try arena.alloc(max_m * q_ch * 2, 256);
        const gk_d = try arena.alloc(max_m * k_ch * 2, 256);
        const gv_d = try arena.alloc(max_m * v_ch * 2, 256);
        const ga_d = try arena.alloc(max_m * M5Tp4.gdp_heads * 2, 256);
        const gb_d = try arena.alloc(max_m * M5Tp4.gdp_heads * M5Tp4.gdp_nhh * 2, 256);
        const gz_d = try arena.alloc(max_m * M5Tp4.gdp_heads * M5Tp4.gdp_dv * 2, 256);
        const go_d = try arena.alloc(max_m * M5Tp4.gdp_heads * M5Tp4.gdp_dv * 2, 256);
        const galog_d = try arena.alloc(M5Tp4.gdp_heads * 4, 256);
        const gdtb_d = try arena.alloc(M5Tp4.gdp_heads * 4, 256);
        const gnw_d = try arena.alloc(M5Tp4.gdp_heads * M5Tp4.gdp_dv * 2, 256);
        const gdp_st_bytes: usize = M5Tp4.gdp_heads * M5Tp4.gdp_dv * M5Tp4.gdp_dk * 4;
        var gst_seqs_d: [4]arena_mod.VramSlice = undefined;
        for (0..4) |si| {
            gst_seqs_d[si] = try arena.alloc(gdp_st_bytes, 256);
        }
        const gst_d = gst_seqs_d[0];

        for ([_]u32{ 1, 2, 4 }) |m| {
            const gs_a = abi.Hix2Mistral5GdpStepArgs{
                .q_va = gq_d.va, .k_va = gk_d.va, .v_va = gv_d.va, .a_va = ga_d.va, .b_va = gb_d.va,
                .a_log_va = galog_d.va, .dt_bias_va = gdtb_d.va, .z_va = gz_d.va, .norm_w_va = gnw_d.va,
                .state_io_va = gst_d.va, .out_va = go_d.va, .m_tokens = m, .num_heads = M5Tp4.gdp_heads,
                .l2_eps = 1e-6, .norm_eps = 1e-5, .q_scale = 1.0 / @sqrt(@as(f32, 128.0)), .update_state = 1,
            };
            const st_g = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = k.gdp_step, .grid = .{ M5Tp4.gdp_heads, 1, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&gs_a),
            }});
            var eb: [64]u8 = undefined;
            try printLine(out, try std.fmt.bufPrint(&eb, "gdp_step_f32 dec    m={d}", .{m}), st_g, "");
        }
        {
            var gsb_a = abi.Hix2Mistral5GdpStepBankedArgs{
                .q_va = gq_d.va, .k_va = gk_d.va, .v_va = gv_d.va, .a_va = ga_d.va, .b_va = gb_d.va,
                .a_log_va = galog_d.va, .dt_bias_va = gdtb_d.va, .z_va = gz_d.va, .norm_w_va = gnw_d.va,
                .state_bank_vas = @splat(gst_d.va), .out_va = go_d.va,
                .m_tokens = 2, .num_heads = M5Tp4.gdp_heads,
                .l2_eps = 1e-6, .norm_eps = 1e-5, .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
                .base_bank = 0, .num_banks = 2, .pad = 0,
            };
            const st_gb = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                .kern = k.gdp_step_banked, .grid = .{ M5Tp4.gdp_heads, 1, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&gsb_a),
            }});
            try printLine(out, "gdp_step_banked_f32 m=2", st_gb, "");

            // Split-DV register-resident GDP: m=1, m=2 (banked), and batched c=4 (n_seqs=4, m=1)
            const gyraw_d = try arena.alloc(max_m * M5Tp4.gdp_heads * 64 * 4, 256);
            for ([_]u32{ 1, 2, 4 }) |m| {
                var sp_a = abi.Hix2Mistral5GdpStepSplitArgs{
                    .q_va = gq_d.va, .k_va = gk_d.va, .v_va = gv_d.va, .a_va = ga_d.va, .b_va = gb_d.va,
                    .a_log_va = galog_d.va, .dt_bias_va = gdtb_d.va,
                    .state_src_vas = @splat(0), .state_dst_vas = @splat(0), .y_raw_va = gyraw_d.va,
                    .tok_offs = .{ 0, 1, 2, 3, 4, 5, 6, 7 }, .seq_ms = @splat(1),
                    .n_seqs = m, .num_heads = M5Tp4.gdp_heads, .update_state = 1, .banked_mode = 0,
                    .l2_eps = 1e-6, .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
                };
                for (0..m) |si| {
                    sp_a.state_src_vas[si] = gst_seqs_d[si].va;
                    sp_a.state_dst_vas[si * 2] = gst_seqs_d[si].va;
                }
                const gng_a = abi.Hix2Mistral5GdpNormGateArgs{
                    .y_raw_va = gyraw_d.va, .z_va = gz_d.va, .norm_w_va = gnw_d.va, .out_va = go_d.va,
                    .m_tokens = m, .num_heads = M5Tp4.gdp_heads, .norm_eps = 1e-5, .pad = 0,
                };
                const st_sp = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                    .{ .kern = k.gdp_step_split, .grid = .{ M5Tp4.gdp_heads, 16, m }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&sp_a) },
                    .{ .kern = k.gdp_norm_gate, .grid = .{ (m + 3) / 4, M5Tp4.gdp_heads, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&gng_a) },
                });
                var eb: [64]u8 = undefined;
                try printLine(out, try std.fmt.bufPrint(&eb, "gdp_step_split b=1x{d}", .{m}), st_sp, "");
            }
        }

        // 5d) DSA MQA Decode SplitK (ctx=131072, topk=2048, m=1..8, fp16 & int8)
        {
            const max_ctx: u32 = 131072;
            const n_blks: u32 = max_ctx / types.KV_BLOCK_SIZE;
            const bt_d = try arena.alloc(n_blks * 4, 256);
            {
                const bt_h = try allocator.alloc(u32, n_blks);
                defer allocator.free(bt_h);
                for (0..n_blks) |bi| bt_h[bi] = @intCast((bi * 97 + 13) % n_blks);
                try device.copyH2D(arena.buf, bt_d.offset, std.mem.sliceAsBytes(bt_h));
            }
            const dq_d = try arena.alloc(max_m * M5Tp4.dsa_qh * M5Tp4.dsa_hd * 2, 256);
            const dtk_d = try arena.alloc(max_m * M5Tp4.dsa_topk * 4, 256);
            {
                const tmp_tk = try allocator.alloc(i32, max_m * M5Tp4.dsa_topk);
                defer allocator.free(tmp_tk);
                for (0..max_m) |mi| {
                    for (0..M5Tp4.dsa_topk) |ki| tmp_tk[mi * M5Tp4.dsa_topk + ki] = @intCast((ki * 61 + mi * 7) % (max_ctx - max_m));
                }
                try device.copyH2D(arena.buf, dtk_d.offset, std.mem.sliceAsBytes(tmp_tk));
            }
            const dpart_d = try arena.alloc(max_m * M5Tp4.dsa_qh * 16 * M5Tp4.dsa_hd * 4, 256);
            const dlse_d = try arena.alloc(max_m * M5Tp4.dsa_qh * 16 * 4, 256);
            const dout_d = try arena.alloc(max_m * M5Tp4.dsa_qh * M5Tp4.dsa_hd * 2, 256);
            const kc_f16 = try arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.fp16, M5Tp4.dsa_hd), 256);
            const vc_f16 = try arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.fp16, M5Tp4.dsa_hd), 256);
            const ikc_f16 = try arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.fp16, M5Tp4.idx_hd), 256);
            const kc_i8 = try arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.int8_per32, M5Tp4.dsa_hd), 256);
            const vc_i8 = try arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.int8_per32, M5Tp4.dsa_hd), 256);
            const ikc_i8 = try arena.alloc(@as(usize, n_blks) * types.kvPoolBlockBytes(.int8_per32, M5Tp4.idx_hd), 256);
            const kin_tmp = try arena.alloc(1024 * M5Tp4.dsa_hd * 2, 256);
            const vin_tmp = try arena.alloc(1024 * M5Tp4.dsa_hd * 2, 256);
            const ikin_tmp = try arena.alloc(1024 * M5Tp4.idx_hd * 2, 256);
            const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(M5Tp4.dsa_hd)));

            const dmodes = [_]struct {
                name: []const u8,
                mode_u32: u32,
                kc: u64,
                vc: u64,
                ikc: u64,
                k_com: hal.KernelDesc,
                k_dec: hal.KernelDesc,
                k_dec4: hal.KernelDesc,
            }{
                .{ .name = "fp16", .mode_u32 = abi.HIX2_M5_KV_MODE_FP16, .kc = kc_f16.va, .vc = vc_f16.va, .ikc = ikc_f16.va, .k_com = k.dsa_kv_commit, .k_dec = k.dsa_mqa_decode_splitk, .k_dec4 = k.dsa_mqa_decode_4h },
                .{ .name = "i8  ", .mode_u32 = abi.HIX2_M5_KV_MODE_INT8_PER32, .kc = kc_i8.va, .vc = vc_i8.va, .ikc = ikc_i8.va, .k_com = k.dsa_kv_commit_i8, .k_dec = k.dsa_mqa_decode_splitk_i8, .k_dec4 = k.dsa_mqa_decode_4h_i8 },
            };
            const dpart64_d = try arena.alloc(max_m * M5Tp4.dsa_qh * 64 * M5Tp4.dsa_hd * 4, 256);
            const dlse64_d = try arena.alloc(max_m * M5Tp4.dsa_qh * 64 * 4, 256);
            for (dmodes) |dm| {
                var fpos: u32 = 0;
                while (fpos < max_ctx) : (fpos += 1024) {
                    const fill_a = abi.Hix2Mistral5DsaKvCommitArgs{
                        .k_in_va = kin_tmp.va, .v_in_va = vin_tmp.va, .idx_k_in_va = ikin_tmp.va,
                        .k_cache_va = dm.kc, .v_cache_va = dm.vc, .idx_k_cache_va = dm.ikc,
                        .pos_ptr_va = 0, .block_table_va = bt_d.va, .ring_kv_va = 0, .res_va = 0,
                        .m_tokens = 1024, .head_dim = M5Tp4.dsa_hd, .idx_dim = M5Tp4.idx_hd,
                        .max_seq_len = max_ctx, .kv_mode = dm.mode_u32, .pos_imm = fpos,
                    };
                    try device.submitKernel(q, dm.k_com, .{ 1024, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fill_a), null);
                }
                for ([_]u32{ 1, 2, 4, 8 }) |m| {
                    const dec_a = abi.Hix2Mistral5DsaMqaDecodeArgs{
                        .q_va = dq_d.va, .k_cache_va = dm.kc, .v_cache_va = dm.vc, .topk_ids_va = dtk_d.va,
                        .pos_ptr_va = 0, .partial_va = dpart_d.va, .lse_va = dlse_d.va, .block_table_va = bt_d.va,
                        .host_kv_va = 0, .res_va = 0, .m_tokens = m, .n_q_heads = M5Tp4.dsa_qh,
                        .head_dim = M5Tp4.dsa_hd, .num_splits = 16, .topk = M5Tp4.dsa_topk,
                        .scale = attn_scale, .pos_imm = max_ctx - 1, .kv_mode = dm.mode_u32,
                    };
                    const red_a = abi.Hix2Mistral5DsaMqaReduceArgs{
                        .partial_va = dpart_d.va, .lse_va = dlse_d.va, .out_va = dout_d.va,
                        .m_tokens = m, .n_q_heads = M5Tp4.dsa_qh, .head_dim = M5Tp4.dsa_hd, .num_splits = 16,
                    };
                    const st_dm = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                        .{ .kern = dm.k_dec, .grid = .{ M5Tp4.dsa_qh, 16, m }, .block = .{ 64, 1, 1 }, .args_bytes = std.mem.asBytes(&dec_a) },
                        .{ .kern = k.dsa_mqa_reduce, .grid = .{ M5Tp4.dsa_qh, m, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&red_a) },
                    });
                    const sp4: u32 = if (m == 1) 64 else if (m <= 2) 32 else 16;
                    var dec4_a = dec_a;
                    dec4_a.partial_va = dpart64_d.va;
                    dec4_a.lse_va = dlse64_d.va;
                    dec4_a.num_splits = sp4;
                    var red4_a = red_a;
                    red4_a.partial_va = dpart64_d.va;
                    red4_a.lse_va = dlse64_d.va;
                    red4_a.num_splits = sp4;
                    const st_dm4 = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{
                        .{ .kern = dm.k_dec4, .grid = .{ (M5Tp4.dsa_qh + 3) / 4, sp4, m }, .block = .{ 32, 1, 1 }, .args_bytes = std.mem.asBytes(&dec4_a) },
                        .{ .kern = k.dsa_mqa_reduce, .grid = .{ M5Tp4.dsa_qh, m, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&red4_a) },
                    });
                    var eb: [64]u8 = undefined;
                    try printLine(out, try std.fmt.bufPrint(&eb, "dsa_mqa_dec {s} m={d}", .{ dm.name, m }), st_dm, "");
                    try printLine(out, try std.fmt.bufPrint(&eb, "dsa_mqa_4h  {s} m={d}", .{ dm.name, m }), st_dm4, "");
                }
            }
        }

        // 5e) Dense F16 GEMV (output_local 32768x3072, m=1,2,4,8)
        {
            const f16_x = try arena.alloc(max_m * M5Tp4.h * 2, 256);
            const f16_w = try arena.alloc(vocab_loc * M5Tp4.h * 2, 256);
            const f16_out = try arena.alloc(max_m * vocab_loc * 4, 256);
            for ([_]u32{ 1, 2, 4, 8 }) |m| {
                const da = abi.Hix2DenseGemvArgs{
                    .x_va = f16_x.va, .w_va = f16_w.va, .out_f16_va = 0, .out_f32_va = f16_out.va,
                    .m_tokens = m, .n_rows = vocab_loc, .k_cols = M5Tp4.h, .use_slc = 1,
                };
                const grid_x: u32 = if (m == 1) (vocab_loc + 1) / 2 else (vocab_loc + 3) / 4;
                const blk: u32 = if (m == 1) 64 else 128;
                const kern = if (m == 1) k.dense_gemv else k.dense_gemv_m8;
                const st_fg = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                    .kern = kern, .grid = .{ grid_x, 1, 1 }, .block = .{ blk, 1, 1 }, .args_bytes = std.mem.asBytes(&da),
                }});
                var eb: [64]u8 = undefined;
                try printLine(out, try std.fmt.bufPrint(&eb, "dense_gemv_f16 32Kx3K m={d}", .{m}), st_fg, "");
            }
            for ([_]u32{ 4, 8, 24, 512 }) |sn| {
                for ([_]u32{ 1, 2, 4, 8 }) |m| {
                    const da = abi.Hix2DenseGemvArgs{
                        .x_va = f16_x.va, .w_va = f16_w.va, .out_f16_va = 0, .out_f32_va = f16_out.va,
                        .m_tokens = m, .n_rows = sn, .k_cols = M5Tp4.h, .use_slc = 1,
                    };
                    const gx_ref: u32 = if (m == 1) (sn + 1) / 2 else (sn + 3) / 4;
                    const blk_ref: u32 = if (m == 1) 64 else 128;
                    const k_ref = if (m == 1) k.dense_gemv else k.dense_gemv_m8;
                    const st_ref = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                        .kern = k_ref, .grid = .{ gx_ref, 1, 1 }, .block = .{ blk_ref, 1, 1 }, .args_bytes = std.mem.asBytes(&da),
                    }});
                    const st_sm = try benchKernelList(device, q, sig, &pool, sys_freq, iters, &.{.{
                        .kern = k.dense_gemv_smalln, .grid = .{ sn, 1, 1 }, .block = .{ 512, 1, 1 }, .args_bytes = std.mem.asBytes(&da),
                    }});
                    var eb: [64]u8 = undefined;
                    try printLine(out, try std.fmt.bufPrint(&eb, "dense_f16   {d}x3K m={d}", .{ sn, m }), st_ref, "");
                    try printLine(out, try std.fmt.bufPrint(&eb, "dense_small {d}x3K m={d}", .{ sn, m }), st_sm, "");
                }
            }
        }
    }

    const total_s = @as(f64, @floatFromInt(nowNs() - t_all0)) / 1.0e9;
    try out.print("\n[PASS] mistral5-kernels complete in {d:.2} s\n", .{total_s});
    try out.flush();
}
