// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Standalone Gate 0 microbench for batched prefetched FITQ 2.0 CPU cold-expert kernels.
//!
//! Uses exact DSv4.1 TP=4 (`moe_tp=2, ep=2`) shard dimensions (`w13=[2304,5120] fq2p5`,
//! `w2=[5120,1152] fq3`, `~5.625 MiB`/expert) over a cold working set exceeding L3 cache.
//!
//! Build and run (native AVX2 on target CPU):
//!   zig build bench-cpu-tail-fitq2 -Doptimize=ReleaseFast -Dcpu=native \
//!     -Dbuild-hip=false -Dbuild-ebpf=false -Dbuild-metal=false

const std = @import("std");
const cold_v7 = @import("cold_v7");
const hybrid_deque = @import("hybrid_deque");
const util = @import("util");
const pool_mod = struct {
    pub const ThreadPool = cold_v7.ThreadPool;
};
const isa = cold_v7.cpu_isa;

const HIDDEN: usize = 5120;
const INTER_LOCAL: usize = 1152;
const W13_ROWS: usize = 2 * INTER_LOCAL; // 2304
const W13_COLS: usize = HIDDEN; // 5120
const W2_ROWS: usize = HIDDEN; // 5120
const W2_COLS: usize = INTER_LOCAL; // 1152
const H_BLK: usize = HIDDEN / cold_v7.FITQ2_A8_BLOCK_SIZE; // 40
const I_BLK: usize = INTER_LOCAL / cold_v7.FITQ2_A8_BLOCK_SIZE; // 9

fn parseUsizeArg(args: *std.process.Args.Iterator, flag: []const u8) !usize {
    const val = args.next() orelse return error.MissingArgValue;
    return std.fmt.parseInt(usize, val, 10) catch {
        std.debug.print("invalid integer for {s}: {s}\n", .{ flag, val });
        return error.InvalidArgValue;
    };
}

fn parseF64Arg(args: *std.process.Args.Iterator, flag: []const u8) !f64 {
    const val = args.next() orelse return error.MissingArgValue;
    return std.fmt.parseFloat(f64, val) catch {
        std.debug.print("invalid float for {s}: {s}\n", .{ flag, val });
        return error.InvalidArgValue;
    };
}

fn monoNs() u64 {
    return @intCast(@max(@as(i128, 0), util.common.nowNs()));
}

const WorkCtx = struct {
    experts_w13: []const []const u8,
    experts_w2: []const []const u8,
    s_w13: []const f32,
    s_w2: []const f32,
    x_i8: []const i8,
    x_sc: []const f32,
    x_sum: []const i32,
    a_i8: []const i8,
    a_sc: []const f32,
    a_sum: []const i32,
    out_w13: []f32,
    out_w2: []f32,
    m_tokens: usize,
    active_isa: isa.CpuIsa,
    batched: bool,
    n_threads: usize,
    w13_code: cold_v7.Fitq2Code,
    w2_code: cold_v7.Fitq2Code,

    fn run(self: *const WorkCtx, start: usize, end: usize) void {
        const w13_stride = self.m_tokens * W13_ROWS;
        const w2_stride = self.m_tokens * W2_ROWS;
        for (start..end) |e| {
            const d13 = cold_v7.Fitq2MatmulDesc{
                .code = self.w13_code,
                .qdata = self.experts_w13[e].ptr,
                .s_row = self.s_w13.ptr,
                .rows = W13_ROWS,
                .cols = W13_COLS,
            };
            const d2 = cold_v7.Fitq2MatmulDesc{
                .code = self.w2_code,
                .qdata = self.experts_w2[e].ptr,
                .s_row = self.s_w2.ptr,
                .rows = W2_ROWS,
                .cols = W2_COLS,
            };
            const o13 = self.out_w13.ptr + (e % self.n_threads) * w13_stride;
            const o2 = self.out_w2.ptr + (e % self.n_threads) * w2_stride;
            if (self.batched) {
                cold_v7.matmulFitq2BatchedDispatch(self.active_isa, d13, self.x_i8.ptr, self.x_sc.ptr, self.x_sum.ptr, self.m_tokens, 0, W13_ROWS, o13);
                cold_v7.matmulFitq2BatchedDispatch(self.active_isa, d2, self.a_i8.ptr, self.a_sc.ptr, self.a_sum.ptr, self.m_tokens, 0, W2_ROWS, o2);
            } else {
                cold_v7.matmulFitq2Dispatch(self.active_isa, d13, self.x_i8.ptr, self.x_sc.ptr, self.x_sum.ptr, self.m_tokens, 0, W13_ROWS, o13);
                cold_v7.matmulFitq2Dispatch(self.active_isa, d2, self.a_i8.ptr, self.a_sc.ptr, self.a_sum.ptr, self.m_tokens, 0, W2_ROWS, o2);
            }
        }
    }
};

fn runSweep(pool: *pool_mod.ThreadPool, ctx: WorkCtx, n_experts: usize, iters: usize) f64 {
    // Warmup
    pool.parallelFor(n_experts, 1, &ctx, WorkCtx.run);
    var best_ns: u64 = std.math.maxInt(u64);
    for (0..iters) |_| {
        const t0 = monoNs();
        pool.parallelFor(n_experts, 1, &ctx, WorkCtx.run);
        const dt = monoNs() - t0;
        if (dt < best_ns) best_ns = dt;
    }
    return @as(f64, @floatFromInt(best_ns)) / 1e6; // ms
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    var args = std.process.Args.Iterator.init(init.minimal.args);
    _ = args.next();

    var n_experts: usize = 96;
    var iters: usize = 3;
    var link_gbps: f64 = 25.0;
    var stream_ms: u64 = 0;
    var stream_t: usize = 4;
    var verify_only = false;
    var do_verify = true;
    var active_isa: isa.CpuIsa = .avx2;
    var thread_list_buf: [8]usize = .{ 8, 16, 32, 46, 0, 0, 0, 0 };
    var thread_count: usize = 4;
    var w13_code: cold_v7.Fitq2Code = .fq2p5;
    var w2_code: cold_v7.Fitq2Code = .fq3;

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--experts")) {
            n_experts = @max(1, try parseUsizeArg(&args, arg));
        } else if (std.mem.eql(u8, arg, "--iters")) {
            iters = @max(1, try parseUsizeArg(&args, arg));
        } else if (std.mem.eql(u8, arg, "--link-gbps")) {
            link_gbps = try parseF64Arg(&args, arg);
        } else if (std.mem.eql(u8, arg, "--stream-ms")) {
            stream_ms = try parseUsizeArg(&args, arg);
        } else if (std.mem.eql(u8, arg, "--batch-t")) {
            stream_t = std.math.clamp(try parseUsizeArg(&args, arg), 1, 8);
        } else if (std.mem.eql(u8, arg, "--verify-only")) {
            verify_only = true;
        } else if (std.mem.eql(u8, arg, "--no-verify")) {
            do_verify = false;
        } else if (std.mem.eql(u8, arg, "--isa")) {
            const v = args.next() orelse return error.MissingArgValue;
            active_isa = (try isa.parseCpuIsa(v)) orelse (try isa.resolveIsa(null));
        } else if (std.mem.eql(u8, arg, "--threads")) {
            const raw = args.next() orelse return error.MissingArgValue;
            thread_count = 0;
            var it = std.mem.splitScalar(u8, raw, ',');
            while (it.next()) |tok| {
                if (thread_count >= thread_list_buf.len) break;
                thread_list_buf[thread_count] = @max(1, try std.fmt.parseInt(usize, tok, 10));
                thread_count += 1;
            }
        } else if (std.mem.eql(u8, arg, "--fq2p5-only")) {
            w13_code = .fq2p5;
            w2_code = .fq2p5;
        } else if (std.mem.eql(u8, arg, "--help")) {
            std.debug.print(
                \\Usage: bench_cpu_tail_fitq2 [options]
                \\  --experts N       cold experts in working set (default 96 = ~540 MiB)
                \\  --threads a,b,c   comma-separated thread counts (default 8,16,32,46)
                \\  --iters N         timed sweeps per config (default 3)
                \\  --link-gbps F     reference PCIe H2D GB/s for f_cpu calc (default 25.0)
                \\  --isa auto|scalar|avx2|avx512 (default avx2)
                \\  --stream-ms MS    run continuous batched stream for MS ms (DMA contention test)
                \\  --batch-t T       token batch size for --stream-ms (1..8, default 4)
                \\  --fq2p5-only      use fq2p5 for both w13 and w2
                \\  --verify-only     check bit-exactness and exit
                \\  --no-verify       skip parity check
                \\
            , .{});
            return;
        } else {
            std.debug.print("unknown flag: {s}\n", .{arg});
            return error.InvalidArg;
        }
    }

    const w13_bytes: usize = (W13_ROWS / 16) * (W13_COLS / 16) * @as(usize, w13_code.spec().W) * 4;
    const w2_bytes: usize = (W2_ROWS / 16) * (W2_COLS / 16) * @as(usize, w2_code.spec().W) * 4;
    const bytes_per_exp = w13_bytes + w2_bytes;
    const total_bytes = n_experts * bytes_per_exp;
    const total_gib = @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0);

    std.debug.print(
        "bench_cpu_tail_fitq2: isa={s} w13={s}({d}x{d} {d}B) w2={s}({d}x{d} {d}B) per_exp={d:.3}MiB experts={d} total={d:.3}GiB link={d:.1}GB/s\n",
        .{
            @tagName(active_isa),
            @tagName(w13_code),
            W13_ROWS,
            W13_COLS,
            w13_bytes,
            @tagName(w2_code),
            W2_ROWS,
            W2_COLS,
            w2_bytes,
            @as(f64, @floatFromInt(bytes_per_exp)) / (1024.0 * 1024.0),
            n_experts,
            total_gib,
            link_gbps,
        },
    );

    const backing = try alloc.alignedAlloc(u8, .@"64", total_bytes);
    defer alloc.free(backing);
    var prng = std.Random.DefaultPrng.init(0xD541_F172);
    const rng = prng.random();
    // Fill deterministically and fast.
    for (0..(total_bytes / 8)) |i| {
        const words: [*]u64 = @ptrCast(@alignCast(backing.ptr));
        words[i] = rng.int(u64);
    }

    const experts_w13 = try alloc.alloc([]const u8, n_experts);
    defer alloc.free(experts_w13);
    const experts_w2 = try alloc.alloc([]const u8, n_experts);
    defer alloc.free(experts_w2);
    for (0..n_experts) |e| {
        const base = e * bytes_per_exp;
        experts_w13[e] = backing[base .. base + w13_bytes];
        experts_w2[e] = backing[base + w13_bytes .. base + bytes_per_exp];
    }

    const s_w13 = try alloc.alloc(f32, W13_ROWS);
    defer alloc.free(s_w13);
    const s_w2 = try alloc.alloc(f32, W2_ROWS);
    defer alloc.free(s_w2);
    for (s_w13, 0..) |*s, i| s.* = 0.005 + @as(f32, @floatFromInt(i % 7)) * 0.001;
    for (s_w2, 0..) |*s, i| s.* = 0.004 + @as(f32, @floatFromInt(i % 9)) * 0.001;

    const max_t: usize = 8;
    const x_i8 = try alloc.alloc(i8, max_t * HIDDEN);
    defer alloc.free(x_i8);
    const x_sc = try alloc.alloc(f32, max_t * H_BLK);
    defer alloc.free(x_sc);
    const x_sum = try alloc.alloc(i32, max_t * H_BLK);
    defer alloc.free(x_sum);
    const a_i8 = try alloc.alloc(i8, max_t * INTER_LOCAL);
    defer alloc.free(a_i8);
    const a_sc = try alloc.alloc(f32, max_t * I_BLK);
    defer alloc.free(a_sc);
    const a_sum = try alloc.alloc(i32, max_t * I_BLK);
    defer alloc.free(a_sum);
    for (x_i8) |*v| v.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
    for (a_i8) |*v| v.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
    for (0..max_t) |m| {
        for (0..H_BLK) |kb| {
            var s: i32 = 0;
            for (0..128) |ci| s += x_i8[m * HIDDEN + kb * 128 + ci];
            x_sum[m * H_BLK + kb] = s;
            x_sc[m * H_BLK + kb] = 0.01 + @as(f32, @floatFromInt((m + kb) % 5)) * 0.002;
        }
        for (0..I_BLK) |kb| {
            var s: i32 = 0;
            for (0..128) |ci| s += a_i8[m * INTER_LOCAL + kb * 128 + ci];
            a_sum[m * I_BLK + kb] = s;
            a_sc[m * I_BLK + kb] = 0.01 + @as(f32, @floatFromInt((m + kb) % 5)) * 0.002;
        }
    }

    var max_threads: usize = 1;
    for (thread_list_buf[0..thread_count]) |nt| max_threads = @max(max_threads, nt);
    const out_w13 = try alloc.alloc(f32, max_threads * max_t * W13_ROWS);
    defer alloc.free(out_w13);
    const out_w2 = try alloc.alloc(f32, max_threads * max_t * W2_ROWS);
    defer alloc.free(out_w2);

    if (do_verify) {
        const ref13 = try alloc.alloc(f32, max_t * W13_ROWS);
        defer alloc.free(ref13);
        const ref2 = try alloc.alloc(f32, max_t * W2_ROWS);
        defer alloc.free(ref2);
        const d13 = cold_v7.Fitq2MatmulDesc{ .code = w13_code, .qdata = experts_w13[0].ptr, .s_row = s_w13.ptr, .rows = W13_ROWS, .cols = W13_COLS };
        const d2 = cold_v7.Fitq2MatmulDesc{ .code = w2_code, .qdata = experts_w2[0].ptr, .s_row = s_w2.ptr, .rows = W2_ROWS, .cols = W2_COLS };
        for ([_]usize{ 1, 2, 4, 8 }) |m| {
            cold_v7.matmulFitq2Simd(4, d13, x_i8.ptr, x_sc.ptr, x_sum.ptr, m, 0, W13_ROWS, ref13.ptr);
            cold_v7.matmulFitq2BatchedDispatch(active_isa, d13, x_i8.ptr, x_sc.ptr, x_sum.ptr, m, 0, W13_ROWS, out_w13.ptr);
            if (!std.mem.eql(f32, ref13[0 .. m * W13_ROWS], out_w13[0 .. m * W13_ROWS])) {
                std.debug.print("VERIFY FAIL w13 T={d}\n", .{m});
                return error.ParityMismatch;
            }
            cold_v7.matmulFitq2Simd(4, d2, a_i8.ptr, a_sc.ptr, a_sum.ptr, m, 0, W2_ROWS, ref2.ptr);
            cold_v7.matmulFitq2BatchedDispatch(active_isa, d2, a_i8.ptr, a_sc.ptr, a_sum.ptr, m, 0, W2_ROWS, out_w2.ptr);
            if (!std.mem.eql(f32, ref2[0 .. m * W2_ROWS], out_w2[0 .. m * W2_ROWS])) {
                std.debug.print("VERIFY FAIL w2 T={d}\n", .{m});
                return error.ParityMismatch;
            }
        }
        std.debug.print("VERIFY PASS: bit-exact w13+w2 across T=1,2,4,8 (isa={s})\n", .{@tagName(active_isa)});
        if (verify_only) return;
    }

    if (stream_ms > 0) {
        const nt = thread_list_buf[0];
        const pool = try pool_mod.ThreadPool.init(alloc, nt);
        defer pool.deinit();
        const ctx = WorkCtx{
            .experts_w13 = experts_w13,
            .experts_w2 = experts_w2,
            .s_w13 = s_w13,
            .s_w2 = s_w2,
            .x_i8 = x_i8,
            .x_sc = x_sc,
            .x_sum = x_sum,
            .a_i8 = a_i8,
            .a_sc = a_sc,
            .a_sum = a_sum,
            .out_w13 = out_w13,
            .out_w2 = out_w2,
            .m_tokens = stream_t,
            .active_isa = active_isa,
            .batched = true,
            .n_threads = nt,
            .w13_code = w13_code,
            .w2_code = w2_code,
        };
        const t_start = monoNs();
        const deadline = t_start + stream_ms * 1_000_000;
        var sweeps: usize = 0;
        var total_ns: u64 = 0;
        while (monoNs() < deadline) {
            const s0 = monoNs();
            pool.parallelFor(n_experts, 1, &ctx, WorkCtx.run);
            const sdt = monoNs() - s0;
            total_ns += sdt;
            sweeps += 1;
            const gbps = (@as(f64, @floatFromInt(total_bytes)) / 1e9) / (@as(f64, @floatFromInt(sdt)) / 1e9);
            std.debug.print("STREAM sweep={d:3} threads={d:2} T={d} ms={d:6.2} eff_GB/s={d:6.2}\n", .{ sweeps, nt, stream_t, @as(f64, @floatFromInt(sdt)) / 1e6, gbps });
        }
        const avg_gbps = (@as(f64, @floatFromInt(total_bytes * sweeps)) / 1e9) / (@as(f64, @floatFromInt(total_ns)) / 1e9);
        std.debug.print("STREAM_AVG sweeps={d} threads={d} T={d} avg_eff_GB/s={d:.2}\n", .{ sweeps, nt, stream_t, avg_gbps });
        return;
    }

    std.debug.print("threads  T   base_ms  batch_ms   speedup  base_GB/s  batch_GB/s  ms/exp  f_cpu(k=1)\n", .{});
    for (thread_list_buf[0..thread_count]) |nt| {
        const pool = try pool_mod.ThreadPool.init(alloc, nt);
        defer pool.deinit();
        for ([_]usize{ 1, 2, 4, 8 }) |m| {
            var ctx_base = WorkCtx{
                .experts_w13 = experts_w13,
                .experts_w2 = experts_w2,
                .s_w13 = s_w13,
                .s_w2 = s_w2,
                .x_i8 = x_i8,
                .x_sc = x_sc,
                .x_sum = x_sum,
                .a_i8 = a_i8,
                .a_sc = a_sc,
                .a_sum = a_sum,
                .out_w13 = out_w13,
                .out_w2 = out_w2,
                .m_tokens = m,
                .active_isa = active_isa,
                .batched = false,
                .n_threads = nt,
                .w13_code = w13_code,
                .w2_code = w2_code,
            };
            var ctx_batch = ctx_base;
            ctx_batch.batched = true;
            _ = &ctx_base;
            const base_ms = runSweep(pool, ctx_base, n_experts, iters);
            const batch_ms = runSweep(pool, ctx_batch, n_experts, iters);
            const bytes_f = @as(f64, @floatFromInt(total_bytes));
            const base_gbps = bytes_f / (base_ms * 1e6);
            const batch_gbps = bytes_f / (batch_ms * 1e6);
            const ms_per_exp = batch_ms / @as(f64, @floatFromInt(n_experts));
            const f_cpu = hybrid_deque.HybriMoEDynamicSplitter.cpuShareFromLinkRatio(link_gbps, batch_gbps, 1.0);
            std.debug.print(
                "{d:7}  {d}  {d:8.2}  {d:8.2}  {d:7.2}x  {d:9.2}  {d:10.2}  {d:6.3}  {d:10.3}\n",
                .{ nt, m, base_ms, batch_ms, base_ms / batch_ms, base_gbps, batch_gbps, ms_per_exp, f_cpu },
            );
        }
    }
}
