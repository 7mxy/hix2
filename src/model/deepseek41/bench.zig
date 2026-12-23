//! DeepSeek-V4.1-Flash synthetic prefill & decode microbenchmark (`hix2 bench deepseek41 --model D [--prefill-len N] [--iters I]`).
//! Note: non-qualification microbenchmark using synthetic token IDs and reused KV state;
//! use live `hix2 serve` + the `BENCHMARKING.md` cold long-context/sustained/concurrent matrix for qualification.

const std = @import("std");
const hal = @import("../../hal/hal.zig");
const model_config = @import("../../loader/model_config.zig");
const ds41_weights = @import("weights.zig");
const ds41_runner = @import("runner.zig");
const engram_mod = @import("engram.zig");

fn ms(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;
}

pub fn runBench(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    model_dir: []const u8,
    tokenizer_path: ?[]const u8,
    mc: model_config.ModelConfig,
    tokens: u32,
    iters: u32,
    allow_no_engram: bool,
    out: *std.Io.Writer,
) !void {
    const backend_kind: hal.BackendKind = if (device.gfxTarget(0) == hal.METAL_GFX_TARGET) .metal else .kfd_aql;
    if (ds41_weights.isUnsupportedContainerPath(model_dir) or
        (backend_kind == .metal and ds41_weights.isUnsupportedPackPath(model_dir)))
    {
        try out.print("Error: deepseek41 unsupported model container path '{s}' for {s}\n", .{ model_dir, @tagName(backend_kind) });
        return error.UnsupportedPackFormat;
    }
    ds41_runner.validateRunnerConfigEx(&mc, allow_no_engram, backend_kind) catch |err| {
        if (err == error.UnsupportedEngramLayers) {
            try out.print("Error: deepseek41 checkpoint sets engram_layer_mask=0x{x} (Engram layers unsupported yet); pass --allow-no-engram to run body-only\n", .{mc.engram_layer_mask});
        } else if (err == error.UnsupportedQuantMethod) {
            try out.print("Error: deepseek41 quant={s} unsupported on {s} backend\n", .{ @tagName(mc.quant_format), @tagName(backend_kind) });
        } else {
            try out.print("Error: deepseek41 checkpoint geometry unsupported ({s})\n", .{@errorName(err)});
        }
        return err;
    };
    var w = try ds41_weights.loadFromPathEx(allocator, io, device, 0, mem_kind, model_dir, mc, 1, 0, null, .{
        .allow_no_engram = allow_no_engram,
        .tokenizer_path = tokenizer_path,
        .speculator_mode = .none,
    }, out);
    defer w.deinit();

    const max_seq: u32 = @max(tokens + iters + 64, 4096);
    const rcfg = ds41_runner.RunnerConfig{
        .max_seq_len = max_seq,
        .max_chunk = 4096,
        .allow_no_engram = allow_no_engram,
    };
    var rn = try ds41_runner.Runner.initEx(allocator, io, device, null, &.{0}, q, sig, hsaco_dir, mem_kind, &.{&w}, rcfg);
    defer rn.deinit();

    var kv = try ds41_runner.KvState.initEx(device, &.{0}, mem_kind, &w.mc, rcfg);
    defer kv.deinit(device);

    var ngram = engram_mod.NgramHashState.init(allocator);
    defer ngram.deinit();

    const ids = try allocator.alloc(u32, tokens);
    defer allocator.free(ids);
    for (ids, 0..) |*id, t| id.* = @intCast((t * 7919 + 13) % w.mc.vocab_size);

    try out.print(
        "[dsv41-bench-micro] NON-QUALIFICATION synthetic microbenchmark (synthetic token IDs, reused KV; use live 'hix2 serve' + BENCHMARKING.md 64K-262K matrix for qualification)\n",
        .{},
    );
    try out.print("[dsv41-bench-micro] weights={d:.2} GiB kv={d:.2} GiB scratch={d:.2} GiB ctx={d}\n", .{
        @as(f64, @floatFromInt(w.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(kv.arena.usedBytes())) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(rn.scratch_arena.usedBytes())) / (1024.0 * 1024.0 * 1024.0),
        tokens,
    });
    try out.flush();

    // Warmup 1 chunk + 2 decode tokens
    const w_chunk = @min(tokens, rcfg.max_chunk);
    var last_tok = try rn.forwardStep(&kv, ids[0..w_chunk], 0, &ngram, false);
    _ = try rn.forwardStep(&kv, &.{last_tok}, w_chunk, &ngram, false);

    // Measured synthetic prefill loop over `tokens`
    var pf_best: f64 = std.math.inf(f64);
    var pf_total: f64 = 0.0;
    const n_pf_iters = @max(@as(u32, 1), @min(iters, 3));
    for (0..n_pf_iters) |_| {
        ngram.reset();
        const t0 = std.Io.Timestamp.now(io, .awake);
        var pos: u32 = 0;
        while (pos < tokens) {
            const c = @min(tokens - pos, rcfg.max_chunk);
            last_tok = try rn.forwardStep(&kv, ids[pos .. pos + c], pos, &ngram, false);
            pos += c;
        }
        const dt = ms(io, t0);
        pf_best = @min(pf_best, dt);
        pf_total += dt;
    }
    const pf_avg = pf_total / @as(f64, @floatFromInt(n_pf_iters));
    try out.print("  [microbench] synthetic prefill {d} tok ({d} iters): avg={d:.1} ms ({d:.1} tok/s), best={d:.1} ms ({d:.1} tok/s)\n", .{
        tokens,
        n_pf_iters,
        pf_avg,
        @as(f64, @floatFromInt(tokens)) * 1000.0 / pf_avg,
        pf_best,
        @as(f64, @floatFromInt(tokens)) * 1000.0 / pf_best,
    });

    // Measured single-token decode at context `tokens`
    const n_dec_iters = @max(iters, 5);
    const t_dec0 = std.Io.Timestamp.now(io, .awake);
    var dec_best: f64 = std.math.inf(f64);
    for (0..n_dec_iters) |i| {
        const ti0 = std.Io.Timestamp.now(io, .awake);
        last_tok = try rn.forwardStep(&kv, &.{last_tok}, tokens + @as(u32, @intCast(i)), &ngram, false);
        dec_best = @min(dec_best, ms(io, ti0));
    }
    const dec_total_ms = ms(io, t_dec0);
    const dec_avg_ms = dec_total_ms / @as(f64, @floatFromInt(n_dec_iters));
    try out.print("  [microbench] decode ({d} iters @ ctx {d}): avg={d:.2} ms ({d:.2} tok/s), best={d:.2} ms ({d:.2} tok/s), last_tok={d}\n", .{
        n_dec_iters,
        tokens,
        dec_avg_ms,
        1000.0 / dec_avg_ms,
        dec_best,
        1000.0 / dec_best,
        last_tok,
    });
    try out.flush();
}
