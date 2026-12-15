//! LFM3-Omni text-backbone quality evaluation: perplexity, mean KL(base || quant), and top-1 agreement.
//!
//! Both packs are run through the production `Runner.forward` path; final-norm + tied-head logits come
//! from `Runner.allLogits` in bounded chunks. Row `t` predicts `ids[t + 1]`, so the last row has no target.
//!
//! Memory bound: packs are loaded sequentially and freed between runs. The base model's logits for the
//! `ids.len - 1` scored rows are kept in one host f32 table (`(T - 1) * vocab * 4` bytes) so the quantized
//! pass can compare each row as it streams; quantized logits use a bounded `logit_chunk_rows` device + host
//! staging buffer, so two full `T * vocab` tables are never allocated.
const std = @import("std");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const runner = @import("runner.zig");
const cfgm = @import("config.zig");

const C = cfgm.Lfm3Config;

pub const Report = struct {
    ppl_base: f64,
    ppl_quant: f64,
    ppl_ratio: f64,
    mean_kl: f64,
    top1_agree: f64,
    n_tokens: usize,
};

const max_ppl_ratio: f64 = 1.05;
const max_mean_kl: f64 = 0.02;
const min_top1_agree: f64 = 0.95;

/// Upper bound on LFM3 text-backbone weights `loadWeights` consumes (matches `engine.zig`).
const weights_budget: usize = 3584 * 1024 * 1024;
/// Tokens forwarded per `Runner.forward` call; also `Runner`'s `max_m` activation bound.
const forward_chunk_max: u32 = 512;
/// Rows per `allLogits` call and host/device staging buffer (`64 * 128k * 4 B = 32 MiB` each).
const logit_chunk_rows: u32 = 64;

const RowSummary = struct {
    lse: f64,
    top1: u32,
};

fn rowSummary(logits: []const f32) RowSummary {
    std.debug.assert(logits.len > 0);
    var max_v: f32 = logits[0];
    var top1: u32 = 0;
    for (logits, 0..) |x, i| {
        if (x > max_v) {
            max_v = x;
            top1 = @intCast(i);
        }
    }
    const max_f: f64 = @as(f64, max_v);
    var sum: f64 = 0.0;
    for (logits) |x| sum += @exp(@as(f64, x) - max_f);
    return .{ .lse = max_f + @log(sum), .top1 = top1 };
}

fn nllFor(lse: f64, logits: []const f32, target: u32) f64 {
    return lse - @as(f64, logits[@as(usize, target)]);
}

fn rowKl(base: []const f32, base_lse: f64, quant: []const f32, quant_lse: f64) f64 {
    std.debug.assert(base.len == quant.len);
    var kl: f64 = 0.0;
    for (base, quant) |b, q| {
        const logp_base = @as(f64, b) - base_lse;
        const p_base = @exp(logp_base);
        const logp_quant = @as(f64, q) - quant_lse;
        kl += p_base * (logp_base - logp_quant);
    }
    return kl;
}

fn buildReport(n_tokens: usize, base_nll_sum: f64, quant_nll_sum: f64, kl_sum: f64, top1_matches: usize) Report {
    std.debug.assert(n_tokens > 0);
    const n: f64 = @floatFromInt(n_tokens);
    const ppl_base = @exp(base_nll_sum / n);
    const ppl_quant = @exp(quant_nll_sum / n);
    return .{
        .ppl_base = ppl_base,
        .ppl_quant = ppl_quant,
        .ppl_ratio = ppl_quant / ppl_base,
        .mean_kl = kl_sum / n,
        .top1_agree = @as(f64, @floatFromInt(top1_matches)) / n,
        .n_tokens = n_tokens,
    };
}

fn passesThresholds(report: Report) bool {
    return report.ppl_ratio <= max_ppl_ratio and report.mean_kl <= max_mean_kl and report.top1_agree >= min_top1_agree;
}

fn appendReportJson(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), report: Report) !void {
    try buf.appendSlice(allocator, "{\n");
    try buf.print(allocator, "  \"ppl_base\": {d},\n", .{report.ppl_base});
    try buf.print(allocator, "  \"ppl_quant\": {d},\n", .{report.ppl_quant});
    try buf.print(allocator, "  \"ppl_ratio\": {d},\n", .{report.ppl_ratio});
    try buf.print(allocator, "  \"mean_kl\": {d},\n", .{report.mean_kl});
    try buf.print(allocator, "  \"top1_agree\": {d},\n", .{report.top1_agree});
    try buf.print(allocator, "  \"n_tokens\": {d},\n", .{report.n_tokens});
    try buf.print(allocator, "  \"pass\": {s}\n", .{if (passesThresholds(report)) "true" else "false"});
    try buf.appendSlice(allocator, "}\n");
}

fn writeJsonFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8, report: Report) !void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    try appendReportJson(allocator, &buf, report);
    if (std.fs.path.isAbsolute(path)) {
        const file = try std.Io.Dir.createFileAbsolute(io, path, .{});
        defer file.close(io);
        try file.writeStreamingAll(io, buf.items);
    } else {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = buf.items });
    }
}

const ModelRunner = struct {
    arena: arena_mod.VramArena,
    rn: runner.Runner,
    st: runner.SeqState,
    h: arena_mod.VramSlice,
    logits_dev: arena_mod.VramSlice,

    fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        k: runner.Kernels,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        num_tokens: usize,
        max_m: u32,
        logit_rows: u32,
    ) !ModelRunner {
        const arena_bytes = weights_budget +
            runner.Runner.bytes(max_m, 1) +
            runner.SeqState.bytes(@intCast(num_tokens)) +
            @as(usize, max_m) * C.hidden * 2 +
            @as(usize, logit_rows) * C.vocab_size * 4 +
            64 * 1024 * 1024;
        var arena = try arena_mod.VramArena.init(device, 0, arena_bytes, mem_kind);
        errdefer arena.deinit(device);
        var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
        defer pack.deinit();
        const w = try runner.loadWeights(allocator, device, &arena, &pack);
        var rn = try runner.Runner.init(allocator, device, q, sig, k, w, &arena, max_m, 1);
        errdefer rn.deinit();
        const st = try runner.SeqState.init(allocator, device, &arena, @intCast(num_tokens));
        const h = try arena.alloc(@as(usize, max_m) * C.hidden * 2, 256);
        const logits_dev = try arena.alloc(@as(usize, logit_rows) * C.vocab_size * 4, 256);
        return .{
            .arena = arena,
            .rn = rn,
            .st = st,
            .h = h,
            .logits_dev = logits_dev,
        };
    }

    fn deinit(self: *ModelRunner, device: hal.DeviceHAL) void {
        self.rn.deinit();
        self.arena.deinit(device);
    }
};

fn streamModelLogits(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: runner.Kernels,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    ids: []const u32,
    max_m: u32,
    logit_rows: u32,
    context: anytype,
    comptime on_rows: anytype,
) !void {
    var model = try ModelRunner.init(allocator, device, q, sig, k, mem_kind, pack_path, ids.len, max_m, logit_rows);
    defer model.deinit(device);

    const chunk_host = try allocator.alloc(f32, @as(usize, logit_rows) * C.vocab_size);
    defer allocator.free(chunk_host);

    const total = ids.len;
    const n_pred = total - 1;
    const max_m_usize: usize = max_m;
    const num_chunks = (total + max_m_usize - 1) / max_m_usize;
    const chunk_len = (total + num_chunks - 1) / num_chunks;

    var pos: usize = 0;
    while (pos < total) {
        const m = @min(chunk_len, total - pos);
        try model.rn.embed(&model.arena, ids[pos .. pos + m], model.h.va);
        try model.rn.forward(&model.st, model.h.va, @intCast(m), @intCast(pos), null);

        const predict_end = @min(pos + m, n_pred);
        if (pos < predict_end) {
            const n_use = predict_end - pos;
            var done: usize = 0;
            while (done < n_use) {
                const n = @min(@as(usize, logit_rows), n_use - done);
                const rows_va = model.h.va + @as(u64, done) * C.hidden * 2;
                try model.rn.allLogits(rows_va, @intCast(n), model.logits_dev.va);
                try model.rn.sync();
                const logits = chunk_host[0 .. n * C.vocab_size];
                try model.arena.copyOut(device, std.mem.sliceAsBytes(logits), model.logits_dev);
                try on_rows(context, pos + done, logits);
                done += n;
            }
        }
        pos += m;
    }
}

const BaseCollector = struct {
    ids: []const u32,
    base_logits: []f32,
    base_lse: []f64,
    base_top1: []u32,
    base_nll_sum: f64 = 0.0,
    vocab_size: usize,

    fn onRows(self: *BaseCollector, row_start: usize, logits: []const f32) !void {
        std.debug.assert(logits.len % self.vocab_size == 0);
        const n = logits.len / self.vocab_size;
        for (0..n) |i| {
            const t = row_start + i;
            const row = logits[i * self.vocab_size ..][0..self.vocab_size];
            const summary = rowSummary(row);
            const target = self.ids[t + 1];
            self.base_lse[t] = summary.lse;
            self.base_top1[t] = summary.top1;
            self.base_nll_sum += nllFor(summary.lse, row, target);
            @memcpy(self.base_logits[t * self.vocab_size ..][0..self.vocab_size], row);
        }
    }
};

const QuantCollector = struct {
    ids: []const u32,
    base_logits: []const f32,
    base_lse: []const f64,
    base_top1: []const u32,
    quant_nll_sum: f64 = 0.0,
    kl_sum: f64 = 0.0,
    top1_matches: usize = 0,
    vocab_size: usize,

    fn onRows(self: *QuantCollector, row_start: usize, logits: []const f32) !void {
        std.debug.assert(logits.len % self.vocab_size == 0);
        const n = logits.len / self.vocab_size;
        for (0..n) |i| {
            const t = row_start + i;
            const qrow = logits[i * self.vocab_size ..][0..self.vocab_size];
            const qsum = rowSummary(qrow);
            const target = self.ids[t + 1];
            self.quant_nll_sum += nllFor(qsum.lse, qrow, target);
            const brow = self.base_logits[t * self.vocab_size ..][0..self.vocab_size];
            self.kl_sum += @max(0.0, rowKl(brow, self.base_lse[t], qrow, qsum.lse));
            if (qsum.top1 == self.base_top1[t]) self.top1_matches += 1;
        }
    }
};

pub fn evaluate(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    base_pack: []const u8,
    quant_pack: []const u8,
    ids: []const u32,
    out_json_path: ?[]const u8,
    out: *std.Io.Writer,
) !Report {
    if (ids.len < 2) return error.TooFewTokens;
    if (ids.len > std.math.maxInt(u32)) return error.TooManyTokens;
    for (ids) |id| {
        if (id >= C.vocab_size) return error.InvalidTokenId;
    }
    const n_pred = ids.len - 1;
    const max_m: u32 = @intCast(@min(ids.len, @as(usize, forward_chunk_max)));
    const logit_rows: u32 = @intCast(@min(@as(usize, max_m), @min(@as(usize, logit_chunk_rows), n_pred)));
    const vocab_size: usize = C.vocab_size;

    const k = try runner.loadKernels(allocator, io, device, hsaco_dir);

    const base_total = try std.math.mul(usize, n_pred, vocab_size);
    const base_logits = try allocator.alloc(f32, base_total);
    defer allocator.free(base_logits);
    const base_lse = try allocator.alloc(f64, n_pred);
    defer allocator.free(base_lse);
    const base_top1 = try allocator.alloc(u32, n_pred);
    defer allocator.free(base_top1);

    var base_ctx = BaseCollector{
        .ids = ids,
        .base_logits = base_logits,
        .base_lse = base_lse,
        .base_top1 = base_top1,
        .vocab_size = vocab_size,
    };
    try streamModelLogits(allocator, device, q, sig, k, mem_kind, base_pack, ids, max_m, logit_rows, &base_ctx, BaseCollector.onRows);
    try out.print("[lfm3-ppl] base pass done: {d} scored tokens\n", .{n_pred});
    try out.flush();

    var quant_ctx = QuantCollector{
        .ids = ids,
        .base_logits = base_logits,
        .base_lse = base_lse,
        .base_top1 = base_top1,
        .vocab_size = vocab_size,
    };
    try streamModelLogits(allocator, device, q, sig, k, mem_kind, quant_pack, ids, max_m, logit_rows, &quant_ctx, QuantCollector.onRows);

    const report = buildReport(n_pred, base_ctx.base_nll_sum, quant_ctx.quant_nll_sum, quant_ctx.kl_sum, quant_ctx.top1_matches);
    const pass = passesThresholds(report);
    if (out_json_path) |path| {
        try writeJsonFile(io, allocator, path, report);
    }
    try out.print(
        "[lfm3-ppl] n_tokens={d} ppl_base={d:.6} ppl_quant={d:.6} ppl_ratio={d:.6} mean_kl={d:.6} top1_agree={d:.6} pass={s}\n",
        .{ report.n_tokens, report.ppl_base, report.ppl_quant, report.ppl_ratio, report.mean_kl, report.top1_agree, if (pass) "true" else "false" },
    );
    try out.flush();
    return report;
}

test "ppl math on synthetic logits" {
    const base = [_]f32{ 0.0, 0.0 };
    const quant = [_]f32{ @as(f32, @floatCast(@log(@as(f64, 3.0)))), 0.0 };

    const bs = rowSummary(&base);
    const qs = rowSummary(&quant);
    try std.testing.expectApproxEqAbs(@log(@as(f64, 2.0)), bs.lse, 1e-12);
    try std.testing.expectEqual(@as(u32, 0), bs.top1);
    try std.testing.expectApproxEqAbs(@log(@as(f64, 4.0)), qs.lse, 1e-6);
    try std.testing.expectEqual(@as(u32, 0), qs.top1);
    try std.testing.expectApproxEqAbs(@log(@as(f64, 2.0)), nllFor(bs.lse, &base, 1), 1e-12);
    try std.testing.expectApproxEqAbs(@log(@as(f64, 4.0)), nllFor(qs.lse, &quant, 1), 1e-6);
    try std.testing.expectApproxEqAbs(0.5 * @log(@as(f64, 4.0 / 3.0)), rowKl(&base, bs.lse, &quant, qs.lse), 1e-6);
}

test "report aggregation, thresholds, and JSON" {
    const allocator = std.testing.allocator;

    // Row 0: base [0, 0], quant [0, 0], target 0 -> nll ln2 / ln2, KL 0, top1 agree.
    // Row 1: base [0, 0], quant [0, ln3], target 1 -> nll ln2 / ln(4/3), KL 0.5*ln(4/3), top1 disagree (0 vs 1).
    const base = [_]f32{ 0.0, 0.0 };
    const quant0 = [_]f32{ 0.0, 0.0 };
    const quant1 = [_]f32{ 0.0, @as(f32, @floatCast(@log(@as(f64, 3.0)))) };

    var base_nll_sum: f64 = 0.0;
    var quant_nll_sum: f64 = 0.0;
    var kl_sum: f64 = 0.0;
    var top1_matches: usize = 0;
    const bs = rowSummary(&base);
    const rows = [_]struct { q: []const f32, target: u32 }{
        .{ .q = &quant0, .target = 0 },
        .{ .q = &quant1, .target = 1 },
    };
    for (rows) |row| {
        const qs = rowSummary(row.q);
        base_nll_sum += nllFor(bs.lse, &base, row.target);
        quant_nll_sum += nllFor(qs.lse, row.q, row.target);
        kl_sum += @max(0.0, rowKl(&base, bs.lse, row.q, qs.lse));
        if (bs.top1 == qs.top1) top1_matches += 1;
    }

    const report = buildReport(2, base_nll_sum, quant_nll_sum, kl_sum, top1_matches);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), report.ppl_base, 1e-12);
    try std.testing.expectApproxEqAbs(@sqrt(@as(f64, 8.0 / 3.0)), report.ppl_quant, 1e-6);
    try std.testing.expectApproxEqAbs(@sqrt(@as(f64, 2.0 / 3.0)), report.ppl_ratio, 1e-6);
    try std.testing.expectApproxEqAbs(0.25 * @log(@as(f64, 4.0 / 3.0)), report.mean_kl, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), report.top1_agree, 1e-12);
    try std.testing.expectEqual(@as(usize, 2), report.n_tokens);
    try std.testing.expect(!passesThresholds(report));

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    try appendReportJson(allocator, &buf, report);
    inline for (.{ "ppl_base", "ppl_quant", "ppl_ratio", "mean_kl", "top1_agree", "n_tokens", "pass" }) |key| {
        try std.testing.expect(std.mem.indexOf(u8, buf.items, key) != null);
    }
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"pass\": false") != null);

    const good = Report{ .ppl_base = 2.0, .ppl_quant = 2.1, .ppl_ratio = 1.05, .mean_kl = 0.02, .top1_agree = 0.95, .n_tokens = 100 };
    try std.testing.expect(passesThresholds(good));
    buf.clearRetainingCapacity();
    try appendReportJson(allocator, &buf, good);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"pass\": true") != null);
}

test "writeJsonFile writes report with pass field" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const out_path = try std.fmt.allocPrint(std.testing.allocator, "{s}/report.json", .{path_buf[0..dir_len]});
    defer std.testing.allocator.free(out_path);
    const report = Report{ .ppl_base = 2.0, .ppl_quant = 2.1, .ppl_ratio = 1.05, .mean_kl = 0.02, .top1_agree = 0.95, .n_tokens = 7 };
    try writeJsonFile(std.testing.io, std.testing.allocator, out_path, report);
    const raw = try tmp.dir.readFileAlloc(std.testing.io, "report.json", std.testing.allocator, .limited(64 * 1024));
    defer std.testing.allocator.free(raw);
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"n_tokens\": 7") != null);
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"pass\": true") != null);
}
