const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const hal = @import("../hal/hal.zig");
const expert_pager = @import("expert_pager.zig");
const ssd_expert_store = @import("ssd_expert_store.zig");
const nvme_pager = @import("nvme_pager.zig");
const inkling2_prefill = @import("../model/inkling2/prefill.zig");
const inkling2_batched = @import("../model/inkling2/batched_decode.zig");
const inkling2_engine = @import("../model/inkling2/engine.zig");
const pack_qwen4 = @import("../model/qwen4/pack.zig");
const pack_qwen4_test = @import("../model/qwen4/pack_test.zig");
const fitq_loader = @import("../model/qwen4/fitq_loader.zig");
const runner = @import("../model/qwen4/runner.zig");

const Qwen4Engine = runner.Qwen4Engine;
const Qwen4EngineConfig = runner.Qwen4EngineConfig;

const MoeScenarioResult = struct {
    prefill_logits: []f32,
    decode_logits: []f32,
    tokens: [5]u32,
    stats: ?expert_pager.MoeOffloadStats,
    lookahead_prefetches: u64,
    graph_hits: u64,

    fn deinit(self: *MoeScenarioResult, allocator: std.mem.Allocator) void {
        allocator.free(self.prefill_logits);
        allocator.free(self.decode_logits);
    }
};

fn runMoeScenario(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    prompt: []const u32,
    cfg: Qwen4EngineConfig,
    expect_pager: bool,
) !MoeScenarioResult {
    var eng = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, cfg);
    defer eng.deinit();

    if ((eng.w.expert_pager != null) != expect_pager) {
        return error.VerificationFailed;
    }

    const vocab: usize = eng.w.mc.vocab_size;
    const prefill_logits = try allocator.alloc(f32, vocab);
    errdefer allocator.free(prefill_logits);
    const decode_logits = try allocator.alloc(f32, vocab);
    errdefer allocator.free(decode_logits);

    const sl = &eng.slots[0];
    try eng.zeroSlotState(sl);
    sl.history.clearRetainingCapacity();
    try sl.history.appendSlice(allocator, prompt);

    var tokens: [5]u32 = undefined;
    tokens[0] = try eng.forwardChunk(sl, prompt, 0, true, .{ .max_tokens = 5, .temperature = 0.0 });
    try eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(prefill_logits), eng.scratch.logits);
    try sl.history.append(allocator, tokens[0]);

    for (1..5) |step_i| {
        const pos: u32 = @intCast(prompt.len + step_i - 1);
        const cur_tok = sl.history.items[sl.history.items.len - 1 .. sl.history.items.len];
        const next_tok = try eng.forwardChunk(sl, cur_tok, pos, true, .{ .max_tokens = 5, .temperature = 0.0 });
        tokens[step_i] = next_tok;
        try sl.history.append(allocator, next_tok);
        if (step_i == 4) {
            try eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(decode_logits), eng.scratch.logits);
        }
    }
    sl.history.clearRetainingCapacity();

    var stats: ?expert_pager.MoeOffloadStats = null;
    var lookahead_prefetches: u64 = 0;
    if (eng.w.expert_pager) |*ep| {
        stats = ep.snapshotStats();
        lookahead_prefetches = stats.?.lookahead_prefetches;
    }

    return .{
        .prefill_logits = prefill_logits,
        .decode_logits = decode_logits,
        .tokens = tokens,
        .stats = stats,
        .lookahead_prefetches = lookahead_prefetches,
        .graph_hits = eng.graph_hits,
    };
}

fn verifyParity(
    label: []const u8,
    base: *const MoeScenarioResult,
    cand: *const MoeScenarioResult,
    dec_max_abs_tol: f64,
    dec_rel_l2_tol: f64,
    out: anytype,
) !struct { rel_l2: f64, dec_max_abs: f64, dec_rel_l2: f64 } {
    for (0..base.tokens.len) |i| {
        if (cand.tokens[i] != base.tokens[i]) {
            try out.print(
                "[FAIL] {s}_token[{d}]: got={d} expected={d}\n",
                .{ label, i, cand.tokens[i], base.tokens[i] },
            );
            return error.VerificationFailed;
        }
    }

    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (base.prefill_logits, cand.prefill_logits) |a, b| {
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
            try out.print("[FAIL] {s}_prefill: non-finite logit observed\n", .{label});
            return error.VerificationFailed;
        }
        const da = @as(f64, a) - @as(f64, b);
        num += da * da;
        den += @as(f64, a) * @as(f64, a);
    }
    const rel_l2: f64 = if (den > 0.0) @sqrt(num / den) else @sqrt(num);
    if (!std.math.isFinite(rel_l2) or !(den > 0.0) or !(rel_l2 < 1e-4)) {
        try out.print("[FAIL] {s}_prefill_rel_l2: rel_l2={e:.3} den={e:.3}\n", .{ label, rel_l2, den });
        return error.VerificationFailed;
    }

    var dec_max_abs: f64 = 0.0;
    var dec_num: f64 = 0.0;
    var dec_den: f64 = 0.0;
    for (base.decode_logits, cand.decode_logits) |a, b| {
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
            try out.print("[FAIL] {s}_decode: non-finite logit observed\n", .{label});
            return error.VerificationFailed;
        }
        const da = @as(f64, a) - @as(f64, b);
        const ad = @abs(da);
        if (ad > dec_max_abs) dec_max_abs = ad;
        dec_num += da * da;
        dec_den += @as(f64, a) * @as(f64, a);
    }
    const dec_rel_l2: f64 = if (dec_den > 0.0) @sqrt(dec_num / dec_den) else @sqrt(dec_num);
    if (dec_max_abs > dec_max_abs_tol or dec_rel_l2 > dec_rel_l2_tol) {
        try out.print(
            "[FAIL] {s}_decode_parity: max_abs={e:.3} (tol {e:.3}) rel_l2={e:.3} (tol {e:.3})\n",
            .{ label, dec_max_abs, dec_max_abs_tol, dec_rel_l2, dec_rel_l2_tol },
        );
        return error.VerificationFailed;
    }

    return .{ .rel_l2 = rel_l2, .dec_max_abs = dec_max_abs, .dec_rel_l2 = dec_rel_l2 };
}

pub fn runTestMoeOffload(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_moe_offload_test");
    defer {
        inline for (.{ "config.json", "model.safetensors", "model.hix2pack", "experts.bin", "inkling2_experts.bin" }) |fname| {
            if (std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ tmp_dir, fname }, 0)) |p| {
                defer allocator.free(p);
                _ = linux.unlink(p.ptr);
            } else |_| {}
        }
        if (allocator.allocSentinel(u8, tmp_dir.len, 0)) |dz| {
            defer allocator.free(dz);
            @memcpy(dz, tmp_dir);
            _ = linux.rmdir(dz.ptr);
        } else |_| {}
        allocator.free(tmp_dir);
    }

    const pack_path = try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{tmp_dir});
    defer allocator.free(pack_path);
    const disk_path = try std.fmt.allocPrint(allocator, "{s}/experts.bin", .{tmp_dir});
    defer allocator.free(disk_path);

    // 4-layer synthetic Qwen4 HI2 v5.0 checkpoint with E=24 routed experts (top_k=8).
    try pack_qwen4_test.writeSyntheticQwen4V5Safetensors(allocator, tmp_dir, 128, 256, 24, 4);
    _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, out);

    const prompt = [_]u32{ 5, 19, 42, 7, 99, 13 };

    // 1. Baseline Pure VRAM
    var base = try runMoeScenario(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, &prompt, .{
        .max_seq_len = 64,
        .max_chunk = 8,
        .max_active_seqs = 1,
        .served_model_name = "qwen4-moe-base",
        .ple_storage = .ram,
        .enable_megakernel = false,
    }, false);
    defer base.deinit(allocator);

    // 2. 2-Tier Offload (10 VRAM slots/layer) + k_dma=1 Direct-Router Lookahead (GPU exact parity)
    var two_tier = try runMoeScenario(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, &prompt, .{
        .max_seq_len = 64,
        .max_chunk = 8,
        .max_active_seqs = 1,
        .served_model_name = "qwen4-moe-2tier",
        .ple_storage = .ram,
        .moe_offload_vram_slots_per_layer = 10,
        .moe_lookahead = true,
        .moe_cpu_cold = false,
    }, true);
    defer two_tier.deinit(allocator);

    const m2 = try verifyParity("moe_offload_2tier", &base, &two_tier, 0.0, 0.0, out);
    const s2 = two_tier.stats.?;
    if (s2.evictions_dirty_d2h != 0 or s2.misses_h2d == 0 or s2.evictions_clean == 0 or s2.bytes_h2d == 0 or two_tier.lookahead_prefetches == 0) {
        try out.print(
            "[FAIL] moe_offload_2tier_stats: dirty_d2h={d} misses_h2d={d} evict_clean={d} bytes_h2d={d} lookahead_prefetches={d}\n",
            .{ s2.evictions_dirty_d2h, s2.misses_h2d, s2.evictions_clean, s2.bytes_h2d, two_tier.lookahead_prefetches },
        );
        return error.VerificationFailed;
    }
    try out.print(
        "[PASS] moe_offload_2tier (prefill_rel_l2={e:.2}, dec_max_abs={d:.1}, hits={d}, misses_h2d={d}, lookahead_pref={d}, lookahead_hits={d}, evict_clean={d}, bytes_h2d={d})\n",
        .{ m2.rel_l2, m2.dec_max_abs, s2.hits_vram, s2.misses_h2d, two_tier.lookahead_prefetches, s2.lookahead_hits, s2.evictions_clean, s2.bytes_h2d },
    );

    // 2b. 2-Tier Hybrid CPU+GPU Offload (cold experts evaluated on AVX2/CPU, exact greedy token match)
    const env_cpu_cold = if (std.c.getenv("HIX2_MOE_CPU_COLD")) |raw|
        !std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")
    else
        true;
    if (env_cpu_cold) {
        var two_tier_hyb = try runMoeScenario(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, &prompt, .{
            .max_seq_len = 64,
            .max_chunk = 8,
            .max_active_seqs = 1,
            .served_model_name = "qwen4-moe-2tier-hybrid",
            .ple_storage = .ram,
            .moe_offload_vram_slots_per_layer = 10,
            .moe_lookahead = true,
            .moe_cpu_cold = true,
        }, true);
        defer two_tier_hyb.deinit(allocator);

        const m2h = try verifyParity("moe_offload_2tier_hybrid", &base, &two_tier_hyb, 1.0e-1, 2.5e-2, out);
        const s2h = two_tier_hyb.stats.?;
        if (s2h.evictions_dirty_d2h != 0 or s2h.cpu_cold_evals == 0 or s2h.evictions_clean == 0 or two_tier_hyb.lookahead_prefetches == 0) {
            try out.print(
                "[FAIL] moe_offload_2tier_hybrid_stats: dirty_d2h={d} cpu_cold_evals={d} evict_clean={d} lookahead_prefetches={d}\n",
                .{ s2h.evictions_dirty_d2h, s2h.cpu_cold_evals, s2h.evictions_clean, two_tier_hyb.lookahead_prefetches },
            );
            return error.VerificationFailed;
        }
        try out.print(
            "[PASS] moe_offload_2tier_hybrid (prefill_rel_l2={e:.2}, dec_rel_l2={e:.2}, dec_max_abs={e:.2}, hits={d}, cpu_cold={d}, misses_h2d={d}, lookahead_pref={d}, lookahead_hits={d}, rebal={d})\n",
            .{ m2h.rel_l2, m2h.dec_rel_l2, m2h.dec_max_abs, s2h.hits_vram, s2h.cpu_cold_evals, s2h.misses_h2d, two_tier_hyb.lookahead_prefetches, s2h.lookahead_hits, s2h.rebalances },
        );
    } else {
        try out.print("[SKIP] moe_offload_2tier_hybrid (disabled via HIX2_MOE_CPU_COLD=0)\n", .{});
    }

    // 3. 3-Tier Disk Offload (10 VRAM / 12 RAM slots/layer + disk spill)
    var three_tier = try runMoeScenario(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, &prompt, .{
        .max_seq_len = 64,
        .max_chunk = 8,
        .max_active_seqs = 1,
        .served_model_name = "qwen4-moe-3tier",
        .ple_storage = .ram,
        .moe_offload_vram_slots_per_layer = 10,
        .moe_offload_ram_slots_per_layer = 12,
        .moe_offload_disk_path = disk_path,
        .moe_lookahead = true,
        .moe_cpu_cold = false,
    }, true);
    defer three_tier.deinit(allocator);

    const m3 = try verifyParity("moe_offload_3tier", &base, &three_tier, 0.0, 0.0, out);
    const s3 = three_tier.stats.?;
    if (s3.evictions_dirty_d2h != 0 or s3.misses_h2d == 0 or s3.evictions_clean == 0 or s3.bytes_disk_read == 0 or three_tier.lookahead_prefetches == 0) {
        try out.print(
            "[FAIL] moe_offload_3tier_stats: dirty_d2h={d} misses_h2d={d} evict_clean={d} bytes_disk_read={d} lookahead_prefetches={d}\n",
            .{ s3.evictions_dirty_d2h, s3.misses_h2d, s3.evictions_clean, s3.bytes_disk_read, three_tier.lookahead_prefetches },
        );
        return error.VerificationFailed;
    }
    try out.print(
        "[PASS] moe_offload_3tier (prefill_rel_l2={e:.2}, dec_max_abs={d:.1}, hits={d}, misses_h2d={d}, lookahead_pref={d}, lookahead_hits={d}, evict_clean={d}, bytes_disk_read={d})\n",
        .{ m3.rel_l2, m3.dec_max_abs, s3.hits_vram, s3.misses_h2d, three_tier.lookahead_prefetches, s3.lookahead_hits, s3.evictions_clean, s3.bytes_disk_read },
    );

    try runTestInkling2MoeOffload(allocator, io, device, q, hsaco_dir, mem_kind, tmp_dir, out);
    try runTestQwen4FitqMoeOffload(allocator, io, device, q, sig, hsaco_dir, mem_kind, tmp_dir, out);
}

fn collectInkling2Tokens(
    allocator: std.mem.Allocator,
    eng: *inkling2_engine.ContinuousBatchEngine,
    prompt: []const u32,
    max_tokens: u32,
) ![]u32 {
    var toks = std.ArrayList(u32).empty;
    errdefer toks.deinit(allocator);
    const rid = try eng.enqueue(prompt, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    while (try eng.step()) {
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            if (d.req_id == rid) try toks.append(allocator, d.token_id);
        }
    }
    return toks.toOwnedSlice(allocator);
}

fn runTestInkling2MoeOffload(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    tmp_dir: []const u8,
    out: anytype,
) !void {
    const p3_k = try inkling2_prefill.loadPhase3KernelsForDev(allocator, io, device, hsaco_dir, 0, false);
    const bk = try inkling2_batched.loadBatchedDecodeKernelsForDev(allocator, io, device, hsaco_dir, 0, p3_k);
    const ink_disk_path = try std.fmt.allocPrint(allocator, "{s}/inkling2_experts.bin", .{tmp_dir});
    defer allocator.free(ink_disk_path);

    const prompt = [_]u32{ 5, 19, 42, 7, 99, 13, 21, 8, 64, 31, 17, 11 };
    const gen_len: u32 = 6;

    // 1. Baseline non-megakernel Inkling2 engine
    var base_cold_toks: []u32 = &.{};
    const base_toks: []u32 = blk: {
        var base_eng = try inkling2_engine.ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, .{
            .enable_megakernel = false,
            .prefill_chunk = 64,
            .blocks_per_visit = 32,
            .max_seq_len = 256,
            .max_active_seqs = 2,
            .max_snapshots = 0,
        }, p3_k, bk, null);
        defer base_eng.deinit();
        base_cold_toks = try collectInkling2Tokens(allocator, &base_eng, prompt[0..1], 2);
        break :blk try collectInkling2Tokens(allocator, &base_eng, &prompt, gen_len);
    };
    defer allocator.free(base_cold_toks);
    defer allocator.free(base_toks);

    // 2. 3-tier MoE offload (256 MiB VRAM -> ~8 slots/layer, 700 MiB RAM -> partial layer cache, Disk backing) + lookahead
    var off_eng = try inkling2_engine.ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, .{
        .enable_megakernel = true,
        .prefill_chunk = 64,
        .blocks_per_visit = 32,
        .max_seq_len = 256,
        .max_active_seqs = 2,
        .max_snapshots = 0,
        .moe_offload_vram_mb = 256,
        .moe_offload_ram_mb = 700,
        .moe_offload_disk_path = ink_disk_path,
        .moe_lookahead = true,
    }, p3_k, bk, null);
    defer off_eng.deinit();

    if (off_eng.enable_megakernel or off_eng.m.expert_pager == null) {
        try out.print("[FAIL] inkling2_moe_offload_setup: megakernel={} pager={}\n", .{
            off_eng.enable_megakernel,
            off_eng.m.expert_pager != null,
        });
        return error.VerificationFailed;
    }

    const kv_free_start = off_eng.m.pager.freeBlocksRemaining(5);
    // Exercise cold M=1 lookahead H2D prefetching on empty VRAM pools first, then the 12-token prompt.
    const off_cold_toks = try collectInkling2Tokens(allocator, &off_eng, prompt[0..1], 2);
    defer allocator.free(off_cold_toks);
    const off_toks = try collectInkling2Tokens(allocator, &off_eng, &prompt, gen_len);
    defer allocator.free(off_toks);

    off_eng.clearRadixCache();
    const kv_free_end = off_eng.m.pager.freeBlocksRemaining(5);
    if (kv_free_end != kv_free_start) {
        try out.print("[FAIL] inkling2_moe_offload_kv_leak: start={d} end={d}\n", .{ kv_free_start, kv_free_end });
        return error.VerificationFailed;
    }

    if (!std.mem.eql(u32, off_cold_toks, base_cold_toks) or !std.mem.eql(u32, off_toks, base_toks)) {
        try out.print("[FAIL] inkling2_moe_offload_parity: cold={any}/{any} got={any} expected={any}\n", .{
            off_cold_toks, base_cold_toks, off_toks, base_toks,
        });
        return error.VerificationFailed;
    }

    const ep = &off_eng.m.expert_pager.?;
    // Force SLRU eviction + disk reload across remaining layer-0 experts, then re-verify clean unpinning.
    const half_other = [_]u32{ 8, 9, 10, 11, 12, 13, 14, 15 };
    const half_first = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    try ep.prepareLayerExperts(0, &half_other, q);
    try ep.prepareLayerExperts(0, &half_first, q);
    ep.unpinAllLayers();

    const st = ep.snapshotStats();
    if (st.evictions_dirty_d2h != 0 or st.misses_h2d == 0 or st.bytes_disk_read == 0 or st.evictions_clean == 0 or st.lookahead_prefetches == 0) {
        try out.print(
            "[FAIL] inkling2_moe_offload_stats: dirty_d2h={d} misses_h2d={d} disk_read={d} evict_clean={d} lookahead_pref={d}\n",
            .{ st.evictions_dirty_d2h, st.misses_h2d, st.bytes_disk_read, st.evictions_clean, st.lookahead_prefetches },
        );
        return error.VerificationFailed;
    }

    try out.print(
        "[PASS] inkling2_moe_offload_3tier (tokens={d}/{d} parity=exact, hits={d}, misses_h2d={d}, lookahead_pref={d}, lookahead_hits={d}, evict_clean={d}, bytes_disk_read={d}, kv_leaks=0)\n",
        .{ off_toks.len, base_toks.len, st.hits_vram, st.misses_h2d, st.lookahead_prefetches, st.lookahead_hits, st.evictions_clean, st.bytes_disk_read },
    );
}

fn runTestQwen4FitqMoeOffload(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    tmp_dir: []const u8,
    out: anytype,
) !void {
    const fitq_dir = try std.fmt.allocPrint(allocator, "{s}/fitq_chk", .{tmp_dir});
    defer allocator.free(fitq_dir);
    try std.Io.Dir.createDirAbsolute(io, fitq_dir, .default_dir);
    defer {
        inline for (.{ "config.json", "model.fitq", "fitq_experts.bin" }) |fname| {
            if (std.fmt.allocPrint(allocator, "{s}/{s}", .{ fitq_dir, fname })) |p| {
                defer allocator.free(p);
                std.Io.Dir.deleteFileAbsolute(io, p) catch {};
            } else |_| {}
        }
        std.Io.Dir.deleteDirAbsolute(io, fitq_dir) catch {};
    }

    try fitq_loader.writeSyntheticQwen4FitqTestDir(allocator, io, fitq_dir, 128, 256, 24, 4);
    const fitq_path = try std.fmt.allocPrint(allocator, "{s}/model.fitq", .{fitq_dir});
    defer allocator.free(fitq_path);
    const fitq_disk_path = try std.fmt.allocPrint(allocator, "{s}/fitq_experts.bin", .{fitq_dir});
    defer allocator.free(fitq_disk_path);

    // >8 prompt tokens exercises chunk prefill + strict_zero_eager split-graph decode.
    const prompt = [_]u32{ 5, 19, 42, 7, 99, 13, 27, 61, 83, 11 };

    var base = try runMoeScenario(allocator, io, device, q, sig, hsaco_dir, mem_kind, fitq_path, &prompt, .{
        .max_seq_len = 64,
        .max_chunk = 16,
        .max_active_seqs = 1,
        .served_model_name = "qwen4-fitq-base",
        .ple_storage = .ram,
        .enable_megakernel = false,
        .enforce_zero_eager_decode = true,
    }, false);
    defer base.deinit(allocator);

    var two_tier = try runMoeScenario(allocator, io, device, q, sig, hsaco_dir, mem_kind, fitq_path, &prompt, .{
        .max_seq_len = 64,
        .max_chunk = 16,
        .max_active_seqs = 1,
        .served_model_name = "qwen4-fitq-2tier",
        .ple_storage = .ram,
        .moe_offload_vram_slots_per_layer = 10,
        .moe_lookahead = true,
        .moe_cpu_cold = false,
        .enforce_zero_eager_decode = true,
    }, true);
    defer two_tier.deinit(allocator);

    const m2 = try verifyParity("fitq_moe_offload_2tier", &base, &two_tier, 0.0, 0.0, out);
    const s2 = two_tier.stats.?;
    const non_inc = util.env.isMoeNonInclusiveEnabled();
    if (s2.evictions_dirty_d2h != 0 or s2.misses_h2d == 0 or s2.evictions_clean == 0 or (non_inc and s2.evictions_demote_d2h == 0) or s2.bytes_h2d == 0 or two_tier.lookahead_prefetches == 0 or two_tier.graph_hits == 0) {
        try out.print(
            "[FAIL] fitq_moe_offload_2tier_stats: dirty_d2h={d} misses_h2d={d} evict_clean={d} demote_d2h={d} bytes_h2d={d} lookahead_pref={d} graph_hits={d}\n",
            .{ s2.evictions_dirty_d2h, s2.misses_h2d, s2.evictions_clean, s2.evictions_demote_d2h, s2.bytes_h2d, two_tier.lookahead_prefetches, two_tier.graph_hits },
        );
        return error.VerificationFailed;
    }
    try out.print(
        "[PASS] fitq_moe_offload_2tier (prefill_rel_l2={e:.2}, dec_max_abs={d:.1}, hits={d}, misses_h2d={d}, lookahead_pref={d}, lookahead_hits={d}, evict_clean={d}, demote_d2h={d}, bytes_h2d={d}, graph_hits={d})\n",
        .{ m2.rel_l2, m2.dec_max_abs, s2.hits_vram, s2.misses_h2d, two_tier.lookahead_prefetches, s2.lookahead_hits, s2.evictions_clean, s2.evictions_demote_d2h, s2.bytes_h2d, two_tier.graph_hits },
    );

    var three_tier = try runMoeScenario(allocator, io, device, q, sig, hsaco_dir, mem_kind, fitq_path, &prompt, .{
        .max_seq_len = 64,
        .max_chunk = 16,
        .max_active_seqs = 1,
        .served_model_name = "qwen4-fitq-3tier",
        .ple_storage = .ram,
        .moe_offload_vram_slots_per_layer = 10,
        .moe_offload_ram_slots_per_layer = 6,
        .moe_offload_disk_path = fitq_disk_path,
        .moe_lookahead = true,
        .moe_cpu_cold = false,
        .enforce_zero_eager_decode = true,
    }, true);
    defer three_tier.deinit(allocator);

    const m3 = try verifyParity("fitq_moe_offload_3tier", &base, &three_tier, 0.0, 0.0, out);
    const s3 = three_tier.stats.?;
    if (s3.evictions_dirty_d2h != 0 or s3.misses_h2d == 0 or s3.evictions_clean == 0 or s3.bytes_disk_read == 0 or three_tier.lookahead_prefetches == 0 or three_tier.graph_hits == 0) {
        try out.print(
            "[FAIL] fitq_moe_offload_3tier_stats: dirty_d2h={d} misses_h2d={d} evict_clean={d} demote_d2h={d} bytes_disk_read={d} lookahead_pref={d} graph_hits={d}\n",
            .{ s3.evictions_dirty_d2h, s3.misses_h2d, s3.evictions_clean, s3.evictions_demote_d2h, s3.bytes_disk_read, three_tier.lookahead_prefetches, three_tier.graph_hits },
        );
        return error.VerificationFailed;
    }
    try out.print(
        "[PASS] fitq_moe_offload_3tier (prefill_rel_l2={e:.2}, dec_max_abs={d:.1}, hits={d}, misses_h2d={d}, lookahead_pref={d}, lookahead_hits={d}, evict_clean={d}, demote_d2h={d}, bytes_disk_read={d}, graph_hits={d})\n",
        .{ m3.rel_l2, m3.dec_max_abs, s3.hits_vram, s3.misses_h2d, three_tier.lookahead_prefetches, s3.lookahead_hits, s3.evictions_clean, s3.evictions_demote_d2h, s3.bytes_disk_read, three_tier.graph_hits },
    );
}

// ---------------------------------------------------------------------------
// Portable Host Unit Tests (macOS + Linux, zero GPU required)
// ---------------------------------------------------------------------------
test "TransportAdmissionPolicy enforces KFD reserve, bandwidth clamp, burst cap, eviction safety, and channels" {
    const MiB: u64 = 1024 * 1024;
    const GiB: u64 = 1024 * MiB;

    // Invalid configurations fail closed.
    try std.testing.expectError(error.InvalidAdmissionConfig, nvme_pager.TransportAdmissionPolicy.init(.{
        .vram_budget_bytes = 0,
        .kfd_reserve_bytes = 0,
        .in_flight_budget_bytes = 16 * MiB,
        .bw_budget_bytes_per_window = 16 * MiB,
    }));
    try std.testing.expectError(error.InvalidAdmissionConfig, nvme_pager.TransportAdmissionPolicy.init(.{
        .vram_budget_bytes = 16 * GiB,
        .kfd_reserve_bytes = 16 * GiB,
        .in_flight_budget_bytes = 16 * MiB,
        .bw_budget_bytes_per_window = 16 * MiB,
    }));
    try std.testing.expectError(error.InvalidAdmissionConfig, nvme_pager.TransportAdmissionPolicy.init(.{
        .vram_budget_bytes = 16 * GiB,
        .kfd_reserve_bytes = 1 * GiB,
        .in_flight_budget_bytes = 16 * MiB,
        .bw_budget_bytes_per_window = 16 * MiB,
        .max_burst_ops = 0,
    }));

    var pol = try nvme_pager.TransportAdmissionPolicy.init(.{
        .vram_budget_bytes = 32 * GiB,
        .kfd_reserve_bytes = 1 * GiB,
        .in_flight_budget_bytes = 12 * MiB,
        .bw_budget_bytes_per_window = 10 * MiB,
        .min_expert_floor_bytes = 4 * MiB,
        .max_burst_ops = 2,
        .p2p_transport = .pinned_ram_bounce,
        .sdma1_available = true,
    });
    try std.testing.expectEqual(31 * GiB, pol.usableVramBytes());
    try std.testing.expect(pol.invariantHolds());

    // Zero or >usable requests fail closed.
    try std.testing.expectEqual(nvme_pager.AdmissionReason.invalid_request, pol.requestAdmission(0, false, false, 0, 0, false).reason);
    try std.testing.expectEqual(nvme_pager.AdmissionReason.invalid_request, pol.requestAdmission(32 * GiB, false, false, 0, 0, false).reason);
    try std.testing.expectEqual(nvme_pager.AdmissionReason.invalid_request, pol.requestAdmission(4 * MiB, false, true, 2 * MiB, 4 * MiB, false).reason);

    // KFD safety reserve blocks promotion that would dip into last 1 GiB.
    const rsv = pol.requestAdmission(4 * MiB, false, false, 31 * GiB - 1 * MiB, 0, false);
    try std.testing.expect(!rsv.admitted);
    try std.testing.expectEqual(nvme_pager.AdmissionReason.vram_reserve_guard, rsv.reason);

    // Eviction safety: pinned victim, dropping below floor, or smaller victim than replacement.
    try std.testing.expectEqual(
        nvme_pager.AdmissionReason.eviction_blocked_pinned,
        pol.requestAdmission(4 * MiB, false, true, 16 * MiB, 4 * MiB, true).reason,
    );
    try std.testing.expectEqual(
        nvme_pager.AdmissionReason.eviction_blocked_floor,
        pol.requestAdmission(4 * MiB, false, true, 6 * MiB, 4 * MiB, false).reason,
    );
    const small_victim = pol.requestAdmission(4 * MiB, false, true, 31 * GiB, 2 * MiB, false);
    try std.testing.expect(!small_victim.admitted);
    try std.testing.expectEqual(nvme_pager.AdmissionReason.vram_reserve_guard, small_victim.reason);

    // Equal or larger victim fits within usable budget after replacement.
    const fit_evict = pol.requestAdmission(4 * MiB, false, true, 31 * GiB, 4 * MiB, false);
    try std.testing.expect(fit_evict.admitted);
    try pol.completeAdmission(4 * MiB);
    pol.beginWindow();

    // >=4 MiB admits on SDMA1; <4 MiB routes to cpu_tail_fallback.
    const d1 = pol.requestAdmission(4 * MiB, false, false, 16 * MiB, 0, false);
    try std.testing.expect(d1.admitted);
    try std.testing.expectEqual(nvme_pager.AdmissionChannel.sdma1_h2d, d1.channel);
    const d2 = pol.requestAdmission(2 * MiB, true, false, 20 * MiB, 0, false);
    try std.testing.expect(d2.admitted);
    try std.testing.expectEqual(nvme_pager.AdmissionChannel.cpu_tail_fallback, d2.channel);
    try std.testing.expectEqual(nvme_pager.AdmissionReason.sub_threshold_sdma_fallback, d2.reason);

    // 3rd op in same window hits burst limit (max_burst_ops=2).
    const d_burst = pol.requestAdmission(2 * MiB, false, false, 22 * MiB, 0, false);
    try std.testing.expect(!d_burst.admitted);
    try std.testing.expectEqual(nvme_pager.AdmissionReason.burst_limit, d_burst.reason);

    // New window resets burst counter, leaving in-flight=6 MiB -> 8 MiB hits in_flight_cap (12 MiB).
    pol.beginWindow();
    const d_flight = pol.requestAdmission(8 * MiB, false, false, 22 * MiB, 0, false);
    try std.testing.expect(!d_flight.admitted);
    try std.testing.expectEqual(nvme_pager.AdmissionReason.in_flight_cap, d_flight.reason);

    // Release 6 MiB, verify underflow fails closed, then hit bandwidth clamp (10 MiB window).
    try pol.completeAdmission(6 * MiB);
    try std.testing.expectError(error.InvalidReleaseAmount, pol.completeAdmission(1));
    const d_ok = pol.requestAdmission(6 * MiB, false, false, 22 * MiB, 0, false);
    try std.testing.expect(d_ok.admitted);
    const d_bw = pol.requestAdmission(5 * MiB, false, false, 28 * MiB, 0, false);
    try std.testing.expect(!d_bw.admitted);
    try std.testing.expectEqual(nvme_pager.AdmissionReason.bandwidth_clamped, d_bw.reason);
    try std.testing.expectEqual(@as(u64, 4 * MiB), pol.effectiveTransferCapBytes());
    try pol.completeAdmission(6 * MiB);
    try std.testing.expect(pol.invariantHolds());
}

test "TransportAdmissionPolicy selects p2pdma_direct and dmabuf_bar1 channels accurately" {
    const MiB: u64 = 1024 * 1024;
    var p2p_pol = try nvme_pager.TransportAdmissionPolicy.init(.{
        .vram_budget_bytes = 256 * MiB,
        .kfd_reserve_bytes = 16 * MiB,
        .in_flight_budget_bytes = 64 * MiB,
        .bw_budget_bytes_per_window = 64 * MiB,
        .p2p_transport = .p2pdma_direct,
    });
    const r_p2p = p2p_pol.requestAdmission(4096, true, false, 0, 0, false);
    try std.testing.expect(r_p2p.admitted);
    try std.testing.expectEqual(nvme_pager.AdmissionChannel.p2pdma_direct, r_p2p.channel);
    try p2p_pol.completeAdmission(4096);

    var bar_pol = try nvme_pager.TransportAdmissionPolicy.init(.{
        .vram_budget_bytes = 256 * MiB,
        .kfd_reserve_bytes = 16 * MiB,
        .in_flight_budget_bytes = 64 * MiB,
        .bw_budget_bytes_per_window = 64 * MiB,
        .p2p_transport = .dmabuf_bar1_bounce,
    });
    const r_bar = bar_pol.requestAdmission(4096, true, false, 0, 0, false);
    try std.testing.expect(r_bar.admitted);
    try std.testing.expectEqual(nvme_pager.AdmissionChannel.dmabuf_bar1, r_bar.channel);
    try bar_pol.completeAdmission(4096);
}

test "SSD cold-expert end-to-end simulated slab read -> bounce -> admission -> promote -> evict lifecycle" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    const n_layers: usize = 2;
    const n_experts: usize = 4;
    const payload_len: usize = 5123; // intentionally unpadded -> rounds to 8192 B
    const slot_stride: usize = ssd_expert_store.alignSlabSize(payload_len);
    try std.testing.expectEqual(@as(usize, 8192), slot_stride);

    // 1. Write 4 KiB-aligned CRC32C slab container.
    var writer_store = try ssd_expert_store.SsdExpertStore.create(allocator, .{
        .dir = dir,
        .filename = "e2e_lifecycle.slab",
        .num_layers = n_layers,
        .num_experts = n_experts,
        .slot_stride_bytes = payload_len,
        .unlink_on_deinit = false,
        .probe_p2pdma = false,
    });
    const slab_path = try allocator.dupe(u8, writer_store.filePath());
    defer allocator.free(slab_path);
    const slab_z = try allocator.dupeSentinel(u8, slab_path, 0);
    defer allocator.free(slab_z);
    defer util.common.unlinkZ(slab_z.ptr);

    const payload = try allocator.alloc(u8, payload_len);
    defer allocator.free(payload);
    for (0..n_layers) |l| {
        for (0..n_experts) |e| {
            for (payload, 0..) |*b, i| b.* = @truncate((l * 97 + e * 31 + i * 5) ^ 0x5A);
            _ = try writer_store.writeExpert(l, e, payload);
        }
    }
    try writer_store.flushHeaderAndIndex();
    writer_store.deinit();

    // 2. Reopen read-only (validates magic, version, flags, header/index CRC, entry geometry, EOF).
    var store = try ssd_expert_store.SsdExpertStore.openExistingReadOnly(allocator, slab_path, false);
    defer store.deinit();

    var hits = try nvme_pager.ColdHitTable.init(allocator, n_layers, n_experts, 2);
    defer hits.deinit();
    var pf_q = try nvme_pager.HysteresisPrefetchQueue.init(4, 2, 0);
    var stage = try nvme_pager.BounceStageMachine.init(allocator, 2, slot_stride);
    defer stage.deinit();
    const bounce_bufs: [2][]align(ssd_expert_store.DISK_ALIGN) u8 = .{
        try ssd_expert_store.allocAlignedSlab(allocator, slot_stride),
        try ssd_expert_store.allocAlignedSlab(allocator, slot_stride),
    };
    defer {
        allocator.free(bounce_bufs[0]);
        allocator.free(bounce_bufs[1]);
    }
    var policy = try nvme_pager.TransportAdmissionPolicy.init(.{
        .vram_budget_bytes = 64 * 1024,
        .kfd_reserve_bytes = 16 * 1024,
        .in_flight_budget_bytes = slot_stride * 2,
        .bw_budget_bytes_per_window = slot_stride, // allows 1 promotion per window -> forces defer+retry
        .min_expert_floor_bytes = slot_stride,
        .max_burst_ops = 4,
        .p2p_transport = .p2pdma_direct,
    });

    const k0 = nvme_pager.ExpertKey{ .layer_idx = 0, .expert_idx = 1 };
    const k1 = nvme_pager.ExpertKey{ .layer_idx = 1, .expert_idx = 2 };
    const off0 = try store.slotOffset(k0.layer_idx, k0.expert_idx);
    const off1 = try store.slotOffset(k1.layer_idx, k1.expert_idx);

    // 3. Hysteresis gates 1-hit scans and admits on 2nd miss.
    try std.testing.expectEqual(nvme_pager.EnqueueStatus.below_threshold, try pf_q.submitCandidate(&hits, k0, off0, false, false));
    try std.testing.expectEqual(nvme_pager.EnqueueStatus.enqueued, try pf_q.submitCandidate(&hits, k0, off0, false, false));
    try std.testing.expectEqual(nvme_pager.EnqueueStatus.below_threshold, try pf_q.submitCandidate(&hits, k1, off1, false, false));
    try std.testing.expectEqual(nvme_pager.EnqueueStatus.enqueued, try pf_q.submitCandidate(&hits, k1, off1, false, false));

    // 4. Drain both admitted items, read aligned CRC-verified slabs into bounce slots, stage to RAM.
    var drained: [4]nvme_pager.PrefetchItem = undefined;
    try std.testing.expectEqual(@as(usize, 2), pf_q.drainReady(&drained));

    const r0 = try stage.reserve(drained[0].key, drained[0].offset, slot_stride);
    const r1 = try stage.reserve(drained[1].key, drained[1].offset, slot_stride);
    try stage.beginRead(r0.slot_idx, r0.generation);
    try stage.beginRead(r1.slot_idx, r1.generation);

    const reqs = [_]ssd_expert_store.ReadReq{
        .{ .layer_idx = k0.layer_idx, .expert_idx = k0.expert_idx, .dst = bounce_bufs[r0.slot_idx], .verify_crc = true },
        .{ .layer_idx = k1.layer_idx, .expert_idx = k1.expert_idx, .dst = bounce_bufs[r1.slot_idx], .verify_crc = true },
    };
    var batch = try store.submitReadBatch(&reqs);
    try store.waitReadBatch(&batch);
    try stage.completeRead(r0.slot_idx, r0.generation, true);
    try stage.completeRead(r1.slot_idx, r1.generation, true);

    // Verify exact bytes staged for k0.
    for (0..payload_len) |i| {
        const want: u8 = @truncate((@as(usize, k0.layer_idx) * 97 + @as(usize, k0.expert_idx) * 31 + i * 5) ^ 0x5A);
        try std.testing.expectEqual(want, bounce_bufs[r0.slot_idx][i]);
    }

    // 5. Promote k0 (admitted via p2pdma_direct); k1 hits bw clamp -> cleanly deferred and retried in next window.
    try stage.beginPromote(r0.slot_idx, r0.generation);
    const adm0 = policy.requestAdmission(slot_stride, false, false, 0, 0, false);
    try std.testing.expect(adm0.admitted);
    try std.testing.expectEqual(nvme_pager.AdmissionChannel.p2pdma_direct, adm0.channel);
    try stage.completePromote(r0.slot_idx, r0.generation);

    try stage.beginPromote(r1.slot_idx, r1.generation);
    const adm1_clamped = policy.requestAdmission(slot_stride, false, false, slot_stride, 0, false);
    try std.testing.expect(!adm1_clamped.admitted);
    try std.testing.expectEqual(nvme_pager.AdmissionReason.bandwidth_clamped, adm1_clamped.reason);
    try stage.deferPromote(r1.slot_idx, r1.generation);
    try std.testing.expectEqual(nvme_pager.BounceSlotState.staged_ram, try stage.stateOf(r1.slot_idx));

    try policy.completeAdmission(adm0.bytes_reserved);
    policy.beginWindow();
    try stage.beginPromote(r1.slot_idx, r1.generation);
    const adm1_ok = policy.requestAdmission(slot_stride, false, false, slot_stride, 0, false);
    try std.testing.expect(adm1_ok.admitted);
    try stage.completePromote(r1.slot_idx, r1.generation);
    try policy.completeAdmission(adm1_ok.bytes_reserved);

    // 6. Pinned eviction blocked; unpin enables clean eviction to .free.
    try std.testing.expectError(error.SlotStillPinned, stage.beginEvict(r0.slot_idx, r0.generation));
    try stage.unpin(r0.slot_idx, r0.generation);
    try stage.unpin(r1.slot_idx, r1.generation);
    try stage.beginEvict(r0.slot_idx, r0.generation);
    try stage.finishEvict(r0.slot_idx, r0.generation);
    try stage.beginEvict(r1.slot_idx, r1.generation);
    try stage.finishEvict(r1.slot_idx, r1.generation);

    // 7. Corrupt slab byte on disk -> read fails CRC -> slot transitions .reading -> .failed -> .free cleanly.
    const rw_fd = try util.common.openFd(slab_z.ptr, .rdwr_creat, 0o600);
    defer util.common.closeFd(rw_fd);
    const bad_sec = try ssd_expert_store.allocAlignedSlab(allocator, ssd_expert_store.DISK_ALIGN);
    defer allocator.free(bad_sec);
    try util.common.preadExactFd(rw_fd, bad_sec, off0);
    bad_sec[9] ^= 0xFF;
    try util.common.pwriteExactFd(rw_fd, bad_sec, off0);

    const rf = try stage.reserve(k0, off0, slot_stride);
    try stage.beginRead(rf.slot_idx, rf.generation);
    const read_res = store.readExpertVerified(k0.layer_idx, k0.expert_idx, bounce_bufs[rf.slot_idx]);
    try std.testing.expectError(error.SlabCrcMismatch, read_res);
    try stage.failRead(rf.slot_idx, rf.generation, error.SlabCrcMismatch);
    try stage.unpin(rf.slot_idx, rf.generation);
    try stage.reclaimFailed(rf.slot_idx, rf.generation);

    try std.testing.expectEqual(@as(usize, 2), stage.freeCount());
    try std.testing.expectEqual(@as(u64, 0), policy.in_flight_bytes);
    try std.testing.expect(policy.invariantHolds());
    try std.testing.expectEqual(@as(u64, 1), stage.stats.promotions_deferred);
    try std.testing.expectEqual(@as(u64, 1), stage.stats.failures_recovered);
    try std.testing.expectEqual(@as(u64, 2), stage.stats.evictions_completed);
    try std.testing.expectEqual(@as(u64, 2), policy.stats.p2pdma_admitted);
}
