//! Shared host-side speculative decoding driver primitives reused across
//! model speculators (Qwen4 MTP/DFlash2/SoloSpec, Muse-Glimmer DFlash2/SoloSpec,
//! DeepSeek-V4.1 MTP). Zero HAL or model-type dependencies; all runtime hooks
//! use compile-time structural typing to keep dispatch zero-overhead.

const std = @import("std");
const builtin = @import("builtin");
const spec = @import("spec.zig");

pub inline fn acquireHostFence() void {
    if (comptime builtin.cpu.arch == .x86_64) {
        asm volatile ("lfence" ::: .{ .memory = true });
    } else if (comptime builtin.cpu.arch == .aarch64) {
        asm volatile ("dmb ishld" ::: .{ .memory = true });
    }
}

pub inline fn releaseHostFence() void {
    if (comptime builtin.cpu.arch == .x86_64) {
        asm volatile ("sfence" ::: .{ .memory = true });
    } else if (comptime builtin.cpu.arch == .aarch64) {
        asm volatile ("dmb ishst" ::: .{ .memory = true });
    }
}

pub fn ensureHostF32Buf(allocator: std.mem.Allocator, buf: *[]f32, need: usize) !void {
    if (buf.len >= need) return;
    if (buf.len > 0) allocator.free(buf.*);
    buf.* = &.{};
    buf.* = try allocator.alloc(f32, need);
}

pub fn freeHostF32Buf(allocator: std.mem.Allocator, buf: *[]f32) void {
    if (buf.len > 0) {
        allocator.free(buf.*);
        buf.* = &.{};
    }
}

/// Computes the cooldown probe interval with optional exponential backoff capped
/// at `max(base_interval, max_probe_interval)`.
pub fn effectiveProbeInterval(
    base_interval: u32,
    backoff_shift: u5,
    backoff_max: u5,
    max_probe_interval: u32,
) u32 {
    if (base_interval == 0) return 0;
    if (backoff_max == 0 or backoff_shift == 0) return base_interval;
    const shifted: u64 = @as(u64, base_interval) << backoff_shift;
    return @intCast(@min(shifted, @as(u64, @max(base_interval, max_probe_interval))));
}

/// Updates an acceptance EMA and clears depth-0 bypass / backoff once it recovers
/// to at least `min_ema`.
pub fn observeEmaWithBypass(
    ema: *f64,
    verify_steps: *u32,
    cooldown_steps: *u32,
    depth0_bypass: *bool,
    backoff_shift: *u5,
    step_rate: f64,
    decay: f64,
    min_ema: f64,
) void {
    const was_disabled = ema.* < min_ema;
    ema.* = decay * ema.* + (1.0 - decay) * step_rate;
    if (was_disabled and step_rate >= min_ema) {
        ema.* = @max(ema.*, min_ema);
    }
    verify_steps.* +|= 1;
    cooldown_steps.* = 0;
    if (ema.* >= min_ema) {
        depth0_bypass.* = false;
        backoff_shift.* = 0;
    }
}

pub fn crossedSnapshotBoundary(interval: usize, pos_before: usize, pos_after: usize) bool {
    return interval > 0 and (pos_after / interval) > (pos_before / interval);
}

pub fn maybeCaptureRadixSnapshot(
    engine: anytype,
    sl: anytype,
    pos_before: usize,
    pos_after: usize,
) !void {
    if (crossedSnapshotBoundary(engine.cfg.decode_snapshot_interval, pos_before, pos_after)) {
        try engine.captureRadixPrefix(sl);
    }
}

/// Greedy prefix verification against target predictions `ver_preds[0..draft_tokens.len + 1]`.
pub fn verifyGreedyPreds(draft_tokens: []const u32, ver_preds: []const u32) spec.VerifyResult {
    const k = draft_tokens.len;
    std.debug.assert(ver_preds.len > k);
    var acc: usize = 0;
    while (acc < k) : (acc += 1) {
        if (ver_preds[acc] != draft_tokens[acc]) break;
    }
    return .{
        .n_accepted = acc,
        .bonus_or_fix_tok = ver_preds[acc],
    };
}

/// Reads `dst.len` verify predictions from rank 0's host-mapped buffer (with acquire fence)
/// or falls back to device `arena.copyOut`.
pub fn readVerifyPreds(device: anytype, rank0: anytype, dst: []u32) !void {
    if (rank0.verify_preds_host.host_ptr) |hp| {
        acquireHostFence();
        const p_ptr: [*]const u32 = @ptrCast(@alignCast(hp));
        @memcpy(dst, p_ptr[0..dst.len]);
    } else {
        try rank0.arena.copyOut(device, std.mem.sliceAsBytes(dst), .{
            .va = rank0.verify_preds.va,
            .offset = rank0.verify_preds.offset,
            .size = dst.len * 4,
        });
    }
}

/// Gathers `m_rows` rows of vocab-sharded logits from `ranks[0..tp_world].<field_name>`
/// into contiguous full-vocab `dst_full[0 .. m_rows * vocab_size]`.
pub fn copyShardedLogitsToHost(
    allocator: std.mem.Allocator,
    device: anytype,
    engine: anytype,
    ranks: anytype,
    comptime field_name: []const u8,
    dst_full: []f32,
    m_rows: usize,
) !void {
    const w: usize = @intCast(engine.tp_world);
    const vocab_size: usize = @intCast(engine.w.mc.vocab_size);
    std.debug.assert(dst_full.len >= m_rows * vocab_size);

    if (w == 1) {
        const v_loc: usize = engine.w.sh.vocab_local;
        const rr0 = &ranks[0];
        const src = @field(rr0.*, field_name);
        try rr0.arena.copyOut(device, std.mem.sliceAsBytes(dst_full[0 .. m_rows * v_loc]), .{
            .va = src.va,
            .offset = src.offset,
            .size = m_rows * v_loc * 4,
        });
        return;
    }

    var max_v_loc: usize = 0;
    for (0..w) |r| max_v_loc = @max(max_v_loc, engine.rankAt(r).w.sh.vocab_local);
    const stage = try allocator.alloc(f32, m_rows * max_v_loc);
    defer allocator.free(stage);

    for (0..w) |r| {
        const rk = engine.rankAt(r);
        const rr = &ranks[r];
        const v_start: usize = rk.w.sh.vocab_start;
        const v_loc: usize = rk.w.sh.vocab_local;
        const src = @field(rr.*, field_name);
        try rr.arena.copyOut(device, std.mem.sliceAsBytes(stage[0 .. m_rows * v_loc]), .{
            .va = src.va,
            .offset = src.offset,
            .size = m_rows * v_loc * 4,
        });
        for (0..m_rows) |row| {
            @memcpy(
                dst_full[row * vocab_size + v_start ..][0..v_loc],
                stage[row * v_loc ..][0..v_loc],
            );
        }
    }
}

/// Updates engine speculation counters and optionally notifies `engine.prof`.
pub fn recordSpecStep(
    engine: anytype,
    prof_req_id: ?u64,
    k_draft: usize,
    n_accepted: usize,
) void {
    engine.total_spec_steps += 1;
    engine.total_spec_proposed += k_draft;
    engine.total_spec_accepted += n_accepted;
    if (prof_req_id) |rid| {
        if (engine.prof) |p| p.onSpecStep(rid, k_draft, n_accepted);
    }
}

/// Materializes `out[0 .. n_accepted + 1]` as `[accepted drafts..., bonus_or_fix_tok]`
/// and returns the emitted token count (`n_accepted + 1`).
pub fn copyEmittedTokens(
    draft_tokens: []const u32,
    n_accepted: usize,
    bonus_or_fix_tok: u32,
    out: []u32,
) usize {
    if (n_accepted > 0) @memcpy(out[0..n_accepted], draft_tokens[0..n_accepted]);
    out[n_accepted] = bonus_or_fix_tok;
    return n_accepted + 1;
}

/// Materializes `emit_buf[0 .. n_accepted + 1]` and records each committed token on `sl`.
/// Returns true if `sl` still belongs to `saved_req_id` after recording all tokens.
pub fn emitAndRecordTokens(
    engine: anytype,
    sl: anytype,
    saved_req_id: u64,
    draft_tokens: []const u32,
    n_accepted: usize,
    bonus_or_fix_tok: u32,
    emit_buf: []u32,
) !bool {
    const emit_n = copyEmittedTokens(draft_tokens, n_accepted, bonus_or_fix_tok, emit_buf);
    for (emit_buf[0..emit_n]) |tok| {
        try engine.recordGeneratedToken(sl, tok);
        if (!sl.in_use or sl.req_id != saved_req_id) return false;
    }
    return true;
}

/// Pure-Zig decoded view of a 16-byte GPU `Hix2SpecVerifyDecision` (ABI-free so
/// `spec.driver` remains usable across modules that do not import `abi`).
pub const ZeroSyncDecisionView = struct {
    n_accepted: u32,
    bonus_or_fix_tok: u32,
    commit_bank_idx: u32,
    ok: bool,
    all_accepted: bool = false,
    tree_mode: bool = false,
    stochastic: bool = false,
    fallback_argmax: bool = false,
    last_node_idx: u8 = 0,
    active_k_echo: u8 = 0,
};

/// Validates a zero-sync GPU verify decision, updates engine telemetry counters,
/// and returns `commit_n = min(n_accepted, drafted_k) + 1` (or `null` when invalid).
pub fn applyDecisionToCounters(
    engine: anytype,
    prof_req_id: ?u64,
    drafted_k: usize,
    dec: ZeroSyncDecisionView,
) ?usize {
    if (!dec.ok) return null;
    const capped_acc: usize = @min(@as(usize, dec.n_accepted), drafted_k);
    recordSpecStep(engine, prof_req_id, drafted_k, capped_acc);
    return capped_acc + 1;
}

/// Commits a decoded linear zero-sync GPU verify decision directly using its VRAM-selected
/// `commit_bank_idx` without copying target logits D2H. Fails closed on tree-mode decisions
/// until callers pass an ancestry-gathered path instead of flat linear `draft_tokens`.
pub fn commitZeroSyncDecision(
    engine: anytype,
    sl: anytype,
    saved_req_id: u64,
    prof_req_id: ?u64,
    draft_tokens: []const u32,
    dec: ZeroSyncDecisionView,
    emit_buf: []u32,
    bank_sync: *BankSyncState,
    num_banks: usize,
) !?struct { commit_n: usize, alive: bool } {
    if (!dec.ok or dec.tree_mode) return null;
    const commit_n = applyDecisionToCounters(engine, prof_req_id, draft_tokens.len, dec) orelse return null;
    const capped_acc = commit_n - 1;
    if (num_banks > 0) {
        bank_sync.active_bank = @intCast(dec.commit_bank_idx % num_banks);
    } else {
        bank_sync.active_bank = @intCast(dec.commit_bank_idx & 0xFF);
    }
    const alive = try emitAndRecordTokens(
        engine,
        sl,
        saved_req_id,
        draft_tokens,
        capped_acc,
        dec.bonus_or_fix_tok,
        emit_buf,
    );
    return .{ .commit_n = commit_n, .alive = alive };
}

/// Shared banked verify dirty-state tracker and multi-rank live-slot sync helper.
pub const BankSyncState = struct {
    active_slot: ?usize = null,
    active_bank: u8 = 0,

    pub fn clearSlot(self: *BankSyncState, sl_idx: usize) void {
        if (self.active_slot) |abs| {
            if (abs == sl_idx) {
                self.active_slot = null;
                self.active_bank = 0;
            }
        }
    }

    pub fn resetBankForSlot(self: *BankSyncState, sl_idx: usize) void {
        if (self.active_slot) |abs| {
            if (abs == sl_idx) self.active_bank = 0;
        }
    }

    pub fn advance(self: *BankSyncState, base_bank: u8, n_accepted: usize, num_banks: usize) void {
        self.active_bank = @intCast((@as(u16, base_bank) + @as(u16, @intCast(n_accepted))) % num_banks);
    }

    pub fn syncSlot(
        self: *BankSyncState,
        engine: anytype,
        ranks: anytype,
        sl_idx: usize,
        opts: anytype,
        comptime stop_workers: bool,
        comptime clear_slot_after: bool,
        comptime wait_on_err: bool,
    ) !void {
        const abs = self.active_slot orelse return;
        if (abs != sl_idx) return;
        const bank = self.active_bank;
        if (bank == 0) {
            if (clear_slot_after) {
                self.active_slot = null;
                self.active_bank = 0;
            }
            return;
        }

        if (stop_workers) {
            engine.stopMegaWorker();
            engine.stopVerifyMegaWorker();
        }
        const w: usize = @intCast(engine.tp_world);
        var barriers_submitted: usize = 0;
        errdefer if (wait_on_err) {
            for (0..barriers_submitted) |r| {
                const rk = engine.rankAt(r);
                engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000) catch {};
            }
        };
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            try ranks[r].submitBankStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl_idx], bank, false, opts);
            try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
            barriers_submitted = r + 1;
        }
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
        }
        if (clear_slot_after) self.active_slot = null;
        self.active_bank = 0;
    }

    pub fn syncAll(
        self: *BankSyncState,
        engine: anytype,
        ranks: anytype,
        opts: anytype,
        comptime stop_workers: bool,
        comptime clear_slot_after: bool,
        comptime wait_on_err: bool,
    ) !void {
        const abs = self.active_slot orelse return;
        if (self.active_bank != 0) {
            try self.syncSlot(engine, ranks, abs, opts, stop_workers, clear_slot_after, wait_on_err);
        } else if (clear_slot_after) {
            self.active_slot = null;
        }
    }
};

test "driver verifyGreedyPreds, effectiveProbeInterval, and observeEmaWithBypass" {
    const drafts = [_]u32{ 11, 22, 33 };
    const full = verifyGreedyPreds(&drafts, &[_]u32{ 11, 22, 33, 44 });
    try std.testing.expectEqual(@as(usize, 3), full.n_accepted);
    try std.testing.expectEqual(@as(u32, 44), full.bonus_or_fix_tok);

    const mid = verifyGreedyPreds(&drafts, &[_]u32{ 11, 99, 33, 44 });
    try std.testing.expectEqual(@as(usize, 1), mid.n_accepted);
    try std.testing.expectEqual(@as(u32, 99), mid.bonus_or_fix_tok);

    const zero = verifyGreedyPreds(&drafts, &[_]u32{ 7, 22, 33, 44 });
    try std.testing.expectEqual(@as(usize, 0), zero.n_accepted);
    try std.testing.expectEqual(@as(u32, 7), zero.bonus_or_fix_tok);

    try std.testing.expectEqual(@as(u32, 0), effectiveProbeInterval(0, 2, 3, 64));
    try std.testing.expectEqual(@as(u32, 8), effectiveProbeInterval(8, 0, 3, 64));
    try std.testing.expectEqual(@as(u32, 8), effectiveProbeInterval(8, 3, 0, 64));
    try std.testing.expectEqual(@as(u32, 32), effectiveProbeInterval(8, 2, 3, 64));
    try std.testing.expectEqual(@as(u32, 64), effectiveProbeInterval(8, 4, 5, 64));

    var ema: f64 = 0.20;
    var steps: u32 = 0;
    var cd: u32 = 7;
    var bypass = true;
    var shift: u5 = 2;
    observeEmaWithBypass(&ema, &steps, &cd, &bypass, &shift, 0.50, 0.85, 0.35);
    try std.testing.expectEqual(@as(f64, 0.35), ema);
    try std.testing.expectEqual(@as(u32, 1), steps);
    try std.testing.expectEqual(@as(u32, 0), cd);
    try std.testing.expect(!bypass);
    try std.testing.expectEqual(@as(u5, 0), shift);

    try std.testing.expect(!crossedSnapshotBoundary(0, 10, 200));
    try std.testing.expect(!crossedSnapshotBoundary(64, 10, 63));
    try std.testing.expect(crossedSnapshotBoundary(64, 63, 64));

    var emitted: [4]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 3), copyEmittedTokens(&drafts, 2, 77, &emitted));
    try std.testing.expectEqualSlices(u32, &.{ 11, 22, 77 }, emitted[0..3]);
    try std.testing.expectEqual(@as(usize, 1), copyEmittedTokens(&drafts, 0, 5, &emitted));
    try std.testing.expectEqualSlices(u32, &.{5}, emitted[0..1]);
}

test "driver BankSyncState, ensureHostF32Buf, and readVerifyPreds" {
    var buf: []f32 = &.{};
    defer freeHostF32Buf(std.testing.allocator, &buf);
    try ensureHostF32Buf(std.testing.allocator, &buf, 16);
    try std.testing.expectEqual(@as(usize, 16), buf.len);
    try ensureHostF32Buf(std.testing.allocator, &buf, 8);
    try std.testing.expectEqual(@as(usize, 16), buf.len);
    try ensureHostF32Buf(std.testing.allocator, &buf, 32);
    try std.testing.expectEqual(@as(usize, 32), buf.len);

    var bs = BankSyncState{};
    bs.active_slot = 2;
    bs.advance(1, 3, 8);
    try std.testing.expectEqual(@as(u8, 4), bs.active_bank);
    bs.clearSlot(1);
    try std.testing.expectEqual(@as(?usize, 2), bs.active_slot);
    bs.resetBankForSlot(2);
    try std.testing.expectEqual(@as(u8, 0), bs.active_bank);
    try std.testing.expectEqual(@as(?usize, 2), bs.active_slot);
    bs.clearSlot(2);
    try std.testing.expectEqual(@as(?usize, null), bs.active_slot);

    const FakeSlice = struct { va: u64 = 0, offset: usize = 0, size: usize = 0 };
    const FakeArena = struct {
        data: []const u32,
        pub fn copyOut(self: *const @This(), _: anytype, dst_bytes: []u8, src: FakeSlice) !void {
            const bytes = std.mem.sliceAsBytes(self.data);
            @memcpy(dst_bytes, bytes[src.offset..][0..dst_bytes.len]);
        }
    };
    const mapped = [_]u32{ 5, 6, 7, 8 };
    const FakeRank0 = struct {
        verify_preds_host: struct { host_ptr: ?[*]const u8 },
        verify_preds: FakeSlice = .{},
        arena: FakeArena,
    };
    const rk0 = FakeRank0{
        .verify_preds_host = .{ .host_ptr = std.mem.sliceAsBytes(&mapped).ptr },
        .arena = .{ .data = &mapped },
    };
    var dst: [4]u32 = undefined;
    try readVerifyPreds({}, &rk0, &dst);
    try std.testing.expectEqualSlices(u32, &mapped, &dst);

    const fallback = [_]u32{ 9, 10, 11, 12 };
    const rk0_fb = FakeRank0{
        .verify_preds_host = .{ .host_ptr = null },
        .arena = .{ .data = &fallback },
    };
    try readVerifyPreds({}, &rk0_fb, &dst);
    try std.testing.expectEqualSlices(u32, &fallback, &dst);
}

test "driver copyShardedLogitsToHost gathers multi-rank vocab shards" {
    const FakeSlice = struct { va: u64 = 0, offset: usize = 0, size: usize = 0 };
    const FakeArena = struct {
        data: []const f32,
        pub fn copyOut(self: *const @This(), _: anytype, dst: []u8, src: FakeSlice) !void {
            const bytes = std.mem.sliceAsBytes(self.data);
            @memcpy(dst, bytes[src.offset..][0..dst.len]);
        }
    };
    const FakeRank = struct {
        arena: FakeArena,
        verify_logits: FakeSlice = .{},
    };
    const FakeShard = struct { vocab_start: usize, vocab_local: usize };
    const FakeEngineRank = struct { w: struct { sh: FakeShard } };
    const FakeEngine = struct {
        tp_world: u32 = 2,
        w: struct { mc: struct { vocab_size: u32 }, sh: FakeShard },
        rks: [2]FakeEngineRank,
        pub fn rankAt(self: *const @This(), r: usize) FakeEngineRank {
            return self.rks[r];
        }
    };

    const r0_data = [_]f32{ 1, 2, 10, 20 }; // 2 rows x vocab_local=2, start=0
    const r1_data = [_]f32{ 3, 4, 5, 30, 40, 50 }; // 2 rows x vocab_local=3, start=2
    const ranks = [_]FakeRank{
        .{ .arena = .{ .data = &r0_data } },
        .{ .arena = .{ .data = &r1_data } },
    };
    const eng = FakeEngine{
        .w = .{ .mc = .{ .vocab_size = 5 }, .sh = .{ .vocab_start = 0, .vocab_local = 2 } },
        .rks = .{
            .{ .w = .{ .sh = .{ .vocab_start = 0, .vocab_local = 2 } } },
            .{ .w = .{ .sh = .{ .vocab_start = 2, .vocab_local = 3 } } },
        },
    };
    var full: [10]f32 = @splat(0);
    try copyShardedLogitsToHost(std.testing.allocator, {}, &eng, &ranks, "verify_logits", &full, 2);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4, 5, 10, 20, 30, 40, 50 }, &full);
}

test "driver applyDecisionToCounters ignores invalid decisions and caps accepted count" {
    const FakeEng = struct {
        total_spec_steps: usize = 0,
        total_spec_proposed: usize = 0,
        total_spec_accepted: usize = 0,
        prof: ?struct {
            pub fn onSpecStep(_: @This(), _: u64, _: usize, _: usize) void {}
        } = null,
        pub fn recordGeneratedToken(_: *@This(), _: anytype, _: u32) !void {}
    };
    var eng = FakeEng{};
    try std.testing.expectEqual(@as(?usize, null), applyDecisionToCounters(&eng, 1, 4, .{
        .n_accepted = 3,
        .bonus_or_fix_tok = 9,
        .commit_bank_idx = 2,
        .ok = false,
    }));
    try std.testing.expectEqual(@as(usize, 0), eng.total_spec_steps);

    try std.testing.expectEqual(@as(?usize, 4), applyDecisionToCounters(&eng, 1, 3, .{
        .n_accepted = 7, // clamped to drafted_k=3
        .bonus_or_fix_tok = 42,
        .commit_bank_idx = 3,
        .ok = true,
        .all_accepted = true,
    }));
    try std.testing.expectEqual(@as(usize, 1), eng.total_spec_steps);
    try std.testing.expectEqual(@as(usize, 3), eng.total_spec_proposed);
    try std.testing.expectEqual(@as(usize, 3), eng.total_spec_accepted);

    // Tree-mode decisions must fail closed before mutating counters or bank state.
    const FakeSlot = struct { in_use: bool = true, req_id: u64 = 1 };
    var sl = FakeSlot{};
    var bs = BankSyncState{ .active_slot = 0, .active_bank = 1 };
    var emit_buf: [4]u32 = undefined;
    try std.testing.expectEqual(
        null,
        try commitZeroSyncDecision(&eng, &sl, 1, 1, &[_]u32{ 10, 20, 30 }, .{
            .n_accepted = 2,
            .bonus_or_fix_tok = 99,
            .commit_bank_idx = 3,
            .ok = true,
            .tree_mode = true,
        }, &emit_buf, &bs, 8),
    );
    try std.testing.expectEqual(@as(usize, 1), eng.total_spec_steps);
    try std.testing.expectEqual(@as(u8, 1), bs.active_bank);
}
