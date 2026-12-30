//! Optional sampling for a dedicated TP4 instrumented request only.
//! Reuse the runner's idle profiling signals. Never replace an existing
//! completion signal, including P2P dependencies in a draft graph.
const std = @import("std");
const hal = @import("../../hal/hal.zig");
const Trace = @This();

const capacity = 416;
pub const prefill_marks = 40 * 9 + 2;
pub const prefill_with_waits = prefill_marks + 40 * 2;
const Rank = struct {
    entries: [capacity]hal.KernelTraceEntry = undefined,
    trace: hal.KernelTraceBuf,
};
banks: [4]Rank,
turn: usize,

pub fn range(turn: usize) [2]usize {
    return .{ turn * 40 / 16, (turn + 1) * 40 / 16 };
}

pub fn init(self: *Trace, left: usize, first: []hal.Signal, rest: []hal.Signal) !void {
    // Prefill can reserve additional timestamp signals per rank. Reuse
    // the first 416 only after prefill is drained, and stride by the actual
    // allocation so no trace ever borrows signals from a neighboring GPU.
    const stride = first.len;
    if (left < 1 or left > 16 or (stride != capacity and stride != prefill_with_waits) or rest.len != 3 * stride)
        return error.InvalidTraceStorage;
    self.turn = 16 - left;
    for (&self.banks, 0..) |*bank, ri| {
        const pool = if (ri == 0) first[0..capacity] else rest[(ri - 1) * stride ..][0..capacity];
        bank.trace = .{ .sigs = pool, .entries = &bank.entries };
    }
}

fn traceable(pkt: *const [64]u8, idx: usize, n: usize) bool {
    // Leave the final dispatch entirely to the replay completion protocol.
    return pkt[0] == 2 and idx + 1 < n and std.mem.readInt(u64, pkt[56..64], .little) == 0;
}

pub fn replay(self: *Trace, ri: usize, device: hal.DeviceHAL, q: hal.QueueHandle, graph: *const hal.AqlGraph, signal: *hal.Signal) !void {
    var patches: [capacity]hal.PhaseSignalPatch = undefined;
    const kt = &self.banks[ri].trace;
    const pkts = graph.packets.items;
    for (pkts, 0..) |*pkt, i| {
        if (!traceable(pkt, i, pkts.len)) continue;
        if (kt.len == capacity) return error.DraftTraceOverflow;
        const sig = &kt.sigs[kt.len];
        patches[kt.len] = .{ .pkt_idx = @intCast(i), .signal = sig };
        kt.entries[kt.len] = .{ .symbol_ptr = std.mem.readInt(u64, pkt[32..40], .little), .sig = sig.* };
        kt.len += 1;
    }
    try device.replayGraphPhases(q, graph, signal, patches[0..kt.len]);
}

pub fn bind(self: *Trace, device: hal.DeviceHAL, ranks: anytype, enable: bool) void {
    // The host submits these queues in order. Completion times remain
    // independent. Record both queues against one signal pool per rank.
    for (ranks, 0..) |rk, ri| {
        const buf = if (enable) &self.banks[ri].trace else null;
        device.setQueueKernelTrace(rk.q, buf);
        if (rk.fitq2_stage_overlap) |stage| device.setQueueKernelTrace(stage.queue, buf);
    }
}

pub fn harvest(self: *Trace, device: hal.DeviceHAL, ranks: anytype, kind: []const u8, width: usize) void {
    for (ranks, 0..) |rk, ri| {
        const kt = &self.banks[ri].trace;
        var skipped: usize = 0;
        var bad: usize = 0;
        for (kt.entries[0..kt.len], 0..) |*entry, i| {
            // The queue also logs pre-existing completions. Their timestamps
            // can be reused elsewhere, so exclude them from the receipt.
            if (entry.sig.handle_va != kt.sigs[i].handle_va) {
                skipped += 1;
                continue;
            }
            const t = device.readSignalTs(&entry.sig);
            if (!device.pollSignal(&entry.sig) or t.start_ts == 0 or t.end_ts < t.start_ts) {
                bad += 1;
                continue;
            }
            const name = device.resolveKernelName(rk.dev_idx, entry.symbol_ptr);
            std.debug.print("[ds41-kfd] {s} {d} {d} {d} {d} {d} {d} {s}\n", .{ kind, self.turn, ri, width, i, t.start_ts, t.end_ts, name });
        }
        std.debug.print("[ds41-kfd-count] {s} {d} {d} {d} {d} {d} {d}\n", .{ kind, self.turn, ri, width, kt.len, skipped, bad });
        kt.len = 0;
    }
}

test "deepseek41 FITQ2 trace covers every layer and skips existing dependencies" {
    var hits: [40]u8 = @splat(0);
    for (0..16) |turn| {
        const span = range(turn);
        for (span[0]..span[1]) |li| hits[li] += 1;
    }
    for (hits) |h| try std.testing.expectEqual(1, h);
    var pkt: [64]u8 = @splat(0);
    try std.testing.expect(!traceable(&pkt, 0, 2));
    pkt[0] = 2;
    try std.testing.expect(traceable(&pkt, 0, 2));
    try std.testing.expect(!traceable(&pkt, 1, 2));
    pkt[56] = 1;
    try std.testing.expect(!traceable(&pkt, 0, 2));
}

test "deepseek41 FITQ2 trace respects each rank stride with and without prefill waits" {
    const t = std.testing;
    const a = t.allocator;
    const trace = try a.create(Trace);
    defer a.destroy(trace);
    const signals = try a.alloc(hal.Signal, 4 * prefill_with_waits);
    defer a.free(signals);
    for ([_]usize{ capacity, prefill_with_waits }) |stride| {
        const first = signals[0..stride];
        const rest = signals[stride .. 4 * stride];
        try trace.init(16, first, rest);
        for (&trace.banks, 0..) |*bank, ri| {
            try t.expectEqual(capacity, bank.trace.sigs.len);
            try t.expect(&signals[ri * stride] == &bank.trace.sigs[0]);
            try t.expect(&signals[ri * stride + capacity - 1] == &bank.trace.sigs[capacity - 1]);
        }
        try t.expectError(error.InvalidTraceStorage, trace.init(1, first, rest[1..]));
        try t.expectError(error.InvalidTraceStorage, trace.init(0, first, rest));
        try t.expectError(error.InvalidTraceStorage, trace.init(17, first, rest));
    }
    try t.expectError(error.InvalidTraceStorage, trace.init(16, signals[0..415], signals[415 .. 4 * 415]));
}
