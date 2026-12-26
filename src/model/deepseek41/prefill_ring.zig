//! DS41 prefill layer-ahead staging ring (off by default).
//!
//! With `HIX2_DS41_GTT_COLD=1` the cold (non-VRAM) experts of every layer live
//! in pinned host memory for good and the MoE GEMMs read them in place over
//! PCIe. A large prefill chunk touches nearly every expert of every layer, and
//! the GEMM tiles re-read the same weight bytes once per M-tile, so the same
//! host bytes cross PCIe several times per layer.
//!
//! This module copies a layer's cold experts into a small VRAM ring with SDMA
//! `lead` layers ahead of compute, and hands the MoE dispatch a descriptor
//! table whose cold entries point at the ring copy. Resident entries are copied
//! verbatim from the pager's own table. Bytes and kernels are unchanged, only
//! the addresses differ, so the output is identical to the ring-off path.
//!
//! Enable: HIX2_DS41_PREFILL_RING=1 (needs HIX2_DS41_GTT_COLD=1).
//!   HIX2_DS41_PREFILL_RING_LEAD     ring depth in layers (2..8, default 2)
//!   HIX2_DS41_PREFILL_RING_MIN_ROWS smallest chunk that uses the ring (default 1024)
//!
//! Sync, per rank and per step (one prefill chunk):
//!   begin: host waits for the compute queue to drain (step barrier) and for
//!          every SDMA copy of the previous step; then SDMA primes positions
//!          0..lead-1 (no waits).
//!   enter(p): compute barrier waits sdma_done[p]; earlier positions whose
//!          leave() was skipped are closed first so no SDMA waits forever.
//!   leave(p): compute barrier signals moe_done[p]; SDMA copies position
//!          p+lead into slot (p+lead)%lead == p%lead after moe_done[p].
//! Every SDMA list waits only on barriers that were already submitted, so the
//! chain cannot deadlock even if the forward skips a layer's MoE.
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const expert_pager = @import("../../mem/expert_pager.zig");

const Pager = expert_pager.Ds41MoePager;
const NONE = Pager.NONE;
const DESC_SZ = @sizeOf(abi.Hix2Hi2V6Desc);

pub const Config = struct {
    lead: u32 = 2,
    min_rows: u32 = 1024,
    /// 1: one SDMA engine (bulk lane, as first measured). 2: split each layer's
    /// copy across both engines (bulk + prefetch).
    lanes: u32 = 1,
};

fn parseU32(key: [*:0]const u8, def: u32, lo: u32, hi: u32) u32 {
    const s = util.env.getSlice(key) orelse return def;
    const v = std.fmt.parseInt(u32, s, 10) catch return def;
    return std.math.clamp(v, lo, hi);
}

/// Returns null unless HIX2_DS41_PREFILL_RING=1.
pub fn configFromEnv() ?Config {
    const s = util.env.getSlice("HIX2_DS41_PREFILL_RING") orelse return null;
    if (!std.mem.eql(u8, s, "1")) return null;
    return .{
        .lead = parseU32("HIX2_DS41_PREFILL_RING_LEAD", 2, 2, 8),
        .min_rows = parseU32("HIX2_DS41_PREFILL_RING_MIN_ROWS", 1024, 1, 1 << 20),
        .lanes = parseU32("HIX2_DS41_PREFILL_RING_LANES", 1, 1, 2),
    };
}

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

/// Same rule as the pager's private relocateDs41Hi2V6Desc.
pub fn relocate(rel: abi.Hix2Hi2V6Desc, base_va: u64) abi.Hix2Hi2V6Desc {
    var d = rel;
    if (d.codes_va != 0) d.codes_va += base_va;
    if (d.tile_off_va != 0) d.tile_off_va += base_va;
    if (d.tile_cid_va != 0) d.tile_cid_va += base_va;
    if (d.row_scale_va != 0) d.row_scale_va += base_va;
    if (d.blk_scale_va != 0) d.blk_scale_va += base_va;
    return d;
}

pub fn descTableBytes(n_experts: usize) usize {
    return align256(n_experts * DESC_SZ);
}

/// An expert goes to the ring when it has no VRAM slot and lives in GTT.
pub fn isRingExpert(eid_to_slot: []const u32, ex: []const Pager.ExpertRec, eid: usize) bool {
    return eid_to_slot[eid] == NONE and ex[eid].gtt_va != 0 and ex[eid].bytes_len > 0;
}

/// Packed offset of every ring expert inside one ring slot (NONE_OFF otherwise).
/// Returns the slot bytes this layer needs.
pub const NONE_OFF: u64 = std.math.maxInt(u64);
pub fn packLayer(eid_to_slot: []const u32, ex: []const Pager.ExpertRec, out_off: []u64) usize {
    var cur: usize = 0;
    for (0..ex.len) |eid| {
        if (isRingExpert(eid_to_slot, ex, eid)) {
            out_off[eid] = cur;
            cur += align256(ex[eid].bytes_len);
        } else {
            out_off[eid] = NONE_OFF;
        }
    }
    return cur;
}

/// Patch the three descriptor tables (w1|w3|w2, each `one_tbl` bytes, laid out
/// like the pager's descs_buf) in place: ring experts point at slot_va+off.
pub fn patchDescTables(
    tables: []u8,
    one_tbl: usize,
    ex: []const Pager.ExpertRec,
    packed_off: []const u64,
    slot_va: u64,
) void {
    for (0..ex.len) |eid| {
        if (packed_off[eid] == NONE_OFF) continue;
        const e = &ex[eid];
        const base = slot_va + packed_off[eid];
        const d1 = relocate(e.rel_w1, base + e.off_w1);
        const d3 = relocate(e.rel_w3, base + e.off_w3);
        const d2 = relocate(e.rel_w2, base + e.off_w2);
        const o = eid * DESC_SZ;
        @memcpy(tables[o .. o + DESC_SZ], std.mem.asBytes(&d1));
        @memcpy(tables[one_tbl + o .. one_tbl + o + DESC_SZ], std.mem.asBytes(&d3));
        @memcpy(tables[2 * one_tbl + o .. 2 * one_tbl + o + DESC_SZ], std.mem.asBytes(&d2));
    }
}

/// SDMA segments for one layer: each ring expert's GTT bytes into the slot.
/// Adjacent sources that are also adjacent in the ring merge into one segment.
pub fn buildSegs(
    allocator: std.mem.Allocator,
    ex: []const Pager.ExpertRec,
    packed_off: []const u64,
    slot_va: u64,
) ![]hal.SdmaCopySeg {
    var list: std.ArrayListUnmanaged(hal.SdmaCopySeg) = .empty;
    errdefer list.deinit(allocator);
    for (0..ex.len) |eid| {
        if (packed_off[eid] == NONE_OFF) continue;
        const dst = slot_va + packed_off[eid];
        const src = ex[eid].gtt_va;
        const n: u64 = ex[eid].bytes_len;
        if (list.items.len > 0) {
            const last = &list.items[list.items.len - 1];
            if (last.dst_va + last.nbytes == dst and last.src_va + last.nbytes == src) {
                last.nbytes += n;
                continue;
            }
        }
        try list.append(allocator, .{ .dst_va = dst, .src_va = src, .nbytes = n });
    }
    return list.toOwnedSlice(allocator);
}

/// Index that splits `segs` into two halves of about equal bytes (lane a | lane b).
pub fn splitHalf(segs: []const hal.SdmaCopySeg) usize {
    var tot: u64 = 0;
    for (segs) |sg| tot += sg.nbytes;
    var acc: u64 = 0;
    for (segs, 0..) |sg, i| {
        if (acc * 2 >= tot) return i;
        acc += sg.nbytes;
    }
    return segs.len;
}

pub const Descs = struct { w1: u64, w3: u64, w2: u64 };

pub const Stats = struct {
    steps: u64 = 0,
    layers_staged: u64 = 0,
    bytes_staged: u64 = 0,
    skipped_leaves: u64 = 0,
};

/// One rank's ring. Built once (placement is static under gtt_cold).
pub const RankRing = struct {
    allocator: std.mem.Allocator,
    dev: hal.DeviceHAL,
    dev_idx: u32,
    cfg: Config,
    n_pos: usize,
    slot_bytes: usize,
    one_tbl: usize,
    /// li -> ring position, or -1 for a layer with nothing cold.
    layer_pos: []i32,
    ring_buf: hal.GpuBuf,
    desc_buf: hal.GpuBuf,
    segs: [][]hal.SdmaCopySeg,
    seg_bytes: []u64,
    sdma_done: []hal.Signal,
    /// Second-lane completion signals (lanes == 2) and the split index per position.
    sdma_done_b: []hal.Signal,
    seg_split: []usize,
    moe_done: []hal.Signal,
    sdma_issued: []bool,
    step_sig: hal.Signal,
    active: bool = false,
    active_positions: usize = 0,
    next_leave: usize = 0,
    stats: Stats = .{},

    fn slotVa(self: *const RankRing, p: usize) u64 {
        return self.ring_buf.va + @as(u64, @intCast(p % self.cfg.lead)) * self.slot_bytes;
    }

    /// Null when the pager has no GTT-cold experts (nothing to stage).
    pub fn init(
        allocator: std.mem.Allocator,
        dev: hal.DeviceHAL,
        pager: *const Pager,
        cfg: Config,
    ) !?RankRing {
        if (!pager.gtt_cold or pager.format != .hi2v6) return null;
        const n_layers = pager.layers.len;
        const ne = pager.n_experts;
        const one_tbl = descTableBytes(ne);

        const layer_pos = try allocator.alloc(i32, n_layers);
        errdefer allocator.free(layer_pos);
        const offs = try allocator.alloc(u64, ne);
        defer allocator.free(offs);

        var n_pos: usize = 0;
        var slot_bytes: usize = 0;
        for (pager.layers, 0..) |*ls, li| {
            const need = packLayer(ls.eid_to_slot, ls.experts, offs);
            if (need == 0) {
                layer_pos[li] = -1;
                continue;
            }
            layer_pos[li] = @intCast(n_pos);
            n_pos += 1;
            slot_bytes = @max(slot_bytes, need);
        }
        if (n_pos == 0) {
            allocator.free(layer_pos);
            return null;
        }
        slot_bytes = std.mem.alignForward(usize, slot_bytes, 4096);
        const lead: usize = @min(cfg.lead, n_pos);
        var eff = cfg;
        eff.lead = @intCast(@max(lead, 1));

        const ring_buf = try dev.allocMem(pager.dev_idx, eff.lead * slot_bytes, .device_cached);
        errdefer dev.freeMem(ring_buf);
        const desc_buf = try dev.allocMem(pager.dev_idx, n_pos * 3 * one_tbl, .host_pinned);
        errdefer dev.freeMem(desc_buf);

        const segs = try allocator.alloc([]hal.SdmaCopySeg, n_pos);
        var n_segs_done: usize = 0;
        errdefer {
            for (segs[0..n_segs_done]) |s| allocator.free(s);
            allocator.free(segs);
        }
        const seg_bytes = try allocator.alloc(u64, n_pos);
        errdefer allocator.free(seg_bytes);
        const seg_split = try allocator.alloc(usize, n_pos);
        errdefer allocator.free(seg_split);

        // Tables: start from the pager's own table, then patch ring experts.
        const tmp = try allocator.alloc(u8, 3 * one_tbl);
        defer allocator.free(tmp);
        var last_write: ?expert_pager.LastDescWrite = null;
        for (pager.layers, 0..) |*ls, li| {
            if (layer_pos[li] < 0) continue;
            const p: usize = @intCast(layer_pos[li]);
            _ = packLayer(ls.eid_to_slot, ls.experts, offs);
            @memset(tmp, 0);
            if (ls.descs_buf) |db| {
                if (db.host_ptr) |hp| {
                    @memcpy(tmp, hp[0 .. 3 * one_tbl]);
                } else {
                    try dev.copyD2H(tmp, db, 0);
                }
            } else return error.Unsupported;
            const slot_va = ring_buf.va + @as(u64, @intCast(p % eff.lead)) * slot_bytes;
            patchDescTables(tmp, one_tbl, ls.experts, offs, slot_va);
            try expert_pager.writeDescTable(dev, desc_buf, p * 3 * one_tbl, tmp, &last_write);
            segs[p] = try buildSegs(allocator, ls.experts, offs, slot_va);
            n_segs_done = p + 1;
            var tot: u64 = 0;
            for (segs[p]) |s| tot += s.nbytes;
            seg_bytes[p] = tot;
            seg_split[p] = if (eff.lanes == 2) splitHalf(segs[p]) else segs[p].len;
        }
        try expert_pager.flushDescBar(dev, last_write);

        const sdma_done = try allocator.alloc(hal.Signal, n_pos);
        errdefer allocator.free(sdma_done);
        const moe_done = try allocator.alloc(hal.Signal, n_pos);
        errdefer allocator.free(moe_done);
        var n_sig: usize = 0;
        errdefer for (0..n_sig) |i| {
            dev.freeSignal(pager.dev_idx, sdma_done[i]);
            dev.freeSignal(pager.dev_idx, moe_done[i]);
        };
        while (n_sig < n_pos) : (n_sig += 1) {
            sdma_done[n_sig] = try dev.allocSignal(pager.dev_idx);
            moe_done[n_sig] = dev.allocSignal(pager.dev_idx) catch |e| {
                dev.freeSignal(pager.dev_idx, sdma_done[n_sig]);
                return e;
            };
        }
        const sdma_done_b = try allocator.alloc(hal.Signal, n_pos);
        errdefer allocator.free(sdma_done_b);
        for (sdma_done_b) |*sg| sg.* = try dev.allocSignal(pager.dev_idx);
        const step_sig = try dev.allocSignal(pager.dev_idx);
        const issued = try allocator.alloc(bool, n_pos);
        @memset(issued, false);

        return .{
            .allocator = allocator,
            .dev = dev,
            .dev_idx = pager.dev_idx,
            .cfg = eff,
            .n_pos = n_pos,
            .slot_bytes = slot_bytes,
            .one_tbl = one_tbl,
            .layer_pos = layer_pos,
            .ring_buf = ring_buf,
            .desc_buf = desc_buf,
            .segs = segs,
            .seg_bytes = seg_bytes,
            .sdma_done = sdma_done,
            .sdma_done_b = sdma_done_b,
            .seg_split = seg_split,
            .moe_done = moe_done,
            .sdma_issued = issued,
            .step_sig = step_sig,
        };
    }

    pub fn deinit(self: *RankRing, q: ?hal.QueueHandle) void {
        if (q) |qq| self.drain(qq) catch {};
        for (self.segs) |s| self.allocator.free(s);
        self.allocator.free(self.segs);
        self.allocator.free(self.seg_bytes);
        for (self.sdma_done) |s| self.dev.freeSignal(self.dev_idx, s);
        for (self.sdma_done_b) |s| self.dev.freeSignal(self.dev_idx, s);
        self.allocator.free(self.sdma_done_b);
        self.allocator.free(self.seg_split);
        for (self.moe_done) |s| self.dev.freeSignal(self.dev_idx, s);
        self.dev.freeSignal(self.dev_idx, self.step_sig);
        self.allocator.free(self.sdma_done);
        self.allocator.free(self.moe_done);
        self.allocator.free(self.sdma_issued);
        self.allocator.free(self.layer_pos);
        self.dev.freeMem(self.desc_buf);
        self.dev.freeMem(self.ring_buf);
    }

    /// Wait until no earlier compute or SDMA work can still touch the ring.
    fn drain(self: *RankRing, q: hal.QueueHandle) !void {
        var any = false;
        for (self.sdma_issued) |b| any = any or b;
        if (!any and !self.active) return;
        try self.dev.submitBarrier(q, &.{}, &self.step_sig);
        try self.dev.waitSignal(q, &self.step_sig, 120_000_000_000);
        for (self.sdma_issued, 0..) |*b, p| {
            if (b.*) {
                try self.dev.waitSignal(q, &self.sdma_done[p], 120_000_000_000);
                if (self.hasLaneB(p)) try self.dev.waitSignal(q, &self.sdma_done_b[p], 120_000_000_000);
            }
            b.* = false;
        }
        self.active = false;
    }

    fn hasLaneB(self: *const RankRing, p: usize) bool {
        return self.seg_split[p] < self.segs[p].len;
    }

    fn issueCopy(self: *RankRing, p: usize, wait: []const hal.Signal) !void {
        const k = self.seg_split[p];
        try self.dev.submitSdmaCopyList(self.dev_idx, self.segs[p][0..k], wait, &self.sdma_done[p], .{ .lane = .bulk, .yield_on_gate = true });
        if (self.hasLaneB(p)) {
            try self.dev.submitSdmaCopyList(self.dev_idx, self.segs[p][k..], wait, &self.sdma_done_b[p], .{ .lane = .prefetch, .yield_on_gate = true });
        }
        self.sdma_issued[p] = true;
        self.stats.layers_staged += 1;
        self.stats.bytes_staged += self.seg_bytes[p];
    }

    /// Wait for the ring to go idle. Call outside graph capture only: `drain` submits and waits.
    pub fn quiesce(self: *RankRing, q: hal.QueueHandle) !void {
        try self.drain(q);
    }

    /// Call once per forward, before the layer loop. Inside a graph capture the ring stays
    /// off and nothing is submitted or waited on; the runner quiesces rings before capture.
    pub fn beginStep(self: *RankRing, q: hal.QueueHandle, m_tokens: u32, layer_count: usize, in_graph: bool) !void {
        if (in_graph) {
            std.debug.assert(!self.active);
            for (self.sdma_issued) |b| std.debug.assert(!b);
            return;
        }
        try self.drain(q);
        if (m_tokens < self.cfg.min_rows) return;
        if (!self.dev.sdmaSupported(self.dev_idx, .bulk)) return;
        if (self.cfg.lanes == 2 and !self.dev.sdmaSupported(self.dev_idx, .prefetch)) {
            for (self.seg_split, 0..) |*k, p| k.* = self.segs[p].len;
            self.cfg.lanes = 1;
        }
        self.active_positions = 0;
        for (self.layer_pos[0..@min(layer_count, self.layer_pos.len)]) |pos| {
            if (pos >= 0) self.active_positions += 1;
        }
        if (self.active_positions == 0) return;
        self.active = true;
        self.next_leave = 0;
        self.stats.steps += 1;
        const prime = @min(self.cfg.lead, self.active_positions);
        for (0..prime) |p| try self.issueCopy(p, &.{});
    }

    fn leavePos(self: *RankRing, q: hal.QueueHandle, p: usize) !void {
        try self.dev.submitBarrierEx(q, &.{}, &self.moe_done[p], .{ .barrier = true, .acquire = .agent, .release = .system });
        const nxt = p + self.cfg.lead;
        if (nxt < self.active_positions) try self.issueCopy(nxt, &.{self.moe_done[p]});
        self.next_leave = p + 1;
    }

    /// Before layer li's routed MoE. Returns ring descriptor VAs, or null when
    /// the ring is off for this step/layer (use the pager's own descriptors).
    pub fn enterLayer(self: *RankRing, q: hal.QueueHandle, li: usize) !?Descs {
        if (!self.active or li >= self.layer_pos.len) return null;
        const pi = self.layer_pos[li];
        if (pi < 0) return null;
        const p: usize = @intCast(pi);
        if (p < self.next_leave or p >= self.active_positions) return null;
        while (self.next_leave < p) {
            self.stats.skipped_leaves += 1;
            try self.leavePos(q, self.next_leave);
        }
        if (!self.sdma_issued[p]) return null;
        if (self.hasLaneB(p)) {
            try self.dev.submitBarrierEx(q, &.{ self.sdma_done[p], self.sdma_done_b[p] }, null, .{ .barrier = true, .acquire = .system, .release = .agent });
        } else {
            try self.dev.submitBarrierEx(q, &.{self.sdma_done[p]}, null, .{ .barrier = true, .acquire = .system, .release = .agent });
        }
        const base = self.desc_buf.va + @as(u64, @intCast(p)) * 3 * self.one_tbl;
        return .{ .w1 = base, .w3 = base + self.one_tbl, .w2 = base + 2 * self.one_tbl };
    }

    /// After layer li's routed MoE was submitted (only if enterLayer returned descs).
    pub fn leaveLayer(self: *RankRing, q: hal.QueueHandle, li: usize) !void {
        if (!self.active) return;
        const pi = self.layer_pos[li];
        if (pi < 0) return;
        const p: usize = @intCast(pi);
        if (p != self.next_leave) return;
        try self.leavePos(q, p);
    }
};

// ---------------------------------------------------------------- tests

const testing = std.testing;

fn mkRec(gtt_va: u64, len: usize) Pager.ExpertRec {
    var r: Pager.ExpertRec = .{};
    r.gtt_va = gtt_va;
    r.bytes_len = len;
    r.off_w1 = 0;
    r.off_w3 = 256;
    r.off_w2 = 512;
    r.rel_w1.codes_va = 16;
    r.rel_w3.codes_va = 32;
    r.rel_w2.codes_va = 48;
    r.rel_w2.row_scale_va = 64;
    return r;
}

test "prefill_ring: pack only GTT-cold experts, 256-aligned" {
    const e2s = [_]u32{ 0, NONE, NONE, 1, NONE };
    const ex = [_]Pager.ExpertRec{ mkRec(0, 700), mkRec(0x10000, 700), mkRec(0x20000, 300), mkRec(0, 700), mkRec(0, 0) };
    var off: [5]u64 = undefined;
    const need = packLayer(&e2s, &ex, &off);
    try testing.expectEqual(@as(usize, 768 + 512), need);
    try testing.expectEqual(NONE_OFF, off[0]);
    try testing.expectEqual(@as(u64, 0), off[1]);
    try testing.expectEqual(@as(u64, 768), off[2]);
    try testing.expectEqual(NONE_OFF, off[3]);
    try testing.expectEqual(NONE_OFF, off[4]); // no GTT copy -> untouched
}

test "prefill_ring: patched descs equal pager relocation at the ring address" {
    const e2s = [_]u32{ 0, NONE };
    const ex = [_]Pager.ExpertRec{ mkRec(0, 700), mkRec(0x10000, 700) };
    var off: [2]u64 = undefined;
    _ = packLayer(&e2s, &ex, &off);
    const one = descTableBytes(2);
    var tables: [3 * 256]u8 = undefined;
    try testing.expect(one <= 256);
    // Sentinel for the resident entry: must survive untouched.
    @memset(&tables, 0xAB);
    patchDescTables(tables[0 .. 3 * one], one, &ex, &off, 0x7000_0000);
    var d: abi.Hix2Hi2V6Desc = undefined;
    @memcpy(std.mem.asBytes(&d), tables[DESC_SZ .. 2 * DESC_SZ]);
    try testing.expectEqual(@as(u64, 0x7000_0000 + 0 + 16), d.codes_va);
    @memcpy(std.mem.asBytes(&d), tables[2 * one + DESC_SZ .. 2 * one + 2 * DESC_SZ]);
    try testing.expectEqual(@as(u64, 0x7000_0000 + 512 + 48), d.codes_va);
    try testing.expectEqual(@as(u64, 0x7000_0000 + 512 + 64), d.row_scale_va);
    try testing.expectEqual(@as(u64, 0), d.tile_off_va); // zero stays zero
    for (tables[0..DESC_SZ]) |b| try testing.expectEqual(@as(u8, 0xAB), b);
}

test "prefill_ring: segments merge when both sides are contiguous" {
    const e2s = [_]u32{ NONE, NONE, NONE };
    // e0,e1 contiguous in GTT (512 each), e2 elsewhere.
    const ex = [_]Pager.ExpertRec{ mkRec(0x1000, 512), mkRec(0x1200, 512), mkRec(0x9000, 512) };
    var off: [3]u64 = undefined;
    _ = packLayer(&e2s, &ex, &off);
    const segs = try buildSegs(testing.allocator, &ex, &off, 0x5000_0000);
    defer testing.allocator.free(segs);
    try testing.expectEqual(@as(usize, 2), segs.len);
    try testing.expectEqual(@as(u64, 1024), segs[0].nbytes);
    try testing.expectEqual(@as(u64, 0x5000_0000), segs[0].dst_va);
    try testing.expectEqual(@as(u64, 0x9000), segs[1].src_va);
    try testing.expectEqual(@as(u64, 0x5000_0000 + 1024), segs[1].dst_va);
}

/// Records the order of queue events so the sync protocol can be checked.
const MockHal = struct {
    allocator: std.mem.Allocator,
    allocs: std.ArrayList([]align(4096) u8) = .empty,
    sig_vals: [256]i64 = @splat(0),
    next_sig: usize = 0,
    log: std.ArrayList(Ev) = .empty,

    const Ev = struct { kind: enum { sdma, barrier_wait, barrier_sig }, sig: u64, wait: u64 };

    fn deinit(self: *@This()) void {
        for (self.allocs.items) |b| self.allocator.free(b);
        self.allocs.deinit(self.allocator);
        self.log.deinit(self.allocator);
    }
    fn me(ctx: *anyopaque) *@This() {
        return @ptrCast(@alignCast(ctx));
    }
    fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
        unreachable;
    }
    fn deinitFn(_: *anyopaque) void {}
    fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        const self = me(ctx);
        const buf = self.allocator.alignedAlloc(u8, .fromByteUnits(4096), @max(bytes, 4096)) catch return error.OutOfMemory;
        @memset(buf, 0);
        self.allocs.append(self.allocator, buf) catch return error.OutOfMemory;
        return .{ .va = @intFromPtr(buf.ptr), .size = buf.len, .handle = self.allocs.items.len, .host_ptr = if (kind == .host_pinned) buf.ptr else null, .kind = kind, .dev_idx = dev };
    }
    fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
        return error.Unsupported;
    }
    fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
    fn enablePeer(_: *anyopaque, _: u32, _: u32, buf: hal.GpuBuf) hal.Error!u64 {
        return buf.va;
    }
    fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
        return error.Unsupported;
    }
    fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
        return error.Unsupported;
    }
    fn createQueue(_: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
        return .{ .dev_idx = dev, .idx = 1 };
    }
    fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
    fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
    fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
    fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
    fn submitBarrier(ctx: *anyopaque, _: hal.QueueHandle, deps: []const hal.Signal, sig: ?*hal.Signal) hal.Error!void {
        const self = me(ctx);
        for (deps) |d| {
            // In-order mock: a dependency must already be complete.
            if (d.host_ptr.?.* != 0) return error.Unsupported;
            self.log.append(self.allocator, .{ .kind = .barrier_wait, .sig = 0, .wait = d.handle_va }) catch return error.OutOfMemory;
        }
        if (sig) |s| {
            s.host_ptr.?.* = 0;
            self.log.append(self.allocator, .{ .kind = .barrier_sig, .sig = s.handle_va, .wait = 0 }) catch return error.OutOfMemory;
        }
    }
    fn waitSignal(_: *anyopaque, _: hal.QueueHandle, s: *hal.Signal, _: u64) hal.Error!void {
        if (s.host_ptr.?.* != 0) return error.Timeout;
    }
    fn pollSignal(_: *anyopaque, s: *const hal.Signal) bool {
        return s.host_ptr.?.* == 0;
    }
    fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
    fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
    fn copyH2D(_: *anyopaque, buf: hal.GpuBuf, off: usize, src: []const u8) hal.Error!void {
        const dst: [*]u8 = @ptrFromInt(buf.va);
        @memcpy(dst[off .. off + src.len], src);
    }
    fn copyD2H(_: *anyopaque, dst: []u8, buf: hal.GpuBuf, off: usize) hal.Error!void {
        const src: [*]const u8 = @ptrFromInt(buf.va);
        @memcpy(dst, src[off .. off + dst.len]);
    }
    fn allocSignal(ctx: *anyopaque, _: u32) hal.Error!hal.Signal {
        const self = me(ctx);
        const i = self.next_sig;
        self.next_sig += 1;
        self.sig_vals[i] = 1;
        return .{ .handle_va = @intFromPtr(&self.sig_vals[i]) - 8, .host_ptr = @ptrCast(&self.sig_vals[i]) };
    }
    fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
    fn simdCount(_: *anyopaque, _: u32) u32 {
        return 144;
    }
    fn gfxTarget(_: *anyopaque, _: u32) u32 {
        return 100300;
    }
    fn beginGraph(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
    fn endGraph(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
    fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}
    fn sdmaSupported(_: *anyopaque, _: u32, _: hal.SdmaLane) bool {
        return true;
    }
    fn submitSdmaCopyList(ctx: *anyopaque, _: u32, segs: []const hal.SdmaCopySeg, wait: []const hal.Signal, done: ?*hal.Signal, _: hal.SdmaCopyOpts) hal.Error!void {
        const self = me(ctx);
        for (wait) |w| if (w.host_ptr.?.* != 0) return error.Unsupported;
        for (segs) |sg| {
            const dst: [*]u8 = @ptrFromInt(sg.dst_va);
            const src: [*]const u8 = @ptrFromInt(sg.src_va);
            @memcpy(dst[0..@intCast(sg.nbytes)], src[0..@intCast(sg.nbytes)]);
        }
        if (done) |d| d.host_ptr.?.* = 0;
        self.log.append(self.allocator, .{ .kind = .sdma, .sig = if (done) |d| d.handle_va else 0, .wait = if (wait.len > 0) wait[0].handle_va else 0 }) catch return error.OutOfMemory;
    }

    const vtable = hal.DeviceHAL.VTable{
        .initDevices = initDevices,
        .deinit = deinitFn,
        .allocMem = allocMem,
        .importDmabuf = importDmabuf,
        .freeMem = freeMem,
        .enablePeerAccess = enablePeer,
        .loadHsaco = loadHsaco,
        .getKernel = getKernel,
        .createQueue = createQueue,
        .destroyQueue = destroyQueue,
        .submitKernel = submitKernel,
        .submitKernelEx = submitKernelEx,
        .flushQueue = flushQueue,
        .submitBarrier = submitBarrier,
        .waitSignal = waitSignal,
        .pollSignal = pollSignal,
        .submitCopyAsync = submitCopyAsync,
        .submitCopyBatchAsync = submitCopyBatchAsync,
        .copyH2D = copyH2D,
        .copyD2H = copyD2H,
        .allocSignal = allocSignal,
        .freeSignal = freeSignal,
        .simdCount = simdCount,
        .gfxTarget = gfxTarget,
        .beginGraphCapture = beginGraph,
        .endGraphCapture = endGraph,
        .replayGraph = replayGraph,
        .sdmaSupported = sdmaSupported,
        .submitSdmaCopyList = submitSdmaCopyList,
    };
};

test "prefill_ring: ring copies the GTT bytes and the protocol never waits on an unsubmitted signal" {
    try runProtocolTest(1, 512);
}

test "prefill_ring: two SDMA lanes with non-contiguous GTT experts" {
    try runProtocolTest(2, 1024);
}

fn runProtocolTest(lanes: u32, gap: usize) !void {
    const alloc = testing.allocator;
    var mock = MockHal{ .allocator = alloc };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockHal.vtable };

    const n_layers = 5;
    const ne = 4;
    const one = descTableBytes(ne);
    // Fake GTT: 4 experts x 5 layers, 512 bytes each, distinct fill.
    const gtt = try dev.allocMem(0, n_layers * ne * gap, .host_pinned);
    var empty_u32 = [_]u32{};
    var empty_u64 = [_]u64{};
    const layers = try alloc.alloc(Pager.LayerState, n_layers);
    defer alloc.free(layers);
    var e2s_all: [n_layers][ne]u32 = undefined;
    var ex_all: [n_layers][ne]Pager.ExpertRec = undefined;
    for (0..n_layers) |li| {
        for (0..ne) |e| {
            const va = gtt.va + (li * ne + e) * gap;
            @memset(gtt.host_ptr.?[(li * ne + e) * gap ..][0..512], @intCast(li * 16 + e + 1));
            // e0 resident, e1..e3 cold; layer 2 fully resident (no ring position).
            const resident = (e == 0) or (li == 2);
            e2s_all[li][e] = if (resident) @intCast(e) else NONE;
            ex_all[li][e] = mkRec(if (resident) 0 else va, 512);
        }
        const db = try dev.allocMem(0, 3 * one, .host_pinned);
        @memset(db.host_ptr.?[0 .. 3 * one], 0xCD);
        layers[li] = .{
            .geom = .{ .slot_stride_bytes = 512 },
            .slots = 1,
            .descs_buf = db,
            .initial_slot = &empty_u32,
            .eid_to_slot = &e2s_all[li],
            .slot_to_eid = &empty_u32,
            .slot_last_used = &empty_u64,
            .experts = &ex_all[li],
        };
    }
    var pager: Pager = undefined;
    _ = &empty_u32;
    _ = &empty_u64;
    pager.format = .hi2v6;
    pager.gtt_cold = true;
    pager.n_experts = ne;
    pager.layers = layers;
    pager.dev_idx = 0;

    var ring = (try RankRing.init(alloc, dev, &pager, .{ .lead = 2, .min_rows = 64, .lanes = lanes })).?;
    defer ring.deinit(null);
    try testing.expectEqual(@as(usize, 4), ring.n_pos);
    try testing.expectEqual(@as(i32, -1), ring.layer_pos[2]);
    if (lanes == 2) {
        try testing.expectEqual(@as(usize, 3), ring.segs[0].len);
        try testing.expectEqual(@as(usize, 2), ring.seg_split[0]);
    } else {
        try testing.expectEqual(@as(usize, 1), ring.segs[0].len);
    }

    const q = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };
    // Short chunk: ring stays off.
    try ring.beginStep(q, 16, ring.layer_pos.len, false);
    try testing.expect((try ring.enterLayer(q, 0)) == null);

    // Long chunk; layer 3 "skips" its leave (MoE not run) to test catch-up.
    try ring.beginStep(q, 4096, ring.layer_pos.len, false);
    for (0..n_layers) |li| {
        const d = try ring.enterLayer(q, li);
        if (li == 2) {
            try testing.expect(d == null);
            continue;
        }
        const descs = d orelse return error.TestUnexpectedResult;
        const p: usize = @intCast(ring.layer_pos[li]);
        // Cold expert 2's w1 descriptor points into the right ring slot, and
        // the bytes there are layer li's GTT bytes.
        const tbl: [*]const u8 = @ptrFromInt(descs.w1);
        var dd: abi.Hix2Hi2V6Desc = undefined;
        @memcpy(std.mem.asBytes(&dd), tbl[2 * DESC_SZ ..][0..DESC_SZ]);
        const slot_va = ring.ring_buf.va + (p % 2) * ring.slot_bytes;
        try testing.expectEqual(slot_va + 512 + 16, dd.codes_va);
        const ring_bytes: [*]const u8 = @ptrFromInt(slot_va + 512);
        try testing.expectEqual(@as(u8, @intCast(li * 16 + 2 + 1)), ring_bytes[100]);
        // Resident expert 0 entry is the pager's original (0xCD sentinel).
        try testing.expectEqual(@as(u8, 0xCD), tbl[3]);
        if (li != 3) try ring.leaveLayer(q, li);
    }
    try testing.expectEqual(@as(u64, 1), ring.stats.skipped_leaves);
    try testing.expectEqual(@as(u64, 4), ring.stats.layers_staged);
    // Next step drains and re-primes cleanly.
    try ring.beginStep(q, 4096, ring.layer_pos.len, false);
    try testing.expectEqual(@as(u64, 6), ring.stats.layers_staged);
    try ring.beginStep(q, 4096, 1, false);
    try testing.expect((try ring.enterLayer(q, 0)) != null);
    try ring.leaveLayer(q, 0);
    try testing.expect((try ring.enterLayer(q, 1)) == null);
    try testing.expectEqual(@as(u64, 7), ring.stats.layers_staged);
    // Graph capture: quiesce first, then a captured step submits nothing and stays off.
    try ring.quiesce(q);
    const steps_before = ring.stats.steps;
    try ring.beginStep(q, 4096, ring.layer_pos.len, true);
    try testing.expectEqual(steps_before, ring.stats.steps);
    try testing.expect(!ring.active);
    try testing.expect((try ring.enterLayer(q, 0)) == null);
}

test "prefill_ring: splitHalf balances bytes" {
    const segs = [_]hal.SdmaCopySeg{
        .{ .dst_va = 0, .src_va = 0, .nbytes = 100 },
        .{ .dst_va = 0, .src_va = 0, .nbytes = 100 },
        .{ .dst_va = 0, .src_va = 0, .nbytes = 100 },
        .{ .dst_va = 0, .src_va = 0, .nbytes = 100 },
    };
    try testing.expectEqual(@as(usize, 2), splitHalf(&segs));
    try testing.expectEqual(@as(usize, 1), splitHalf(segs[0..1]));
    try testing.expectEqual(@as(usize, 0), splitHalf(segs[0..0]));
}
