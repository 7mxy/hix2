const std = @import("std");
const builtin = @import("builtin");
const hal = @import("hal.zig");

/// AMD SDMA v5/v6 packet opcodes and constants for usermode KFD SDMA rings.
pub const OP_NOP: u32 = 0;
pub const OP_COPY: u32 = 1;
pub const SUB_OP_COPY_LINEAR: u32 = 0;
pub const OP_FENCE: u32 = 5;
pub const OP_TRAP: u32 = 6;
pub const OP_POLL_REGMEM: u32 = 8;
pub const OP_ATOMIC: u32 = 10;

pub const FENCE_UNCACHED: u32 = 3 << 16;
pub const POLL_FUNC_EQ: u32 = 3;
pub const POLL_MEM_BIT: u32 = 1 << 31;
pub const POLL_DEFAULT_INTERVAL: u16 = 10;
pub const POLL_RETRY_FOREVER: u16 = 0xfff;

/// Largest byte count a single SDMA COPY_LINEAR packet carries (~4 MiB - 32 B).
pub const MAX_COPY_BYTES: u64 = 0x3fffe0;
/// Link-gate yield cadence (1 MiB) so SDMA yields promptly around P2P/compute link holds.
pub const YIELD_CHUNK_BYTES: u64 = 1 << 20;
/// Default SDMA ring size (1 MiB = 262,144 dwords, power of 2).
pub const RING_BYTES: usize = 1 << 20;
pub const DOORBELL_PAGE_BYTES: usize = 8192;
/// Link-gate parity signal starting value: even initially, odd while a stream holds the link.
pub const GATE_START_VALUE: i64 = @as(i64, 1) << 62;
pub const ENDS_CAP: usize = 4096;
pub const DEFAULT_WAIT_TIMEOUT_NS: i128 = 5_000_000_000;

pub const AtomicOp = enum(u7) {
    swap = 4,
    cmpswap = 5,
    add = 10,
    sub = 11,
    inc = 14,
    dec = 15,
    fadd = 16,
    add64 = 36,
};

pub fn encodeNop() u32 {
    return OP_NOP;
}

pub fn encodeCopyLinear(dst_va: u64, src_va: u64, nbytes: u64) [7]u32 {
    std.debug.assert(nbytes >= 1 and nbytes <= MAX_COPY_BYTES);
    const count_m1: u32 = @intCast(nbytes - 1);
    return .{
        OP_COPY | (SUB_OP_COPY_LINEAR << 8),
        count_m1,
        0,
        @truncate(src_va),
        @truncate(src_va >> 32),
        @truncate(dst_va),
        @truncate(dst_va >> 32),
    };
}

pub fn encodeFence(addr: u64, data: u32) [4]u32 {
    return .{
        OP_FENCE | FENCE_UNCACHED,
        @truncate(addr),
        @truncate(addr >> 32),
        data,
    };
}

pub fn encodeTrap(int_ctx: u32) [2]u32 {
    return .{
        OP_TRAP,
        int_ctx & 0x0fff_ffff,
    };
}

pub fn encodePollRegMem(addr: u64, ref_val: u32, mask: u32, interval: u16, retry_count: u16) [6]u32 {
    return .{
        OP_POLL_REGMEM | (POLL_FUNC_EQ << 28) | POLL_MEM_BIT,
        @truncate(addr),
        @truncate(addr >> 32),
        ref_val,
        mask,
        @as(u32, interval) | (@as(u32, retry_count & 0xfff) << 16),
    };
}

pub fn encodeLinkGatePoll(gate_value_va: u64) [6]u32 {
    return encodePollRegMem(gate_value_va, 0, 1, POLL_DEFAULT_INTERVAL, POLL_RETRY_FOREVER);
}

pub fn encodeSignalWaitPoll(sig_value_va: u64) [6]u32 {
    return encodePollRegMem(sig_value_va, 0, 0xffff_ffff, POLL_DEFAULT_INTERVAL, POLL_RETRY_FOREVER);
}

pub fn encodeAtomic(
    addr: u64,
    op: AtomicOp,
    src_data: u64,
    cmp_data: u64,
    loop: bool,
    tmz: bool,
    loop_interval: u16,
) [8]u32 {
    return .{
        OP_ATOMIC | (@as(u32, @intFromBool(loop)) << 16) | (@as(u32, @intFromBool(tmz)) << 18) | (@as(u32, @backingInt(op)) << 25),
        @truncate(addr),
        @truncate(addr >> 32),
        @truncate(src_data),
        @truncate(src_data >> 32),
        @truncate(cmp_data),
        @truncate(cmp_data >> 32),
        @as(u32, loop_interval & 0x1fff),
    };
}

/// Appends `(dst_va, src_va, nbytes)` to `segs`, coalescing with the previous
/// segment when both destination and source ranges are contiguous.
pub fn appendCoalescedSeg(
    segs: *std.ArrayList(hal.SdmaCopySeg),
    allocator: std.mem.Allocator,
    dst_va: u64,
    src_va: u64,
    nbytes: u64,
) hal.Error!void {
    if (nbytes == 0) return;
    if (segs.items.len > 0) {
        const last = &segs.items[segs.items.len - 1];
        if (last.dst_va + last.nbytes == dst_va and last.src_va + last.nbytes == src_va) {
            last.nbytes += nbytes;
            return;
        }
    }
    segs.append(allocator, .{
        .dst_va = dst_va,
        .src_va = src_va,
        .nbytes = nbytes,
    }) catch return error.OutOfMemory;
}

pub const WaitHooks = struct {
    ctx: ?*anyopaque = null,
    isFaulted: ?*const fn (ctx: ?*anyopaque) bool = null,
    nowNs: ?*const fn (ctx: ?*anyopaque) i128 = null,
    nap: ?*const fn (ctx: ?*anyopaque) void = null,
};

pub const SubmitListOpts = struct {
    gate_value_va: u64 = 0,
    yield_on_gate: bool = false,
    yield_bytes: u64 = YIELD_CHUNK_BYTES,
    max_copy_bytes: u64 = MAX_COPY_BYTES,
};

/// Shared ring buffer state and packet submission engine for a KFD usermode SDMA queue.
/// Ring offsets (`w_bytes`, `rptr`, `wptr`, `doorbell`) are monotonic byte counters.
pub const RingState = struct {
    ring_dwords: []u32,
    rptr_ptr: *const volatile u64,
    wptr_ptr: *volatile u64,
    db_ptr: *volatile u64,
    fin_ptr: ?*const volatile u32 = null,
    fin_va: u64 = 0,
    w_bytes: u64 = 0,
    kicked_bytes: u64 = 0,
    seen_bytes: u64 = 0,
    lists: u32 = 0,
    ends: [ENDS_CAP]u64 = @splat(0),
    timeout_ns: i128 = DEFAULT_WAIT_TIMEOUT_NS,

    pub fn init(
        ring_dwords: []u32,
        rptr_ptr: *const volatile u64,
        wptr_ptr: *volatile u64,
        db_ptr: *volatile u64,
        fin_ptr: ?*const volatile u32,
        fin_va: u64,
    ) RingState {
        std.debug.assert(ring_dwords.len > 0 and std.math.isPowerOfTwo(ring_dwords.len));
        return .{
            .ring_dwords = ring_dwords,
            .rptr_ptr = rptr_ptr,
            .wptr_ptr = wptr_ptr,
            .db_ptr = db_ptr,
            .fin_ptr = fin_ptr,
            .fin_va = fin_va,
        };
    }

    pub inline fn ringBytes(self: *const RingState) u64 {
        return @as(u64, self.ring_dwords.len) * 4;
    }

    /// Returns a lower bound on bytes consumed by the SDMA engine, combining
    /// the written-back `rptr` with the last finished list's fence (`fin_ptr`)
    /// in case hardware `rptr` writeback lags behind completed lists.
    pub fn readBytes(self: *const RingState) u64 {
        var r = @atomicLoad(u64, @as(*const u64, @volatileCast(self.rptr_ptr)), .acquire);
        if (self.fin_ptr) |fp| {
            const k = @atomicLoad(u32, @as(*const u32, @volatileCast(fp)), .acquire);
            if (k != 0 and (self.lists -% k) < ENDS_CAP) {
                r = @max(r, self.ends[k % ENDS_CAP]);
            }
        }
        return @max(r, self.seen_bytes);
    }

    fn emitFinFenceIfFits(self: *RingState) void {
        if (self.fin_va == 0) return;
        const cap: u64 = self.ring_dwords.len;
        const at: usize = @intCast((self.w_bytes / 4) & (cap - 1));
        const pad: usize = if (at + 4 > cap) @intCast(cap - @as(u64, at)) else 0;
        const need: u64 = (@as(u64, pad) + 4) * 4;
        const rb = self.ringBytes();
        self.seen_bytes = self.readBytes();
        if (self.w_bytes + need - self.seen_bytes > rb) return;

        for (0..pad) |i| {
            self.ring_dwords[at + i] = encodeNop();
        }
        self.w_bytes += @as(u64, pad) * 4;
        const f_at: usize = @intCast((self.w_bytes / 4) & (cap - 1));
        const next_k: u32 = if (self.lists == std.math.maxInt(u32)) 1 else self.lists + 1;
        const fin_fence = encodeFence(self.fin_va, next_k);
        for (fin_fence, 0..) |word, i| {
            self.ring_dwords[f_at + i] = word;
        }
        self.w_bytes += 4 * 4;
        self.ends[next_k % ENDS_CAP] = self.w_bytes;
        self.lists = next_k;
    }

    /// Reserves space in the ring for `dw_len` dwords (emitting wrap NOPs if needed,
    /// kicking and waiting until room is available) and returns the wrap NOP count and write index.
    fn waitForDwordSpace(
        self: *RingState,
        dw_len: usize,
        hooks: WaitHooks,
        allow_mid_fin: bool,
    ) hal.Error!struct { at: usize, pad: usize } {
        const cap: u64 = self.ring_dwords.len;
        if (dw_len > cap) return error.OutOfMemory;

        self.seen_bytes = self.readBytes();
        var at: usize = @intCast((self.w_bytes / 4) & (cap - 1));
        var pad: usize = if (at + dw_len > cap) @intCast(cap - @as(u64, at)) else 0;
        var need: u64 = (@as(u64, pad) + dw_len) * 4;
        const rb = self.ringBytes();

        if (self.w_bytes + need - self.seen_bytes > rb) {
            if (self.w_bytes > self.kicked_bytes) {
                if (allow_mid_fin) self.emitFinFenceIfFits();
                self.kick();
                at = @intCast((self.w_bytes / 4) & (cap - 1));
                pad = if (at + dw_len > cap) @intCast(cap - @as(u64, at)) else 0;
                need = (@as(u64, pad) + dw_len) * 4;
            }
            const t0: i128 = if (hooks.nowNs) |now_fn| now_fn(hooks.ctx) else 0;
            while (true) {
                self.seen_bytes = self.readBytes();
                if (self.w_bytes + need - self.seen_bytes <= rb) break;
                if (hooks.isFaulted) |fault_fn| {
                    if (fault_fn(hooks.ctx)) return error.HipError;
                }
                if (hooks.nowNs) |now_fn| {
                    if (now_fn(hooks.ctx) - t0 >= self.timeout_ns) return error.Timeout;
                } else {
                    return error.Timeout;
                }
                if (hooks.nap) |nap_fn| {
                    nap_fn(hooks.ctx);
                } else {
                    std.atomic.spinLoopHint();
                }
            }
        }
        return .{ .at = at, .pad = pad };
    }

    fn emitTerminalFinFence(self: *RingState, hooks: WaitHooks) hal.Error!void {
        if (self.fin_va == 0) return;
        const slot = try self.waitForDwordSpace(4, hooks, false);
        const cap: u64 = self.ring_dwords.len;
        for (0..slot.pad) |i| {
            self.ring_dwords[slot.at + i] = encodeNop();
        }
        self.w_bytes += @as(u64, slot.pad) * 4;
        const f_at: usize = @intCast((self.w_bytes / 4) & (cap - 1));
        const next_k: u32 = if (self.lists == std.math.maxInt(u32)) 1 else self.lists + 1;
        const fin_fence = encodeFence(self.fin_va, next_k);
        for (fin_fence, 0..) |word, i| {
            self.ring_dwords[f_at + i] = word;
        }
        self.w_bytes += 4 * 4;
        self.ends[next_k % ENDS_CAP] = self.w_bytes;
        self.lists = next_k;
    }

    /// Writes `dw` dwords into the ring, padding the ring tail with single-dword
    /// NOPs so no packet ever straddles the wrap boundary.
    pub fn putDwords(self: *RingState, dw: []const u32, hooks: WaitHooks) hal.Error!void {
        if (dw.len == 0) return;
        const cap: u64 = self.ring_dwords.len;
        const slot = try self.waitForDwordSpace(dw.len, hooks, true);

        for (0..slot.pad) |i| {
            self.ring_dwords[slot.at + i] = encodeNop();
        }
        self.w_bytes += @as(u64, slot.pad) * 4;
        const at: usize = @intCast((self.w_bytes / 4) & (cap - 1));
        for (dw, 0..) |word, i| {
            self.ring_dwords[at + i] = word;
        }
        self.w_bytes += @as(u64, dw.len) * 4;
    }

    pub fn kick(self: *RingState) void {
        if (comptime builtin.cpu.arch == .x86_64) {
            asm volatile ("sfence" ::: .{ .memory = true });
        }
        @atomicStore(u64, @as(*u64, @volatileCast(self.wptr_ptr)), self.w_bytes, .release);
        if (comptime builtin.cpu.arch == .x86_64) {
            asm volatile ("sfence" ::: .{ .memory = true });
        }
        self.db_ptr.* = self.w_bytes;
        self.kicked_bytes = self.w_bytes;
    }

    /// Returns true if `submitList` with these parameters fits in the ring immediately
    /// without kicking mid-batch or blocking on `rptr`/`fin_ptr`.
    pub fn canFitListNonBlocking(
        self: *RingState,
        segs: []const hal.SdmaCopySeg,
        wait_sig_vas: []const u64,
        done_sig_va: u64,
        opts: SubmitListOpts,
    ) bool {
        const cap: u64 = self.ring_dwords.len;
        const rb = self.ringBytes();
        self.seen_bytes = self.readBytes();
        var sim_w = self.w_bytes;

        const simPut = struct {
            fn f(cur_w: *u64, seen: u64, cap_dw: u64, ring_b: u64, dw_len: usize) bool {
                if (dw_len > cap_dw) return false;
                const at: u64 = (cur_w.* / 4) & (cap_dw - 1);
                const pad: u64 = if (at + dw_len > cap_dw) cap_dw - at else 0;
                const need: u64 = (pad + dw_len) * 4;
                if (cur_w.* + need - seen > ring_b) return false;
                cur_w.* += need;
                return true;
            }
        }.f;

        for (wait_sig_vas) |wva| {
            if (wva != 0 and !simPut(&sim_w, self.seen_bytes, cap, rb, 6)) return false;
        }
        const yield = opts.yield_on_gate and opts.gate_value_va != 0;
        const raw_piece = if (yield) opts.yield_bytes else opts.max_copy_bytes;
        const piece: u64 = @min(@max(raw_piece, 1), MAX_COPY_BYTES);
        var since: u64 = piece;
        for (segs) |seg| {
            if (seg.nbytes == 0) continue;
            var off: u64 = 0;
            while (off < seg.nbytes) {
                if (yield and since >= piece) {
                    if (!simPut(&sim_w, self.seen_bytes, cap, rb, 6)) return false;
                    since = 0;
                }
                const budget = if (yield) piece - since else piece;
                const len = @min(budget, seg.nbytes - off);
                if (!simPut(&sim_w, self.seen_bytes, cap, rb, 7)) return false;
                off += len;
                since += len;
            }
        }
        if (done_sig_va != 0 and !simPut(&sim_w, self.seen_bytes, cap, rb, 4)) return false;
        if (self.fin_va != 0 and !simPut(&sim_w, self.seen_bytes, cap, rb, 4)) return false;
        return true;
    }

    /// Non-blocking variant of `submitList`: returns `error.WouldBlock` immediately
    /// without mutating ring state if the entire command list cannot fit right now.
    pub fn trySubmitList(
        self: *RingState,
        segs: []const hal.SdmaCopySeg,
        wait_sig_vas: []const u64,
        done_sig_va: u64,
        opts: SubmitListOpts,
    ) (hal.Error || error{WouldBlock})!void {
        if (!self.canFitListNonBlocking(segs, wait_sig_vas, done_sig_va, opts)) {
            return error.WouldBlock;
        }
        return self.submitList(segs, wait_sig_vas, done_sig_va, opts, .{});
    }

    /// Submits a complete SDMA command list: optional dependency signal polls,
    /// linear copy segments chunked at `1 MiB` (when link-gate yielding is enabled)
    /// with `POLL_REGMEM` link-gate checks, completion signal fence, list-number
    /// progress fence, and doorbell kick. Rolls back unkicked `w_bytes` cleanly on error.
    pub fn submitList(
        self: *RingState,
        segs: []const hal.SdmaCopySeg,
        wait_sig_vas: []const u64,
        done_sig_va: u64,
        opts: SubmitListOpts,
        hooks: WaitHooks,
    ) hal.Error!void {
        const saved_w = self.w_bytes;
        errdefer self.w_bytes = @max(saved_w, self.kicked_bytes);

        for (wait_sig_vas) |wva| {
            if (wva != 0) {
                const poll = encodeSignalWaitPoll(wva);
                try self.putDwords(&poll, hooks);
            }
        }

        const yield = opts.yield_on_gate and opts.gate_value_va != 0;
        const raw_piece = if (yield) opts.yield_bytes else opts.max_copy_bytes;
        const piece: u64 = @min(@max(raw_piece, 1), MAX_COPY_BYTES);
        const gate_pkt = if (yield) encodeLinkGatePoll(opts.gate_value_va) else undefined;
        var since: u64 = piece;

        for (segs) |seg| {
            if (seg.nbytes == 0) continue;
            var off: u64 = 0;
            while (off < seg.nbytes) {
                if (yield and since >= piece) {
                    try self.putDwords(&gate_pkt, hooks);
                    since = 0;
                }
                const budget = if (yield) piece - since else piece;
                const len = @min(budget, seg.nbytes - off);
                const cp = encodeCopyLinear(seg.dst_va + off, seg.src_va + off, len);
                try self.putDwords(&cp, hooks);
                off += len;
                since += len;
            }
        }

        if (done_sig_va != 0) {
            const done_fence = encodeFence(done_sig_va, 0);
            try self.putDwords(&done_fence, hooks);
        }

        if (self.fin_va != 0) {
            try self.emitTerminalFinFence(hooks);
        }

        self.kick();
    }
};

/// Maximum entries tracked per direction in `FullDuplexPair`.
pub const DUPLEX_MAX_INFLIGHT_CAP: usize = 64;
/// Default per-direction in-flight backpressure bound for full-duplex SDMA0/SDMA1.
pub const DEFAULT_DUPLEX_MAX_INFLIGHT: usize = 8;

/// Direction-to-engine binding for full-duplex dual-SDMA execution:
///   - `d2h` -> SDMA0 (`.bulk`): device-to-host eviction / KV offload / paging out
///   - `h2d` -> SDMA1 (`.prefetch`): host-to-device prefetch / KV reload / staging in
pub const DuplexDirection = enum(u1) {
    d2h = 0,
    h2d = 1,

    pub fn lane(self: DuplexDirection) hal.SdmaLane {
        return switch (self) {
            .d2h => .bulk,
            .h2d => .prefetch,
        };
    }

    pub inline fn index(self: DuplexDirection) usize {
        return @backingInt(self);
    }
};

pub const DuplexError = hal.Error || error{
    InvalidBackpressure,
    BackpressureFull,
    SignalMissing,
    InvalidTicket,
};

pub const DuplexCopyReq = struct {
    segs: []const hal.SdmaCopySeg,
    wait_sig_vas: []const u64 = &.{},
    done_sig_va: u64 = 0,
    done_sig_ptr: ?*volatile i64 = null,
    opts: SubmitListOpts = .{},
};

pub const DuplexPairResult = struct {
    d2h_ticket: ?u64 = null,
    h2d_ticket: ?u64 = null,
    d2h_err: ?DuplexError = null,
    h2d_err: ?DuplexError = null,
};

const DuplexInflightSlot = struct {
    ticket: u64 = 0,
    end_w_bytes: u64 = 0,
    done_sig_ptr: ?*const volatile i64 = null,
    nbytes: u64 = 0,
    active: bool = false,
};

const DuplexLaneState = struct {
    slots: [DUPLEX_MAX_INFLIGHT_CAP]DuplexInflightSlot = @splat(.{}),
    head: usize = 0,
    tail: usize = 0,
    in_flight: usize = 0,
    next_ticket: u64 = 1,
    retired_ticket: u64 = 0,
    submitted_total: u64 = 0,
    completed_total: u64 = 0,
    bytes_total: u64 = 0,

    fn slotDone(ring: *const RingState, s: DuplexInflightSlot) bool {
        if (!s.active) return true;
        if (s.done_sig_ptr) |sp| {
            return @atomicLoad(i64, @as(*const i64, @volatileCast(sp)), .acquire) == 0;
        }
        return ring.readBytes() >= s.end_w_bytes;
    }

    fn reclaim(self: *DuplexLaneState, ring: *const RingState) usize {
        var retired: usize = 0;
        while (self.in_flight > 0) {
            const s = self.slots[self.head];
            if (!slotDone(ring, s)) break;
            self.slots[self.head] = .{};
            self.head = (self.head + 1) % DUPLEX_MAX_INFLIGHT_CAP;
            self.in_flight -= 1;
            self.retired_ticket = s.ticket;
            self.completed_total += 1;
            retired += 1;
        }
        return retired;
    }
};

/// Full-duplex SDMA0 (D2H) + SDMA1 (H2D) pairing state with bounded per-lane
/// backpressure and independent FIFO completion ticket tracking.
///
/// Deadlock-freedom invariants:
///   - `d2h` (`SDMA0`) and `h2d` (`SDMA1`) track independent rings and tickets;
///     backpressure on one engine never stalls the opposite engine when distinct.
///   - If both pointers alias (single-engine fallback), `isFullDuplex()` returns
///     false while per-direction ticket tracking and backpressure remain isolated.
///   - `submitPair()` kicks `d2h` then `h2d` without waiting between them, and
///     always preserves the ticket of a succeeded lane if the peer lane errors.
pub const FullDuplexPair = struct {
    rings: [2]*RingState,
    lanes: [2]DuplexLaneState = .{ .{}, .{} },
    max_inflight: usize,

    pub fn init(
        d2h_ring: *RingState,
        h2d_ring: *RingState,
        max_inflight: usize,
    ) DuplexError!FullDuplexPair {
        if (max_inflight == 0 or max_inflight > DUPLEX_MAX_INFLIGHT_CAP) {
            return error.InvalidBackpressure;
        }
        return .{
            .rings = .{ d2h_ring, h2d_ring },
            .max_inflight = max_inflight,
        };
    }

    pub inline fn isFullDuplex(self: *const FullDuplexPair) bool {
        return self.rings[0] != self.rings[1];
    }

    pub inline fn inFlight(self: *const FullDuplexPair, dir: DuplexDirection) usize {
        return self.lanes[dir.index()].in_flight;
    }

    pub inline fn retiredTicket(self: *const FullDuplexPair, dir: DuplexDirection) u64 {
        return self.lanes[dir.index()].retired_ticket;
    }

    pub inline fn completedTotal(self: *const FullDuplexPair, dir: DuplexDirection) u64 {
        return self.lanes[dir.index()].completed_total;
    }

    pub inline fn bytesTotal(self: *const FullDuplexPair, dir: DuplexDirection) u64 {
        return self.lanes[dir.index()].bytes_total;
    }

    pub fn reclaim(self: *FullDuplexPair, dir: DuplexDirection) usize {
        const idx = dir.index();
        return self.lanes[idx].reclaim(self.rings[idx]);
    }

    fn waitForBackpressure(self: *FullDuplexPair, dir: DuplexDirection, hooks: WaitHooks) DuplexError!void {
        const idx = dir.index();
        const ring = self.rings[idx];
        const lane = &self.lanes[idx];
        if (lane.reclaim(ring) > 0 or lane.in_flight < self.max_inflight) return;

        const t0: i128 = if (hooks.nowNs) |now_fn| now_fn(hooks.ctx) else 0;
        while (lane.in_flight >= self.max_inflight) {
            _ = lane.reclaim(ring);
            if (lane.in_flight < self.max_inflight) return;
            if (hooks.isFaulted) |fault_fn| {
                if (fault_fn(hooks.ctx)) return error.HipError;
            }
            if (hooks.nowNs) |now_fn| {
                if (now_fn(hooks.ctx) - t0 >= ring.timeout_ns) return error.Timeout;
            } else {
                return error.Timeout;
            }
            if (hooks.nap) |nap_fn| {
                nap_fn(hooks.ctx);
            } else {
                std.atomic.spinLoopHint();
            }
        }
    }

    pub fn trySubmitDir(
        self: *FullDuplexPair,
        dir: DuplexDirection,
        req: DuplexCopyReq,
        hooks: WaitHooks,
    ) DuplexError!u64 {
        if (req.done_sig_ptr != null and req.done_sig_va == 0) return error.SignalMissing;
        const idx = dir.index();
        const ring = self.rings[idx];
        const lane = &self.lanes[idx];
        _ = lane.reclaim(ring);
        if (lane.in_flight >= self.max_inflight) return error.BackpressureFull;
        return self.commitDir(dir, req, hooks);
    }

    pub fn submitDir(
        self: *FullDuplexPair,
        dir: DuplexDirection,
        req: DuplexCopyReq,
        hooks: WaitHooks,
    ) DuplexError!u64 {
        if (req.done_sig_ptr != null and req.done_sig_va == 0) return error.SignalMissing;
        try self.waitForBackpressure(dir, hooks);
        return self.commitDir(dir, req, hooks);
    }

    fn commitDir(
        self: *FullDuplexPair,
        dir: DuplexDirection,
        req: DuplexCopyReq,
        hooks: WaitHooks,
    ) DuplexError!u64 {
        const idx = dir.index();
        const ring = self.rings[idx];
        const lane = &self.lanes[idx];

        if (req.done_sig_ptr) |sp| {
            @atomicStore(i64, @as(*i64, @volatileCast(sp)), 1, .release);
        }
        errdefer if (req.done_sig_ptr) |sp| {
            @atomicStore(i64, @as(*i64, @volatileCast(sp)), 0, .release);
        };

        try ring.submitList(req.segs, req.wait_sig_vas, req.done_sig_va, req.opts, hooks);

        var total_bytes: u64 = 0;
        for (req.segs) |seg| total_bytes +%= seg.nbytes;

        const ticket = lane.next_ticket;
        lane.next_ticket += 1;
        lane.slots[lane.tail] = .{
            .ticket = ticket,
            .end_w_bytes = ring.w_bytes,
            .done_sig_ptr = if (req.done_sig_ptr) |sp| sp else null,
            .nbytes = total_bytes,
            .active = true,
        };
        lane.tail = (lane.tail + 1) % DUPLEX_MAX_INFLIGHT_CAP;
        lane.in_flight += 1;
        lane.submitted_total += 1;
        lane.bytes_total +%= total_bytes;
        return ticket;
    }

    fn tryCommitDir(
        self: *FullDuplexPair,
        dir: DuplexDirection,
        req: DuplexCopyReq,
    ) (DuplexError || error{WouldBlock})!u64 {
        const idx = dir.index();
        const ring = self.rings[idx];
        if (!ring.canFitListNonBlocking(req.segs, req.wait_sig_vas, req.done_sig_va, req.opts)) {
            return error.WouldBlock;
        }
        return self.commitDir(dir, req, .{});
    }

    /// Concurrently kicks D2H (SDMA0) and H2D (SDMA1) non-blockingly so a full/backpressured
    /// ring on SDMA0 never stalls kicking SDMA1.
    pub fn submitPair(
        self: *FullDuplexPair,
        d2h_req: ?DuplexCopyReq,
        h2d_req: ?DuplexCopyReq,
        hooks: WaitHooks,
    ) DuplexPairResult {
        _ = hooks;
        var res: DuplexPairResult = .{};
        if (d2h_req) |req| {
            if (req.done_sig_ptr != null and req.done_sig_va == 0) {
                res.d2h_err = error.SignalMissing;
            } else {
                _ = self.lanes[0].reclaim(self.rings[0]);
                if (self.lanes[0].in_flight >= self.max_inflight) {
                    res.d2h_err = error.BackpressureFull;
                } else if (self.tryCommitDir(.d2h, req)) |t| {
                    res.d2h_ticket = t;
                } else |err| {
                    res.d2h_err = if (err == error.WouldBlock) error.BackpressureFull else @errorCast(err);
                }
            }
        }
        if (h2d_req) |req| {
            if (req.done_sig_ptr != null and req.done_sig_va == 0) {
                res.h2d_err = error.SignalMissing;
            } else {
                _ = self.lanes[1].reclaim(self.rings[1]);
                if (self.lanes[1].in_flight >= self.max_inflight) {
                    res.h2d_err = error.BackpressureFull;
                } else if (self.tryCommitDir(.h2d, req)) |t| {
                    res.h2d_ticket = t;
                } else |err| {
                    res.h2d_err = if (err == error.WouldBlock) error.BackpressureFull else @errorCast(err);
                }
            }
        }
        return res;
    }

    pub fn waitTicket(
        self: *FullDuplexPair,
        dir: DuplexDirection,
        ticket: u64,
        hooks: WaitHooks,
    ) DuplexError!void {
        if (ticket == 0) return;
        const idx = dir.index();
        const ring = self.rings[idx];
        const lane = &self.lanes[idx];
        if (ticket >= lane.next_ticket) return error.InvalidTicket;
        if (ticket <= lane.retired_ticket) return;

        const t0: i128 = if (hooks.nowNs) |now_fn| now_fn(hooks.ctx) else 0;
        while (true) {
            _ = lane.reclaim(ring);
            if (ticket <= lane.retired_ticket) return;
            if (hooks.isFaulted) |fault_fn| {
                if (fault_fn(hooks.ctx)) return error.HipError;
            }
            if (hooks.nowNs) |now_fn| {
                if (now_fn(hooks.ctx) - t0 >= ring.timeout_ns) return error.Timeout;
            } else {
                return error.Timeout;
            }
            if (hooks.nap) |nap_fn| {
                nap_fn(hooks.ctx);
            } else {
                std.atomic.spinLoopHint();
            }
        }
    }

    pub fn waitAll(self: *FullDuplexPair, hooks: WaitHooks) DuplexError!void {
        if (self.lanes[0].next_ticket > 1) {
            try self.waitTicket(.d2h, self.lanes[0].next_ticket - 1, hooks);
        }
        if (self.lanes[1].next_ticket > 1) {
            try self.waitTicket(.h2d, self.lanes[1].next_ticket - 1, hooks);
        }
    }
};

// ===========================================================================
// Host Unit Tests
// ===========================================================================

test "SDMA packet encoders match Navi21/RDNA3 hardware layout" {
    try std.testing.expectEqual(@as(u32, 0), encodeNop());

    const cp = encodeCopyLinear(0x1122_3344_5566_7788, 0xAABB_CCDD_EEFF_0011, 4096);
    try std.testing.expectEqual(@as(u32, 1), cp[0]);
    try std.testing.expectEqual(@as(u32, 4095), cp[1]);
    try std.testing.expectEqual(@as(u32, 0), cp[2]);
    try std.testing.expectEqual(@as(u32, 0xEEFF_0011), cp[3]);
    try std.testing.expectEqual(@as(u32, 0xAABB_CCDD), cp[4]);
    try std.testing.expectEqual(@as(u32, 0x5566_7788), cp[5]);
    try std.testing.expectEqual(@as(u32, 0x1122_3344), cp[6]);

    const f = encodeFence(0xDEAD_BEEF_CAFE_BABE, 42);
    try std.testing.expectEqual(@as(u32, 5 | (3 << 16)), f[0]);
    try std.testing.expectEqual(@as(u32, 0xCAFE_BABE), f[1]);
    try std.testing.expectEqual(@as(u32, 0xDEAD_BEEF), f[2]);
    try std.testing.expectEqual(@as(u32, 42), f[3]);

    const tr = encodeTrap(0x1234_5678);
    try std.testing.expectEqual(@as(u32, 6), tr[0]);
    try std.testing.expectEqual(@as(u32, 0x0234_5678), tr[1]);

    const gp = encodeLinkGatePoll(0x1000_0000_0000_2008);
    try std.testing.expectEqual(@as(u32, 8 | (3 << 28) | (1 << 31)), gp[0]);
    try std.testing.expectEqual(@as(u32, 0x0000_2008), gp[1]);
    try std.testing.expectEqual(@as(u32, 0x1000_0000), gp[2]);
    try std.testing.expectEqual(@as(u32, 0), gp[3]);
    try std.testing.expectEqual(@as(u32, 1), gp[4]);
    try std.testing.expectEqual(@as(u32, 10 | (0xfff << 16)), gp[5]);

    const sp = encodeSignalWaitPoll(0x1000_0000_0000_3008);
    try std.testing.expectEqual(@as(u32, 0xffff_ffff), sp[4]);

    const at = encodeAtomic(0x1234_5678_9ABC_DEF0, .add64, 0x1122_3344_5566_7788, 0x99, true, false, 16);
    try std.testing.expectEqual(@as(u32, 10 | (1 << 16) | (@as(u32, 36) << 25)), at[0]);
    try std.testing.expectEqual(@as(u32, 0x9ABC_DEF0), at[1]);
    try std.testing.expectEqual(@as(u32, 0x1234_5678), at[2]);
    try std.testing.expectEqual(@as(u32, 0x5566_7788), at[3]);
    try std.testing.expectEqual(@as(u32, 0x1122_3344), at[4]);
    try std.testing.expectEqual(@as(u32, 0x99), at[5]);
    try std.testing.expectEqual(@as(u32, 0), at[6]);
    try std.testing.expectEqual(@as(u32, 16), at[7]);
}

test "appendCoalescedSeg merges adjacent linear spans and keeps gaps separate" {
    const alloc = std.testing.allocator;
    var segs = std.ArrayList(hal.SdmaCopySeg).empty;
    defer segs.deinit(alloc);

    try appendCoalescedSeg(&segs, alloc, 0x1000, 0x8000, 0);
    try std.testing.expectEqual(@as(usize, 0), segs.items.len);

    try appendCoalescedSeg(&segs, alloc, 0x1000, 0x8000, 4096);
    try appendCoalescedSeg(&segs, alloc, 0x2000, 0x9000, 4096);
    try appendCoalescedSeg(&segs, alloc, 0x3000, 0xB000, 4096); // gap in src
    try appendCoalescedSeg(&segs, alloc, 0x4000, 0xC000, 8192);

    try std.testing.expectEqual(@as(usize, 2), segs.items.len);
    try std.testing.expectEqual(@as(u64, 8192), segs.items[0].nbytes);
    try std.testing.expectEqual(@as(u64, 0x3000), segs.items[1].dst_va);
    try std.testing.expectEqual(@as(u64, 12288), segs.items[1].nbytes);
}

test "RingState.submitList splits at 1 MiB with link-gate POLL_REGMEM and kicks doorbell" {
    var ring_buf: [1024]u32 = @splat(0xDEAD_BEEF);
    var rptr: u64 = 0;
    var wptr: u64 = 0;
    var db: u64 = 0;
    var fin: u32 = 0;

    var rs = RingState.init(&ring_buf, &rptr, &wptr, &db, &fin, 0x9000_0000);
    const segs = [_]hal.SdmaCopySeg{
        .{ .dst_va = 0x2000_0000, .src_va = 0x1000_0000, .nbytes = (2 << 20) + 512 * 1024 }, // 2.5 MiB -> 3 chunks (1M, 1M, 512K)
    };
    const waits = [_]u64{0x8000_0008};
    try rs.submitList(&segs, &waits, 0x7000_0008, .{
        .gate_value_va = 0x6000_0008,
        .yield_on_gate = true,
    }, .{});

    // Expected dwords:
    // 1 wait poll (6) + 3 * (gate poll 6 + copy 7) + done fence (4) + fin fence (4) = 6 + 39 + 4 + 4 = 53 dwords = 212 bytes
    try std.testing.expectEqual(@as(u64, 53 * 4), rs.w_bytes);
    try std.testing.expectEqual(rs.w_bytes, wptr);
    try std.testing.expectEqual(rs.w_bytes, db);
    try std.testing.expectEqual(@as(u32, 1), rs.lists);
    try std.testing.expectEqual(rs.w_bytes, rs.ends[1]);

    // Verify packet sequence in ring_buf
    // [0..6]: wait_sig poll
    try std.testing.expectEqual(OP_POLL_REGMEM | (POLL_FUNC_EQ << 28) | POLL_MEM_BIT, ring_buf[0]);
    try std.testing.expectEqual(@as(u32, 0x8000_0008), ring_buf[1]);
    try std.testing.expectEqual(@as(u32, 0xffff_ffff), ring_buf[4]);

    // [6..12]: gate poll #1, [12..19]: copy #1 (1 MiB)
    try std.testing.expectEqual(@as(u32, 0x6000_0008), ring_buf[7]);
    try std.testing.expectEqual(@as(u32, 1), ring_buf[10]); // mask = 1
    try std.testing.expectEqual(OP_COPY, ring_buf[12]);
    try std.testing.expectEqual(@as(u32, (1 << 20) - 1), ring_buf[13]);

    // [19..25]: gate poll #2, [25..32]: copy #2 (1 MiB at +1 MiB)
    try std.testing.expectEqual(@as(u32, 0x6000_0008), ring_buf[20]);
    try std.testing.expectEqual(OP_COPY, ring_buf[25]);
    try std.testing.expectEqual(@as(u32, 0x1010_0000), ring_buf[28]);
    try std.testing.expectEqual(@as(u32, 0x2010_0000), ring_buf[30]);

    // [32..38]: gate poll #3, [38..45]: copy #3 (512 KiB at +2 MiB)
    try std.testing.expectEqual(@as(u32, 0x6000_0008), ring_buf[33]);
    try std.testing.expectEqual(OP_COPY, ring_buf[38]);
    try std.testing.expectEqual(@as(u32, 512 * 1024 - 1), ring_buf[39]);

    // [45..49]: done_sig fence (0), [49..53]: fin_sig fence (1)
    try std.testing.expectEqual(OP_FENCE | FENCE_UNCACHED, ring_buf[45]);
    try std.testing.expectEqual(@as(u32, 0x7000_0008), ring_buf[46]);
    try std.testing.expectEqual(@as(u32, 0), ring_buf[48]);
    try std.testing.expectEqual(OP_FENCE | FENCE_UNCACHED, ring_buf[49]);
    try std.testing.expectEqual(@as(u32, 0x9000_0000), ring_buf[50]);
    try std.testing.expectEqual(@as(u32, 1), ring_buf[52]);
}

test "RingState skips gate checks when yield_on_gate=false and coalesces small segs across 1 MiB threshold" {
    var ring_buf: [1024]u32 = @splat(0);
    var rptr: u64 = 0;
    var wptr: u64 = 0;
    var db: u64 = 0;

    // 1. yield_on_gate=false -> no gate polls even for 2 MiB
    var rs = RingState.init(&ring_buf, &rptr, &wptr, &db, null, 0);
    const big = [_]hal.SdmaCopySeg{.{ .dst_va = 0x2000, .src_va = 0x1000, .nbytes = 2 << 20 }};
    try rs.submitList(&big, &.{}, 0x5000, .{ .gate_value_va = 0x6000, .yield_on_gate = false }, .{});
    // 1 copy (7) + 1 done fence (4) = 11 dwords
    try std.testing.expectEqual(@as(u64, 11 * 4), rs.w_bytes);

    // 2. yield_on_gate=true with two 512 KiB segs + one 256 KiB seg:
    // seg 0 (512K): gate #1 (6) + copy (7) -> since = 512K
    // seg 1 (512K): since < 1M -> no extra gate, copy (7) -> since = 1M
    // seg 2 (256K): since >= 1M -> gate #2 (6) + copy (7)
    // + done fence (4) = 37 dwords
    var rptr2: u64 = 0;
    var wptr2: u64 = 0;
    var db2: u64 = 0;
    var rs2 = RingState.init(&ring_buf, &rptr2, &wptr2, &db2, null, 0);
    const smalls = [_]hal.SdmaCopySeg{
        .{ .dst_va = 0x2000, .src_va = 0x1000, .nbytes = 512 * 1024 },
        .{ .dst_va = 0x200000, .src_va = 0x100000, .nbytes = 512 * 1024 },
        .{ .dst_va = 0x400000, .src_va = 0x300000, .nbytes = 256 * 1024 },
    };
    try rs2.submitList(&smalls, &.{}, 0x5000, .{ .gate_value_va = 0x6000, .yield_on_gate = true }, .{});
    try std.testing.expectEqual(@as(u64, 37 * 4), rs2.w_bytes);
}

test "RingState caps copy segments at remaining link-gate budget before splitting" {
    var ring_buf: [1024]u32 = @splat(0);
    var rptr: u64 = 0;
    var wptr: u64 = 0;
    var db: u64 = 0;
    var rs = RingState.init(&ring_buf, &rptr, &wptr, &db, null, 0);

    // seg 0 (512 KiB): gate #1 (6) + copy (7) -> since = 512 KiB
    // seg 1 (1 MiB): remaining budget is 512 KiB -> copy #2 (7, 512 KiB),
    //   then since == 1 MiB -> gate #2 (6) + copy #3 (7, remaining 512 KiB at +512 KiB)
    // + done fence (4) = 37 dwords total, never >1 MiB between link-gate polls.
    const segs = [_]hal.SdmaCopySeg{
        .{ .dst_va = 0x2000, .src_va = 0x1000, .nbytes = 512 * 1024 },
        .{ .dst_va = 0x200000, .src_va = 0x100000, .nbytes = 1024 * 1024 },
    };
    try rs.submitList(&segs, &.{}, 0x5000, .{ .gate_value_va = 0x6000, .yield_on_gate = true }, .{});
    try std.testing.expectEqual(@as(u64, 37 * 4), rs.w_bytes);

    // Copy #1: 512 KiB
    try std.testing.expectEqual(OP_COPY, ring_buf[6]);
    try std.testing.expectEqual(@as(u32, 512 * 1024 - 1), ring_buf[7]);

    // Copy #2 (first 512 KiB of seg 1)
    try std.testing.expectEqual(OP_COPY, ring_buf[13]);
    try std.testing.expectEqual(@as(u32, 512 * 1024 - 1), ring_buf[14]);
    try std.testing.expectEqual(@as(u32, 0x100000), ring_buf[16]);
    try std.testing.expectEqual(@as(u32, 0x200000), ring_buf[18]);

    // Gate #2 at [20..26], then Copy #3 (second 512 KiB of seg 1)
    try std.testing.expectEqual(@as(u32, 0x6000), ring_buf[21]);
    try std.testing.expectEqual(OP_COPY, ring_buf[26]);
    try std.testing.expectEqual(@as(u32, 512 * 1024 - 1), ring_buf[27]);
    try std.testing.expectEqual(@as(u32, 0x180000), ring_buf[29]);
    try std.testing.expectEqual(@as(u32, 0x280000), ring_buf[31]);
}

test "RingState pads ring end with NOPs, trusts fin_ptr over stale rptr, and rolls back on timeout" {
    var ring_buf: [16]u32 = @splat(0xAAAA_AAAA); // 64 bytes total
    var rptr: u64 = 0;
    var wptr: u64 = 0;
    var db: u64 = 0;
    var fin: u32 = 0;

    var rs = RingState.init(&ring_buf, &rptr, &wptr, &db, &fin, 0x9000);

    // List 1: 1 copy (7) + fin fence (4) = 11 dwords (44 bytes). 5 dwords remain at tail.
    const seg1 = [_]hal.SdmaCopySeg{.{ .dst_va = 0x2000, .src_va = 0x1000, .nbytes = 64 }};
    try rs.submitList(&seg1, &.{}, 0, .{}, .{});
    try std.testing.expectEqual(@as(u64, 44), rs.w_bytes);
    try std.testing.expectEqual(@as(u32, 1), rs.lists);

    // Simulate stale rptr (still 0!), but engine completed list 1 via fin = 1.
    fin = 1;
    try std.testing.expectEqual(@as(u64, 44), rs.readBytes());

    // List 2: 1 copy (7) + fin fence (4) = 11 dwords. Needs 5 NOP pads + 11 dwords = 16 dwords (64 bytes).
    // Because fin=1 advanced readBytes() to 44, (44 + 64 - 44 == 64 <= 64) fits!
    try rs.submitList(&seg1, &.{}, 0, .{}, .{});
    try std.testing.expectEqual(@as(u64, 44 + 5 * 4 + 11 * 4), rs.w_bytes);
    // Tail slots [11..16] must be padded with NOP (0)
    for (11..16) |idx| {
        try std.testing.expectEqual(@as(u32, 0), ring_buf[idx]);
    }
    // Copy #2 starts at slot 0 after wrap
    try std.testing.expectEqual(OP_COPY, ring_buf[0]);
    try std.testing.expectEqual(@as(u32, 2), rs.lists);

    // Now ring is full (w_bytes=108, readBytes()=44, 64 bytes used). Submitting list 3 without advancing fin/rptr must time out and roll back!
    const saved_w = rs.w_bytes;
    const saved_db = db;
    const saved_lists = rs.lists;
    try std.testing.expectError(error.Timeout, rs.submitList(&seg1, &.{}, 0, .{}, .{}));
    try std.testing.expectEqual(saved_w, rs.w_bytes);
    try std.testing.expectEqual(saved_db, db);
    try std.testing.expectEqual(saved_lists, rs.lists);
}

test "RingState kicks partial batches before waiting when batch exceeds ring capacity" {
    var ring_buf: [32]u32 = @splat(0); // 128 bytes total
    var rptr: u64 = 0;
    var wptr: u64 = 0;
    var db: u64 = 0;
    var fin: u32 = 0;

    var rs = RingState.init(&ring_buf, &rptr, &wptr, &db, &fin, 0x9000);

    const SimCtx = struct {
        rs: *RingState,
        rptr: *u64,
        wptr: *const u64,
        db: *const u64,
        fin: *u32,
        mid_kicks: u32 = 0,
        last_db: u64 = 0,
        tick: i128 = 0,

        fn now(ptr: ?*anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ptr.?));
            self.tick += 1;
            return self.tick * 1_000_000;
        }

        fn nap(ptr: ?*anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ptr.?));
            const cur_db = self.db.*;
            if (cur_db > self.last_db) {
                self.mid_kicks += 1;
                self.last_db = cur_db;
                self.rptr.* = self.wptr.*;
                self.fin.* = self.rs.lists;
            }
        }
    };
    var ctx = SimCtx{ .rs = &rs, .rptr = &rptr, .wptr = &wptr, .db = &db, .fin = &fin };

    // 6 segments * 7 dwords = 42 dwords > 32-dword ring -> requires mid-batch kick + drain.
    const segs = [_]hal.SdmaCopySeg{
        .{ .dst_va = 0x2000, .src_va = 0x1000, .nbytes = 4096 },
        .{ .dst_va = 0x4000, .src_va = 0x3000, .nbytes = 4096 },
        .{ .dst_va = 0x6000, .src_va = 0x5000, .nbytes = 4096 },
        .{ .dst_va = 0x8000, .src_va = 0x7000, .nbytes = 4096 },
        .{ .dst_va = 0xA000, .src_va = 0x9000, .nbytes = 4096 },
        .{ .dst_va = 0xC000, .src_va = 0xB000, .nbytes = 4096 },
    };
    try rs.submitList(&segs, &.{}, 0x5000, .{}, .{ .ctx = &ctx, .nowNs = SimCtx.now, .nap = SimCtx.nap });
    try std.testing.expect(ctx.mid_kicks >= 1);
    try std.testing.expectEqual(rs.w_bytes, rs.kicked_bytes);
    try std.testing.expectEqual(rs.w_bytes, db);
    try std.testing.expect(rs.w_bytes > 128);
}

test "RingState terminal fin_fence does not collide with mid-batch fin_fence IDs" {
    var ring_buf: [32]u32 = @splat(0);
    var rptr: u64 = 0;
    var wptr: u64 = 0;
    var db: u64 = 0;
    var fin: u32 = 0;
    var rs = RingState.init(&ring_buf, &rptr, &wptr, &db, &fin, 0x9000);

    const SimCtx = struct {
        rs: *RingState,
        rptr: *u64,
        wptr: *const u64,
        db: *const u64,
        fin: *u32,
        fences_seen: [8]u32 = @splat(0),
        fence_cnt: usize = 0,
        last_db: u64 = 0,
        tick: i128 = 0,

        fn now(ptr: ?*anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ptr.?));
            self.tick += 1;
            return self.tick * 1_000_000;
        }

        fn nap(ptr: ?*anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ptr.?));
            if (self.db.* > self.last_db) {
                self.last_db = self.db.*;
                self.rptr.* = self.wptr.*;
                self.fin.* = self.rs.lists;
                if (self.rs.lists != 0 and self.fence_cnt < self.fences_seen.len) {
                    self.fences_seen[self.fence_cnt] = self.rs.lists;
                    self.fence_cnt += 1;
                }
            }
        }
    };
    var ctx = SimCtx{ .rs = &rs, .rptr = &rptr, .wptr = &wptr, .db = &db, .fin = &fin };

    // 4 segments * 7 dwords = 28 dwords -> 4 dwords remain, then done_sig (4 dwords) fills [28..32],
    // forcing terminal fin_fence to wait & wrap around a full ring.
    const segs = [_]hal.SdmaCopySeg{
        .{ .dst_va = 0x2000, .src_va = 0x1000, .nbytes = 4096 },
        .{ .dst_va = 0x4000, .src_va = 0x3000, .nbytes = 4096 },
        .{ .dst_va = 0x6000, .src_va = 0x5000, .nbytes = 4096 },
        .{ .dst_va = 0x8000, .src_va = 0x7000, .nbytes = 4096 },
    };
    try rs.submitList(&segs, &.{}, 0x5000, .{}, .{ .ctx = &ctx, .nowNs = SimCtx.now, .nap = SimCtx.nap });
    try std.testing.expectEqual(@as(u32, 1), rs.lists);
    try std.testing.expectEqual(rs.w_bytes, rs.ends[1]);
    try std.testing.expect(rs.w_bytes == rs.kicked_bytes);
}

test "FullDuplexPair pairs SDMA0 D2H and SDMA1 H2D concurrently with independent backpressure and tickets" {
    var d2h_buf: [256]u32 = @splat(0);
    var h2d_buf: [256]u32 = @splat(0);
    var d2h_rptr: u64 = 0;
    var d2h_wptr: u64 = 0;
    var d2h_db: u64 = 0;
    var d2h_fin: u32 = 0;
    var h2d_rptr: u64 = 0;
    var h2d_wptr: u64 = 0;
    var h2d_db: u64 = 0;
    var h2d_fin: u32 = 0;

    var d2h_ring = RingState.init(&d2h_buf, &d2h_rptr, &d2h_wptr, &d2h_db, &d2h_fin, 0x9000);
    var h2d_ring = RingState.init(&h2d_buf, &h2d_rptr, &h2d_wptr, &h2d_db, &h2d_fin, 0xA000);

    try std.testing.expectError(error.InvalidBackpressure, FullDuplexPair.init(&d2h_ring, &h2d_ring, 0));
    try std.testing.expectError(
        error.InvalidBackpressure,
        FullDuplexPair.init(&d2h_ring, &h2d_ring, DUPLEX_MAX_INFLIGHT_CAP + 1),
    );

    var pair = try FullDuplexPair.init(&d2h_ring, &h2d_ring, 2);
    try std.testing.expect(pair.isFullDuplex());
    try std.testing.expectEqual(hal.SdmaLane.bulk, DuplexDirection.d2h.lane());
    try std.testing.expectEqual(hal.SdmaLane.prefetch, DuplexDirection.h2d.lane());

    // Signal missing check: done_sig_ptr without done_sig_va fails closed.
    var bad_sig: i64 = 0;
    const seg_d2h = [_]hal.SdmaCopySeg{.{ .dst_va = 0x1000, .src_va = 0x8000, .nbytes = 4096 }};
    const seg_h2d = [_]hal.SdmaCopySeg{.{ .dst_va = 0x9000, .src_va = 0x2000, .nbytes = 8192 }};
    try std.testing.expectError(
        error.SignalMissing,
        pair.trySubmitDir(.d2h, .{ .segs = &seg_d2h, .done_sig_ptr = &bad_sig }, .{}),
    );

    var d2h_s1: i64 = 0;
    var d2h_s2: i64 = 0;
    var h2d_s1: i64 = 0;
    var h2d_s2: i64 = 0;

    // Concurrent pair #1 kicks both SDMA0 and SDMA1 without stalling between them.
    const r1 = pair.submitPair(
        .{ .segs = &seg_d2h, .done_sig_va = 0x7008, .done_sig_ptr = &d2h_s1 },
        .{ .segs = &seg_h2d, .done_sig_va = 0x7108, .done_sig_ptr = &h2d_s1 },
        .{},
    );
    try std.testing.expectEqual(@as(?u64, 1), r1.d2h_ticket);
    try std.testing.expectEqual(@as(?u64, 1), r1.h2d_ticket);
    try std.testing.expect(r1.d2h_err == null and r1.h2d_err == null);
    try std.testing.expectEqual(@as(i64, 1), d2h_s1);
    try std.testing.expectEqual(@as(i64, 1), h2d_s1);
    try std.testing.expect(d2h_db > 0 and h2d_db > 0);
    try std.testing.expectEqual(@as(usize, 1), pair.inFlight(.d2h));
    try std.testing.expectEqual(@as(usize, 1), pair.inFlight(.h2d));

    // Fill D2H to max_inflight=2, then submitPair with both: D2H returns BackpressureFull
    // while H2D STILL submits concurrently and returns ticket 2!
    const d2_t = try pair.trySubmitDir(
        .d2h,
        .{ .segs = &seg_d2h, .done_sig_va = 0x7048, .done_sig_ptr = &d2h_s2 },
        .{},
    );
    try std.testing.expectEqual(@as(u64, 2), d2_t);
    try std.testing.expectEqual(@as(usize, 2), pair.inFlight(.d2h));

    const r2 = pair.submitPair(
        .{ .segs = &seg_d2h, .done_sig_va = 0x7088, .done_sig_ptr = &bad_sig },
        .{ .segs = &seg_h2d, .done_sig_va = 0x7148, .done_sig_ptr = &h2d_s2 },
        .{},
    );
    try std.testing.expect(r2.d2h_ticket == null);
    try std.testing.expectEqual(@as(?DuplexError, error.BackpressureFull), r2.d2h_err);
    try std.testing.expectEqual(@as(?u64, 2), r2.h2d_ticket);
    try std.testing.expect(r2.h2d_err == null);
    try std.testing.expectEqual(@as(usize, 2), pair.inFlight(.h2d));

    // Complete only D2H ticket 1 -> reclaims slot 1, leaving ticket 2 in flight.
    d2h_s1 = 0;
    try std.testing.expectEqual(@as(usize, 1), pair.reclaim(.d2h));
    try std.testing.expectEqual(@as(u64, 1), pair.retiredTicket(.d2h));
    try std.testing.expectEqual(@as(usize, 1), pair.inFlight(.d2h));
    try std.testing.expectEqual(@as(usize, 2), pair.inFlight(.h2d));

    // Out-of-range ticket fails cleanly.
    try std.testing.expectError(error.InvalidTicket, pair.waitTicket(.d2h, 99, .{}));

    // Complete remaining signals and drain via waitAll.
    d2h_s2 = 0;
    h2d_s1 = 0;
    h2d_s2 = 0;
    try pair.waitAll(.{});
    try std.testing.expectEqual(@as(usize, 0), pair.inFlight(.d2h));
    try std.testing.expectEqual(@as(usize, 0), pair.inFlight(.h2d));
    try std.testing.expectEqual(@as(u64, 2), pair.completedTotal(.d2h));
    try std.testing.expectEqual(@as(u64, 2), pair.completedTotal(.h2d));
    try std.testing.expectEqual(@as(u64, 8192), pair.bytesTotal(.d2h));
    try std.testing.expectEqual(@as(u64, 16384), pair.bytesTotal(.h2d));

    // Single-engine fallback detection (aliased ring pointers): isFullDuplex() is false,
    // waitTicket retires cleanly via ring.readBytes() when no host done_sig_ptr is supplied.
    var fallback_pair = try FullDuplexPair.init(&d2h_ring, &d2h_ring, 4);
    try std.testing.expect(!fallback_pair.isFullDuplex());
    const t_fb_d2h = try fallback_pair.trySubmitDir(.d2h, .{ .segs = &seg_d2h }, .{});
    const t_fb_h2d = try fallback_pair.trySubmitDir(.h2d, .{ .segs = &seg_h2d }, .{});
    try std.testing.expectEqual(@as(usize, 1), fallback_pair.inFlight(.d2h));
    try std.testing.expectEqual(@as(usize, 1), fallback_pair.inFlight(.h2d));
    d2h_rptr = d2h_ring.w_bytes;
    try fallback_pair.waitTicket(.d2h, t_fb_d2h, .{});
    try fallback_pair.waitTicket(.h2d, t_fb_h2d, .{});
    try std.testing.expectEqual(@as(usize, 0), fallback_pair.inFlight(.d2h));
    try std.testing.expectEqual(@as(usize, 0), fallback_pair.inFlight(.h2d));
}

test "FullDuplexPair waitForBackpressure wakes cleanly when oldest slot completes" {
    var d2h_buf: [256]u32 = @splat(0);
    var h2d_buf: [256]u32 = @splat(0);
    var d2h_rptr: u64 = 0;
    var d2h_wptr: u64 = 0;
    var d2h_db: u64 = 0;
    var h2d_rptr: u64 = 0;
    var h2d_wptr: u64 = 0;
    var h2d_db: u64 = 0;
    var d2h_ring = RingState.init(&d2h_buf, &d2h_rptr, &d2h_wptr, &d2h_db, null, 0);
    var h2d_ring = RingState.init(&h2d_buf, &h2d_rptr, &h2d_wptr, &h2d_db, null, 0);
    var pair = try FullDuplexPair.init(&d2h_ring, &h2d_ring, 1);

    var s1: i64 = 0;
    var s2: i64 = 0;
    const seg = [_]hal.SdmaCopySeg{.{ .dst_va = 0x1000, .src_va = 0x2000, .nbytes = 4096 }};
    _ = try pair.submitDir(.d2h, .{ .segs = &seg, .done_sig_va = 0x5008, .done_sig_ptr = &s1 }, .{});

    const SimHook = struct {
        sig: *i64,
        tick: i128 = 0,
        fn now(ptr: ?*anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ptr.?));
            self.tick += 1;
            return self.tick * 1_000_000;
        }
        fn nap(ptr: ?*anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ptr.?));
            @atomicStore(i64, self.sig, 0, .release);
        }
    };
    var hook = SimHook{ .sig = &s1 };
    const t2 = try pair.submitDir(
        .d2h,
        .{ .segs = &seg, .done_sig_va = 0x5048, .done_sig_ptr = &s2 },
        .{ .ctx = &hook, .nowNs = SimHook.now, .nap = SimHook.nap },
    );
    try std.testing.expectEqual(@as(u64, 2), t2);
    try std.testing.expectEqual(@as(u64, 1), pair.retiredTicket(.d2h));
    try std.testing.expectEqual(@as(usize, 1), pair.inFlight(.d2h));
}

test "submitPair kicks SDMA1 immediately even when SDMA0 ring is completely full" {
    var d2h_buf: [16]u32 = @splat(0); // 64 bytes — fills in 1 copy + done + fin (15 dwords)
    var h2d_buf: [64]u32 = @splat(0);
    var d2h_rptr: u64 = 0;
    var d2h_wptr: u64 = 0;
    var d2h_db: u64 = 0;
    var d2h_fin: u32 = 0;
    var h2d_rptr: u64 = 0;
    var h2d_wptr: u64 = 0;
    var h2d_db: u64 = 0;
    var h2d_fin: u32 = 0;

    var d2h_ring = RingState.init(&d2h_buf, &d2h_rptr, &d2h_wptr, &d2h_db, &d2h_fin, 0x9000);
    var h2d_ring = RingState.init(&h2d_buf, &h2d_rptr, &h2d_wptr, &h2d_db, &h2d_fin, 0xA000);
    var pair = try FullDuplexPair.init(&d2h_ring, &h2d_ring, 4);

    const seg = [_]hal.SdmaCopySeg{.{ .dst_va = 0x1000, .src_va = 0x2000, .nbytes = 4096 }};
    var d2h_s1: i64 = 0;
    var d2h_s2: i64 = 0;
    var h2d_s1: i64 = 0;

    // Fill SDMA0 ring completely without advancing rptr/fin.
    const t1 = try pair.trySubmitDir(.d2h, .{ .segs = &seg, .done_sig_va = 0x5008, .done_sig_ptr = &d2h_s1 }, .{});
    try std.testing.expectEqual(@as(u64, 1), t1);
    const saved_d2h_w = d2h_ring.w_bytes;
    const saved_d2h_db = d2h_db;
    try std.testing.expect(!d2h_ring.canFitListNonBlocking(&seg, &.{}, 0x5048, .{}));

    // submitPair sees SDMA0 ring full -> returns BackpressureFull without blocking AND
    // immediately kicks SDMA1 (ticket 1, doorbell advanced, signal armed)!
    const res = pair.submitPair(
        .{ .segs = &seg, .done_sig_va = 0x5048, .done_sig_ptr = &d2h_s2 },
        .{ .segs = &seg, .done_sig_va = 0x6008, .done_sig_ptr = &h2d_s1 },
        .{},
    );
    try std.testing.expect(res.d2h_ticket == null);
    try std.testing.expectEqual(@as(?DuplexError, error.BackpressureFull), res.d2h_err);
    try std.testing.expectEqual(saved_d2h_w, d2h_ring.w_bytes);
    try std.testing.expectEqual(saved_d2h_db, d2h_db);
    try std.testing.expectEqual(@as(i64, 0), d2h_s2);
    try std.testing.expectEqual(@as(?u64, 1), res.h2d_ticket);
    try std.testing.expect(res.h2d_err == null);
    try std.testing.expect(h2d_db > 0);
    try std.testing.expectEqual(@as(i64, 1), h2d_s1);
}

/// Minimum transfer size (4 MiB) for routing staged H2D/D2H transfers onto SDMA
/// on RDNA1 (`gfx101x`); smaller decode transfers use the compute blit kernel.
pub const RDNA1_SDMA_MIN_BYTES: usize = 4 * 1024 * 1024;

pub fn isRdna1GfxTarget(gfx_target: u32) bool {
    return gfx_target >= 100100 and gfx_target < 100300;
}

/// Selects SDMA vs compute blit for staged H2D/D2H transfers.
/// - On RDNA1 (`gfx101x`), transfers `< 4 MiB` (both H2D and D2H) use compute blit
///   while `>= 4 MiB` bulk transfers stay on SDMA.
/// - On RDNA2 (`gfx1030`) / RDNA3 (`gfx1100`), H2D uses SDMA and D2H uses SDMA
///   when `len > d2h_blit_threshold`.
pub fn shouldUseSdmaForStageTransfer(
    sdma_enabled: bool,
    gfx_target: u32,
    is_h2d: bool,
    len: usize,
    d2h_blit_threshold: usize,
) bool {
    if (!sdma_enabled or len == 0) return false;
    if (isRdna1GfxTarget(gfx_target)) return len >= RDNA1_SDMA_MIN_BYTES;
    return is_h2d or len > d2h_blit_threshold;
}

test "shouldUseSdmaForStageTransfer splits RDNA1 at 4 MiB while preserving RDNA2/RDNA3 policy" {
    const d2h_thresh: usize = 4096;
    const min_rdna1: usize = RDNA1_SDMA_MIN_BYTES;

    // Disabled or zero-length transfers never pick SDMA on any arch.
    for ([_]u32{ 100100, 100101, 100102, 100300, 110000 }) |gfx| {
        try std.testing.expect(!shouldUseSdmaForStageTransfer(false, gfx, true, min_rdna1, d2h_thresh));
        try std.testing.expect(!shouldUseSdmaForStageTransfer(false, gfx, false, min_rdna1, d2h_thresh));
        try std.testing.expect(!shouldUseSdmaForStageTransfer(true, gfx, true, 0, d2h_thresh));
        try std.testing.expect(!shouldUseSdmaForStageTransfer(true, gfx, false, 0, d2h_thresh));
    }

    // RDNA1 (gfx1010/1011/1012): < 4 MiB H2D and D2H route to compute blit; >= 4 MiB stay on SDMA.
    for ([_]u32{ 100100, 100101, 100102 }) |gfx| {
        try std.testing.expect(isRdna1GfxTarget(gfx));
        for ([_]bool{ true, false }) |is_h2d| {
            try std.testing.expect(!shouldUseSdmaForStageTransfer(true, gfx, is_h2d, 1, d2h_thresh));
            try std.testing.expect(!shouldUseSdmaForStageTransfer(true, gfx, is_h2d, d2h_thresh, d2h_thresh));
            try std.testing.expect(!shouldUseSdmaForStageTransfer(true, gfx, is_h2d, d2h_thresh + 1, d2h_thresh));
            try std.testing.expect(!shouldUseSdmaForStageTransfer(true, gfx, is_h2d, min_rdna1 - 1, d2h_thresh));
            try std.testing.expect(shouldUseSdmaForStageTransfer(true, gfx, is_h2d, min_rdna1, d2h_thresh));
            try std.testing.expect(shouldUseSdmaForStageTransfer(true, gfx, is_h2d, 16 * 1024 * 1024, d2h_thresh));
        }
    }

    // RDNA2 (gfx1030) and RDNA3 (gfx1100): existing policy intact.
    for ([_]u32{ 100300, 110000 }) |gfx| {
        try std.testing.expect(!isRdna1GfxTarget(gfx));
        try std.testing.expect(shouldUseSdmaForStageTransfer(true, gfx, true, 1, d2h_thresh));
        try std.testing.expect(shouldUseSdmaForStageTransfer(true, gfx, true, d2h_thresh, d2h_thresh));
        try std.testing.expect(shouldUseSdmaForStageTransfer(true, gfx, true, min_rdna1 - 1, d2h_thresh));
        try std.testing.expect(shouldUseSdmaForStageTransfer(true, gfx, true, min_rdna1, d2h_thresh));
        try std.testing.expect(!shouldUseSdmaForStageTransfer(true, gfx, false, 1, d2h_thresh));
        try std.testing.expect(!shouldUseSdmaForStageTransfer(true, gfx, false, d2h_thresh, d2h_thresh));
        try std.testing.expect(shouldUseSdmaForStageTransfer(true, gfx, false, d2h_thresh + 1, d2h_thresh));
        try std.testing.expect(shouldUseSdmaForStageTransfer(true, gfx, false, min_rdna1 - 1, d2h_thresh));
        try std.testing.expect(shouldUseSdmaForStageTransfer(true, gfx, false, min_rdna1, d2h_thresh));
    }
}
