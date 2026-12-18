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
        OP_ATOMIC | (@as(u32, @intFromBool(loop)) << 16) | (@as(u32, @intFromBool(tmz)) << 18) | (@as(u32, @intFromEnum(op)) << 25),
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
