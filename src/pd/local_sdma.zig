const std = @import("std");
const hal = @import("../hal/hal.zig");
const sdma = @import("../hal/sdma.zig");

/// Default cold-prompt token threshold for intra-node SDMA PD routing.
/// Prompts shorter than this (or with warm Decode radix hits) stay on Decode.
pub const DEFAULT_PD_LOCAL_THRESHOLD_TOKENS: u64 = 1024;

/// Routing decision for a request entering a single-instance PD2-Local engine.
pub const RouteTarget = enum {
    decode_local,
    prefill_then_sdma,
};

/// Returns `.prefill_then_sdma` iff the request is a text-only cold prompt at or
/// above `threshold_tokens` with insufficient warm prefix cache on Decode.
pub fn decideRoute(
    prompt_len: usize,
    threshold_tokens: u64,
    warm_prefix_tokens: usize,
    has_images: bool,
) RouteTarget {
    if (has_images) return .decode_local;
    if (threshold_tokens == 0) return .prefill_then_sdma;
    if (prompt_len < threshold_tokens) return .decode_local;
    // If Decode already holds a warm prefix covering >= half the prompt (or at
    // least `threshold_tokens`), completing the short tail on Decode avoids a
    // P2P copy and keeps prefix-cache hit latency low.
    if (warm_prefix_tokens >= threshold_tokens or warm_prefix_tokens * 2 >= prompt_len) {
        return .decode_local;
    }
    return .prefill_then_sdma;
}

/// Validates `--pd-local` topology constraints for symmetric `2 x TP` split.
pub fn validateTopology(tp_world: u32, num_gpus: usize, pp_world: u32) !void {
    if (pp_world > 1) return error.PdLocalIncompatibleWithPp;
    if (tp_world == 0) return error.InvalidTpWorld;
    if (num_gpus != @as(usize, tp_world) * 2) return error.PdLocalGpuCountMismatch;
}

/// Persistent peer-mapped `(src_phys -> dst_phys)` state arena pair with one
/// dedicated KFD completion signal on `src_phys`. Peer mapping is established
/// once at engine init (zero per-request map/unmap churn).
pub const PeerArenaPair = struct {
    src_phys_dev: u32,
    dst_phys_dev: u32,
    dst_buf: hal.GpuBuf,
    done_sig: hal.Signal,
    peer_mapped: bool = false,

    pub fn init(
        device: hal.DeviceHAL,
        src_phys_dev: u32,
        dst_phys_dev: u32,
        dst_buf: hal.GpuBuf,
    ) hal.Error!PeerArenaPair {
        // Map `dst_buf` (owned by `dst_phys_dev`) into `src_phys_dev`'s page tables
        // so `src_phys_dev`'s SDMA engine can write directly across PCIe BAR.
        _ = try device.enablePeerAccess(dst_phys_dev, src_phys_dev, dst_buf);
        const done_sig = try device.allocSignal(src_phys_dev);
        return .{
            .src_phys_dev = src_phys_dev,
            .dst_phys_dev = dst_phys_dev,
            .dst_buf = dst_buf,
            .done_sig = done_sig,
            .peer_mapped = true,
        };
    }

    pub fn deinit(self: *PeerArenaPair, device: hal.DeviceHAL) void {
        if (self.peer_mapped) {
            device.freeSignal(self.src_phys_dev, self.done_sig);
            self.peer_mapped = false;
        }
        self.* = undefined;
    }

    /// Submits a coalesced SDMA P2P copy list from `src_phys_dev` directly into
    /// `dst_phys_dev`'s peer-mapped arena. Returns immediately (hardware async).
    pub fn submitTransfer(
        self: *PeerArenaPair,
        device: hal.DeviceHAL,
        segs: []const hal.SdmaCopySeg,
        wait_sigs: []const hal.Signal,
    ) hal.Error!void {
        if (segs.len == 0) {
            if (self.done_sig.host_ptr) |hp| {
                @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(hp))), 0, .release);
            }
            return;
        }
        try device.submitSdmaCopyList(
            self.src_phys_dev,
            segs,
            wait_sigs,
            &self.done_sig,
            .{ .lane = .bulk, .yield_on_gate = false },
        );
    }

    /// Non-blocking completion poll (~10 ns atomic load on the KFD signal).
    pub fn isDone(self: *const PeerArenaPair) bool {
        const hp = self.done_sig.host_ptr orelse return true;
        return @atomicLoad(i64, @as(*const i64, @ptrCast(@volatileCast(hp))), .acquire) == 0;
    }
};

/// Appends `(dst_va, src_va, nbytes)` to `segs`, coalescing adjacent ranges via
/// `hal.sdma.appendCoalescedSeg`.
pub fn appendSeg(
    segs: *std.ArrayList(hal.SdmaCopySeg),
    allocator: std.mem.Allocator,
    dst_va: u64,
    src_va: u64,
    nbytes: u64,
) hal.Error!void {
    return sdma.appendCoalescedSeg(segs, allocator, dst_va, src_va, nbytes);
}

/// Sorts disjoint copy segments by `src_va` and merges adjacent `(src_va, dst_va)`
/// runs in place. Recovers full SDMA coalescing even when LIFO block free-lists
/// hand out reversed or fragmented KV block mappings.
pub fn sortAndCoalesceSegs(segs: *std.ArrayList(hal.SdmaCopySeg)) void {
    const items = segs.items;
    if (items.len < 2) return;
    std.mem.sort(hal.SdmaCopySeg, items, {}, struct {
        fn lessThan(_: void, a: hal.SdmaCopySeg, b: hal.SdmaCopySeg) bool {
            return a.src_va < b.src_va;
        }
    }.lessThan);
    var out_n: usize = 0;
    for (items) |cur| {
        if (cur.nbytes == 0) continue;
        if (out_n > 0) {
            const prev = &items[out_n - 1];
            if (prev.src_va + prev.nbytes == cur.src_va and prev.dst_va + prev.nbytes == cur.dst_va) {
                prev.nbytes += cur.nbytes;
                continue;
            }
        }
        items[out_n] = cur;
        out_n += 1;
    }
    segs.items.len = out_n;
}

test "decideRoute keeps short, image, and warm-prefix prompts on Decode" {
    try std.testing.expectEqual(RouteTarget.decode_local, decideRoute(512, 1024, 0, false));
    try std.testing.expectEqual(RouteTarget.decode_local, decideRoute(4096, 1024, 0, true));
    try std.testing.expectEqual(RouteTarget.decode_local, decideRoute(4096, 1024, 1024, false));
    try std.testing.expectEqual(RouteTarget.decode_local, decideRoute(1500, 1024, 750, false));
    try std.testing.expectEqual(RouteTarget.prefill_then_sdma, decideRoute(1024, 1024, 0, false));
    try std.testing.expectEqual(RouteTarget.prefill_then_sdma, decideRoute(8192, 1024, 512, false));
    try std.testing.expectEqual(RouteTarget.prefill_then_sdma, decideRoute(128, 0, 128, false));
}

test "validateTopology enforces symmetric 2xTP split and rejects PP>1" {
    try validateTopology(2, 4, 1);
    try validateTopology(1, 2, 1);
    try validateTopology(4, 8, 1);
    try std.testing.expectError(error.PdLocalIncompatibleWithPp, validateTopology(2, 4, 2));
    try std.testing.expectError(error.PdLocalGpuCountMismatch, validateTopology(2, 2, 1));
    try std.testing.expectError(error.PdLocalGpuCountMismatch, validateTopology(2, 3, 1));
    try std.testing.expectError(error.InvalidTpWorld, validateTopology(0, 0, 1));
}

test "appendSeg coalesces adjacent linear segments" {
    const a = std.testing.allocator;
    var segs: std.ArrayList(hal.SdmaCopySeg) = .empty;
    defer segs.deinit(a);
    try appendSeg(&segs, a, 0x2000, 0x1000, 4096);
    try appendSeg(&segs, a, 0x3000, 0x2000, 4096);
    try appendSeg(&segs, a, 0x8000, 0x9000, 2048);
    try std.testing.expectEqual(@as(usize, 2), segs.items.len);
    try std.testing.expectEqual(@as(u64, 8192), segs.items[0].nbytes);
    try std.testing.expectEqual(@as(u64, 0x8000), segs.items[1].dst_va);
}

test "sortAndCoalesceSegs merges reversed LIFO-allocated blocks into one run" {
    const a = std.testing.allocator;
    var segs: std.ArrayList(hal.SdmaCopySeg) = .empty;
    defer segs.deinit(a);
    try appendSeg(&segs, a, 0x4000, 0x2000, 4096);
    try appendSeg(&segs, a, 0x3000, 0x1000, 4096);
    try appendSeg(&segs, a, 0x9000, 0x8000, 2048);
    try appendSeg(&segs, a, 0x5000, 0x3000, 4096);
    sortAndCoalesceSegs(&segs);
    try std.testing.expectEqual(@as(usize, 2), segs.items.len);
    try std.testing.expectEqual(@as(u64, 0x1000), segs.items[0].src_va);
    try std.testing.expectEqual(@as(u64, 0x3000), segs.items[0].dst_va);
    try std.testing.expectEqual(@as(u64, 12288), segs.items[0].nbytes);
    try std.testing.expectEqual(@as(u64, 0x8000), segs.items[1].src_va);
}
