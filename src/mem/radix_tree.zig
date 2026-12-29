const std = @import("std");
const hal = @import("../hal/hal.zig");
const vpage = @import("vpage.zig");
const KvPagerMod = @import("kv_pager.zig");
const KvOffloadMod = @import("kv_offload.zig");

pub const BLOCK_SIZE: usize = KvPagerMod.BLOCK_SIZE; // 16 tokens
pub const MAX_TRACKED_LAYERS: usize = 64;

pub const RadixNode = struct {
    id: u32,
    parent: ?u32,
    tokens: [BLOCK_SIZE]u32,
    block_hash: u64,
    child_count: u32,
    vram_child_count: u32 = 0,
    last_used_tick: u64,
    pinned_snapshot_slot: ?u32,
    tier: vpage.Tier = .vram,
    offload_slot: u32 = vpage.NONE,
    protected: bool = false,
    pre_pin_protected: bool = false,
    spotlight_pinned: bool = false,
    chunk_cohesive: bool = false,
    chunk_id: u32 = 0,
    hit_count: u32 = 1,
    depth: u16 = 0,
    alive: bool,
    slru_seg: vpage.SlruSeg = .none,
    slru_prev: u32 = vpage.NONE,
    slru_next: u32 = vpage.NONE,
    frontier_seg: vpage.SlruSeg = .none,
    frontier_prev: u32 = vpage.NONE,
    frontier_next: u32 = vpage.NONE,
    gen: u32 = 0,
    steer_salt: u128 = 0,
    context_hash: u64 = 0,
};

pub const UniformBlockPool = struct {
    ctx: *anyopaque,
    ref_counts: []u32,
    releaseFn: *const fn (ctx: *anyopaque, blk: u32) void,
};

pub const MatchResult = struct {
    matched_tokens: usize,
    matched_blocks: usize,
    last_node_id: ?u32,
    snapshot_slot: ?u32,
    snapshot_tokens: usize,
    vram_snapshot_blocks: usize = 0,
};

/// Block-granular Radix Prefix Hash Tree over runtime-configured full-attention layers of `KvPager`.
/// Guarantees zero hash-collision false hits via exact `[16]u32` block comparison.
pub const RadixTree = struct {
    allocator: std.mem.Allocator,
    tracked_buf: [MAX_TRACKED_LAYERS]usize,
    tracked_len: usize,
    nodes: std.ArrayList(RadixNode),
    free_node_ids: std.ArrayList(u32),
    phys_blocks_pool: std.ArrayList(u32),
    // Map (parent_or_max, block_hash) -> candidate node IDs (chain on rare hash collision)
    edge_head: std.AutoHashMap(u64, u32),
    edge_next: std.ArrayList(?u32),
    tick: u64,
    cached_blocks: usize,
    offloaded_ram_blocks: usize = 0,
    offloaded_disk_blocks: usize = 0,
    protected_vram_count: usize = 0,
    protected_vram_pct: u8 = 75,
    prob_head: u32 = vpage.NONE,
    prob_tail: u32 = vpage.NONE,
    prob_len: usize = 0,
    prot_head: u32 = vpage.NONE,
    prot_tail: u32 = vpage.NONE,
    prot_len: usize = 0,
    f_prob_head: u32 = vpage.NONE,
    f_prob_tail: u32 = vpage.NONE,
    f_prob_len: usize = 0,
    f_prot_head: u32 = vpage.NONE,
    f_prot_tail: u32 = vpage.NONE,
    f_prot_len: usize = 0,

    pub fn initWithLayers(allocator: std.mem.Allocator, layers: []const usize) RadixTree {
        std.debug.assert(layers.len > 0 and layers.len <= MAX_TRACKED_LAYERS);
        var buf: [MAX_TRACKED_LAYERS]usize = @splat(0);
        @memcpy(buf[0..layers.len], layers);
        return .{
            .allocator = allocator,
            .tracked_buf = buf,
            .tracked_len = layers.len,
            .nodes = std.ArrayList(RadixNode).empty,
            .free_node_ids = std.ArrayList(u32).empty,
            .phys_blocks_pool = std.ArrayList(u32).empty,
            .edge_head = std.AutoHashMap(u64, u32).init(allocator),
            .edge_next = std.ArrayList(?u32).empty,
            .tick = 1,
            .cached_blocks = 0,
        };
    }

    pub fn trackedLayers(self: *const RadixTree) []const usize {
        return self.tracked_buf[0..self.tracked_len];
    }

    fn nodePhysBlocks(self: *const RadixTree, nid: u32) []const u32 {
        const start = @as(usize, nid) * self.tracked_len;
        return self.phys_blocks_pool.items[start .. start + self.tracked_len];
    }

    fn nodePhysBlocksMut(self: *RadixTree, nid: u32) []u32 {
        const start = @as(usize, nid) * self.tracked_len;
        return self.phys_blocks_pool.items[start .. start + self.tracked_len];
    }

    pub fn deinit(self: *RadixTree) void {
        self.edge_head.deinit();
        self.edge_next.deinit(self.allocator);
        self.phys_blocks_pool.deinit(self.allocator);
        self.free_node_ids.deinit(self.allocator);
        self.nodes.deinit(self.allocator);
    }

    fn hashBlock(block_tokens: *const [BLOCK_SIZE]u32) u64 {
        var h: u64 = 0x9e37_79b9_7f4a_7c15;
        for (block_tokens) |tok| {
            h ^= @as(u64, tok) +% 0x517c_c1b7_2722_0a95;
            h *%= 0xbf58_476d_1ce4_e5b9;
            h ^= h >> 31;
        }
        return h;
    }

    fn hashBlockSalted(block_tokens: *const [BLOCK_SIZE]u32, steer_salt: u128) u64 {
        var h = hashBlock(block_tokens);
        if (steer_salt != 0) {
            const lo: u64 = @truncate(steer_salt);
            const hi: u64 = @truncate(steer_salt >> 64);
            h ^= lo +% 0x94d0_49bb_1331_11eb;
            h *%= 0xbf58_476d_1ce4_e5b9;
            h ^= hi +% 0x517c_c1b7_2722_0a95;
            h *%= 0x94d0_49bb_1331_11eb;
            h ^= h >> 31;
        }
        return h;
    }

    fn edgeKey(parent: ?u32, blk_hash: u64) u64 {
        const p: u64 = if (parent) |pid| @as(u64, pid) + 1 else 0;
        return (p *% 0x9e37_79b9_7f4a_7c15) ^ blk_hash;
    }

    fn unlinkEdge(self: *RadixTree, parent: ?u32, blk_hash: u64, nid: u32) void {
        const ek = edgeKey(parent, blk_hash);
        var prev: ?u32 = null;
        var cur: ?u32 = self.edge_head.get(ek);
        while (cur) |cid| {
            const next = self.edge_next.items[cid];
            if (cid == nid) {
                if (prev) |p| {
                    self.edge_next.items[p] = next;
                } else if (next) |nx| {
                    if (self.edge_head.getPtr(ek)) |hp| hp.* = nx;
                } else {
                    _ = self.edge_head.remove(ek);
                }
                self.edge_next.items[cid] = null;
                return;
            }
            prev = cid;
            cur = next;
        }
    }

    fn findChild(self: *const RadixTree, parent: ?u32, blk: *const [BLOCK_SIZE]u32, blk_hash: u64) ?u32 {
        return self.findChildSalted(parent, blk, blk_hash, 0);
    }

    fn findChildSalted(self: *const RadixTree, parent: ?u32, blk: *const [BLOCK_SIZE]u32, blk_hash: u64, steer_salt: u128) ?u32 {
        const ek = edgeKey(parent, blk_hash);
        var cur: ?u32 = self.edge_head.get(ek);
        while (cur) |nid| {
            const node = &self.nodes.items[nid];
            if (node.alive and node.parent == parent and node.block_hash == blk_hash and node.steer_salt == steer_salt and std.mem.eql(u32, &node.tokens, blk)) {
                return nid;
            }
            cur = self.edge_next.items[nid];
        }
        return null;
    }

    fn releasePagerSlot(pager: *KvPagerMod.KvPager, fv: usize, pb: u32) void {
        if (pb == KvPagerMod.TAP_NONE) return;
        if (pager.ref_counts[fv][pb] > 0) pager.ref_counts[fv][pb] -= 1;
        if (pager.ref_counts[fv][pb] == 0) {
            const fc = pager.free_counts[fv];
            pager.free_stacks[fv][fc] = pb;
            pager.free_counts[fv] = fc + 1;
        }
    }

    fn bindVramNodeToSeq(
        pager: *KvPagerMod.KvPager,
        layers: []const usize,
        seq_idx: usize,
        lb: usize,
        pblocks: []const u32,
    ) !void {
        for (layers, 0..) |fv, fi| {
            const max_l = pager.maxLogicalBlocksForLayer(fv);
            if (lb >= max_l) return error.OutOfMemory;
            const tbl_idx = seq_idx * max_l + lb;
            const cur = pager.host_tables[fv][tbl_idx];
            const phys = pblocks[fi];
            std.debug.assert(phys != KvPagerMod.TAP_NONE);
            if (cur != phys) {
                releasePagerSlot(pager, fv, cur);
                pager.host_tables[fv][tbl_idx] = phys;
                pager.ref_counts[fv][phys] += 1;
                pager.markDirty(fv, seq_idx, lb);
            }
        }
    }

    fn unbindSeqBlock(pager: *KvPagerMod.KvPager, layers: []const usize, seq_idx: usize, lb: usize) void {
        for (layers) |fv| {
            const max_l = pager.maxLogicalBlocksForLayer(fv);
            if (lb >= max_l) continue;
            const tbl_idx = seq_idx * max_l + lb;
            const cur = pager.host_tables[fv][tbl_idx];
            if (cur != KvPagerMod.TAP_NONE) {
                releasePagerSlot(pager, fv, cur);
                pager.host_tables[fv][tbl_idx] = KvPagerMod.TAP_NONE;
                pager.markDirty(fv, seq_idx, lb);
            }
        }
    }

    fn isColderCandidate(cand: RadixNode, best: RadixNode) bool {
        if (cand.protected != best.protected) return !cand.protected;
        if (cand.last_used_tick != best.last_used_tick) return cand.last_used_tick < best.last_used_tick;
        const cand_leaf = (cand.child_count == 0);
        const best_leaf = (best.child_count == 0);
        if (cand_leaf != best_leaf) return cand_leaf;
        if (cand.depth != best.depth) return cand.depth > best.depth;
        return cand.hit_count < best.hit_count;
    }

    const ListKind = enum { slru, frontier };

    fn listSlot(self: *RadixTree, comptime kind: ListKind, seg: vpage.SlruSeg) struct {
        head: *u32,
        tail: *u32,
        len: *usize,
    } {
        return switch (kind) {
            .slru => switch (seg) {
                .probationary => .{ .head = &self.prob_head, .tail = &self.prob_tail, .len = &self.prob_len },
                .protected => .{ .head = &self.prot_head, .tail = &self.prot_tail, .len = &self.prot_len },
                .none => unreachable,
            },
            .frontier => switch (seg) {
                .probationary => .{ .head = &self.f_prob_head, .tail = &self.f_prob_tail, .len = &self.f_prob_len },
                .protected => .{ .head = &self.f_prot_head, .tail = &self.f_prot_tail, .len = &self.f_prot_len },
                .none => unreachable,
            },
        };
    }

    fn listUnlink(self: *RadixTree, comptime kind: ListKind, nid: u32) void {
        const node = &self.nodes.items[nid];
        const seg = if (kind == .slru) node.slru_seg else node.frontier_seg;
        if (seg == .none) return;
        const slot = self.listSlot(kind, seg);
        const prev = if (kind == .slru) node.slru_prev else node.frontier_prev;
        const next = if (kind == .slru) node.slru_next else node.frontier_next;

        if (prev != vpage.NONE) {
            if (kind == .slru) {
                self.nodes.items[prev].slru_next = next;
            } else {
                self.nodes.items[prev].frontier_next = next;
            }
        } else {
            slot.head.* = next;
        }
        if (next != vpage.NONE) {
            if (kind == .slru) {
                self.nodes.items[next].slru_prev = prev;
            } else {
                self.nodes.items[next].frontier_prev = prev;
            }
        } else {
            slot.tail.* = prev;
        }
        if (kind == .slru) {
            node.slru_prev = vpage.NONE;
            node.slru_next = vpage.NONE;
            node.slru_seg = .none;
        } else {
            node.frontier_prev = vpage.NONE;
            node.frontier_next = vpage.NONE;
            node.frontier_seg = .none;
        }
        slot.len.* -= 1;
    }

    fn listInsertHead(self: *RadixTree, comptime kind: ListKind, nid: u32, seg: vpage.SlruSeg) void {
        std.debug.assert(seg != .none);
        const node = &self.nodes.items[nid];
        const slot = self.listSlot(kind, seg);
        const old_head = slot.head.*;
        if (kind == .slru) {
            std.debug.assert(node.slru_seg == .none);
            node.slru_seg = seg;
            node.slru_prev = vpage.NONE;
            node.slru_next = old_head;
        } else {
            std.debug.assert(node.frontier_seg == .none);
            node.frontier_seg = seg;
            node.frontier_prev = vpage.NONE;
            node.frontier_next = old_head;
        }
        if (old_head != vpage.NONE) {
            if (kind == .slru) {
                self.nodes.items[old_head].slru_prev = nid;
            } else {
                self.nodes.items[old_head].frontier_prev = nid;
            }
        } else {
            slot.tail.* = nid;
        }
        slot.head.* = nid;
        slot.len.* += 1;
    }

    fn syncNodeLists(self: *RadixTree, nid: u32) void {
        const node = &self.nodes.items[nid];
        const want_slru = node.alive and node.tier == .vram and node.child_count == 0;
        const want_frontier = node.alive and node.tier == .vram and node.child_count > 0 and node.vram_child_count == 0;
        const seg: vpage.SlruSeg = if (node.protected) .protected else .probationary;

        if (!want_slru and node.slru_seg != .none) self.listUnlink(.slru, nid);
        if (!want_frontier and node.frontier_seg != .none) self.listUnlink(.frontier, nid);

        if (want_slru) {
            if (node.slru_seg != seg) {
                if (node.slru_seg != .none) self.listUnlink(.slru, nid);
                self.listInsertHead(.slru, nid, seg);
            }
        } else if (want_frontier) {
            if (node.frontier_seg != seg) {
                if (node.frontier_seg != .none) self.listUnlink(.frontier, nid);
                self.listInsertHead(.frontier, nid, seg);
            }
        }
    }

    fn enforceProtectedVramCap(self: *RadixTree, exclude_nid: ?u32) void {
        const vram_nodes = self.cached_blocks -| (self.offloaded_ram_blocks + self.offloaded_disk_blocks);
        const cap = @max(@as(usize, 1), (vram_nodes * self.protected_vram_pct) / 100);
        while (self.protected_vram_count > cap) {
            var victim: ?u32 = null;
            var cur = self.prot_tail;
            while (cur != vpage.NONE) {
                if ((exclude_nid == null or exclude_nid.? != cur) and !self.nodes.items[cur].spotlight_pinned) {
                    victim = cur;
                    break;
                }
                cur = self.nodes.items[cur].slru_prev;
            }
            if (victim == null) {
                cur = self.f_prot_tail;
                while (cur != vpage.NONE) {
                    if ((exclude_nid == null or exclude_nid.? != cur) and !self.nodes.items[cur].spotlight_pinned) {
                        victim = cur;
                        break;
                    }
                    cur = self.nodes.items[cur].frontier_prev;
                }
            }
            const v_id = victim orelse break;
            self.nodes.items[v_id].protected = false;
            self.protected_vram_count -= 1;
            self.syncNodeLists(v_id);
        }
    }

    fn touchNode(self: *RadixTree, nid: u32) void {
        const node = &self.nodes.items[nid];
        node.last_used_tick = self.tick;
        node.hit_count = node.hit_count +| 1;
        node.gen +%= 1;
        if (!node.protected and node.hit_count >= 2) {
            node.protected = true;
            if (node.tier == .vram) {
                self.protected_vram_count += 1;
                self.enforceProtectedVramCap(nid);
            }
        }
        const refreshed = &self.nodes.items[nid];
        if (refreshed.alive and refreshed.tier == .vram) {
            const seg: vpage.SlruSeg = if (refreshed.protected) .protected else .probationary;
            if (refreshed.child_count == 0) {
                const head = if (seg == .protected) self.prot_head else self.prob_head;
                if (refreshed.slru_seg != seg or head != nid) {
                    if (refreshed.slru_seg != .none) self.listUnlink(.slru, nid);
                    self.listInsertHead(.slru, nid, seg);
                }
            } else if (refreshed.vram_child_count == 0) {
                const head = if (seg == .protected) self.f_prot_head else self.f_prob_head;
                if (refreshed.frontier_seg != seg or head != nid) {
                    if (refreshed.frontier_seg != .none) self.listUnlink(.frontier, nid);
                    self.listInsertHead(.frontier, nid, seg);
                }
            }
        }
    }

    /// Finds the longest block-aligned cached prefix of `tokens`, updating LRU/SLRU metadata.
    pub fn matchPrefix(self: *RadixTree, tokens: []const u32) MatchResult {
        return self.matchPrefixSalted(tokens, 0);
    }

    pub fn matchPrefixSalted(self: *RadixTree, tokens: []const u32, steer_salt: u128) MatchResult {
        const n_full_blks = tokens.len / BLOCK_SIZE;
        var parent: ?u32 = null;
        var matched: usize = 0;
        var last_nid: ?u32 = null;
        var snap_slot: ?u32 = null;
        var snap_tokens: usize = 0;
        var vram_contiguous: bool = true;
        var vram_blks: usize = 0;
        var vram_snap_blocks: usize = 0;

        self.tick += 1;
        for (0..n_full_blks) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlockSalted(blk_ptr, steer_salt);
            const nid = self.findChildSalted(parent, blk_ptr, h, steer_salt) orelse break;
            self.touchNode(nid);
            parent = nid;
            last_nid = nid;
            matched += 1;
            if (vram_contiguous and self.nodes.items[nid].tier == .vram) {
                vram_blks += 1;
            } else {
                vram_contiguous = false;
            }
            if (self.nodes.items[nid].pinned_snapshot_slot) |ss| {
                snap_slot = ss;
                snap_tokens = matched * BLOCK_SIZE;
                vram_snap_blocks = vram_blks;
            }
        }
        return .{
            .matched_tokens = matched * BLOCK_SIZE,
            .matched_blocks = matched,
            .last_node_id = last_nid,
            .snapshot_slot = snap_slot,
            .snapshot_tokens = snap_tokens,
            .vram_snapshot_blocks = vram_snap_blocks,
        };
    }

    /// Binds matched VRAM RadixTree physical blocks into `pager` for `seq_idx`,
    /// stopping before any offloaded (.ram/.disk) node when called without an offload store.
    pub fn bindPrefixToSeq(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        seq_idx: usize,
        tokens: []const u32,
    ) !MatchResult {
        return self.bindPrefixToSeqSalted(pager, seq_idx, tokens, 0);
    }

    pub fn bindPrefixToSeqSalted(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        seq_idx: usize,
        tokens: []const u32,
        steer_salt: u128,
    ) !MatchResult {
        const layers = self.trackedLayers();
        const n_full_blks = tokens.len / BLOCK_SIZE;
        self.tick += 1;
        var parent: ?u32 = null;
        var bound: usize = 0;
        var last_nid: ?u32 = null;
        var snap_slot: ?u32 = null;
        var snap_tokens: usize = 0;

        for (0..n_full_blks) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlockSalted(blk_ptr, steer_salt);
            const nid = self.findChildSalted(parent, blk_ptr, h, steer_salt) orelse break;
            if (self.nodes.items[nid].tier != .vram) break;
            self.touchNode(nid);
            try bindVramNodeToSeq(pager, layers, seq_idx, lb, self.nodePhysBlocks(nid));
            parent = nid;
            last_nid = nid;
            bound += 1;
            if (self.nodes.items[nid].pinned_snapshot_slot) |ss| {
                snap_slot = ss;
                snap_tokens = bound * BLOCK_SIZE;
            }
        }
        return .{
            .matched_tokens = bound * BLOCK_SIZE,
            .matched_blocks = bound,
            .last_node_id = last_nid,
            .snapshot_slot = snap_slot,
            .snapshot_tokens = snap_tokens,
        };
    }

    /// Binds matched RadixTree blocks into `pager` for `seq_idx`, promoting any `.ram`/`.disk`
    /// blocks back into VRAM via `store_opt` (with zero-CPU-wait hardware barrier on `q_compute`).
    pub fn bindPrefixWithOffload(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        store_opt: ?*KvOffloadMod.KvOffloadStore,
        q_compute: ?hal.QueueHandle,
        seq_idx: usize,
        tokens: []const u32,
        max_blocks_opt: ?usize,
    ) !MatchResult {
        return self.bindPrefixWithOffloadSalted(pager, store_opt, q_compute, seq_idx, tokens, max_blocks_opt, 0);
    }

    pub fn bindPrefixWithOffloadSalted(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        store_opt: ?*KvOffloadMod.KvOffloadStore,
        q_compute: ?hal.QueueHandle,
        seq_idx: usize,
        tokens: []const u32,
        max_blocks_opt: ?usize,
        steer_salt: u128,
    ) !MatchResult {
        const store = store_opt orelse return self.bindPrefixToSeqSalted(pager, seq_idx, tokens, steer_salt);
        const raw_limit = tokens.len / BLOCK_SIZE;
        const limit = if (max_blocks_opt) |mb| @min(raw_limit, mb) else raw_limit;
        if (limit == 0) return .{
            .matched_tokens = 0,
            .matched_blocks = 0,
            .last_node_id = null,
            .snapshot_slot = null,
            .snapshot_tokens = 0,
        };

        var matched_nids = std.ArrayList(u32).empty;
        defer matched_nids.deinit(self.allocator);
        self.tick += 1;
        var parent: ?u32 = null;
        for (0..limit) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlockSalted(blk_ptr, steer_salt);
            const nid = self.findChildSalted(parent, blk_ptr, h, steer_salt) orelse break;
            self.touchNode(nid);
            try matched_nids.append(self.allocator, nid);
            parent = nid;
        }
        if (matched_nids.items.len == 0) return .{
            .matched_tokens = 0,
            .matched_blocks = 0,
            .last_node_id = null,
            .snapshot_slot = null,
            .snapshot_tokens = 0,
        };

        const layers = self.trackedLayers();
        // Pass 1: Bind all already-resident VRAM nodes first so ref_counts protect them from eviction/demotion.
        var non_vram_count: usize = 0;
        for (matched_nids.items, 0..) |nid, lb| {
            for (layers) |fv| {
                if (lb >= pager.maxLogicalBlocksForLayer(fv)) return error.OutOfMemory;
            }
            if (self.nodes.items[nid].tier == .vram) {
                try bindVramNodeToSeq(pager, layers, seq_idx, lb, self.nodePhysBlocks(nid));
            } else {
                non_vram_count += 1;
            }
        }

        // Upfront free-block check: compute max shortfall across layers and demote once in a batch.
        if (non_vram_count > 0) {
            var max_shortfall: usize = 0;
            for (layers) |fv| {
                max_shortfall = @max(max_shortfall, non_vram_count -| pager.freeBlocksRemaining(fv));
            }
            if (max_shortfall > 0) {
                _ = try self.demoteLruToOffload(pager, store, max_shortfall);
                var still_shortfall: usize = 0;
                for (layers) |fv| {
                    still_shortfall = @max(still_shortfall, non_vram_count -| pager.freeBlocksRemaining(fv));
                }
                if (still_shortfall > 0) {
                    _ = self.evictLruWithSnapsEx(pager, store, still_shortfall, null, null, false);
                }
            }
        }

        // Pass 2: Stage .disk -> .ram and async H2D .ram -> .vram for non-resident nodes.
        var promoted_ram_slots = std.ArrayList(u32).empty;
        defer promoted_ram_slots.deinit(self.allocator);
        var bound_count: usize = matched_nids.items.len;

        for (matched_nids.items, 0..) |nid, lb| {
            if (self.nodes.items[nid].tier == .vram) continue;

            // Verify at least 1 free physical VRAM block on every tracked layer.
            var out_of_vram = false;
            for (layers) |fv| {
                const max_l = pager.maxLogicalBlocksForLayer(fv);
                if (pager.host_tables[fv][seq_idx * max_l + lb] == KvPagerMod.TAP_NONE and pager.freeBlocksRemaining(fv) == 0) {
                    out_of_vram = true;
                    break;
                }
            }
            if (out_of_vram) {
                bound_count = lb;
                for (lb..matched_nids.items.len) |rb| {
                    unbindSeqBlock(pager, layers, seq_idx, rb);
                }
                break;
            }

            if (self.nodes.items[nid].tier == .disk) {
                if (store.freeRamSlots() == 0 and promoted_ram_slots.items.len > 0) {
                    try store.finishPromoteBatch(q_compute, promoted_ram_slots.items);
                    promoted_ram_slots.clearRetainingCapacity();
                    try store.drainAll();
                }
                if (store.freeRamSlots() == 0) {
                    store.pollCompletions();
                    if (store.freeRamSlots() == 0 and store.hasPendingBatches()) {
                        try store.drainAll();
                    }
                    if (store.freeRamSlots() == 0) {
                        if (!try self.spillColdestRamNodeToDisk(store, matched_nids.items[lb..])) {
                            bound_count = lb;
                            for (lb..matched_nids.items.len) |rb| {
                                unbindSeqBlock(pager, layers, seq_idx, rb);
                            }
                            break;
                        }
                    }
                }
                var min_free_vram: usize = std.math.maxInt(usize);
                for (layers) |fv| {
                    min_free_vram = @min(min_free_vram, pager.freeBlocksRemaining(fv));
                }
                const batch_cap = @min(KvOffloadMod.DISK_WAVE_QD, @min(min_free_vram, store.freeRamSlots()));
                if (batch_cap >= 2) {
                    var d_buf: [KvOffloadMod.DISK_WAVE_QD]u32 = undefined;
                    var r_buf: [KvOffloadMod.DISK_WAVE_QD]u32 = undefined;
                    var n_buf: [KvOffloadMod.DISK_WAVE_QD]u32 = undefined;
                    var b_cnt: usize = 0;
                    for (matched_nids.items[lb..]) |cand_nid| {
                        if (self.nodes.items[cand_nid].tier != .disk) break;
                        d_buf[b_cnt] = self.nodes.items[cand_nid].offload_slot;
                        n_buf[b_cnt] = cand_nid;
                        b_cnt += 1;
                        if (b_cnt == batch_cap) break;
                    }
                    if (b_cnt >= 2) {
                        try store.stageDiskSlotsToRam(d_buf[0..b_cnt], r_buf[0..b_cnt]);
                        for (n_buf[0..b_cnt], 0..) |bnid, bi| {
                            self.nodes.items[bnid].tier = .ram;
                            self.nodes.items[bnid].offload_slot = r_buf[bi];
                            if (self.offloaded_disk_blocks > 0) self.offloaded_disk_blocks -= 1;
                            self.offloaded_ram_blocks += 1;
                        }
                    } else {
                        const dslot = self.nodes.items[nid].offload_slot;
                        const rslot = try store.stageDiskToRam(dslot);
                        self.nodes.items[nid].tier = .ram;
                        self.nodes.items[nid].offload_slot = rslot;
                        if (self.offloaded_disk_blocks > 0) self.offloaded_disk_blocks -= 1;
                        self.offloaded_ram_blocks += 1;
                    }
                } else {
                    const dslot = self.nodes.items[nid].offload_slot;
                    const rslot = try store.stageDiskToRam(dslot);
                    self.nodes.items[nid].tier = .ram;
                    self.nodes.items[nid].offload_slot = rslot;
                    if (self.offloaded_disk_blocks > 0) self.offloaded_disk_blocks -= 1;
                    self.offloaded_ram_blocks += 1;
                }
            }

            const pblocks = self.nodePhysBlocksMut(nid);
            for (layers, 0..) |fv, fi| {
                const max_l = pager.maxLogicalBlocksForLayer(fv);
                const tbl_idx = seq_idx * max_l + lb;
                const cur = pager.host_tables[fv][tbl_idx];
                if (cur != KvPagerMod.TAP_NONE) {
                    releasePagerSlot(pager, fv, cur);
                    pager.host_tables[fv][tbl_idx] = KvPagerMod.TAP_NONE;
                }
                const fc = pager.free_counts[fv];
                std.debug.assert(fc > 0);
                const pb = pager.free_stacks[fv][fc - 1];
                pager.free_counts[fv] = fc - 1;
                pblocks[fi] = pb;
                pager.host_tables[fv][tbl_idx] = pb;
                pager.ref_counts[fv][pb] = 2;
                pager.markDirty(fv, seq_idx, lb);
            }

            const rslot = self.nodes.items[nid].offload_slot;
            try store.enqueuePromoteBlockSet(pager, layers, pblocks, rslot);
            try promoted_ram_slots.append(self.allocator, rslot);
            self.nodes.items[nid].tier = .vram;
            self.nodes.items[nid].offload_slot = vpage.NONE;
            self.nodes.items[nid].gen +%= 1;
            if (self.offloaded_ram_blocks > 0) self.offloaded_ram_blocks -= 1;
            if (self.nodes.items[nid].parent) |pid| {
                self.nodes.items[pid].vram_child_count += 1;
                self.syncNodeLists(pid);
            }
            if (self.nodes.items[nid].protected) {
                self.protected_vram_count += 1;
                self.enforceProtectedVramCap(nid);
            }
            self.syncNodeLists(nid);
        }

        try store.finishPromoteBatch(q_compute, promoted_ram_slots.items);

        var last_nid: ?u32 = null;
        var snap_slot: ?u32 = null;
        var snap_tokens: usize = 0;
        for (matched_nids.items[0..bound_count], 0..) |nid, lb| {
            last_nid = nid;
            if (self.nodes.items[nid].pinned_snapshot_slot) |ss| {
                snap_slot = ss;
                snap_tokens = (lb + 1) * BLOCK_SIZE;
            }
        }
        return .{
            .matched_tokens = bound_count * BLOCK_SIZE,
            .matched_blocks = bound_count,
            .last_node_id = last_nid,
            .snapshot_slot = snap_slot,
            .snapshot_tokens = snap_tokens,
        };
    }

    fn containsNid(nids: []const u32, target: u32) bool {
        for (nids) |nid| {
            if (nid == target) return true;
        }
        return false;
    }

    fn spillColdestRamNodeToDisk(self: *RadixTree, store: *KvOffloadMod.KvOffloadStore, exclude_nids: []const u32) !bool {
        if (!store.hasDisk()) return false;
        var best_id: ?u32 = null;
        for (self.nodes.items, 0..) |n, idx| {
            const nid: u32 = @intCast(idx);
            if (!n.alive or n.tier != .ram or n.offload_slot == vpage.NONE or n.spotlight_pinned) continue;
            if (containsNid(exclude_nids, nid)) continue;
            if (best_id == null or isColderCandidate(n, self.nodes.items[best_id.?])) {
                best_id = nid;
            }
        }
        if (best_id == null and exclude_nids.len > 0) {
            for (self.nodes.items, 0..) |n, idx| {
                const nid: u32 = @intCast(idx);
                if (!n.alive or n.tier != .ram or n.offload_slot == vpage.NONE or n.spotlight_pinned) continue;
                if (best_id == null or isColderCandidate(n, self.nodes.items[best_id.?])) {
                    best_id = nid;
                }
            }
        }
        const nid = best_id orelse return false;
        const dslot = try store.spillRamToDisk(self.nodes.items[nid].offload_slot);
        self.nodes.items[nid].tier = .disk;
        self.nodes.items[nid].offload_slot = dslot;
        if (self.offloaded_ram_blocks > 0) self.offloaded_ram_blocks -= 1;
        self.offloaded_disk_blocks += 1;
        return true;
    }

    fn nodeCanDemote(self: *const RadixTree, pager: *const KvPagerMod.KvPager, nid: u32) bool {
        const node = &self.nodes.items[nid];
        if (!node.alive or node.tier != .vram) return false;
        // Spotlight-pinned spans (reusing `protected`) must stay VRAM-resident and never demote.
        if (node.spotlight_pinned) return false;
        const pblocks = self.nodePhysBlocks(nid);
        for (self.trackedLayers(), 0..) |fv, fi| {
            const pb = pblocks[fi];
            if (pb == KvPagerMod.TAP_NONE or pager.ref_counts[fv][pb] > 1) return false;
        }
        return true;
    }

    fn findTailDemoteCandidate(self: *const RadixTree, pager: *const KvPagerMod.KvPager) ?u32 {
        const starts = [_]struct { tail: u32, kind: ListKind }{
            .{ .tail = self.prob_tail, .kind = .slru },
            .{ .tail = self.f_prob_tail, .kind = .frontier },
            .{ .tail = self.prot_tail, .kind = .slru },
            .{ .tail = self.f_prot_tail, .kind = .frontier },
        };
        for (starts) |st| {
            var cur = st.tail;
            while (cur != vpage.NONE) {
                if (self.nodeCanDemote(pager, cur)) return cur;
                cur = if (st.kind == .slru) self.nodes.items[cur].slru_prev else self.nodes.items[cur].frontier_prev;
            }
        }
        return null;
    }

    /// Demotes coldest unpinned VRAM RadixTree nodes to `store` via O(1) SLRU tail pops
    /// (probationary leaves -> probationary frontier -> protected leaves -> protected frontier),
    /// freeing VRAM blocks.
    pub fn demoteLruToOffload(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        store: *KvOffloadMod.KvOffloadStore,
        target_blocks: usize,
    ) !usize {
        if (target_blocks == 0) return 0;
        const layers = self.trackedLayers();
        var batch_rslots = std.ArrayList(u32).empty;
        defer batch_rslots.deinit(self.allocator);
        errdefer store.pending_demote_descs.clearRetainingCapacity();

        var demoted: usize = 0;
        while (demoted < target_blocks) {
            const dem_id = self.findTailDemoteCandidate(pager) orelse break;

            if (store.freeRamSlots() == 0) {
                if (batch_rslots.items.len > 0) {
                    try store.finishDemoteBatch(batch_rslots.items);
                    batch_rslots.clearRetainingCapacity();
                    try store.drainAll();
                }
                store.pollCompletions();
                if (store.freeRamSlots() == 0 and store.hasPendingBatches()) {
                    try store.drainAll();
                }
                if (store.freeRamSlots() == 0) {
                    if (!try self.spillColdestRamNodeToDisk(store, &.{})) break;
                }
            }

            const pblocks = self.nodePhysBlocksMut(dem_id);
            const rslot = try store.allocRamSlot();
            errdefer store.freeRamSlot(rslot);
            try store.enqueueDemoteBlockSet(pager, layers, pblocks, rslot);
            try batch_rslots.append(self.allocator, rslot);

            if (self.nodes.items[dem_id].protected and self.protected_vram_count > 0) {
                self.protected_vram_count -= 1;
            }
            self.nodes.items[dem_id].tier = .ram;
            self.nodes.items[dem_id].offload_slot = rslot;
            self.nodes.items[dem_id].gen +%= 1;
            self.syncNodeLists(dem_id);
            if (self.nodes.items[dem_id].parent) |pid| {
                if (self.nodes.items[pid].vram_child_count > 0) {
                    self.nodes.items[pid].vram_child_count -= 1;
                }
                self.syncNodeLists(pid);
            }
            self.offloaded_ram_blocks += 1;

            for (layers, 0..) |fv, fi| {
                releasePagerSlot(pager, fv, pblocks[fi]);
                pblocks[fi] = KvPagerMod.TAP_NONE;
            }
            demoted += 1;
        }
        if (batch_rslots.items.len > 0) {
            try store.finishDemoteBatch(batch_rslots.items);
        }
        if (demoted > 0) try store.drainAll();
        return demoted;
    }

    /// Inserts all complete 16-token blocks of `tokens` held by `seq_idx` in `pager` into the
    /// RadixTree, incrementing `pager.ref_counts` once per tree-held block.
    pub fn insertFromSeq(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        seq_idx: usize,
        tokens: []const u32,
        snapshot_slot: ?u32,
    ) !?u32 {
        return self.insertFromSeqSalted(pager, seq_idx, tokens, snapshot_slot, 0);
    }

    pub fn insertFromSeqSalted(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        seq_idx: usize,
        tokens: []const u32,
        snapshot_slot: ?u32,
        steer_salt: u128,
    ) !?u32 {
        const n_full_blks = tokens.len / BLOCK_SIZE;
        if (n_full_blks == 0) return null;

        const layers = self.trackedLayers();
        var phys_tmp: [MAX_TRACKED_LAYERS]u32 = undefined;
        self.tick += 1;
        var parent: ?u32 = null;
        for (0..n_full_blks) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlockSalted(blk_ptr, steer_salt);
            if (self.findChildSalted(parent, blk_ptr, h, steer_salt)) |existing| {
                self.touchNode(existing);
                // Reconcile duplicate physical blocks if an earlier orphaned copy differs from seq_idx.
                if (self.nodes.items[existing].tier == .vram) {
                    const dst_pblocks = self.nodePhysBlocksMut(existing);
                    var can_adopt = true;
                    var differs = false;
                    for (layers, 0..) |fv, fi| {
                        const max_l = pager.maxLogicalBlocksForLayer(fv);
                        if (lb >= max_l) {
                            can_adopt = false;
                            break;
                        }
                        const phys = pager.host_tables[fv][seq_idx * max_l + lb];
                        if (phys == KvPagerMod.TAP_NONE) {
                            can_adopt = false;
                            break;
                        }
                        phys_tmp[fi] = phys;
                        const old_pb = dst_pblocks[fi];
                        if (phys != old_pb) {
                            differs = true;
                            if (old_pb == KvPagerMod.TAP_NONE or pager.ref_counts[fv][old_pb] != 1) {
                                can_adopt = false;
                                break;
                            }
                        }
                    }
                    if (can_adopt and differs) {
                        for (layers, 0..) |fv, fi| {
                            const new_pb = phys_tmp[fi];
                            const old_pb = dst_pblocks[fi];
                            if (new_pb != old_pb) {
                                pager.ref_counts[fv][new_pb] += 1;
                                releasePagerSlot(pager, fv, old_pb);
                                dst_pblocks[fi] = new_pb;
                            }
                        }
                    }
                }
                if (lb + 1 == n_full_blks and snapshot_slot != null) {
                    self.nodes.items[existing].pinned_snapshot_slot = snapshot_slot;
                }
                parent = existing;
                continue;
            }

            for (layers, 0..) |fv, fi| {
                const max_l = pager.maxLogicalBlocksForLayer(fv);
                if (lb >= max_l) return error.OutOfMemory;
                const phys = pager.host_tables[fv][seq_idx * max_l + lb];
                if (phys == KvPagerMod.TAP_NONE) return error.UnallocatedBlock;
                phys_tmp[fi] = phys;
            }

            const new_id = try self.appendOrRecycleNode(
                parent,
                blk_ptr,
                h,
                steer_salt,
                phys_tmp[0..self.tracked_len],
                if (lb + 1 == n_full_blks) snapshot_slot else null,
            );
            for (layers, 0..) |fv, fi| {
                pager.ref_counts[fv][phys_tmp[fi]] += 1;
            }
            parent = new_id;
        }
        return parent;
    }

    fn appendOrRecycleNode(
        self: *RadixTree,
        parent: ?u32,
        blk_ptr: *const [BLOCK_SIZE]u32,
        h: u64,
        steer_salt: u128,
        phys: []const u32,
        snap_slot: ?u32,
    ) !u32 {
        std.debug.assert(phys.len == self.tracked_len);
        const depth: u16 = if (parent) |pid| self.nodes.items[pid].depth +| 1 else 0;
        const ctx_hash: u64 = if (parent) |pid|
            ChunkReuseIndex.chainContextHash(
                self.nodes.items[pid].context_hash,
                &self.nodes.items[pid].tokens,
                self.nodes.items[pid].steer_salt,
            )
        else
            0;
        const ek = edgeKey(parent, h);
        const prev_head = self.edge_head.get(ek);
        const new_id: u32 = if (self.free_node_ids.pop()) |recycled_id| blk_reuse: {
            const dst_pblocks = self.nodePhysBlocksMut(recycled_id);
            @memcpy(dst_pblocks, phys);
            const next_gen = self.nodes.items[recycled_id].gen +% 1;
            self.nodes.items[recycled_id] = .{
                .id = recycled_id,
                .parent = parent,
                .tokens = blk_ptr.*,
                .block_hash = h,
                .steer_salt = steer_salt,
                .context_hash = ctx_hash,
                .child_count = 0,
                .last_used_tick = self.tick,
                .pinned_snapshot_slot = snap_slot,
                .depth = depth,
                .alive = true,
                .gen = next_gen,
            };
            self.edge_next.items[recycled_id] = prev_head;
            self.edge_head.put(ek, recycled_id) catch |err| {
                self.nodes.items[recycled_id].alive = false;
                self.nodes.items[recycled_id].parent = null;
                self.edge_next.items[recycled_id] = null;
                self.free_node_ids.append(self.allocator, recycled_id) catch {};
                return err;
            };
            break :blk_reuse recycled_id;
        } else blk_new: {
            const nid: u32 = @intCast(self.nodes.items.len);
            // Pre-reserve free_node_ids so eviction paths (including evictSemanticChunk) never allocate.
            try self.free_node_ids.ensureTotalCapacity(self.allocator, @as(usize, nid) + 1);
            try self.phys_blocks_pool.appendSlice(self.allocator, phys);
            errdefer self.phys_blocks_pool.shrinkRetainingCapacity(@as(usize, nid) * self.tracked_len);
            try self.nodes.append(self.allocator, .{
                .id = nid,
                .parent = parent,
                .tokens = blk_ptr.*,
                .block_hash = h,
                .steer_salt = steer_salt,
                .context_hash = ctx_hash,
                .child_count = 0,
                .last_used_tick = self.tick,
                .pinned_snapshot_slot = snap_slot,
                .depth = depth,
                .alive = true,
            });
            errdefer _ = self.nodes.pop();
            try self.edge_next.append(self.allocator, prev_head);
            errdefer _ = self.edge_next.pop();
            try self.edge_head.put(ek, nid);
            break :blk_new nid;
        };

        if (parent) |pid| {
            self.nodes.items[pid].child_count += 1;
            self.nodes.items[pid].vram_child_count += 1;
            self.syncNodeLists(pid);
        }
        self.syncNodeLists(new_id);
        self.cached_blocks += 1;
        return new_id;
    }

    fn detachEvictedNode(self: *RadixTree, ev_id: u32, was_vram: bool) void {
        const node = &self.nodes.items[ev_id];
        const parent = node.parent;
        self.unlinkEdge(parent, node.block_hash, ev_id);
        node.parent = null;
        node.alive = false;
        node.gen +%= 1;
        node.protected = false;
        node.tier = .none;
        self.syncNodeLists(ev_id);
        self.free_node_ids.append(self.allocator, ev_id) catch {};
        if (parent) |pid| {
            if (self.nodes.items[pid].child_count > 0) self.nodes.items[pid].child_count -= 1;
            if (was_vram and self.nodes.items[pid].vram_child_count > 0) {
                self.nodes.items[pid].vram_child_count -= 1;
            }
            self.syncNodeLists(pid);
        }
        if (self.cached_blocks > 0) self.cached_blocks -= 1;
    }

    /// Inserts all complete 16-token blocks of `tokens` backed by uniform single-ID physical blocks
    /// (`seq_blocks[lb]` shared across all layers) into the RadixTree, retaining each tree-held block.
    pub fn insertUniformBlocks(
        self: *RadixTree,
        pool: UniformBlockPool,
        seq_blocks: []const u32,
        tokens: []const u32,
        snapshot_slot: ?u32,
    ) !?u32 {
        return self.insertUniformBlocksSalted(pool, seq_blocks, tokens, snapshot_slot, 0);
    }

    pub fn insertUniformBlocksSalted(
        self: *RadixTree,
        pool: UniformBlockPool,
        seq_blocks: []const u32,
        tokens: []const u32,
        snapshot_slot: ?u32,
        steer_salt: u128,
    ) !?u32 {
        std.debug.assert(self.tracked_len == 1);
        const n_full_blks = @min(seq_blocks.len, tokens.len / BLOCK_SIZE);
        if (n_full_blks == 0) return null;

        self.tick += 1;
        var parent: ?u32 = null;
        for (0..n_full_blks) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlockSalted(blk_ptr, steer_salt);
            const new_pb = seq_blocks[lb];
            if (self.findChildSalted(parent, blk_ptr, h, steer_salt)) |existing| {
                self.touchNode(existing);
                const dst_pblocks = self.nodePhysBlocksMut(existing);
                const old_pb = dst_pblocks[0];
                if (new_pb != old_pb and old_pb != KvPagerMod.TAP_NONE and pool.ref_counts[old_pb] == 1) {
                    pool.ref_counts[new_pb] += 1;
                    pool.releaseFn(pool.ctx, old_pb);
                    dst_pblocks[0] = new_pb;
                }
                if (lb + 1 == n_full_blks and snapshot_slot != null) {
                    self.nodes.items[existing].pinned_snapshot_slot = snapshot_slot;
                }
                parent = existing;
                continue;
            }
            const phys_arr = [_]u32{new_pb};
            const new_id = try self.appendOrRecycleNode(
                parent,
                blk_ptr,
                h,
                steer_salt,
                &phys_arr,
                if (lb + 1 == n_full_blks) snapshot_slot else null,
            );
            pool.ref_counts[new_pb] += 1;
            parent = new_id;
        }
        return parent;
    }

    /// Matches the longest prefix up to `max_usable_blocks` that ends at a pinned snapshot slot,
    /// retains those uniform physical blocks, and appends them to `out_blocks`.
    pub fn bindPrefixUniform(
        self: *RadixTree,
        out_blocks: *std.ArrayList(u32),
        allocator: std.mem.Allocator,
        pool: UniformBlockPool,
        tokens: []const u32,
        max_usable_blocks: usize,
    ) !MatchResult {
        return self.bindPrefixUniformSalted(out_blocks, allocator, pool, tokens, max_usable_blocks, 0);
    }

    pub fn bindPrefixUniformSalted(
        self: *RadixTree,
        out_blocks: *std.ArrayList(u32),
        allocator: std.mem.Allocator,
        pool: UniformBlockPool,
        tokens: []const u32,
        max_usable_blocks: usize,
        steer_salt: u128,
    ) !MatchResult {
        std.debug.assert(self.tracked_len == 1);
        const limit = @min(tokens.len / BLOCK_SIZE, max_usable_blocks);
        if (limit == 0) return .{
            .matched_tokens = 0,
            .matched_blocks = 0,
            .last_node_id = null,
            .snapshot_slot = null,
            .snapshot_tokens = 0,
        };

        self.tick += 1;
        var parent: ?u32 = null;
        var matched: usize = 0;
        var snap_slot: ?u32 = null;
        var snap_blocks: usize = 0;
        var snap_nid: ?u32 = null;
        var path_nids = std.ArrayList(u32).empty;
        defer path_nids.deinit(allocator);

        for (0..limit) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlockSalted(blk_ptr, steer_salt);
            const nid = self.findChildSalted(parent, blk_ptr, h, steer_salt) orelse break;
            self.touchNode(nid);
            try path_nids.append(allocator, nid);
            matched += 1;
            parent = nid;
            if (self.nodes.items[nid].pinned_snapshot_slot) |ss| {
                snap_slot = ss;
                snap_blocks = matched;
                snap_nid = nid;
            }
        }
        if (snap_slot == null or snap_blocks == 0) {
            return .{
                .matched_tokens = 0,
                .matched_blocks = 0,
                .last_node_id = snap_nid,
                .snapshot_slot = null,
                .snapshot_tokens = 0,
            };
        }

        try out_blocks.ensureTotalCapacity(allocator, out_blocks.items.len + snap_blocks);
        for (path_nids.items[0..snap_blocks]) |nid| {
            const pb = self.nodePhysBlocks(nid)[0];
            std.debug.assert(pb != KvPagerMod.TAP_NONE);
            pool.ref_counts[pb] += 1;
            out_blocks.appendAssumeCapacity(pb);
        }
        return .{
            .matched_tokens = snap_blocks * BLOCK_SIZE,
            .matched_blocks = snap_blocks,
            .last_node_id = snap_nid,
            .snapshot_slot = snap_slot,
            .snapshot_tokens = snap_blocks * BLOCK_SIZE,
            .vram_snapshot_blocks = snap_blocks,
        };
    }

    /// Evicts coldest unreferenced uniform-pool leaf nodes (ref_count <= 1), releasing physical blocks
    /// back to `pool` and collecting any detached snapshot slot IDs.
    fn isUniformChunkMemberActive(
        self: *const RadixTree,
        pool: UniformBlockPool,
        chunk_id: u32,
        exclude_nid: ?u32,
    ) bool {
        if (chunk_id == 0) return false;
        for (self.nodes.items, 0..) |n, idx| {
            const nid: u32 = @intCast(idx);
            if (exclude_nid) |ex| {
                if (nid == ex) continue;
            }
            if (!n.alive or !n.chunk_cohesive or n.chunk_id != chunk_id) continue;
            if (n.spotlight_pinned) return true;
            const pb = self.nodePhysBlocks(nid)[0];
            if (pb != KvPagerMod.TAP_NONE and pool.ref_counts[pb] > 1) return true;
        }
        return false;
    }

    pub fn evictUniformLru(
        self: *RadixTree,
        pool: UniformBlockPool,
        target_blocks: usize,
        freed_snaps: ?*std.ArrayList(u32),
        snap_alloc: ?std.mem.Allocator,
    ) usize {
        std.debug.assert(self.tracked_len == 1);
        var freed: usize = 0;
        while (freed < target_blocks) {
            const tails = [_]u32{ self.prob_tail, self.prot_tail };
            var ev_id_opt: ?u32 = null;
            for (tails) |start| {
                var cur = start;
                while (cur != vpage.NONE) {
                    const n = &self.nodes.items[cur];
                    const pb = self.nodePhysBlocks(cur)[0];
                    const chunk_blocked = n.chunk_cohesive and n.chunk_id != 0 and
                        self.isUniformChunkMemberActive(pool, n.chunk_id, cur);
                    if (n.alive and n.child_count == 0 and !n.spotlight_pinned and !chunk_blocked and
                        (pb == KvPagerMod.TAP_NONE or pool.ref_counts[pb] <= 1))
                    {
                        ev_id_opt = cur;
                        break;
                    }
                    cur = n.slru_prev;
                }
                if (ev_id_opt != null) break;
            }
            const ev_id = ev_id_opt orelse break;
            const node = &self.nodes.items[ev_id];
            if (node.pinned_snapshot_slot) |ss| {
                if (freed_snaps) |fs| {
                    if (snap_alloc) |sa| {
                        fs.append(sa, ss) catch break;
                    }
                }
                node.pinned_snapshot_slot = null;
            }
            const pblocks = self.nodePhysBlocksMut(ev_id);
            const pb = pblocks[0];
            if (pb != KvPagerMod.TAP_NONE) {
                pool.releaseFn(pool.ctx, pb);
                pblocks[0] = KvPagerMod.TAP_NONE;
            }
            self.detachEvictedNode(ev_id, true);
            freed += 1;
        }
        return freed;
    }

    pub fn clearUniformAll(self: *RadixTree, pool: UniformBlockPool) usize {
        return self.evictUniformLru(pool, std.math.maxInt(usize), null, null);
    }

    fn nodeCanEvict(self: *const RadixTree, pager: *const KvPagerMod.KvPager, nid: u32, include_offloaded: bool) bool {
        const node = &self.nodes.items[nid];
        if (!node.alive or node.child_count != 0) return false;
        if (node.spotlight_pinned) return false;
        if (!include_offloaded and node.tier != .vram) return false;
        if (node.tier == .vram) {
            const pblocks = self.nodePhysBlocks(nid);
            // Evictable only when the RadixTree itself is the sole remaining holder (ref_count <= 1)
            for (self.trackedLayers(), 0..) |fv, fi| {
                const pb = pblocks[fi];
                if (pb != KvPagerMod.TAP_NONE and pager.ref_counts[fv][pb] > 1) return false;
            }
        }
        // ChunkKV cohesion: prevent mid-chunk orphan eviction while any sibling in the chunk is active/pinned.
        if (node.chunk_cohesive and node.chunk_id != 0) {
            if (self.isChunkMemberActive(pager, node.chunk_id, nid)) return false;
        }
        return true;
    }

    /// Marks alive nodes as members of an atomic ChunkKV semantic chunk (arXiv:2502.00299).
    pub fn markSemanticChunk(self: *RadixTree, node_ids: []const u32, chunk_id: u32) !void {
        if (chunk_id == 0) return error.InvalidArgs;
        for (node_ids) |nid| {
            if (nid >= self.nodes.items.len or !self.nodes.items[nid].alive) return error.InvalidArgs;
        }
        for (node_ids) |nid| {
            self.nodes.items[nid].chunk_id = chunk_id;
            self.nodes.items[nid].chunk_cohesive = true;
        }
    }

    pub fn chunkMemberCount(self: *const RadixTree, chunk_id: u32) usize {
        if (chunk_id == 0) return 0;
        var count: usize = 0;
        for (self.nodes.items) |n| {
            if (n.alive and n.chunk_cohesive and n.chunk_id == chunk_id) count += 1;
        }
        return count;
    }

    pub fn isChunkMemberActive(
        self: *const RadixTree,
        pager: *const KvPagerMod.KvPager,
        chunk_id: u32,
        exclude_nid: ?u32,
    ) bool {
        if (chunk_id == 0) return false;
        for (self.nodes.items, 0..) |n, idx| {
            const nid: u32 = @intCast(idx);
            if (exclude_nid) |ex| {
                if (nid == ex) continue;
            }
            if (!n.alive or !n.chunk_cohesive or n.chunk_id != chunk_id) continue;
            if (n.spotlight_pinned) return true;
            if (n.tier == .vram) {
                const pblocks = self.nodePhysBlocks(nid);
                for (self.trackedLayers(), 0..) |fv, fi| {
                    const pb = pblocks[fi];
                    if (pb != KvPagerMod.TAP_NONE and pager.ref_counts[fv][pb] > 1) return true;
                }
            }
        }
        return false;
    }

    /// Atomically evicts all members of a ChunkKV semantic chunk bottom-up.
    /// If ANY member is spotlight-pinned or actively referenced, evicts 0 blocks.
    pub fn evictSemanticChunk(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        store_opt: ?*KvOffloadMod.KvOffloadStore,
        chunk_id: u32,
        tombstones_opt: ?*RecallableTombstoneTable,
    ) usize {
        if (chunk_id == 0) return 0;
        if (self.isChunkMemberActive(pager, chunk_id, null)) return 0;
        // Preflight: verify every alive child of a chunk member also belongs to `chunk_id`
        // so bottom-up eviction cannot detach a leaf and then stall on an internal node.
        for (self.nodes.items) |n| {
            if (!n.alive) continue;
            const pid = n.parent orelse continue;
            if (pid >= self.nodes.items.len) continue;
            const p = &self.nodes.items[pid];
            if (p.alive and p.chunk_cohesive and p.chunk_id == chunk_id) {
                if (!(n.chunk_cohesive and n.chunk_id == chunk_id)) return 0;
            }
        }
        // Preflight: offloaded (.ram/.disk) chunk members require either a store to free
        // their backing slot or a tombstone table with enough capacity to retain ownership.
        if (store_opt == null) {
            var need_slots: usize = 0;
            for (self.nodes.items) |n| {
                if (n.alive and n.chunk_cohesive and n.chunk_id == chunk_id and
                    (n.tier == .ram or n.tier == .disk) and n.offload_slot != vpage.NONE)
                {
                    need_slots += 1;
                }
            }
            if (need_slots > 0) {
                const tb = tombstones_opt orelse return 0;
                var avail_slots: usize = 0;
                for (tb.entries) |e| {
                    if (!e.valid or !e.owns_backing or e.offload_slot == vpage.NONE) {
                        avail_slots += 1;
                        if (avail_slots >= need_slots) break;
                    }
                }
                if (avail_slots < need_slots) return 0;
            }
        }
        const layers = self.trackedLayers();
        var evicted: usize = 0;
        while (true) {
            var leaf_opt: ?u32 = null;
            for (self.nodes.items, 0..) |n, idx| {
                if (n.alive and n.chunk_cohesive and n.chunk_id == chunk_id and n.child_count == 0) {
                    leaf_opt = @intCast(idx);
                    break;
                }
            }
            const ev_id = leaf_opt orelse break;
            const node = &self.nodes.items[ev_id];
            const was_vram = (node.tier == .vram);
            var backing_retained = false;
            if (tombstones_opt) |tb| {
                if ((node.tier == .ram or node.tier == .disk) and node.offload_slot != vpage.NONE) {
                    if (!tb.recordRetainingSlot(node, node.block_hash, node.offload_slot, node.tier, self.tick, store_opt)) {
                        break;
                    }
                    backing_retained = true;
                }
            }
            switch (node.tier) {
                .vram => {
                    if (node.protected and self.protected_vram_count > 0) {
                        self.protected_vram_count -= 1;
                    }
                    const pblocks = self.nodePhysBlocksMut(ev_id);
                    for (layers, 0..) |fv, fi| {
                        releasePagerSlot(pager, fv, pblocks[fi]);
                        pblocks[fi] = KvPagerMod.TAP_NONE;
                    }
                },
                .ram => {
                    if (!backing_retained) {
                        if (store_opt) |st| st.freeRamSlot(node.offload_slot);
                    }
                    node.offload_slot = vpage.NONE;
                    if (self.offloaded_ram_blocks > 0) self.offloaded_ram_blocks -= 1;
                },
                .disk => {
                    if (!backing_retained) {
                        if (store_opt) |st| st.freeDiskSlot(node.offload_slot);
                    }
                    node.offload_slot = vpage.NONE;
                    if (self.offloaded_disk_blocks > 0) self.offloaded_disk_blocks -= 1;
                },
                .none => {},
            }
            self.detachEvictedNode(ev_id, was_vram);
            evicted += 1;
        }
        return evicted;
    }

    pub fn recordTombstoneForNode(
        self: *const RadixTree,
        table: *RecallableTombstoneTable,
        nid: u32,
        summary_digest: u64,
        offload_slot: u32,
        prior_tier: vpage.Tier,
    ) !void {
        if (nid >= self.nodes.items.len or !self.nodes.items[nid].alive) return error.InvalidArgs;
        table.record(&self.nodes.items[nid], summary_digest, offload_slot, prior_tier, self.tick);
    }

    pub fn detachSnapshotSlot(self: *RadixTree, ss: u32) void {
        for (self.nodes.items) |*node| {
            if (node.alive) {
                if (node.pinned_snapshot_slot) |ps| {
                    if (ps == ss) node.pinned_snapshot_slot = null;
                }
            }
        }
    }

    pub fn detachAllSnapshots(self: *RadixTree) void {
        for (self.nodes.items) |*node| {
            if (node.alive) node.pinned_snapshot_slot = null;
        }
    }

    fn findTailEvictCandidate(self: *const RadixTree, pager: *const KvPagerMod.KvPager, include_offloaded: bool) ?u32 {
        const tails = [_]u32{ self.prob_tail, self.prot_tail };
        for (tails) |start| {
            var cur = start;
            while (cur != vpage.NONE) {
                if (self.nodeCanEvict(pager, cur, include_offloaded)) return cur;
                cur = self.nodes.items[cur].slru_prev;
            }
        }
        if (include_offloaded) {
            var best_id: ?u32 = null;
            for (self.nodes.items, 0..) |n, idx| {
                const nid: u32 = @intCast(idx);
                if (!self.nodeCanEvict(pager, nid, true)) continue;
                if (best_id == null or isColderCandidate(n, self.nodes.items[best_id.?])) {
                    best_id = nid;
                }
            }
            return best_id;
        }
        return null;
    }

    pub fn evictLruWithSnapsEx(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        store_opt: ?*KvOffloadMod.KvOffloadStore,
        target_blocks: usize,
        freed_snaps: ?*std.ArrayList(u32),
        snap_alloc: ?std.mem.Allocator,
        include_offloaded: bool,
    ) usize {
        const layers = self.trackedLayers();
        var freed: usize = 0;
        while (freed < target_blocks) {
            const ev_id = self.findTailEvictCandidate(pager, include_offloaded) orelse break;
            const node = &self.nodes.items[ev_id];
            const was_vram = (node.tier == .vram);
            if (node.pinned_snapshot_slot) |ss| {
                var append_failed = false;
                if (freed_snaps) |fs| {
                    if (snap_alloc) |sa| {
                        fs.append(sa, ss) catch {
                            append_failed = true;
                        };
                    }
                }
                if (append_failed) break;
                node.pinned_snapshot_slot = null;
            }
            switch (node.tier) {
                .vram => {
                    if (node.protected and self.protected_vram_count > 0) {
                        self.protected_vram_count -= 1;
                    }
                    const pblocks = self.nodePhysBlocksMut(ev_id);
                    for (layers, 0..) |fv, fi| {
                        releasePagerSlot(pager, fv, pblocks[fi]);
                        pblocks[fi] = KvPagerMod.TAP_NONE;
                    }
                },
                .ram => {
                    if (store_opt) |st| st.freeRamSlot(node.offload_slot);
                    node.offload_slot = vpage.NONE;
                    if (self.offloaded_ram_blocks > 0) self.offloaded_ram_blocks -= 1;
                },
                .disk => {
                    if (store_opt) |st| st.freeDiskSlot(node.offload_slot);
                    node.offload_slot = vpage.NONE;
                    if (self.offloaded_disk_blocks > 0) self.offloaded_disk_blocks -= 1;
                },
                .none => {},
            }
            self.detachEvictedNode(ev_id, was_vram);
            freed += 1;
        }
        return freed;
    }

    /// Evicts oldest unpinned leaf blocks via LRU until `freed_blocks >= target_blocks`
    /// (or no evictable leaves remain), collecting any released snapshot slot IDs.
    pub fn evictLruWithSnaps(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        target_blocks: usize,
        freed_snaps: ?*std.ArrayList(u32),
        snap_alloc: ?std.mem.Allocator,
    ) usize {
        return self.evictLruWithSnapsEx(pager, null, target_blocks, freed_snaps, snap_alloc, false);
    }

    /// Evicts oldest unpinned leaf blocks via LRU until `freed_blocks >= target_blocks`
    /// (or no evictable leaves remain). Returns number of cached blocks freed.
    pub fn evictLru(self: *RadixTree, pager: *KvPagerMod.KvPager, target_blocks: usize) usize {
        return self.evictLruWithSnaps(pager, target_blocks, null, null);
    }

    pub fn clearAll(self: *RadixTree, pager: *KvPagerMod.KvPager) usize {
        return self.evictLru(pager, std.math.maxInt(usize));
    }

    pub fn clearAllWithOffload(self: *RadixTree, pager: *KvPagerMod.KvPager, store_opt: ?*KvOffloadMod.KvOffloadStore) usize {
        return self.evictLruWithSnapsEx(pager, store_opt, std.math.maxInt(usize), null, null, true);
    }
};

/// Maximum KV heads tracked inline by `HeadBudgetProfile` (zero heap allocation).
pub const MAX_KV_HEADS: usize = 64;
/// Maximum lightweight page digests retained inline by `RecallableTombstoneTable`.
pub const MAX_RECALLABLE_TOMBSTONES: usize = 512;
/// Maximum chunks representable in a single inline `CacheBlendMask` bitset.
pub const MAX_BLEND_CHUNKS: usize = 64;

/// Ada-KV (arXiv:2407.11550) + HeadKV (arXiv:2410.19258) head importance classification.
pub const HeadClass = enum(u8) {
    standard = 0,
    reasoning = 1,
    retrieval = 2,
    sink = 3,

    pub fn defaultWeightQ8(self: HeadClass) u16 {
        return switch (self) {
            .standard => 256, // 1.0x
            .reasoning => 384, // 1.5x
            .retrieval => 512, // 2.0x
            .sink => 640, // 2.5x
        };
    }
};

/// Zero-allocation head-wise adaptive KV eviction budget allocator (Ada-KV + HeadKV).
pub const HeadBudgetProfile = struct {
    num_heads: u16 = 0,
    classes: [MAX_KV_HEADS]HeadClass = @splat(.standard),
    weights_q8: [MAX_KV_HEADS]u16 = @splat(256),
    alloc_blocks: [MAX_KV_HEADS]u32 = @splat(0),
    total_budget_blocks: u32 = 0,
    min_blocks_per_head: u32 = 1,

    pub fn initUniform(num_heads: u16, total_budget_blocks: u32, min_per_head: u32) !HeadBudgetProfile {
        if (num_heads == 0 or num_heads > MAX_KV_HEADS) return error.InvalidArgs;
        const min_req = std.math.mul(u32, num_heads, min_per_head) catch return error.Overflow;
        if (total_budget_blocks < min_req) return error.BudgetTooSmall;
        var p = HeadBudgetProfile{
            .num_heads = num_heads,
            .total_budget_blocks = total_budget_blocks,
            .min_blocks_per_head = min_per_head,
        };
        try p.allocate();
        return p;
    }

    pub fn setHeadClass(self: *HeadBudgetProfile, head_idx: u16, class: HeadClass) !void {
        if (head_idx >= self.num_heads) return error.InvalidHeadIndex;
        self.classes[head_idx] = class;
        self.weights_q8[head_idx] = class.defaultWeightQ8();
    }

    pub fn setHeadWeightQ8(self: *HeadBudgetProfile, head_idx: u16, weight_q8: u16) !void {
        if (head_idx >= self.num_heads) return error.InvalidHeadIndex;
        if (weight_q8 == 0) return error.InvalidArgs;
        self.weights_q8[head_idx] = weight_q8;
    }

    /// Allocates `total_budget_blocks` proportionally to `weights_q8`, guaranteeing
    /// `min_blocks_per_head` per head and exact budget conservation.
    pub fn allocate(self: *HeadBudgetProfile) !void {
        if (self.num_heads == 0 or self.num_heads > MAX_KV_HEADS) return error.InvalidArgs;
        const min_req = std.math.mul(u32, self.num_heads, self.min_blocks_per_head) catch return error.Overflow;
        if (self.total_budget_blocks < min_req) return error.BudgetTooSmall;

        var weight_sum: u64 = 0;
        for (0..self.num_heads) |h| {
            weight_sum += @max(@as(u16, 1), self.weights_q8[h]);
            self.alloc_blocks[h] = self.min_blocks_per_head;
        }
        const extra: u64 = self.total_budget_blocks - min_req;
        if (extra == 0 or weight_sum == 0) return;

        var distributed: u64 = 0;
        var rem_q16: [MAX_KV_HEADS]u64 = @splat(0);
        for (0..self.num_heads) |h| {
            const w: u64 = @max(@as(u16, 1), self.weights_q8[h]);
            const num = extra * w;
            const add = num / weight_sum;
            rem_q16[h] = ((num % weight_sum) << 16) / weight_sum;
            self.alloc_blocks[h] += @intCast(add);
            distributed += add;
        }
        var leftover: u64 = extra - distributed;
        var used: [MAX_KV_HEADS]bool = @splat(false);
        while (leftover > 0) : (leftover -= 1) {
            var best_h: usize = 0;
            var best_found = false;
            for (0..self.num_heads) |h| {
                if (used[h]) continue;
                if (!best_found or
                    rem_q16[h] > rem_q16[best_h] or
                    (rem_q16[h] == rem_q16[best_h] and self.weights_q8[h] > self.weights_q8[best_h]))
                {
                    best_h = h;
                    best_found = true;
                }
            }
            if (!best_found) break;
            self.alloc_blocks[best_h] += 1;
            used[best_h] = true;
        }
    }

    pub fn budgetForHead(self: *const HeadBudgetProfile, head_idx: u16) u32 {
        if (head_idx >= self.num_heads) return 0;
        return self.alloc_blocks[head_idx];
    }

    pub fn retentionPriority(self: *const HeadBudgetProfile, head_idx: u16) u16 {
        if (head_idx >= self.num_heads) return 0;
        return self.weights_q8[head_idx];
    }
};

/// ArkVale (NeurIPS'24) recallable page tombstone retaining lightweight page digests
/// for demoted RAM/SSD blocks so sparse/needle lookups can recall evicted pages losslessly
/// without full prefill recomputation (arXiv:2604.08426).
pub const RecallableTombstone = struct {
    block_hash: u64 = 0,
    steer_salt: u128 = 0,
    context_hash: u64 = 0,
    position: u32 = 0,
    tokens: [BLOCK_SIZE]u32 = @splat(0),
    summary_digest: u64 = 0,
    prior_tier: vpage.Tier = .none,
    offload_slot: u32 = vpage.NONE,
    evicted_tick: u64 = 0,
    chunk_id: u32 = 0,
    recall_count: u32 = 0,
    lossless_backed: bool = false,
    owns_backing: bool = false,
    valid: bool = false,
};

/// Bounded zero-allocation ring table of ArkVale `RecallableTombstone` entries.
pub const RecallableTombstoneTable = struct {
    entries: [MAX_RECALLABLE_TOMBSTONES]RecallableTombstone = @splat(.{}),
    write_cursor: usize = 0,
    count: usize = 0,
    recalls_hit: u64 = 0,
    recalls_miss: u64 = 0,
    overwrites: u64 = 0,

    fn releaseEntryBacking(entry: *RecallableTombstone, store_opt: ?*KvOffloadMod.KvOffloadStore) !void {
        if (entry.owns_backing and entry.offload_slot != vpage.NONE) {
            const st = store_opt orelse return error.StoreRequired;
            switch (entry.prior_tier) {
                .ram => st.freeRamSlot(entry.offload_slot),
                .disk => st.freeDiskSlot(entry.offload_slot),
                else => return error.InvalidTier,
            }
        }
        entry.owns_backing = false;
        entry.lossless_backed = false;
        entry.offload_slot = vpage.NONE;
    }

    /// Clears non-owning tombstone digests. Refuses (`error.OwnedBackingPresent`) if any
    /// entry still owns a `.ram`/`.disk` backing slot so callers cannot silently leak slots;
    /// use `releaseAll(store_opt)` to return owned backing slots to `KvOffloadStore`.
    pub fn clear(self: *RecallableTombstoneTable) !void {
        for (self.entries) |e| {
            if (e.valid and e.owns_backing and e.offload_slot != vpage.NONE) {
                return error.OwnedBackingPresent;
            }
        }
        self.* = .{};
    }

    /// Releases every owned backing slot via `store_opt` and clears the table.
    /// Fails closed (`error.StoreRequired`) without mutating entries if any owned
    /// backing slot exists and `store_opt == null`.
    pub fn releaseAll(self: *RecallableTombstoneTable, store_opt: ?*KvOffloadMod.KvOffloadStore) !void {
        if (store_opt == null) {
            for (self.entries) |e| {
                if (e.valid and e.owns_backing and e.offload_slot != vpage.NONE) {
                    return error.StoreRequired;
                }
            }
        }
        for (&self.entries) |*e| {
            if (e.valid) try releaseEntryBacking(e, store_opt);
        }
        self.* = .{};
    }

    pub fn len(self: *const RecallableTombstoneTable) usize {
        return self.count;
    }

    fn writeSlot(
        self: *RecallableTombstoneTable,
        node: *const RadixNode,
        summary_digest: u64,
        offload_slot: u32,
        prior_tier: vpage.Tier,
        tick: u64,
        owns_backing: bool,
        store_opt: ?*KvOffloadMod.KvOffloadStore,
    ) bool {
        // Only owned retained slots are tracked as losslessly recallable; borrowed slots cannot be verified live.
        const backed = owns_backing and (prior_tier == .ram or prior_tier == .disk) and offload_slot != vpage.NONE;
        var slot = self.write_cursor;
        // Without a store to free owned backing, never overwrite an entry that still owns a RAM/SSD slot.
        if (store_opt == null and self.entries[slot].valid and
            self.entries[slot].owns_backing and self.entries[slot].offload_slot != vpage.NONE)
        {
            var found: ?usize = null;
            for (1..MAX_RECALLABLE_TOMBSTONES) |step| {
                const cand = (self.write_cursor + step) % MAX_RECALLABLE_TOMBSTONES;
                const ce = self.entries[cand];
                if (!ce.valid or !ce.owns_backing or ce.offload_slot == vpage.NONE) {
                    found = cand;
                    break;
                }
            }
            slot = found orelse return false;
        }
        if (self.entries[slot].valid) {
            releaseEntryBacking(&self.entries[slot], store_opt) catch return false;
            self.overwrites +%= 1;
        } else {
            self.count += 1;
        }
        self.entries[slot] = .{
            .block_hash = node.block_hash,
            .steer_salt = node.steer_salt,
            .context_hash = node.context_hash,
            .position = @as(u32, node.depth) * @as(u32, BLOCK_SIZE),
            .tokens = node.tokens,
            .summary_digest = summary_digest,
            .prior_tier = prior_tier,
            .offload_slot = offload_slot,
            .evicted_tick = tick,
            .chunk_id = node.chunk_id,
            .recall_count = 0,
            .lossless_backed = backed,
            .owns_backing = backed,
            .valid = true,
        };
        self.write_cursor = (slot + 1) % MAX_RECALLABLE_TOMBSTONES;
        return true;
    }

    /// Records a non-owning lightweight page digest (never marked `lossless_backed`).
    pub fn record(
        self: *RecallableTombstoneTable,
        node: *const RadixNode,
        summary_digest: u64,
        offload_slot: u32,
        prior_tier: vpage.Tier,
        tick: u64,
    ) void {
        _ = self.writeSlot(node, summary_digest, offload_slot, prior_tier, tick, false, null);
    }

    /// Records a tombstone transferring ownership of `offload_slot` so the backing slot
    /// cannot be recycled until the tombstone is consumed via `takeByTokens`, overwritten
    /// (freeing the old slot to `store_opt`), or released via `releaseAll`.
    /// Returns `false` if no slot could be recorded without dropping owned backing.
    pub fn recordRetainingSlot(
        self: *RecallableTombstoneTable,
        node: *const RadixNode,
        summary_digest: u64,
        offload_slot: u32,
        prior_tier: vpage.Tier,
        tick: u64,
        store_opt: ?*KvOffloadMod.KvOffloadStore,
    ) bool {
        return self.writeSlot(node, summary_digest, offload_slot, prior_tier, tick, true, store_opt);
    }

    fn matchesCausalKey(
        e: *const RecallableTombstone,
        h: u64,
        tokens: *const [BLOCK_SIZE]u32,
        steer_salt: u128,
        position: u32,
        context_hash: u64,
    ) bool {
        return e.valid and e.lossless_backed and
            e.block_hash == h and
            e.steer_salt == steer_salt and
            e.position == position and
            e.context_hash == context_hash and
            std.mem.eql(u32, &e.tokens, tokens);
    }

    /// Consumes a recallable tombstone matching exact causal identity `(tokens, steer_salt, position, context_hash)`
    /// and transfers backing-slot ownership to the caller.
    pub fn takeByTokens(
        self: *RecallableTombstoneTable,
        tokens: *const [BLOCK_SIZE]u32,
        steer_salt: u128,
        position: u32,
        context_hash: u64,
    ) ?RecallableTombstone {
        const h = RadixTree.hashBlockSalted(tokens, steer_salt);
        for (&self.entries) |*e| {
            if (matchesCausalKey(e, h, tokens, steer_salt, position, context_hash)) {
                e.recall_count +|= 1;
                self.recalls_hit +%= 1;
                var out = e.*;
                out.owns_backing = false;
                e.* = .{};
                if (self.count > 0) self.count -= 1;
                return out;
            }
        }
        self.recalls_miss +%= 1;
        return null;
    }

    pub fn peekByTokens(
        self: *const RecallableTombstoneTable,
        tokens: *const [BLOCK_SIZE]u32,
        steer_salt: u128,
        position: u32,
        context_hash: u64,
    ) ?RecallableTombstone {
        const h = RadixTree.hashBlockSalted(tokens, steer_salt);
        for (&self.entries) |*e| {
            if (matchesCausalKey(e, h, tokens, steer_salt, position, context_hash)) {
                return e.*;
            }
        }
        return null;
    }

    pub fn recallByTokens(
        self: *RecallableTombstoneTable,
        tokens: *const [BLOCK_SIZE]u32,
        steer_salt: u128,
        position: u32,
        context_hash: u64,
    ) ?RecallableTombstone {
        const h = RadixTree.hashBlockSalted(tokens, steer_salt);
        for (&self.entries) |*e| {
            if (matchesCausalKey(e, h, tokens, steer_salt, position, context_hash)) {
                e.recall_count +|= 1;
                self.recalls_hit +%= 1;
                return e.*;
            }
        }
        self.recalls_miss +%= 1;
        return null;
    }

    pub fn findByDigest(self: *const RecallableTombstoneTable, summary_digest: u64) ?RecallableTombstone {
        for (self.entries) |e| {
            if (e.valid and e.lossless_backed and e.summary_digest == summary_digest) return e;
        }
        return null;
    }
};

/// `/v1/spotlight` pinning hook reusing the existing `RadixNode.protected` bit so
/// spotlighted spans stay exempt from SLRU cap demotion and eviction.
pub const SpotlightPinHook = struct {
    pinned_count: usize = 0,
    pin_calls: u64 = 0,
    unpin_calls: u64 = 0,

    pub fn pinSpan(self: *SpotlightPinHook, tree: *RadixTree, node_ids: []const u32) usize {
        self.pin_calls +%= 1;
        var added: usize = 0;
        for (node_ids) |nid| {
            if (nid >= tree.nodes.items.len or !tree.nodes.items[nid].alive) continue;
            const node = &tree.nodes.items[nid];
            if (node.spotlight_pinned) continue;
            node.pre_pin_protected = node.protected;
            node.spotlight_pinned = true;
            node.protected = true;
            if (!node.pre_pin_protected and node.tier == .vram) {
                tree.protected_vram_count += 1;
            }
            tree.syncNodeLists(nid);
            self.pinned_count += 1;
            added += 1;
        }
        return added;
    }

    pub fn unpinSpan(self: *SpotlightPinHook, tree: *RadixTree, node_ids: []const u32) usize {
        self.unpin_calls +%= 1;
        var removed: usize = 0;
        for (node_ids) |nid| {
            if (nid >= tree.nodes.items.len or !tree.nodes.items[nid].alive) continue;
            const node = &tree.nodes.items[nid];
            if (!node.spotlight_pinned) continue;
            const restore = node.pre_pin_protected;
            node.spotlight_pinned = false;
            node.pre_pin_protected = false;
            if (node.protected != restore) {
                if (node.tier == .vram) {
                    if (restore) {
                        tree.protected_vram_count += 1;
                    } else if (tree.protected_vram_count > 0) {
                        tree.protected_vram_count -= 1;
                    }
                }
                node.protected = restore;
            }
            tree.syncNodeLists(nid);
            if (self.pinned_count > 0) self.pinned_count -= 1;
            removed += 1;
        }
        return removed;
    }

    pub fn isPinned(tree: *const RadixTree, nid: u32) bool {
        if (nid >= tree.nodes.items.len) return false;
        const n = &tree.nodes.items[nid];
        return n.alive and n.protected and n.spotlight_pinned;
    }
};

/// CacheBlend (EuroSys'25, arXiv:2405.16444) inline dirty bitmask tracking which reused
/// non-prefix chunks require selective cross-chunk KV recomputation.
pub const CacheBlendMask = struct {
    bits: u64 = 0,
    total_chunks: u8 = 0,
    recompute_ratio_q16: u16 = 0,

    pub fn markDirty(self: *CacheBlendMask, chunk_idx: usize) void {
        if (chunk_idx >= MAX_BLEND_CHUNKS) return;
        self.bits |= (@as(u64, 1) << @intCast(chunk_idx));
    }

    pub fn isDirty(self: CacheBlendMask, chunk_idx: usize) bool {
        if (chunk_idx >= MAX_BLEND_CHUNKS) return true;
        return (self.bits & (@as(u64, 1) << @intCast(chunk_idx))) != 0;
    }

    pub fn dirtyCount(self: CacheBlendMask) usize {
        return @popCount(self.bits);
    }

    pub fn cleanCount(self: CacheBlendMask) usize {
        const d = self.dirtyCount();
        return if (self.total_chunks > d) self.total_chunks - d else 0;
    }

    pub fn needsFullRecompute(self: CacheBlendMask) bool {
        return self.total_chunks > 0 and self.dirtyCount() >= self.total_chunks;
    }

    pub fn refreshRatio(self: *CacheBlendMask) void {
        if (self.total_chunks == 0) {
            self.recompute_ratio_q16 = 0;
            return;
        }
        const d: u64 = @intCast(@min(self.dirtyCount(), self.total_chunks));
        self.recompute_ratio_q16 = @intCast((d * 65_535) / @as(u64, self.total_chunks));
    }
};

pub const ChunkBlendScanResult = struct {
    matched_chunks: usize = 0,
    recomputed_chunks: usize = 0,
    /// Number of aligned chunks beyond `MAX_BLEND_CHUNKS` (64) that were not scanned
    /// and MUST be recomputed (note: `dirty_mask.isDirty(i)` already returns `true` for `i >= 64`).
    truncated_tail_chunks: usize = 0,
    dirty_mask: CacheBlendMask = .{},

    pub fn hasTruncatedTail(self: ChunkBlendScanResult) bool {
        return self.truncated_tail_chunks > 0;
    }
};

/// Maximum entries held inline by `ChunkReuseIndex` (zero heap allocation).
pub const MAX_CHUNK_REUSE_CAP: usize = 512;
const CHUNK_HASH_SLOTS: usize = MAX_CHUNK_REUSE_CAP * 2;
const CHUNK_HASH_MASK: usize = CHUNK_HASH_SLOTS - 1;
const CHUNK_INVALID_IDX: u16 = std.math.maxInt(u16);

/// Single cached non-prefix KV chunk indexed for cross-request reuse (LMCache M6 P2).
/// Causal KV reuse requires exact `(tokens, steer_salt, position, context_hash)` identity
/// so identical tokens at different positions or under different preceding attention contexts
/// never alias.
pub const ChunkHashEntry = struct {
    chunk_hash: u64 = 0,
    tokens: [BLOCK_SIZE]u32 = @splat(0),
    steer_salt: u128 = 0,
    position: u32 = 0,
    context_hash: u64 = 0,
    phys_block: u32 = KvPagerMod.TAP_NONE,
    offload_slot: u32 = vpage.NONE,
    tier: vpage.Tier = .none,
    request_id: u64 = 0,
    chunk_index: u32 = 0,
    hit_count: u32 = 0,
    last_used_tick: u64 = 0,
    alive: bool = false,
};

pub const ChunkInsertResult = struct {
    entry_idx: usize,
    evicted: ?ChunkHashEntry = null,
    updated: bool = false,
};

/// Bounded, zero-allocation, zero-churn LRU chunk hash index for cross-request
/// non-prefix KV-chunk reuse (LMCache M6 P2). Uses an open-addressed hash table
/// with backward-shift deletion (no tombstone buildup) and exact
/// `(tokens, steer_salt, position, context_hash)` verification to guarantee zero
/// false hash hits and preserve causal attention correctness.
pub const ChunkReuseIndex = struct {
    max_entries: usize,
    count: usize = 0,
    next_fresh: u16 = 0,
    free_len: u16 = 0,
    lru_head: u16 = CHUNK_INVALID_IDX,
    lru_tail: u16 = CHUNK_INVALID_IDX,
    tick: u64 = 1,

    hits: u64 = 0,
    misses: u64 = 0,
    inserts: u64 = 0,
    evictions: u64 = 0,
    collisions_rejected: u64 = 0,

    entries: [MAX_CHUNK_REUSE_CAP]ChunkHashEntry = undefined,
    lru_prev: [MAX_CHUNK_REUSE_CAP]u16 = @splat(CHUNK_INVALID_IDX),
    lru_next: [MAX_CHUNK_REUSE_CAP]u16 = @splat(CHUNK_INVALID_IDX),
    entry_hash_slot: [MAX_CHUNK_REUSE_CAP]u16 = @splat(CHUNK_INVALID_IDX),
    free_stack: [MAX_CHUNK_REUSE_CAP]u16 = undefined,
    hash_slots: [CHUNK_HASH_SLOTS]u16 = @splat(CHUNK_INVALID_IDX),

    pub fn init(max_entries: usize) !ChunkReuseIndex {
        if (max_entries == 0 or max_entries > MAX_CHUNK_REUSE_CAP) {
            return error.InvalidCapacity;
        }
        return .{ .max_entries = max_entries };
    }

    pub fn initDefault() ChunkReuseIndex {
        return .{ .max_entries = MAX_CHUNK_REUSE_CAP };
    }

    pub fn reset(self: *ChunkReuseIndex) void {
        self.count = 0;
        self.next_fresh = 0;
        self.free_len = 0;
        self.lru_head = CHUNK_INVALID_IDX;
        self.lru_tail = CHUNK_INVALID_IDX;
        self.tick = 1;
        self.hits = 0;
        self.misses = 0;
        self.inserts = 0;
        self.evictions = 0;
        self.collisions_rejected = 0;
        self.hash_slots = @splat(CHUNK_INVALID_IDX);
    }

    pub fn len(self: *const ChunkReuseIndex) usize {
        return self.count;
    }

    pub fn capacity(self: *const ChunkReuseIndex) usize {
        return self.max_entries;
    }

    /// Chains a chunk into the running preceding-context digest for causal KV identity.
    pub fn chainContextHash(
        prev_context_hash: u64,
        tokens: *const [BLOCK_SIZE]u32,
        steer_salt: u128,
    ) u64 {
        const blk_h = RadixTree.hashBlockSalted(tokens, steer_salt);
        var h = prev_context_hash *% 0x9e37_79b9_7f4a_7c15;
        h ^= blk_h +% 0x517c_c1b7_2722_0a95;
        h *%= 0xbf58_476d_1ce4_e5b9;
        h ^= h >> 30;
        h *%= 0x94d0_49bb_1331_11eb;
        h ^= h >> 31;
        return h;
    }

    pub fn computeChunkHash(
        tokens: *const [BLOCK_SIZE]u32,
        steer_salt: u128,
        position: u32,
        context_hash: u64,
    ) u64 {
        var h = RadixTree.hashBlockSalted(tokens, steer_salt);
        h ^= @as(u64, position) +% 0x9e37_79b9_7f4a_7c15;
        h *%= 0xbf58_476d_1ce4_e5b9;
        h ^= context_hash +% 0x94d0_49bb_1331_11eb;
        h *%= 0x94d0_49bb_1331_11eb;
        h ^= h >> 31;
        return h;
    }

    fn slotForHash(h: u64) usize {
        return @intCast(h & @as(u64, CHUNK_HASH_MASK));
    }

    fn lruUnlink(self: *ChunkReuseIndex, idx: u16) void {
        const p = self.lru_prev[idx];
        const n = self.lru_next[idx];
        if (p != CHUNK_INVALID_IDX) {
            self.lru_next[p] = n;
        } else {
            self.lru_head = n;
        }
        if (n != CHUNK_INVALID_IDX) {
            self.lru_prev[n] = p;
        } else {
            self.lru_tail = p;
        }
        self.lru_prev[idx] = CHUNK_INVALID_IDX;
        self.lru_next[idx] = CHUNK_INVALID_IDX;
    }

    fn lruPushHead(self: *ChunkReuseIndex, idx: u16) void {
        const old = self.lru_head;
        self.lru_prev[idx] = CHUNK_INVALID_IDX;
        self.lru_next[idx] = old;
        if (old != CHUNK_INVALID_IDX) {
            self.lru_prev[old] = idx;
        } else {
            self.lru_tail = idx;
        }
        self.lru_head = idx;
    }

    fn lruMoveToHead(self: *ChunkReuseIndex, idx: u16) void {
        if (self.lru_head == idx) return;
        self.lruUnlink(idx);
        self.lruPushHead(idx);
    }

    fn hashInsert(self: *ChunkReuseIndex, idx: u16, h: u64) void {
        var slot = slotForHash(h);
        while (self.hash_slots[slot] != CHUNK_INVALID_IDX) {
            slot = (slot + 1) & CHUNK_HASH_MASK;
        }
        self.hash_slots[slot] = idx;
        self.entry_hash_slot[idx] = @intCast(slot);
    }

    /// Backward-shift deletion preserves probe chains without tombstones (zero churn).
    fn hashRemoveAt(self: *ChunkReuseIndex, del_slot: usize) void {
        var empty = del_slot;
        var scan = (empty + 1) & CHUNK_HASH_MASK;
        while (self.hash_slots[scan] != CHUNK_INVALID_IDX) : (scan = (scan + 1) & CHUNK_HASH_MASK) {
            const idx = self.hash_slots[scan];
            const home = slotForHash(self.entries[idx].chunk_hash);
            const dist_scan = (scan -% home) & CHUNK_HASH_MASK;
            const dist_empty = (empty -% home) & CHUNK_HASH_MASK;
            if (dist_empty < dist_scan) {
                self.hash_slots[empty] = idx;
                self.entry_hash_slot[idx] = @intCast(empty);
                empty = scan;
            }
        }
        self.hash_slots[empty] = CHUNK_INVALID_IDX;
    }

    fn findSlotConst(
        self: *const ChunkReuseIndex,
        tokens: *const [BLOCK_SIZE]u32,
        steer_salt: u128,
        position: u32,
        context_hash: u64,
        h: u64,
    ) struct { slot: ?usize, rejected: u64 } {
        var slot = slotForHash(h);
        var rejected: u64 = 0;
        var probes: usize = 0;
        while (probes < CHUNK_HASH_SLOTS) : ({
            slot = (slot + 1) & CHUNK_HASH_MASK;
            probes += 1;
        }) {
            const idx = self.hash_slots[slot];
            if (idx == CHUNK_INVALID_IDX) break;
            const entry = &self.entries[idx];
            if (entry.alive and entry.chunk_hash == h) {
                if (entry.steer_salt == steer_salt and
                    entry.position == position and
                    entry.context_hash == context_hash and
                    std.mem.eql(u32, &entry.tokens, tokens))
                {
                    return .{ .slot = slot, .rejected = rejected };
                }
                rejected += 1;
            }
        }
        return .{ .slot = null, .rejected = rejected };
    }

    /// Non-mutating lookup for exact chunk match `(tokens, steer_salt, position, context_hash)`.
    pub fn peek(
        self: *const ChunkReuseIndex,
        tokens: *const [BLOCK_SIZE]u32,
        steer_salt: u128,
        position: u32,
        context_hash: u64,
    ) ?*const ChunkHashEntry {
        const h = computeChunkHash(tokens, steer_salt, position, context_hash);
        const found = self.findSlotConst(tokens, steer_salt, position, context_hash, h);
        const slot = found.slot orelse return null;
        return &self.entries[self.hash_slots[slot]];
    }

    /// Looks up a shared non-prefix chunk by exact `(tokens, steer_salt, position, context_hash)`,
    /// promoting it to the LRU head on hit. Zero allocation.
    pub fn lookup(
        self: *ChunkReuseIndex,
        tokens: *const [BLOCK_SIZE]u32,
        steer_salt: u128,
        position: u32,
        context_hash: u64,
    ) ?*const ChunkHashEntry {
        self.tick += 1;
        const h = computeChunkHash(tokens, steer_salt, position, context_hash);
        const found = self.findSlotConst(tokens, steer_salt, position, context_hash, h);
        self.collisions_rejected +|= found.rejected;
        const slot = found.slot orelse {
            self.misses +|= 1;
            return null;
        };
        const idx = self.hash_slots[slot];
        self.entries[idx].hit_count +|= 1;
        self.entries[idx].last_used_tick = self.tick;
        self.lruMoveToHead(idx);
        self.hits +|= 1;
        return &self.entries[idx];
    }

    /// Inserts or updates a chunk entry keyed by `(tokens, steer_salt, position, context_hash)`,
    /// evicting the LRU tail in O(1) when full. Returns the evicted entry (if any) so callers
    /// can release backing refcounts.
    pub fn insert(
        self: *ChunkReuseIndex,
        tokens: *const [BLOCK_SIZE]u32,
        steer_salt: u128,
        position: u32,
        context_hash: u64,
        phys_block: u32,
        offload_slot: u32,
        tier: vpage.Tier,
        request_id: u64,
        chunk_index: u32,
    ) ChunkInsertResult {
        self.tick += 1;
        const h = computeChunkHash(tokens, steer_salt, position, context_hash);
        const found = self.findSlotConst(tokens, steer_salt, position, context_hash, h);
        self.collisions_rejected +|= found.rejected;
        if (found.slot) |slot| {
            const idx = self.hash_slots[slot];
            const prev = self.entries[idx];
            const backing_changed = prev.phys_block != phys_block or
                prev.offload_slot != offload_slot or
                prev.tier != tier;
            self.entries[idx].phys_block = phys_block;
            self.entries[idx].offload_slot = offload_slot;
            self.entries[idx].tier = tier;
            self.entries[idx].request_id = request_id;
            self.entries[idx].chunk_index = chunk_index;
            self.entries[idx].last_used_tick = self.tick;
            self.entries[idx].hit_count +|= 1;
            self.lruMoveToHead(idx);
            return .{
                .entry_idx = idx,
                .evicted = if (backing_changed) prev else null,
                .updated = true,
            };
        }

        var evicted: ?ChunkHashEntry = null;
        const idx: u16 = if (self.count >= self.max_entries) blk_evict: {
            const victim = self.lru_tail;
            std.debug.assert(victim != CHUNK_INVALID_IDX);
            evicted = self.entries[victim];
            self.lruUnlink(victim);
            self.hashRemoveAt(self.entry_hash_slot[victim]);
            self.entry_hash_slot[victim] = CHUNK_INVALID_IDX;
            self.evictions +|= 1;
            break :blk_evict victim;
        } else blk_alloc: {
            self.count += 1;
            if (self.free_len > 0) {
                self.free_len -= 1;
                break :blk_alloc self.free_stack[self.free_len];
            }
            const fresh = self.next_fresh;
            self.next_fresh += 1;
            break :blk_alloc fresh;
        };

        self.entries[idx] = .{
            .chunk_hash = h,
            .tokens = tokens.*,
            .steer_salt = steer_salt,
            .position = position,
            .context_hash = context_hash,
            .phys_block = phys_block,
            .offload_slot = offload_slot,
            .tier = tier,
            .request_id = request_id,
            .chunk_index = chunk_index,
            .hit_count = 1,
            .last_used_tick = self.tick,
            .alive = true,
        };
        self.hashInsert(idx, h);
        self.lruPushHead(idx);
        self.inserts +|= 1;
        return .{ .entry_idx = idx, .evicted = evicted, .updated = false };
    }

    /// Removes a chunk entry by exact `(tokens, steer_salt, position, context_hash)`,
    /// returning a copy if present.
    pub fn remove(
        self: *ChunkReuseIndex,
        tokens: *const [BLOCK_SIZE]u32,
        steer_salt: u128,
        position: u32,
        context_hash: u64,
    ) ?ChunkHashEntry {
        const h = computeChunkHash(tokens, steer_salt, position, context_hash);
        const found = self.findSlotConst(tokens, steer_salt, position, context_hash, h);
        self.collisions_rejected +|= found.rejected;
        const slot = found.slot orelse return null;
        const idx = self.hash_slots[slot];
        const copy = self.entries[idx];
        self.lruUnlink(idx);
        self.hashRemoveAt(slot);
        self.entry_hash_slot[idx] = CHUNK_INVALID_IDX;
        self.entries[idx].alive = false;
        self.free_stack[self.free_len] = idx;
        self.free_len += 1;
        self.count -= 1;
        return copy;
    }

    /// Evicts and returns the least-recently-used chunk entry, or `null` if empty.
    pub fn evictLru(self: *ChunkReuseIndex) ?ChunkHashEntry {
        const victim = self.lru_tail;
        if (victim == CHUNK_INVALID_IDX) return null;
        const copy = self.entries[victim];
        self.lruUnlink(victim);
        self.hashRemoveAt(self.entry_hash_slot[victim]);
        self.entry_hash_slot[victim] = CHUNK_INVALID_IDX;
        self.entries[victim].alive = false;
        self.free_stack[self.free_len] = victim;
        self.free_len += 1;
        self.count -= 1;
        self.evictions +|= 1;
        return copy;
    }

    /// Scans all aligned `BLOCK_SIZE` chunks in `tokens` starting at `base_position`
    /// with preceding context digest `initial_context_hash`, chaining each chunk into
    /// the running context hash, and returns how many match exact causal identity.
    pub fn scanReusableChunks(
        self: *ChunkReuseIndex,
        tokens: []const u32,
        steer_salt: u128,
        base_position: u32,
        initial_context_hash: u64,
    ) usize {
        const n_chunks = tokens.len / BLOCK_SIZE;
        var matched: usize = 0;
        var ctx_hash = initial_context_hash;
        for (0..n_chunks) |ci| {
            const off = std.math.cast(u32, ci * BLOCK_SIZE) orelse break;
            const pos = std.math.add(u32, base_position, off) catch break;
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[ci * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            if (self.lookup(blk_ptr, steer_salt, pos, ctx_hash) != null) matched += 1;
            ctx_hash = chainContextHash(ctx_hash, blk_ptr, steer_salt);
        }
        return matched;
    }

    /// Scans aligned `BLOCK_SIZE` chunks and emits a CacheBlend selective-recompute dirty mask.
    /// Any cache miss is marked dirty; hits whose divergence exceeds `recompute_threshold_q16`
    /// (or the boundary chunk immediately following a miss when no divergence scores are supplied)
    /// are also marked dirty so cross-chunk attention stays accurate without full recompute.
    pub fn scanReusableChunksWithBlend(
        self: *ChunkReuseIndex,
        tokens: []const u32,
        steer_salt: u128,
        base_position: u32,
        initial_context_hash: u64,
        divergence_scores_q16: []const u16,
        recompute_threshold_q16: u16,
    ) ChunkBlendScanResult {
        const all_chunks = tokens.len / BLOCK_SIZE;
        const n_chunks = @min(all_chunks, MAX_BLEND_CHUNKS);
        const tail_chunks = all_chunks - n_chunks;
        var res = ChunkBlendScanResult{
            .recomputed_chunks = tail_chunks,
            .truncated_tail_chunks = tail_chunks,
            .dirty_mask = .{ .total_chunks = @intCast(n_chunks) },
        };
        var ctx_hash = initial_context_hash;
        var prev_missed = false;
        for (0..n_chunks) |ci| {
            const off = std.math.cast(u32, ci * BLOCK_SIZE) orelse {
                for (ci..n_chunks) |rem| {
                    res.dirty_mask.markDirty(rem);
                    res.recomputed_chunks += 1;
                }
                break;
            };
            const pos = std.math.add(u32, base_position, off) catch {
                for (ci..n_chunks) |rem| {
                    res.dirty_mask.markDirty(rem);
                    res.recomputed_chunks += 1;
                }
                break;
            };
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[ci * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const hit = self.lookup(blk_ptr, steer_salt, pos, ctx_hash) != null;
            if (hit) {
                res.matched_chunks += 1;
                const force_blend = if (ci < divergence_scores_q16.len)
                    divergence_scores_q16[ci] > recompute_threshold_q16
                else
                    prev_missed;
                if (force_blend) {
                    res.dirty_mask.markDirty(ci);
                    res.recomputed_chunks += 1;
                }
                prev_missed = false;
            } else {
                res.dirty_mask.markDirty(ci);
                res.recomputed_chunks += 1;
                prev_missed = true;
            }
            ctx_hash = chainContextHash(ctx_hash, blk_ptr, steer_salt);
        }
        res.dirty_mask.refreshRatio();
        return res;
    }
};

test "RadixTree prefix match, branching, collision-free verification, and zero-leak eviction" {
    const allocator = std.testing.allocator;
    const specs = [_]KvPagerMod.KvLayerSpec{ .{ .window = 128 }, .{ .window = 0 } };
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 64, 512, 2, 256);
    defer pager.deinit();

    var tree = RadixTree.initWithLayers(allocator, &.{1});
    defer tree.deinit();

    var prompt_a: [48]u32 = undefined;
    var prompt_b: [48]u32 = undefined;
    for (0..48) |i| {
        prompt_a[i] = @intCast(100 + i);
        prompt_b[i] = if (i < 32) prompt_a[i] else @intCast(500 + i);
    }

    const start_free = pager.freeBlocksRemaining(1);
    try pager.ensureRangeAllLayers(0, 0, 48);
    _ = try tree.insertFromSeq(&pager, 0, &prompt_a, 0);
    pager.freeSequence(0);

    // Three cached blocks pinned by RadixTree
    try std.testing.expectEqual(@as(usize, 3), tree.cached_blocks);
    try std.testing.expectEqual(start_free - 3, pager.freeBlocksRemaining(1));

    // Match partial prefix of prompt_b (32 tokens = 2 blocks) -> bind to seq 1
    const mr = try tree.bindPrefixToSeq(&pager, 1, &prompt_b);
    try std.testing.expectEqual(@as(usize, 32), mr.matched_tokens);
    try std.testing.expectEqual(@as(usize, 2), mr.matched_blocks);

    // Pinned blocks (0, 1) cannot be evicted while seq 1 holds ref_count=2; leaf block 2 CAN evict!
    const freed1 = tree.evictLru(&pager, 3);
    try std.testing.expectEqual(@as(usize, 1), freed1);
    try std.testing.expectEqual(@as(usize, 2), tree.cached_blocks);

    // Release seq 1, then clearAll() returns all physical blocks cleanly with zero leaks!
    pager.freeSequence(1);
    const freed2 = tree.clearAll(&pager);
    try std.testing.expectEqual(@as(usize, 2), freed2);
    try std.testing.expectEqual(start_free, pager.freeBlocksRemaining(1));
}

test "RadixTree evictLruWithSnaps collects released snapshot slots and detachSnapshotSlot clears without evicting KV" {
    const allocator = std.testing.allocator;
    const specs = [_]KvPagerMod.KvLayerSpec{ .{ .window = 128 }, .{ .window = 0 } };
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 64, 512, 2, 256);
    defer pager.deinit();

    var tree = RadixTree.initWithLayers(allocator, &.{1});
    defer tree.deinit();

    var prompt: [32]u32 = undefined;
    for (0..32) |i| prompt[i] = @intCast(1000 + i);
    try pager.ensureRangeAllLayers(0, 0, 32);
    _ = try tree.insertFromSeq(&pager, 0, &prompt, 3);
    pager.freeSequence(0);

    // Detach slot 3 keeps KV blocks pinned (2 blocks remain)
    tree.detachSnapshotSlot(3);
    try std.testing.expectEqual(@as(usize, 2), tree.cached_blocks);
    try std.testing.expectEqual(@as(?u32, null), tree.matchPrefix(&prompt).snapshot_slot);

    // Re-pin slot 5 on leaf node and test evictLruWithSnaps collection
    _ = try tree.insertFromSeq(&pager, 0, &.{}, null); // no-op safety check
    const leaf_id = tree.matchPrefix(&prompt).last_node_id.?;
    tree.nodes.items[leaf_id].pinned_snapshot_slot = 5;

    var released = std.ArrayList(u32).empty;
    defer released.deinit(allocator);
    const ev = tree.evictLruWithSnaps(&pager, 1, &released, allocator);
    try std.testing.expectEqual(@as(usize, 1), ev);
    try std.testing.expectEqualSlices(u32, &.{5}, released.items);
    _ = tree.clearAll(&pager);
}

test "RadixTree initWithLayers tracks Qwen4 10-layer KvPager" {
    const allocator = std.testing.allocator;
    const specs: [10]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 64, 512, 2, 256);
    defer pager.deinit();

    const layers = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var tree = RadixTree.initWithLayers(allocator, &layers);
    defer tree.deinit();

    var prompt: [32]u32 = undefined;
    for (0..32) |i| prompt[i] = @intCast(700 + i);
    try pager.ensureRangeAllLayers(0, 0, 32);
    _ = try tree.insertFromSeq(&pager, 0, &prompt, null);
    pager.freeSequence(0);

    const mr = try tree.bindPrefixToSeq(&pager, 1, &prompt);
    try std.testing.expectEqual(@as(usize, 32), mr.matched_tokens);
    pager.freeSequence(1);
    try std.testing.expectEqual(@as(usize, 2), tree.clearAll(&pager));
    try std.testing.expectEqual(@as(usize, 64), pager.freeBlocksRemaining(9));
}

test "RadixTree SLRU scan resistance keeps 2-hit protected prefix in VRAM ahead of one-shot prompt" {
    const allocator = std.testing.allocator;
    const blk_bytes: usize = 256;
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 16, 256, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [1][]u8 = .{try allocator.alloc(u8, 16 * blk_bytes)};
    defer allocator.free(layer_vram[0]);
    @memset(layer_vram[0], 0);

    var store = try KvOffloadMod.KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 1,
        .num_ram_slots = 8,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    var tree = RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAllWithOffload(&pager, &store);

    // Hot prefix A (2 blocks) hit twice -> promoted to protected SLRU segment.
    var prompt_a: [32]u32 = undefined;
    for (&prompt_a, 0..) |*t, i| t.* = @intCast(10 + i);
    try pager.ensureRangeAllLayers(0, 0, 32);
    _ = try tree.insertFromSeq(&pager, 0, &prompt_a, null);
    pager.freeSequence(0);
    _ = tree.matchPrefix(&prompt_a);

    // One-shot long prompt B (6 blocks) inserted later (probationary, hit_count=1).
    var prompt_b: [96]u32 = undefined;
    for (&prompt_b, 0..) |*t, i| t.* = @intCast(2000 + i);
    try pager.ensureRangeAllLayers(1, 0, 96);
    _ = try tree.insertFromSeq(&pager, 1, &prompt_b, null);
    pager.freeSequence(1);

    const a_leaf = tree.matchPrefix(&prompt_a).last_node_id.?;
    try std.testing.expect(tree.nodes.items[a_leaf].protected);

    // Demote 4 blocks: must evict B's probationary blocks (deepest leaves first), keeping A in VRAM.
    const dem = try tree.demoteLruToOffload(&pager, &store, 4);
    try std.testing.expectEqual(@as(usize, 4), dem);

    for (0..2) |bi| {
        const mr = tree.matchPrefix(prompt_a[0 .. (bi + 1) * BLOCK_SIZE]);
        try std.testing.expectEqual(vpage.Tier.vram, tree.nodes.items[mr.last_node_id.?].tier);
    }
    // Deepest blocks of B (blocks 2..5) should be in .ram, shallowest (blocks 0..1) still .vram
    for (2..6) |bi| {
        const mr = tree.matchPrefix(prompt_b[0 .. (bi + 1) * BLOCK_SIZE]);
        try std.testing.expectEqual(vpage.Tier.ram, tree.nodes.items[mr.last_node_id.?].tier);
    }
    const b0 = tree.matchPrefix(prompt_b[0..BLOCK_SIZE]).last_node_id.?;
    try std.testing.expectEqual(vpage.Tier.vram, tree.nodes.items[b0].tier);
}

test "RadixTree SLRU RAM->Disk spill evicts probationary 1-hit blocks before protected 2-hit blocks" {
    const util = @import("util");
    const allocator = std.testing.allocator;

    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_radix_slru_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrint(allocator, "{s}/slru_spill.bin", .{tmp_dir});
    defer allocator.free(disk_path);

    const blk_bytes: usize = 256;
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 16, 256, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [1][]u8 = .{try allocator.alloc(u8, 16 * blk_bytes)};
    defer allocator.free(layer_vram[0]);
    @memset(layer_vram[0], 0);

    // 2 RAM slots + disk: hold 1 protected block + 1 probationary block in RAM, then push a 3rd block.
    var store = try KvOffloadMod.KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 1,
        .num_ram_slots = 2,
        .disk_path = disk_path,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    var tree = RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAllWithOffload(&pager, &store);
    tree.protected_vram_pct = 50;

    var p_hot: [16]u32 = undefined;
    var p_cold1: [16]u32 = undefined;
    var p_cold2: [16]u32 = undefined;
    for (0..16) |i| {
        p_hot[i] = @intCast(100 + i);
        p_cold1[i] = @intCast(500 + i);
        p_cold2[i] = @intCast(900 + i);
    }

    try pager.ensureRangeAllLayers(0, 0, 16);
    _ = try tree.insertFromSeq(&pager, 0, &p_hot, null);
    pager.freeSequence(0);
    _ = tree.matchPrefix(&p_hot); // protected = true

    try pager.ensureRangeAllLayers(0, 0, 16);
    _ = try tree.insertFromSeq(&pager, 0, &p_cold1, null);

    try pager.ensureRangeAllLayers(1, 0, 16);
    _ = try tree.insertFromSeq(&pager, 1, &p_cold2, null);

    const hot_id = tree.findChild(null, @ptrCast(p_hot[0..16].ptr), RadixTree.hashBlock(@ptrCast(p_hot[0..16].ptr))).?;
    const c1_id = tree.findChild(null, @ptrCast(p_cold1[0..16].ptr), RadixTree.hashBlock(@ptrCast(p_cold1[0..16].ptr))).?;
    const c2_id = tree.findChild(null, @ptrCast(p_cold2[0..16].ptr), RadixTree.hashBlock(@ptrCast(p_cold2[0..16].ptr))).?;

    // c1 & c2 are held by active seqs 0 & 1 (protected=false, newer ticks), so only `hot` demotes to RAM first.
    try std.testing.expectEqual(@as(usize, 1), try tree.demoteLruToOffload(&pager, &store, 2));
    pager.freeSequence(0);
    pager.freeSequence(1);

    // Demote c1 -> fills 2nd RAM slot, then c2 -> must spill newer probationary c1 instead of older protected `hot`.
    try std.testing.expectEqual(@as(usize, 2), try tree.demoteLruToOffload(&pager, &store, 2));
    try std.testing.expectEqual(@as(u64, 1), store.stats.spills_to_disk);
    try std.testing.expectEqual(vpage.Tier.disk, tree.nodes.items[c1_id].tier);
    try std.testing.expectEqual(vpage.Tier.ram, tree.nodes.items[c2_id].tier);
    try std.testing.expectEqual(vpage.Tier.ram, tree.nodes.items[hot_id].tier);
}

test "RadixTree O(1) SLRU tracks evictable VRAM leaves, tail pops, and generation counters" {
    const allocator = std.testing.allocator;
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 16, 256, 1, 16);
    defer pager.deinit();

    var tree = RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAll(&pager);

    var p1: [32]u32 = undefined; // 2 blocks: n0 -> n1
    var p2: [16]u32 = undefined; // 1 block:  n2
    var p3: [16]u32 = undefined; // 1 block:  n3
    for (0..32) |i| p1[i] = @intCast(100 + i);
    for (0..16) |i| {
        p2[i] = @intCast(200 + i);
        p3[i] = @intCast(300 + i);
    }

    try pager.ensureRangeAllLayers(0, 0, 32);
    const n1_id = (try tree.insertFromSeq(&pager, 0, &p1, null)).?;
    pager.freeSequence(0);
    const n0_id = tree.nodes.items[n1_id].parent.?;

    // Only leaf n1 is in probationary SLRU list; internal node n0 is not.
    try std.testing.expectEqual(@as(usize, 1), tree.prob_len);
    try std.testing.expectEqual(@as(usize, 0), tree.prot_len);
    try std.testing.expectEqual(n1_id, tree.prob_tail);
    try std.testing.expectEqual(vpage.SlruSeg.none, tree.nodes.items[n0_id].slru_seg);
    try std.testing.expectEqual(vpage.SlruSeg.probationary, tree.nodes.items[n1_id].slru_seg);

    const g0_init = tree.nodes.items[n0_id].gen;
    const g1_init = tree.nodes.items[n1_id].gen;

    try pager.ensureRangeAllLayers(0, 0, 16);
    const n2_id = (try tree.insertFromSeq(&pager, 0, &p2, null)).?;
    pager.freeSequence(0);
    try pager.ensureRangeAllLayers(0, 0, 16);
    const n3_id = (try tree.insertFromSeq(&pager, 0, &p3, null)).?;
    pager.freeSequence(0);

    // Order in prob: head=n3 -> n2 -> tail=n1
    try std.testing.expectEqual(@as(usize, 3), tree.prob_len);
    try std.testing.expectEqual(n3_id, tree.prob_head);
    try std.testing.expectEqual(n1_id, tree.prob_tail);

    // Touch p1 -> promotes n1 (leaf) to protected and increments gen on n0 & n1
    _ = tree.matchPrefix(&p1);
    try std.testing.expectEqual(g0_init + 1, tree.nodes.items[n0_id].gen);
    try std.testing.expectEqual(g1_init + 1, tree.nodes.items[n1_id].gen);
    try std.testing.expectEqual(@as(usize, 2), tree.prob_len);
    try std.testing.expectEqual(@as(usize, 1), tree.prot_len);
    try std.testing.expectEqual(n1_id, tree.prot_head);
    try std.testing.expectEqual(n2_id, tree.prob_tail);

    // Touch p2 once -> promotes n2 to protected; n3 remains sole probationary leaf.
    _ = tree.matchPrefix(&p2);
    try std.testing.expectEqual(@as(usize, 1), tree.prob_len);
    try std.testing.expectEqual(@as(usize, 2), tree.prot_len);
    try std.testing.expectEqual(n3_id, tree.prob_tail);
    try std.testing.expectEqual(n1_id, tree.prot_tail);

    // Evicting 1 block pops prob_tail (n3) in O(1), leaving n1 & n2 in protected.
    try std.testing.expectEqual(@as(usize, 1), tree.evictLru(&pager, 1));
    try std.testing.expect(!tree.nodes.items[n3_id].alive);
    try std.testing.expectEqual(@as(usize, 0), tree.prob_len);

    // Evicting 1 more pops prot_tail (n1), which promotes n0 (child_count -> 0) into SLRU!
    try std.testing.expectEqual(@as(usize, 1), tree.evictLru(&pager, 1));
    try std.testing.expect(!tree.nodes.items[n1_id].alive);
    try std.testing.expectEqual(@as(u32, 0), tree.nodes.items[n0_id].child_count);
    try std.testing.expectEqual(vpage.SlruSeg.protected, tree.nodes.items[n0_id].slru_seg);
}

test "RadixTree recycles evicted node IDs and cleans edge_head/edge_next chains" {
    const allocator = std.testing.allocator;
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 16, 256, 1, 16);
    defer pager.deinit();

    var tree = RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAll(&pager);

    var p1: [32]u32 = undefined;
    var p2: [32]u32 = undefined;
    for (0..32) |i| {
        p1[i] = @intCast(1000 + i);
        p2[i] = @intCast(2000 + i);
    }

    try pager.ensureRangeAllLayers(0, 0, 32);
    _ = try tree.insertFromSeq(&pager, 0, &p1, null);
    pager.freeSequence(0);
    try std.testing.expectEqual(@as(usize, 2), tree.nodes.items.len);
    try std.testing.expectEqual(@as(usize, 2), tree.edge_head.count());

    // Evict all 2 nodes -> IDs recycled, edge_head empty, edge_next unlinked.
    try std.testing.expectEqual(@as(usize, 2), tree.clearAll(&pager));
    try std.testing.expectEqual(@as(usize, 2), tree.free_node_ids.items.len);
    try std.testing.expectEqual(@as(usize, 0), tree.edge_head.count());
    for (tree.edge_next.items) |en| {
        try std.testing.expectEqual(@as(?u32, null), en);
    }

    // Re-inserting new blocks reuses the 2 recycled IDs without growing `nodes`.
    try pager.ensureRangeAllLayers(1, 0, 32);
    _ = try tree.insertFromSeq(&pager, 1, &p2, null);
    pager.freeSequence(1);
    try std.testing.expectEqual(@as(usize, 2), tree.nodes.items.len);
    try std.testing.expectEqual(@as(usize, 0), tree.free_node_ids.items.len);
    try std.testing.expectEqual(@as(usize, 0), tree.matchPrefix(&p1).matched_blocks);
    try std.testing.expectEqual(@as(usize, 2), tree.matchPrefix(&p2).matched_blocks);
}

test "RadixTree matchPrefix tracks vram_snapshot_blocks up to non-VRAM nodes" {
    const allocator = std.testing.allocator;
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 16, 256, 1, 16);
    defer pager.deinit();

    var tree = RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAll(&pager);

    var p: [48]u32 = undefined;
    for (0..48) |i| p[i] = @intCast(3000 + i);

    try pager.ensureRangeAllLayers(0, 0, 48);
    _ = try tree.insertFromSeq(&pager, 0, &p, 0);
    pager.freeSequence(0);

    const m_vram = tree.matchPrefix(&p);
    try std.testing.expectEqual(@as(?u32, 0), m_vram.snapshot_slot);
    try std.testing.expectEqual(@as(usize, 3), m_vram.vram_snapshot_blocks);
    try std.testing.expectEqual(@as(usize, 48), m_vram.snapshot_tokens);

    // Marking the middle block non-VRAM stops contiguous VRAM counting at block 1.
    const mid = m_vram.last_node_id.?;
    const parent_id = tree.nodes.items[mid].parent.?;
    tree.nodes.items[parent_id].tier = .ram;
    const m_split = tree.matchPrefix(&p);
    try std.testing.expectEqual(@as(?u32, 0), m_split.snapshot_slot);
    try std.testing.expectEqual(@as(usize, 1), m_split.vram_snapshot_blocks);
    tree.nodes.items[parent_id].tier = .vram;
}

test "RadixTree insertFromSeq deduplicates orphaned duplicate physical blocks and protects shared blocks" {
    const allocator = std.testing.allocator;
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 3, 16, 256, 1, 16);
    defer pager.deinit();

    var tree = RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAll(&pager);

    var p: [32]u32 = undefined;
    for (0..32) |i| p[i] = @intCast(4000 + i);

    const free_init = pager.freeBlocksRemaining(0);
    try pager.ensureRangeAllLayers(0, 0, 32);
    _ = try tree.insertFromSeq(&pager, 0, &p, null);
    pager.freeSequence(0);
    try std.testing.expectEqual(free_init - 2, pager.freeBlocksRemaining(0));

    // Re-insert identical tokens from seq 1 with freshly allocated blocks -> adopts seq 1's blocks & frees orphaned blocks.
    try pager.ensureRangeAllLayers(1, 0, 32);
    try std.testing.expectEqual(free_init - 4, pager.freeBlocksRemaining(0));
    _ = try tree.insertFromSeq(&pager, 1, &p, null);
    try std.testing.expectEqual(free_init - 2, pager.freeBlocksRemaining(0));

    // While seq 1 still holds ref_count >= 2 on those blocks, seq 2 cannot free seq 1's active blocks.
    try pager.ensureRangeAllLayers(2, 0, 32);
    try std.testing.expectEqual(free_init - 4, pager.freeBlocksRemaining(0));
    _ = try tree.insertFromSeq(&pager, 2, &p, null);
    try std.testing.expectEqual(free_init - 4, pager.freeBlocksRemaining(0));

    pager.freeSequence(1);
    pager.freeSequence(2);
    try std.testing.expectEqual(free_init - 2, pager.freeBlocksRemaining(0));
}

test "RadixTree UniformBlockPool prefix match, snapshot boundary fallback, refcount protection, and LRU eviction" {
    const allocator = std.testing.allocator;
    const PoolHarness = struct {
        free: [8]u32 = .{ 7, 6, 5, 4, 3, 2, 1, 0 },
        free_len: usize = 8,
        refs: [8]u32 = @splat(0),

        fn allocBlk(self: *@This()) u32 {
            self.free_len -= 1;
            const b = self.free[self.free_len];
            self.refs[b] = 1;
            return b;
        }
        fn release(ctx: *anyopaque, blk: u32) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.refs[blk] > 0) self.refs[blk] -= 1;
            if (self.refs[blk] == 0) {
                self.free[self.free_len] = blk;
                self.free_len += 1;
            }
        }
        fn pool(self: *@This()) UniformBlockPool {
            return .{ .ctx = self, .ref_counts = &self.refs, .releaseFn = release };
        }
    };

    var h = PoolHarness{};
    var tree = RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();

    var p_a: [48]u32 = undefined;
    for (0..48) |i| p_a[i] = @intCast(500 + i);
    const seq_a_blks = [_]u32{ h.allocBlk(), h.allocBlk(), h.allocBlk() };
    _ = try tree.insertUniformBlocks(h.pool(), seq_a_blks[0..2], p_a[0..32], 1);
    _ = try tree.insertUniformBlocks(h.pool(), seq_a_blks[0..3], p_a[0..48], 2);
    for (seq_a_blks) |b| PoolHarness.release(&h, b);
    try std.testing.expectEqual(@as(usize, 3), tree.cached_blocks);
    try std.testing.expectEqual(@as(usize, 5), h.free_len);

    // Exact 48-token prompt with max_usable_blocks=2 must fall back to snapshot 1 at 32 tokens!
    var bound = std.ArrayList(u32).empty;
    defer bound.deinit(allocator);
    const mr = try tree.bindPrefixUniform(&bound, allocator, h.pool(), &p_a, 2);
    try std.testing.expectEqual(@as(usize, 32), mr.matched_tokens);
    try std.testing.expectEqual(@as(?u32, 1), mr.snapshot_slot);
    try std.testing.expectEqual(@as(usize, 2), bound.items.len);

    // Leaf block 2 (not bound by seq B) evicts and returns snapshot 2; blocks 0..1 stay protected.
    var freed_snaps = std.ArrayList(u32).empty;
    defer freed_snaps.deinit(allocator);
    const ev1 = tree.evictUniformLru(h.pool(), 3, &freed_snaps, allocator);
    try std.testing.expectEqual(@as(usize, 1), ev1);
    try std.testing.expectEqualSlices(u32, &.{2}, freed_snaps.items);

    // Calling clearUniformAll + detachAllSnapshots while bound holds refs must strip snapshot 1 from surviving nodes.
    try std.testing.expectEqual(@as(usize, 0), tree.clearUniformAll(h.pool()));
    tree.detachAllSnapshots();
    try std.testing.expectEqual(@as(usize, 2), tree.cached_blocks);
    try std.testing.expectEqual(@as(?u32, null), tree.matchPrefix(&p_a).snapshot_slot);

    for (bound.items) |b| PoolHarness.release(&h, b);
    const ev2 = tree.clearUniformAll(h.pool());
    try std.testing.expectEqual(@as(usize, 2), ev2);
    try std.testing.expectEqual(@as(usize, 8), h.free_len);
}

test "RadixTree SteerCacheSalt isolates uniform prefix and snapshots" {
    const allocator = std.testing.allocator;
    const LocalPool = struct {
        free: [8]u32 = .{ 0, 1, 2, 3, 4, 5, 6, 7 },
        free_len: usize = 8,
        refs: [8]u32 = @splat(0),

        fn allocBlk(self: *@This()) u32 {
            self.free_len -= 1;
            const b = self.free[self.free_len];
            self.refs[b] = 1;
            return b;
        }
        fn release(ctx: *anyopaque, blk: u32) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.refs[blk] > 0) self.refs[blk] -= 1;
            if (self.refs[blk] == 0) {
                self.free[self.free_len] = blk;
                self.free_len += 1;
            }
        }
        fn pool(self: *@This()) UniformBlockPool {
            return .{ .ctx = self, .ref_counts = &self.refs, .releaseFn = release };
        }
    };

    var h = LocalPool{};
    var tree = RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();

    var p_a: [32]u32 = undefined;
    for (&p_a, 0..) |*t, i| t.* = @intCast(10 + i);
    const blks_a = [_]u32{ h.allocBlk(), h.allocBlk() };
    const blks_b = [_]u32{ h.allocBlk(), h.allocBlk() };

    const salt_1: u128 = 0x1111_2222_3333_4444_5555_6666_7777_8888;
    const salt_2: u128 = 0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0001;

    _ = try tree.insertUniformBlocksSalted(h.pool(), &blks_a, &p_a, 1, salt_1);
    _ = try tree.insertUniformBlocksSalted(h.pool(), &blks_b, &p_a, 2, salt_2);
    for (blks_a) |b| LocalPool.release(&h, b);
    for (blks_b) |b| LocalPool.release(&h, b);

    // Same tokens, different salts must never collide
    const m1 = tree.matchPrefixSalted(&p_a, salt_1);
    try std.testing.expectEqual(@as(?u32, 1), m1.snapshot_slot);
    try std.testing.expectEqual(@as(usize, 32), m1.matched_tokens);

    const m2 = tree.matchPrefixSalted(&p_a, salt_2);
    try std.testing.expectEqual(@as(?u32, 2), m2.snapshot_slot);
    try std.testing.expectEqual(@as(usize, 32), m2.matched_tokens);

    // Unsalted (alpha = 0) shares neither salted entry
    const m0 = tree.matchPrefixSalted(&p_a, 0);
    try std.testing.expectEqual(@as(?u32, null), m0.snapshot_slot);
    try std.testing.expectEqual(@as(usize, 0), m0.matched_tokens);

    const ev = tree.clearUniformAll(h.pool());
    try std.testing.expectEqual(@as(usize, 4), ev);
    try std.testing.expectEqual(@as(usize, 8), h.free_len);
}

test "ChunkReuseIndex bounded zero-churn LRU reuses non-prefix chunks and isolates salts" {
    try std.testing.expectError(error.InvalidCapacity, ChunkReuseIndex.init(0));
    try std.testing.expectError(error.InvalidCapacity, ChunkReuseIndex.init(MAX_CHUNK_REUSE_CAP + 1));

    var idx = try ChunkReuseIndex.init(3);

    var c0: [BLOCK_SIZE]u32 = undefined;
    var c1: [BLOCK_SIZE]u32 = undefined;
    var c2: [BLOCK_SIZE]u32 = undefined;
    var c3: [BLOCK_SIZE]u32 = undefined;
    var prefix_a: [BLOCK_SIZE]u32 = undefined;
    var prefix_b: [BLOCK_SIZE]u32 = undefined;
    for (0..BLOCK_SIZE) |i| {
        c0[i] = @intCast(100 + i);
        c1[i] = @intCast(200 + i);
        c2[i] = @intCast(300 + i);
        c3[i] = @intCast(400 + i);
        prefix_a[i] = @intCast(900 + i);
        prefix_b[i] = @intCast(1900 + i);
    }

    // Insert 3 non-prefix chunks (capacity = 3) with explicit causal position & context_hash.
    const ctx_b = ChunkReuseIndex.chainContextHash(0, &prefix_b, 0);
    const ctx_c0 = ChunkReuseIndex.chainContextHash(ctx_b, &c0, 0);
    const ctx_c1 = ChunkReuseIndex.chainContextHash(ctx_c0, &c1, 0);
    const ctx_c2 = ChunkReuseIndex.chainContextHash(ctx_c1, &c2, 0);
    const pos_c0: u32 = BLOCK_SIZE;
    const pos_c1: u32 = 2 * BLOCK_SIZE;
    const pos_c2: u32 = 3 * BLOCK_SIZE;
    const pos_c3: u32 = 2 * BLOCK_SIZE;

    const r0 = idx.insert(&c0, 0, pos_c0, ctx_b, 10, vpage.NONE, .vram, 1, 5);
    try std.testing.expect(r0.evicted == null and !r0.updated);
    _ = idx.insert(&c1, 0, pos_c1, ctx_c0, 11, vpage.NONE, .vram, 1, 6);
    _ = idx.insert(&c2, 0, pos_c2, ctx_c1, 12, 2, .ram, 2, 9);
    try std.testing.expectEqual(@as(usize, 3), idx.len());

    // Touch c0 -> order becomes [c0 (MRU), c2, c1 (LRU)].
    const hit0 = idx.lookup(&c0, 0, pos_c0, ctx_b).?;
    try std.testing.expectEqual(@as(u32, 10), hit0.phys_block);
    try std.testing.expectEqual(@as(u32, 2), hit0.hit_count);

    // Different steer_salt, position, or preceding context_hash MUST miss.
    try std.testing.expectEqual(@as(?*const ChunkHashEntry, null), idx.lookup(&c0, 0xCAFE_BABE, pos_c0, ctx_b));
    try std.testing.expectEqual(@as(?*const ChunkHashEntry, null), idx.lookup(&c0, 0, pos_c0 + BLOCK_SIZE, ctx_b));
    try std.testing.expectEqual(@as(?*const ChunkHashEntry, null), idx.lookup(&c0, 0, pos_c0, ctx_b ^ 1));
    try std.testing.expectEqual(@as(?*const ChunkHashEntry, null), idx.peek(&c0, 0, pos_c0 + 1, ctx_b));
    try std.testing.expectEqual(@as(?*const ChunkHashEntry, null), idx.peek(&c0, 0, pos_c0, ChunkReuseIndex.chainContextHash(0, &prefix_a, 0)));

    // Inserting c3 at capacity (placed at pos_c3 after prefix_b + c0) evicts LRU tail (c1).
    const r3 = idx.insert(&c3, 0, pos_c3, ctx_c0, 13, vpage.NONE, .vram, 3, 12);
    try std.testing.expectEqual(@as(u32, 11), r3.evicted.?.phys_block);
    try std.testing.expectEqual(@as(usize, 3), idx.len());
    try std.testing.expectEqual(@as(?*const ChunkHashEntry, null), idx.peek(&c1, 0, pos_c1, ctx_c0));
    try std.testing.expect(idx.peek(&c0, 0, pos_c0, ctx_b) != null);
    try std.testing.expect(idx.peek(&c2, 0, pos_c2, ctx_c1) != null);
    _ = ctx_c2;

    // Cross-request scan with identical prefix_b + position + context matches c0 & c3.
    var req_b: [4 * BLOCK_SIZE]u32 = undefined;
    @memcpy(req_b[0..BLOCK_SIZE], &prefix_b);
    @memcpy(req_b[BLOCK_SIZE .. 2 * BLOCK_SIZE], &c0);
    @memcpy(req_b[2 * BLOCK_SIZE .. 3 * BLOCK_SIZE], &c3);
    @memcpy(req_b[3 * BLOCK_SIZE .. 4 * BLOCK_SIZE], &prefix_a);
    try std.testing.expectEqual(@as(usize, 2), idx.scanReusableChunks(&req_b, 0, 0, 0));

    // Shifted base_position or altered preceding token (context_hash mismatch) MUST yield 0 hits.
    try std.testing.expectEqual(@as(usize, 0), idx.scanReusableChunks(&req_b, 0, BLOCK_SIZE, 0));
    try std.testing.expectEqual(@as(usize, 0), idx.scanReusableChunks(&req_b, 0, 0, 0xDEAD_BEEF));
    var req_diff_ctx = req_b;
    req_diff_ctx[0] ^= 1;
    try std.testing.expectEqual(@as(usize, 0), idx.scanReusableChunks(&req_diff_ctx, 0, 0, 0));

    // Heavy churn (no tombstone accumulation / no capacity drift).
    for (0..4000) |step| {
        var tmp: [BLOCK_SIZE]u32 = undefined;
        for (&tmp, 0..) |*t, i| t.* = @intCast(step * 31 + i);
        const res = idx.insert(
            &tmp,
            0,
            @intCast((step % 64) * BLOCK_SIZE),
            @intCast(step),
            @intCast(step),
            vpage.NONE,
            .vram,
            step,
            @intCast(step % 16),
        );
        try std.testing.expect(res.evicted != null);
        try std.testing.expectEqual(@as(usize, 3), idx.len());
    }

    // Explicit remove + backward-shift deletion check under forced hash collision.
    idx.reset();
    _ = idx.insert(&c0, 0, pos_c0, ctx_b, 1, vpage.NONE, .vram, 1, 0);
    _ = idx.insert(&c1, 0, pos_c1, ctx_c0, 2, vpage.NONE, .vram, 1, 1);
    const h_shared = idx.entries[0].chunk_hash;
    // Force c1 to share c0's hash bucket to exercise collision rejection & backward-shift delete.
    idx.hashRemoveAt(idx.entry_hash_slot[1]);
    idx.entries[1].chunk_hash = h_shared;
    idx.hashInsert(1, h_shared);
    // Remove c0; backward-shift must slide c1 down into c0's home slot (zero tombstones).
    const removed0 = idx.remove(&c0, 0, pos_c0, ctx_b).?;
    try std.testing.expectEqual(@as(u32, 1), removed0.phys_block);
    try std.testing.expectEqual(@as(usize, 1), idx.len());
    try std.testing.expectEqual(@as(u16, 1), idx.hash_slots[ChunkReuseIndex.slotForHash(h_shared)]);
    const found_collided = idx.findSlotConst(&c1, 0, pos_c1, ctx_c0, h_shared);
    try std.testing.expect(found_collided.slot != null);
    try std.testing.expectEqual(@as(u32, 2), idx.evictLru().?.phys_block);
    try std.testing.expectEqual(@as(usize, 0), idx.len());
    try std.testing.expectEqual(@as(?ChunkHashEntry, null), idx.evictLru());
}
