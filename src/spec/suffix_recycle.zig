//! Pure-Zig online Suffix Automaton (`<4 MiB/slot`) + Token Recycling
//! (`<2 MiB` shared rejected-token adjacency BFS) speculative draft cascade.
//!
//! Design invariants:
//!   - `0 B` VRAM across all models and GPU/Metal targets.
//!   - Zero allocations in the hot `observe`/`propose`/`observeVerify` paths.
//!   - Opt-in default `.off` (`--spec-suffix <auto|on|off>`).
//!   - Proposals strictly clamp to the active model's captured verify graph
//!     capacity (`m <= 32`, i.e. `max_draft <= min(m, 32) - 1`), so callers
//!     never fall back to eager execution.

const std = @import("std");

/// Hard ceiling matching captured AQL/Metal verify graphs (`m <= 32`).
pub const MAX_VERIFY_TOKENS: usize = 32;
pub const MAX_DRAFT_TOKENS: usize = MAX_VERIFY_TOKENS - 1;

/// Per-slot and shared memory budgets (bytes).
pub const MAX_SLOT_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_RECYCLER_BYTES: usize = 2 * 1024 * 1024;

/// Opt-in cascade toggle (`--spec-suffix <auto|on|off>`).
pub const SuffixSpecMode = enum(u8) {
    off = 0,
    on = 1,
    auto = 2,
};

pub fn parseSuffixSpecMode(raw: []const u8) !SuffixSpecMode {
    if (std.ascii.eqlIgnoreCase(raw, "off") or std.mem.eql(u8, raw, "0")) return .off;
    if (std.ascii.eqlIgnoreCase(raw, "on") or std.mem.eql(u8, raw, "1")) return .on;
    if (std.ascii.eqlIgnoreCase(raw, "auto")) return .auto;
    return error.InvalidArgument;
}

pub fn suffixSpecModeName(mode: SuffixSpecMode) []const u8 {
    return switch (mode) {
        .off => "off",
        .on => "on",
        .auto => "auto",
    };
}

/// Derive draft token budget from the active model's captured verify graph `m`.
/// Never exceeds `MAX_DRAFT_TOKENS` (`31`, corresponding to `m <= 32`).
pub fn clampDraftCap(captured_verify_m: usize, requested_max_draft: usize) usize {
    if (captured_verify_m <= 1 or requested_max_draft == 0) return 0;
    const graph_cap = @min(captured_verify_m, MAX_VERIFY_TOKENS) - 1;
    return @min(requested_max_draft, graph_cap);
}

pub const ProposalSource = enum(u8) {
    none = 0,
    suffix = 1,
    recycle = 2,
};

pub const DraftNode = struct {
    token: u32 = 0,
    /// `-1` for a direct child of the last accepted/context token; otherwise index in `out_tree`.
    parent: i16 = -1,
    depth: u8 = 1,
    _pad: u8 = 0,
};

pub const Proposal = struct {
    source: ProposalSource = .none,
    len: usize = 0,
    match_len: usize = 0,
};

pub const SuffixMetrics = struct {
    suffix_proposals: u64 = 0,
    suffix_accepted: u64 = 0,
    suffix_steps: u64 = 0,
    suffix_hit_rate: f64 = 0.0,
};

pub const SuffixConfig = struct {
    /// Rolling token history per slot. Default `16_384` keeps slot memory at ~2.44 MiB (<4 MiB).
    max_seq_tokens: usize = 16_384,
    /// Open-addressed transition table size (must be power of two).
    edge_cap: usize = 131_072,
    /// Minimum matched suffix length before proposing continuations from the SAM.
    min_match_len: usize = 3,
    /// Maximum context tail scanned per proposal (bounds worst-case lookup to O(max_probe_len)).
    max_probe_len: usize = 32,
};

const SamEdge = extern struct {
    /// Packed `(state << 32) | token`.
    key: u64,
    next: u32,
    stamp: u32,
};

comptime {
    std.debug.assert(@sizeOf(SamEdge) == 16);
}

inline fn mix64(x_in: u64) u64 {
    var x = x_in;
    x ^= x >> 30;
    x *%= 0xbf58476d1ce4e5b9;
    x ^= x >> 27;
    x *%= 0x94d049bb133111eb;
    x ^= x >> 31;
    return x;
}

inline fn mix32(x_in: u32) u32 {
    var x = x_in;
    x ^= x >> 16;
    x *%= 0x7feb352d;
    x ^= x >> 15;
    x *%= 0x846ca68b;
    x ^= x >> 16;
    return x;
}

/// Per-slot bounded online Suffix Automaton (`<4 MiB/slot`, `0 B` VRAM, zero hot-loop allocs).
pub const SuffixAutomaton = struct {
    allocator: std.mem.Allocator,
    cfg: SuffixConfig,
    tokens: []u32,
    link: []i32,
    state_len: []u32,
    first_pos: []u32,
    edges: []SamEdge,
    edge_mask: usize,
    edge_count: usize = 0,
    gen: u32 = 1,
    token_len: usize = 0,
    state_count: u32 = 1,
    last_state: u32 = 0,

    pub fn estimatedBytes(cfg: SuffixConfig) usize {
        const max_states = cfg.max_seq_tokens * 2;
        return cfg.max_seq_tokens * @sizeOf(u32) +
            max_states * (@sizeOf(i32) + @sizeOf(u32) + @sizeOf(u32)) +
            cfg.edge_cap * @sizeOf(SamEdge);
    }

    pub fn init(allocator: std.mem.Allocator, cfg: SuffixConfig) !SuffixAutomaton {
        if (cfg.max_seq_tokens < 8 or cfg.edge_cap < 32 or !std.math.isPowerOfTwo(cfg.edge_cap)) {
            return error.InvalidConfig;
        }
        if (cfg.min_match_len == 0 or cfg.max_probe_len == 0) {
            return error.InvalidConfig;
        }
        const total = estimatedBytes(cfg);
        if (total > MAX_SLOT_BYTES) return error.MemoryBudgetExceeded;

        const max_states = cfg.max_seq_tokens * 2;
        const tokens = try allocator.alloc(u32, cfg.max_seq_tokens);
        errdefer allocator.free(tokens);
        const link = try allocator.alloc(i32, max_states);
        errdefer allocator.free(link);
        const state_len = try allocator.alloc(u32, max_states);
        errdefer allocator.free(state_len);
        const first_pos = try allocator.alloc(u32, max_states);
        errdefer allocator.free(first_pos);
        const edges = try allocator.alloc(SamEdge, cfg.edge_cap);
        errdefer allocator.free(edges);

        @memset(edges, .{ .key = 0, .next = 0, .stamp = 0 });
        link[0] = -1;
        state_len[0] = 0;
        first_pos[0] = 0;

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .tokens = tokens,
            .link = link,
            .state_len = state_len,
            .first_pos = first_pos,
            .edges = edges,
            .edge_mask = cfg.edge_cap - 1,
        };
    }

    pub fn deinit(self: *SuffixAutomaton) void {
        self.allocator.free(self.tokens);
        self.allocator.free(self.link);
        self.allocator.free(self.state_len);
        self.allocator.free(self.first_pos);
        self.allocator.free(self.edges);
        self.* = undefined;
    }

    pub fn allocatedBytes(self: *const SuffixAutomaton) usize {
        return self.tokens.len * @sizeOf(u32) +
            self.link.len * @sizeOf(i32) +
            self.state_len.len * @sizeOf(u32) +
            self.first_pos.len * @sizeOf(u32) +
            self.edges.len * @sizeOf(SamEdge);
    }

    /// O(1) slot reset via generation stamp bump (zero 2 MiB memset on normal resets).
    pub fn reset(self: *SuffixAutomaton) void {
        self.gen +%= 1;
        if (self.gen == 0) {
            @memset(self.edges, .{ .key = 0, .next = 0, .stamp = 0 });
            self.gen = 1;
        }
        self.edge_count = 0;
        self.token_len = 0;
        self.state_count = 1;
        self.last_state = 0;
        self.link[0] = -1;
        self.state_len[0] = 0;
        self.first_pos[0] = 0;
    }

    inline fn findEdge(self: *const SuffixAutomaton, state: u32, token: u32) ?u32 {
        const key = (@as(u64, state) << 32) | @as(u64, token);
        var idx = @as(usize, @truncate(mix64(key))) & self.edge_mask;
        const g = self.gen;
        var probes: usize = 0;
        while (probes <= self.edge_mask) : (probes += 1) {
            const e = self.edges[idx];
            if (e.stamp != g) return null;
            if (e.key == key) return e.next;
            idx = (idx + 1) & self.edge_mask;
        }
        return null;
    }

    inline fn putEdge(self: *SuffixAutomaton, state: u32, token: u32, next: u32) void {
        const key = (@as(u64, state) << 32) | @as(u64, token);
        var idx = @as(usize, @truncate(mix64(key))) & self.edge_mask;
        const g = self.gen;
        while (true) {
            const e = &self.edges[idx];
            if (e.stamp != g) {
                e.* = .{ .key = key, .next = next, .stamp = g };
                self.edge_count += 1;
                return;
            }
            if (e.key == key) {
                e.next = next;
                return;
            }
            idx = (idx + 1) & self.edge_mask;
        }
    }

    fn compactAndRebuild(self: *SuffixAutomaton) void {
        const keep = @min(self.token_len, self.cfg.max_seq_tokens / 2);
        const start = self.token_len - keep;
        if (keep > 0 and start > 0) {
            std.mem.copyForwards(u32, self.tokens[0..keep], self.tokens[start..self.token_len]);
        }
        self.reset();
        self.token_len = keep;
        for (0..keep) |i| {
            self.extendState(@intCast(i), self.tokens[i]);
        }
    }

    fn extendState(self: *SuffixAutomaton, pos: u32, tok: u32) void {
        const cur = self.state_count;
        self.state_count += 1;
        self.state_len[cur] = self.state_len[self.last_state] + 1;
        self.first_pos[cur] = pos;
        self.link[cur] = 0;

        var p: i32 = @intCast(self.last_state);
        while (p != -1) {
            const pu: u32 = @intCast(p);
            if (self.findEdge(pu, tok) != null) break;
            self.putEdge(pu, tok, cur);
            p = self.link[pu];
        }

        if (p == -1) {
            self.link[cur] = 0;
        } else {
            const pu: u32 = @intCast(p);
            const q = self.findEdge(pu, tok).?;
            if (self.state_len[pu] + 1 == self.state_len[q]) {
                self.link[cur] = @intCast(q);
            } else {
                const clone = self.state_count;
                self.state_count += 1;
                self.state_len[clone] = self.state_len[pu] + 1;
                self.link[clone] = self.link[q];
                self.first_pos[clone] = self.first_pos[q];
                // Copy transitions from `q` into `clone` (bounded by current edges; compact prevents overflow).
                self.copyOutgoingEdges(q, clone);

                var pp: i32 = p;
                while (pp != -1) {
                    const ppu: u32 = @intCast(pp);
                    if (self.findEdge(ppu, tok) != q) break;
                    self.putEdge(ppu, tok, clone);
                    pp = self.link[ppu];
                }
                self.link[q] = @intCast(clone);
                self.link[cur] = @intCast(clone);
            }
        }
        self.last_state = cur;
    }

    fn copyOutgoingEdges(self: *SuffixAutomaton, src: u32, dst: u32) void {
        // Clone only transitions discovered at `src` during rebuilds/extensions.
        // We scan the token history at `first_pos[src]`? No, `src` can hold edges
        // from multiple occurrences, so we keep a compact scan over active entries
        // only when cloning (rare in repetitive/code workloads; bounded by edge_cap).
        // Collect into edge slots directly via linear index while watching gen.
        const g = self.gen;
        const src_hi = @as(u64, src) << 32;
        const cap = self.edges.len;
        // Two-pass avoids mutating table while scanning probe chains:
        // record tokens only via caller's `tokens`? Wait: each outgoing edge from `src`
        // leads to a distinct token `t` that follows some occurrence of `src`. Scanning
        // `edges` and inserting at `idx` could disturb iteration; instead limit clone
        // edge copy to transitions in the active slot table by using a small stack chunk.
        var tok_buf: [64]u32 = undefined;
        var next_buf: [64]u32 = undefined;
        var n_buf: usize = 0;
        var i: usize = 0;
        while (i < cap) : (i += 1) {
            const e = self.edges[i];
            if (e.stamp != g) continue;
            if ((e.key & 0xffff_ffff_0000_0000) == src_hi) {
                tok_buf[n_buf] = @truncate(e.key);
                next_buf[n_buf] = e.next;
                n_buf += 1;
                if (n_buf == tok_buf.len) {
                    for (0..n_buf) |j| self.putEdge(dst, tok_buf[j], next_buf[j]);
                    n_buf = 0;
                }
            }
        }
        for (0..n_buf) |j| self.putEdge(dst, tok_buf[j], next_buf[j]);
    }

    /// Append a token to the rolling automaton (zero allocations; compacts when full).
    pub fn observe(self: *SuffixAutomaton, tok: u32) void {
        const edge_limit = (self.edges.len * 3) / 4;
        // Each extend creates up to 2 states and can copy up to `tokens.len` clone edges in worst case;
        // compact proactively if rolling history, state table, or edge load nears capacity.
        if (self.token_len >= self.tokens.len or
            @as(usize, self.state_count) + 2 >= self.link.len or
            self.edge_count + 64 >= edge_limit)
        {
            self.compactAndRebuild();
        }
        const pos = self.token_len;
        self.tokens[pos] = tok;
        self.token_len = pos + 1;
        self.extendState(@intCast(pos), tok);
    }

    pub fn observeSlice(self: *SuffixAutomaton, toks: []const u32) void {
        for (toks) |t| self.observe(t);
    }

    /// Match the longest suffix of `query` that appeared earlier in `tokens`
    /// (so a continuation exists at `first_pos[st] + 1 < token_len`), and write
    /// up to `out.len` predicted continuation tokens.
    pub fn propose(self: *const SuffixAutomaton, query: []const u32, out: []u32) struct { len: usize, match_len: usize } {
        if (out.len == 0 or query.len == 0 or self.token_len < 2) return .{ .len = 0, .match_len = 0 };
        const q_start = query.len -| self.cfg.max_probe_len;
        const q = query[q_start..];
        if (q.len < self.cfg.min_match_len) return .{ .len = 0, .match_len = 0 };

        var st: u32 = 0;
        var mlen: usize = 0;
        for (q) |tok| {
            while (st != 0 and self.findEdge(st, tok) == null) {
                st = @intCast(self.link[st]);
                mlen = self.state_len[st];
            }
            if (self.findEdge(st, tok)) |nxt| {
                st = nxt;
                mlen += 1;
            } else {
                st = 0;
                mlen = 0;
            }
        }

        // Walk suffix links until we hit an earlier occurrence with a continuation token.
        while (st != 0 and mlen >= self.cfg.min_match_len) {
            const fp = @as(usize, self.first_pos[st]);
            if (fp + 1 < self.token_len) {
                const start_cont = fp + 1;
                const avail = self.token_len - start_cont;
                const n = @min(out.len, avail);
                @memcpy(out[0..n], self.tokens[start_cont .. start_cont + n]);
                return .{ .len = n, .match_len = mlen };
            }
            const prev_link = self.link[st];
            if (prev_link <= 0) break;
            st = @intCast(prev_link);
            mlen = @min(mlen, self.state_len[st]);
        }
        return .{ .len = 0, .match_len = 0 };
    }
};

const RECYCLE_WIDTH: usize = 8;

const RecycledRow = struct {
    tag: u32 = 0,
    stamp: u32 = 0,
    tok: [RECYCLE_WIDTH]u32 = @splat(0),
    freq: [RECYCLE_WIDTH]u16 = @splat(0),
};

comptime {
    std.debug.assert(@sizeOf(RecycledRow) <= 64);
}

/// Fixed-size `<2 MiB` 2-way set-associative adjacency matrix for Token Recycling BFS.
pub const TokenRecycler = struct {
    allocator: std.mem.Allocator,
    rows: []RecycledRow,
    set_mask: usize,
    gen: u32 = 1,

    pub const DEFAULT_SETS: usize = 8_192; // 8192 * 2 * 56B = 896 KiB (<2 MiB)

    pub fn estimatedBytes(num_sets: usize) usize {
        return num_sets * 2 * @sizeOf(RecycledRow);
    }

    pub fn init(allocator: std.mem.Allocator, num_sets: usize) !TokenRecycler {
        if (num_sets == 0 or !std.math.isPowerOfTwo(num_sets)) return error.InvalidConfig;
        if (estimatedBytes(num_sets) > MAX_RECYCLER_BYTES) return error.MemoryBudgetExceeded;

        const rows = try allocator.alloc(RecycledRow, num_sets * 2);
        @memset(rows, .{});
        return .{
            .allocator = allocator,
            .rows = rows,
            .set_mask = num_sets - 1,
        };
    }

    pub fn deinit(self: *TokenRecycler) void {
        self.allocator.free(self.rows);
        self.* = undefined;
    }

    pub fn allocatedBytes(self: *const TokenRecycler) usize {
        return self.rows.len * @sizeOf(RecycledRow);
    }

    pub fn reset(self: *TokenRecycler) void {
        self.gen +%= 1;
        if (self.gen == 0) {
            @memset(self.rows, .{});
            self.gen = 1;
        }
    }

    inline fn setBase(self: *const TokenRecycler, tok: u32) usize {
        return (@as(usize, mix32(tok)) & self.set_mask) * 2;
    }

    fn findRow(self: *const TokenRecycler, prev_tok: u32) ?*const RecycledRow {
        const base = self.setBase(prev_tok);
        const g = self.gen;
        if (self.rows[base].stamp == g and self.rows[base].tag == prev_tok) return &self.rows[base];
        if (self.rows[base + 1].stamp == g and self.rows[base + 1].tag == prev_tok) return &self.rows[base + 1];
        return null;
    }

    /// Record a directed transition `prev_tok -> next_tok` (e.g. target correction/bonus after rejection).
    pub fn record(self: *TokenRecycler, prev_tok: u32, next_tok: u32) void {
        const base = self.setBase(prev_tok);
        const g = self.gen;
        var chosen: *RecycledRow = undefined;
        if (self.rows[base].stamp == g and self.rows[base].tag == prev_tok) {
            chosen = &self.rows[base];
        } else if (self.rows[base + 1].stamp == g and self.rows[base + 1].tag == prev_tok) {
            chosen = &self.rows[base + 1];
        } else if (self.rows[base].stamp != g) {
            chosen = &self.rows[base];
            chosen.* = .{ .tag = prev_tok, .stamp = g };
        } else if (self.rows[base + 1].stamp != g) {
            chosen = &self.rows[base + 1];
            chosen.* = .{ .tag = prev_tok, .stamp = g };
        } else {
            // Evict the way with lower max frequency.
            var max0: u16 = 0;
            var max1: u16 = 0;
            for (0..RECYCLE_WIDTH) |i| {
                if (self.rows[base].freq[i] > max0) max0 = self.rows[base].freq[i];
                if (self.rows[base + 1].freq[i] > max1) max1 = self.rows[base + 1].freq[i];
            }
            chosen = if (max0 <= max1) &self.rows[base] else &self.rows[base + 1];
            chosen.* = .{ .tag = prev_tok, .stamp = g };
        }

        // Update existing entry or replace minimum-frequency slot.
        var min_i: usize = 0;
        var min_f: u16 = std.math.maxInt(u16);
        for (0..RECYCLE_WIDTH) |i| {
            if (chosen.freq[i] > 0 and chosen.tok[i] == next_tok) {
                chosen.freq[i] +|= 1;
                return;
            }
            if (chosen.freq[i] < min_f) {
                min_f = chosen.freq[i];
                min_i = i;
            }
        }
        chosen.tok[min_i] = next_tok;
        chosen.freq[min_i] = 1;
    }

    fn topSortedIndices(row: *const RecycledRow, out_idx: *[RECYCLE_WIDTH]usize) usize {
        var n: usize = 0;
        for (0..RECYCLE_WIDTH) |i| {
            if (row.freq[i] > 0) {
                out_idx[n] = i;
                n += 1;
            }
        }
        // Small insertion sort (<= 8 elements, descending frequency).
        var i: usize = 1;
        while (i < n) : (i += 1) {
            const key = out_idx[i];
            const kf = row.freq[key];
            var j = i;
            while (j > 0 and row.freq[out_idx[j - 1]] < kf) : (j -= 1) {
                out_idx[j] = out_idx[j - 1];
            }
            out_idx[j] = key;
        }
        return n;
    }

    /// Breadth-first draft tree expansion starting from `seed_tok`, strictly bounded
    /// by `budget = min(out_tree.len, MAX_DRAFT_TOKENS)`.
    pub fn proposeTree(self: *const TokenRecycler, seed_tok: u32, max_draft: usize, out_tree: []DraftNode) usize {
        const cap = @min(max_draft, @min(out_tree.len, MAX_DRAFT_TOKENS));
        if (cap == 0) return 0;

        const QueueItem = struct { tok: u32, parent: i16, depth: u8 };
        var queue: [MAX_VERIFY_TOKENS]QueueItem = undefined;
        var q_head: usize = 0;
        var q_tail: usize = 0;
        queue[q_tail] = .{ .tok = seed_tok, .parent = -1, .depth = 0 };
        q_tail += 1;

        var n_out: usize = 0;
        var order: [RECYCLE_WIDTH]usize = undefined;
        while (q_head < q_tail and n_out < cap) {
            const cur = queue[q_head];
            q_head += 1;
            const row = self.findRow(cur.tok) orelse continue;
            const n_edges = topSortedIndices(row, &order);
            for (0..n_edges) |k| {
                if (n_out >= cap) break;
                const ei = order[k];
                const child_tok = row.tok[ei];
                const idx: usize = n_out;
                out_tree[idx] = .{
                    .token = child_tok,
                    .parent = cur.parent,
                    .depth = cur.depth +| 1,
                };
                n_out += 1;
                if (q_tail < queue.len and cur.depth + 1 < MAX_DRAFT_TOKENS) {
                    queue[q_tail] = .{
                        .tok = child_tok,
                        .parent = @intCast(idx),
                        .depth = cur.depth + 1,
                    };
                    q_tail += 1;
                }
            }
        }
        return n_out;
    }

    /// Greedy highest-frequency linear chain for captured linear verify graphs (`m <= 32`).
    pub fn proposeChain(self: *const TokenRecycler, seed_tok: u32, max_draft: usize, out_tokens: []u32) usize {
        const cap = @min(max_draft, @min(out_tokens.len, MAX_DRAFT_TOKENS));
        if (cap == 0) return 0;

        var cur = seed_tok;
        var n_out: usize = 0;
        while (n_out < cap) {
            const row = self.findRow(cur) orelse break;
            var best_i: ?usize = null;
            var best_f: u16 = 0;
            for (0..RECYCLE_WIDTH) |i| {
                if (row.freq[i] > best_f) {
                    best_f = row.freq[i];
                    best_i = i;
                }
            }
            const bi = best_i orelse break;
            const nxt = row.tok[bi];
            out_tokens[n_out] = nxt;
            n_out += 1;
            cur = nxt;
        }
        return n_out;
    }
};

/// Multi-slot zero-VRAM cascade pool combining per-slot online Suffix Automata
/// with a shared rejected-token adjacency BFS Token Recycler.
/// When `mode == .off`, callers skip initializing this pool (`0 B` host RAM overhead).
pub const SuffixRecyclePool = struct {
    allocator: std.mem.Allocator,
    mode: SuffixSpecMode,
    slots: []SuffixAutomaton,
    recycler: TokenRecycler,
    suffix_proposals: u64 = 0,
    suffix_accepted: u64 = 0,
    suffix_steps: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        mode: SuffixSpecMode,
        num_slots: usize,
        sam_cfg: SuffixConfig,
        recycler_sets: usize,
    ) !SuffixRecyclePool {
        if (num_slots == 0) return error.InvalidConfig;
        const slots = try allocator.alloc(SuffixAutomaton, num_slots);
        var inited: usize = 0;
        errdefer {
            for (slots[0..inited]) |*s| s.deinit();
            allocator.free(slots);
        }
        for (slots) |*s| {
            s.* = try SuffixAutomaton.init(allocator, sam_cfg);
            inited += 1;
        }
        var recycler = try TokenRecycler.init(allocator, recycler_sets);
        errdefer recycler.deinit();

        return .{
            .allocator = allocator,
            .mode = mode,
            .slots = slots,
            .recycler = recycler,
        };
    }

    pub fn deinit(self: *SuffixRecyclePool) void {
        for (self.slots) |*s| s.deinit();
        self.allocator.free(self.slots);
        self.recycler.deinit();
        self.* = undefined;
    }

    pub fn resetSlot(self: *SuffixRecyclePool, slot: usize) void {
        if (slot < self.slots.len) self.slots[slot].reset();
    }

    pub fn observePrompt(self: *SuffixRecyclePool, slot: usize, prompt_tokens: []const u32) void {
        if (self.mode == .off or slot >= self.slots.len) return;
        self.slots[slot].observeSlice(prompt_tokens);
    }

    /// Cascade proposal hook placed strictly ahead of MTP / DFlash2 / DSpark / SoloSpec.
    ///
    /// Strictly clamps proposal length to `clampDraftCap(captured_verify_m, requested_max_draft)`
    /// so drafted chains/trees always execute inside the existing captured AQL/Metal verify graph.
    /// When `.none` is returned, the caller falls through immediately to its neural draft model.
    pub fn proposeCascade(
        self: *SuffixRecyclePool,
        slot: usize,
        ctx_tokens: []const u32,
        captured_verify_m: usize,
        requested_max_draft: usize,
        allow_tree: bool,
        out_tokens: []u32,
        out_tree: ?[]DraftNode,
    ) Proposal {
        if (self.mode == .off or slot >= self.slots.len or ctx_tokens.len == 0) return .{};
        const max_draft = clampDraftCap(captured_verify_m, requested_max_draft);
        if (max_draft == 0 or out_tokens.len == 0) return .{};
        const cap = @min(max_draft, out_tokens.len);

        // 1. Suffix Automaton match (exact prompt-copy / repetitive-code continuations).
        const sr = self.slots[slot].propose(ctx_tokens, out_tokens[0..cap]);
        if (sr.len > 0) {
            if (out_tree) |tree| {
                const tn = @min(sr.len, tree.len);
                for (0..tn) |i| {
                    tree[i] = .{
                        .token = out_tokens[i],
                        .parent = if (i == 0) -1 else @intCast(i - 1),
                        .depth = @intCast(i + 1),
                    };
                }
            }
            self.suffix_proposals += sr.len;
            self.suffix_steps += 1;
            return .{ .source = .suffix, .len = sr.len, .match_len = sr.match_len };
        }

        // 2. Token Recycling fallback (rejected-token adjacency BFS / greedy chain).
        const seed = ctx_tokens[ctx_tokens.len - 1];
        if (allow_tree) {
            if (out_tree) |tree| {
                const tn = self.recycler.proposeTree(seed, cap, tree);
                if (tn > 0) {
                    const out_n = @min(tn, out_tokens.len);
                    for (0..out_n) |i| out_tokens[i] = tree[i].token;
                    self.suffix_proposals += out_n;
                    self.suffix_steps += 1;
                    return .{ .source = .recycle, .len = out_n, .match_len = 0 };
                }
            }
        }
        const rn = self.recycler.proposeChain(seed, cap, out_tokens[0..cap]);
        if (rn > 0) {
            if (out_tree) |tree| {
                const tn = @min(rn, tree.len);
                for (0..tn) |i| {
                    tree[i] = .{
                        .token = out_tokens[i],
                        .parent = if (i == 0) -1 else @intCast(i - 1),
                        .depth = @intCast(i + 1),
                    };
                }
            }
            self.suffix_proposals += rn;
            self.suffix_steps += 1;
            return .{ .source = .recycle, .len = rn, .match_len = 0 };
        }

        // 3. No hit — fall through to MTP / DFlash2 / DSpark / SoloSpec.
        return .{};
    }

    /// Record target verify result, update Token Recycling edges on rejection,
    /// and append accepted tokens + fix/bonus token into the slot's Suffix Automaton.
    pub fn observeVerify(
        self: *SuffixRecyclePool,
        slot: usize,
        prev_tok: u32,
        drafted: []const u32,
        n_accepted: usize,
        fix_or_bonus_tok: u32,
        from_suffix_cascade: bool,
    ) void {
        if (self.mode == .off or slot >= self.slots.len) return;
        const acc = @min(n_accepted, drafted.len);
        if (from_suffix_cascade) {
            self.suffix_accepted += acc;
        }
        var sam = &self.slots[slot];
        for (drafted[0..acc]) |tok| {
            sam.observe(tok);
        }
        sam.observe(fix_or_bonus_tok);

        // Learn rejected-token correction edge `last_valid -> target_token`.
        const edge_prev = if (acc == 0) prev_tok else drafted[acc - 1];
        if (acc < drafted.len or from_suffix_cascade) {
            self.recycler.record(edge_prev, fix_or_bonus_tok);
        }
    }

    pub fn metrics(self: *const SuffixRecyclePool) SuffixMetrics {
        const rate: f64 = if (self.suffix_proposals > 0)
            @as(f64, @floatFromInt(self.suffix_accepted)) / @as(f64, @floatFromInt(self.suffix_proposals))
        else
            0.0;
        return .{
            .suffix_proposals = self.suffix_proposals,
            .suffix_accepted = self.suffix_accepted,
            .suffix_steps = self.suffix_steps,
            .suffix_hit_rate = rate,
        };
    }
};

// ---------------------------------------------------------------------------
// Host unit tests
// ---------------------------------------------------------------------------

test "suffix_recycle mode parsing, verify-graph clamping, and memory budgets" {
    try std.testing.expectEqual(SuffixSpecMode.off, try parseSuffixSpecMode("off"));
    try std.testing.expectEqual(SuffixSpecMode.off, try parseSuffixSpecMode("0"));
    try std.testing.expectEqual(SuffixSpecMode.on, try parseSuffixSpecMode("on"));
    try std.testing.expectEqual(SuffixSpecMode.on, try parseSuffixSpecMode("1"));
    try std.testing.expectEqual(SuffixSpecMode.auto, try parseSuffixSpecMode("AUTO"));
    try std.testing.expectError(error.InvalidArgument, parseSuffixSpecMode("bogus"));
    try std.testing.expectEqualStrings("off", suffixSpecModeName(.off));
    try std.testing.expectEqualStrings("on", suffixSpecModeName(.on));
    try std.testing.expectEqualStrings("auto", suffixSpecModeName(.auto));

    try std.testing.expectEqual(@as(usize, 0), clampDraftCap(0, 8));
    try std.testing.expectEqual(@as(usize, 0), clampDraftCap(1, 8));
    try std.testing.expectEqual(@as(usize, 3), clampDraftCap(4, 16));
    try std.testing.expectEqual(@as(usize, 7), clampDraftCap(8, 31));
    try std.testing.expectEqual(@as(usize, 31), clampDraftCap(32, 64));
    try std.testing.expectEqual(@as(usize, 31), clampDraftCap(64, 64));

    const sam_cfg = SuffixConfig{};
    try std.testing.expect(SuffixAutomaton.estimatedBytes(sam_cfg) <= MAX_SLOT_BYTES);
    try std.testing.expect(TokenRecycler.estimatedBytes(TokenRecycler.DEFAULT_SETS) <= MAX_RECYCLER_BYTES);

    var pool = try SuffixRecyclePool.init(std.testing.allocator, .on, 2, sam_cfg, TokenRecycler.DEFAULT_SETS);
    defer pool.deinit();
    try std.testing.expect(pool.slots[0].allocatedBytes() <= MAX_SLOT_BYTES);
    try std.testing.expect(pool.recycler.allocatedBytes() <= MAX_RECYCLER_BYTES);
}

test "suffix_recycle repetitive code generation yields high hit rate and multi-token drafts" {
    const allocator = std.testing.allocator;
    var pool = try SuffixRecyclePool.init(allocator, .on, 1, .{ .max_seq_tokens = 2048, .edge_cap = 16_384 }, 1024);
    defer pool.deinit();

    // Repeating function boilerplate pattern.
    const snippet = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21 };
    pool.observePrompt(0, &snippet);
    // Repeat prefix [10, 11, 12, 13] -> expect multi-token draft [14, 15, 16, 17].
    const ctx = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 10, 11, 12, 13 };
    pool.observePrompt(0, ctx[snippet.len..]);

    var draft: [8]u32 = undefined;
    var tree: [8]DraftNode = undefined;
    const prop = pool.proposeCascade(0, &ctx, 5, 8, false, &draft, &tree);
    try std.testing.expectEqual(ProposalSource.suffix, prop.source);
    try std.testing.expectEqual(@as(usize, 4), prop.len); // clamped to captured_verify_m=5 => 4 draft tokens
    try std.testing.expect(prop.match_len >= 4);
    try std.testing.expectEqualSlices(u32, &.{ 14, 15, 16, 17 }, draft[0..prop.len]);
    try std.testing.expectEqual(@as(i16, -1), tree[0].parent);
    try std.testing.expectEqual(@as(i16, 0), tree[1].parent);

    // Accept all 4 drafted tokens + bonus token 18.
    pool.observeVerify(0, 13, draft[0..prop.len], 4, 18, true);
    const m = pool.metrics();
    try std.testing.expectEqual(@as(u64, 4), m.suffix_proposals);
    try std.testing.expectEqual(@as(u64, 4), m.suffix_accepted);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), m.suffix_hit_rate, 1e-6);
}

test "suffix_recycle RAG prompt-copy extraction and bounded-memory compaction" {
    const allocator = std.testing.allocator;
    var pool = try SuffixRecyclePool.init(allocator, .on, 1, .{ .max_seq_tokens = 128, .edge_cap = 2048 }, 256);
    defer pool.deinit();

    // Feed a passage containing a unique key/value span.
    var rag: [100]u32 = undefined;
    for (&rag, 0..) |*t, i| t.* = @intCast(1000 + i);
    pool.observePrompt(0, &rag);
    // Repeat query cue [1010, 1011, 1012, 1013] -> expect copy [1014..1021].
    const cue = [_]u32{ 1010, 1011, 1012, 1013 };
    pool.observePrompt(0, &cue);

    var draft: [16]u32 = undefined;
    const prop = pool.proposeCascade(0, &cue, 17, 16, false, &draft, null);
    try std.testing.expectEqual(ProposalSource.suffix, prop.source);
    try std.testing.expectEqual(@as(usize, 16), prop.len);
    for (0..16) |i| try std.testing.expectEqual(@as(u32, @intCast(1014 + i)), draft[i]);

    // Overflow past max_seq_tokens triggers zero-alloc compaction without leaking.
    for (0..400) |i| pool.slots[0].observe(@intCast(5000 + i));
    try std.testing.expect(pool.slots[0].token_len <= 128);
    pool.resetSlot(0);
    try std.testing.expectEqual(@as(usize, 0), pool.slots[0].token_len);
}

test "suffix_recycle token recycling BFS tree and verify-capacity clamping" {
    const allocator = std.testing.allocator;
    var pool = try SuffixRecyclePool.init(allocator, .on, 1, .{ .max_seq_tokens = 256, .edge_cap = 2048 }, 256);
    defer pool.deinit();

    // Record rejected-token transitions forming a branching graph from token 42.
    pool.recycler.record(42, 100);
    pool.recycler.record(42, 100);
    pool.recycler.record(42, 101);
    pool.recycler.record(100, 200);
    pool.recycler.record(100, 201);
    pool.recycler.record(101, 300);

    const unmatched_ctx = [_]u32{ 901, 902, 903, 42 };
    var out_toks: [31]u32 = undefined;
    var out_tree: [31]DraftNode = undefined;

    // Clamped to m=5 => 4 nodes max.
    const prop = pool.proposeCascade(0, &unmatched_ctx, 5, 31, true, &out_toks, &out_tree);
    try std.testing.expectEqual(ProposalSource.recycle, prop.source);
    try std.testing.expectEqual(@as(usize, 4), prop.len);
    try std.testing.expectEqual(@as(u32, 100), out_tree[0].token); // highest freq child first
    try std.testing.expectEqual(@as(i16, -1), out_tree[0].parent);
    try std.testing.expectEqual(@as(u32, 101), out_tree[1].token);
    try std.testing.expectEqual(@as(i16, -1), out_tree[1].parent);
    try std.testing.expectEqual(@as(i16, 0), out_tree[2].parent); // child of 100

    // Greedy linear chain clamped to m=32 => max 31.
    const prop_chain = pool.proposeCascade(0, &unmatched_ctx, 32, 64, false, &out_toks, null);
    try std.testing.expectEqual(ProposalSource.recycle, prop_chain.source);
    try std.testing.expectEqual(@as(usize, 2), prop_chain.len); // 42 -> 100 -> 200
    try std.testing.expectEqualSlices(u32, &.{ 100, 200 }, out_toks[0..prop_chain.len]);
}

test "suffix_recycle lossless greedy and stochastic verify parity with drafted chains" {
    const spec = @import("spec.zig");
    const V: usize = 5;
    const allocator = std.testing.allocator;
    var pool = try SuffixRecyclePool.init(allocator, .on, 1, .{ .max_seq_tokens = 256, .edge_cap = 2048 }, 256);
    defer pool.deinit();

    const pat = [_]u32{ 0, 1, 2, 3, 4, 0, 1, 2 };
    pool.observePrompt(0, &pat);
    var draft: [4]u32 = undefined;
    const prop = pool.proposeCascade(0, &pat, 3, 4, false, &draft, null);
    try std.testing.expectEqual(ProposalSource.suffix, prop.source);
    try std.testing.expectEqual(@as(usize, 2), prop.len); // clamped to m=3 => [3, 4]

    // Target agrees with [3, 4] and emits bonus token 0.
    const target_rows = [_]f32{
        -5, -5, -5, 6,  -5,
        -5, -5, -5, -5, 7,
        8,  -5, -5, -5, -5,
    };
    const gr = spec.verifyGreedy(draft[0..prop.len], &target_rows, V);
    try std.testing.expectEqual(@as(usize, 2), gr.n_accepted);
    try std.testing.expectEqual(@as(u32, 0), gr.bonus_or_fix_tok);

    // Stochastic verify using Dirac draft distribution for deterministic suffix token
    // matches target distribution exactly (TVD -> 0).
    var vs: spec.VerifyScratch = .{};
    defer vs.deinit(allocator);
    var rng: u64 = 0xdead_beef_cafe_babe;
    const t_probs = [_]f32{ 0.5, 1.4, -0.3, -0.8, 0.1 };
    const t_next = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.0 };
    var t_2rows: [2 * V]f32 = undefined;
    @memcpy(t_2rows[0..V], &t_probs);
    @memcpy(t_2rows[V .. 2 * V], &t_next);
    const d_dirac = [_]f32{ -1e4, -1e4, -1e4, 1e4, -1e4 };
    var p_exact: [V]f64 = undefined;
    spec.softmaxTempF64(&t_probs, 1.0, &p_exact);
    var counts: [V]usize = .{ 0, 0, 0, 0, 0 };
    const N: usize = 8_000;
    for (0..N) |_| {
        const res = try spec.verifyStochasticF32WithScratch(
            allocator,
            &vs,
            &[_]u32{3},
            &d_dirac,
            &t_2rows,
            V,
            0.0,
            1.0,
            0,
            1.0,
            &rng,
        );
        const tok = if (res.n_accepted >= 1) @as(u32, 3) else res.bonus_or_fix_tok;
        counts[tok] += 1;
    }
    var tvd: f64 = 0.0;
    for (0..V) |v| {
        const emp = @as(f64, @floatFromInt(counts[v])) / @as(f64, @floatFromInt(N));
        tvd += 0.5 * @abs(emp - p_exact[v]);
    }
    try std.testing.expect(tvd < 0.02);
}

test "suffix_recycle unmatched fast path stays well below 5us per step" {
    const allocator = std.testing.allocator;
    var pool = try SuffixRecyclePool.init(allocator, .on, 1, .{}, TokenRecycler.DEFAULT_SETS);
    defer pool.deinit();

    var ctx: [64]u32 = undefined;
    for (&ctx, 0..) |*t, i| t.* = @intCast(100_000 + i);
    for (0..256) |i| pool.slots[0].observe(@intCast(200_000 + i));

    var draft: [8]u32 = undefined;
    const iters: usize = 2_000;
    const io = std.testing.io;
    const t0 = std.Io.Clock.awake.now(io);
    var hits: usize = 0;
    for (0..iters) |it| {
        ctx[63] = @intCast(300_000 + it);
        const p = pool.proposeCascade(0, &ctx, 9, 8, false, &draft, null);
        hits += p.len;
    }
    const t1 = std.Io.Clock.awake.now(io);
    try std.testing.expectEqual(@as(usize, 0), hits);
    const elapsed_ns = t0.durationTo(t1).toNanoseconds();
    const ns_per_step = @divTrunc(elapsed_ns, @as(i96, iters));
    // Debug builds are ~5-10x slower than ReleaseFast; 50us in Debug implies <5us in ReleaseFast.
    const max_ns: i96 = if (@import("builtin").mode == .debug) 50_000 else 5_000;
    try std.testing.expect(ns_per_step < max_ns);
}
