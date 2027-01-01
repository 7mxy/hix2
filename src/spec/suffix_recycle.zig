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
    budget_exhausted: bool = false,
};

pub const SuffixMetrics = struct {
    suffix_proposals: u64 = 0,
    suffix_accepted: u64 = 0,
    suffix_steps: u64 = 0,
    suffix_budget_exhausted: u64 = 0,
    suffix_hit_rate: f64 = 0.0,
};

/// Strict per-lookup / per-batch host node-visit work budget so suffix lookup
/// and token-recycling traversal can never stall AQL kick at `c=4..16+`.
pub const LookupBudget = struct {
    max_visits: usize,
    visits_used: usize = 0,
    exhausted: bool = false,

    pub inline fn consume(self: *LookupBudget) bool {
        if (self.visits_used >= self.max_visits) {
            self.exhausted = true;
            return false;
        }
        self.visits_used += 1;
        return true;
    }

    pub inline fn remaining(self: *const LookupBudget) usize {
        return self.max_visits -| self.visits_used;
    }
};

pub const BatchProposalStats = struct {
    active_slots: usize = 0,
    suffix_hits: usize = 0,
    recycle_hits: usize = 0,
    budget_exhausted_slots: usize = 0,
    visits_used: usize = 0,
    visit_budget: usize = 0,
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
    /// Hard cap on host node visits / suffix-link hops / probes per lookup call.
    max_node_visits: usize = 256,
    /// Hard cap on open-addressing probe steps per edge lookup on the hot path.
    max_edge_probes: usize = 64,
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
        // By Blumer's theorem, a suffix automaton of length n has at most 3n - 4 transitions.
        // Requiring edge_cap >= 4 * max_seq_tokens guarantees load stays <= 75% (never full).
        const min_edge_cap = std.math.mul(usize, cfg.max_seq_tokens, 4) catch return error.InvalidConfig;
        if (cfg.edge_cap < min_edge_cap) return error.InvalidConfig;
        if (cfg.min_match_len == 0 or cfg.max_probe_len == 0 or cfg.max_node_visits == 0 or cfg.max_edge_probes == 0) {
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

    const EdgeLookup = union(enum) {
        found: u32,
        miss,
        budget_exhausted,
    };

    inline fn findEdgeBounded(self: *const SuffixAutomaton, state: u32, token: u32, budget: *LookupBudget) EdgeLookup {
        const key = (@as(u64, state) << 32) | @as(u64, token);
        var idx = @as(usize, @truncate(mix64(key))) & self.edge_mask;
        const g = self.gen;
        const probe_cap = @min(self.cfg.max_edge_probes, self.edges.len);
        var probes: usize = 0;
        while (probes < probe_cap) : (probes += 1) {
            if (!budget.consume()) return .budget_exhausted;
            const e = self.edges[idx];
            if (e.stamp != g) return .miss;
            if (e.key == key) return .{ .found = e.next };
            idx = (idx + 1) & self.edge_mask;
        }
        budget.exhausted = true;
        return .budget_exhausted;
    }

    inline fn putEdge(self: *SuffixAutomaton, state: u32, token: u32, next: u32) void {
        const key = (@as(u64, state) << 32) | @as(u64, token);
        var idx = @as(usize, @truncate(mix64(key))) & self.edge_mask;
        const g = self.gen;
        var probes: usize = 0;
        while (probes <= self.edge_mask) : (probes += 1) {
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
        return;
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
        const headroom = @min(@as(usize, 64), self.edges.len / 4);
        // Each extend creates up to 2 states and can copy up to `tokens.len` clone edges in worst case;
        // compact proactively if rolling history, state table, or edge load nears capacity.
        if (self.token_len >= self.tokens.len or
            @as(usize, self.state_count) + 2 >= self.link.len or
            self.edge_count + headroom >= edge_limit)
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

    /// Observe a prompt token slice into the copy-draft automaton while stripping
    /// leading line-number prefixes (e.g. `12: `, `   42 | `, `123\t`) after newlines
    /// so coding/edit prompts retain n-gram matches even when line numbers shift.
    /// Does NOT modify the caller's real KV/context tokens; target verification keeps
    /// outputs 100% lossless.
    pub fn observeSliceLineStripped(self: *SuffixAutomaton, toks: []const u32, filter: LinePrefixTokenFilter) usize {
        if (filter.require_monotonic and !hasMonotonicLineNumberTokens(toks, filter)) {
            self.observeSlice(toks);
            return 0;
        }
        var stripped: usize = 0;
        var at_bol = true;
        var i: usize = 0;
        while (i < toks.len) {
            if (at_bol) {
                if (matchLinePrefixTokenSpan(toks, i, filter)) |sp| {
                    stripped += sp.len;
                    i += sp.len;
                    at_bol = false;
                    continue;
                }
            }
            const tok = toks[i];
            self.observe(tok);
            at_bol = filter.is_newline(filter.ctx, tok);
            i += 1;
        }
        return stripped;
    }

    /// Bounded lookup honoring `budget` (counts transition probes and suffix-link hops).
    /// Early-exits with `budget_exhausted = true` so callers fall through to neural draft
    /// immediately rather than stalling AQL kick.
    pub fn proposeBounded(
        self: *const SuffixAutomaton,
        query: []const u32,
        out: []u32,
        budget: *LookupBudget,
    ) struct { len: usize, match_len: usize, budget_exhausted: bool } {
        if (out.len == 0 or query.len == 0 or self.token_len < 2) {
            return .{ .len = 0, .match_len = 0, .budget_exhausted = false };
        }
        const q_start = query.len -| self.cfg.max_probe_len;
        const q = query[q_start..];
        if (q.len < self.cfg.min_match_len) {
            return .{ .len = 0, .match_len = 0, .budget_exhausted = false };
        }

        var st: u32 = 0;
        var mlen: usize = 0;
        for (q) |tok| {
            var nxt_opt: ?u32 = null;
            while (true) {
                switch (self.findEdgeBounded(st, tok, budget)) {
                    .found => |nxt| {
                        nxt_opt = nxt;
                        break;
                    },
                    .budget_exhausted => {
                        return .{ .len = 0, .match_len = 0, .budget_exhausted = true };
                    },
                    .miss => {
                        if (st == 0) break;
                        if (!budget.consume()) {
                            return .{ .len = 0, .match_len = 0, .budget_exhausted = true };
                        }
                        st = @intCast(self.link[st]);
                        mlen = self.state_len[st];
                    },
                }
            }
            if (nxt_opt) |nxt| {
                st = nxt;
                mlen += 1;
            } else {
                st = 0;
                mlen = 0;
            }
        }

        // Walk suffix links until we hit an earlier occurrence with a continuation token.
        while (st != 0 and mlen >= self.cfg.min_match_len) {
            if (!budget.consume()) {
                return .{ .len = 0, .match_len = 0, .budget_exhausted = true };
            }
            const fp = @as(usize, self.first_pos[st]);
            if (fp + 1 < self.token_len) {
                const start_cont = fp + 1;
                const avail = self.token_len - start_cont;
                const n = @min(out.len, avail);
                @memcpy(out[0..n], self.tokens[start_cont .. start_cont + n]);
                return .{ .len = n, .match_len = mlen, .budget_exhausted = false };
            }
            const prev_link = self.link[st];
            if (prev_link <= 0) break;
            st = @intCast(prev_link);
            mlen = @min(mlen, self.state_len[st]);
        }
        return .{ .len = 0, .match_len = 0, .budget_exhausted = false };
    }

    /// Match the longest suffix of `query` that appeared earlier in `tokens`
    /// (so a continuation exists at `first_pos[st] + 1 < token_len`), and write
    /// up to `out.len` predicted continuation tokens. Bounded by `cfg.max_node_visits`.
    pub fn propose(self: *const SuffixAutomaton, query: []const u32, out: []u32) struct { len: usize, match_len: usize } {
        var budget = LookupBudget{ .max_visits = self.cfg.max_node_visits };
        const res = self.proposeBounded(query, out, &budget);
        return .{ .len = res.len, .match_len = res.match_len };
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
    /// by both `min(out_tree.len, MAX_DRAFT_TOKENS)` and the caller's `LookupBudget`.
    pub fn proposeTreeBounded(
        self: *const TokenRecycler,
        seed_tok: u32,
        max_draft: usize,
        out_tree: []DraftNode,
        budget: *LookupBudget,
    ) usize {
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
            if (!budget.consume()) break;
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

    pub fn proposeTree(self: *const TokenRecycler, seed_tok: u32, max_draft: usize, out_tree: []DraftNode) usize {
        var budget = LookupBudget{ .max_visits = MAX_VERIFY_TOKENS };
        return self.proposeTreeBounded(seed_tok, max_draft, out_tree, &budget);
    }

    /// Greedy highest-frequency linear chain bounded by `budget` and `m <= 32`.
    pub fn proposeChainBounded(
        self: *const TokenRecycler,
        seed_tok: u32,
        max_draft: usize,
        out_tokens: []u32,
        budget: *LookupBudget,
    ) usize {
        const cap = @min(max_draft, @min(out_tokens.len, MAX_DRAFT_TOKENS));
        if (cap == 0) return 0;

        var cur = seed_tok;
        var n_out: usize = 0;
        while (n_out < cap) {
            if (!budget.consume()) break;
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

    pub fn proposeChain(self: *const TokenRecycler, seed_tok: u32, max_draft: usize, out_tokens: []u32) usize {
        var budget = LookupBudget{ .max_visits = MAX_DRAFT_TOKENS };
        return self.proposeChainBounded(seed_tok, max_draft, out_tokens, &budget);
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
    slot_proposals: []u64,
    slot_accepted: []u64,
    slot_steps: []u64,
    slot_budget_exhausted: []u64,
    suffix_proposals: u64 = 0,
    suffix_accepted: u64 = 0,
    suffix_steps: u64 = 0,
    suffix_budget_exhausted: u64 = 0,
    batch_rr_cursor: usize = 0,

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

        const slot_proposals = try allocator.alloc(u64, num_slots);
        errdefer allocator.free(slot_proposals);
        @memset(slot_proposals, 0);
        const slot_accepted = try allocator.alloc(u64, num_slots);
        errdefer allocator.free(slot_accepted);
        @memset(slot_accepted, 0);
        const slot_steps = try allocator.alloc(u64, num_slots);
        errdefer allocator.free(slot_steps);
        @memset(slot_steps, 0);
        const slot_budget_exhausted = try allocator.alloc(u64, num_slots);
        errdefer allocator.free(slot_budget_exhausted);
        @memset(slot_budget_exhausted, 0);

        return .{
            .allocator = allocator,
            .mode = mode,
            .slots = slots,
            .recycler = recycler,
            .slot_proposals = slot_proposals,
            .slot_accepted = slot_accepted,
            .slot_steps = slot_steps,
            .slot_budget_exhausted = slot_budget_exhausted,
        };
    }

    pub fn deinit(self: *SuffixRecyclePool) void {
        for (self.slots) |*s| s.deinit();
        self.allocator.free(self.slots);
        self.allocator.free(self.slot_proposals);
        self.allocator.free(self.slot_accepted);
        self.allocator.free(self.slot_steps);
        self.allocator.free(self.slot_budget_exhausted);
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

    pub fn observePromptLineStripped(
        self: *SuffixRecyclePool,
        slot: usize,
        prompt_tokens: []const u32,
        filter: LinePrefixTokenFilter,
    ) usize {
        if (self.mode == .off or slot >= self.slots.len) return 0;
        return self.slots[slot].observeSliceLineStripped(prompt_tokens, filter);
    }

    /// Bounded cascade proposal hook with explicit host node-visit budget and
    /// cross-slot recycler isolation toggle (`allow_shared_recycler = false` limits
    /// slot `slot` strictly to its own isolated `SuffixAutomaton`).
    pub fn proposeCascadeWithBudget(
        self: *SuffixRecyclePool,
        slot: usize,
        ctx_tokens: []const u32,
        captured_verify_m: usize,
        requested_max_draft: usize,
        allow_tree: bool,
        allow_shared_recycler: bool,
        budget: *LookupBudget,
        out_tokens: []u32,
        out_tree: ?[]DraftNode,
    ) Proposal {
        if (self.mode == .off or slot >= self.slots.len or ctx_tokens.len == 0) return .{};
        const max_draft = clampDraftCap(captured_verify_m, requested_max_draft);
        if (max_draft == 0 or out_tokens.len == 0) return .{};
        const cap = @min(max_draft, out_tokens.len);

        if (budget.remaining() == 0) {
            budget.exhausted = true;
            self.suffix_budget_exhausted += 1;
            self.slot_budget_exhausted[slot] += 1;
            return .{ .budget_exhausted = true };
        }

        // 1. Suffix Automaton match (strictly isolated per slot).
        const sr = self.slots[slot].proposeBounded(ctx_tokens, out_tokens[0..cap], budget);
        if (sr.budget_exhausted) {
            self.suffix_budget_exhausted += 1;
            self.slot_budget_exhausted[slot] += 1;
            return .{ .budget_exhausted = true };
        }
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
            self.slot_proposals[slot] += sr.len;
            self.slot_steps[slot] += 1;
            return .{ .source = .suffix, .len = sr.len, .match_len = sr.match_len };
        }

        if (!allow_shared_recycler) return .{};

        // 2. Shared Token Recycling fallback (bounded by remaining host visit budget).
        if (budget.remaining() == 0) {
            budget.exhausted = true;
            self.suffix_budget_exhausted += 1;
            self.slot_budget_exhausted[slot] += 1;
            return .{ .budget_exhausted = true };
        }
        const seed = ctx_tokens[ctx_tokens.len - 1];
        if (allow_tree) {
            if (out_tree) |tree| {
                const tn = self.recycler.proposeTreeBounded(seed, cap, tree, budget);
                if (tn > 0) {
                    const out_n = @min(tn, out_tokens.len);
                    for (0..out_n) |i| out_tokens[i] = tree[i].token;
                    self.suffix_proposals += out_n;
                    self.suffix_steps += 1;
                    self.slot_proposals[slot] += out_n;
                    self.slot_steps[slot] += 1;
                    if (budget.exhausted) {
                        self.suffix_budget_exhausted += 1;
                        self.slot_budget_exhausted[slot] += 1;
                    }
                    return .{
                        .source = .recycle,
                        .len = out_n,
                        .match_len = 0,
                        .budget_exhausted = budget.exhausted,
                    };
                }
                if (budget.exhausted) {
                    self.suffix_budget_exhausted += 1;
                    self.slot_budget_exhausted[slot] += 1;
                    return .{ .budget_exhausted = true };
                }
            }
        }
        const rn = self.recycler.proposeChainBounded(seed, cap, out_tokens[0..cap], budget);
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
            self.slot_proposals[slot] += rn;
            self.slot_steps[slot] += 1;
            if (budget.exhausted) {
                self.suffix_budget_exhausted += 1;
                self.slot_budget_exhausted[slot] += 1;
            }
            return .{
                .source = .recycle,
                .len = rn,
                .match_len = 0,
                .budget_exhausted = budget.exhausted,
            };
        }
        if (budget.exhausted) {
            self.suffix_budget_exhausted += 1;
            self.slot_budget_exhausted[slot] += 1;
            return .{ .budget_exhausted = true };
        }

        // 3. No hit — fall through to MTP / DFlash2 / DSpark / SoloSpec.
        return .{};
    }

    /// Cascade proposal hook placed strictly ahead of MTP / DFlash2 / DSpark / SoloSpec.
    ///
    /// Strictly clamps proposal length to `clampDraftCap(captured_verify_m, requested_max_draft)`
    /// and bounds host lookup work to `self.slots[slot].cfg.max_node_visits`.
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
        if (self.mode == .off or slot >= self.slots.len) return .{};
        var budget = LookupBudget{ .max_visits = self.slots[slot].cfg.max_node_visits };
        return self.proposeCascadeWithBudget(
            slot,
            ctx_tokens,
            captured_verify_m,
            requested_max_draft,
            allow_tree,
            true,
            &budget,
            out_tokens,
            out_tree,
        );
    }

    /// Zero-alloc concurrent batch proposal across `c=4..16+` active slots with a
    /// strict total host node-visit budget and fair per-slot slicing so no single
    /// slot can starve peers or stall AQL kick.
    pub fn proposeCascadeBatch(
        self: *SuffixRecyclePool,
        active_slots: []const usize,
        ctx_batch: []const []const u32,
        captured_verify_m: usize,
        requested_max_draft: usize,
        allow_tree: bool,
        allow_shared_recycler: bool,
        batch_visit_budget: usize,
        out_tokens_batch: [][]u32,
        out_trees_batch: ?[][]DraftNode,
        out_proposals: []Proposal,
    ) BatchProposalStats {
        const n = @min(active_slots.len, @min(ctx_batch.len, @min(out_tokens_batch.len, out_proposals.len)));
        var stats = BatchProposalStats{
            .active_slots = n,
            .visit_budget = batch_visit_budget,
        };
        if (self.mode == .off or n == 0) {
            for (out_proposals[0..n]) |*p| p.* = .{};
            return stats;
        }

        var total_remaining = batch_visit_budget;
        const start_off = self.batch_rr_cursor % n;
        for (0..n) |step| {
            const idx = (start_off + step) % n;
            const slot = active_slots[idx];
            const tree_opt: ?[]DraftNode = if (out_trees_batch) |tb|
                (if (idx < tb.len) tb[idx] else null)
            else
                null;
            if (slot >= self.slots.len) {
                out_proposals[idx] = .{};
                continue;
            }
            const slots_left = n - step;
            if (total_remaining == 0) {
                self.suffix_budget_exhausted += 1;
                self.slot_budget_exhausted[slot] += 1;
                out_proposals[idx] = .{ .budget_exhausted = true };
                stats.budget_exhausted_slots += 1;
                continue;
            }
            const fair_cap = @max(@as(usize, 1), total_remaining / slots_left);
            const slot_cap = @min(self.slots[slot].cfg.max_node_visits, @min(total_remaining, fair_cap));
            var slot_budget = LookupBudget{ .max_visits = slot_cap };
            const prop = self.proposeCascadeWithBudget(
                slot,
                ctx_batch[idx],
                captured_verify_m,
                requested_max_draft,
                allow_tree,
                allow_shared_recycler,
                &slot_budget,
                out_tokens_batch[idx],
                tree_opt,
            );
            total_remaining -|= slot_budget.visits_used;
            stats.visits_used += slot_budget.visits_used;
            out_proposals[idx] = prop;
            switch (prop.source) {
                .suffix => stats.suffix_hits += 1,
                .recycle => stats.recycle_hits += 1,
                .none => {},
            }
            if (prop.budget_exhausted) stats.budget_exhausted_slots += 1;
        }
        if (batch_visit_budget > 0) {
            const advance = batch_visit_budget % n;
            self.batch_rr_cursor = (start_off + if (advance > 0) advance else 1) % n;
        }
        return stats;
    }

    /// Record target verify result, update Token Recycling edges on rejection
    /// (when `record_shared_recycler` is true), and append accepted tokens +
    /// fix/bonus token into the slot's isolated Suffix Automaton.
    pub fn observeVerifyWithOptions(
        self: *SuffixRecyclePool,
        slot: usize,
        prev_tok: u32,
        drafted: []const u32,
        n_accepted: usize,
        fix_or_bonus_tok: u32,
        from_suffix_cascade: bool,
        record_shared_recycler: bool,
    ) void {
        if (self.mode == .off or slot >= self.slots.len) return;
        const acc = @min(n_accepted, drafted.len);
        if (from_suffix_cascade) {
            self.suffix_accepted += acc;
            self.slot_accepted[slot] += acc;
        }
        var sam = &self.slots[slot];
        for (drafted[0..acc]) |tok| {
            sam.observe(tok);
        }
        sam.observe(fix_or_bonus_tok);

        if (record_shared_recycler) {
            // Learn rejected-token correction edge `last_valid -> target_token`.
            const edge_prev = if (acc == 0) prev_tok else drafted[acc - 1];
            if (acc < drafted.len or from_suffix_cascade) {
                self.recycler.record(edge_prev, fix_or_bonus_tok);
            }
        }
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
        self.observeVerifyWithOptions(slot, prev_tok, drafted, n_accepted, fix_or_bonus_tok, from_suffix_cascade, true);
    }

    pub fn slotMetrics(self: *const SuffixRecyclePool, slot: usize) SuffixMetrics {
        if (slot >= self.slots.len) return .{};
        const props = self.slot_proposals[slot];
        const acc = self.slot_accepted[slot];
        const rate: f64 = if (props > 0)
            @as(f64, @floatFromInt(acc)) / @as(f64, @floatFromInt(props))
        else
            0.0;
        return .{
            .suffix_proposals = props,
            .suffix_accepted = acc,
            .suffix_steps = self.slot_steps[slot],
            .suffix_budget_exhausted = self.slot_budget_exhausted[slot],
            .suffix_hit_rate = rate,
        };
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
            .suffix_budget_exhausted = self.suffix_budget_exhausted,
            .suffix_hit_rate = rate,
        };
    }
};

/// Tokenizer-agnostic predicate set for stripping editor/tool line-number prefixes
/// (e.g. `12: `, `   42 | `, `123\t`) when indexing prompts for lossless copy drafting.
pub const LinePrefixTokenFilter = struct {
    ctx: ?*const anyopaque = null,
    is_newline: *const fn (ctx: ?*const anyopaque, tok: u32) bool,
    is_digit: *const fn (ctx: ?*const anyopaque, tok: u32) bool,
    is_sep: *const fn (ctx: ?*const anyopaque, tok: u32) bool,
    is_space: *const fn (ctx: ?*const anyopaque, tok: u32) bool,
    is_indent: *const fn (ctx: ?*const anyopaque, tok: u32) bool,
    /// When `true` and `parse_digit != null`, strips line-number prefixes only
    /// if the slice contains at least 2 consecutive lines incrementing by `+1`
    /// (matching `stripLineNumberPrefixesAlloc(..., force = false)` semantics so
    /// `case 1:`, JSON keys, and isolated numbered prose stay intact).
    require_monotonic: bool = false,
    parse_digit: ?*const fn (ctx: ?*const anyopaque, tok: u32) ?u8 = null,
};

pub const LinePrefixTokenSpan = struct {
    len: usize,
    number: ?u64,
};

/// Matches a leading editor/tool line-number prefix (`12: `, `   42 | `, `123\t`)
/// at `toks[start..]`. Returns `null` when no valid prefix starts at `start`.
pub fn matchLinePrefixTokenSpan(
    toks: []const u32,
    start: usize,
    filter: LinePrefixTokenFilter,
) ?LinePrefixTokenSpan {
    var j = start;
    while (j < toks.len and filter.is_indent(filter.ctx, toks[j])) : (j += 1) {}
    var digits_seen: usize = 0;
    var num: u64 = 0;
    var num_valid = filter.parse_digit != null;
    while (j < toks.len and digits_seen < 7 and filter.is_digit(filter.ctx, toks[j])) : (j += 1) {
        if (num_valid) {
            if (filter.parse_digit.?(filter.ctx, toks[j])) |d| {
                num = num * 10 + @as(u64, d);
            } else {
                num_valid = false;
            }
        }
        digits_seen += 1;
    }
    if (digits_seen == 0 or j >= toks.len or !filter.is_sep(filter.ctx, toks[j])) return null;
    j += 1;
    if (j < toks.len and filter.is_space(filter.ctx, toks[j])) j += 1;
    return .{
        .len = j - start,
        .number = if (num_valid) num else null,
    };
}

/// Returns `true` when `toks` contains at least 2 consecutive lines whose
/// parsed line-number prefixes increment by `+1`. Zero allocations.
pub fn hasMonotonicLineNumberTokens(toks: []const u32, filter: LinePrefixTokenFilter) bool {
    if (filter.parse_digit == null) return false;
    var prev_num: ?u64 = null;
    var at_bol = true;
    var i: usize = 0;
    while (i < toks.len) {
        if (at_bol) {
            if (matchLinePrefixTokenSpan(toks, i, filter)) |sp| {
                if (sp.number) |n| {
                    if (prev_num) |pn| {
                        if (n == pn +| 1) return true;
                    }
                    prev_num = n;
                } else {
                    prev_num = null;
                }
                i += sp.len;
                at_bol = false;
                continue;
            }
            prev_num = null;
            at_bol = false;
        }
        if (filter.is_newline(filter.ctx, toks[i])) {
            at_bol = true;
        }
        i += 1;
    }
    return false;
}

const LinePrefixSpan = struct {
    prefix_end: usize,
    number: u64,
};

fn matchLineNumberPrefix(line: []const u8) ?LinePrefixSpan {
    var i: usize = 0;
    while (i < line.len and (line[i] == ' ' or line[i] == '\t')) : (i += 1) {}
    const d_start = i;
    var num: u64 = 0;
    while (i < line.len and std.ascii.isDigit(line[i]) and (i - d_start) < 7) : (i += 1) {
        num = num * 10 + @as(u64, line[i] - '0');
    }
    if (i == d_start or i >= line.len) return null;
    if (line[i] == ':' or line[i] == '|') {
        i += 1;
        if (i < line.len and line[i] == ' ') i += 1;
        return .{ .prefix_end = i, .number = num };
    }
    if (line[i] == '\t') {
        return .{ .prefix_end = i + 1, .number = num };
    }
    if (line[i] == ' ') {
        var j = i;
        while (j < line.len and line[j] == ' ') : (j += 1) {}
        if (j < line.len and line[j] == '|') {
            j += 1;
            if (j < line.len and line[j] == ' ') j += 1;
            return .{ .prefix_end = j, .number = num };
        }
    }
    return null;
}

/// Strip editor/tool line-number prefixes (`12: `, `   42 | `, `123\t`) from raw text
/// before copy-draft indexing. When `force == false`, strips only when at least 2
/// consecutive numbered lines increment by +1 (preserving `case 1:`, JSON keys, and
/// isolated numbered prose).
pub fn stripLineNumberPrefixesAlloc(
    allocator: std.mem.Allocator,
    text: []const u8,
    force: bool,
) ![]u8 {
    if (text.len == 0) return try allocator.dupe(u8, "");

    var should_strip = force;
    if (!should_strip) {
        var prev_num: ?u64 = null;
        var it = std.mem.splitScalar(u8, text, '\n');
        while (it.next()) |raw_line| {
            const line = if (raw_line.len > 0 and raw_line[raw_line.len - 1] == '\r')
                raw_line[0 .. raw_line.len - 1]
            else
                raw_line;
            if (matchLineNumberPrefix(line)) |sp| {
                if (prev_num) |pn| {
                    if (sp.number == pn +| 1) {
                        should_strip = true;
                        break;
                    }
                }
                prev_num = sp.number;
            } else {
                prev_num = null;
            }
        }
    }
    if (!should_strip) return try allocator.dupe(u8, text);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, text.len);
    var first = true;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |raw_line| {
        if (!first) try out.append(allocator, '\n');
        first = false;
        const has_cr = raw_line.len > 0 and raw_line[raw_line.len - 1] == '\r';
        const line = if (has_cr) raw_line[0 .. raw_line.len - 1] else raw_line;
        if (matchLineNumberPrefix(line)) |sp| {
            try out.appendSlice(allocator, line[sp.prefix_end..]);
        } else {
            try out.appendSlice(allocator, line);
        }
        if (has_cr) try out.append(allocator, '\r');
    }
    return try out.toOwnedSlice(allocator);
}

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

test "suffix_recycle concurrent c=4..16 repetitive code/tool-loop patterns and slot isolation" {
    const allocator = std.testing.allocator;
    const max_slots: usize = 16;
    var pool = try SuffixRecyclePool.init(
        allocator,
        .on,
        max_slots,
        .{ .max_seq_tokens = 512, .edge_cap = 4096, .max_node_visits = 256, .max_edge_probes = 64 },
        512,
    );
    defer pool.deinit();

    // Give each slot a distinct repetitive tool-loop / JSON-call signature.
    var prompts: [max_slots][16]u32 = undefined;
    var ctxs: [max_slots][]const u32 = undefined;
    var out_bufs: [max_slots][8]u32 = undefined;
    var out_slices: [max_slots][]u32 = undefined;
    var active: [max_slots]usize = undefined;
    var props: [max_slots]Proposal = undefined;

    for (0..max_slots) |s| {
        const base: u32 = @intCast(10_000 + s * 100);
        prompts[s] = .{
            base + 0, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 7,
            base + 0, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 7,
        };
        pool.observePrompt(s, &prompts[s]);
        active[s] = s;
        out_slices[s] = &out_bufs[s];
        ctxs[s] = prompts[s][8..12]; // cue [base+0..base+3] -> expect [base+4..base+7]
    }

    // Exercise concurrency tiers c=4, c=8, c=12, c=16.
    for ([_]usize{ 4, 8, 12, 16 }) |conc| {
        const stats = pool.proposeCascadeBatch(
            active[0..conc],
            ctxs[0..conc],
            5,
            8,
            false,
            false, // strict isolation: no shared recycler fallback
            conc * 128,
            out_slices[0..conc],
            null,
            props[0..conc],
        );
        try std.testing.expectEqual(conc, stats.active_slots);
        try std.testing.expectEqual(conc, stats.suffix_hits);
        try std.testing.expectEqual(@as(usize, 0), stats.recycle_hits);
        try std.testing.expectEqual(@as(usize, 0), stats.budget_exhausted_slots);
        try std.testing.expect(stats.visits_used <= stats.visit_budget);
        for (0..conc) |s| {
            const base: u32 = @intCast(10_000 + s * 100);
            try std.testing.expectEqual(ProposalSource.suffix, props[s].source);
            try std.testing.expectEqual(@as(usize, 4), props[s].len);
            try std.testing.expectEqualSlices(u32, &.{ base + 4, base + 5, base + 6, base + 7 }, out_bufs[s][0..4]);
        }
    }

    // Cross-slot isolation: querying slot 0 with slot 1's cue must NOT leak slot 1's suffix.
    var iso_out: [8]u32 = undefined;
    var iso_budget = LookupBudget{ .max_visits = 256 };
    const iso_prop = pool.proposeCascadeWithBudget(0, ctxs[1], 5, 8, false, false, &iso_budget, &iso_out, null);
    try std.testing.expectEqual(ProposalSource.none, iso_prop.source);
    try std.testing.expectEqual(@as(usize, 0), iso_prop.len);

    // Per-slot telemetry stays isolated across verify updates.
    pool.observeVerifyWithOptions(2, 10_203, out_bufs[2][0..4], 3, 10_299, true, false);
    try std.testing.expectEqual(@as(u64, 3), pool.slotMetrics(2).suffix_accepted);
    try std.testing.expectEqual(@as(u64, 0), pool.slotMetrics(0).suffix_accepted);
    // record_shared_recycler = false must NOT populate the shared recycler.
    try std.testing.expect(pool.recycler.findRow(out_bufs[2][2]) == null);
}

test "suffix_recycle strict lookup budget exhaustion early-exit prevents AQL stall" {
    const allocator = std.testing.allocator;
    var pool = try SuffixRecyclePool.init(
        allocator,
        .on,
        8,
        .{ .max_seq_tokens = 256, .edge_cap = 2048, .max_node_visits = 16, .max_edge_probes = 8 },
        256,
    );
    defer pool.deinit();

    var pat: [32]u32 = undefined;
    for (&pat, 0..) |*t, i| t.* = @intCast(500 + i);
    for (0..8) |s| pool.observePrompt(s, &pat);

    // Direct SAM budget exhaustion exits immediately with budget_exhausted = true.
    var out: [8]u32 = undefined;
    var tiny = LookupBudget{ .max_visits = 2 };
    const sr = pool.slots[0].proposeBounded(pat[0..16], &out, &tiny);
    try std.testing.expect(sr.budget_exhausted);
    try std.testing.expectEqual(@as(usize, 0), sr.len);
    try std.testing.expectEqual(@as(usize, 2), tiny.visits_used);

    // Batch budget smaller than active slot count caps total visits and flags exhausted slots.
    var active: [8]usize = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var ctxs: [8][]const u32 = @splat(pat[0..16]);
    var out_bufs: [8][8]u32 = undefined;
    var out_slices: [8][]u32 = undefined;
    var props: [8]Proposal = undefined;
    for (0..8) |i| out_slices[i] = &out_bufs[i];

    const stats = pool.proposeCascadeBatch(&active, &ctxs, 9, 8, false, true, 5, &out_slices, null, &props);
    try std.testing.expect(stats.visits_used <= 5);
    try std.testing.expect(stats.budget_exhausted_slots >= 3);
    try std.testing.expectEqual(@as(usize, 0), stats.suffix_hits);
    for (props) |p| {
        try std.testing.expectEqual(ProposalSource.none, p.source);
        try std.testing.expect(p.budget_exhausted);
    }

    // TokenRecycler bounded tree/chain early-exit on zero/tiny budget.
    pool.recycler.record(7, 8);
    pool.recycler.record(8, 9);
    pool.recycler.record(9, 10);
    var zero_b = LookupBudget{ .max_visits = 0 };
    var tree: [8]DraftNode = undefined;
    try std.testing.expectEqual(@as(usize, 0), pool.recycler.proposeTreeBounded(7, 8, &tree, &zero_b));
    try std.testing.expect(zero_b.exhausted);
    var one_b = LookupBudget{ .max_visits = 1 };
    var chain: [8]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 1), pool.recycler.proposeChainBounded(7, 8, &chain, &one_b));
    try std.testing.expectEqual(@as(u32, 8), chain[0]);
    try std.testing.expectEqual(@as(usize, 1), one_b.visits_used);

    // Partial tree and chain recycle proposals that exhaust budget must increment
    // both global metrics() and per-slot slotMetrics() exhaustion counters.
    const short_ctx = [_]u32{ 900, 7 }; // len < min_match_len (3) -> skips SAM with 0 visits
    const g_before_tree = pool.metrics().suffix_budget_exhausted;
    const s_before_tree = pool.slotMetrics(3).suffix_budget_exhausted;
    var tree_b = LookupBudget{ .max_visits = 2 };
    const p_tree = pool.proposeCascadeWithBudget(3, &short_ctx, 9, 8, true, true, &tree_b, &out, &tree);
    try std.testing.expectEqual(ProposalSource.recycle, p_tree.source);
    try std.testing.expectEqual(@as(usize, 2), p_tree.len);
    try std.testing.expect(p_tree.budget_exhausted);
    try std.testing.expectEqual(g_before_tree + 1, pool.metrics().suffix_budget_exhausted);
    try std.testing.expectEqual(s_before_tree + 1, pool.slotMetrics(3).suffix_budget_exhausted);

    var chain_b = LookupBudget{ .max_visits = 2 };
    const p_chain = pool.proposeCascadeWithBudget(3, &short_ctx, 9, 8, false, true, &chain_b, &out, null);
    try std.testing.expectEqual(ProposalSource.recycle, p_chain.source);
    try std.testing.expectEqual(@as(usize, 2), p_chain.len);
    try std.testing.expect(p_chain.budget_exhausted);
    try std.testing.expectEqual(g_before_tree + 2, pool.metrics().suffix_budget_exhausted);
    try std.testing.expectEqual(s_before_tree + 2, pool.slotMetrics(3).suffix_budget_exhausted);
}

test "suffix_recycle rejects undersized edge_cap and stays safe on Blumer worst-case inputs" {
    const allocator = std.testing.allocator;

    // Configurations where edge_cap < 4 * max_seq_tokens can fill the transition table -> reject.
    try std.testing.expectError(
        error.InvalidConfig,
        SuffixAutomaton.init(allocator, .{ .max_seq_tokens = 128, .edge_cap = 32 }),
    );
    try std.testing.expectError(
        error.InvalidConfig,
        SuffixAutomaton.init(allocator, .{ .max_seq_tokens = 128, .edge_cap = 256 }),
    );

    // Minimum valid boundary (8 tokens, 32 edges = 4x) ingests diverse tokens safely.
    var min_sam = try SuffixAutomaton.init(allocator, .{ .max_seq_tokens = 8, .edge_cap = 32 });
    defer min_sam.deinit();
    for (0..64) |i| {
        min_sam.observe(@intCast(i));
        try std.testing.expect(min_sam.edge_count < min_sam.edges.len);
    }

    // Exact 4x boundary (128 tokens, 512 edges) survives diverse stream and a^k b spike.
    var sam = try SuffixAutomaton.init(allocator, .{ .max_seq_tokens = 128, .edge_cap = 512 });
    defer sam.deinit();
    for (0..512) |i| {
        sam.observe(@intCast(10_000 + i));
        try std.testing.expect(sam.edge_count < sam.edges.len);
    }
    sam.reset();
    for (0..126) |_| sam.observe(1);
    sam.observe(2);
    sam.observe(3);
    try std.testing.expect(sam.edge_count < sam.edges.len);
}

test "suffix_recycle rotates leftover batch lookup budget across slots to prevent starvation" {
    const allocator = std.testing.allocator;
    var pool = try SuffixRecyclePool.init(
        allocator,
        .on,
        4,
        .{ .max_seq_tokens = 128, .edge_cap = 512, .max_node_visits = 16, .max_edge_probes = 8 },
        128,
    );
    defer pool.deinit();

    // Seed recycler so 1-visit lookup produces a single recycle hit (len=1).
    pool.recycler.record(42, 99);
    const short_ctx = [_]u32{ 900, 42 }; // len < min_match_len (3) -> skips SAM with 0 visits
    const active = [_]usize{ 0, 1, 2, 3 };
    const ctxs = [_][]const u32{ &short_ctx, &short_ctx, &short_ctx, &short_ctx };
    var out_bufs: [4][4]u32 = undefined;
    var out_slices: [4][]u32 = undefined;
    for (0..4) |i| out_slices[i] = &out_bufs[i];
    var props: [4]Proposal = undefined;

    // Call 1 with budget=2 < active=4 (max_draft=1) serves slots 0,1 cleanly and exhausts slots 2,3.
    const s1 = pool.proposeCascadeBatch(&active, &ctxs, 2, 1, false, true, 2, &out_slices, null, &props);
    try std.testing.expectEqual(@as(usize, 2), s1.visits_used);
    try std.testing.expectEqual(@as(usize, 2), s1.recycle_hits);
    try std.testing.expectEqual(ProposalSource.recycle, props[0].source);
    try std.testing.expect(!props[0].budget_exhausted);
    try std.testing.expectEqual(ProposalSource.recycle, props[1].source);
    try std.testing.expect(!props[1].budget_exhausted);
    try std.testing.expect(props[2].budget_exhausted and props[2].source == .none);
    try std.testing.expect(props[3].budget_exhausted and props[3].source == .none);

    // Call 2 with the same stable slot order rotates to serve slots 2,3 cleanly (no starvation).
    const s2 = pool.proposeCascadeBatch(&active, &ctxs, 2, 1, false, true, 2, &out_slices, null, &props);
    try std.testing.expectEqual(@as(usize, 2), s2.visits_used);
    try std.testing.expectEqual(@as(usize, 2), s2.recycle_hits);
    try std.testing.expect(props[0].budget_exhausted and props[0].source == .none);
    try std.testing.expect(props[1].budget_exhausted and props[1].source == .none);
    try std.testing.expectEqual(ProposalSource.recycle, props[2].source);
    try std.testing.expect(!props[2].budget_exhausted);
    try std.testing.expectEqual(ProposalSource.recycle, props[3].source);
    try std.testing.expect(!props[3].budget_exhausted);

    for (0..4) |s| {
        try std.testing.expectEqual(@as(u64, 1), pool.slotMetrics(s).suffix_steps);
        try std.testing.expectEqual(@as(u64, 1), pool.slotMetrics(s).suffix_budget_exhausted);
    }
}

test "suffix_recycle stripLineNumberPrefixesAlloc strips monotonic editor prefixes safely" {
    const a = std.testing.allocator;

    const numbered =
        "  12: fn add(a: i32, b: i32) i32 {\n" ++
        "  13:     return a + b;\n" ++
        "  14: }\n";
    const stripped = try stripLineNumberPrefixesAlloc(a, numbered, false);
    defer a.free(stripped);
    try std.testing.expectEqualStrings(
        "fn add(a: i32, b: i32) i32 {\n" ++
            "    return a + b;\n" ++
            "}\n",
        stripped,
    );

    const pipe_crlf = " 100 | const x = 1;\r\n 101 | const y = 2;\r\n";
    const stripped_pipe = try stripLineNumberPrefixesAlloc(a, pipe_crlf, false);
    defer a.free(stripped_pipe);
    try std.testing.expectEqualStrings("const x = 1;\r\nconst y = 2;\r\n", stripped_pipe);

    const non_mono = "1: first\n5: second\n";
    const kept = try stripLineNumberPrefixesAlloc(a, non_mono, false);
    defer a.free(kept);
    try std.testing.expectEqualStrings(non_mono, kept);

    const forced = try stripLineNumberPrefixesAlloc(a, "7\treturn ok;", true);
    defer a.free(forced);
    try std.testing.expectEqualStrings("return ok;", forced);

    // Token-level stripping keeps copy-draft matches alive across shifted line numbers.
    const filter: LinePrefixTokenFilter = .{
        .is_newline = struct {
            fn f(_: ?*const anyopaque, t: u32) bool {
                return t == 999;
            }
        }.f,
        .is_digit = struct {
            fn f(_: ?*const anyopaque, t: u32) bool {
                return t >= 100 and t <= 109;
            }
        }.f,
        .is_sep = struct {
            fn f(_: ?*const anyopaque, t: u32) bool {
                return t == 998;
            }
        }.f,
        .is_space = struct {
            fn f(_: ?*const anyopaque, t: u32) bool {
                return t == 997;
            }
        }.f,
        .is_indent = struct {
            fn f(_: ?*const anyopaque, t: u32) bool {
                return t == 996;
            }
        }.f,
    };
    var sam = try SuffixAutomaton.init(a, .{
        .max_seq_tokens = 256,
        .edge_cap = 1024,
        .min_match_len = 3,
    });
    defer sam.deinit();
    const prompt = [_]u32{
        996, 101, 102, 998, 997, 10, 20, 999,
        996, 101, 103, 998, 997, 30, 40, 50,
        999,
    };
    const n_stripped = sam.observeSliceLineStripped(&prompt, filter);
    try std.testing.expectEqual(@as(usize, 10), n_stripped);
    var draft: [4]u32 = undefined;
    const prop = sam.propose(&.{ 10, 20, 999 }, &draft);
    try std.testing.expectEqual(@as(usize, 3), prop.match_len);
    try std.testing.expectEqualSlices(u32, &.{ 30, 40, 50, 999 }, draft[0..prop.len]);

    // Monotonic guard preserves non-monotonic numbered prose/JSON keys while
    // stripping consecutive +1 editor prefixes.
    var mono_filter = filter;
    mono_filter.require_monotonic = true;
    mono_filter.parse_digit = struct {
        fn f(_: ?*const anyopaque, t: u32) ?u8 {
            return if (t >= 100 and t <= 109) @intCast(t - 100) else null;
        }
    }.f;
    try std.testing.expect(hasMonotonicLineNumberTokens(&prompt, mono_filter));
    const non_mono_toks = [_]u32{
        101, 998, 997, 10, 999,
        105, 998, 997, 20, 999,
    };
    try std.testing.expect(!hasMonotonicLineNumberTokens(&non_mono_toks, mono_filter));
    sam.reset();
    try std.testing.expectEqual(@as(usize, 0), sam.observeSliceLineStripped(&non_mono_toks, mono_filter));
    sam.reset();
    try std.testing.expectEqual(@as(usize, 10), sam.observeSliceLineStripped(&prompt, mono_filter));
}
