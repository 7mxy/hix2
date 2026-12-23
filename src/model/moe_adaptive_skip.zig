//! Calibration-free `ACE`/`ASET` adaptive expert skipping + `Fate` cross-layer gate lookahead.
//!
//! Design:
//!   - Default mode is `.off` (`--moe-adaptive-skip off`) — bit-identical
//!     pass-through with zero changes to routed IDs or weights.
//!   - In `.auto` mode, per-token Shannon entropy `H_norm = H(p) / ln(valid_k)` scales the active
//!     nucleus threshold monotonically from `min_top_p` (peaked/confident routing -> skips more) to
//!     `base_top_p` (uniform/uncertain routing -> keeps more).
//!   - Skipped slots are masked strictly via `abi.HIX2_MOE_SKIP_EID` (`0xFFFFFFFFu`) so existing
//!     captured AQL/Metal graphs skip them in-kernel with ZERO eager fallback.
//!   - `token_alpha` norm rescaling preserves active-expert weight mass (`sum(kept) -> target`).
//!   - Hot path is strictly zero-allocation (`k <= MAX_STATIC_TOPK`).
//!   - `FateLookaheadPredictor` tracks recent cross-layer routed expert history in a caller-sized
//!     ring buffer for asynchronous `L+1` prefetch hints (decoupled from `expert_pager.zig`).

const std = @import("std");
const abi = @import("abi");

pub const SKIP_EID: u32 = abi.HIX2_MOE_SKIP_EID;
pub const MAX_STATIC_TOPK: usize = 32;

pub const Hix2MoeAdaptiveSkipArgs = extern struct {
    eids_va: u64,
    wts_va: u64,
    skip_mask_va: u64,
    m_tokens: u32,
    top_k: u32,
    min_active: u32,
    mode: u32,
    base_top_p: f32,
    min_top_p: f32,
    entropy_gamma: f32,
    pad: u32,
};

comptime {
    if (@sizeOf(Hix2MoeAdaptiveSkipArgs) != 56) @compileError("Hix2MoeAdaptiveSkipArgs size mismatch");
}

pub fn buildKernelArgs(
    cfg: AdaptiveSkipConfig,
    eids_va: u64,
    wts_va: u64,
    skip_mask_va: u64,
    m_tokens: u32,
    top_k: u32,
) Hix2MoeAdaptiveSkipArgs {
    const mode_u32: u32 = switch (cfg.mode) {
        .off => 0,
        .auto => switch (cfg.renorm_target) {
            .original_sum => 1,
            .unit_sum => 2,
        },
    };
    return .{
        .eids_va = eids_va,
        .wts_va = wts_va,
        .skip_mask_va = skip_mask_va,
        .m_tokens = m_tokens,
        .top_k = top_k,
        .min_active = @max(@as(u32, 1), cfg.min_active),
        .mode = mode_u32,
        .base_top_p = cfg.base_top_p,
        .min_top_p = cfg.min_top_p,
        .entropy_gamma = cfg.entropy_gamma,
        .pad = 0,
    };
}

pub const MoeAdaptiveSkipMode = enum(u8) {
    off = 0,
    auto = 1,

    pub fn label(self: MoeAdaptiveSkipMode) []const u8 {
        return switch (self) {
            .off => "off",
            .auto => "auto",
        };
    }
};

pub fn parseMode(raw: []const u8) ?MoeAdaptiveSkipMode {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(t, "off") or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false")) {
        return .off;
    }
    if (std.ascii.eqlIgnoreCase(t, "auto") or std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true")) {
        return .auto;
    }
    return null;
}

pub const RenormTarget = enum {
    original_sum,
    unit_sum,
};

pub const AdaptiveSkipConfig = struct {
    mode: MoeAdaptiveSkipMode = .off,
    min_active: u32 = 1,
    base_top_p: f32 = 0.90,
    min_top_p: f32 = 0.65,
    entropy_gamma: f32 = 1.0,
    renorm_target: RenormTarget = .original_sum,
};

pub const AdaptiveSkipResult = struct {
    skip_mask: u32 = 0,
    kept_count: u32 = 0,
    skipped_count: u32 = 0,
    entropy_norm: f32 = 0.0,
    eff_top_p: f32 = 1.0,
    token_alpha: f32 = 1.0,
};

fn sanitizeWeight(w: f32) f32 {
    if (!std.math.isFinite(w) or w <= 0.0) return 0.0;
    return w;
}

/// Apply calibration-free entropy-weighted top-p (`ACE`/`ASET`) expert skipping to one token's
/// routed `(eids, wts)` row, writing `SKIP_EID` + `0.0` into skipped slots and applying
/// `token_alpha` norm rescaling to kept weights. Strictly zero-allocation for `k <= 32`.
pub fn applyAdaptiveSkipToken(
    cfg: AdaptiveSkipConfig,
    in_eids: []const u32,
    in_wts: []const f32,
    out_eids: []u32,
    out_wts: []f32,
) !AdaptiveSkipResult {
    const k = in_eids.len;
    if (in_wts.len != k or out_eids.len < k or out_wts.len < k) return error.LengthMismatch;
    if (k > MAX_STATIC_TOPK) return error.TopKExceedsStaticCap;
    if (k == 0) return .{};

    if (cfg.mode == .off) {
        @memcpy(out_eids[0..k], in_eids);
        @memcpy(out_wts[0..k], in_wts);
        var kept: u32 = 0;
        var skip_mask: u32 = 0;
        for (in_eids, 0..) |eid, i| {
            if (eid == SKIP_EID) {
                skip_mask |= (@as(u32, 1) << @intCast(i));
            } else {
                kept += 1;
            }
        }
        return .{
            .skip_mask = skip_mask,
            .kept_count = kept,
            .skipped_count = @as(u32, @intCast(k)) - kept,
            .entropy_norm = 0.0,
            .eff_top_p = 1.0,
            .token_alpha = 1.0,
        };
    }

    var w_clean: [MAX_STATIC_TOPK]f32 = @splat(0.0);
    var p: [MAX_STATIC_TOPK]f32 = @splat(0.0);
    var order: [MAX_STATIC_TOPK]u8 = undefined;
    var valid_eid_cnt: u32 = 0;
    var valid_pos_cnt: u32 = 0;
    var orig_sum: f64 = 0.0;

    for (0..k) |i| {
        order[i] = @intCast(i);
        if (in_eids[i] == SKIP_EID) continue;
        valid_eid_cnt += 1;
        const wc = sanitizeWeight(in_wts[i]);
        w_clean[i] = wc;
        if (wc > 0.0) {
            valid_pos_cnt += 1;
            orig_sum += @as(f64, wc);
        }
    }

    // All slots already masked as SKIP_EID -> keep output fully masked.
    if (valid_eid_cnt == 0) {
        @memset(out_eids[0..k], SKIP_EID);
        @memset(out_wts[0..k], 0.0);
        const all_mask: u32 = if (k == 32) std.math.maxInt(u32) else (@as(u32, 1) << @intCast(k)) - 1;
        return .{
            .skip_mask = all_mask,
            .kept_count = 0,
            .skipped_count = @intCast(k),
            .entropy_norm = 0.0,
            .eff_top_p = 0.0,
            .token_alpha = 1.0,
        };
    }

    const min_active: usize = @min(@as(usize, valid_eid_cnt), @max(@as(usize, 1), @as(usize, cfg.min_active)));

    // Sort indices by descending sanitized weight, deterministic tie-break on (eid asc, slot asc).
    var si: usize = 1;
    while (si < k) : (si += 1) {
        const key = order[si];
        const key_valid = (in_eids[key] != SKIP_EID);
        const kw = w_clean[key];
        const ke = in_eids[key];
        var sj: usize = si;
        while (sj > 0) {
            const prev = order[sj - 1];
            const prev_valid = (in_eids[prev] != SKIP_EID);
            const pw = w_clean[prev];
            const pe = in_eids[prev];
            const key_beats =
                (key_valid and !prev_valid) or
                (key_valid == prev_valid and (kw > pw or
                    (kw == pw and (ke < pe or (ke == pe and key < prev)))));
            if (!key_beats) break;
            order[sj] = prev;
            sj -= 1;
        }
        order[sj] = key;
    }

    // Degenerate zero/NaN weights: deterministically keep `min_active` lowest valid experts.
    if (orig_sum <= 0.0 or valid_pos_cnt == 0) {
        var skip_mask: u32 = 0;
        var kept: u32 = 0;
        for (0..k) |i| {
            out_eids[i] = SKIP_EID;
            out_wts[i] = 0.0;
            skip_mask |= (@as(u32, 1) << @intCast(i));
        }
        for (0..min_active) |r| {
            const slot = order[r];
            out_eids[slot] = in_eids[slot];
            out_wts[slot] = if (cfg.renorm_target == .unit_sum)
                1.0 / @as(f32, @floatFromInt(min_active))
            else
                0.0;
            skip_mask &= ~(@as(u32, 1) << @intCast(slot));
            kept += 1;
        }
        return .{
            .skip_mask = skip_mask,
            .kept_count = kept,
            .skipped_count = @as(u32, @intCast(k)) - kept,
            .entropy_norm = 0.0,
            .eff_top_p = 0.0,
            .token_alpha = 1.0,
        };
    }

    var h: f64 = 0.0;
    for (0..k) |i| {
        if (w_clean[i] > 0.0) {
            const pi = @as(f64, w_clean[i]) / orig_sum;
            p[i] = @floatCast(pi);
            h -= pi * @log(pi);
        }
    }
    const h_norm_f64: f64 = if (valid_pos_cnt <= 1)
        0.0
    else
        @max(0.0, @min(1.0, h / @log(@as(f64, @floatFromInt(valid_pos_cnt)))));
    const h_norm: f32 = @floatCast(h_norm_f64);

    const p_lo: f32 = @max(0.0, @min(1.0, @min(cfg.min_top_p, cfg.base_top_p)));
    const p_hi: f32 = @max(p_lo, @min(1.0, @max(cfg.min_top_p, cfg.base_top_p)));
    const gamma: f32 = if (std.math.isFinite(cfg.entropy_gamma) and cfg.entropy_gamma > 0.0) cfg.entropy_gamma else 1.0;
    const h_shaped: f32 = if (h_norm <= 0.0) 0.0 else if (gamma == 1.0) h_norm else std.math.pow(f32, h_norm, gamma);
    const eff_top_p: f32 = @max(0.0, @min(1.0, p_lo + (p_hi - p_lo) * h_shaped));

    var skip_mask: u32 = 0;
    for (0..k) |i| {
        out_eids[i] = SKIP_EID;
        out_wts[i] = 0.0;
        skip_mask |= (@as(u32, 1) << @intCast(i));
    }

    var cum_p: f64 = 0.0;
    var kept_sum: f64 = 0.0;
    var kept_cnt: u32 = 0;
    for (0..k) |r| {
        const slot = order[r];
        if (in_eids[slot] == SKIP_EID) continue;
        const must_keep = (r < min_active);
        const within_nucleus = (w_clean[slot] > 0.0) and (cum_p < @as(f64, eff_top_p));
        if (!must_keep and !within_nucleus) continue;

        out_eids[slot] = in_eids[slot];
        out_wts[slot] = w_clean[slot];
        skip_mask &= ~(@as(u32, 1) << @intCast(slot));
        kept_cnt += 1;
        kept_sum += @as(f64, w_clean[slot]);
        cum_p += @as(f64, p[slot]);
    }

    const target_sum: f64 = switch (cfg.renorm_target) {
        .original_sum => orig_sum,
        .unit_sum => 1.0,
    };
    const token_alpha: f32 = if (kept_sum > 0.0) @floatCast(target_sum / kept_sum) else 1.0;
    if (kept_sum > 0.0) {
        for (0..k) |i| {
            if (out_eids[i] != SKIP_EID) {
                out_wts[i] *= token_alpha;
            }
        }
    }

    return .{
        .skip_mask = skip_mask,
        .kept_count = kept_cnt,
        .skipped_count = @as(u32, @intCast(k)) - kept_cnt,
        .entropy_norm = h_norm,
        .eff_top_p = eff_top_p,
        .token_alpha = token_alpha,
    };
}

/// Shallow-favoring VRAM residency weights derived dynamically from `out_weights.len` (`num_layers`).
/// Earlier layers receive slightly higher weight (`1 + bias_strength` at layer 0 tapering to `1.0`
/// at the final layer), matching higher routing entropy and prefetch miss sensitivity in shallow layers.
pub fn computeShallowBiasLayerWeights(out_weights: []f32, bias_strength: f32) void {
    const n = out_weights.len;
    if (n == 0) return;
    if (n == 1) {
        out_weights[0] = 1.0;
        return;
    }
    const b: f32 = if (std.math.isFinite(bias_strength) and bias_strength > 0.0) bias_strength else 0.0;
    const denom: f32 = @floatFromInt(n - 1);
    for (0..n) |l| {
        const frac = 1.0 - (@as(f32, @floatFromInt(l)) / denom);
        out_weights[l] = 1.0 + b * frac;
    }
}

/// `Fate` cross-layer `L+1` gate lookahead predictor using a fixed-capacity per-layer ring buffer.
/// Fully decoupled from `expert_pager.zig` so callers feed predicted expert IDs into any async
/// prefetch backend without cross-PR coupling.
pub const FateLookaheadPredictor = struct {
    allocator: std.mem.Allocator,
    num_layers: usize,
    max_top_k: usize,
    ring_depth: usize,
    /// Flat `[num_layers][ring_depth][max_top_k]` history of active expert IDs (`SKIP_EID` = empty).
    ring_eids: []u32,
    /// Flat `[num_layers]` write cursors counting total recorded steps per layer.
    layer_writes: []u64,
    /// Scratch candidate counter buffer sized to `ring_depth * max_top_k` (zero-alloc predict).
    cand_ids: []u32,
    cand_scores: []u32,

    pub fn init(
        allocator: std.mem.Allocator,
        num_layers: usize,
        max_top_k: usize,
        ring_depth: usize,
    ) !FateLookaheadPredictor {
        if (num_layers == 0 or max_top_k == 0 or ring_depth == 0) return error.InvalidArgs;
        const per_layer = std.math.mul(usize, max_top_k, ring_depth) catch return error.Overflow;
        const total = std.math.mul(usize, num_layers, per_layer) catch return error.Overflow;

        const ring_eids = try allocator.alloc(u32, total);
        errdefer allocator.free(ring_eids);
        @memset(ring_eids, SKIP_EID);

        const layer_writes = try allocator.alloc(u64, num_layers);
        errdefer allocator.free(layer_writes);
        @memset(layer_writes, 0);

        const cand_ids = try allocator.alloc(u32, per_layer);
        errdefer allocator.free(cand_ids);
        const cand_scores = try allocator.alloc(u32, per_layer);
        errdefer allocator.free(cand_scores);

        return .{
            .allocator = allocator,
            .num_layers = num_layers,
            .max_top_k = max_top_k,
            .ring_depth = ring_depth,
            .ring_eids = ring_eids,
            .layer_writes = layer_writes,
            .cand_ids = cand_ids,
            .cand_scores = cand_scores,
        };
    }

    pub fn deinit(self: *FateLookaheadPredictor) void {
        self.allocator.free(self.cand_scores);
        self.allocator.free(self.cand_ids);
        self.allocator.free(self.layer_writes);
        self.allocator.free(self.ring_eids);
        self.* = undefined;
    }

    pub fn reset(self: *FateLookaheadPredictor) void {
        @memset(self.ring_eids, SKIP_EID);
        @memset(self.layer_writes, 0);
    }

    pub fn recordLayerRoute(self: *FateLookaheadPredictor, layer_idx: usize, step: u64, active_eids: []const u32) !void {
        if (layer_idx >= self.num_layers) return error.OutOfBounds;
        const slot: usize = @intCast(step % @as(u64, self.ring_depth));
        const base = (layer_idx * self.ring_depth + slot) * self.max_top_k;
        var out_idx: usize = 0;
        for (active_eids) |eid| {
            if (eid == SKIP_EID) continue;
            if (out_idx >= self.max_top_k) break;
            self.ring_eids[base + out_idx] = eid;
            out_idx += 1;
        }
        if (out_idx < self.max_top_k) {
            @memset(self.ring_eids[base + out_idx .. base + self.max_top_k], SKIP_EID);
        }
        self.layer_writes[layer_idx] +|= 1;
    }

    /// Predict up to `out_candidates.len` unique expert IDs for layer `src_layer_idx + 1`.
    /// Weights recency + frequency deterministically (descending score, ascending `eid`).
    /// Returns `0` for the final layer or before any history is recorded.
    pub fn predictNextLayer(self: *FateLookaheadPredictor, src_layer_idx: usize, out_candidates: []u32) usize {
        if (out_candidates.len == 0 or src_layer_idx + 1 >= self.num_layers) return 0;
        const dst_layer = src_layer_idx + 1;
        if (self.layer_writes[dst_layer] == 0) return 0;

        var uniq_n: usize = 0;
        const layer_base = dst_layer * self.ring_depth * self.max_top_k;
        const writes = self.layer_writes[dst_layer];
        const valid_slots: usize = @intCast(@min(writes, @as(u64, self.ring_depth)));
        for (0..valid_slots) |s| {
            const slot_base = layer_base + s * self.max_top_k;
            for (0..self.max_top_k) |k| {
                const eid = self.ring_eids[slot_base + k];
                if (eid == SKIP_EID) break;
                var found: ?usize = null;
                for (0..uniq_n) |u| {
                    if (self.cand_ids[u] == eid) {
                        found = u;
                        break;
                    }
                }
                if (found) |u| {
                    self.cand_scores[u] +|= 1;
                } else {
                    self.cand_ids[uniq_n] = eid;
                    self.cand_scores[uniq_n] = 1;
                    uniq_n += 1;
                }
            }
        }

        // Deterministic insertion sort: score desc, eid asc.
        var i: usize = 1;
        while (i < uniq_n) : (i += 1) {
            const cid = self.cand_ids[i];
            const csc = self.cand_scores[i];
            var j: usize = i;
            while (j > 0) {
                const pid = self.cand_ids[j - 1];
                const psc = self.cand_scores[j - 1];
                if (psc > csc or (psc == csc and pid <= cid)) break;
                self.cand_ids[j] = pid;
                self.cand_scores[j] = psc;
                j -= 1;
            }
            self.cand_ids[j] = cid;
            self.cand_scores[j] = csc;
        }

        const take = @min(uniq_n, out_candidates.len);
        @memcpy(out_candidates[0..take], self.cand_ids[0..take]);
        return take;
    }

    pub fn computeRecall(predicted: []const u32, actual: []const u32) f32 {
        var total_valid: usize = 0;
        var hits: usize = 0;
        for (actual) |a| {
            if (a == SKIP_EID) continue;
            total_valid += 1;
            for (predicted) |p| {
                if (p == a) {
                    hits += 1;
                    break;
                }
            }
        }
        if (total_valid == 0) return 1.0;
        return @as(f32, @floatFromInt(hits)) / @as(f32, @floatFromInt(total_valid));
    }
};

// ---------------------------------------------------------------------------
// Host Unit Tests
// ---------------------------------------------------------------------------

test "moe_adaptive_skip: off mode is bit-identical and parseMode handles toggles" {
    try std.testing.expectEqual(@as(?MoeAdaptiveSkipMode, .off), parseMode("off"));
    try std.testing.expectEqual(@as(?MoeAdaptiveSkipMode, .off), parseMode("0"));
    try std.testing.expectEqual(@as(?MoeAdaptiveSkipMode, .off), parseMode("false"));
    try std.testing.expectEqual(@as(?MoeAdaptiveSkipMode, .auto), parseMode("auto"));
    try std.testing.expectEqual(@as(?MoeAdaptiveSkipMode, .auto), parseMode("1"));
    try std.testing.expectEqual(@as(?MoeAdaptiveSkipMode, .auto), parseMode("true"));
    try std.testing.expectEqual(@as(?MoeAdaptiveSkipMode, null), parseMode("invalid"));

    const in_eids = [_]u32{ 5, 2, 9, 1, 7, 3 };
    const in_wts = [_]f32{ 0.35, -0.05, 0.25, 0.15, 0.20, 0.10 };
    var out_eids: [6]u32 = undefined;
    var out_wts: [6]f32 = undefined;

    const res = try applyAdaptiveSkipToken(.{ .mode = .off }, &in_eids, &in_wts, &out_eids, &out_wts);
    try std.testing.expectEqual(@as(u32, 0), res.skip_mask);
    try std.testing.expectEqual(@as(u32, 6), res.kept_count);
    try std.testing.expectEqual(@as(f32, 1.0), res.token_alpha);
    try std.testing.expectEqualSlices(u32, &in_eids, &out_eids);
    for (in_wts, out_wts) |a, b| {
        try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    }
}

test "moe_adaptive_skip: entropy monotonicity and token_alpha norm preservation" {
    const cfg = AdaptiveSkipConfig{
        .mode = .auto,
        .min_active = 1,
        .base_top_p = 0.90,
        .min_top_p = 0.65,
        .renorm_target = .original_sum,
    };
    const eids = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const peaked = [_]f32{ 0.72, 0.10, 0.05, 0.04, 0.03, 0.02, 0.02, 0.02 };
    const uniform = [_]f32{ 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125 };

    var p_eids: [8]u32 = undefined;
    var p_wts: [8]f32 = undefined;
    var u_eids: [8]u32 = undefined;
    var u_wts: [8]f32 = undefined;

    const rp = try applyAdaptiveSkipToken(cfg, &eids, &peaked, &p_eids, &p_wts);
    const ru = try applyAdaptiveSkipToken(cfg, &eids, &uniform, &u_eids, &u_wts);

    try std.testing.expect(rp.entropy_norm < ru.entropy_norm);
    try std.testing.expect(rp.eff_top_p < ru.eff_top_p);
    try std.testing.expect(rp.skipped_count > ru.skipped_count);
    try std.testing.expectEqual(@as(u32, 2), rp.kept_count); // 0.72 < eff_top_p (~0.79), 0.72+0.10 >= eff_top_p
    try std.testing.expectEqual(@as(u32, 0), p_eids[0]);
    try std.testing.expectEqual(SKIP_EID, p_eids[7]);

    var p_sum: f32 = 0.0;
    for (p_wts) |w| p_sum += w;
    var u_sum: f32 = 0.0;
    for (u_wts) |w| u_sum += w;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), p_sum, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), u_sum, 1e-5);

    // unit_sum target scales arbitrary original mass (e.g. 2.5) back to 1.0.
    const big = [_]f32{ 1.5, 0.5, 0.3, 0.2 };
    var b_eids: [4]u32 = undefined;
    var b_wts: [4]f32 = undefined;
    const rb = try applyAdaptiveSkipToken(.{
        .mode = .auto,
        .min_active = 1,
        .base_top_p = 0.90,
        .min_top_p = 0.65,
        .renorm_target = .unit_sum,
    }, eids[0..4], &big, &b_eids, &b_wts);
    try std.testing.expect(rb.kept_count >= 1);
    var b_sum: f32 = 0.0;
    for (b_wts) |w| b_sum += w;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), b_sum, 1e-5);
}

test "moe_adaptive_skip: min-1 invariant, deterministic ties, and extreme/NaN logits" {
    const eids = [_]u32{ 40, 10, 30, 20 };
    var out_eids: [4]u32 = undefined;
    var out_wts: [4]f32 = undefined;

    // Zero top-p still retains min-1 active expert (lowest eid on ties).
    const all_eq = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    const r_eq = try applyAdaptiveSkipToken(.{
        .mode = .auto,
        .min_active = 1,
        .base_top_p = 0.0,
        .min_top_p = 0.0,
    }, &eids, &all_eq, &out_eids, &out_wts);
    try std.testing.expectEqual(@as(u32, 1), r_eq.kept_count);
    try std.testing.expectEqual(@as(u32, 10), out_eids[1]); // eid 10 wins tie deterministically
    try std.testing.expectEqual(SKIP_EID, out_eids[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), out_wts[1], 1e-5);

    // All-NaN / Inf / negative weights never produce NaN and retain min-1 valid expert.
    const bad = [_]f32{ std.math.nan(f32), std.math.inf(f32), -1.0, 0.0 };
    const r_bad = try applyAdaptiveSkipToken(.{ .mode = .auto, .min_active = 1 }, &eids, &bad, &out_eids, &out_wts);
    try std.testing.expectEqual(@as(u32, 1), r_bad.kept_count);
    try std.testing.expectEqual(@as(u32, 10), out_eids[1]);
    for (out_wts) |w| try std.testing.expect(std.math.isFinite(w));

    // All SKIP_EID input stays cleanly masked without error.
    const all_skip = [_]u32{ SKIP_EID, SKIP_EID, SKIP_EID, SKIP_EID };
    const r_skip = try applyAdaptiveSkipToken(.{ .mode = .auto, .min_active = 1 }, &all_skip, &all_eq, &out_eids, &out_wts);
    try std.testing.expectEqual(@as(u32, 0), r_skip.kept_count);
    try std.testing.expectEqual(@as(u32, 0b1111), r_skip.skip_mask);
}

test "FateLookaheadPredictor recall, ring wrap-around, reset, and shallow bias weights" {
    const allocator = std.testing.allocator;
    var pred = try FateLookaheadPredictor.init(allocator, 4, 4, 4);
    defer pred.deinit();

    // Before history, prediction is empty; last layer always returns 0.
    var cands: [4]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 0), pred.predictNextLayer(0, &cands));

    // Repeat a stable pattern across 14 steps (> 3 * ring_depth) to verify ring wrap-around.
    for (0..14) |step| {
        try pred.recordLayerRoute(0, step, &.{ 1, 2, 3, 4 });
        try pred.recordLayerRoute(1, step, &.{ 7, SKIP_EID, 3, 9 });
        try pred.recordLayerRoute(3, step, &.{ 11, 12 });
    }
    const n_pred = pred.predictNextLayer(0, &cands);
    try std.testing.expectEqual(@as(usize, 3), n_pred);
    // Ascending eid tie-break when all 3 have equal frequency across ring.
    try std.testing.expectEqualSlices(u32, &.{ 3, 7, 9 }, cands[0..n_pred]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), FateLookaheadPredictor.computeRecall(cands[0..n_pred], &.{ 7, SKIP_EID, 3, 9 }), 1e-5);
    try std.testing.expectEqual(@as(usize, 0), pred.predictNextLayer(3, &cands));

    pred.reset();
    try std.testing.expectEqual(@as(usize, 0), pred.predictNextLayer(0, &cands));

    var lw: [5]f32 = undefined;
    computeShallowBiasLayerWeights(&lw, 0.4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.4), lw[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), lw[4], 1e-5);
    for (0..4) |l| try std.testing.expect(lw[l] > lw[l + 1]);

    var lw1: [1]f32 = undefined;
    computeShallowBiasLayerWeights(&lw1, 0.5);
    try std.testing.expectEqual(@as(f32, 1.0), lw1[0]);

    const ka = buildKernelArgs(.{ .mode = .auto, .renorm_target = .original_sum }, 0x1000, 0x2000, 0, 4, 8);
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(Hix2MoeAdaptiveSkipArgs));
    try std.testing.expectEqual(@as(u32, 1), ka.mode);
    try std.testing.expectEqual(@as(u32, 4), ka.m_tokens);
    try std.testing.expectEqual(@as(u32, 8), ka.top_k);
    const ka_off = buildKernelArgs(.{ .mode = .off }, 0x1000, 0x2000, 0, 4, 8);
    try std.testing.expectEqual(@as(u32, 0), ka_off.mode);
}
