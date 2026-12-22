//! Spotlight sidecar head (`spotlight_head.safetensors`) for LFM3-Omni-2B / LFM3-1.7B.
//!
//! Operates over the 6 global full-attention layers (`[2, 6, 10, 14, 18, 22]`) x 16 query heads
//! (`total_heads = 96`). Computes:
//!   - Learned per-(global layer, head) softmax temperatures `head_temps` (`inv_temp = 1 / temp`)
//!   - Per-(global layer, head) linear weights `head_weights`
//!   - Optional compact 2-layer SiLU MLP over pooled `[mean, max, sum, log1p(100*sum)]` item features
//!   - Temperature-calibrated probabilities in `[0.0, 1.0]` via `sigmoid(logit_scale * lin + logit_bias + mlp(x))`
const std = @import("std");
const util = @import("util");
const st = @import("../../loader/safetensors.zig");
const spotlight_types = @import("../spotlight_types.zig");
const cfgm = @import("config.zig");

const C = cfgm.Lfm3Config;

pub const DEFAULT_N_GLOBAL: usize = C.num_full_attn_layers; // 6
pub const DEFAULT_N_HEADS: usize = C.n_q; // 16
pub const TOTAL_HEADS: usize = DEFAULT_N_GLOBAL * DEFAULT_N_HEADS; // 96

pub const SpotlightHead = struct {
    allocator: std.mem.Allocator,
    n_global_layers: u32 = DEFAULT_N_GLOBAL,
    n_q_heads: u32 = DEFAULT_N_HEADS,
    /// `[n_global_layers * n_q_heads]`
    head_weights: []f32,
    /// `[n_global_layers * n_q_heads]` (1.0 / tau)
    head_inv_temps: []f32,
    has_nonunit_temps: bool = false,
    logit_scale: f32 = 1.0,
    logit_bias: f32 = 0.0,
    /// Optional 2-layer MLP (`in_dim` is 1*H, 2*H, or 4*H where H = n_global_layers * n_q_heads).
    mlp_in_dim: usize = 0,
    mlp_hidden: usize = 0,
    mlp_w1: []f32 = &.{}, // [mlp_hidden, mlp_in_dim]
    mlp_b1: []f32 = &.{}, // [mlp_hidden]
    mlp_w2: []f32 = &.{}, // [mlp_hidden]
    mlp_b2: f32 = 0.0,

    pub fn deinit(self: *SpotlightHead) void {
        self.allocator.free(self.head_weights);
        self.allocator.free(self.head_inv_temps);
        if (self.mlp_w1.len > 0) self.allocator.free(self.mlp_w1);
        if (self.mlp_b1.len > 0) self.allocator.free(self.mlp_b1);
        if (self.mlp_w2.len > 0) self.allocator.free(self.mlp_w2);
        self.* = undefined;
    }

    pub fn loadFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !SpotlightHead {
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024 * 1024));
        defer allocator.free(raw);
        return try loadFromSlice(allocator, raw);
    }

    pub fn loadFromSlice(allocator: std.mem.Allocator, data: []const u8) !SpotlightHead {
        var sf = try st.SafetensorsFile.fromSlice(allocator, data);
        defer sf.deinit();
        return try loadFromSafetensors(allocator, &sf);
    }

    fn readTensorAsF32(allocator: std.mem.Allocator, sf: *const st.SafetensorsFile, tm: *const st.TensorMeta) ![]f32 {
        const n = tm.numel();
        const raw = sf.tensorBytes(tm);
        if (raw.len != n * tm.dtype.byteSize()) return error.InvalidSpotlightHead;
        const out = try allocator.alloc(f32, n);
        errdefer allocator.free(out);
        switch (tm.dtype) {
            .f32 => {
                for (0..n) |i| {
                    const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                    out[i] = @bitCast(bits);
                }
            },
            .f16 => {
                for (0..n) |i| {
                    const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    out[i] = @floatCast(@as(f16, @bitCast(bits)));
                }
            },
            .bf16 => {
                for (0..n) |i| {
                    const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    out[i] = util.common.bf16BitsToF32(bits);
                }
            },
            else => return error.UnsupportedDType,
        }
        return out;
    }

    pub fn loadFromSafetensors(allocator: std.mem.Allocator, sf: *const st.SafetensorsFile) !SpotlightHead {
        const hw_meta = sf.getTensor("head_weights") orelse return error.InvalidSpotlightHead;
        if (hw_meta.ndim != 2) return error.InvalidSpotlightHead;
        const hw_shape = hw_meta.shapeSlice();
        if (hw_shape[0] != DEFAULT_N_GLOBAL or hw_shape[1] != DEFAULT_N_HEADS) {
            return error.InvalidSpotlightHeadShape;
        }
        const n_total: usize = DEFAULT_N_GLOBAL * DEFAULT_N_HEADS;
        const head_weights = try readTensorAsF32(allocator, sf, hw_meta);
        errdefer allocator.free(head_weights);

        const head_inv_temps = try allocator.alloc(f32, n_total);
        errdefer allocator.free(head_inv_temps);
        var has_nonunit_temps = false;
        if (sf.getTensor("head_temps")) |ht_meta| {
            if (ht_meta.ndim != 2 or ht_meta.shapeSlice()[0] != DEFAULT_N_GLOBAL or ht_meta.shapeSlice()[1] != DEFAULT_N_HEADS) {
                return error.InvalidSpotlightHeadShape;
            }
            const temps = try readTensorAsF32(allocator, sf, ht_meta);
            defer allocator.free(temps);
            for (temps, 0..) |t, i| {
                const safe_t = if (std.math.isFinite(t) and t > 1.0e-4) t else 1.0;
                const inv_t = 1.0 / safe_t;
                head_inv_temps[i] = inv_t;
                if (@abs(inv_t - 1.0) > 1.0e-5) has_nonunit_temps = true;
            }
        } else {
            @memset(head_inv_temps, 1.0);
        }

        var logit_scale: f32 = 1.0;
        if (sf.getTensor("logit_scale")) |ls_meta| {
            if (ls_meta.numel() != 1) return error.InvalidSpotlightHeadShape;
            const v = try readTensorAsF32(allocator, sf, ls_meta);
            defer allocator.free(v);
            logit_scale = v[0];
        }

        var logit_bias: f32 = 0.0;
        if (sf.getTensor("logit_bias")) |lb_meta| {
            if (lb_meta.numel() != 1) return error.InvalidSpotlightHeadShape;
            const v = try readTensorAsF32(allocator, sf, lb_meta);
            defer allocator.free(v);
            logit_bias = v[0];
        }

        var mlp_in_dim: usize = 0;
        var mlp_hidden: usize = 0;
        var mlp_w1: []f32 = &.{};
        var mlp_b1: []f32 = &.{};
        var mlp_w2: []f32 = &.{};
        var mlp_b2: f32 = 0.0;
        errdefer {
            if (mlp_w1.len > 0) allocator.free(mlp_w1);
            if (mlp_b1.len > 0) allocator.free(mlp_b1);
            if (mlp_w2.len > 0) allocator.free(mlp_w2);
        }

        if (sf.getTensor("mlp_w1")) |w1_meta| {
            if (w1_meta.ndim != 2) return error.InvalidSpotlightHeadShape;
            const s1 = w1_meta.shapeSlice();
            mlp_hidden = s1[0];
            mlp_in_dim = s1[1];
            if (mlp_hidden == 0 or (mlp_in_dim != n_total and mlp_in_dim != 2 * n_total and mlp_in_dim != 4 * n_total)) {
                return error.InvalidSpotlightHeadShape;
            }
            const b1_meta = sf.getTensor("mlp_b1") orelse return error.InvalidSpotlightHead;
            const w2_meta = sf.getTensor("mlp_w2") orelse return error.InvalidSpotlightHead;
            const b2_meta = sf.getTensor("mlp_b2") orelse return error.InvalidSpotlightHead;

            if (b1_meta.numel() != mlp_hidden or w2_meta.numel() != mlp_hidden or b2_meta.numel() != 1) {
                return error.InvalidSpotlightHeadShape;
            }
            if (w2_meta.ndim == 2 and (w2_meta.shapeSlice()[0] != 1 or w2_meta.shapeSlice()[1] != mlp_hidden)) {
                return error.InvalidSpotlightHeadShape;
            }
            mlp_w1 = try readTensorAsF32(allocator, sf, w1_meta);
            mlp_b1 = try readTensorAsF32(allocator, sf, b1_meta);
            mlp_w2 = try readTensorAsF32(allocator, sf, w2_meta);
            const b2v = try readTensorAsF32(allocator, sf, b2_meta);
            defer allocator.free(b2v);
            mlp_b2 = b2v[0];
        }

        return .{
            .allocator = allocator,
            .n_global_layers = DEFAULT_N_GLOBAL,
            .n_q_heads = DEFAULT_N_HEADS,
            .head_weights = head_weights,
            .head_inv_temps = head_inv_temps,
            .has_nonunit_temps = has_nonunit_temps,
            .logit_scale = logit_scale,
            .logit_bias = logit_bias,
            .mlp_in_dim = mlp_in_dim,
            .mlp_hidden = mlp_hidden,
            .mlp_w1 = mlp_w1,
            .mlp_b1 = mlp_b1,
            .mlp_w2 = mlp_w2,
            .mlp_b2 = mlp_b2,
        };
    }

    pub fn layerInvTemps(self: *const SpotlightHead, global_layer_idx: usize) []const f32 {
        const off = global_layer_idx * self.n_q_heads;
        return self.head_inv_temps[off .. off + self.n_q_heads];
    }

    /// Computes weighted per-token scores (`out_token_scores`, len `ctx_len`) and, when
    /// `num_lines > 0` and `line_entries.len == ctx_len`, calibrated per-line probabilities
    /// in `[0.0, 1.0]` (`out_line_scores`, len `num_lines`).
    pub fn scoreTokensAndLines(
        self: *const SpotlightHead,
        allocator: std.mem.Allocator,
        per_head_scores: []const f32, // [TOTAL_HEADS * ctx_len]
        ctx_len: usize,
        num_lines: usize,
        line_entries: []const spotlight_types.SpotlightTokenLineEntry,
        line_weights: []const spotlight_types.SpotlightTokenLineWeight,
    ) !struct { token_scores: []f32, line_scores: []f32 } {
        const n_heads: usize = @as(usize, self.n_global_layers) * self.n_q_heads;
        if (per_head_scores.len != n_heads * ctx_len) return error.InvalidSpotlightHead;

        const token_scores = try allocator.alloc(f32, ctx_len);
        errdefer allocator.free(token_scores);
        @memset(token_scores, 0.0);

        var abs_w_sum: f32 = 0.0;
        for (self.head_weights) |w| abs_w_sum += @abs(w);
        const inv_norm: f32 = if (abs_w_sum > 1.0e-8) (1.0 / abs_w_sum) else (1.0 / @as(f32, @floatFromInt(n_heads)));

        for (0..n_heads) |hi| {
            const w = self.head_weights[hi] * inv_norm;
            if (w == 0.0) continue;
            const row = per_head_scores[hi * ctx_len ..][0..ctx_len];
            for (0..ctx_len) |ti| {
                token_scores[ti] += row[ti] * w;
            }
        }

        if (num_lines == 0 or line_entries.len != ctx_len) {
            return .{ .token_scores = token_scores, .line_scores = &.{} };
        }

        const line_scores = try allocator.alloc(f32, num_lines);
        errdefer allocator.free(line_scores);

        // Pool per-(line, head) stats across context tokens in one pass.
        const line_sum = try allocator.alloc(f32, num_lines * n_heads);
        defer allocator.free(line_sum);
        @memset(line_sum, 0.0);

        const line_max = try allocator.alloc(f32, num_lines * n_heads);
        defer allocator.free(line_max);
        @memset(line_max, 0.0);

        const line_w = try allocator.alloc(f32, num_lines);
        defer allocator.free(line_w);
        @memset(line_w, 0.0);

        for (line_entries, 0..) |entry, ti| {
            const wslice = line_weights[entry.offset .. entry.offset + entry.len];
            for (wslice) |tw| {
                const li: usize = tw.line_idx;
                if (li >= num_lines) continue;
                line_w[li] += tw.weight;
                const dst_base = li * n_heads;
                for (0..n_heads) |hi| {
                    const s = per_head_scores[hi * ctx_len + ti];
                    if (!std.math.isFinite(s)) continue;
                    line_sum[dst_base + hi] += s * tw.weight;
                    if (s > line_max[dst_base + hi]) line_max[dst_base + hi] = s;
                }
            }
        }

        const use_mlp = (self.mlp_hidden > 0 and self.mlp_in_dim > 0);
        const feat_buf: []f32 = if (use_mlp) try allocator.alloc(f32, self.mlp_in_dim) else &.{};
        defer if (use_mlp) allocator.free(feat_buf);

        for (0..num_lines) |li| {
            const base = li * n_heads;
            const w_tot = line_w[li];
            const inv_wt: f32 = if (w_tot > 1.0e-6) (1.0 / w_tot) else 0.0;

            var lin: f32 = 0.0;
            for (0..n_heads) |hi| {
                lin += self.head_weights[hi] * line_sum[base + hi];
            }
            var logit: f32 = self.logit_scale * lin + self.logit_bias;

            if (use_mlp) {
                if (self.mlp_in_dim == n_heads) {
                    for (0..n_heads) |hi| feat_buf[hi] = line_sum[base + hi];
                } else if (self.mlp_in_dim == 2 * n_heads) {
                    for (0..n_heads) |hi| {
                        feat_buf[hi] = line_sum[base + hi] * inv_wt;
                        feat_buf[n_heads + hi] = line_max[base + hi];
                    }
                } else {
                    for (0..n_heads) |hi| {
                        const s = line_sum[base + hi];
                        feat_buf[hi] = s * inv_wt;
                        feat_buf[n_heads + hi] = line_max[base + hi];
                        feat_buf[2 * n_heads + hi] = s;
                        feat_buf[3 * n_heads + hi] = @log(1.0 + 100.0 * @max(@as(f32, 0.0), s));
                    }
                }

                var mlp_out: f32 = self.mlp_b2;
                for (0..self.mlp_hidden) |hid| {
                    const row = self.mlp_w1[hid * self.mlp_in_dim ..][0..self.mlp_in_dim];
                    var acc: f32 = self.mlp_b1[hid];
                    for (0..self.mlp_in_dim) |fi| {
                        acc += row[fi] * feat_buf[fi];
                    }
                    // SiLU: x * sigmoid(x)
                    const sig_x = sigmoidF32(acc);
                    mlp_out += self.mlp_w2[hid] * (acc * sig_x);
                }
                logit += mlp_out;
            }

            line_scores[li] = sigmoidF32(logit);
        }

        return .{ .token_scores = token_scores, .line_scores = line_scores };
    }

    /// Calibrates linear-only (`mlp_hidden == 0`) weighted GPU token scores into `[0.0, 1.0]`
    /// per-line probabilities cleanly without allocating per-head `[96, ctx_len]` scratch.
    pub fn calibrateWeightedLines(
        self: *const SpotlightHead,
        allocator: std.mem.Allocator,
        weighted_token_scores: []const f32,
        num_lines: usize,
        line_entries: []const spotlight_types.SpotlightTokenLineEntry,
        line_weights: []const spotlight_types.SpotlightTokenLineWeight,
    ) ![]f32 {
        if (self.mlp_hidden > 0) return error.InvalidSpotlightRequest;
        if (num_lines == 0 or line_entries.len != weighted_token_scores.len) {
            return error.InvalidSpotlightRequest;
        }
        const line_sum = try allocator.alloc(f32, num_lines);
        defer allocator.free(line_sum);
        @memset(line_sum, 0.0);

        for (line_entries, 0..) |entry, ti| {
            const s = weighted_token_scores[ti];
            if (!std.math.isFinite(s)) continue;
            const wslice = line_weights[entry.offset .. entry.offset + entry.len];
            for (wslice) |tw| {
                if (tw.line_idx < num_lines) {
                    line_sum[tw.line_idx] += s * tw.weight;
                }
            }
        }

        const line_scores = try allocator.alloc(f32, num_lines);
        for (0..num_lines) |li| {
            line_scores[li] = sigmoidF32(self.logit_scale * line_sum[li] + self.logit_bias);
        }
        return line_scores;
    }

    pub fn validateContextLimit(
        self: *const SpotlightHead,
        ctx_len: usize,
        num_lines: usize,
    ) !void {
        if (ctx_len > spotlight_types.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS and (self.mlp_hidden > 0 or num_lines == 0)) {
            return error.InvalidSpotlightRequest;
        }
    }
};

fn sigmoidF32(x: f32) f32 {
    if (x >= 40.0) return 1.0;
    if (x <= -40.0) return 0.0;
    return 1.0 / (1.0 + @exp(-x));
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn appendTestSafetensors(
    allocator: std.mem.Allocator,
    entries: []const struct { name: []const u8, shape: []const usize, vals: []const f32 },
) ![]u8 {
    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(allocator);
    try hdr.append(allocator, '{');

    var offset: usize = 0;
    for (entries, 0..) |e, i| {
        if (i > 0) try hdr.append(allocator, ',');
        const nbytes = e.vals.len * 4;
        var sbuf = std.ArrayList(u8).empty;
        defer sbuf.deinit(allocator);
        try sbuf.append(allocator, '[');
        for (e.shape, 0..) |d, di| {
            if (di > 0) try sbuf.append(allocator, ',');
            try sbuf.print(allocator, "{d}", .{d});
        }
        try sbuf.append(allocator, ']');
        try hdr.print(allocator, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":{s},\"data_offsets\":[{d},{d}]}}", .{
            e.name,
            sbuf.items,
            offset,
            offset + nbytes,
        });
        offset += nbytes;
    }
    try hdr.append(allocator, '}');

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var len_b: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_b, hdr.items.len, .little);
    try out.appendSlice(allocator, &len_b);
    try out.appendSlice(allocator, hdr.items);
    for (entries) |e| {
        for (e.vals) |v| {
            var vb: [4]u8 = undefined;
            std.mem.writeInt(u32, &vb, @bitCast(v), .little);
            try out.appendSlice(allocator, &vb);
        }
    }
    return try out.toOwnedSlice(allocator);
}

test "SpotlightHead loads safetensors with temps + 2-layer MLP and outputs calibrated probabilities" {
    const a = std.testing.allocator;
    const n_heads = TOTAL_HEADS; // 96
    const mlp_in = 4 * n_heads; // 384
    const mlp_hid = 2;

    var hw: [n_heads]f32 = @splat(0.0);
    hw[0] = 6.0;
    hw[95] = 2.0;

    var ht: [n_heads]f32 = @splat(1.0);
    ht[0] = 0.5; // inv_temp = 2.0

    var w1: [mlp_hid * mlp_in]f32 = @splat(0.0);
    w1[0 * mlp_in + (n_heads + 0)] = 4.0; // reacts to max[0]
    const b1 = [_]f32{ 0.0, -1.0 };
    const w2 = [_]f32{ 2.0, 0.0 };
    const b2 = [_]f32{0.0};
    const lscale = [_]f32{1.0};
    const lbias = [_]f32{-2.5};

    const st_bytes = try appendTestSafetensors(a, &.{
        .{ .name = "head_weights", .shape = &.{ DEFAULT_N_GLOBAL, DEFAULT_N_HEADS }, .vals = &hw },
        .{ .name = "head_temps", .shape = &.{ DEFAULT_N_GLOBAL, DEFAULT_N_HEADS }, .vals = &ht },
        .{ .name = "logit_scale", .shape = &.{1}, .vals = &lscale },
        .{ .name = "logit_bias", .shape = &.{1}, .vals = &lbias },
        .{ .name = "mlp_w1", .shape = &.{ mlp_hid, mlp_in }, .vals = &w1 },
        .{ .name = "mlp_b1", .shape = &.{mlp_hid}, .vals = &b1 },
        .{ .name = "mlp_w2", .shape = &.{ 1, mlp_hid }, .vals = &w2 },
        .{ .name = "mlp_b2", .shape = &.{1}, .vals = &b2 },
    });
    defer a.free(st_bytes);

    var sh = try SpotlightHead.loadFromSlice(a, st_bytes);
    defer sh.deinit();

    try std.testing.expect(sh.has_nonunit_temps);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), sh.layerInvTemps(0)[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sh.layerInvTemps(5)[15], 1e-6);
    try std.testing.expectEqual(mlp_in, sh.mlp_in_dim);
    try std.testing.expectEqual(mlp_hid, sh.mlp_hidden);

    // 2 lines, 2 tokens (token 0 -> line 0, token 1 -> line 1)
    const ctx_len: usize = 2;
    var per_head: [n_heads * ctx_len]f32 = @splat(0.0);
    per_head[0 * ctx_len + 0] = 0.02; // irrelevant line
    per_head[0 * ctx_len + 1] = 0.80; // relevant line

    const entries = [_]spotlight_types.SpotlightTokenLineEntry{
        .{ .offset = 0, .len = 1 },
        .{ .offset = 1, .len = 1 },
    };
    const weights = [_]spotlight_types.SpotlightTokenLineWeight{
        .{ .line_idx = 0, .weight = 1.0 },
        .{ .line_idx = 1, .weight = 1.0 },
    };

    const res = try sh.scoreTokensAndLines(a, &per_head, ctx_len, 2, &entries, &weights);
    defer a.free(res.token_scores);
    defer a.free(res.line_scores);

    try std.testing.expectEqual(@as(usize, 2), res.line_scores.len);
    try std.testing.expect(res.line_scores[0] >= 0.0 and res.line_scores[0] <= 1.0);
    try std.testing.expect(res.line_scores[1] >= 0.0 and res.line_scores[1] <= 1.0);
    try std.testing.expect(res.line_scores[0] < 0.15);
    try std.testing.expect(res.line_scores[1] > 0.90);
    try std.testing.expect(res.token_scores[1] > res.token_scores[0]);

    // MLP sidecar must explicitly reject >16K contexts instead of silently degrading.
    try std.testing.expectError(
        error.InvalidSpotlightRequest,
        sh.validateContextLimit(spotlight_types.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS + 1, 2),
    );
    try sh.validateContextLimit(spotlight_types.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS, 2);

    // Linear-only sidecar calibrates >16K weighted token scores without silent fallback.
    var lin_only = sh;
    lin_only.mlp_hidden = 0;
    try lin_only.validateContextLimit(spotlight_types.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS + 1, 2);
    const w_toks = [_]f32{ 0.1, 3.0 };
    const lin_probs = try lin_only.calibrateWeightedLines(a, &w_toks, 2, &entries, &weights);
    defer a.free(lin_probs);
    try std.testing.expect(lin_probs[0] < 0.20 and lin_probs[1] > 0.60);
}
