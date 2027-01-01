//! Persistent MoE expert-activation profile (`hix2-expert-profile/1`).
//!
//! Concrete checkpoint-scoped profile format validated for DeepSeek-V4.1 first.
//! Stores canonical checkpoint expert IDs (independent of `tp_world` / LPT
//! permutation) alongside strict checkpoint identity metadata so a wrong or
//! stale profile is rejected cleanly rather than misapplied.
//!
//! Loader accepts both:
//!   - `hix2-expert-profile/1` JSON (identity + counts + tokens + derived order)
//!   - legacy `[[u32, ...], ...]` per-layer heat-order JSON

const std = @import("std");

pub const FORMAT_TAG = "hix2-expert-profile/1";
pub const DEFAULT_SIDECAR_FILENAME = "hix2-expert-profile.json";
pub const MAX_PROFILE_BYTES: usize = 64 * 1024 * 1024;

/// Phase weights used when ranking resident MoE experts and dealing 2D-LPT EP ranks.
/// Decode-heavy weighting reflects measured DeepSeek-V4.1 FITQ2 residency sensitivity
/// (decode-only top-140 hit 84-97% vs unweighted combined 74-92% vs fitq_stats 53-69%);
/// raw unweighted `counts.{prefill,decode,draft}` remain preserved verbatim on disk.
pub const PhaseWeights = struct {
    prefill: u64 = 1,
    decode: u64 = 8,
    draft: u64 = 4,
};

pub const DEFAULT_PHASE_WEIGHTS: PhaseWeights = .{};

pub const HitRateEstimate = struct {
    before: f64,
    after: f64,
    decode_before: f64 = 0.0,
    decode_after: f64 = 0.0,
    decode_activations: u64 = 0,
    total_activations: u64,
};

/// Sanitizes a checkpoint fingerprint into a safe filename stem (alnum, `-`, `_`).
pub fn sanitizeFingerprint(allocator: std.mem.Allocator, fp: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    for (fp) |ch| {
        if (std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_') {
            try out.append(allocator, ch);
        }
        if (out.items.len >= 64) break;
    }
    if (out.items.len == 0) try out.appendSlice(allocator, "unknown");
    return try out.toOwnedSlice(allocator);
}

/// Probes whether `dir_path` is writable by creating and deleting a temporary probe file.
pub fn isDirWritable(io: std.Io, dir_path: []const u8) bool {
    const cwd = std.Io.Dir.cwd();
    var buf: [4096]u8 = undefined;
    const probe = std.fmt.bufPrint(&buf, "{s}/.hix2-expert-profile-probe-{d}", .{
        dir_path,
        @as(u64, @truncate(@as(u96, @bitCast(std.Io.Clock.real.now(io).nanoseconds)))),
    }) catch return false;
    var f = cwd.createFile(io, probe, .{ .truncate = true }) catch return false;
    f.close(io);
    cwd.deleteFile(io, probe) catch {};
    return true;
}

/// Resolves the default per-checkpoint sidecar path:
/// `<model_dir>/hix2-expert-profile.json` if `model_dir` is writable, else
/// `$XDG_CACHE_HOME/hix2/expert-profiles/<fingerprint>.json` (or `$HOME/.cache/...`).
pub fn resolveSidecarPathWithFallback(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    checkpoint_fingerprint: []const u8,
    xdg_cache_home: ?[]const u8,
    home_dir: ?[]const u8,
) ![]u8 {
    const trimmed_dir = std.mem.trimEnd(u8, model_dir, "/\\");
    if (trimmed_dir.len > 0 and isDirWritable(io, trimmed_dir)) {
        return try std.fmt.allocPrint(allocator, "{s}/{s}", .{ trimmed_dir, DEFAULT_SIDECAR_FILENAME });
    }
    const safe_fp = try sanitizeFingerprint(allocator, checkpoint_fingerprint);
    defer allocator.free(safe_fp);
    if (xdg_cache_home) |xdg| {
        const tx = std.mem.trimEnd(u8, xdg, "/\\");
        if (tx.len > 0) {
            return try std.fmt.allocPrint(allocator, "{s}/hix2/expert-profiles/{s}.json", .{ tx, safe_fp });
        }
    }
    if (home_dir) |home| {
        const th = std.mem.trimEnd(u8, home, "/\\");
        if (th.len > 0) {
            return try std.fmt.allocPrint(allocator, "{s}/.cache/hix2/expert-profiles/{s}.json", .{ th, safe_fp });
        }
    }
    return error.NoWritableExpertProfileDir;
}

/// Estimates fraction of activations hitting the top `resident_per_layer` slots per layer
/// under `order_opt` (or natural checkpoint order `0..resident_per_layer-1` when null).
pub fn estimateResidentHitRate(
    counts: []const u64,
    num_layers: usize,
    n_routed_experts: usize,
    resident_per_layer: usize,
    order_opt: ?[]const []const u32,
) struct { hit_rate: f64, total_activations: u64 } {
    const k = @min(resident_per_layer, n_routed_experts);
    var total: u64 = 0;
    var hits: u64 = 0;
    for (0..num_layers) |li| {
        const row = counts[li * n_routed_experts ..][0..n_routed_experts];
        for (row) |v| total +|= v;
        if (order_opt) |ord| {
            if (li < ord.len) {
                const limit = @min(k, ord[li].len);
                for (ord[li][0..limit]) |eid| {
                    if (eid < n_routed_experts) hits +|= row[eid];
                }
                continue;
            }
        }
        for (0..k) |ei| hits +|= row[ei];
    }
    const rate: f64 = if (total > 0) @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(total)) else 0.0;
    return .{ .hit_rate = rate, .total_activations = total };
}

pub fn estimateBeforeAfterHitRates(
    allocator: std.mem.Allocator,
    profile: *const ExpertProfile,
    baseline_order: ?[]const []const u32,
    resident_per_layer: usize,
) !HitRateEstimate {
    const combined = try profile.combinedCountsAlloc(allocator);
    defer allocator.free(combined);
    const before = estimateResidentHitRate(combined, profile.num_layers, profile.n_routed_experts, resident_per_layer, baseline_order);
    const after = estimateResidentHitRate(combined, profile.num_layers, profile.n_routed_experts, resident_per_layer, profile.order());
    const dec_before = estimateResidentHitRate(profile.decode_counts, profile.num_layers, profile.n_routed_experts, resident_per_layer, baseline_order);
    const dec_after = estimateResidentHitRate(profile.decode_counts, profile.num_layers, profile.n_routed_experts, resident_per_layer, profile.order());
    return .{
        .before = before.hit_rate,
        .after = after.hit_rate,
        .decode_before = dec_before.hit_rate,
        .decode_after = dec_after.hit_rate,
        .decode_activations = dec_after.total_activations,
        .total_activations = after.total_activations,
    };
}

pub const Phase = enum {
    prefill,
    decode,
    mixed,
    draft,
};

pub const TokenStats = struct {
    prefill: u64 = 0,
    decode: u64 = 0,
    mixed: u64 = 0,
    draft: u64 = 0,

    pub fn add(self: *TokenStats, other: TokenStats) void {
        self.prefill +|= other.prefill;
        self.decode +|= other.decode;
        self.mixed +|= other.mixed;
        self.draft +|= other.draft;
    }
};

pub const CheckpointIdentity = struct {
    model_id: []const u8,
    checkpoint_fingerprint: []const u8,
    arch: []const u8,
    quant_format: []const u8,
    num_layers: usize,
    n_routed_experts: usize,
};

/// Computes a deterministic checkpoint fingerprint from `fitq_manifest.json.sha256`
/// (preferred for FITQ2 checkpoints), falling back to a SHA-256 over `config.json`,
/// optional `model.safetensors.index.json` / `fitq_manifest.json`, and sorted weight
/// shard filenames + byte sizes (so distinct checkpoints sharing `config.json` diverge).
pub fn computeCheckpointFingerprint(allocator: std.mem.Allocator, io: std.Io, model_path: []const u8) ![]u8 {
    const cwd = std.Io.Dir.cwd();
    if (cwd.statFile(io, model_path, .{})) |st| {
        if (st.kind == .file) {
            var hasher = std.crypto.hash.sha2.Sha256.init(.{});
            hasher.update("file\x00");
            hasher.update(std.fs.path.basename(model_path));
            var sz_buf: [8]u8 = undefined;
            std.mem.writeInt(u64, &sz_buf, st.size, .little);
            hasher.update(&sz_buf);
            var f = try cwd.openFile(io, model_path, .{});
            defer f.close(io);
            var hdr_buf: [65536]u8 = undefined;
            const n = try f.readPositionalAll(io, &hdr_buf, 0);
            hasher.update(hdr_buf[0..n]);
            var digest: [32]u8 = undefined;
            hasher.final(&digest);
            const hex = std.fmt.bytesToHex(digest, .lower);
            return allocator.dupe(u8, &hex);
        }
    } else |_| {}
    const sha_path = try std.fmt.allocPrint(allocator, "{s}/fitq_manifest.json.sha256", .{model_path});
    defer allocator.free(sha_path);
    if (cwd.readFileAlloc(io, sha_path, allocator, .limited(4096))) |raw| {
        defer allocator.free(raw);
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len > 0) {
            const tok_end = std.mem.indexOfAny(u8, trimmed, " \t") orelse trimmed.len;
            return allocator.dupe(u8, trimmed[0..tok_end]);
        }
    } else |_| {}

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_path});
    defer allocator.free(cfg_path);
    const cfg_raw = try cwd.readFileAlloc(io, cfg_path, allocator, .limited(2 * 1024 * 1024));
    defer allocator.free(cfg_raw);
    hasher.update("config.json\x00");
    hasher.update(cfg_raw);

    inline for ([_][]const u8{ "model.safetensors.index.json", "fitq_manifest.json" }) |meta_name| {
        const mp = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_path, meta_name });
        defer allocator.free(mp);
        if (cwd.readFileAlloc(io, mp, allocator, .limited(16 * 1024 * 1024))) |raw| {
            defer allocator.free(raw);
            hasher.update("\x00");
            hasher.update(meta_name);
            hasher.update("\x00");
            hasher.update(raw);
        } else |_| {}
    }

    var dir = cwd.openDir(io, model_path, .{ .iterate = true }) catch null;
    if (dir) |*d| {
        defer d.close(io);
        const ShardInfo = struct { name: []u8, size: u64 };
        var shards: std.ArrayList(ShardInfo) = .empty;
        defer {
            for (shards.items) |s| allocator.free(s.name);
            shards.deinit(allocator);
        }
        var it = d.iterate();
        while (it.next(io) catch null) |ent| {
            if (ent.kind != .file) continue;
            if (!std.mem.endsWith(u8, ent.name, ".safetensors") and
                !std.mem.endsWith(u8, ent.name, ".fitq") and
                !std.mem.endsWith(u8, ent.name, ".hix2pack")) continue;
            const st = d.statFile(io, ent.name, .{}) catch continue;
            try shards.append(allocator, .{ .name = try allocator.dupe(u8, ent.name), .size = st.size });
        }
        std.mem.sort(ShardInfo, shards.items, {}, struct {
            fn lt(_: void, a: ShardInfo, b: ShardInfo) bool {
                return std.mem.lessThan(u8, a.name, b.name);
            }
        }.lt);
        for (shards.items) |s| {
            hasher.update("\x00shard\x00");
            hasher.update(s.name);
            var sz_buf: [8]u8 = undefined;
            std.mem.writeInt(u64, &sz_buf, s.size, .little);
            hasher.update(&sz_buf);
        }
    }

    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const hex = std.fmt.bytesToHex(digest, .lower);
    return allocator.dupe(u8, &hex);
}

pub const ExpertProfile = struct {
    allocator: std.mem.Allocator,
    model_id: []u8,
    checkpoint_fingerprint: []u8,
    arch: []u8,
    quant_format: []u8,
    num_layers: usize,
    n_routed_experts: usize,
    tp_world: u32,
    updated_unix: i64 = 0,
    tokens: TokenStats = .{},
    prefill_counts: []u64,
    decode_counts: []u64,
    draft_counts: []u64,
    order_flat: []u32,
    order_rows: [][]u32,
    has_counts: bool = false,
    is_legacy: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        arch: []const u8,
        num_layers: usize,
        n_routed_experts: usize,
        tp_world: u32,
    ) !ExpertProfile {
        return initForCheckpoint(allocator, .{
            .model_id = arch,
            .checkpoint_fingerprint = "",
            .arch = arch,
            .quant_format = "",
            .num_layers = num_layers,
            .n_routed_experts = n_routed_experts,
        }, tp_world);
    }

    pub fn initForCheckpoint(
        allocator: std.mem.Allocator,
        id: CheckpointIdentity,
        tp_world: u32,
    ) !ExpertProfile {
        if (id.num_layers == 0 or id.n_routed_experts == 0) return error.InvalidExpertProfile;
        const total = try std.math.mul(usize, id.num_layers, id.n_routed_experts);
        const model_id_dup = try allocator.dupe(u8, id.model_id);
        errdefer allocator.free(model_id_dup);
        const fp_dup = try allocator.dupe(u8, id.checkpoint_fingerprint);
        errdefer allocator.free(fp_dup);
        const arch_dup = try allocator.dupe(u8, id.arch);
        errdefer allocator.free(arch_dup);
        const quant_dup = try allocator.dupe(u8, id.quant_format);
        errdefer allocator.free(quant_dup);
        const prefill_counts = try allocator.alloc(u64, total);
        errdefer allocator.free(prefill_counts);
        const decode_counts = try allocator.alloc(u64, total);
        errdefer allocator.free(decode_counts);
        const draft_counts = try allocator.alloc(u64, total);
        errdefer allocator.free(draft_counts);
        const order_flat = try allocator.alloc(u32, total);
        errdefer allocator.free(order_flat);
        const order_rows = try allocator.alloc([]u32, id.num_layers);
        errdefer allocator.free(order_rows);

        @memset(prefill_counts, 0);
        @memset(decode_counts, 0);
        @memset(draft_counts, 0);
        for (0..id.num_layers) |li| {
            const row = order_flat[li * id.n_routed_experts ..][0..id.n_routed_experts];
            for (row, 0..) |*slot, ei| slot.* = @intCast(ei);
            order_rows[li] = row;
        }
        return .{
            .allocator = allocator,
            .model_id = model_id_dup,
            .checkpoint_fingerprint = fp_dup,
            .arch = arch_dup,
            .quant_format = quant_dup,
            .num_layers = id.num_layers,
            .n_routed_experts = id.n_routed_experts,
            .tp_world = tp_world,
            .prefill_counts = prefill_counts,
            .decode_counts = decode_counts,
            .draft_counts = draft_counts,
            .order_flat = order_flat,
            .order_rows = order_rows,
        };
    }

    pub fn deinit(self: *ExpertProfile) void {
        self.allocator.free(self.model_id);
        self.allocator.free(self.checkpoint_fingerprint);
        self.allocator.free(self.arch);
        self.allocator.free(self.quant_format);
        self.allocator.free(self.prefill_counts);
        self.allocator.free(self.decode_counts);
        self.allocator.free(self.draft_counts);
        self.allocator.free(self.order_flat);
        self.allocator.free(self.order_rows);
        self.* = undefined;
    }

    /// Strict checkpoint identity validation: never apply a mismatched profile.
    /// Global `[L][E]` canonical counts remain `tp_world`-independent so 2D LPT
    /// can re-deal cleanly across `TP=2/4/8`.
    pub fn validateIdentity(self: *const ExpertProfile, expected: CheckpointIdentity) !void {
        if (self.num_layers != expected.num_layers or self.n_routed_experts != expected.n_routed_experts) {
            return error.ExpertProfileIdentityMismatch;
        }
        if (self.is_legacy) return;
        if (!std.mem.eql(u8, self.arch, expected.arch)) return error.ExpertProfileIdentityMismatch;
        if (expected.quant_format.len > 0 and self.quant_format.len > 0 and
            !std.mem.eql(u8, self.quant_format, expected.quant_format))
        {
            return error.ExpertProfileIdentityMismatch;
        }
        if (expected.model_id.len > 0 and self.model_id.len > 0 and
            !std.mem.eql(u8, self.model_id, expected.model_id))
        {
            return error.ExpertProfileIdentityMismatch;
        }
        if (expected.checkpoint_fingerprint.len > 0 and
            !std.mem.eql(u8, self.checkpoint_fingerprint, expected.checkpoint_fingerprint))
        {
            return error.ExpertProfileIdentityMismatch;
        }
    }

    /// Clears accumulated delta counts and token totals after a successful
    /// `saveAtomicMerge` so subsequent periodic flushes never double-count.
    pub fn resetCounts(self: *ExpertProfile) void {
        @memset(self.prefill_counts, 0);
        @memset(self.decode_counts, 0);
        @memset(self.draft_counts, 0);
        self.tokens = .{};
        self.has_counts = false;
    }

    pub fn order(self: *const ExpertProfile) []const []const u32 {
        return self.order_rows;
    }

    pub fn layerCountsSlice(self: *ExpertProfile, phase: Phase, layer: usize) []u64 {
        const base = layer * self.n_routed_experts;
        return switch (phase) {
            .prefill, .mixed => self.prefill_counts[base..][0..self.n_routed_experts],
            .decode => self.decode_counts[base..][0..self.n_routed_experts],
            .draft => self.draft_counts[base..][0..self.n_routed_experts],
        };
    }

    pub fn recordPhaseTokens(self: *ExpertProfile, phase: Phase, n_tokens: u64) void {
        switch (phase) {
            .prefill => self.tokens.prefill +|= n_tokens,
            .decode => self.tokens.decode +|= n_tokens,
            .mixed => self.tokens.mixed +|= n_tokens,
            .draft => self.tokens.draft +|= n_tokens,
        }
    }

    /// Record routed expert IDs for one layer, mapping through `perm` (`new_gid -> orig_gid`)
    /// so persisted profiles always live in canonical checkpoint expert-ID space.
    pub fn recordSliceMapped(
        self: *ExpertProfile,
        phase: Phase,
        layer: usize,
        expert_ids: []const u32,
        perm: ?[]const u32,
        weight: u64,
    ) void {
        if (layer >= self.num_layers or weight == 0) return;
        const dst = self.layerCountsSlice(phase, layer);
        for (expert_ids) |raw_id| {
            if (raw_id >= self.n_routed_experts) continue;
            const canon_id: usize = if (perm) |p|
                (if (raw_id < p.len and p[raw_id] < self.n_routed_experts) p[raw_id] else continue)
            else
                raw_id;
            dst[canon_id] +|= weight;
            self.has_counts = true;
        }
    }

    /// Combined canonical activation counts for one layer (prefill + decode + draft).
    pub fn combinedLayerCounts(self: *const ExpertProfile, layer: usize, out: []u64) void {
        const base = layer * self.n_routed_experts;
        for (0..self.n_routed_experts) |ei| {
            out[ei] = self.prefill_counts[base + ei] +|
                self.decode_counts[base + ei] +|
                self.draft_counts[base + ei];
        }
    }

    /// Combined counts across all layers (`[num_layers * n_routed_experts]u64`).
    pub fn combinedCountsAlloc(self: *const ExpertProfile, allocator: std.mem.Allocator) ![]u64 {
        const total = self.num_layers * self.n_routed_experts;
        const out = try allocator.alloc(u64, total);
        for (0..self.num_layers) |li| {
            self.combinedLayerCounts(li, out[li * self.n_routed_experts ..][0..self.n_routed_experts]);
        }
        return out;
    }

    /// Weighted canonical activation scores for one layer (`prefill*wp + decode*wd + draft*wr`).
    pub fn weightedLayerScores(self: *const ExpertProfile, layer: usize, weights: PhaseWeights, out: []u64) void {
        const base = layer * self.n_routed_experts;
        for (0..self.n_routed_experts) |ei| {
            out[ei] = (self.prefill_counts[base + ei] *| weights.prefill) +|
                (self.decode_counts[base + ei] *| weights.decode) +|
                (self.draft_counts[base + ei] *| weights.draft);
        }
    }

    /// Weighted canonical activation scores across all layers (`[num_layers * n_routed_experts]u64`).
    pub fn weightedCountsAlloc(self: *const ExpertProfile, allocator: std.mem.Allocator, weights: PhaseWeights) ![]u64 {
        const total = self.num_layers * self.n_routed_experts;
        const out = try allocator.alloc(u64, total);
        for (0..self.num_layers) |li| {
            self.weightedLayerScores(li, weights, out[li * self.n_routed_experts ..][0..self.n_routed_experts]);
        }
        return out;
    }

    /// Recomputes `order_rows[l]` descending by decode-weighted score (ties by expert ID ascending).
    pub fn recomputeOrder(self: *ExpertProfile) !void {
        return self.recomputeOrderWithWeights(DEFAULT_PHASE_WEIGHTS);
    }

    pub fn recomputeOrderWithWeights(self: *ExpertProfile, weights: PhaseWeights) !void {
        return self.recomputeOrderWithTrailingHeat(weights, null, 0);
    }

    /// Recomputes `order_rows[l]` descending by `weightedLayerScores + trailing_weight * trailing`
    /// while leaving persisted raw `counts.{prefill,decode,draft}` untouched.
    pub fn recomputeOrderWithTrailingHeat(
        self: *ExpertProfile,
        weights: PhaseWeights,
        trailing: ?*const TrailingPrefillHeat,
        trailing_weight: u64,
    ) !void {
        const has_trailing = if (trailing) |tr| (tr.has_counts and trailing_weight > 0) else false;
        if (!self.has_counts and !has_trailing) return;
        if (trailing) |tr| {
            if (tr.num_layers != self.num_layers or tr.n_routed_experts != self.n_routed_experts) {
                return error.ExpertProfileShapeMismatch;
            }
        }
        const tmp = try self.allocator.alloc(u64, self.n_routed_experts);
        defer self.allocator.free(tmp);
        for (0..self.num_layers) |li| {
            self.weightedLayerScores(li, weights, tmp);
            if (has_trailing) {
                const tr_row = trailing.?.layerSliceConst(li);
                for (tmp, tr_row) |*dst, tc| dst.* +|= tc *| trailing_weight;
            }
            const row = self.order_rows[li];
            for (row, 0..) |*slot, ei| slot.* = @intCast(ei);
            std.mem.sort(u32, row, tmp, struct {
                fn gt(ctx: []const u64, a: u32, b: u32) bool {
                    if (ctx[a] != ctx[b]) return ctx[a] > ctx[b];
                    return a < b;
                }
            }.gt);
        }
    }

    /// Merges counts and token totals from `other` (same shape).
    pub fn mergeFrom(self: *ExpertProfile, other: *const ExpertProfile) !void {
        if (self.num_layers != other.num_layers or self.n_routed_experts != other.n_routed_experts) {
            return error.ExpertProfileShapeMismatch;
        }
        self.tokens.add(other.tokens);
        for (self.prefill_counts, other.prefill_counts) |*d, s| d.* +|= s;
        for (self.decode_counts, other.decode_counts) |*d, s| d.* +|= s;
        for (self.draft_counts, other.draft_counts) |*d, s| d.* +|= s;
        if (other.has_counts) self.has_counts = true;
        try self.recomputeOrder();
    }

    pub fn parseJson(
        allocator: std.mem.Allocator,
        json_bytes: []const u8,
        expected_layers: usize,
        expected_experts: usize,
    ) !ExpertProfile {
        const trimmed = std.mem.trim(u8, json_bytes, " \t\r\n");
        if (trimmed.len == 0) return error.InvalidExpertProfile;
        if (trimmed[0] == '[') {
            return parseLegacyOrder(allocator, trimmed, expected_layers, expected_experts);
        }
        return parseV1(allocator, trimmed, expected_layers, expected_experts);
    }

    fn parseLegacyOrder(
        allocator: std.mem.Allocator,
        json_bytes: []const u8,
        expected_layers: usize,
        expected_experts: usize,
    ) !ExpertProfile {
        const parsed = try std.json.parseFromSlice([]const []const u32, allocator, json_bytes, .{});
        defer parsed.deinit();
        if (parsed.value.len != expected_layers) return error.InvalidExpertProfile;
        var prof = try ExpertProfile.init(allocator, "legacy", expected_layers, expected_experts, 0);
        errdefer prof.deinit();
        prof.is_legacy = true;
        for (parsed.value, 0..) |row, li| {
            if (row.len != expected_experts) return error.InvalidExpertProfile;
            for (row, 0..) |id, ei| {
                if (id >= expected_experts) return error.InvalidExpertProfile;
                prof.order_rows[li][ei] = id;
            }
        }
        return prof;
    }

    fn parseV1(
        allocator: std.mem.Allocator,
        json_bytes: []const u8,
        expected_layers: usize,
        expected_experts: usize,
    ) !ExpertProfile {
        const JsonTokens = struct {
            prefill: u64 = 0,
            decode: u64 = 0,
            mixed: u64 = 0,
            draft: u64 = 0,
        };
        const JsonCounts = struct {
            prefill: ?[]const []const u64 = null,
            decode: ?[]const []const u64 = null,
            draft: ?[]const []const u64 = null,
        };
        const JsonV1 = struct {
            format: []const u8,
            model_id: []const u8 = "",
            checkpoint_fingerprint: []const u8 = "",
            arch: []const u8 = "unknown",
            quant_format: []const u8 = "",
            num_layers: usize,
            n_routed_experts: usize,
            tp_world: u32 = 0,
            updated_unix: i64 = 0,
            tokens: JsonTokens = .{},
            counts: JsonCounts = .{},
            order: ?[]const []const u32 = null,
        };
        const parsed = try std.json.parseFromSlice(JsonV1, allocator, json_bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const v = parsed.value;
        if (!std.mem.eql(u8, v.format, FORMAT_TAG)) return error.InvalidExpertProfile;
        if (v.num_layers != expected_layers or v.n_routed_experts != expected_experts) {
            return error.ExpertProfileShapeMismatch;
        }
        var prof = try ExpertProfile.initForCheckpoint(allocator, .{
            .model_id = if (v.model_id.len > 0) v.model_id else v.arch,
            .checkpoint_fingerprint = v.checkpoint_fingerprint,
            .arch = v.arch,
            .quant_format = v.quant_format,
            .num_layers = v.num_layers,
            .n_routed_experts = v.n_routed_experts,
        }, v.tp_world);
        errdefer prof.deinit();
        prof.updated_unix = v.updated_unix;
        prof.tokens = .{
            .prefill = v.tokens.prefill,
            .decode = v.tokens.decode,
            .mixed = v.tokens.mixed,
            .draft = v.tokens.draft,
        };
        if (v.counts.prefill) |rows| {
            try copyMatrixU64(rows, prof.prefill_counts, expected_layers, expected_experts);
            prof.has_counts = true;
        }
        if (v.counts.decode) |rows| {
            try copyMatrixU64(rows, prof.decode_counts, expected_layers, expected_experts);
            prof.has_counts = true;
        }
        if (v.counts.draft) |rows| {
            try copyMatrixU64(rows, prof.draft_counts, expected_layers, expected_experts);
            prof.has_counts = true;
        }
        if (v.order) |rows| {
            if (rows.len != expected_layers) return error.InvalidExpertProfile;
            for (rows, 0..) |row, li| {
                if (row.len != expected_experts) return error.InvalidExpertProfile;
                for (row, 0..) |id, ei| {
                    if (id >= expected_experts) return error.InvalidExpertProfile;
                    prof.order_rows[li][ei] = id;
                }
            }
        } else if (prof.has_counts) {
            try prof.recomputeOrder();
        }
        return prof;
    }

    fn copyMatrixU64(rows: []const []const u64, dst: []u64, expected_layers: usize, expected_experts: usize) !void {
        if (rows.len != expected_layers) return error.InvalidExpertProfile;
        for (rows, 0..) |row, li| {
            if (row.len != expected_experts) return error.InvalidExpertProfile;
            @memcpy(dst[li * expected_experts ..][0..expected_experts], row);
        }
    }

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        expected_layers: usize,
        expected_experts: usize,
    ) !ExpertProfile {
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(MAX_PROFILE_BYTES));
        defer allocator.free(raw);
        return parseJson(allocator, raw, expected_layers, expected_experts);
    }

    /// Loads `load_path`, returning `null` cleanly if missing and `save_path` points to the same file.
    pub fn loadWithBootstrap(
        allocator: std.mem.Allocator,
        io: std.Io,
        load_path: []const u8,
        save_path: ?[]const u8,
        expected_layers: usize,
        expected_experts: usize,
    ) !?ExpertProfile {
        const prof = load(allocator, io, load_path, expected_layers, expected_experts) catch |err| {
            if (err == error.FileNotFound) {
                if (save_path) |sp| {
                    if (std.mem.eql(u8, load_path, sp)) return null;
                }
            }
            return err;
        };
        return prof;
    }

    /// Loads `load_path`, validating strict checkpoint identity when non-legacy.
    /// Returns `null` cleanly if missing and `save_path` points to the same file.
    pub fn loadWithBootstrapForCheckpoint(
        allocator: std.mem.Allocator,
        io: std.Io,
        load_path: []const u8,
        save_path: ?[]const u8,
        expected: CheckpointIdentity,
    ) !?ExpertProfile {
        var prof = loadWithBootstrap(allocator, io, load_path, save_path, expected.num_layers, expected.n_routed_experts) catch |err| return err;
        if (prof) |*p| {
            p.validateIdentity(expected) catch |err| {
                p.deinit();
                return err;
            };
        }
        return prof;
    }

    fn writeJsonString(out: anytype, s: []const u8) !void {
        try out.writeByte('"');
        for (s) |ch| switch (ch) {
            '"' => try out.writeAll("\\\""),
            '\\' => try out.writeAll("\\\\"),
            '\x08' => try out.writeAll("\\b"),
            '\x0c' => try out.writeAll("\\f"),
            '\n' => try out.writeAll("\\n"),
            '\r' => try out.writeAll("\\r"),
            '\t' => try out.writeAll("\\t"),
            0...0x07, 0x0b, 0x0e...0x1f => try out.print("\\u{x:0>4}", .{ch}),
            else => try out.writeByte(ch),
        };
        try out.writeByte('"');
    }

    pub fn writeJson(self: *const ExpertProfile, out: anytype) !void {
        try out.writeAll("{\n  \"format\": ");
        try writeJsonString(out, FORMAT_TAG);
        try out.writeAll(",\n  \"model_id\": ");
        try writeJsonString(out, self.model_id);
        try out.writeAll(",\n  \"checkpoint_fingerprint\": ");
        try writeJsonString(out, self.checkpoint_fingerprint);
        try out.writeAll(",\n  \"arch\": ");
        try writeJsonString(out, self.arch);
        try out.writeAll(",\n  \"quant_format\": ");
        try writeJsonString(out, self.quant_format);
        try out.print(
            ",\n  \"num_layers\": {d},\n  \"n_routed_experts\": {d},\n  \"tp_world\": {d},\n  \"updated_unix\": {d},\n  \"tokens\": {{\"prefill\": {d}, \"decode\": {d}, \"mixed\": {d}, \"draft\": {d}}},\n  \"counts\": {{\n",
            .{
                self.num_layers,
                self.n_routed_experts,
                self.tp_world,
                self.updated_unix,
                self.tokens.prefill,
                self.tokens.decode,
                self.tokens.mixed,
                self.tokens.draft,
            },
        );
        try writeMatrixU64(out, "prefill", self.prefill_counts, self.num_layers, self.n_routed_experts, true);
        try writeMatrixU64(out, "decode", self.decode_counts, self.num_layers, self.n_routed_experts, true);
        try writeMatrixU64(out, "draft", self.draft_counts, self.num_layers, self.n_routed_experts, false);
        try out.writeAll("  },\n  \"order\": [\n");
        for (self.order_rows, 0..) |row, li| {
            try out.writeAll("    [");
            for (row, 0..) |v, ei| {
                if (ei > 0) try out.writeByte(',');
                try out.print("{d}", .{v});
            }
            try out.writeAll(if (li + 1 < self.order_rows.len) "],\n" else "]\n");
        }
        try out.writeAll("  ]\n}\n");
    }

    fn writeMatrixU64(out: anytype, key: []const u8, data: []const u64, layers: usize, experts: usize, comma: bool) !void {
        try out.print("    \"{s}\": [\n", .{key});
        for (0..layers) |li| {
            try out.writeAll("      [");
            const row = data[li * experts ..][0..experts];
            for (row, 0..) |v, ei| {
                if (ei > 0) try out.writeByte(',');
                try out.print("{d}", .{v});
            }
            try out.writeAll(if (li + 1 < layers) "],\n" else "]\n");
        }
        try out.writeAll(if (comma) "    ],\n" else "    ]\n");
    }

    /// Crash-safe atomic save: merges `self` into any existing matching `hix2-expert-profile/1`
    /// file at `path` (strictly matching checkpoint identity), writes to `<path>.tmp`, and atomically renames onto `path`.
    pub fn saveAtomicMerge(self: *const ExpertProfile, io: std.Io, path: []const u8) !void {
        const self_id: CheckpointIdentity = .{
            .model_id = self.model_id,
            .checkpoint_fingerprint = self.checkpoint_fingerprint,
            .arch = self.arch,
            .quant_format = self.quant_format,
            .num_layers = self.num_layers,
            .n_routed_experts = self.n_routed_experts,
        };
        var merged = try ExpertProfile.initForCheckpoint(self.allocator, self_id, self.tp_world);
        defer merged.deinit();
        if (load(self.allocator, io, path, self.num_layers, self.n_routed_experts)) |existing_val| {
            var existing = existing_val;
            defer existing.deinit();
            if (existing.has_counts) {
                existing.validateIdentity(self_id) catch |err| {
                    std.debug.print(
                        "[hix2-expert-profile] refusing to merge/overwrite '{s}': checkpoint identity mismatch ({s})\n",
                        .{ path, @errorName(err) },
                    );
                    return err;
                };
                try merged.mergeFrom(&existing);
            }
        } else |err| {
            if (err != error.FileNotFound) {
                std.debug.print(
                    "[hix2-expert-profile] refusing to overwrite unreadable existing profile '{s}' ({s})\n",
                    .{ path, @errorName(err) },
                );
                return err;
            }
        }
        try merged.mergeFrom(self);
        merged.updated_unix = @intCast(@divTrunc(std.Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));

        var aw: std.Io.Writer.Allocating = .init(self.allocator);
        defer aw.deinit();
        try merged.writeJson(&aw.writer);

        const tmp_path = try std.fmt.allocPrint(self.allocator, "{s}.tmp", .{path});
        defer self.allocator.free(tmp_path);
        const cwd = std.Io.Dir.cwd();
        if (std.fs.path.dirname(path)) |parent| {
            if (parent.len > 0) cwd.createDirPath(io, parent) catch {};
        }
        var renamed = false;
        defer if (!renamed) {
            cwd.deleteFile(io, tmp_path) catch {};
        };
        var file = try cwd.createFile(io, tmp_path, .{ .truncate = true });
        errdefer file.close(io);
        try file.writeStreamingAll(io, aw.written());
        file.sync(io) catch {};
        file.close(io);
        try cwd.rename(tmp_path, cwd, path, io);
        renamed = true;
    }
};

test "ExpertProfile round-trip save, reload, merge, legacy order, and missing-file bootstrap" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const base_dir = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(base_dir);
    const prof_path = try std.fmt.allocPrint(t.allocator, "{s}/profile.json", .{base_dir});
    defer t.allocator.free(prof_path);
    const legacy_path = try std.fmt.allocPrint(t.allocator, "{s}/legacy.json", .{base_dir});
    defer t.allocator.free(legacy_path);

    // 1. Missing-file bootstrap succeeds only when load_path == save_path.
    try t.expect((try ExpertProfile.loadWithBootstrap(t.allocator, io, prof_path, prof_path, 2, 4)) == null);
    try t.expectError(error.FileNotFound, ExpertProfile.loadWithBootstrap(t.allocator, io, prof_path, null, 2, 4));

    // 2. Record mapped through an LPT permutation (new_gid -> orig_gid) and save atomically.
    const id_a: CheckpointIdentity = .{
        .model_id = "DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw",
        .checkpoint_fingerprint = "deadbeef01234567",
        .arch = "deepseek41",
        .quant_format = "fitq2",
        .num_layers = 2,
        .n_routed_experts = 4,
    };
    const perm0 = [_]u32{ 3, 1, 2, 0 };
    var p1 = try ExpertProfile.initForCheckpoint(t.allocator, id_a, 4);
    defer p1.deinit();
    p1.recordPhaseTokens(.decode, 10);
    p1.recordSliceMapped(.decode, 0, &.{ 0, 0, 3 }, &perm0, 1); // orig: 3x2, 0x1
    p1.recordSliceMapped(.prefill, 1, &.{ 2, 2, 2 }, null, 1);
    try p1.recomputeOrder();
    try p1.saveAtomicMerge(io, prof_path);

    // 3. Second run merges into existing file atomically (same checkpoint, different TP=8 allowed).
    var p2 = try ExpertProfile.initForCheckpoint(t.allocator, id_a, 8);
    defer p2.deinit();
    p2.recordPhaseTokens(.prefill, 5);
    p2.recordSliceMapped(.decode, 0, &.{ 1, 1, 1, 1 }, null, 1); // orig: 1x4
    try p2.saveAtomicMerge(io, prof_path);

    var reloaded = (try ExpertProfile.loadWithBootstrapForCheckpoint(t.allocator, io, prof_path, null, id_a)).?;
    defer reloaded.deinit();
    try t.expectEqual(@as(u64, 10), reloaded.tokens.decode);
    try t.expectEqual(@as(u64, 5), reloaded.tokens.prefill);
    try t.expectEqual(@as(u64, 4), reloaded.decode_counts[1]);
    try t.expectEqual(@as(u64, 2), reloaded.decode_counts[3]);
    try t.expectEqual(@as(u64, 1), reloaded.decode_counts[0]);
    try t.expectEqualSlices(u32, &.{ 1, 3, 0, 2 }, reloaded.order()[0]);
    try t.expectEqualSlices(u32, &.{ 2, 0, 1, 3 }, reloaded.order()[1]);

    // Repeated flush with resetCounts() must never double-count earlier samples.
    var p_delta = try ExpertProfile.initForCheckpoint(t.allocator, id_a, 4);
    defer p_delta.deinit();
    p_delta.recordPhaseTokens(.decode, 3);
    p_delta.recordSliceMapped(.decode, 0, &.{ 2, 2 }, null, 1);
    try p_delta.saveAtomicMerge(io, prof_path);
    p_delta.resetCounts();
    p_delta.recordPhaseTokens(.decode, 4);
    p_delta.recordSliceMapped(.decode, 0, &.{2}, null, 1);
    try p_delta.saveAtomicMerge(io, prof_path);
    p_delta.resetCounts();

    var after_delta = (try ExpertProfile.loadWithBootstrapForCheckpoint(t.allocator, io, prof_path, null, id_a)).?;
    defer after_delta.deinit();
    try t.expectEqual(@as(u64, 17), after_delta.tokens.decode);
    try t.expectEqual(@as(u64, 3), after_delta.decode_counts[2]);

    // Strict checkpoint identity rejects mismatched fingerprint, model_id, arch, or quant format.
    var bad_model = id_a;
    bad_model.model_id = "Different-Checkpoint-Same-Config";
    try t.expectError(error.ExpertProfileIdentityMismatch, ExpertProfile.loadWithBootstrapForCheckpoint(t.allocator, io, prof_path, null, bad_model));
    var bad_fp = id_a;
    bad_fp.checkpoint_fingerprint = "cafebabe99999999";
    try t.expectError(error.ExpertProfileIdentityMismatch, ExpertProfile.loadWithBootstrapForCheckpoint(t.allocator, io, prof_path, null, bad_fp));
    var bad_quant = id_a;
    bad_quant.quant_format = "hi2_v6";
    try t.expectError(error.ExpertProfileIdentityMismatch, ExpertProfile.loadWithBootstrapForCheckpoint(t.allocator, io, prof_path, null, bad_quant));
    var bad_arch = id_a;
    bad_arch.arch = "qwen4";
    try t.expectError(error.ExpertProfileIdentityMismatch, ExpertProfile.loadWithBootstrapForCheckpoint(t.allocator, io, prof_path, null, bad_arch));

    // Fallback fingerprint binds weight shards even when config.json is identical.
    try tmp.dir.createDirPath(io, "ckpt_a");
    try tmp.dir.createDirPath(io, "ckpt_b");
    try tmp.dir.writeFile(io, .{ .sub_path = "ckpt_a/config.json", .data = "{\"hidden_size\":128}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "ckpt_b/config.json", .data = "{\"hidden_size\":128}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "ckpt_a/model.safetensors", .data = "aaaa" });
    try tmp.dir.writeFile(io, .{ .sub_path = "ckpt_b/model.safetensors", .data = "bbbbbbbb" });
    const dir_a = try std.fmt.allocPrint(t.allocator, "{s}/ckpt_a", .{base_dir});
    defer t.allocator.free(dir_a);
    const dir_b = try std.fmt.allocPrint(t.allocator, "{s}/ckpt_b", .{base_dir});
    defer t.allocator.free(dir_b);
    const fp_a = try computeCheckpointFingerprint(t.allocator, io, dir_a);
    defer t.allocator.free(fp_a);
    const fp_b = try computeCheckpointFingerprint(t.allocator, io, dir_b);
    defer t.allocator.free(fp_b);
    try t.expect(!std.mem.eql(u8, fp_a, fp_b));

    // JSON-escaping handles quotes, backslashes, and control characters in model_id.
    const esc_path = try std.fmt.allocPrint(t.allocator, "{s}/escaped.json", .{base_dir});
    defer t.allocator.free(esc_path);
    const id_esc: CheckpointIdentity = .{
        .model_id = "ds\"41\\v2\n\t\x01",
        .checkpoint_fingerprint = "0123456789abcdef",
        .arch = "deepseek41",
        .quant_format = "fitq2",
        .num_layers = 2,
        .n_routed_experts = 4,
    };
    var p_esc = try ExpertProfile.initForCheckpoint(t.allocator, id_esc, 4);
    defer p_esc.deinit();
    p_esc.recordPhaseTokens(.decode, 2);
    p_esc.recordSliceMapped(.decode, 0, &.{ 1, 2 }, null, 1);
    try p_esc.saveAtomicMerge(io, esc_path);
    var reloaded_esc = (try ExpertProfile.loadWithBootstrapForCheckpoint(t.allocator, io, esc_path, null, id_esc)).?;
    defer reloaded_esc.deinit();
    try t.expectEqualStrings(id_esc.model_id, reloaded_esc.model_id);
    try t.expectEqual(@as(u64, 2), reloaded_esc.tokens.decode);

    // 4. Legacy [[u32, ...], ...] JSON order loads cleanly.
    const legacy_raw = "[[3,2,1,0],[1,0,3,2]]";
    var lf = try std.Io.Dir.cwd().createFile(io, legacy_path, .{ .truncate = true });
    try lf.writeStreamingAll(io, legacy_raw);
    lf.close(io);
    var leg = try ExpertProfile.load(t.allocator, io, legacy_path, 2, 4);
    defer leg.deinit();
    try t.expect(!leg.has_counts);
    try t.expectEqualSlices(u32, &.{ 3, 2, 1, 0 }, leg.order()[0]);
    try t.expectEqualSlices(u32, &.{ 1, 0, 3, 2 }, leg.order()[1]);

    // 5. Regular-file (.hix2pack) checkpoint fingerprint succeeds and diverges on content change.
    try tmp.dir.writeFile(io, .{ .sub_path = "a.hix2pack", .data = "HIX2PACK_HEADER_A" });
    try tmp.dir.writeFile(io, .{ .sub_path = "b.hix2pack", .data = "HIX2PACK_HEADER_B" });
    const pack_a = try std.fmt.allocPrint(t.allocator, "{s}/a.hix2pack", .{base_dir});
    defer t.allocator.free(pack_a);
    const pack_b = try std.fmt.allocPrint(t.allocator, "{s}/b.hix2pack", .{base_dir});
    defer t.allocator.free(pack_b);
    const pfp_a = try computeCheckpointFingerprint(t.allocator, io, pack_a);
    defer t.allocator.free(pfp_a);
    const pfp_b = try computeCheckpointFingerprint(t.allocator, io, pack_b);
    defer t.allocator.free(pfp_b);
    try t.expect(!std.mem.eql(u8, pfp_a, pfp_b));

    // 6. saveAtomicMerge refuses to overwrite corrupt JSON or mismatched checkpoint identity.
    const bad_path = try std.fmt.allocPrint(t.allocator, "{s}/corrupt.json", .{base_dir});
    defer t.allocator.free(bad_path);
    try tmp.dir.writeFile(io, .{ .sub_path = "corrupt.json", .data = "{not valid json" });
    try t.expectError(error.SyntaxError, p_esc.saveAtomicMerge(io, bad_path));
    const wrong_id: CheckpointIdentity = .{
        .model_id = "other",
        .checkpoint_fingerprint = "deadbeef",
        .arch = "deepseek41",
        .quant_format = "fitq2",
        .num_layers = 2,
        .n_routed_experts = 4,
    };
    var p_wrong = try ExpertProfile.initForCheckpoint(t.allocator, wrong_id, 4);
    defer p_wrong.deinit();
    p_wrong.recordPhaseTokens(.decode, 1);
    try t.expectError(error.ExpertProfileIdentityMismatch, p_wrong.saveAtomicMerge(io, esc_path));
}

test "resolveSidecarPathWithFallback handles writable dir, XDG fallback, HOME fallback, and sanitization" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const base_dir = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(base_dir);

    // 1. Writable model dir -> <model_dir>/hix2-expert-profile.json
    const w_path = try resolveSidecarPathWithFallback(t.allocator, io, base_dir, "abc123", "/xdg", "/home/u");
    defer t.allocator.free(w_path);
    const expect_w = try std.fmt.allocPrint(t.allocator, "{s}/{s}", .{ base_dir, DEFAULT_SIDECAR_FILENAME });
    defer t.allocator.free(expect_w);
    try t.expectEqualStrings(expect_w, w_path);

    // 2. Non-writable / nonexistent model dir -> $XDG_CACHE_HOME/hix2/expert-profiles/<safe_fp>.json
    const missing_dir = try std.fmt.allocPrint(t.allocator, "{s}/does-not-exist/ro", .{base_dir});
    defer t.allocator.free(missing_dir);
    const xdg_dir = try std.fmt.allocPrint(t.allocator, "{s}/xdg_cache", .{base_dir});
    defer t.allocator.free(xdg_dir);
    const x_path = try resolveSidecarPathWithFallback(t.allocator, io, missing_dir, "../bad/fp:0123_ab", xdg_dir, "/home/u");
    defer t.allocator.free(x_path);
    const expect_x = try std.fmt.allocPrint(t.allocator, "{s}/hix2/expert-profiles/badfp0123_ab.json", .{xdg_dir});
    defer t.allocator.free(expect_x);
    try t.expectEqualStrings(expect_x, x_path);

    // 3. No XDG_CACHE_HOME -> $HOME/.cache/hix2/expert-profiles/<fp>.json
    const h_path = try resolveSidecarPathWithFallback(t.allocator, io, missing_dir, "deadbeef", null, "/home/tester");
    defer t.allocator.free(h_path);
    try t.expectEqualStrings("/home/tester/.cache/hix2/expert-profiles/deadbeef.json", h_path);

    // 4. saveAtomicMerge creates missing parent dirs automatically
    var prof = try ExpertProfile.initForCheckpoint(t.allocator, .{
        .model_id = "m",
        .checkpoint_fingerprint = "deadbeef",
        .arch = "deepseek41",
        .quant_format = "fitq2",
        .num_layers = 1,
        .n_routed_experts = 4,
    }, 2);
    defer prof.deinit();
    prof.recordSliceMapped(.decode, 0, &.{ 3, 3, 3, 2 }, null, 1);
    try prof.recomputeOrder();
    try prof.saveAtomicMerge(io, x_path);

    const hr = try estimateBeforeAfterHitRates(t.allocator, &prof, null, 1);
    try t.expectEqual(@as(u64, 4), hr.total_activations);
    try t.expectEqual(@as(u64, 4), hr.decode_activations);
    try t.expectApproxEqAbs(@as(f64, 0.0), hr.before, 1e-6);
    try t.expectApproxEqAbs(@as(f64, 0.75), hr.after, 1e-6);
    try t.expectApproxEqAbs(@as(f64, 0.0), hr.decode_before, 1e-6);
    try t.expectApproxEqAbs(@as(f64, 0.75), hr.decode_after, 1e-6);

    // 5. Decode counts outweigh prefill counts (decode=8x, draft=4x, prefill=1x)
    var wprof = try ExpertProfile.init(t.allocator, "deepseek41", 1, 4, 2);
    defer wprof.deinit();
    wprof.recordSliceMapped(.prefill, 0, &.{0}, null, 20); // score 20*1 = 20
    wprof.recordSliceMapped(.decode, 0, &.{2}, null, 5); // score 5*8 = 40
    wprof.recordSliceMapped(.draft, 0, &.{1}, null, 6); // score 6*4 = 24
    try wprof.recomputeOrder();
    try t.expectEqualSlices(u32, &.{ 2, 1, 0, 3 }, wprof.order()[0]);
    const whr = try estimateBeforeAfterHitRates(t.allocator, &wprof, null, 1);
    try t.expectApproxEqAbs(@as(f64, 0.0), whr.decode_before, 1e-6);
    try t.expectApproxEqAbs(@as(f64, 1.0), whr.decode_after, 1e-6);
}

/// Rolling recency heat accumulator tracking only the trailing chunk(s) of long prefills
/// so expert residency tracks the prompt tail (which predicts upcoming decode far better
/// than early prompt chunks) without perturbing persisted raw `ExpertProfile` counts.
pub const TrailingPrefillHeat = struct {
    allocator: std.mem.Allocator,
    num_layers: usize,
    n_routed_experts: usize,
    counts: []u64,
    has_counts: bool = false,
    chunks_recorded: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, num_layers: usize, n_routed_experts: usize) !TrailingPrefillHeat {
        const total = std.math.mul(usize, num_layers, n_routed_experts) catch return error.OutOfMemory;
        const counts = try allocator.alloc(u64, total);
        @memset(counts, 0);
        return .{
            .allocator = allocator,
            .num_layers = num_layers,
            .n_routed_experts = n_routed_experts,
            .counts = counts,
        };
    }

    pub fn deinit(self: *TrailingPrefillHeat) void {
        self.allocator.free(self.counts);
        self.* = undefined;
    }

    pub fn reset(self: *TrailingPrefillHeat) void {
        @memset(self.counts, 0);
        self.has_counts = false;
        self.chunks_recorded = 0;
    }

    /// Decay existing counts right by `shift` bits (e.g. `shift=1` halves old chunks)
    /// before recording a new trailing chunk.
    pub fn beginChunk(self: *TrailingPrefillHeat, decay_shift: u8) void {
        if (decay_shift >= 64) {
            @memset(self.counts, 0);
            self.has_counts = false;
        } else if (decay_shift > 0) {
            const sh: u6 = @intCast(decay_shift);
            var any = false;
            for (self.counts) |*c| {
                c.* >>= sh;
                if (c.* != 0) any = true;
            }
            self.has_counts = any;
        }
        self.chunks_recorded +|= 1;
    }

    pub fn layerSliceConst(self: *const TrailingPrefillHeat, layer: usize) []const u64 {
        return self.counts[layer * self.n_routed_experts ..][0..self.n_routed_experts];
    }

    pub fn recordSliceMapped(
        self: *TrailingPrefillHeat,
        layer: usize,
        expert_ids: []const u32,
        perm: ?[]const u32,
        weight: u64,
    ) void {
        if (layer >= self.num_layers or weight == 0) return;
        const dst = self.counts[layer * self.n_routed_experts ..][0..self.n_routed_experts];
        for (expert_ids) |raw_id| {
            if (raw_id >= self.n_routed_experts) continue;
            const canon_id: usize = if (perm) |p|
                (if (raw_id < p.len and p[raw_id] < self.n_routed_experts) p[raw_id] else continue)
            else
                raw_id;
            dst[canon_id] +|= weight;
            self.has_counts = true;
        }
    }
};

test "TrailingPrefillHeat promotes tail-chunk experts without altering raw counts" {
    const t = std.testing;
    var prof = try ExpertProfile.init(t.allocator, "deepseek41", 1, 8, 2);
    defer prof.deinit();
    prof.recordSliceMapped(.prefill, 0, &.{0}, null, 100); // early prompt chunk

    var trail = try TrailingPrefillHeat.init(t.allocator, 1, 8);
    defer trail.deinit();
    trail.beginChunk(64); // early chunk discarded as new chunk arrives
    trail.recordSliceMapped(0, &.{0}, null, 50);
    trail.beginChunk(1); // decay old chunk by 2x
    // Map local ID 1 -> canonical ID 7 via perm.
    const perm = [_]u32{ 3, 7, 2, 0, 4, 5, 6, 1 };
    trail.recordSliceMapped(0, &.{1}, &perm, 40);

    try prof.recomputeOrder();
    try t.expectEqual(@as(u32, 0), prof.order()[0][0]);

    try prof.recomputeOrderWithTrailingHeat(DEFAULT_PHASE_WEIGHTS, &trail, 4);
    // Expert 7: 0 + 40*4 = 160 vs Expert 0: 100 + 25*4 = 200 -> boost 8 promotes 7 above 0!
    try prof.recomputeOrderWithTrailingHeat(DEFAULT_PHASE_WEIGHTS, &trail, 8);
    try t.expectEqual(@as(u32, 7), prof.order()[0][0]);
    try t.expectEqual(@as(u32, 0), prof.order()[0][1]);
    // Raw persisted prefill_counts remain strictly untouched.
    try t.expectEqual(@as(u64, 100), prof.layerCountsSlice(.prefill, 0)[0]);
    try t.expectEqual(@as(u64, 0), prof.layerCountsSlice(.prefill, 0)[7]);
}

/// Chunk-adaptive recency window over `TrailingPrefillHeat` so long prefills
/// (`64K`-`256K+` tokens) track prompt-tail routing heat instead of diluting
/// into early-prompt averages, without altering persisted raw `ExpertProfile`
/// counts or baking in host-specific constants.
pub const TrailingPrefillWindow = struct {
    heat: TrailingPrefillHeat,
    window_tokens: u64,
    total_tokens_seen: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        num_layers: usize,
        n_routed_experts: usize,
        window_tokens: u64,
    ) !TrailingPrefillWindow {
        return .{
            .heat = try TrailingPrefillHeat.init(allocator, num_layers, n_routed_experts),
            .window_tokens = window_tokens,
        };
    }

    pub fn deinit(self: *TrailingPrefillWindow) void {
        self.heat.deinit();
        self.* = undefined;
    }

    pub fn reset(self: *TrailingPrefillWindow) void {
        self.heat.reset();
        self.total_tokens_seen = 0;
    }

    /// Computes an exponential right-shift decay from the caller's chunk and
    /// window sizes so roughly the last `window_tokens` dominate.
    /// - `window_tokens == 0`: no decay (`0`).
    /// - `chunk_tokens >= window_tokens`: reset prior chunks (`64`).
    /// - `chunk_tokens * 2 >= window_tokens`: halve prior chunks (`1`).
    /// - Otherwise: halve every time accumulated tokens cross a window boundary.
    pub fn deriveDecayShift(chunk_tokens: u64, window_tokens: u64) u8 {
        if (window_tokens == 0 or chunk_tokens == 0) return 0;
        if (chunk_tokens >= window_tokens) return 64;
        if (chunk_tokens *| 2 >= window_tokens) return 1;
        return 0;
    }

    /// Advances to a new prefill chunk of `chunk_tokens`, decaying prior counts
    /// automatically when the trailing window advances.
    pub fn beginPrefillChunk(self: *TrailingPrefillWindow, chunk_tokens: u64) void {
        var shift = deriveDecayShift(chunk_tokens, self.window_tokens);
        if (shift == 0 and self.window_tokens > 0 and chunk_tokens > 0 and self.total_tokens_seen > 0) {
            const prev_bucket = (self.total_tokens_seen - 1) / self.window_tokens;
            const next_bucket = (self.total_tokens_seen +| (chunk_tokens - 1)) / self.window_tokens;
            if (next_bucket > prev_bucket) {
                const steps = (next_bucket - prev_bucket) *| 2;
                shift = if (steps >= 64) 64 else @intCast(steps);
            }
        }
        self.heat.beginChunk(shift);
        self.total_tokens_seen +|= chunk_tokens;
    }

    pub fn recordLayerSlice(
        self: *TrailingPrefillWindow,
        layer: usize,
        expert_ids: []const u32,
        perm: ?[]const u32,
        weight: u64,
    ) void {
        self.heat.recordSliceMapped(layer, expert_ids, perm, weight);
    }

    /// Computes the trailing-window multiplier directly from the observed
    /// global-prefill vs trailing-window activation mass ratio (times `2`), so
    /// a dominant prompt-tail expert always promotes above stale early-prompt
    /// averages regardless of `64K`-`256K+` length, while leaving raw persisted
    /// counts untouched and preserving decode-count priority.
    pub fn computeEffectiveWeight(
        self: *const TrailingPrefillWindow,
        profile: *const ExpertProfile,
        phase_weights: PhaseWeights,
    ) u64 {
        if (!self.heat.has_counts or phase_weights.prefill == 0) return 0;
        var global_sum: u64 = 0;
        for (profile.prefill_counts) |c| global_sum +|= c;
        var trail_sum: u64 = 0;
        for (self.heat.counts) |c| trail_sum +|= c;
        if (trail_sum == 0) return 0;
        if (global_sum == 0) return phase_weights.prefill;
        const ratio = @max(@as(u64, 1), (global_sum +| (trail_sum - 1)) / trail_sum);
        return (ratio *| 2) *| phase_weights.prefill;
    }

    /// Recomputes `profile.order_rows` with the scaled trailing window while
    /// keeping raw persisted `profile.{prefill,decode,draft}_counts` untouched.
    pub fn promoteOrder(
        self: *const TrailingPrefillWindow,
        profile: *ExpertProfile,
        phase_weights: PhaseWeights,
    ) !void {
        const eff_weight = self.computeEffectiveWeight(profile, phase_weights);
        try profile.recomputeOrderWithTrailingHeat(phase_weights, &self.heat, eff_weight);
    }
};

test "TrailingPrefillWindow resists 64K-256K dilution and preserves raw counts" {
    const t = std.testing;
    var prof = try ExpertProfile.init(t.allocator, "deepseek41", 1, 8, 4);
    defer prof.deinit();

    // Simulate a 256K prefill where expert 0 dominates early chunks (248K tokens)
    // and local expert 2 (canonical 6) dominates the final 8K tail window.
    var win = try TrailingPrefillWindow.init(t.allocator, 1, 8, 8192);
    defer win.deinit();
    const perm = [_]u32{ 0, 1, 6, 3, 4, 5, 2, 7 };

    const chunk_toks: u64 = 2048;
    const total_chunks: usize = 128; // 262,144 tokens
    for (0..total_chunks) |ci| {
        win.beginPrefillChunk(chunk_toks);
        if (ci < 124) {
            prof.recordSliceMapped(.prefill, 0, &.{0}, &perm, chunk_toks);
            win.recordLayerSlice(0, &.{0}, &perm, chunk_toks);
        } else {
            prof.recordSliceMapped(.prefill, 0, &.{2}, &perm, chunk_toks);
            win.recordLayerSlice(0, &.{2}, &perm, chunk_toks);
        }
        prof.recordPhaseTokens(.prefill, chunk_toks);
    }

    // Standard global ordering averages 256K tokens -> early expert 0 wins.
    try prof.recomputeOrder();
    try t.expectEqual(@as(u32, 0), prof.order()[0][0]);

    // Trailing window scales dynamically from global/tail mass ratio (x2) and
    // promotes tail expert 6 above diluted early expert 0.
    try t.expect(win.computeEffectiveWeight(&prof, DEFAULT_PHASE_WEIGHTS) >= 2 * DEFAULT_PHASE_WEIGHTS.prefill);
    try win.promoteOrder(&prof, DEFAULT_PHASE_WEIGHTS);
    try t.expectEqual(@as(u32, 6), prof.order()[0][0]);
    try t.expectEqual(@as(u32, 0), prof.order()[0][1]);

    // Raw persisted prefill_counts remain strictly untouched.
    try t.expectEqual(@as(u64, 124 * chunk_toks), prof.layerCountsSlice(.prefill, 0)[0]);
    try t.expectEqual(@as(u64, 4 * chunk_toks), prof.layerCountsSlice(.prefill, 0)[6]);

    // Edge cases for deriveDecayShift.
    try t.expectEqual(@as(u8, 0), TrailingPrefillWindow.deriveDecayShift(2048, 0));
    try t.expectEqual(@as(u8, 0), TrailingPrefillWindow.deriveDecayShift(0, 8192));
    try t.expectEqual(@as(u8, 64), TrailingPrefillWindow.deriveDecayShift(8192, 4096));
    try t.expectEqual(@as(u8, 1), TrailingPrefillWindow.deriveDecayShift(4096, 8192));
    try t.expectEqual(@as(u8, 0), TrailingPrefillWindow.deriveDecayShift(2048, 8192));
}

/// Strict `<0.5 s` startup microbench contract (`768x1` decode + `768x32` prefill)
/// used to auto-balance the CPU vs PCIe MoE offload split without GPU locks in unit tests.
pub const BOOT_BENCH_MAX_NS: u64 = 500_000_000;
pub const BOOT_BENCH_DIM: u32 = 768;
pub const BOOT_BENCH_M_DECODE: u32 = 1;
pub const BOOT_BENCH_M_PREFILL: u32 = 32;

pub const BootBenchPath = enum {
    cpu,
    pcie,
};

pub const BootBenchSample = struct {
    cpu_decode_ns: u64 = 0,
    pcie_decode_ns: u64 = 0,
    cpu_prefill_ns: u64 = 0,
    pcie_prefill_ns: u64 = 0,
    elapsed_ns: u64 = 0,
    budget_exceeded: bool = false,
};

pub const OffloadSplit = struct {
    decode_cpu_pct: u8 = 0,
    prefill_cpu_pct: u8 = 0,
    cpu_faster_decode: bool = false,
    valid: bool = false,
};

fn inverseLatencyCpuPct(cpu_ns: u64, pcie_ns: u64) u8 {
    if (cpu_ns == 0 or pcie_ns == 0) return 0;
    const sum: u128 = @as(u128, cpu_ns) + @as(u128, pcie_ns);
    const pct = (@as(u128, pcie_ns) * 100 + (sum / 2)) / sum;
    return @intCast(@min(@as(u128, 100), pct));
}

/// Computes an inverse-latency work-balanced CPU vs PCIe split from a boot microbench sample.
pub fn recommendCpuOffloadSplit(sample: BootBenchSample) OffloadSplit {
    if (sample.budget_exceeded or
        sample.cpu_decode_ns == 0 or sample.pcie_decode_ns == 0 or
        sample.cpu_prefill_ns == 0 or sample.pcie_prefill_ns == 0)
    {
        return .{ .valid = false };
    }
    return .{
        .decode_cpu_pct = inverseLatencyCpuPct(sample.cpu_decode_ns, sample.pcie_decode_ns),
        .prefill_cpu_pct = inverseLatencyCpuPct(sample.cpu_prefill_ns, sample.pcie_prefill_ns),
        .cpu_faster_decode = sample.cpu_decode_ns < sample.pcie_decode_ns,
        .valid = true,
    };
}

/// Runs the optional `768x1` + `768x32` boot offload microbench under a hard `max_budget_ns`
/// wall-clock cap (defaults to `BOOT_BENCH_MAX_NS = 500 ms` when `max_budget_ns == 0`).
pub fn runBootOffloadBench(
    ctx: ?*anyopaque,
    run_leg: *const fn (ctx: ?*anyopaque, path: BootBenchPath, m: u32, dim: u32) u64,
    now_ns: *const fn (ctx: ?*anyopaque) u64,
    max_budget_ns: u64,
) BootBenchSample {
    const budget = if (max_budget_ns == 0) BOOT_BENCH_MAX_NS else max_budget_ns;
    const t0 = now_ns(ctx);
    var s: BootBenchSample = .{};

    const legs = [_]struct { path: BootBenchPath, m: u32, dst: *u64 }{
        .{ .path = .cpu, .m = BOOT_BENCH_M_DECODE, .dst = &s.cpu_decode_ns },
        .{ .path = .pcie, .m = BOOT_BENCH_M_DECODE, .dst = &s.pcie_decode_ns },
        .{ .path = .cpu, .m = BOOT_BENCH_M_PREFILL, .dst = &s.cpu_prefill_ns },
        .{ .path = .pcie, .m = BOOT_BENCH_M_PREFILL, .dst = &s.pcie_prefill_ns },
    };
    for (legs) |leg| {
        const elapsed = now_ns(ctx) -| t0;
        if (elapsed >= budget) {
            s.elapsed_ns = elapsed;
            s.budget_exceeded = true;
            return s;
        }
        leg.dst.* = run_leg(ctx, leg.path, leg.m, BOOT_BENCH_DIM);
    }
    s.elapsed_ns = now_ns(ctx) -| t0;
    if (s.elapsed_ns > budget) s.budget_exceeded = true;
    return s;
}

test "BootOffloadBench balances CPU vs PCIe split and enforces 500ms wall cap" {
    const t = std.testing;
    const FakeCtx = struct {
        clock_ns: u64 = 0,
        step_ns: u64 = 50_000_000,
        cpu_dec: u64 = 400_000,
        pcie_dec: u64 = 1_200_000,
        cpu_pf: u64 = 9_000_000,
        pcie_pf: u64 = 3_000_000,

        fn run(raw: ?*anyopaque, path: BootBenchPath, m: u32, dim: u32) u64 {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            std.debug.assert(dim == BOOT_BENCH_DIM);
            self.clock_ns += self.step_ns;
            if (m == BOOT_BENCH_M_DECODE) return if (path == .cpu) self.cpu_dec else self.pcie_dec;
            return if (path == .cpu) self.cpu_pf else self.pcie_pf;
        }
        fn now(raw: ?*anyopaque) u64 {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            return self.clock_ns;
        }
    };

    var ctx: FakeCtx = .{};
    const s = runBootOffloadBench(&ctx, FakeCtx.run, FakeCtx.now, 0);
    try t.expect(!s.budget_exceeded);
    try t.expectEqual(@as(u64, 200_000_000), s.elapsed_ns);
    const split = recommendCpuOffloadSplit(s);
    try t.expect(split.valid);
    try t.expect(split.cpu_faster_decode);
    try t.expectEqual(@as(u8, 75), split.decode_cpu_pct); // 1200 / (400 + 1200)
    try t.expectEqual(@as(u8, 25), split.prefill_cpu_pct); // 3000 / (9000 + 3000)

    // Budget exceed aborts cleanly and invalidates split recommendation.
    var slow: FakeCtx = .{ .step_ns = 300_000_000 };
    const sb = runBootOffloadBench(&slow, FakeCtx.run, FakeCtx.now, BOOT_BENCH_MAX_NS);
    try t.expect(sb.budget_exceeded);
    try t.expect(!recommendCpuOffloadSplit(sb).valid);

    // Zero timings fail closed cleanly.
    try t.expect(!recommendCpuOffloadSplit(.{}).valid);
}
