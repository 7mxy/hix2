// Pure-Zig weightle.ss GLP (spec_version 1..4) steering loader & conformance validator.
// Attribution: GLP (GGUF Layer Projection) specification & weightle.ss reference design by
// Matthieu Suiche (@msuiche / Matt Suiche) — https://github.com/msuiche/weightless (v1–v3)
// and Duncan Ogilvie (@mrexodia) — v4 RFC & merged revision (PR #38),
// with thanks to the weightle.ss contributors
// (@mgdowd, @Thireus, @robertelee78, @othexmr, @TysAIs, @loanengine99-jpg).

const std = @import("std");

pub const ATTRIBUTION = "weightle.ss GLP spec_version 1..4 by Matt Suiche (@msuiche) & Duncan Ogilvie (@mrexodia) - https://github.com/msuiche/weightless";
pub const MAX_LAYERS: u32 = 128;
pub const MAX_RANK: u32 = 64;

pub const Mode = enum(u32) {
    add = 0,
    project = 1,
};

pub const Clamp = enum(u32) {
    none = 0,
    relu = 1,

    pub fn fromStr(s: []const u8) !Clamp {
        if (std.mem.eql(u8, s, "none")) return .none;
        if (std.mem.eql(u8, s, "relu")) return .relu;
        return error.GlpUnsupportedClamp;
    }

    pub fn asStr(self: Clamp) []const u8 {
        return switch (self) {
            .none => "none",
            .relu => "relu",
        };
    }
};

pub const StreamConvention = enum(u32) {
    single = 0,
    mean = 1,
    per_stream = 2,
    concat = 3,

    pub fn fromStr(s: []const u8) !StreamConvention {
        if (std.mem.eql(u8, s, "single")) return .single;
        if (std.mem.eql(u8, s, "mean")) return .mean;
        if (std.mem.eql(u8, s, "per_stream")) return .per_stream;
        if (std.mem.eql(u8, s, "concat")) return .concat;
        return error.GlpUnsupportedStreamConvention;
    }

    pub fn asStr(self: StreamConvention) []const u8 {
        return switch (self) {
            .single => "single",
            .mean => "mean",
            .per_stream => "per_stream",
            .concat => "concat",
        };
    }
};

pub const ActDtype = enum(u32) {
    f16 = 0,
    f32 = 1,
    bf16 = 2,
};

pub const HookPoint = enum(u32) {
    residual_stream_post_layer = 0,
    ffn_out_pre_residual = 1,
    attn_out_pre_residual = 2,
    hc_fold_pre_engram = 3,

    pub fn fromStr(s: []const u8) !HookPoint {
        if (std.mem.eql(u8, s, "residual_stream_post_layer")) return .residual_stream_post_layer;
        if (std.mem.eql(u8, s, "ffn_out_pre_residual")) return .ffn_out_pre_residual;
        if (std.mem.eql(u8, s, "attn_out_pre_residual")) return .attn_out_pre_residual;
        if (std.mem.eql(u8, s, "hc_fold_pre_engram")) return .hc_fold_pre_engram;
        return error.GlpUnsupportedHookPoint;
    }

    pub fn asStr(self: HookPoint) []const u8 {
        return switch (self) {
            .residual_stream_post_layer => "residual_stream_post_layer",
            .ffn_out_pre_residual => "ffn_out_pre_residual",
            .attn_out_pre_residual => "attn_out_pre_residual",
            .hc_fold_pre_engram => "hc_fold_pre_engram",
        };
    }

    pub fn bit(self: HookPoint) u8 {
        return @as(u8, 1) << @intCast(@intFromEnum(self));
    }
};

pub const LoadOptions = struct {
    num_layers: u32,
    hidden_size: u32,
    hc_count: u32 = 1,
    is_hc_model: bool = false,
    allow_hook_mismatch: bool = false,
    expected_hook_point: ?HookPoint = null,
    default_hook_point: HookPoint = .residual_stream_post_layer,
    supported_hooks_mask: ?u8 = null,
    supports_companion_attn_writer: bool = true,
    /// Optional bitmask or slice of enabled layer indices (null = all layers present in file).
    layer_filter: ?[]const bool = null,
};

pub const SteeringPlan = struct {
    allocator: std.mem.Allocator,
    spec_version: u32,
    mode: Mode,
    hook_point: HookPoint,
    clamp: Clamp,
    stream_conv: StreamConvention,
    derived_at: ?[]u8,
    content_sha256: ?[64]u8,
    probe_sha256: ?[64]u8,
    computed_payload_sha256: [32]u8,
    static_salt_digest: [32]u8,
    alpha_default: f32,
    clamp_tau_default: f32,
    rank: u32,
    orthonormal: bool,
    has_probes: bool,
    has_biases: bool,
    has_taus: bool,
    num_layers: u32,
    /// Tensor width D (hidden_size H, or S*H for stream_convention = concat).
    hidden_size: u32,
    /// Model hidden_size H.
    model_hidden_size: u32,
    hc_count: u32,
    /// Dense zero-padded direction stack [num_layers, rank, D] (f32, row-major).
    dirs_f32: []f32,
    /// Dense zero-padded probe stack [num_layers, rank, D] when has_probes, else empty slice.
    probes_f32: []f32,
    /// Dense per-(layer, component) multiplier [num_layers, rank]:
    /// effective alpha for layer L, component j is `alpha_eff * dir_layer_scales[L * rank + j]`
    /// (zero for unsteered/filtered layers so GPU kernels run unconditionally without branches).
    dir_layer_scales: []f32,
    /// Dense per-(layer, component) affine biases [num_layers, rank] (0.0 when absent).
    dir_layer_biases: []f32,
    /// Dense per-(layer, component) clamp thresholds [num_layers, rank] (>= 0.0).
    dir_layer_taus: []f32,
    /// Per-layer boolean indicating whether layer L has any active direction.
    layer_active: []bool,
    /// Canonical 128-layer bitmask (bit L in word L>>6 => layer L active).
    layer_mask_words: [2]u64,
    /// Non-fatal conformance warnings (e.g. derived_at != hook_point, ||w|| > 4).
    warnings: [][]u8,

    pub fn deinit(self: *SteeringPlan) void {
        if (self.derived_at) |d| self.allocator.free(d);
        self.allocator.free(self.dirs_f32);
        if (self.probes_f32.len > 0) self.allocator.free(self.probes_f32);
        self.allocator.free(self.dir_layer_scales);
        self.allocator.free(self.dir_layer_biases);
        self.allocator.free(self.dir_layer_taus);
        self.allocator.free(self.layer_active);
        for (self.warnings) |w| self.allocator.free(w);
        self.allocator.free(self.warnings);
    }

    pub fn layerDirs(self: *const SteeringPlan, layer: u32) []const f32 {
        const l: usize = @intCast(layer);
        const r: usize = @intCast(self.rank);
        const h: usize = @intCast(self.hidden_size);
        const start = l * r * h;
        return self.dirs_f32[start .. start + r * h];
    }

    pub fn layerProbes(self: *const SteeringPlan, layer: u32) []const f32 {
        if (!self.has_probes) return self.layerDirs(layer);
        const l: usize = @intCast(layer);
        const r: usize = @intCast(self.rank);
        const h: usize = @intCast(self.hidden_size);
        const start = l * r * h;
        return self.probes_f32[start .. start + r * h];
    }

    pub fn layerScales(self: *const SteeringPlan, layer: u32) []const f32 {
        const l: usize = @intCast(layer);
        const r: usize = @intCast(self.rank);
        const start = l * r;
        return self.dir_layer_scales[start .. start + r];
    }

    pub fn layerBiases(self: *const SteeringPlan, layer: u32) []const f32 {
        const l: usize = @intCast(layer);
        const r: usize = @intCast(self.rank);
        const start = l * r;
        return self.dir_layer_biases[start .. start + r];
    }

    pub fn layerTaus(self: *const SteeringPlan, layer: u32) []const f32 {
        const l: usize = @intCast(layer);
        const r: usize = @intCast(self.rank);
        const start = l * r;
        return self.dir_layer_taus[start .. start + r];
    }

    pub fn cacheSalt(self: *const SteeringPlan, alpha_eff: f32, req_layer_mask: ?[2]u64) u128 {
        if (alpha_eff == 0.0) return 0;
        const eff_mask: [2]u64 = if (req_layer_mask) |rm|
            .{ self.layer_mask_words[0] & rm[0], self.layer_mask_words[1] & rm[1] }
        else
            self.layer_mask_words;
        if ((eff_mask[0] | eff_mask[1]) == 0) return 0;

        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update(&self.static_salt_digest);
        var buf: [20]u8 = undefined;
        std.mem.writeInt(u64, buf[0..8], eff_mask[0], .little);
        std.mem.writeInt(u64, buf[8..16], eff_mask[1], .little);
        std.mem.writeInt(u32, buf[16..20], canonicalF32Bits(alpha_eff), .little);
        hasher.update(&buf);
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        const salt = std.mem.readInt(u128, digest[0..16], .little);
        return if (salt == 0) 1 else salt;
    }
};

pub inline fn canonicalF32Bits(v: f32) u32 {
    return if (v == 0.0) 0 else @bitCast(v);
}

const GgufValType = enum(u32) {
    u8_t = 0,
    i8_t = 1,
    u16_t = 2,
    i16_t = 3,
    u32_t = 4,
    i32_t = 5,
    f32_t = 6,
    bool_t = 7,
    string_t = 8,
    array_t = 9,
    u64_t = 10,
    i64_t = 11,
    f64_t = 12,
};

const Reader = struct {
    buf: []const u8,
    pos: usize = 0,

    fn ensure(self: *Reader, n: usize) !void {
        if (n > self.buf.len - self.pos) return error.UnexpectedEof;
    }

    fn readBytes(self: *Reader, n: usize) ![]const u8 {
        try self.ensure(n);
        const s = self.buf[self.pos .. self.pos + n];
        self.pos += n;
        return s;
    }

    fn readInt(self: *Reader, comptime T: type) !T {
        const sz = @sizeOf(T);
        const s = try self.readBytes(sz);
        return std.mem.readInt(T, s[0..sz], .little);
    }

    fn readF32(self: *Reader) !f32 {
        return @bitCast(try self.readInt(u32));
    }

    fn readStr(self: *Reader) ![]const u8 {
        const len_u64 = try self.readInt(u64);
        if (len_u64 > 16 * 1024 * 1024) return error.GgufStringTooLong;
        return try self.readBytes(@intCast(len_u64));
    }

    fn readBool(self: *Reader) !bool {
        const b = try self.readInt(u8);
        return switch (b) {
            0 => false,
            1 => true,
            else => error.InvalidGgufBool,
        };
    }

    fn skipType(self: *Reader, vt: GgufValType, depth: usize) !void {
        if (depth >= 32) return error.GgufNestingTooDeep;
        switch (vt) {
            .u8_t, .i8_t => _ = try self.readBytes(1),
            .bool_t => _ = try self.readBool(),
            .u16_t, .i16_t => _ = try self.readBytes(2),
            .u32_t, .i32_t, .f32_t => _ = try self.readBytes(4),
            .u64_t, .i64_t, .f64_t => _ = try self.readBytes(8),
            .string_t => _ = try self.readStr(),
            .array_t => {
                const raw_elem = try self.readInt(u32);
                const elem_vt = std.enums.fromInt(GgufValType, raw_elem) orelse return error.InvalidGgufValueType;
                const count = try self.readInt(u64);
                if (count > 64 * 1024 * 1024) return error.GgufArrayTooLarge;
                var i: u64 = 0;
                while (i < count) : (i += 1) {
                    try self.skipType(elem_vt, depth + 1);
                }
            },
        }
    }
};

const TensorKind = enum(u8) {
    direction = 0,
    probe = 1,
};

const TensorEntry = struct {
    kind: TensorKind,
    layer: u32,
    comp: u32,
    offset: u64,
};

fn parseLayerCompToken(prefix: []const u8, name: []const u8) !struct { layer: u32, comp: u32 } {
    if (!std.mem.startsWith(u8, name, prefix)) return error.GlpUnexpectedTensorName;
    const rest = name[prefix.len..];
    if (std.mem.indexOfScalar(u8, rest, '.')) |dot| {
        const l_str = rest[0..dot];
        const j_str = rest[dot + 1 ..];
        if (l_str.len == 0 or j_str.len == 0) return error.GlpUnexpectedTensorName;
        const l = std.fmt.parseInt(u32, l_str, 10) catch return error.GlpUnexpectedTensorName;
        const j = std.fmt.parseInt(u32, j_str, 10) catch return error.GlpUnexpectedTensorName;
        return .{ .layer = l, .comp = j };
    }
    if (rest.len == 0) return error.GlpUnexpectedTensorName;
    const l = std.fmt.parseInt(u32, rest, 10) catch return error.GlpUnexpectedTensorName;
    return .{ .layer = l, .comp = 0 };
}

fn parseTensorName(name: []const u8) !struct { kind: TensorKind, layer: u32, comp: u32 } {
    if (std.mem.startsWith(u8, name, "direction.")) {
        const p = try parseLayerCompToken("direction.", name);
        return .{ .kind = .direction, .layer = p.layer, .comp = p.comp };
    }
    if (std.mem.startsWith(u8, name, "probe.")) {
        const p = try parseLayerCompToken("probe.", name);
        return .{ .kind = .probe, .layer = p.layer, .comp = p.comp };
    }
    return error.GlpUnexpectedTensorName;
}

fn parseDirScales(allocator: std.mem.Allocator, s: []const u8, rank: u32) ![]f32 {
    const out = try allocator.alloc(f32, @intCast(rank));
    errdefer allocator.free(out);
    var it = std.mem.splitScalar(u8, std.mem.trim(u8, s, " \t\r\n"), ',');
    var idx: usize = 0;
    while (it.next()) |raw| {
        const tok = std.mem.trim(u8, raw, " \t\r\n");
        if (tok.len == 0) continue;
        if (idx >= out.len) return error.GlpInvalidDirScales;
        const val = std.fmt.parseFloat(f32, tok) catch return error.GlpInvalidDirScales;
        if (!std.math.isFinite(val)) return error.GlpInvalidDirScales;
        out[idx] = val;
        idx += 1;
    }
    if (idx != out.len) return error.GlpInvalidDirScales;
    return out;
}

fn applyLayerScales(s: []const u8, layer_mult: []f32) !void {
    const trimmed = std.mem.trim(u8, s, " \t\r\n");
    if (trimmed.len == 0) return;
    var it = std.mem.splitScalar(u8, trimmed, ',');
    while (it.next()) |raw| {
        const tok = std.mem.trim(u8, raw, " \t\r\n");
        if (tok.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, tok, ':') orelse return error.GlpInvalidLayerScales;
        const l = std.fmt.parseInt(u32, std.mem.trim(u8, tok[0..colon], " \t"), 10) catch return error.GlpInvalidLayerScales;
        const val = std.fmt.parseFloat(f32, std.mem.trim(u8, tok[colon + 1 ..], " \t")) catch return error.GlpInvalidLayerScales;
        if (!std.math.isFinite(val)) return error.GlpInvalidLayerScales;
        if (l >= layer_mult.len) return error.GlpLayerOutOfRange;
        layer_mult[l] = val;
    }
}

const LayerCompRule = enum {
    orientation_margin,
    layer_taus,
    layer_biases,
};

fn parseLayerCompValues(
    allocator: std.mem.Allocator,
    s: []const u8,
    rank: u32,
    layer_has_dir: []const bool,
    out_vals: ?[]f32,
    rule: LayerCompRule,
) !void {
    const trimmed = std.mem.trim(u8, s, " \t\r\n");
    if (trimmed.len == 0) return;
    const n_l = layer_has_dir.len;
    const n_r: usize = @intCast(rank);
    const seen = try allocator.alloc(bool, n_l * n_r);
    defer allocator.free(seen);
    @memset(seen, false);

    var it = std.mem.splitScalar(u8, trimmed, ',');
    while (it.next()) |raw| {
        const tok = std.mem.trim(u8, raw, " \t\r\n");
        if (tok.len == 0) {
            return switch (rule) {
                .orientation_margin => error.GlpInvalidOrientationMargin,
                .layer_taus => error.GlpInvalidClampTau,
                .layer_biases => error.GlpInvalidLayerBiases,
            };
        }
        const colon = std.mem.indexOfScalar(u8, tok, ':') orelse return switch (rule) {
            .orientation_margin => error.GlpInvalidOrientationMargin,
            .layer_taus => error.GlpInvalidClampTau,
            .layer_biases => error.GlpInvalidLayerBiases,
        };
        const lhs = std.mem.trim(u8, tok[0..colon], " \t");
        const rhs = std.mem.trim(u8, tok[colon + 1 ..], " \t");

        var l: u32 = 0;
        var j: u32 = 0;
        if (std.mem.indexOfScalar(u8, lhs, '.')) |dot| {
            const ls = lhs[0..dot];
            const js = lhs[dot + 1 ..];
            if (ls.len == 0 or js.len == 0) {
                return switch (rule) {
                    .orientation_margin => error.GlpInvalidOrientationMargin,
                    .layer_taus => error.GlpInvalidClampTau,
                    .layer_biases => error.GlpInvalidLayerBiases,
                };
            }
            l = std.fmt.parseInt(u32, ls, 10) catch return switch (rule) {
                .orientation_margin => error.GlpInvalidOrientationMargin,
                .layer_taus => error.GlpInvalidClampTau,
                .layer_biases => error.GlpInvalidLayerBiases,
            };
            j = std.fmt.parseInt(u32, js, 10) catch return switch (rule) {
                .orientation_margin => error.GlpInvalidOrientationMargin,
                .layer_taus => error.GlpInvalidClampTau,
                .layer_biases => error.GlpInvalidLayerBiases,
            };
        } else {
            if (rank > 1) {
                return switch (rule) {
                    .orientation_margin => error.GlpInvalidOrientationMargin,
                    .layer_taus => error.GlpInvalidClampTau,
                    .layer_biases => error.GlpInvalidLayerBiases,
                };
            }
            l = std.fmt.parseInt(u32, lhs, 10) catch return switch (rule) {
                .orientation_margin => error.GlpInvalidOrientationMargin,
                .layer_taus => error.GlpInvalidClampTau,
                .layer_biases => error.GlpInvalidLayerBiases,
            };
            j = 0;
        }

        const val = std.fmt.parseFloat(f32, rhs) catch return switch (rule) {
            .orientation_margin => error.GlpInvalidOrientationMargin,
            .layer_taus => error.GlpInvalidClampTau,
            .layer_biases => error.GlpInvalidLayerBiases,
        };
        if (!std.math.isFinite(val)) {
            return switch (rule) {
                .orientation_margin => error.GlpInvalidOrientationMargin,
                .layer_taus => error.GlpInvalidClampTau,
                .layer_biases => error.GlpInvalidLayerBiases,
            };
        }
        switch (rule) {
            .orientation_margin => if (val <= 0.0) return error.GlpInvalidOrientationMargin,
            .layer_taus => if (val < 0.0) return error.GlpInvalidClampTau,
            .layer_biases => {},
        }
        if (l >= n_l or !layer_has_dir[l] or j >= rank) {
            return switch (rule) {
                .orientation_margin => error.GlpInvalidOrientationMargin,
                .layer_taus => error.GlpInvalidClampTau,
                .layer_biases => error.GlpInvalidLayerBiases,
            };
        }
        const slot = @as(usize, l) * n_r + @as(usize, j);
        if (seen[slot]) {
            return switch (rule) {
                .orientation_margin => error.GlpInvalidOrientationMargin,
                .layer_taus => error.GlpInvalidClampTau,
                .layer_biases => error.GlpInvalidLayerBiases,
            };
        }
        seen[slot] = true;
        if (out_vals) |ov| ov[slot] = val;
    }

    if (n_r > 1 and (rule == .layer_taus or rule == .layer_biases)) {
        for (0..n_l) |l| {
            var cnt: usize = 0;
            for (0..n_r) |j| {
                if (seen[l * n_r + j]) cnt += 1;
            }
            if (cnt != 0 and cnt != n_r) {
                return if (rule == .layer_taus) error.GlpInvalidClampTau else error.GlpInvalidLayerBiases;
            }
        }
    }
}

fn verifyHexSha256(expected_hex: []const u8, actual_digest: [32]u8, comptime invalid_err: anyerror, comptime mismatch_err: anyerror) ![64]u8 {
    if (expected_hex.len != 64) return invalid_err;
    var lower_expected: [64]u8 = undefined;
    for (expected_hex, 0..) |c, ci| {
        if (!std.ascii.isHex(c)) return invalid_err;
        lower_expected[ci] = std.ascii.toLower(c);
    }
    const hex_digest = std.fmt.bytesToHex(actual_digest, .lower);
    if (!std.mem.eql(u8, &hex_digest, &lower_expected)) return mismatch_err;
    return hex_digest;
}

/// Parse a comma-separated layer filter spec (e.g. `"12-24"` or `"10,12,14-16"`) into a `[num_layers]bool` mask.
pub fn parseLayerFilter(allocator: std.mem.Allocator, spec: []const u8, num_layers: u32) ![]bool {
    if (num_layers == 0) return error.InvalidModelDimensions;
    const trimmed = std.mem.trim(u8, spec, " \t\r\n");
    if (trimmed.len == 0) return error.InvalidSteerLayers;

    const mask = try allocator.alloc(bool, @intCast(num_layers));
    errdefer allocator.free(mask);
    @memset(mask, false);

    var any = false;
    var it = std.mem.splitScalar(u8, trimmed, ',');
    while (it.next()) |raw| {
        const tok = std.mem.trim(u8, raw, " \t\r\n");
        if (tok.len == 0) return error.InvalidSteerLayers;
        if (std.mem.indexOfScalar(u8, tok, '-')) |dash| {
            const lo_s = std.mem.trim(u8, tok[0..dash], " \t");
            const hi_s = std.mem.trim(u8, tok[dash + 1 ..], " \t");
            if (lo_s.len == 0 or hi_s.len == 0) return error.InvalidSteerLayers;
            const lo = std.fmt.parseInt(u32, lo_s, 10) catch return error.InvalidSteerLayers;
            const hi = std.fmt.parseInt(u32, hi_s, 10) catch return error.InvalidSteerLayers;
            if (lo > hi or hi >= num_layers) return error.InvalidSteerLayers;
            for (lo .. hi + 1) |l| {
                mask[l] = true;
            }
            any = true;
        } else {
            const l = std.fmt.parseInt(u32, tok, 10) catch return error.InvalidSteerLayers;
            if (l >= num_layers) return error.InvalidSteerLayers;
            mask[l] = true;
            any = true;
        }
    }
    if (!any) return error.InvalidSteerLayers;
    return mask;
}

pub fn loadFromFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    opts: LoadOptions,
) !SteeringPlan {
    // GLP steering files are small rank-k dense f32 direction/probe GGUFs (64 MiB cap).
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024 * 1024));
    defer allocator.free(bytes);
    return try parseAndValidate(allocator, bytes, opts);
}

pub fn parseAndValidate(
    allocator: std.mem.Allocator,
    bytes: []const u8,
    opts: LoadOptions,
) !SteeringPlan {
    if (opts.num_layers == 0 or opts.hidden_size == 0) return error.InvalidModelDimensions;
    if (opts.num_layers > MAX_LAYERS) return error.GlpLayerIndexOutOfRange;
    if (opts.layer_filter) |lf| {
        if (lf.len != opts.num_layers) return error.InvalidLayerFilterLength;
    }

    var rd = Reader{ .buf = bytes };
    const magic = rd.readBytes(4) catch return error.InvalidGgufMagic;
    if (!std.mem.eql(u8, magic, "GGUF")) return error.InvalidGgufMagic;

    const version = try rd.readInt(u32);
    if (version != 3) return error.UnsupportedGgufVersion;

    const tensor_count_u64 = try rd.readInt(u64);
    const kv_count = try rd.readInt(u64);
    if (tensor_count_u64 > 65536 or kv_count > 65536) return error.InvalidGgufHeaderCounts;

    var alignment: usize = 32;
    var spec_version: u32 = 1;
    var mode_opt: ?[]const u8 = null;
    var hook_opt: ?[]const u8 = null;
    var derived_at_opt: ?[]const u8 = null;
    var sha_opt: ?[]const u8 = null;
    var probe_sha_opt: ?[]const u8 = null;
    var alpha_default: f32 = 1.0;
    var rank: u32 = 1;
    var orthonormal_seen = false;
    var orthonormal_val = false;
    var dir_scales_opt: ?[]const u8 = null;
    var layer_scales_opt: ?[]const u8 = null;
    var clamp_opt: ?[]const u8 = null;
    var orientation_margin_opt: ?[]const u8 = null;
    var orientation_margin_scalar: ?f32 = null;
    var clamp_tau_opt: ?f32 = null;
    var layer_taus_opt: ?[]const u8 = null;
    var stream_conv_opt: ?[]const u8 = null;
    var layer_biases_opt: ?[]const u8 = null;

    var kv_i: u64 = 0;
    while (kv_i < kv_count) : (kv_i += 1) {
        const key = try rd.readStr();
        const raw_vt = try rd.readInt(u32);
        const vt = std.enums.fromInt(GgufValType, raw_vt) orelse return error.InvalidGgufValueType;

        if (std.mem.eql(u8, key, "general.alignment")) {
            const al: u64 = switch (vt) {
                .u32_t => try rd.readInt(u32),
                .i32_t => blk: {
                    const v = try rd.readInt(i32);
                    if (v <= 0) return error.InvalidGgufAlignment;
                    break :blk @intCast(v);
                },
                .u64_t => try rd.readInt(u64),
                else => return error.InvalidGgufAlignment,
            };
            if (al == 0 or (al & (al - 1)) != 0 or al > 4096) return error.InvalidGgufAlignment;
            alignment = @intCast(al);
        } else if (std.mem.eql(u8, key, "glp.spec_version")) {
            spec_version = switch (vt) {
                .u32_t => try rd.readInt(u32),
                .i32_t => blk: {
                    const v = try rd.readInt(i32);
                    if (v < 0) return error.GlpUnsupportedSpecVersion;
                    break :blk @intCast(v);
                },
                .u64_t => blk: {
                    const v = try rd.readInt(u64);
                    if (v > 4) return error.GlpUnsupportedSpecVersion;
                    break :blk @intCast(v);
                },
                else => return error.GlpUnsupportedSpecVersion,
            };
        } else if (std.mem.eql(u8, key, "glp.mode")) {
            if (vt != .string_t) return error.GlpUnsupportedMode;
            mode_opt = try rd.readStr();
        } else if (std.mem.eql(u8, key, "glp.hook_point")) {
            if (vt != .string_t) return error.GlpUnsupportedHookPoint;
            hook_opt = try rd.readStr();
        } else if (std.mem.eql(u8, key, "glp.derived_at")) {
            if (vt != .string_t) {
                try rd.skipType(vt, 0);
            } else {
                derived_at_opt = try rd.readStr();
            }
        } else if (std.mem.eql(u8, key, "glp.content_sha256")) {
            if (vt != .string_t) return error.GlpInvalidContentSha256;
            sha_opt = try rd.readStr();
        } else if (std.mem.eql(u8, key, "glp.probe_sha256")) {
            if (vt != .string_t) return error.GlpInvalidProbeSha256;
            probe_sha_opt = try rd.readStr();
        } else if (std.mem.eql(u8, key, "glp.alpha_default")) {
            alpha_default = switch (vt) {
                .f32_t => try rd.readF32(),
                .f64_t => @floatCast(@as(f64, @bitCast(try rd.readInt(u64)))),
                else => return error.GlpInvalidAlphaDefault,
            };
            if (!std.math.isFinite(alpha_default)) return error.GlpInvalidAlphaDefault;
        } else if (std.mem.eql(u8, key, "glp.rank")) {
            rank = switch (vt) {
                .u32_t => try rd.readInt(u32),
                .i32_t => blk: {
                    const v = try rd.readInt(i32);
                    if (v <= 0) return error.GlpInvalidRank;
                    break :blk @intCast(v);
                },
                else => return error.GlpInvalidRank,
            };
            if (rank == 0 or rank > MAX_RANK) return error.GlpInvalidRank;
        } else if (std.mem.eql(u8, key, "glp.orthonormal")) {
            if (vt != .bool_t) return error.GlpInvalidOrthonormalFlag;
            orthonormal_seen = true;
            orthonormal_val = rd.readBool() catch return error.GlpInvalidOrthonormalFlag;
        } else if (std.mem.eql(u8, key, "glp.dir_scales")) {
            if (vt != .string_t) return error.GlpInvalidDirScales;
            dir_scales_opt = try rd.readStr();
        } else if (std.mem.eql(u8, key, "glp.layer_scales")) {
            if (vt != .string_t) return error.GlpInvalidLayerScales;
            layer_scales_opt = try rd.readStr();
        } else if (std.mem.eql(u8, key, "glp.clamp")) {
            if (vt != .string_t) return error.GlpUnsupportedClamp;
            clamp_opt = try rd.readStr();
        } else if (std.mem.eql(u8, key, "glp.orientation_margin")) {
            switch (vt) {
                .string_t => orientation_margin_opt = try rd.readStr(),
                .f32_t => {
                    const ov = try rd.readF32();
                    if (!std.math.isFinite(ov) or ov <= 0.0) return error.GlpInvalidOrientationMargin;
                    orientation_margin_scalar = ov;
                },
                .f64_t => {
                    const ov: f32 = @floatCast(@as(f64, @bitCast(try rd.readInt(u64))));
                    if (!std.math.isFinite(ov) or ov <= 0.0) return error.GlpInvalidOrientationMargin;
                    orientation_margin_scalar = ov;
                },
                else => return error.GlpInvalidOrientationMargin,
            }
        } else if (std.mem.eql(u8, key, "glp.clamp_tau")) {
            const tv: f32 = switch (vt) {
                .f32_t => try rd.readF32(),
                .f64_t => @floatCast(@as(f64, @bitCast(try rd.readInt(u64)))),
                else => return error.GlpInvalidClampTau,
            };
            if (!std.math.isFinite(tv) or tv < 0.0) return error.GlpInvalidClampTau;
            clamp_tau_opt = tv;
        } else if (std.mem.eql(u8, key, "glp.layer_taus")) {
            if (vt != .string_t) return error.GlpInvalidClampTau;
            layer_taus_opt = try rd.readStr();
        } else if (std.mem.eql(u8, key, "glp.stream_convention")) {
            if (vt != .string_t) return error.GlpUnsupportedStreamConvention;
            stream_conv_opt = try rd.readStr();
        } else if (std.mem.eql(u8, key, "glp.layer_biases")) {
            if (vt != .string_t) return error.GlpInvalidLayerBiases;
            layer_biases_opt = try rd.readStr();
        } else {
            // Optional provenance and informational keys (glp.dose_cos, glp.resid_norm_median, etc.)
            try rd.skipType(vt, 0);
        }
    }

    // Rule 1-2: mode validation (absent -> add; unknown -> fatal, never fallback)
    const mode: Mode = if (mode_opt) |ms| blk: {
        if (std.mem.eql(u8, ms, "add")) break :blk .add;
        if (std.mem.eql(u8, ms, "project")) break :blk .project;
        return error.GlpUnsupportedMode;
    } else .add;

    // spec_version 1..4 validation and feature gates
    if (spec_version == 0 or spec_version > 4) return error.GlpUnsupportedSpecVersion;
    if (spec_version == 1 and (rank > 1 or dir_scales_opt != null or layer_scales_opt != null)) {
        return error.GlpFeatureRequiresSpecV2;
    }
    const has_v4_kv = (clamp_opt != null or orientation_margin_opt != null or orientation_margin_scalar != null or clamp_tau_opt != null or
        layer_taus_opt != null or stream_conv_opt != null or layer_biases_opt != null or probe_sha_opt != null);
    if (spec_version < 4 and has_v4_kv) {
        return error.GlpFeatureRequiresSpecV4;
    }

    // v4 clamp, biases, and stream_convention parsing
    const clamp: Clamp = if (clamp_opt) |cs| try Clamp.fromStr(cs) else .none;
    if (clamp == .relu and mode != .project) return error.GlpClampRequiresProjectMode;
    if (layer_biases_opt != null and mode != .project) return error.GlpInvalidLayerBiases;
    const explicit_stream_conv: ?StreamConvention = if (stream_conv_opt) |scs|
        try StreamConvention.fromStr(scs)
    else
        null;

    // hook_point validation: v3+ omitted glp.hook_point honors the model table default;
    // v1/v2 predate hc_fold_pre_engram and stay on residual_stream_post_layer when omitted.
    const hook_point: HookPoint = if (hook_opt) |hs|
        try HookPoint.fromStr(hs)
    else if (opts.default_hook_point == .hc_fold_pre_engram and spec_version < 3)
        .residual_stream_post_layer
    else
        opts.default_hook_point;
    if (hook_point == .hc_fold_pre_engram) {
        if (spec_version < 3) return error.GlpHookRequiresSpecV3;
        if (!opts.is_hc_model) return error.GlpHookUnsupportedForModel;
        if (!opts.supports_companion_attn_writer) return error.GlpCannotArmCompanionWriter;
        if (explicit_stream_conv) |sc| {
            if (sc == .concat) return error.GlpCannotArmCompanionWriter;
        }
    }
    if (opts.supported_hooks_mask) |mask| {
        if ((mask & hook_point.bit()) == 0 and hook_point != opts.default_hook_point and !opts.allow_hook_mismatch) {
            return error.GlpHookUnsupportedForModel;
        }
    }
    if (opts.expected_hook_point) |exp_hp| {
        if (hook_point != exp_hp and !opts.allow_hook_mismatch) {
            return error.GlpHookPointMismatch;
        }
    }

    // orthonormal required for rank > 1
    if (rank > 1) {
        if (!orthonormal_seen or !orthonormal_val) return error.GlpOrthonormalFlagRequired;
    }

    var warnings_list: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (warnings_list.items) |w| allocator.free(w);
        warnings_list.deinit(allocator);
    }

    if (derived_at_opt) |da| {
        if (!std.mem.eql(u8, da, hook_point.asStr())) {
            const msg = try std.fmt.allocPrint(
                allocator,
                "glp.derived_at ({s}) differs from glp.hook_point ({s})",
                .{ da, hook_point.asStr() },
            );
            errdefer allocator.free(msg);
            try warnings_list.append(allocator, msg);
        }
    }

    if (clamp == .relu and orientation_margin_opt == null and orientation_margin_scalar == null) {
        const msg = try allocator.dupe(u8, "glp.clamp=relu without glp.orientation_margin; reader cannot verify row sign from tensors alone");
        errdefer allocator.free(msg);
        try warnings_list.append(allocator, msg);
    }

    const eff_hc: u32 = @max(@as(u32, 1), opts.hc_count);
    const site_is_stream = (hook_point == .residual_stream_post_layer or hook_point == .hc_fold_pre_engram);
    const site_hc: u32 = if (site_is_stream) eff_hc else 1;

    const tensor_count: usize = @intCast(tensor_count_u64);
    const entries = try allocator.alloc(TensorEntry, tensor_count);
    defer allocator.free(entries);

    var plan_hidden_size: u32 = opts.hidden_size;
    var resolved_stream_conv: StreamConvention = explicit_stream_conv orelse
        if (site_hc > 1) .mean else .single;
    var any_probe = false;
    var t_i: usize = 0;
    while (t_i < tensor_count) : (t_i += 1) {
        const name = try rd.readStr();
        const n_dims = try rd.readInt(u32);
        if (n_dims != 1) return error.GlpInvalidTensorRank;
        const d0 = try rd.readInt(u64);
        if (t_i == 0) {
            if (explicit_stream_conv) |sc| {
                const expected_w: u64 = switch (sc) {
                    .concat => if (site_is_stream) @as(u64, opts.hidden_size) * @as(u64, site_hc) else @as(u64, opts.hidden_size),
                    .single, .mean, .per_stream => @as(u64, opts.hidden_size),
                };
                if (sc == .concat and !site_is_stream and eff_hc > 1) return error.GlpUnsupportedStreamConvention;
                if (d0 != expected_w) return error.GlpHiddenSizeMismatch;
                plan_hidden_size = @intCast(expected_w);
                resolved_stream_conv = sc;
            } else if (spec_version >= 4) {
                if (d0 != opts.hidden_size) return error.GlpStreamConventionRequired;
                plan_hidden_size = opts.hidden_size;
                resolved_stream_conv = if (site_hc > 1) .mean else .single;
            } else {
                if (hook_point == .residual_stream_post_layer and opts.is_hc_model and eff_hc > 1 and
                    d0 == @as(u64, opts.hidden_size) * @as(u64, eff_hc))
                {
                    plan_hidden_size = @intCast(d0);
                    resolved_stream_conv = .concat;
                } else {
                    if (d0 != opts.hidden_size) return error.GlpHiddenSizeMismatch;
                    plan_hidden_size = opts.hidden_size;
                    resolved_stream_conv = if (site_hc > 1) .mean else .single;
                }
            }
        } else {
            if (d0 != plan_hidden_size) return error.GlpHiddenSizeMismatch;
        }

        const ggml_type = try rd.readInt(u32);
        if (ggml_type != 0) return error.GlpUnsupportedTensorDtype; // 0 == GGML_TYPE_F32
        const off = try rd.readInt(u64);
        if ((off % alignment) != 0) return error.GlpMisalignedTensorOffset;

        const parsed = try parseTensorName(name);
        if (parsed.kind == .probe) {
            if (spec_version < 4) return error.GlpFeatureRequiresSpecV4;
            if (mode != .project) return error.GlpProbeRequiresProjectMode;
            any_probe = true;
        }
        if (parsed.layer >= opts.num_layers) return error.GlpLayerOutOfRange;
        if (parsed.comp >= rank) return error.GlpComponentOutOfRange;
        // Reject direction.0 / probe.0 unless hook_point == residual_stream_post_layer (or explicit allow_hook_mismatch opt-in)
        if (parsed.layer == 0 and hook_point != .residual_stream_post_layer) {
            if (!opts.allow_hook_mismatch) {
                return error.GlpLayer0ForbiddenForHook;
            }
            if (parsed.kind == .direction) {
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "direction.0 allowed via --steer-allow-hook-mismatch for hook_point ({s})",
                    .{hook_point.asStr()},
                );
                errdefer allocator.free(msg);
                try warnings_list.append(allocator, msg);
            }
        }

        entries[t_i] = .{
            .kind = parsed.kind,
            .layer = parsed.layer,
            .comp = parsed.comp,
            .offset = off,
        };
    }

    if (tensor_count == 0 and explicit_stream_conv == .concat and !site_is_stream and eff_hc > 1) {
        return error.GlpUnsupportedStreamConvention;
    }

    if (!any_probe and probe_sha_opt != null) {
        return error.GlpOrphanProbeSha256;
    }

    const data_start = std.mem.alignForward(usize, rd.pos, alignment);
    if (data_start > bytes.len) return error.UnexpectedEof;
    const tensor_data = bytes[data_start..];

    const n_l: usize = @intCast(opts.num_layers);
    const n_r: usize = @intCast(rank);
    const n_h: usize = @intCast(plan_hidden_size);

    const dir_present = try allocator.alloc(bool, n_l * n_r);
    defer allocator.free(dir_present);
    @memset(dir_present, false);

    const dir_offsets = try allocator.alloc(u64, n_l * n_r);
    defer allocator.free(dir_offsets);
    @memset(dir_offsets, 0);

    const probe_present = try allocator.alloc(bool, n_l * n_r);
    defer allocator.free(probe_present);
    @memset(probe_present, false);

    const probe_offsets = try allocator.alloc(u64, n_l * n_r);
    defer allocator.free(probe_offsets);
    @memset(probe_offsets, 0);

    const tensor_byte_len = n_h * @sizeOf(f32);
    for (entries) |ent| {
        if (ent.offset > tensor_data.len or tensor_byte_len > tensor_data.len - ent.offset) {
            return error.UnexpectedEof;
        }
        const slot = @as(usize, ent.layer) * n_r + @as(usize, ent.comp);
        switch (ent.kind) {
            .direction => {
                if (dir_present[slot]) return error.GlpDuplicateTensor;
                dir_present[slot] = true;
                dir_offsets[slot] = ent.offset;
            },
            .probe => {
                if (probe_present[slot]) return error.GlpDuplicateTensor;
                probe_present[slot] = true;
                probe_offsets[slot] = ent.offset;
            },
        }
    }

    if (any_probe) {
        for (0..n_l * n_r) |slot| {
            if (probe_present[slot] != dir_present[slot]) {
                return error.GlpProbeParityMismatch;
            }
        }
    }

    // Always compute canonical grouped content SHA256 (even if glp.content_sha256 is absent)
    var content_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    for (0..n_l * n_r) |slot| {
        if (!dir_present[slot]) continue;
        const off: usize = @intCast(dir_offsets[slot]);
        content_hasher.update(tensor_data[off .. off + tensor_byte_len]);
    }
    var probe_digest: [32]u8 = @splat(0);
    if (any_probe) {
        var probe_hasher = std.crypto.hash.sha2.Sha256.init(.{});
        for (0..n_l * n_r) |slot| {
            if (!probe_present[slot]) continue;
            const off: usize = @intCast(probe_offsets[slot]);
            const slice = tensor_data[off .. off + tensor_byte_len];
            content_hasher.update(slice);
            probe_hasher.update(slice);
        }
        probe_hasher.final(&probe_digest);
    }
    var computed_payload_sha256: [32]u8 = undefined;
    content_hasher.final(&computed_payload_sha256);

    const sha_out: ?[64]u8 = if (sha_opt) |sha_str|
        try verifyHexSha256(sha_str, computed_payload_sha256, error.GlpInvalidContentSha256, error.GlpContentSha256Mismatch)
    else
        null;

    const probe_sha_out: ?[64]u8 = if (probe_sha_opt) |psha_str|
        try verifyHexSha256(psha_str, probe_digest, error.GlpInvalidProbeSha256, error.GlpProbeSha256Mismatch)
    else
        null;

    const dirs_f32 = try allocator.alloc(f32, n_l * n_r * n_h);
    errdefer allocator.free(dirs_f32);
    @memset(dirs_f32, 0.0);

    for (0..n_l * n_r) |slot| {
        if (!dir_present[slot]) continue;
        const off: usize = @intCast(dir_offsets[slot]);
        const src = tensor_data[off .. off + tensor_byte_len];
        const dst = dirs_f32[slot * n_h .. (slot + 1) * n_h];
        for (0..n_h) |hi| {
            const bits = std.mem.readInt(u32, src[hi * 4 ..][0..4], .little);
            const v: f32 = @bitCast(bits);
            if (!std.math.isFinite(v)) return error.GlpNonFiniteTensorValue;
            dst[hi] = v;
        }
    }

    const probes_f32: []f32 = if (any_probe) blk: {
        const pbuf = try allocator.alloc(f32, n_l * n_r * n_h);
        errdefer allocator.free(pbuf);
        @memset(pbuf, 0.0);
        for (0..n_l * n_r) |slot| {
            if (!probe_present[slot]) continue;
            const off: usize = @intCast(probe_offsets[slot]);
            const src = tensor_data[off .. off + tensor_byte_len];
            const dst = pbuf[slot * n_h .. (slot + 1) * n_h];
            for (0..n_h) |hi| {
                const bits = std.mem.readInt(u32, src[hi * 4 ..][0..4], .little);
                const v: f32 = @bitCast(bits);
                if (!std.math.isFinite(v)) return error.GlpNonFiniteTensorValue;
                dst[hi] = v;
            }
        }
        break :blk pbuf;
    } else &.{};
    errdefer if (probes_f32.len > 0) allocator.free(probes_f32);

    const layer_has_dir = try allocator.alloc(bool, n_l);
    defer allocator.free(layer_has_dir);
    @memset(layer_has_dir, false);

    const layer_active = try allocator.alloc(bool, n_l);
    errdefer allocator.free(layer_active);
    @memset(layer_active, false);

    for (0..n_l) |l| {
        var count_present: usize = 0;
        for (0..n_r) |c| {
            if (dir_present[l * n_r + c]) count_present += 1;
        }
        if (count_present == 0) continue;
        if (count_present != n_r) return error.GlpMissingRankComponent;
        layer_has_dir[l] = true;

        // Validate orthonormality on rank > 1 and unit norm on rank-1 project in f64
        if (n_r > 1 or mode == .project) {
            for (0..n_r) |i| {
                const di = dirs_f32[(l * n_r + i) * n_h .. (l * n_r + i + 1) * n_h];
                for (i..n_r) |j| {
                    const dj = dirs_f32[(l * n_r + j) * n_h .. (l * n_r + j + 1) * n_h];
                    var dot: f64 = 0.0;
                    for (0..n_h) |hi| {
                        dot += @as(f64, di[hi]) * @as(f64, dj[hi]);
                    }
                    const target: f64 = if (i == j) 1.0 else 0.0;
                    if (@abs(dot - target) > 1.0e-3) {
                        return error.GlpNonOrthonormalBasis;
                    }
                }
            }
        }

        // Validate oblique read probes: non-zero norm, gain warning ||w|| > 4, and max|W V^T - I| <= 1e-3 in f64
        if (any_probe) {
            for (0..n_r) |i| {
                const wi = probes_f32[(l * n_r + i) * n_h .. (l * n_r + i + 1) * n_h];
                var norm_sq: f64 = 0.0;
                for (0..n_h) |hi| {
                    const wv = @as(f64, wi[hi]);
                    norm_sq += wv * wv;
                }
                const norm2 = @sqrt(norm_sq);
                if (norm2 == 0.0) return error.GlpNonBiorthogonalProbes;
                if (norm2 > 4.0) {
                    const msg = try std.fmt.allocPrint(
                        allocator,
                        "probe.{d}.{d} L2 norm ({d:.3}) exceeds 4.0 (high oblique gain)",
                        .{ l, i, norm2 },
                    );
                    errdefer allocator.free(msg);
                    try warnings_list.append(allocator, msg);
                }
                for (0..n_r) |j| {
                    const vj = dirs_f32[(l * n_r + j) * n_h .. (l * n_r + j + 1) * n_h];
                    var dot: f64 = 0.0;
                    for (0..n_h) |hi| {
                        dot += @as(f64, wi[hi]) * @as(f64, vj[hi]);
                    }
                    const target: f64 = if (i == j) 1.0 else 0.0;
                    if (@abs(dot - target) > 1.0e-3) {
                        return error.GlpNonBiorthogonalProbes;
                    }
                }
            }
        }

        layer_active[l] = if (opts.layer_filter) |lf| lf[l] else true;
    }

    if (orientation_margin_opt) |om_str| {
        try parseLayerCompValues(allocator, om_str, rank, layer_has_dir, null, .orientation_margin);
    }

    const dir_scales = if (dir_scales_opt) |ds|
        try parseDirScales(allocator, ds, rank)
    else blk: {
        const s = try allocator.alloc(f32, n_r);
        @memset(s, 1.0);
        break :blk s;
    };
    defer allocator.free(dir_scales);

    const layer_mult = try allocator.alloc(f32, n_l);
    defer allocator.free(layer_mult);
    @memset(layer_mult, 1.0);
    if (layer_scales_opt) |ls| {
        try applyLayerScales(ls, layer_mult);
    }

    const dir_layer_scales = try allocator.alloc(f32, n_l * n_r);
    errdefer allocator.free(dir_layer_scales);

    const dir_layer_biases = try allocator.alloc(f32, n_l * n_r);
    errdefer allocator.free(dir_layer_biases);
    @memset(dir_layer_biases, 0.0);
    if (layer_biases_opt) |lb_str| {
        try parseLayerCompValues(allocator, lb_str, rank, layer_has_dir, dir_layer_biases, .layer_biases);
    }

    const clamp_tau_default: f32 = clamp_tau_opt orelse 0.0;
    const dir_layer_taus = try allocator.alloc(f32, n_l * n_r);
    errdefer allocator.free(dir_layer_taus);
    @memset(dir_layer_taus, clamp_tau_default);
    if (layer_taus_opt) |lt_str| {
        try parseLayerCompValues(allocator, lt_str, rank, layer_has_dir, dir_layer_taus, .layer_taus);
    }

    var layer_mask_words: [2]u64 = .{ 0, 0 };
    for (0..n_l) |l| {
        const active_l = layer_active[l];
        if (active_l) {
            layer_mask_words[l >> 6] |= (@as(u64, 1) << @intCast(l & 63));
        }
        for (0..n_r) |j| {
            if (active_l) {
                const combined = dir_scales[j] * layer_mult[l];
                if (!std.math.isFinite(combined)) return error.GlpNonFiniteScale;
                dir_layer_scales[l * n_r + j] = combined;
            } else {
                dir_layer_scales[l * n_r + j] = 0.0;
                dir_layer_biases[l * n_r + j] = 0.0;
                dir_layer_taus[l * n_r + j] = 0.0;
            }
        }
        if (!active_l) {
            @memset(dirs_f32[l * n_r * n_h .. (l + 1) * n_r * n_h], 0.0);
            if (any_probe) {
                @memset(probes_f32[l * n_r * n_h .. (l + 1) * n_r * n_h], 0.0);
            }
        }
    }

    // Compute canonical static steering identity hash (everything except per-request alpha & layer_mask)
    var static_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    static_hasher.update("hix2.glp.static_salt.v1");
    var hdr_buf: [40]u8 = undefined;
    std.mem.writeInt(u32, hdr_buf[0..4], spec_version, .little);
    std.mem.writeInt(u32, hdr_buf[4..8], @intFromEnum(mode), .little);
    std.mem.writeInt(u32, hdr_buf[8..12], @intFromEnum(hook_point), .little);
    std.mem.writeInt(u32, hdr_buf[12..16], @intFromEnum(clamp), .little);
    std.mem.writeInt(u32, hdr_buf[16..20], @intFromEnum(resolved_stream_conv), .little);
    std.mem.writeInt(u32, hdr_buf[20..24], canonicalF32Bits(clamp_tau_default), .little);
    std.mem.writeInt(u32, hdr_buf[24..28], rank, .little);
    std.mem.writeInt(u32, hdr_buf[28..32], plan_hidden_size, .little);
    std.mem.writeInt(u32, hdr_buf[32..36], opts.hidden_size, .little);
    std.mem.writeInt(u32, hdr_buf[36..40], eff_hc, .little);
    static_hasher.update(&hdr_buf);
    static_hasher.update(&computed_payload_sha256);

    for (0..n_l) |l| {
        for (0..n_r) |j| {
            const slot = l * n_r + j;
            if (dir_present[slot]) {
                var coord: [9]u8 = undefined;
                coord[0] = @intFromEnum(TensorKind.direction);
                std.mem.writeInt(u32, coord[1..5], @intCast(l), .little);
                std.mem.writeInt(u32, coord[5..9], @intCast(j), .little);
                static_hasher.update(&coord);
            }
        }
    }
    if (any_probe) {
        for (0..n_l) |l| {
            for (0..n_r) |j| {
                const slot = l * n_r + j;
                if (probe_present[slot]) {
                    var coord: [9]u8 = undefined;
                    coord[0] = @intFromEnum(TensorKind.probe);
                    std.mem.writeInt(u32, coord[1..5], @intCast(l), .little);
                    std.mem.writeInt(u32, coord[5..9], @intCast(j), .little);
                    static_hasher.update(&coord);
                }
            }
        }
    }
    for (0..n_l) |l| {
        if (!layer_active[l]) continue;
        for (0..n_r) |j| {
            const slot = l * n_r + j;
            var pbuf: [12]u8 = undefined;
            std.mem.writeInt(u32, pbuf[0..4], canonicalF32Bits(dir_layer_scales[slot]), .little);
            std.mem.writeInt(u32, pbuf[4..8], canonicalF32Bits(dir_layer_biases[slot]), .little);
            std.mem.writeInt(u32, pbuf[8..12], canonicalF32Bits(dir_layer_taus[slot]), .little);
            static_hasher.update(&pbuf);
        }
    }
    var static_salt_digest: [32]u8 = undefined;
    static_hasher.final(&static_salt_digest);

    const derived_copy: ?[]u8 = if (derived_at_opt) |da|
        try allocator.dupe(u8, da)
    else
        null;
    errdefer if (derived_copy) |dc| allocator.free(dc);

    return .{
        .allocator = allocator,
        .spec_version = spec_version,
        .mode = mode,
        .hook_point = hook_point,
        .clamp = clamp,
        .stream_conv = resolved_stream_conv,
        .derived_at = derived_copy,
        .content_sha256 = sha_out,
        .probe_sha256 = probe_sha_out,
        .computed_payload_sha256 = computed_payload_sha256,
        .static_salt_digest = static_salt_digest,
        .alpha_default = alpha_default,
        .clamp_tau_default = clamp_tau_default,
        .rank = rank,
        .orthonormal = orthonormal_val,
        .has_probes = any_probe,
        .has_biases = (layer_biases_opt != null),
        .has_taus = (clamp_tau_opt != null or layer_taus_opt != null),
        .num_layers = opts.num_layers,
        .hidden_size = plan_hidden_size,
        .model_hidden_size = opts.hidden_size,
        .hc_count = eff_hc,
        .dirs_f32 = dirs_f32,
        .probes_f32 = probes_f32,
        .dir_layer_scales = dir_layer_scales,
        .dir_layer_biases = dir_layer_biases,
        .dir_layer_taus = dir_layer_taus,
        .layer_active = layer_active,
        .layer_mask_words = layer_mask_words,
        .warnings = try warnings_list.toOwnedSlice(allocator),
    };
}

inline fn evalClampF64(z: f64, tau: f64, clamp_mode: Clamp) f64 {
    return switch (clamp_mode) {
        .none => z,
        .relu => @max(0.0, z - tau),
    };
}

/// CPU `f64` reference implementation matching the weightle.ss GLP v1–v4 arithmetic
/// across single-stream and multi-copy streams (`single`, `mean`, `per_stream`, `concat`).
pub fn applySteerHostStreams(
    plan: *const SteeringPlan,
    layer: u32,
    alpha_eff: f32,
    hc_count: u32,
    vec: []f32,
) void {
    const d_len: usize = @intCast(plan.hidden_size);
    const hc: usize = @intCast(@max(@as(u32, 1), hc_count));
    const expected_len: usize = if (plan.stream_conv == .concat) d_len else d_len * hc;
    std.debug.assert(vec.len == expected_len);
    const l_idx: usize = @intCast(layer);
    if (!plan.layer_active[l_idx] or alpha_eff == 0.0) return;

    const r: usize = @intCast(plan.rank);
    const dirs = plan.layerDirs(layer);
    const probes = plan.layerProbes(layer);
    const scales = plan.layerScales(layer);
    const biases = plan.layerBiases(layer);
    const taus = plan.layerTaus(layer);

    switch (plan.mode) {
        .add => {
            const write_hc: usize = if (plan.stream_conv == .single or plan.stream_conv == .concat) 1 else hc;
            for (0..write_hc) |c| {
                const row = vec[c * d_len .. (c + 1) * d_len];
                for (0..r) |j| {
                    const eff = alpha_eff * scales[j];
                    if (eff == 0.0) continue;
                    const d = dirs[j * d_len .. (j + 1) * d_len];
                    for (0..d_len) |hi| {
                        row[hi] += eff * d[hi];
                    }
                }
            }
        },
        .project => {
            switch (plan.stream_conv) {
                .single, .concat => {
                    var coeffs: [MAX_RANK]f64 = undefined;
                    const row = vec[0..d_len];
                    for (0..r) |j| {
                        const w_j = probes[j * d_len .. (j + 1) * d_len];
                        var dot: f64 = 0.0;
                        for (0..d_len) |hi| {
                            dot += @as(f64, row[hi]) * @as(f64, w_j[hi]);
                        }
                        const z = dot - @as(f64, biases[j]);
                        const phi = evalClampF64(z, @as(f64, taus[j]), plan.clamp);
                        coeffs[j] = @as(f64, alpha_eff) * @as(f64, scales[j]) * phi;
                    }
                    for (0..d_len) |hi| {
                        var delta: f64 = 0.0;
                        for (0..r) |j| {
                            if (coeffs[j] == 0.0) continue;
                            delta += coeffs[j] * @as(f64, dirs[j * d_len + hi]);
                        }
                        if (delta != 0.0) row[hi] = @floatCast(@as(f64, row[hi]) - delta);
                    }
                },
                .mean => {
                    var coeffs: [MAX_RANK]f64 = undefined;
                    const inv_hc: f64 = 1.0 / @as(f64, @floatFromInt(hc));
                    for (0..r) |j| {
                        const w_j = probes[j * d_len .. (j + 1) * d_len];
                        var dot: f64 = 0.0;
                        for (0..d_len) |hi| {
                            var ms: f64 = 0.0;
                            for (0..hc) |c| {
                                ms += @as(f64, vec[c * d_len + hi]);
                            }
                            dot += (inv_hc * ms) * @as(f64, w_j[hi]);
                        }
                        const z = dot - @as(f64, biases[j]);
                        const phi = evalClampF64(z, @as(f64, taus[j]), plan.clamp);
                        coeffs[j] = @as(f64, alpha_eff) * @as(f64, scales[j]) * phi;
                    }
                    for (0..d_len) |hi| {
                        var delta: f64 = 0.0;
                        for (0..r) |j| {
                            if (coeffs[j] == 0.0) continue;
                            delta += coeffs[j] * @as(f64, dirs[j * d_len + hi]);
                        }
                        if (delta != 0.0) {
                            for (0..hc) |c| {
                                const idx = c * d_len + hi;
                                vec[idx] = @floatCast(@as(f64, vec[idx]) - delta);
                            }
                        }
                    }
                },
                .per_stream => {
                    for (0..hc) |c| {
                        const row = vec[c * d_len .. (c + 1) * d_len];
                        var coeffs: [MAX_RANK]f64 = undefined;
                        for (0..r) |j| {
                            const w_j = probes[j * d_len .. (j + 1) * d_len];
                            var dot: f64 = 0.0;
                            for (0..d_len) |hi| {
                                dot += @as(f64, row[hi]) * @as(f64, w_j[hi]);
                            }
                            const z = dot - @as(f64, biases[j]);
                            const phi = evalClampF64(z, @as(f64, taus[j]), plan.clamp);
                            coeffs[j] = @as(f64, alpha_eff) * @as(f64, scales[j]) * phi;
                        }
                        for (0..d_len) |hi| {
                            var delta: f64 = 0.0;
                            for (0..r) |j| {
                                if (coeffs[j] == 0.0) continue;
                                delta += coeffs[j] * @as(f64, dirs[j * d_len + hi]);
                            }
                            if (delta != 0.0) row[hi] = @floatCast(@as(f64, row[hi]) - delta);
                        }
                    }
                },
            }
        },
    }
}

/// CPU reference implementation matching the weightle.ss GLP arithmetic for layer L.
pub fn applySteerHost(
    plan: *const SteeringPlan,
    layer: u32,
    alpha_eff: f32,
    vec: []f32,
) void {
    const hc: u32 = if (plan.stream_conv == .concat)
        1
    else
        @intCast(@max(@as(usize, 1), vec.len / @as(usize, plan.hidden_size)));
    applySteerHostStreams(plan, layer, alpha_eff, hc, vec);
}

// ------------------------- Synthetic GGUF Test Builder -------------------------

pub const test_helpers = if (@import("builtin").is_test) struct {
    pub const KvEntry = TestKvEntry;
    pub const Tensor = TestTensor;
    pub const buildGguf = buildTestGguf;
} else struct {};

const TestKv = union(enum) {
    str: []const u8,
    u32_v: u32,
    f32_v: f32,
    bool_v: bool,
};

const TestKvEntry = struct {
    key: []const u8,
    val: TestKv,
};

const TestTensor = struct {
    name: []const u8,
    data: []const f32,
};

fn appendInt(list: *std.ArrayListUnmanaged(u8), alloc: std.mem.Allocator, comptime T: type, v: T) !void {
    var buf: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &buf, v, .little);
    try list.appendSlice(alloc, &buf);
}

fn appendGgufStr(list: *std.ArrayListUnmanaged(u8), alloc: std.mem.Allocator, s: []const u8) !void {
    try appendInt(list, alloc, u64, @intCast(s.len));
    try list.appendSlice(alloc, s);
}

fn buildTestGguf(
    alloc: std.mem.Allocator,
    kvs: []const TestKvEntry,
    tensors: []const TestTensor,
    add_valid_sha256: bool,
) ![]u8 {
    var data_blob: std.ArrayListUnmanaged(u8) = .empty;
    defer data_blob.deinit(alloc);

    const offsets = try alloc.alloc(u64, tensors.len);
    defer alloc.free(offsets);

    for (tensors, 0..) |t, ti| {
        // 32-byte align tensor payload offsets
        while ((data_blob.items.len % 32) != 0) try data_blob.append(alloc, 0);
        offsets[ti] = @intCast(data_blob.items.len);
        for (t.data) |f| {
            try appendInt(&data_blob, alloc, u32, @bitCast(f));
        }
    }

    var sha_hex: [64]u8 = undefined;
    if (add_valid_sha256) {
        const CanonItem = struct {
            kind: u8,
            layer: u32,
            comp: u32,
            data: []const f32,
        };
        const items = try alloc.alloc(CanonItem, tensors.len);
        defer alloc.free(items);
        for (tensors, 0..) |t, ti| {
            const p = try parseTensorName(t.name);
            items[ti] = .{ .kind = @intFromEnum(p.kind), .layer = p.layer, .comp = p.comp, .data = t.data };
        }
        std.mem.sort(CanonItem, items, {}, struct {
            fn lessThan(_: void, a: CanonItem, b: CanonItem) bool {
                if (a.kind != b.kind) return a.kind < b.kind;
                if (a.layer != b.layer) return a.layer < b.layer;
                return a.comp < b.comp;
            }
        }.lessThan);
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        for (items) |it| {
            for (it.data) |f| {
                var fbuf: [4]u8 = undefined;
                std.mem.writeInt(u32, &fbuf, @bitCast(f), .little);
                hasher.update(&fbuf);
            }
        }
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        sha_hex = std.fmt.bytesToHex(digest, .lower);
    }

    const total_kvs: u64 = kvs.len + @as(u64, if (add_valid_sha256) 1 else 0);
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(alloc);

    try out.appendSlice(alloc, "GGUF");
    try appendInt(&out, alloc, u32, 3);
    try appendInt(&out, alloc, u64, @intCast(tensors.len));
    try appendInt(&out, alloc, u64, total_kvs);

    for (kvs) |kv| {
        try appendGgufStr(&out, alloc, kv.key);
        switch (kv.val) {
            .u32_v => |v| {
                try appendInt(&out, alloc, u32, @intFromEnum(GgufValType.u32_t));
                try appendInt(&out, alloc, u32, v);
            },
            .f32_v => |v| {
                try appendInt(&out, alloc, u32, @intFromEnum(GgufValType.f32_t));
                try appendInt(&out, alloc, u32, @bitCast(v));
            },
            .bool_v => |v| {
                try appendInt(&out, alloc, u32, @intFromEnum(GgufValType.bool_t));
                try out.append(alloc, if (v) 1 else 0);
            },
            .str => |s| {
                try appendInt(&out, alloc, u32, @intFromEnum(GgufValType.string_t));
                try appendGgufStr(&out, alloc, s);
            },
        }
    }
    if (add_valid_sha256) {
        try appendGgufStr(&out, alloc, "glp.content_sha256");
        try appendInt(&out, alloc, u32, @intFromEnum(GgufValType.string_t));
        try appendGgufStr(&out, alloc, &sha_hex);
    }

    for (tensors, 0..) |t, ti| {
        try appendGgufStr(&out, alloc, t.name);
        try appendInt(&out, alloc, u32, 1);
        try appendInt(&out, alloc, u64, @intCast(t.data.len));
        try appendInt(&out, alloc, u32, 0); // GGML_TYPE_F32
        try appendInt(&out, alloc, u64, offsets[ti]);
    }

    while ((out.items.len % 32) != 0) try out.append(alloc, 0);
    try out.appendSlice(alloc, data_blob.items);
    return try out.toOwnedSlice(alloc);
}

test "GLP v3 hc_fold_pre_engram rank-2 orthonormal parse, SHA256 verify, and project math" {
    const alloc = std.testing.allocator;
    const d0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const d1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    const kvs = [_]TestKvEntry{
        .{ .key = "glp.spec_version", .val = .{ .u32_v = 3 } },
        .{ .key = "glp.mode", .val = .{ .str = "project" } },
        .{ .key = "glp.hook_point", .val = .{ .str = "hc_fold_pre_engram" } },
        .{ .key = "glp.derived_at", .val = .{ .str = "residual_stream_post_layer" } },
        .{ .key = "glp.alpha_default", .val = .{ .f32_v = 0.5 } },
        .{ .key = "glp.rank", .val = .{ .u32_v = 2 } },
        .{ .key = "glp.orthonormal", .val = .{ .bool_v = true } },
        .{ .key = "glp.dir_scales", .val = .{ .str = "1.0,0.5" } },
        .{ .key = "glp.layer_scales", .val = .{ .str = "2:2.0" } },
        .{ .key = "glp.dose_cos", .val = .{ .str = "2:0.12" } },
    };
    const tensors = [_]TestTensor{
        .{ .name = "direction.2", .data = &d0 },
        .{ .name = "direction.2.1", .data = &d1 },
    };
    const raw = try buildTestGguf(alloc, &kvs, &tensors, true);
    defer alloc.free(raw);

    var plan = try parseAndValidate(alloc, raw, .{
        .num_layers = 4,
        .hidden_size = 4,
        .is_hc_model = true,
    });
    defer plan.deinit();

    try std.testing.expectEqual(@as(u32, 3), plan.spec_version);
    try std.testing.expectEqual(Mode.project, plan.mode);
    try std.testing.expectEqual(HookPoint.hc_fold_pre_engram, plan.hook_point);
    try std.testing.expectEqual(@as(usize, 1), plan.warnings.len);
    try std.testing.expect(!plan.layer_active[0]);
    try std.testing.expect(!plan.layer_active[1]);
    try std.testing.expect(plan.layer_active[2]);
    try std.testing.expect(!plan.layer_active[3]);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), plan.layerScales(2)[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), plan.layerScales(2)[1], 1e-6);

    var h = [_]f32{ 4.0, 6.0, 1.5, -2.0 };
    applySteerHost(&plan, 2, plan.alpha_default, &h);
    // alpha=0.5: comp0 eff=0.5*2.0=1.0 (zeroes h[0]); comp1 eff=0.5*1.0=0.5 (halves h[1])
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), h[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), h[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), h[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), h[3], 1e-5);
}

test "GLP conformance rejects layer-0 for hc_fold_pre_engram, bad SHA, bad mode, and non-orthonormal rank-2" {
    const alloc = std.testing.allocator;
    const d0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const bad_d1 = [_]f32{ 0.6, 0.8, 0.0, 0.0 };

    // 1. direction.0 rejected on hc_fold_pre_engram
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 3 } },
            .{ .key = "glp.mode", .val = .{ .str = "project" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "hc_fold_pre_engram" } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.0", .data = &d0 }};
        const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
        defer alloc.free(raw);
        try std.testing.expectError(error.GlpLayer0ForbiddenForHook, parseAndValidate(alloc, raw, .{
            .num_layers = 2,
            .hidden_size = 4,
            .is_hc_model = true,
        }));
    }

    // 2. Non-orthonormal rank-2 rejected
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 3 } },
            .{ .key = "glp.mode", .val = .{ .str = "project" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "hc_fold_pre_engram" } },
            .{ .key = "glp.rank", .val = .{ .u32_v = 2 } },
            .{ .key = "glp.orthonormal", .val = .{ .bool_v = true } },
        };
        const tensors = [_]TestTensor{
            .{ .name = "direction.1", .data = &d0 },
            .{ .name = "direction.1.1", .data = &bad_d1 },
        };
        const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
        defer alloc.free(raw);
        try std.testing.expectError(error.GlpNonOrthonormalBasis, parseAndValidate(alloc, raw, .{
            .num_layers = 2,
            .hidden_size = 4,
            .is_hc_model = true,
        }));
    }

    // 3. Unknown glp.mode rejected (never silently falls back to add)
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 3 } },
            .{ .key = "glp.mode", .val = .{ .str = "magic_steer" } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.0", .data = &d0 }};
        const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
        defer alloc.free(raw);
        try std.testing.expectError(error.GlpUnsupportedMode, parseAndValidate(alloc, raw, .{
            .num_layers = 2,
            .hidden_size = 4,
            .is_hc_model = true,
        }));
    }

    // 4. Corrupt SHA-256 rejected
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 2 } },
            .{ .key = "glp.mode", .val = .{ .str = "add" } },
            .{ .key = "glp.content_sha256", .val = .{ .str = "0000000000000000000000000000000000000000000000000000000000000000" } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.0", .data = &d0 }};
        const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
        defer alloc.free(raw);
        try std.testing.expectError(error.GlpContentSha256Mismatch, parseAndValidate(alloc, raw, .{
            .num_layers = 2,
            .hidden_size = 4,
            .is_hc_model = true,
        }));
    }

    // 5. spec_version = 5 rejected, and hc_fold_pre_engram rejected on non-HC model
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 5 } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.1", .data = &d0 }};
        const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
        defer alloc.free(raw);
        try std.testing.expectError(error.GlpUnsupportedSpecVersion, parseAndValidate(alloc, raw, .{
            .num_layers = 2,
            .hidden_size = 4,
            .is_hc_model = true,
        }));
    }
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 3 } },
            .{ .key = "glp.hook_point", .val = .{ .str = "hc_fold_pre_engram" } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.1", .data = &d0 }};
        const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
        defer alloc.free(raw);
        try std.testing.expectError(error.GlpHookUnsupportedForModel, parseAndValidate(alloc, raw, .{
            .num_layers = 2,
            .hidden_size = 4,
            .is_hc_model = false,
        }));
    }
}

test "GLP v1 absent mode defaults to add and layer_filter zeroes excluded layers" {
    const alloc = std.testing.allocator;
    const d0 = [_]f32{ 1.0, 2.0, -1.0, 0.5 };
    const kvs = [_]TestKvEntry{
        .{ .key = "glp.alpha_default", .val = .{ .f32_v = 0.25 } },
    };
    const tensors = [_]TestTensor{
        .{ .name = "direction.0", .data = &d0 },
        .{ .name = "direction.1", .data = &d0 },
    };
    const raw = try buildTestGguf(alloc, &kvs, &tensors, true);
    defer alloc.free(raw);

    const filter = [_]bool{ true, false };
    var plan = try parseAndValidate(alloc, raw, .{
        .num_layers = 2,
        .hidden_size = 4,
        .is_hc_model = false,
        .layer_filter = &filter,
    });
    defer plan.deinit();

    try std.testing.expectEqual(Mode.add, plan.mode);
    try std.testing.expectEqual(HookPoint.residual_stream_post_layer, plan.hook_point);
    try std.testing.expect(plan.layer_active[0]);
    try std.testing.expect(!plan.layer_active[1]);

    var h = [_]f32{ 1.0, 0.0, 2.0, -1.0 };
    applySteerHost(&plan, 0, plan.alpha_default, &h);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), h[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.50), h[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.75), h[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -0.875), h[3], 1e-6);

    applySteerHost(&plan, 1, plan.alpha_default, &h);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), h[0], 1e-6);
}

test "GLP parseLayerFilter, allow_hook_mismatch, and alpha == 0 no-op parity" {
    const alloc = std.testing.allocator;

    // 1. parseLayerFilter valid specs
    {
        const m = try parseLayerFilter(alloc, " 1, 3-5 , 7 ", 8);
        defer alloc.free(m);
        try std.testing.expectEqualSlices(bool, &.{ false, true, false, true, true, true, false, true }, m);
    }
    // 2. parseLayerFilter rejects invalid/out-of-range specs
    try std.testing.expectError(error.InvalidSteerLayers, parseLayerFilter(alloc, "", 8));
    try std.testing.expectError(error.InvalidSteerLayers, parseLayerFilter(alloc, "5-3", 8));
    try std.testing.expectError(error.InvalidSteerLayers, parseLayerFilter(alloc, "8", 8));
    try std.testing.expectError(error.InvalidSteerLayers, parseLayerFilter(alloc, "1,", 8));

    // 3. allow_hook_mismatch allows hook mismatch & direction.0 override, and alpha == 0 is exact no-op
    const d0 = [_]f32{ 0.6, 0.8, 0.0, 0.0 };
    const kvs = [_]TestKvEntry{
        .{ .key = "glp.spec_version", .val = .{ .u32_v = 3 } },
        .{ .key = "glp.mode", .val = .{ .str = "project" } },
        .{ .key = "glp.hook_point", .val = .{ .str = "hc_fold_pre_engram" } },
    };
    const tensors = [_]TestTensor{.{ .name = "direction.0", .data = &d0 }};
    const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
    defer alloc.free(raw);

    try std.testing.expectError(error.GlpLayer0ForbiddenForHook, parseAndValidate(alloc, raw, .{
        .num_layers = 4,
        .hidden_size = 4,
        .is_hc_model = true,
        .expected_hook_point = .hc_fold_pre_engram,
        .allow_hook_mismatch = false,
    }));

    var plan = try parseAndValidate(alloc, raw, .{
        .num_layers = 4,
        .hidden_size = 4,
        .is_hc_model = true,
        .expected_hook_point = .residual_stream_post_layer,
        .allow_hook_mismatch = true,
    });
    defer plan.deinit();
    try std.testing.expect(plan.layer_active[0]);
    try std.testing.expect(plan.warnings.len >= 1);

    const orig = [_]f32{ 3.0, 4.0, -1.5, 2.25 };
    var v_zero = orig;
    applySteerHost(&plan, 0, 0.0, &v_zero);
    for (orig, v_zero) |a, b| try std.testing.expectEqual(a, b);

    var v_one = orig;
    applySteerHost(&plan, 0, 1.0, &v_one);
    // (3*0.6 + 4*0.8) = 5.0; subtract 5.0 * (0.6, 0.8, 0, 0) = (3.0, 4.0, 0, 0) => (0, 0, -1.5, 2.25)
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), v_one[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), v_one[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -1.5), v_one[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.25), v_one[3], 1e-5);
}

test "GLP conformance: rank-1 unit norm, unpadded canonical SHA256, v1 gate, concat width, alignment, bool & scale overflow" {
    const alloc = std.testing.allocator;
    const unit4 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const nonunit4 = [_]f32{ 2.0, 0.0, 0.0, 0.0 };

    // 1. Rank-1 project rejects non-unit direction
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 2 } },
            .{ .key = "glp.mode", .val = .{ .str = "project" } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.1", .data = &nonunit4 }};
        const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
        defer alloc.free(raw);
        try std.testing.expectError(error.GlpNonOrthonormalBasis, parseAndValidate(alloc, raw, .{
            .num_layers = 2,
            .hidden_size = 4,
            .is_hc_model = false,
        }));
    }

    // 2. Canonical SHA-256 passes even when tensor table entries are out of layer order and filtered
    {
        const d1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
        const d2 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 2 } },
            .{ .key = "glp.mode", .val = .{ .str = "project" } },
        };
        const tensors = [_]TestTensor{
            .{ .name = "direction.2", .data = &d2 },
            .{ .name = "direction.1", .data = &d1 },
        };
        const raw = try buildTestGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(raw);
        const filter = [_]bool{ false, true, false, false };
        var plan = try parseAndValidate(alloc, raw, .{
            .num_layers = 4,
            .hidden_size = 4,
            .is_hc_model = false,
            .layer_filter = &filter,
        });
        defer plan.deinit();
        try std.testing.expect(plan.layer_active[1]);
        try std.testing.expect(!plan.layer_active[2]);
    }

    // 3. v1 rejects v2 scaling / rank features
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 1 } },
            .{ .key = "glp.dir_scales", .val = .{ .str = "1.0" } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.1", .data = &unit4 }};
        const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
        defer alloc.free(raw);
        try std.testing.expectError(error.GlpFeatureRequiresSpecV2, parseAndValidate(alloc, raw, .{
            .num_layers = 2,
            .hidden_size = 4,
        }));
    }

    // 4. Non-finite combined scale rejected
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 2 } },
            .{ .key = "glp.mode", .val = .{ .str = "add" } },
            .{ .key = "glp.dir_scales", .val = .{ .str = "1e20" } },
            .{ .key = "glp.layer_scales", .val = .{ .str = "1:1e20" } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.1", .data = &unit4 }};
        const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
        defer alloc.free(raw);
        try std.testing.expectError(error.GlpNonFiniteScale, parseAndValidate(alloc, raw, .{
            .num_layers = 2,
            .hidden_size = 4,
        }));
    }

    // 5. HC concat width (hc_count * hidden_size) accepted for residual_stream_post_layer
    {
        const concat8 = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 2 } },
            .{ .key = "glp.mode", .val = .{ .str = "project" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.1", .data = &concat8 }};
        const raw = try buildTestGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(raw);
        var plan = try parseAndValidate(alloc, raw, .{
            .num_layers = 2,
            .hidden_size = 2,
            .hc_count = 4,
            .is_hc_model = true,
            .allow_hook_mismatch = true,
        });
        defer plan.deinit();
        try std.testing.expectEqual(@as(u32, 8), plan.hidden_size);
    }

    // 6. Invalid GGUF BOOL byte (2) rejected
    {
        var raw_list: std.ArrayListUnmanaged(u8) = .empty;
        defer raw_list.deinit(alloc);
        try raw_list.appendSlice(alloc, "GGUF");
        try appendInt(&raw_list, alloc, u32, 3);
        try appendInt(&raw_list, alloc, u64, 0);
        try appendInt(&raw_list, alloc, u64, 1);
        try appendGgufStr(&raw_list, alloc, "glp.orthonormal");
        try appendInt(&raw_list, alloc, u32, @intFromEnum(GgufValType.bool_t));
        try raw_list.append(alloc, 2);
        try std.testing.expectError(error.GlpInvalidOrthonormalFlag, parseAndValidate(alloc, raw_list.items, .{
            .num_layers = 2,
            .hidden_size = 4,
        }));
    }

    // 7. Nested array depth > 32 rejected cleanly without stack overflow
    {
        var raw_list: std.ArrayListUnmanaged(u8) = .empty;
        defer raw_list.deinit(alloc);
        try raw_list.appendSlice(alloc, "GGUF");
        try appendInt(&raw_list, alloc, u32, 3);
        try appendInt(&raw_list, alloc, u64, 0);
        try appendInt(&raw_list, alloc, u64, 1);
        try appendGgufStr(&raw_list, alloc, "custom.nested");
        try appendInt(&raw_list, alloc, u32, @intFromEnum(GgufValType.array_t));
        var d: usize = 0;
        while (d < 35) : (d += 1) {
            if (d + 1 < 35) {
                try appendInt(&raw_list, alloc, u32, @intFromEnum(GgufValType.array_t));
                try appendInt(&raw_list, alloc, u64, 1);
            } else {
                try appendInt(&raw_list, alloc, u32, @intFromEnum(GgufValType.u32_t));
                try appendInt(&raw_list, alloc, u64, 1);
                try appendInt(&raw_list, alloc, u32, 42);
            }
        }
        try std.testing.expectError(error.GgufNestingTooDeep, parseAndValidate(alloc, raw_list.items, .{
            .num_layers = 2,
            .hidden_size = 4,
        }));
    }
}

test "GLP v4 oblique projection, layer_biases, relu clamp_tau, and warnings" {
    const alloc = std.testing.allocator;
    // w = [1, 1, 0, 0] (||w|| = sqrt(2) <= 4), u = [1, 0, 0, 0] => w . u = 1.0
    const u_vec0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const w0 = [_]f32{ 1.0, 1.0, 0.0, 0.0 };
    const kvs = [_]TestKvEntry{
        .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
        .{ .key = "glp.mode", .val = .{ .str = "project" } },
        .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
        .{ .key = "glp.derived_at", .val = .{ .str = "ffn_out_pre_residual" } }, // triggers mismatch warning
        .{ .key = "glp.stream_convention", .val = .{ .str = "single" } },
        .{ .key = "glp.clamp", .val = .{ .str = "relu" } },
        .{ .key = "glp.clamp_tau", .val = .{ .f32_v = 0.25 } },
        .{ .key = "glp.layer_taus", .val = .{ .str = "0:0.5" } },
        .{ .key = "glp.layer_biases", .val = .{ .str = "0:1.0" } },
        .{ .key = "glp.orientation_margin", .val = .{ .f32_v = 0.25 } },
        .{ .key = "glp.alpha_default", .val = .{ .f32_v = 1.0 } },
        .{ .key = "glp.rank", .val = .{ .u32_v = 1 } },
        .{ .key = "glp.orthonormal", .val = .{ .bool_v = true } },
    };
    const tensors = [_]TestTensor{
        .{ .name = "direction.0", .data = &u_vec0 },
        .{ .name = "probe.0", .data = &w0 },
    };
    const bytes = try buildTestGguf(alloc, &kvs, &tensors, true);
    defer alloc.free(bytes);

    var plan = try parseAndValidate(alloc, bytes, .{
        .num_layers = 2,
        .hidden_size = 4,
    });
    defer plan.deinit();

    try std.testing.expectEqual(@as(u32, 4), plan.spec_version);
    try std.testing.expectEqual(Clamp.relu, plan.clamp);
    try std.testing.expectEqual(StreamConvention.single, plan.stream_conv);
    try std.testing.expect(plan.has_probes);
    try std.testing.expect(plan.has_biases);
    try std.testing.expect(plan.has_taus);
    try std.testing.expectEqual(@as(f32, 0.5), plan.dir_layer_taus[0]);
    try std.testing.expectEqual(@as(f32, 0.25), plan.clamp_tau_default);
    try std.testing.expectEqual(@as(f32, 0.0), plan.dir_layer_taus[1]); // inactive layer zeroed
    try std.testing.expectEqual(@as(f32, 1.0), plan.dir_layer_biases[0]);
    try std.testing.expectEqual(@as(usize, 1), plan.warnings.len);

    // z = dot(w, x) - b = (1.0*2.0 + 1.0*1.0) - 1.0 = 2.0 > tau=0.5 => phi = 1.5
    // P(x) = x - alpha * phi * u = [0.5, 1, 0, 0]; dot(w, P(x)) = 1.5 = b + tau
    var x1 = [_]f32{ 2.0, 1.0, 3.0, -2.0 };
    applySteerHost(&plan, 0, 1.0, &x1);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), x1[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), x1[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), x1[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), x1[3], 1e-6);

    // Sub-threshold half-space: dot = 1.2, z = 0.2 <= tau=0.5 => identity
    var x2 = [_]f32{ 0.6, 0.6, 5.0, -1.0 };
    applySteerHost(&plan, 0, 1.0, &x2);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), x2[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), x2[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), x2[2], 1e-6);

    // alpha == 0 strict identity
    var x3 = [_]f32{ 2.0, 1.0, 3.0, -2.0 };
    applySteerHost(&plan, 0, 0.0, &x3);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), x3[0], 1e-6);
}

test "GLP v4 stream_convention mean, per_stream, concat and C1-C8 rejections" {
    const alloc = std.testing.allocator;
    // 1. mean across S=3 streams of H=2
    {
        const u = [_]f32{ 1.0, 0.0 };
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
            .{ .key = "glp.mode", .val = .{ .str = "add" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "mean" } },
            .{ .key = "glp.alpha_default", .val = .{ .f32_v = 1.0 } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.0", .data = &u }};
        const bytes = try buildTestGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(bytes);

        var plan = try parseAndValidate(alloc, bytes, .{
            .num_layers = 1,
            .hidden_size = 2,
            .hc_count = 3,
            .is_hc_model = true,
        });
        defer plan.deinit();

        // Add on mean updates each stream identically: + alpha * u
        var x = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
        applySteerHostStreams(&plan, 0, 0.5, 3, &x);
        try std.testing.expectApproxEqAbs(@as(f32, 1.5), x[0], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 3.5), x[2], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 5.5), x[4], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 2.0), x[1], 1e-6);
    }

    // 2. concat across S=2 streams of H=2 (tensor dim D=4)
    {
        // Unit vector across S*H = 4
        const u = [_]f32{ 0.6, 0.0, 0.8, 0.0 };
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
            .{ .key = "glp.mode", .val = .{ .str = "project" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "concat" } },
            .{ .key = "glp.alpha_default", .val = .{ .f32_v = 1.0 } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.0", .data = &u }};
        const bytes = try buildTestGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(bytes);

        var plan = try parseAndValidate(alloc, bytes, .{
            .num_layers = 1,
            .hidden_size = 2,
            .hc_count = 2,
            .is_hc_model = true,
        });
        defer plan.deinit();
        try std.testing.expectEqual(@as(u32, 4), plan.hidden_size);
        // x = [1, 2 | 1, 3]; dot(u, x) = 0.6*1 + 0.8*1 = 1.4
        var x = [_]f32{ 1.0, 2.0, 1.0, 3.0 };
        applySteerHostStreams(&plan, 0, 1.0, 2, &x);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0 - 1.4 * 0.6), x[0], 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0 - 1.4 * 0.8), x[2], 1e-5);
    }

    // 3. v4 omission of stream_convention on D != H (wide residual S=3) fails closed
    {
        const u = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
            .{ .key = "glp.mode", .val = .{ .str = "add" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
            .{ .key = "glp.alpha_default", .val = .{ .f32_v = 1.0 } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.0", .data = &u }};
        const bytes = try buildTestGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(bytes);

        try std.testing.expectError(error.GlpStreamConventionRequired, parseAndValidate(alloc, bytes, .{
            .num_layers = 1,
            .hidden_size = 2,
            .hc_count = 3,
            .is_hc_model = true,
        }));
    }

    // 4. hc_fold_pre_engram + concat fails closed with GlpCannotArmCompanionWriter
    {
        const u = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
            .{ .key = "glp.mode", .val = .{ .str = "add" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "hc_fold_pre_engram" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "concat" } },
            .{ .key = "glp.alpha_default", .val = .{ .f32_v = 1.0 } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.0", .data = &u }};
        const bytes = try buildTestGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(bytes);

        try std.testing.expectError(error.GlpCannotArmCompanionWriter, parseAndValidate(alloc, bytes, .{
            .num_layers = 1,
            .hidden_size = 2,
            .hc_count = 2,
            .is_hc_model = true,
        }));
    }

    // 5. num_layers > 128 rejected cleanly
    {
        const u = [_]f32{ 1.0, 0.0 };
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
            .{ .key = "glp.mode", .val = .{ .str = "add" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "single" } },
            .{ .key = "glp.alpha_default", .val = .{ .f32_v = 1.0 } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.0", .data = &u }};
        const bytes = try buildTestGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(bytes);

        try std.testing.expectError(error.GlpLayerIndexOutOfRange, parseAndValidate(alloc, bytes, .{
            .num_layers = 129,
            .hidden_size = 2,
        }));
    }

    // 6. Biorthogonality violation fails closed
    {
        const u = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
        const w_bad = [_]f32{ 0.5, 0.5, 0.0, 0.0 }; // w.u = 0.5 != 1
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
            .{ .key = "glp.mode", .val = .{ .str = "project" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "single" } },
            .{ .key = "glp.alpha_default", .val = .{ .f32_v = 1.0 } },
            .{ .key = "glp.orthonormal", .val = .{ .bool_v = true } },
        };
        const tensors = [_]TestTensor{
            .{ .name = "direction.0", .data = &u },
            .{ .name = "probe.0", .data = &w_bad },
        };
        const bytes = try buildTestGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(bytes);

        try std.testing.expectError(error.GlpNonBiorthogonalProbes, parseAndValidate(alloc, bytes, .{
            .num_layers = 1,
            .hidden_size = 4,
        }));
    }

    // 7. Probe gain > 4 emits warning (non-fatal)
    {
        const u = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
        const w_loud = [_]f32{ 1.0, 5.0, 0.0, 0.0 }; // w.u = 1, ||w|| = sqrt(26) > 4
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
            .{ .key = "glp.mode", .val = .{ .str = "project" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "single" } },
            .{ .key = "glp.alpha_default", .val = .{ .f32_v = 1.0 } },
            .{ .key = "glp.orthonormal", .val = .{ .bool_v = true } },
        };
        const tensors = [_]TestTensor{
            .{ .name = "direction.0", .data = &u },
            .{ .name = "probe.0", .data = &w_loud },
        };
        const bytes = try buildTestGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(bytes);

        var plan = try parseAndValidate(alloc, bytes, .{
            .num_layers = 1,
            .hidden_size = 4,
        });
        defer plan.deinit();
        try std.testing.expectEqual(@as(usize, 1), plan.warnings.len);
    }

    // 8. SteerCacheSalt isolation & alpha=0 canonicalization
    {
        const u = [_]f32{ 1.0, 0.0 };
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
            .{ .key = "glp.mode", .val = .{ .str = "project" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "single" } },
            .{ .key = "glp.alpha_default", .val = .{ .f32_v = 1.0 } },
        };
        const tensors = [_]TestTensor{
            .{ .name = "direction.0", .data = &u },
            .{ .name = "direction.1", .data = &u },
        };
        const bytes = try buildTestGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(bytes);

        var plan = try parseAndValidate(alloc, bytes, .{
            .num_layers = 2,
            .hidden_size = 2,
        });
        defer plan.deinit();

        try std.testing.expectEqual(@as(u128, 0), plan.cacheSalt(0.0, .{ 0b1, 0 }));
        try std.testing.expectEqual(@as(u128, 0), plan.cacheSalt(1.0, .{ 0b0, 0 }));
        const s1 = plan.cacheSalt(1.0, .{ 0b1, 0 });
        const s2 = plan.cacheSalt(1.5, .{ 0b1, 0 });
        const s3 = plan.cacheSalt(1.0, .{ 0b11, 0 });
        try std.testing.expect(s1 != 0);
        try std.testing.expect(s1 != s2);
        try std.testing.expect(s1 != s3);
    }
}

test "GLP omitted glp.hook_point honors default_hook_point for v3+ and preserves explicit override" {
    const alloc = std.testing.allocator;
    const d = [_]f32{ 0.6, 0.8, 0.0, 0.0 };
    const tensors = [_]TestTensor{.{ .name = "direction.1", .data = &d }};

    // v4 HC file omitting glp.hook_point -> honors default_hook_point (.hc_fold_pre_engram)
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
            .{ .key = "glp.mode", .val = .{ .str = "project" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "mean" } },
        };
        const raw = try buildTestGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(raw);

        var plan = try parseAndValidate(alloc, raw, .{
            .num_layers = 2,
            .hidden_size = 4,
            .hc_count = 4,
            .is_hc_model = true,
            .default_hook_point = .hc_fold_pre_engram,
            .supports_companion_attn_writer = true,
        });
        defer plan.deinit();
        try std.testing.expectEqual(HookPoint.hc_fold_pre_engram, plan.hook_point);
    }

    // Explicit glp.hook_point overrides default_hook_point
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
            .{ .key = "glp.mode", .val = .{ .str = "project" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "mean" } },
        };
        const raw = try buildTestGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(raw);

        var plan = try parseAndValidate(alloc, raw, .{
            .num_layers = 2,
            .hidden_size = 4,
            .hc_count = 4,
            .is_hc_model = true,
            .default_hook_point = .hc_fold_pre_engram,
            .supports_companion_attn_writer = true,
        });
        defer plan.deinit();
        try std.testing.expectEqual(HookPoint.residual_stream_post_layer, plan.hook_point);
    }

    // Legacy v2 file omitting glp.hook_point stays on residual_stream_post_layer even on HC table
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 2 } },
            .{ .key = "glp.mode", .val = .{ .str = "project" } },
        };
        const raw = try buildTestGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(raw);

        var plan = try parseAndValidate(alloc, raw, .{
            .num_layers = 2,
            .hidden_size = 4,
            .hc_count = 4,
            .is_hc_model = true,
            .default_hook_point = .hc_fold_pre_engram,
            .supports_companion_attn_writer = true,
        });
        defer plan.deinit();
        try std.testing.expectEqual(HookPoint.residual_stream_post_layer, plan.hook_point);
    }
}
