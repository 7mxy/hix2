// Pure-Zig weightle.ss GLP (spec_version 1..4) steering loader & conformance validator.
// Attribution: GLP (GGUF Layer Projection) specification & weightle.ss reference design by
// Matthieu Suiche (@msuiche / Matt Suiche) — https://github.com/msuiche/weightless (v1–v3)
// and Duncan Ogilvie (@mrexodia) — v4 RFC & merged revision (PR #38),
// with thanks to the weightle.ss contributors
// (@mgdowd, @Thireus, @robertelee78, @othexmr, @TysAIs, @loanengine99-jpg).

const std = @import("std");

pub const ATTRIBUTION = "weightle.ss GLP spec_version 1..5 by Matt Suiche (@msuiche) & Duncan Ogilvie (@mrexodia) - https://github.com/msuiche/weightless";
pub const MAX_LAYERS: u32 = 128;
pub const MAX_RANK: u32 = 64;

pub const ACT_PROG_MAX_REGS: u32 = 64;
pub const ACT_PROG_MAX_VECS: u32 = 128;
pub const ACT_PROG_MAX_INSTS: u32 = 512;

pub const Mode = enum(u32) {
    add = 0,
    project = 1,
    set = 2,
    basis = 3,

    pub fn isV5(self: Mode) bool {
        return self == .set or self == .basis;
    }
};

pub const Gate = enum(u32) {
    none = 0,
    linear = 1,

    pub fn fromStr(s: []const u8) !Gate {
        if (std.mem.eql(u8, s, "none")) return .none;
        if (std.mem.eql(u8, s, "linear")) return .linear;
        return error.GlpUnsupportedGate;
    }
};

pub const GateActivation = enum(u32) {
    identity = 0,
    sigmoid = 1,
    relu = 2,

    pub fn fromStr(s: []const u8) !GateActivation {
        if (std.mem.eql(u8, s, "identity")) return .identity;
        if (std.mem.eql(u8, s, "sigmoid")) return .sigmoid;
        if (std.mem.eql(u8, s, "relu")) return .relu;
        return error.GlpUnsupportedGateActivation;
    }
};

pub const ActProgOpcode = enum(u8) {
    nop = 0,
    read_probe = 1,
    gate = 2,
    const_val = 3,
    add_reg = 4,
    sub_reg = 5,
    mul_reg = 6,
    min_reg = 7,
    max_reg = 8,
    add = 9,
    project = 10,
    set_basis = 11,
    norm_preserve = 12,
    clamp_norm = 13,
};

pub const ActGateFn = enum(u32) {
    step = 0,
    relu = 1,
    sigmoid = 2,
    clamp = 3,
    band = 4,
};

pub const ACT_FLAG_GATE_MASK: u32 = 0x000F;
pub const ACT_FLAG_EXPORT_PROBE: u32 = 0x0010;
pub const ACT_FLAG_UNIT_CLAMP: u32 = 0x0020;
pub const ACT_FLAG_IGNORE_ALPHA: u32 = 0x0040;
pub const ACT_PROG_ARG_FLAG_ALLOW_ZERO_ALPHA: u32 = 0x0001;

/// Pure-Zig mirror of `abi/common/hix2_glp_abi.h::Hix2ActProgInst` (20 bytes).
pub const ActProgInst = extern struct {
    opcode: u8 = 0,
    dst_reg: u8 = 0,
    src_reg_a: u8 = 0,
    src_reg_b: u8 = 0,
    vec_idx: u16 = 0,
    aux_idx: u16 = 0,
    param0: f32 = 0.0,
    param1: f32 = 0.0,
    flags: u32 = 0,
};

comptime {
    if (@sizeOf(ActProgInst) != 20) {
        @compileError("ActProgInst ABI size mismatch (expected 20 B)");
    }
}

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
        return @as(u8, 1) << @intCast(@backingInt(self));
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
    /// GLP v5 target anchors [num_layers, rank] (empty for v1-v4).
    targets_pos: []f32 = &.{},
    targets_neg: []f32 = &.{},
    /// GLP v5 basis mix [num_layers, rank] (empty means all 1.0).
    basis_mix: []f32 = &.{},
    /// GLP v5 linear-gate weights [num_layers, rank, hidden_size] (empty for gate none).
    gate_w: []f32 = &.{},
    gate_b: []f32 = &.{},
    gate: Gate = .none,
    gate_activation: GateActivation = .identity,
    enabled: bool = true,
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
        if (self.targets_pos.len > 0) self.allocator.free(self.targets_pos);
        if (self.targets_neg.len > 0) self.allocator.free(self.targets_neg);
        if (self.basis_mix.len > 0) self.allocator.free(self.basis_mix);
        if (self.gate_w.len > 0) self.allocator.free(self.gate_w);
        if (self.gate_b.len > 0) self.allocator.free(self.gate_b);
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
        if (!self.enabled) return 0;
        if (alpha_eff == 0.0 and !self.mode.isV5()) return 0;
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
    target_pos = 2,
    target_neg = 3,
    basis_target_pos = 4,
    basis_target_neg = 5,
    basis_mix = 6,
    gate_w = 7,
    gate_b = 8,
};

const TensorEntry = struct {
    kind: TensorKind,
    layer: u32,
    comp: u32,
    offset: u64,
    n_elems: u32,
};

fn parseLayerOnly(prefix: []const u8, name: []const u8) !u32 {
    if (!std.mem.startsWith(u8, name, prefix)) return error.GlpUnexpectedTensorName;
    const rest = name[prefix.len..];
    if (rest.len == 0 or std.mem.indexOfScalar(u8, rest, '.') != null) {
        return error.GlpUnexpectedTensorName;
    }
    return std.fmt.parseInt(u32, rest, 10) catch error.GlpUnexpectedTensorName;
}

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
    if (std.mem.startsWith(u8, name, "basis.Q.")) {
        const p = try parseLayerCompToken("basis.Q.", name);
        return .{ .kind = .direction, .layer = p.layer, .comp = p.comp };
    }
    if (std.mem.startsWith(u8, name, "basis.target.pos.")) {
        return .{ .kind = .basis_target_pos, .layer = try parseLayerOnly("basis.target.pos.", name), .comp = 0 };
    }
    if (std.mem.startsWith(u8, name, "basis.target.neg.")) {
        return .{ .kind = .basis_target_neg, .layer = try parseLayerOnly("basis.target.neg.", name), .comp = 0 };
    }
    if (std.mem.startsWith(u8, name, "basis.mix.")) {
        return .{ .kind = .basis_mix, .layer = try parseLayerOnly("basis.mix.", name), .comp = 0 };
    }
    if (std.mem.startsWith(u8, name, "target.pos.")) {
        return .{ .kind = .target_pos, .layer = try parseLayerOnly("target.pos.", name), .comp = 0 };
    }
    if (std.mem.startsWith(u8, name, "target.neg.")) {
        return .{ .kind = .target_neg, .layer = try parseLayerOnly("target.neg.", name), .comp = 0 };
    }
    if (std.mem.startsWith(u8, name, "gate.w.")) {
        const p = try parseLayerCompToken("gate.w.", name);
        return .{ .kind = .gate_w, .layer = p.layer, .comp = p.comp };
    }
    if (std.mem.startsWith(u8, name, "gate.b.")) {
        const p = try parseLayerCompToken("gate.b.", name);
        return .{ .kind = .gate_b, .layer = p.layer, .comp = p.comp };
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
            for (lo..hi + 1) |l| {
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
    var gate_opt: ?[]const u8 = null;
    var gate_activation_opt: ?[]const u8 = null;
    var enabled: bool = true;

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
                    if (v > 5) return error.GlpUnsupportedSpecVersion;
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
        } else if (std.mem.eql(u8, key, "glp.gate")) {
            if (vt != .string_t) return error.GlpUnsupportedGate;
            gate_opt = try rd.readStr();
        } else if (std.mem.eql(u8, key, "glp.gate.activation")) {
            if (vt != .string_t) return error.GlpUnsupportedGateActivation;
            gate_activation_opt = try rd.readStr();
        } else if (std.mem.eql(u8, key, "glp.enabled")) {
            if (vt != .bool_t) return error.GlpInvalidEnabled;
            enabled = rd.readBool() catch return error.GlpInvalidEnabled;
        } else {
            // Optional provenance and informational keys (glp.dose_cos, glp.resid_norm_median, etc.)
            try rd.skipType(vt, 0);
        }
    }

    // Rule 1-2: mode validation (absent -> add; unknown -> fatal, never fallback)
    const mode: Mode = if (mode_opt) |ms| blk: {
        if (std.mem.eql(u8, ms, "add")) break :blk .add;
        if (std.mem.eql(u8, ms, "project")) break :blk .project;
        if (std.mem.eql(u8, ms, "set")) break :blk .set;
        if (std.mem.eql(u8, ms, "basis")) break :blk .basis;
        return error.GlpUnsupportedMode;
    } else .add;

    // spec_version 1..5 validation and feature gates
    if (spec_version == 0 or spec_version > 5) return error.GlpUnsupportedSpecVersion;
    const gate: Gate = if (gate_opt) |gs| try Gate.fromStr(gs) else .none;
    const gate_activation: GateActivation = if (gate_activation_opt) |gs|
        try GateActivation.fromStr(gs)
    else
        .identity;
    if (spec_version < 5 and (gate_opt != null or gate_activation_opt != null or !enabled)) {
        return error.GlpFeatureRequiresSpecV5;
    }
    if (gate_activation_opt != null and gate == .none) {
        return error.GlpGateActivationRequiresGate;
    }
    if (mode.isV5()) {
        if (spec_version < 5) return error.GlpFeatureRequiresSpecV5;
        if (mode == .set and rank != 1) return error.GlpV5SetRequiresRank1;
        if (clamp_opt != null or layer_biases_opt != null or probe_sha_opt != null or
            dir_scales_opt != null or layer_scales_opt != null)
        {
            return error.GlpV5UnsupportedOption;
        }
    } else if (spec_version == 5 and gate != .none) {
        return error.GlpV5GateRequiresSetOrBasis;
    }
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
    if (mode.isV5()) {
        if (explicit_stream_conv) |sc| {
            if (sc == .concat and !site_is_stream and eff_hc > 1) return error.GlpUnsupportedStreamConvention;
            const expected_w: u64 = switch (sc) {
                .concat => if (site_is_stream) @as(u64, opts.hidden_size) * @as(u64, site_hc) else @as(u64, opts.hidden_size),
                .single, .mean, .per_stream => @as(u64, opts.hidden_size),
            };
            plan_hidden_size = @intCast(expected_w);
            resolved_stream_conv = sc;
        }
    }
    var any_probe = false;
    var t_i: usize = 0;
    while (t_i < tensor_count) : (t_i += 1) {
        const name = try rd.readStr();
        const parsed = try parseTensorName(name);
        const n_dims = try rd.readInt(u32);
        if (n_dims != 1) return error.GlpInvalidTensorRank;
        const d0 = try rd.readInt(u64);
        if (mode.isV5()) {
            switch (parsed.kind) {
                .direction, .probe => {},
                .target_pos, .target_neg => if (mode != .set) return error.GlpV5UnsupportedOption,
                .basis_target_pos, .basis_target_neg, .basis_mix => if (mode != .basis) return error.GlpV5UnsupportedOption,
                .gate_w, .gate_b => if (gate != .linear) return error.GlpV5UnexpectedGate,
            }
            const expected_width: u64 = switch (parsed.kind) {
                .direction, .probe, .gate_w => plan_hidden_size,
                .basis_target_pos, .basis_target_neg, .basis_mix => rank,
                .target_pos, .target_neg, .gate_b => 1,
            };
            if (d0 != expected_width) return error.GlpHiddenSizeMismatch;
        } else {
            switch (parsed.kind) {
                .direction, .probe => {},
                else => return error.GlpFeatureRequiresSpecV5,
            }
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
        }

        const ggml_type = try rd.readInt(u32);
        if (ggml_type != 0) return error.GlpUnsupportedTensorDtype; // 0 == GGML_TYPE_F32
        const off = try rd.readInt(u64);
        if ((off % alignment) != 0) return error.GlpMisalignedTensorOffset;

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
            .n_elems = @intCast(d0),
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

    const target_pos_present = try allocator.alloc(bool, n_l);
    defer allocator.free(target_pos_present);
    @memset(target_pos_present, false);
    const target_neg_present = try allocator.alloc(bool, n_l);
    defer allocator.free(target_neg_present);
    @memset(target_neg_present, false);
    const mix_present = try allocator.alloc(bool, n_l);
    defer allocator.free(mix_present);
    @memset(mix_present, false);
    const target_pos_off = try allocator.alloc(u64, n_l);
    defer allocator.free(target_pos_off);
    @memset(target_pos_off, 0);
    const target_neg_off = try allocator.alloc(u64, n_l);
    defer allocator.free(target_neg_off);
    @memset(target_neg_off, 0);
    const mix_off = try allocator.alloc(u64, n_l);
    defer allocator.free(mix_off);
    @memset(mix_off, 0);
    const gate_w_present = try allocator.alloc(bool, n_l * n_r);
    defer allocator.free(gate_w_present);
    @memset(gate_w_present, false);
    const gate_b_present = try allocator.alloc(bool, n_l * n_r);
    defer allocator.free(gate_b_present);
    @memset(gate_b_present, false);
    const gate_w_off = try allocator.alloc(u64, n_l * n_r);
    defer allocator.free(gate_w_off);
    @memset(gate_w_off, 0);
    const gate_b_off = try allocator.alloc(u64, n_l * n_r);
    defer allocator.free(gate_b_off);
    @memset(gate_b_off, 0);

    const tensor_byte_len = n_h * @sizeOf(f32);
    for (entries) |ent| {
        const tensor_bytes = @as(usize, ent.n_elems) * @sizeOf(f32);
        if (ent.offset > tensor_data.len or tensor_bytes > tensor_data.len - ent.offset) {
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
                if (mode.isV5()) return error.GlpV5UnsupportedOption;
                if (probe_present[slot]) return error.GlpDuplicateTensor;
                probe_present[slot] = true;
                probe_offsets[slot] = ent.offset;
            },
            .target_pos, .basis_target_pos => {
                const l = @as(usize, ent.layer);
                if (target_pos_present[l]) return error.GlpDuplicateTensor;
                target_pos_present[l] = true;
                target_pos_off[l] = ent.offset;
            },
            .target_neg, .basis_target_neg => {
                const l = @as(usize, ent.layer);
                if (target_neg_present[l]) return error.GlpDuplicateTensor;
                target_neg_present[l] = true;
                target_neg_off[l] = ent.offset;
            },
            .basis_mix => {
                const l = @as(usize, ent.layer);
                if (mix_present[l]) return error.GlpDuplicateTensor;
                mix_present[l] = true;
                mix_off[l] = ent.offset;
            },
            .gate_w => {
                if (gate_w_present[slot]) return error.GlpDuplicateTensor;
                gate_w_present[slot] = true;
                gate_w_off[slot] = ent.offset;
            },
            .gate_b => {
                if (gate_b_present[slot]) return error.GlpDuplicateTensor;
                gate_b_present[slot] = true;
                gate_b_off[slot] = ent.offset;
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

    const targets_pos: []f32 = if (mode.isV5()) blk: {
        const out = try allocator.alloc(f32, n_l * n_r);
        errdefer allocator.free(out);
        @memset(out, 0.0);
        for (0..n_l) |l| {
            if (!target_pos_present[l]) continue;
            const off: usize = @intCast(target_pos_off[l]);
            const count: usize = if (mode == .set) 1 else n_r;
            for (0..count) |j| {
                const bits = std.mem.readInt(u32, tensor_data[off + j * 4 ..][0..4], .little);
                const v: f32 = @bitCast(bits);
                if (!std.math.isFinite(v)) return error.GlpNonFiniteTensorValue;
                out[l * n_r + j] = v;
            }
        }
        break :blk out;
    } else &.{};
    errdefer if (targets_pos.len > 0) allocator.free(targets_pos);

    const targets_neg: []f32 = if (mode.isV5()) blk: {
        const out = try allocator.alloc(f32, n_l * n_r);
        errdefer allocator.free(out);
        @memset(out, 0.0);
        for (0..n_l) |l| {
            if (!target_neg_present[l]) continue;
            const off: usize = @intCast(target_neg_off[l]);
            const count: usize = if (mode == .set) 1 else n_r;
            for (0..count) |j| {
                const bits = std.mem.readInt(u32, tensor_data[off + j * 4 ..][0..4], .little);
                const v: f32 = @bitCast(bits);
                if (!std.math.isFinite(v)) return error.GlpNonFiniteTensorValue;
                out[l * n_r + j] = v;
            }
        }
        break :blk out;
    } else &.{};
    errdefer if (targets_neg.len > 0) allocator.free(targets_neg);

    const basis_mix: []f32 = if (mode.isV5()) blk: {
        const out = try allocator.alloc(f32, n_l * n_r);
        errdefer allocator.free(out);
        @memset(out, 1.0);
        for (0..n_l) |l| {
            if (!mix_present[l]) continue;
            const off: usize = @intCast(mix_off[l]);
            const count: usize = if (mode == .set) 1 else n_r;
            for (0..count) |j| {
                const bits = std.mem.readInt(u32, tensor_data[off + j * 4 ..][0..4], .little);
                const v: f32 = @bitCast(bits);
                if (!std.math.isFinite(v) or v < 0.0 or v > 1.0) return error.GlpInvalidMix;
                out[l * n_r + j] = v;
            }
        }
        break :blk out;
    } else &.{};
    errdefer if (basis_mix.len > 0) allocator.free(basis_mix);

    const gate_w: []f32 = if (mode.isV5() and gate == .linear) blk: {
        const out = try allocator.alloc(f32, n_l * n_r * n_h);
        errdefer allocator.free(out);
        @memset(out, 0.0);
        for (0..n_l * n_r) |slot| {
            if (!gate_w_present[slot]) continue;
            const off: usize = @intCast(gate_w_off[slot]);
            for (0..n_h) |hi| {
                const bits = std.mem.readInt(u32, tensor_data[off + hi * 4 ..][0..4], .little);
                const v: f32 = @bitCast(bits);
                if (!std.math.isFinite(v)) return error.GlpNonFiniteTensorValue;
                out[slot * n_h + hi] = v;
            }
        }
        break :blk out;
    } else &.{};
    errdefer if (gate_w.len > 0) allocator.free(gate_w);

    const gate_b: []f32 = if (mode.isV5() and gate == .linear) blk: {
        const out = try allocator.alloc(f32, n_l * n_r);
        errdefer allocator.free(out);
        @memset(out, 0.0);
        for (0..n_l * n_r) |slot| {
            if (!gate_b_present[slot]) continue;
            const off: usize = @intCast(gate_b_off[slot]);
            const bits = std.mem.readInt(u32, tensor_data[off..][0..4], .little);
            const v: f32 = @bitCast(bits);
            if (!std.math.isFinite(v)) return error.GlpNonFiniteTensorValue;
            out[slot] = v;
        }
        break :blk out;
    } else &.{};
    errdefer if (gate_b.len > 0) allocator.free(gate_b);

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

        if (mode.isV5()) {
            if (!enabled) {
                layer_active[l] = false;
                continue;
            }
            if (!target_pos_present[l] or !target_neg_present[l]) {
                return error.GlpV5MissingTarget;
            }
            if (gate == .linear) {
                for (0..n_r) |j| {
                    if (!gate_w_present[l * n_r + j] or !gate_b_present[l * n_r + j]) {
                        return error.GlpV5MissingGate;
                    }
                }
            } else {
                for (0..n_r) |j| {
                    if (gate_w_present[l * n_r + j] or gate_b_present[l * n_r + j]) {
                        return error.GlpV5UnexpectedGate;
                    }
                }
            }
        }

        // Validate orthonormality on rank > 1 and unit norm on rank-1 project/set/basis in f64
        if (n_r > 1 or mode == .project or mode.isV5()) {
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
    std.mem.writeInt(u32, hdr_buf[4..8], @backingInt(mode), .little);
    std.mem.writeInt(u32, hdr_buf[8..12], @backingInt(hook_point), .little);
    std.mem.writeInt(u32, hdr_buf[12..16], @backingInt(clamp), .little);
    std.mem.writeInt(u32, hdr_buf[16..20], @backingInt(resolved_stream_conv), .little);
    std.mem.writeInt(u32, hdr_buf[20..24], canonicalF32Bits(clamp_tau_default), .little);
    std.mem.writeInt(u32, hdr_buf[24..28], rank, .little);
    std.mem.writeInt(u32, hdr_buf[28..32], plan_hidden_size, .little);
    std.mem.writeInt(u32, hdr_buf[32..36], opts.hidden_size, .little);
    std.mem.writeInt(u32, hdr_buf[36..40], eff_hc, .little);
    static_hasher.update(&hdr_buf);
    static_hasher.update(&computed_payload_sha256);
    if (targets_pos.len > 0) {
        var v5_hdr: [16]u8 = undefined;
        std.mem.writeInt(u32, v5_hdr[0..4], @backingInt(gate), .little);
        std.mem.writeInt(u32, v5_hdr[4..8], @backingInt(gate_activation), .little);
        std.mem.writeInt(u32, v5_hdr[8..12], @intFromBool(enabled), .little);
        std.mem.writeInt(u32, v5_hdr[12..16], rank, .little);
        static_hasher.update(&v5_hdr);
        static_hasher.update(std.mem.sliceAsBytes(targets_pos));
        static_hasher.update(std.mem.sliceAsBytes(targets_neg));
        static_hasher.update(std.mem.sliceAsBytes(basis_mix));
        static_hasher.update(std.mem.sliceAsBytes(gate_w));
        static_hasher.update(std.mem.sliceAsBytes(gate_b));
    }

    for (0..n_l) |l| {
        for (0..n_r) |j| {
            const slot = l * n_r + j;
            if (dir_present[slot]) {
                var coord: [9]u8 = undefined;
                coord[0] = @backingInt(TensorKind.direction);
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
                    coord[0] = @backingInt(TensorKind.probe);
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
        .targets_pos = targets_pos,
        .targets_neg = targets_neg,
        .basis_mix = basis_mix,
        .gate_w = gate_w,
        .gate_b = gate_b,
        .gate = gate,
        .gate_activation = gate_activation,
        .enabled = enabled,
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
    if (!plan.layer_active[l_idx]) return;
    if (alpha_eff == 0.0 and !plan.mode.isV5()) return;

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
        .set, .basis => {
            const n_passes: usize = if (plan.stream_conv == .per_stream) hc else 1;
            const n_mean_rows: usize = if (plan.stream_conv == .mean) hc else 1;
            const inv_hc: f64 = if (plan.stream_conv == .mean) 1.0 / @as(f64, @floatFromInt(hc)) else 1.0;
            const slot = l_idx * r;
            for (0..n_passes) |pass| {
                const row_start: usize = if (plan.stream_conv == .per_stream) pass * d_len else 0;
                var coeffs: [MAX_RANK]f64 = undefined;
                for (0..r) |j| {
                    const d = dirs[j * d_len .. (j + 1) * d_len];
                    var q: f64 = 0.0;
                    var g_raw: f64 = 0.0;
                    for (0..d_len) |hi| {
                        var s: f64 = 0.0;
                        for (0..n_mean_rows) |c| s += @as(f64, vec[row_start + c * d_len + hi]);
                        const xv = s * inv_hc;
                        q += xv * @as(f64, d[hi]);
                        if (plan.gate == .linear) {
                            const gw = plan.gate_w[(slot + j) * d_len + hi];
                            g_raw += xv * @as(f64, gw);
                        }
                    }
                    var g: f64 = 1.0;
                    if (plan.gate == .linear) {
                        const z = g_raw + @as(f64, plan.gate_b[slot + j]);
                        g = switch (plan.gate_activation) {
                            .identity => z,
                            .sigmoid => 1.0 / (1.0 + @exp(-z)),
                            .relu => @max(0.0, z),
                        };
                        g = std.math.clamp(g, 0.0, 1.0);
                    }
                    const m = @as(f64, plan.basis_mix[slot + j]);
                    const pos = @as(f64, plan.targets_pos[slot + j]);
                    const neg = @as(f64, plan.targets_neg[slot + j]);
                    const target = ((1.0 + @as(f64, alpha_eff)) * 0.5) * pos +
                        ((1.0 - @as(f64, alpha_eff)) * 0.5) * neg;
                    const wanted = (1.0 - m) * q + m * target;
                    coeffs[j] = g * (wanted - q);
                }
                for (0..d_len) |hi| {
                    var delta: f64 = 0.0;
                    for (0..r) |j| {
                        if (coeffs[j] == 0.0) continue;
                        const d = dirs[j * d_len .. (j + 1) * d_len];
                        delta += coeffs[j] * @as(f64, d[hi]);
                    }
                    if (delta == 0.0) continue;
                    for (0..n_mean_rows) |c| {
                        const idx = row_start + c * d_len + hi;
                        vec[idx] = @floatCast(@as(f64, vec[idx]) + delta);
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
            items[ti] = .{ .kind = @backingInt(p.kind), .layer = p.layer, .comp = p.comp, .data = t.data };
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
                try appendInt(&out, alloc, u32, @backingInt(GgufValType.u32_t));
                try appendInt(&out, alloc, u32, v);
            },
            .f32_v => |v| {
                try appendInt(&out, alloc, u32, @backingInt(GgufValType.f32_t));
                try appendInt(&out, alloc, u32, @bitCast(v));
            },
            .bool_v => |v| {
                try appendInt(&out, alloc, u32, @backingInt(GgufValType.bool_t));
                try out.append(alloc, if (v) 1 else 0);
            },
            .str => |s| {
                try appendInt(&out, alloc, u32, @backingInt(GgufValType.string_t));
                try appendGgufStr(&out, alloc, s);
            },
        }
    }
    if (add_valid_sha256) {
        try appendGgufStr(&out, alloc, "glp.content_sha256");
        try appendInt(&out, alloc, u32, @backingInt(GgufValType.string_t));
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

    // 5. spec_version = 5 is accepted, spec_version = 6 rejected, and hc_fold_pre_engram rejected on non-HC model
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 5 } },
        };
        const tensors = [_]TestTensor{.{ .name = "direction.1", .data = &d0 }};
        const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
        defer alloc.free(raw);
        var plan = try parseAndValidate(alloc, raw, .{
            .num_layers = 2,
            .hidden_size = 4,
            .is_hc_model = true,
        });
        defer plan.deinit();
        try std.testing.expectEqual(@as(u32, 5), plan.spec_version);
    }
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 6 } },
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
        try appendInt(&raw_list, alloc, u32, @backingInt(GgufValType.bool_t));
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
        try appendInt(&raw_list, alloc, u32, @backingInt(GgufValType.array_t));
        var d: usize = 0;
        while (d < 35) : (d += 1) {
            if (d + 1 < 35) {
                try appendInt(&raw_list, alloc, u32, @backingInt(GgufValType.array_t));
                try appendInt(&raw_list, alloc, u64, 1);
            } else {
                try appendInt(&raw_list, alloc, u32, @backingInt(GgufValType.u32_t));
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

// ---------------------------------------------------------------------------
// Native Activation-Space Programming (ASP): Builder, Validator, Oracle & Lowering
// ---------------------------------------------------------------------------

pub const ActProg = struct {
    allocator: std.mem.Allocator,
    insts: []ActProgInst,
    vecs: []f32,
    n_vecs: u32,
    hidden_size: u32,
    stream_conv: StreamConvention = .single,
    hc_count: u32 = 1,
    flags: u32 = 0,

    pub fn deinit(self: *ActProg) void {
        if (self.insts.len > 0) self.allocator.free(self.insts);
        if (self.vecs.len > 0) self.allocator.free(self.vecs);
        self.insts = &.{};
        self.vecs = &.{};
        self.n_vecs = 0;
    }
};

pub const ActProgBuilder = struct {
    allocator: std.mem.Allocator,
    hidden_size: u32,
    stream_conv: StreamConvention = .single,
    hc_count: u32 = 1,
    flags: u32 = 0,
    insts: std.ArrayListUnmanaged(ActProgInst) = .empty,
    vecs: std.ArrayListUnmanaged(f32) = .empty,
    n_vecs: u32 = 0,

    pub fn init(allocator: std.mem.Allocator, hidden_size: u32) ActProgBuilder {
        return .{ .allocator = allocator, .hidden_size = hidden_size };
    }

    pub fn deinit(self: *ActProgBuilder) void {
        self.insts.deinit(self.allocator);
        self.vecs.deinit(self.allocator);
    }

    pub fn addVec(self: *ActProgBuilder, v: []const f32) !u16 {
        if (self.hidden_size == 0 or v.len != self.hidden_size) return error.ActProgVecWidthMismatch;
        if (self.n_vecs >= ACT_PROG_MAX_VECS) return error.ActProgTooManyVecs;
        for (v) |x| if (!std.math.isFinite(x)) return error.ActProgNonFiniteParam;
        const idx: u16 = @intCast(self.n_vecs);
        try self.vecs.appendSlice(self.allocator, v);
        self.n_vecs += 1;
        return idx;
    }

    pub fn emit(self: *ActProgBuilder, inst: ActProgInst) !void {
        if (self.insts.items.len >= ACT_PROG_MAX_INSTS) return error.ActProgTooManyInsts;
        try self.insts.append(self.allocator, inst);
    }

    pub fn emitReadProbe(self: *ActProgBuilder, dst_reg: u8, vec_idx: u16, bias: f32, export_probe: bool) !void {
        try self.emit(.{
            .opcode = @backingInt(ActProgOpcode.read_probe),
            .dst_reg = dst_reg,
            .vec_idx = vec_idx,
            .param0 = bias,
            .flags = if (export_probe) ACT_FLAG_EXPORT_PROBE else 0,
        });
    }

    pub fn emitGate(self: *ActProgBuilder, dst_reg: u8, src_reg_a: u8, gate_fn: ActGateFn, tau: f32, margin: f32, unit_clamp: bool) !void {
        try self.emit(.{
            .opcode = @backingInt(ActProgOpcode.gate),
            .dst_reg = dst_reg,
            .src_reg_a = src_reg_a,
            .param0 = tau,
            .param1 = margin,
            .flags = @backingInt(gate_fn) | (if (unit_clamp) ACT_FLAG_UNIT_CLAMP else 0),
        });
    }

    pub fn emitConst(self: *ActProgBuilder, dst_reg: u8, val: f32) !void {
        try self.emit(.{ .opcode = @backingInt(ActProgOpcode.const_val), .dst_reg = dst_reg, .param0 = val });
    }

    pub fn emitRegOp(self: *ActProgBuilder, op: ActProgOpcode, dst_reg: u8, src_reg_a: u8, src_reg_b: u8) !void {
        try self.emit(.{
            .opcode = @backingInt(op),
            .dst_reg = dst_reg,
            .src_reg_a = src_reg_a,
            .src_reg_b = src_reg_b,
        });
    }

    pub fn emitAdd(self: *ActProgBuilder, src_reg_a: u8, vec_idx: u16, scale: f32, ignore_alpha: bool) !void {
        try self.emit(.{
            .opcode = @backingInt(ActProgOpcode.add),
            .src_reg_a = src_reg_a,
            .vec_idx = vec_idx,
            .param0 = scale,
            .flags = if (ignore_alpha) ACT_FLAG_IGNORE_ALPHA else 0,
        });
    }

    pub fn emitProject(self: *ActProgBuilder, src_reg_a: u8, vec_idx: u16, aux_idx: u16, scale: f32, bias: f32, ignore_alpha: bool) !void {
        try self.emit(.{
            .opcode = @backingInt(ActProgOpcode.project),
            .src_reg_a = src_reg_a,
            .vec_idx = vec_idx,
            .aux_idx = aux_idx,
            .param0 = scale,
            .param1 = bias,
            .flags = if (ignore_alpha) ACT_FLAG_IGNORE_ALPHA else 0,
        });
    }

    pub fn emitSetBasis(self: *ActProgBuilder, src_reg_a: u8, vec_idx: u16, aux_idx: u16, mix: f32, target: f32, ignore_alpha: bool) !void {
        try self.emit(.{
            .opcode = @backingInt(ActProgOpcode.set_basis),
            .src_reg_a = src_reg_a,
            .vec_idx = vec_idx,
            .aux_idx = aux_idx,
            .param0 = mix,
            .param1 = target,
            .flags = if (ignore_alpha) ACT_FLAG_IGNORE_ALPHA else 0,
        });
    }

    pub fn emitNormPreserve(self: *ActProgBuilder) !void {
        try self.emit(.{ .opcode = @backingInt(ActProgOpcode.norm_preserve) });
    }

    pub fn emitClampNorm(self: *ActProgBuilder, max_norm: f32) !void {
        try self.emit(.{ .opcode = @backingInt(ActProgOpcode.clamp_norm), .param0 = max_norm });
    }

    pub fn finish(self: *ActProgBuilder) !ActProg {
        try validateActProg(self.insts.items, self.vecs.items, self.n_vecs, self.hidden_size);
        const insts = try self.insts.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(insts);
        const vecs = try self.vecs.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(vecs);
        const n_vecs = self.n_vecs;
        self.n_vecs = 0;
        return .{
            .allocator = self.allocator,
            .insts = insts,
            .vecs = vecs,
            .n_vecs = n_vecs,
            .hidden_size = self.hidden_size,
            .stream_conv = self.stream_conv,
            .hc_count = self.hc_count,
            .flags = self.flags,
        };
    }
};

pub fn validateActProg(
    insts: []const ActProgInst,
    vecs: []const f32,
    n_vecs: u32,
    hidden_size: u32,
) !void {
    if (hidden_size == 0) return error.ActProgInvalidHiddenSize;
    if (insts.len == 0 or insts.len > ACT_PROG_MAX_INSTS) return error.ActProgInvalidLength;
    if (n_vecs > ACT_PROG_MAX_VECS) return error.ActProgTooManyVecs;
    const expected_vec_len = @as(usize, n_vecs) * @as(usize, hidden_size);
    if (vecs.len != expected_vec_len) return error.ActProgVecWidthMismatch;
    for (vecs) |v| if (!std.math.isFinite(v)) return error.ActProgNonFiniteParam;

    for (insts) |inst| {
        if (!std.math.isFinite(inst.param0) or !std.math.isFinite(inst.param1)) {
            return error.ActProgNonFiniteParam;
        }
        const op = std.enums.fromInt(ActProgOpcode, inst.opcode) orelse return error.ActProgInvalidOpcode;
        switch (op) {
            .nop, .norm_preserve => {},
            .clamp_norm => {
                if (inst.param0 < 0.0) return error.ActProgInvalidNormCap;
            },
            .const_val => {
                if (inst.dst_reg >= ACT_PROG_MAX_REGS) return error.ActProgRegOutOfBounds;
            },
            .read_probe => {
                if (inst.dst_reg >= ACT_PROG_MAX_REGS) return error.ActProgRegOutOfBounds;
                if (inst.vec_idx >= n_vecs) return error.ActProgVecOutOfBounds;
            },
            .gate => {
                if (inst.dst_reg >= ACT_PROG_MAX_REGS or inst.src_reg_a >= ACT_PROG_MAX_REGS) {
                    return error.ActProgRegOutOfBounds;
                }
                const gfn = std.enums.fromInt(ActGateFn, inst.flags & ACT_FLAG_GATE_MASK) orelse
                    return error.ActProgInvalidGateFn;
                if ((gfn == .clamp or gfn == .band) and inst.param0 > inst.param1) {
                    return error.ActProgInvalidGateRange;
                }
            },
            .add_reg, .sub_reg, .mul_reg, .min_reg, .max_reg => {
                if (inst.dst_reg >= ACT_PROG_MAX_REGS or
                    inst.src_reg_a >= ACT_PROG_MAX_REGS or
                    inst.src_reg_b >= ACT_PROG_MAX_REGS)
                {
                    return error.ActProgRegOutOfBounds;
                }
            },
            .add => {
                if (inst.src_reg_a >= ACT_PROG_MAX_REGS) return error.ActProgRegOutOfBounds;
                if (inst.vec_idx >= n_vecs) return error.ActProgVecOutOfBounds;
            },
            .project, .set_basis => {
                if (inst.src_reg_a >= ACT_PROG_MAX_REGS) return error.ActProgRegOutOfBounds;
                if (inst.vec_idx >= n_vecs or inst.aux_idx >= n_vecs) return error.ActProgVecOutOfBounds;
            },
        }
    }
}

fn evalActGateF64(x: f64, tau: f64, margin: f64, flags: u32) f64 {
    const gfn: ActGateFn = std.enums.fromInt(ActGateFn, flags & ACT_FLAG_GATE_MASK) orelse return 0.0;
    var g: f64 = switch (gfn) {
        .step => if (x > tau) 1.0 else 0.0,
        .relu => @max(0.0, x - tau),
        .sigmoid => blk: {
            const scale: f64 = if (margin == 0.0) 1.0 else margin;
            break :blk 1.0 / (1.0 + @exp(-((x - tau) * scale)));
        },
        .clamp => std.math.clamp(x, tau, margin),
        .band => if (x >= tau and x <= margin) 1.0 else 0.0,
    };
    if ((flags & ACT_FLAG_UNIT_CLAMP) != 0) {
        g = std.math.clamp(g, 0.0, 1.0);
    }
    return g;
}

/// CPU `f64` oracle matching `hix2_kir_act_prog_{f16,f32,bf16}` semantics across
/// all stream conventions (`single`, `mean`, `per_stream`, `concat`).
pub fn applyActProgHostStreams(
    prog: *const ActProg,
    alpha_eff: f32,
    vec: []f32,
    probe_out: ?[]f32,
) !void {
    try validateActProg(prog.insts, prog.vecs, prog.n_vecs, prog.hidden_size);
    const allow_zero = (prog.flags & ACT_PROG_ARG_FLAG_ALLOW_ZERO_ALPHA) != 0;
    if (!allow_zero and alpha_eff == 0.0) return;

    const d_len: usize = @intCast(prog.hidden_size);
    const eff_hc: usize = @intCast(@max(@as(u32, 1), prog.hc_count));
    const expected_len: usize = if (prog.stream_conv == .concat) d_len else d_len * eff_hc;
    std.debug.assert(vec.len == expected_len);

    const n_passes: usize = if (prog.stream_conv == .per_stream) eff_hc else 1;
    const n_mean_rows: usize = if (prog.stream_conv == .mean) eff_hc else 1;
    const inv_hc: f64 = if (prog.stream_conv == .mean) 1.0 / @as(f64, @floatFromInt(eff_hc)) else 1.0;

    var need_init_norm = false;
    for (prog.insts) |inst| {
        if (inst.opcode == @backingInt(ActProgOpcode.norm_preserve)) {
            need_init_norm = true;
            break;
        }
    }

    for (0..n_passes) |pass| {
        var regs: [ACT_PROG_MAX_REGS]f64 = @splat(0.0);
        const row_start: usize = if (prog.stream_conv == .per_stream) pass * d_len else 0;

        var init_norm_sq: f64 = 0.0;
        if (need_init_norm) {
            for (0..d_len) |d| {
                var s: f64 = 0.0;
                for (0..n_mean_rows) |c| s += @as(f64, vec[row_start + c * d_len + d]);
                const xv = s * inv_hc;
                init_norm_sq += xv * xv;
            }
        }

        for (prog.insts, 0..) |inst, pc| {
            const op: ActProgOpcode = @fromBackingInt(@intCast(inst.opcode));
            switch (op) {
                .nop => {},
                .read_probe => {
                    const v_base = @as(usize, inst.vec_idx) * d_len;
                    var dot: f64 = 0.0;
                    for (0..d_len) |d| {
                        var s: f64 = 0.0;
                        for (0..n_mean_rows) |c| s += @as(f64, vec[row_start + c * d_len + d]);
                        dot += (s * inv_hc) * @as(f64, prog.vecs[v_base + d]);
                    }
                    const val = dot + @as(f64, inst.param0);
                    regs[inst.dst_reg] = val;
                    if ((inst.flags & ACT_FLAG_EXPORT_PROBE) != 0) {
                        if (probe_out) |po| {
                            const out_idx = pass * prog.insts.len + pc;
                            if (out_idx < po.len) po[out_idx] = @floatCast(val);
                        }
                    }
                },
                .gate => {
                    regs[inst.dst_reg] = evalActGateF64(regs[inst.src_reg_a], inst.param0, inst.param1, inst.flags);
                },
                .const_val => regs[inst.dst_reg] = inst.param0,
                .add_reg => regs[inst.dst_reg] = regs[inst.src_reg_a] + regs[inst.src_reg_b],
                .sub_reg => regs[inst.dst_reg] = regs[inst.src_reg_a] - regs[inst.src_reg_b],
                .mul_reg => regs[inst.dst_reg] = regs[inst.src_reg_a] * regs[inst.src_reg_b],
                .min_reg => regs[inst.dst_reg] = @min(regs[inst.src_reg_a], regs[inst.src_reg_b]),
                .max_reg => regs[inst.dst_reg] = @max(regs[inst.src_reg_a], regs[inst.src_reg_b]),
                .add => {
                    const am: f64 = if ((inst.flags & ACT_FLAG_IGNORE_ALPHA) != 0) 1.0 else alpha_eff;
                    const coeff = am * regs[inst.src_reg_a] * @as(f64, inst.param0);
                    if (coeff != 0.0) {
                        const v_base = @as(usize, inst.vec_idx) * d_len;
                        for (0..d_len) |d| {
                            const delta = coeff * @as(f64, prog.vecs[v_base + d]);
                            for (0..n_mean_rows) |c| {
                                const idx = row_start + c * d_len + d;
                                vec[idx] = @floatCast(@as(f64, vec[idx]) + delta);
                            }
                        }
                    }
                },
                .project, .set_basis => {
                    const aux_base = @as(usize, inst.aux_idx) * d_len;
                    var dot: f64 = 0.0;
                    for (0..d_len) |d| {
                        var s: f64 = 0.0;
                        for (0..n_mean_rows) |c| s += @as(f64, vec[row_start + c * d_len + d]);
                        dot += (s * inv_hc) * @as(f64, prog.vecs[aux_base + d]);
                    }
                    const am: f64 = if ((inst.flags & ACT_FLAG_IGNORE_ALPHA) != 0) 1.0 else alpha_eff;
                    const term: f64 = if (op == .project) -(dot + @as(f64, inst.param1)) else (@as(f64, inst.param1) - dot);
                    const coeff = am * regs[inst.src_reg_a] * term * @as(f64, inst.param0);
                    if (coeff != 0.0) {
                        const v_base = @as(usize, inst.vec_idx) * d_len;
                        for (0..d_len) |d| {
                            const delta = coeff * @as(f64, prog.vecs[v_base + d]);
                            for (0..n_mean_rows) |c| {
                                const idx = row_start + c * d_len + d;
                                vec[idx] = @floatCast(@as(f64, vec[idx]) + delta);
                            }
                        }
                    }
                },
                .norm_preserve, .clamp_norm => {
                    var cur_sq: f64 = 0.0;
                    for (0..d_len) |d| {
                        var s: f64 = 0.0;
                        for (0..n_mean_rows) |c| s += @as(f64, vec[row_start + c * d_len + d]);
                        const xv = s * inv_hc;
                        cur_sq += xv * xv;
                    }
                    var scale: f64 = 1.0;
                    if (op == .norm_preserve) {
                        if (init_norm_sq == 0.0) {
                            scale = if (cur_sq > 0.0) 0.0 else 1.0;
                        } else if (cur_sq > 0.0) {
                            scale = @sqrt(init_norm_sq / cur_sq);
                        }
                    } else if (inst.param0 == 0.0) {
                        scale = if (cur_sq > 0.0) 0.0 else 1.0;
                    } else {
                        const max_n: f64 = inst.param0;
                        if (cur_sq > max_n * max_n) scale = max_n / @sqrt(cur_sq);
                    }
                    if (scale != 1.0) {
                        for (0..d_len) |d| {
                            for (0..n_mean_rows) |c| {
                                const idx = row_start + c * d_len + d;
                                vec[idx] = @floatCast(@as(f64, vec[idx]) * scale);
                            }
                        }
                    }
                },
            }
        }
    }
}

/// Lowers any validated GLP v1–v5 `SteeringPlan` layer into a native `ActProg`
/// with exact simultaneous read-before-write semantics (v1–v4 and v5 `rank <= 31`;
/// v5 `rank = 32..64` uses orthonormal sequential `SET_BASIS`).
/// For v1–v4, `alpha_eff` is ignored during lowering and supplied live at runtime;
/// for v5, `alpha_eff` selects the target anchor blend `(1+alpha)/2*pos + (1-alpha)/2*neg`.
pub fn lowerGlpPlanToActProg(
    allocator: std.mem.Allocator,
    plan: *const SteeringPlan,
    layer: u32,
    alpha_eff: f32,
) !ActProg {
    if (layer >= plan.num_layers) return error.GlpLayerOutOfRange;
    var b = ActProgBuilder.init(allocator, plan.hidden_size);
    errdefer b.deinit();
    b.stream_conv = plan.stream_conv;
    b.hc_count = plan.hc_count;

    if (!plan.layer_active[layer] or !plan.enabled) {
        try b.emit(.{ .opcode = @backingInt(ActProgOpcode.nop) });
        return b.finish();
    }

    const r: usize = @intCast(plan.rank);
    const d_len: usize = @intCast(plan.hidden_size);
    const dirs = plan.layerDirs(layer);
    const scales = plan.layerScales(layer);

    switch (plan.mode) {
        .add => {
            try b.emitConst(0, 1.0);
            for (0..r) |j| {
                const v_idx = try b.addVec(dirs[j * d_len .. (j + 1) * d_len]);
                try b.emitAdd(0, v_idx, scales[j], false);
            }
        },
        .project => {
            const probes = plan.layerProbes(layer);
            const biases = plan.layerBiases(layer);
            const taus = plan.layerTaus(layer);
            for (0..r) |j| {
                _ = try b.addVec(dirs[j * d_len .. (j + 1) * d_len]);
            }
            if (plan.has_probes) {
                for (0..r) |j| {
                    _ = try b.addVec(probes[j * d_len .. (j + 1) * d_len]);
                }
            }
            for (0..r) |j| {
                const w_idx: u16 = @intCast(if (plan.has_probes) r + j else j);
                const reg: u8 = @intCast(j);
                try b.emitReadProbe(reg, w_idx, -biases[j], false);
                if (plan.clamp == .relu) {
                    try b.emitGate(reg, reg, .relu, taus[j], 0.0, false);
                }
            }
            for (0..r) |j| {
                const reg: u8 = @intCast(j);
                try b.emitAdd(reg, @intCast(j), -scales[j], false);
            }
        },
        .set, .basis => {
            b.flags |= ACT_PROG_ARG_FLAG_ALLOW_ZERO_ALPHA;
            const slot = @as(usize, layer) * r;
            for (0..r) |j| {
                _ = try b.addVec(dirs[j * d_len .. (j + 1) * d_len]);
            }
            if (plan.gate == .linear) {
                for (0..r) |j| {
                    const gw_off = (slot + j) * d_len;
                    _ = try b.addVec(plan.gate_w[gw_off .. gw_off + d_len]);
                }
            }
            const gfn: ActGateFn = switch (plan.gate_activation) {
                .identity => .clamp,
                .sigmoid => .sigmoid,
                .relu => .relu,
            };
            const g_tau: f32 = 0.0;
            const g_margin: f32 = 1.0;

            if (r <= 31) {
                for (0..r) |j| {
                    try b.emitReadProbe(@intCast(j), @intCast(j), 0.0, false);
                }
                if (plan.gate == .linear) {
                    for (0..r) |j| {
                        const greg: u8 = @intCast(32 + j);
                        try b.emitReadProbe(greg, @intCast(r + j), plan.gate_b[slot + j], false);
                        try b.emitGate(greg, greg, gfn, g_tau, g_margin, true);
                    }
                } else {
                    try b.emitConst(32, 1.0);
                }
                for (0..r) |j| {
                    const pos = plan.targets_pos[slot + j];
                    const neg = plan.targets_neg[slot + j];
                    const target: f32 = @floatCast(((1.0 + @as(f64, alpha_eff)) * 0.5) * pos +
                        ((1.0 - @as(f64, alpha_eff)) * 0.5) * neg);
                    const qreg: u8 = @intCast(j);
                    const greg: u8 = if (plan.gate == .linear) @intCast(32 + j) else 32;
                    try b.emitConst(63, target);
                    try b.emitRegOp(.sub_reg, qreg, 63, qreg);
                    try b.emitRegOp(.mul_reg, qreg, greg, qreg);
                    try b.emitAdd(qreg, @intCast(j), plan.basis_mix[slot + j], true);
                }
            } else {
                if (plan.gate == .linear) {
                    for (0..r) |j| {
                        const greg: u8 = @intCast(j);
                        try b.emitReadProbe(greg, @intCast(r + j), plan.gate_b[slot + j], false);
                        try b.emitGate(greg, greg, gfn, g_tau, g_margin, true);
                    }
                } else {
                    try b.emitConst(0, 1.0);
                }
                for (0..r) |j| {
                    const pos = plan.targets_pos[slot + j];
                    const neg = plan.targets_neg[slot + j];
                    const target: f32 = @floatCast(((1.0 + @as(f64, alpha_eff)) * 0.5) * pos +
                        ((1.0 - @as(f64, alpha_eff)) * 0.5) * neg);
                    const greg: u8 = if (plan.gate == .linear) @intCast(j) else 0;
                    try b.emitSetBasis(greg, @intCast(j), @intCast(j), plan.basis_mix[slot + j], target, true);
                }
            }
        },
    }
    return b.finish();
}

test "GLP v5 basis rank-2 parses and applies target/gate" {
    const alloc = std.testing.allocator;
    const kvs = [_]TestKvEntry{
        .{ .key = "glp.spec_version", .val = .{ .u32_v = 5 } },
        .{ .key = "glp.mode", .val = .{ .str = "basis" } },
        .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
        .{ .key = "glp.rank", .val = .{ .u32_v = 2 } },
        .{ .key = "glp.orthonormal", .val = .{ .bool_v = true } },
        .{ .key = "glp.gate", .val = .{ .str = "linear" } },
        .{ .key = "glp.gate.activation", .val = .{ .str = "sigmoid" } },
        .{ .key = "glp.alpha_default", .val = .{ .f32_v = 0.0 } },
    };
    const q0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const q1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    const pos = [_]f32{ 3.0, 1.0 };
    const neg = [_]f32{ 1.0, -1.0 };
    const mix = [_]f32{ 1.0, 1.0 };
    const gw0 = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const gw1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    const zero = [_]f32{0.0};
    const ten = [_]f32{10.0};
    const tensors = [_]TestTensor{
        .{ .name = "basis.Q.0.0", .data = &q0 },
        .{ .name = "basis.Q.0.1", .data = &q1 },
        .{ .name = "basis.target.pos.0", .data = &pos },
        .{ .name = "basis.target.neg.0", .data = &neg },
        .{ .name = "basis.mix.0", .data = &mix },
        .{ .name = "gate.w.0.0", .data = &gw0 },
        .{ .name = "gate.b.0.0", .data = &ten },
        .{ .name = "gate.w.0.1", .data = &gw1 },
        .{ .name = "gate.b.0.1", .data = &zero },
    };
    const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
    defer alloc.free(raw);
    var plan = try parseAndValidate(alloc, raw, .{ .num_layers = 1, .hidden_size = 4 });
    defer plan.deinit();
    try std.testing.expectEqual(Mode.basis, plan.mode);
    try std.testing.expectEqual(@as(u32, 2), plan.rank);
    try std.testing.expectEqual(Gate.linear, plan.gate);
    try std.testing.expectEqual(GateActivation.sigmoid, plan.gate_activation);

    var x = [_]f32{ 0.5, 0.5, 0.0, 0.0 };
    applySteerHostStreams(&plan, 0, 0.0, 1, &x);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), x[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.18877), x[1], 1e-4);

    // Lower GLP v5 basis rank-2 to ASP and verify exact parity
    var prog = try lowerGlpPlanToActProg(alloc, &plan, 0, 0.0);
    defer prog.deinit();
    var x_asp = [_]f32{ 0.5, 0.5, 0.0, 0.0 };
    try applyActProgHostStreams(&prog, 0.0, &x_asp, null);
    for (x, x_asp) |a, b_v| try std.testing.expectApproxEqAbs(a, b_v, 1e-6);
}

test "GLP v5 basis rank-3 parses three orthogonal axes and gates" {
    const alloc = std.testing.allocator;
    const kvs = [_]TestKvEntry{
        .{ .key = "glp.spec_version", .val = .{ .u32_v = 5 } },
        .{ .key = "glp.mode", .val = .{ .str = "basis" } },
        .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
        .{ .key = "glp.rank", .val = .{ .u32_v = 3 } },
        .{ .key = "glp.orthonormal", .val = .{ .bool_v = true } },
        .{ .key = "glp.gate", .val = .{ .str = "linear" } },
        .{ .key = "glp.gate.activation", .val = .{ .str = "sigmoid" } },
        .{ .key = "glp.alpha_default", .val = .{ .f32_v = 0.0 } },
    };
    const q0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const q1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    const q2 = [_]f32{ 0.0, 0.0, 1.0, 0.0 };
    const pos = [_]f32{ 3.0, 1.0, 2.0 };
    const neg = [_]f32{ 1.0, -1.0, 0.0 };
    const mix = [_]f32{ 1.0, 1.0, 1.0 };
    const gw0 = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const gw1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    const gw2 = [_]f32{ 0.0, 0.0, 1.0, 0.0 };
    const zero = [_]f32{0.0};
    const ten = [_]f32{10.0};
    const tensors = [_]TestTensor{
        .{ .name = "basis.Q.0.0", .data = &q0 },
        .{ .name = "basis.Q.0.1", .data = &q1 },
        .{ .name = "basis.Q.0.2", .data = &q2 },
        .{ .name = "basis.target.pos.0", .data = &pos },
        .{ .name = "basis.target.neg.0", .data = &neg },
        .{ .name = "basis.mix.0", .data = &mix },
        .{ .name = "gate.w.0.0", .data = &gw0 },
        .{ .name = "gate.b.0.0", .data = &ten },
        .{ .name = "gate.w.0.1", .data = &gw1 },
        .{ .name = "gate.b.0.1", .data = &zero },
        .{ .name = "gate.w.0.2", .data = &gw2 },
        .{ .name = "gate.b.0.2", .data = &zero },
    };
    const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
    defer alloc.free(raw);
    var plan = try parseAndValidate(alloc, raw, .{ .num_layers = 1, .hidden_size = 4 });
    defer plan.deinit();
    try std.testing.expectEqual(Mode.basis, plan.mode);
    try std.testing.expectEqual(@as(u32, 3), plan.rank);
    try std.testing.expectEqual(Gate.linear, plan.gate);

    var x = [_]f32{ 0.5, 0.5, 0.5, 0.0 };
    applySteerHostStreams(&plan, 0, 0.0, 1, &x);
    for (x) |v| try std.testing.expect(std.math.isFinite(v));
    try std.testing.expect(@abs(x[0] - 0.5) > 1e-3);

    var prog = try lowerGlpPlanToActProg(alloc, &plan, 0, 0.7);
    defer prog.deinit();
    var x_ref = [_]f32{ 0.5, 0.5, 0.5, 0.0 };
    var x_asp = x_ref;
    applySteerHostStreams(&plan, 0, 0.7, 1, &x_ref);
    try applyActProgHostStreams(&prog, 0.7, &x_asp, null);
    for (x_ref, x_asp) |a, b_v| try std.testing.expectApproxEqAbs(a, b_v, 1e-6);
}

test "ASP builder validates bounds and oracle executes all opcodes and stream modes" {
    const alloc = std.testing.allocator;
    const e0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const e1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };

    // Validator rejections
    try std.testing.expectError(error.ActProgInvalidLength, validateActProg(&.{}, &.{}, 0, 4));
    try std.testing.expectError(
        error.ActProgRegOutOfBounds,
        validateActProg(&.{.{ .opcode = @backingInt(ActProgOpcode.const_val), .dst_reg = 64 }}, &.{}, 0, 4),
    );
    try std.testing.expectError(
        error.ActProgVecOutOfBounds,
        validateActProg(&.{.{ .opcode = @backingInt(ActProgOpcode.read_probe), .dst_reg = 0, .vec_idx = 1 }}, &e0, 1, 4),
    );
    try std.testing.expectError(
        error.ActProgInvalidGateRange,
        validateActProg(&.{.{
            .opcode = @backingInt(ActProgOpcode.gate),
            .dst_reg = 0,
            .src_reg_a = 0,
            .param0 = 2.0,
            .param1 = 1.0,
            .flags = @backingInt(ActGateFn.band),
        }}, &.{}, 0, 4),
    );
    try std.testing.expectError(
        error.ActProgInvalidNormCap,
        validateActProg(&.{.{
            .opcode = @backingInt(ActProgOpcode.clamp_norm),
            .param0 = -1.0,
        }}, &.{}, 0, 4),
    );
    try std.testing.expectError(
        error.ActProgNonFiniteParam,
        validateActProg(&.{.{
            .opcode = @backingInt(ActProgOpcode.const_val),
            .param0 = std.math.nan(f32),
        }}, &.{}, 0, 4),
    );

    // Full opcode exercise: READ_PROBE(+export), GATE(step/relu/sigmoid/clamp/band),
    // CONST, ADD/SUB/MUL/MIN/MAX_REG, ADD, PROJECT, SET_BASIS, NORM_PRESERVE, CLAMP_NORM
    var b = ActProgBuilder.init(alloc, 4);
    defer b.deinit();
    const v0 = try b.addVec(&e0);
    const v1 = try b.addVec(&e1);
    try b.emitReadProbe(0, v0, 0.5, true); // reg0 = 2.5
    try b.emitGate(1, 0, .step, 2.0, 0.0, false); // reg1 = 1.0
    try b.emitGate(2, 0, .relu, 1.0, 0.0, false); // reg2 = 1.5
    try b.emitGate(3, 0, .sigmoid, 2.5, 0.0, true); // reg3 = 0.5
    try b.emitGate(4, 0, .clamp, 0.0, 1.25, false); // reg4 = 1.25
    try b.emitGate(5, 0, .band, 2.0, 3.0, false); // reg5 = 1.0
    try b.emitConst(6, 2.0);
    try b.emitRegOp(.add_reg, 7, 1, 5); // 2.0
    try b.emitRegOp(.sub_reg, 8, 7, 3); // 1.5
    try b.emitRegOp(.mul_reg, 9, 8, 6); // 3.0
    try b.emitRegOp(.min_reg, 10, 9, 4); // 1.25
    try b.emitRegOp(.max_reg, 11, 10, 2); // 1.5
    try b.emitAdd(1, v1, 2.0, false); // x[1] += alpha * 1.0 * 2.0
    try b.emitProject(1, v0, v0, 1.0, -0.5, false); // x[0] -= alpha * (x[0] - 0.5)
    try b.emitSetBasis(1, v1, v1, 1.0, 4.0, false); // x[1] += alpha * (4.0 - x[1])
    try b.emitNormPreserve();
    try b.emitClampNorm(2.0);
    var prog = try b.finish();
    defer prog.deinit();

    // alpha = 0 bit-exact no-op
    var x_zero = [_]f32{ 2.0, 1.0, 0.0, 0.0 };
    try applyActProgHostStreams(&prog, 0.0, &x_zero, null);
    try std.testing.expectEqualSlices(f32, &.{ 2.0, 1.0, 0.0, 0.0 }, &x_zero);

    // alpha = 1
    var x = [_]f32{ 2.0, 1.0, 0.0, 0.0 };
    var probes: [32]f32 = @splat(0.0);
    try applyActProgHostStreams(&prog, 1.0, &x, &probes);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), probes[0], 1e-6);
    const norm = @sqrt(@as(f64, x[0]) * x[0] + @as(f64, x[1]) * x[1] + @as(f64, x[2]) * x[2] + @as(f64, x[3]) * x[3]);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), norm, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5 / @sqrt(0.25 + 16.0) * 2.0), x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0 / @sqrt(0.25 + 16.0) * 2.0), x[1], 1e-5);

    // per_stream executes independently per HC row
    var bp = ActProgBuilder.init(alloc, 4);
    defer bp.deinit();
    bp.stream_conv = .per_stream;
    bp.hc_count = 2;
    const pv0 = try bp.addVec(&e0);
    try bp.emitReadProbe(0, pv0, 0.0, true);
    try bp.emitGate(1, 0, .step, 1.0, 0.0, false);
    try bp.emitProject(1, pv0, pv0, 1.0, 0.0, false);
    var pprog = try bp.finish();
    defer pprog.deinit();
    var xs = [_]f32{
        2.0, 0.0, 0.0, 0.0, // stream 0 > 1.0 -> nullified
        0.5, 0.0, 0.0, 0.0, // stream 1 <= 1.0 -> untouched
    };
    var p_out: [6]f32 = @splat(0.0);
    try applyActProgHostStreams(&pprog, 1.0, &xs, &p_out);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), xs[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), xs[4], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), p_out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), p_out[3], 1e-6);
}

test "GLP v4 oblique relu lowers to ASP with exact parity" {
    const alloc = std.testing.allocator;
    const d0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const d1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    const w0 = [_]f32{ 1.0, 0.0, 0.5, 0.0 };
    const w1 = [_]f32{ 0.0, 1.0, 0.0, 0.25 };
    const kvs = [_]TestKvEntry{
        .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
        .{ .key = "glp.mode", .val = .{ .str = "project" } },
        .{ .key = "glp.rank", .val = .{ .u32_v = 2 } },
        .{ .key = "glp.orthonormal", .val = .{ .bool_v = true } },
        .{ .key = "glp.clamp", .val = .{ .str = "relu" } },
        .{ .key = "glp.orientation_margin", .val = .{ .str = "0.0:1.0,0.1:1.0" } },
        .{ .key = "glp.layer_biases", .val = .{ .str = "0.0:0.25,0.1:-0.5" } },
        .{ .key = "glp.layer_taus", .val = .{ .str = "0.0:0.1,0.1:0.2" } },
        .{ .key = "glp.dir_scales", .val = .{ .str = "1.0,0.75" } },
        .{ .key = "glp.stream_convention", .val = .{ .str = "mean" } },
    };
    const tensors = [_]TestTensor{
        .{ .name = "direction.0", .data = &d0 },
        .{ .name = "direction.0.1", .data = &d1 },
        .{ .name = "probe.0", .data = &w0 },
        .{ .name = "probe.0.1", .data = &w1 },
    };
    const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
    defer alloc.free(raw);
    var plan = try parseAndValidate(alloc, raw, .{ .num_layers = 1, .hidden_size = 4, .hc_count = 2, .is_hc_model = true });
    defer plan.deinit();

    var prog = try lowerGlpPlanToActProg(alloc, &plan, 0, 1.0);
    defer prog.deinit();
    var x_ref = [_]f32{ 1.0, 0.2, 0.4, 0.8, 1.4, -0.1, 0.2, 0.0 };
    var x_asp = x_ref;
    applySteerHostStreams(&plan, 0, 1.35, 2, &x_ref);
    try applyActProgHostStreams(&prog, 1.35, &x_asp, null);
    for (x_ref, x_asp) |a, b_v| try std.testing.expectApproxEqAbs(a, b_v, 1e-6);
}

test "GLP v5 basis honors hc_count=4 mean, per_stream, and single conventions" {
    const alloc = std.testing.allocator;
    const kvs = [_]TestKvEntry{
        .{ .key = "glp.spec_version", .val = .{ .u32_v = 5 } },
        .{ .key = "glp.mode", .val = .{ .str = "basis" } },
        .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
        .{ .key = "glp.rank", .val = .{ .u32_v = 2 } },
        .{ .key = "glp.orthonormal", .val = .{ .bool_v = true } },
        .{ .key = "glp.gate", .val = .{ .str = "linear" } },
        .{ .key = "glp.gate.activation", .val = .{ .str = "sigmoid" } },
        .{ .key = "glp.alpha_default", .val = .{ .f32_v = 0.0 } },
    };
    const q0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const q1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    const pos = [_]f32{ 3.0, 1.0 };
    const neg = [_]f32{ 1.0, -1.0 };
    const mix = [_]f32{ 1.0, 1.0 };
    const gw0 = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const gw1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    const zero = [_]f32{0.0};
    const ten = [_]f32{10.0};
    const tensors = [_]TestTensor{
        .{ .name = "basis.Q.0.0", .data = &q0 },
        .{ .name = "basis.Q.0.1", .data = &q1 },
        .{ .name = "basis.target.pos.0", .data = &pos },
        .{ .name = "basis.target.neg.0", .data = &neg },
        .{ .name = "basis.mix.0", .data = &mix },
        .{ .name = "gate.w.0.0", .data = &gw0 },
        .{ .name = "gate.b.0.0", .data = &ten },
        .{ .name = "gate.w.0.1", .data = &gw1 },
        .{ .name = "gate.b.0.1", .data = &zero },
    };
    const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
    defer alloc.free(raw);
    var plan = try parseAndValidate(alloc, raw, .{ .num_layers = 1, .hidden_size = 4, .hc_count = 4, .is_hc_model = true });
    defer plan.deinit();
    try std.testing.expectEqual(StreamConvention.mean, plan.stream_conv);

    const init_hc = [_]f32{
        0.2, 0.0, 1.0, 0.0,
        0.4, 0.5, 2.0, 0.0,
        0.6, 1.0, 3.0, 0.0,
        0.8, 0.5, 4.0, 0.0,
    };

    // mean: updates all 4 HC rows by the same delta from the mean [0.5, 0.5, 2.5, 0.0]
    var x_mean = init_hc;
    var x_mean_asp = init_hc;
    applySteerHostStreams(&plan, 0, 0.0, 4, &x_mean);
    var prog_mean = try lowerGlpPlanToActProg(alloc, &plan, 0, 0.0);
    defer prog_mean.deinit();
    try applyActProgHostStreams(&prog_mean, 0.0, &x_mean_asp, null);
    for (x_mean, x_mean_asp) |a, b_v| try std.testing.expectApproxEqAbs(a, b_v, 1e-6);
    for (0..4) |c| {
        try std.testing.expectApproxEqAbs(x_mean[c * 4 + 0] - init_hc[c * 4 + 0], 1.5, 1e-3);
        try std.testing.expectApproxEqAbs(x_mean[c * 4 + 1] - init_hc[c * 4 + 1], -0.31123, 1e-4);
        try std.testing.expectEqual(init_hc[c * 4 + 2], x_mean[c * 4 + 2]);
    }

    // per_stream: each HC row updated independently
    plan.stream_conv = .per_stream;
    var x_ps = init_hc;
    var x_ps_asp = init_hc;
    applySteerHostStreams(&plan, 0, 0.0, 4, &x_ps);
    var prog_ps = try lowerGlpPlanToActProg(alloc, &plan, 0, 0.0);
    defer prog_ps.deinit();
    try applyActProgHostStreams(&prog_ps, 0.0, &x_ps_asp, null);
    for (x_ps, x_ps_asp) |a, b_v| try std.testing.expectApproxEqAbs(a, b_v, 1e-6);
    for (0..4) |c| {
        try std.testing.expectApproxEqAbs(@as(f32, 2.0), x_ps[c * 4 + 0], 1e-3);
    }

    // single: updates only stream 0; streams 1..3 untouched
    plan.stream_conv = .single;
    var x_s = init_hc;
    var x_s_asp = init_hc;
    applySteerHostStreams(&plan, 0, 0.0, 4, &x_s);
    var prog_s = try lowerGlpPlanToActProg(alloc, &plan, 0, 0.0);
    defer prog_s.deinit();
    try applyActProgHostStreams(&prog_s, 0.0, &x_s_asp, null);
    for (x_s, x_s_asp) |a, b_v| try std.testing.expectApproxEqAbs(a, b_v, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), x_s[0], 1e-3);
    for (4..16) |idx| try std.testing.expectEqual(init_hc[idx], x_s[idx]);
}

test "GLP v5 rank-1 set and basis reject non-unit axis vector" {
    const alloc = std.testing.allocator;
    const bad_q = [_]f32{ 2.0, 0.0, 0.0, 0.0 };
    const pos = [_]f32{3.0};
    const neg = [_]f32{1.0};
    inline for (.{
        .{ .mode = "set", .q_name = "direction.0", .pos_name = "target.pos.0", .neg_name = "target.neg.0" },
        .{ .mode = "basis", .q_name = "basis.Q.0.0", .pos_name = "basis.target.pos.0", .neg_name = "basis.target.neg.0" },
    }) |cfg| {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 5 } },
            .{ .key = "glp.mode", .val = .{ .str = cfg.mode } },
            .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
            .{ .key = "glp.rank", .val = .{ .u32_v = 1 } },
        };
        const tensors = [_]TestTensor{
            .{ .name = cfg.q_name, .data = &bad_q },
            .{ .name = cfg.pos_name, .data = &pos },
            .{ .name = cfg.neg_name, .data = &neg },
        };
        const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
        defer alloc.free(raw);
        try std.testing.expectError(error.GlpNonOrthonormalBasis, parseAndValidate(alloc, raw, .{
            .num_layers = 1,
            .hidden_size = 4,
        }));
    }
}

test "GLP v5 set and basis accept explicit stream_convention per_stream and concat" {
    const alloc = std.testing.allocator;
    const init_hc = [_]f32{
        0.2, 0.0, 1.0, 0.0,
        0.4, 0.5, 2.0, 0.0,
        0.6, 1.0, 3.0, 0.0,
        0.8, 0.5, 4.0, 0.0,
    };

    // 1. basis + per_stream (width H=4)
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 5 } },
            .{ .key = "glp.mode", .val = .{ .str = "basis" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "per_stream" } },
            .{ .key = "glp.rank", .val = .{ .u32_v = 2 } },
            .{ .key = "glp.orthonormal", .val = .{ .bool_v = true } },
            .{ .key = "glp.gate", .val = .{ .str = "linear" } },
            .{ .key = "glp.gate.activation", .val = .{ .str = "sigmoid" } },
        };
        const q0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
        const q1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
        const pos = [_]f32{ 3.0, 1.0 };
        const neg = [_]f32{ 1.0, -1.0 };
        const gw0 = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
        const gw1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
        const ten = [_]f32{10.0};
        const zero = [_]f32{0.0};
        const tensors = [_]TestTensor{
            .{ .name = "basis.Q.0.0", .data = &q0 },
            .{ .name = "basis.Q.0.1", .data = &q1 },
            .{ .name = "basis.target.pos.0", .data = &pos },
            .{ .name = "basis.target.neg.0", .data = &neg },
            .{ .name = "gate.w.0.0", .data = &gw0 },
            .{ .name = "gate.b.0.0", .data = &ten },
            .{ .name = "gate.w.0.1", .data = &gw1 },
            .{ .name = "gate.b.0.1", .data = &zero },
        };
        const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
        defer alloc.free(raw);
        var plan = try parseAndValidate(alloc, raw, .{ .num_layers = 1, .hidden_size = 4, .hc_count = 4, .is_hc_model = true });
        defer plan.deinit();
        try std.testing.expectEqual(StreamConvention.per_stream, plan.stream_conv);
        try std.testing.expectEqual(@as(u32, 4), plan.hidden_size);

        var x_ref = init_hc;
        var x_asp = init_hc;
        applySteerHostStreams(&plan, 0, 0.0, 4, &x_ref);
        var prog = try lowerGlpPlanToActProg(alloc, &plan, 0, 0.0);
        defer prog.deinit();
        try applyActProgHostStreams(&prog, 0.0, &x_asp, null);
        for (x_ref, x_asp) |a, b_v| try std.testing.expectApproxEqAbs(a, b_v, 1e-6);
        for (0..4) |c| try std.testing.expectApproxEqAbs(@as(f32, 2.0), x_ref[c * 4 + 0], 1e-3);
    }

    // 2. set + concat (width S*H=16, including gate.w width S*H=16)
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 5 } },
            .{ .key = "glp.mode", .val = .{ .str = "set" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "concat" } },
            .{ .key = "glp.rank", .val = .{ .u32_v = 1 } },
            .{ .key = "glp.gate", .val = .{ .str = "linear" } },
            .{ .key = "glp.gate.activation", .val = .{ .str = "sigmoid" } },
        };
        var q_cat: [16]f32 = @splat(0.0);
        q_cat[12] = 1.0; // acts on stream 3, dim 0
        var gw_cat: [16]f32 = @splat(0.0);
        const gb = [_]f32{10.0};
        const pos = [_]f32{5.0};
        const neg = [_]f32{1.0};
        const tensors = [_]TestTensor{
            .{ .name = "direction.0", .data = &q_cat },
            .{ .name = "target.pos.0", .data = &pos },
            .{ .name = "target.neg.0", .data = &neg },
            .{ .name = "gate.w.0.0", .data = &gw_cat },
            .{ .name = "gate.b.0.0", .data = &gb },
        };
        const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
        defer alloc.free(raw);
        var plan = try parseAndValidate(alloc, raw, .{ .num_layers = 1, .hidden_size = 4, .hc_count = 4, .is_hc_model = true });
        defer plan.deinit();
        try std.testing.expectEqual(StreamConvention.concat, plan.stream_conv);
        try std.testing.expectEqual(@as(u32, 16), plan.hidden_size);

        var x_ref = init_hc;
        var x_asp = init_hc;
        applySteerHostStreams(&plan, 0, 0.0, 4, &x_ref);
        var prog = try lowerGlpPlanToActProg(alloc, &plan, 0, 0.0);
        defer prog.deinit();
        try applyActProgHostStreams(&prog, 0.0, &x_asp, null);
        for (x_ref, x_asp) |a, b_v| try std.testing.expectApproxEqAbs(a, b_v, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 3.0), x_ref[12], 1e-3);
        try std.testing.expectEqual(init_hc[0], x_ref[0]);

        // Reject concat on non-stream site with hc_count > 1
        const bad_kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 5 } },
            .{ .key = "glp.mode", .val = .{ .str = "set" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "attn_out_pre_residual" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "concat" } },
            .{ .key = "glp.rank", .val = .{ .u32_v = 1 } },
        };
        const bad_raw = try buildTestGguf(alloc, &bad_kvs, &tensors, false);
        defer alloc.free(bad_raw);
        try std.testing.expectError(error.GlpUnsupportedStreamConvention, parseAndValidate(alloc, bad_raw, .{
            .num_layers = 1,
            .hidden_size = 4,
            .hc_count = 4,
            .is_hc_model = true,
        }));
    }

    // 3. basis + concat rejects H-wide tensor (must be S*H=16)
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 5 } },
            .{ .key = "glp.mode", .val = .{ .str = "basis" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "concat" } },
            .{ .key = "glp.rank", .val = .{ .u32_v = 1 } },
        };
        const bad_q = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
        const pos = [_]f32{2.0};
        const neg = [_]f32{0.0};
        const tensors = [_]TestTensor{
            .{ .name = "basis.Q.0.0", .data = &bad_q },
            .{ .name = "basis.target.pos.0", .data = &pos },
            .{ .name = "basis.target.neg.0", .data = &neg },
        };
        const raw = try buildTestGguf(alloc, &kvs, &tensors, false);
        defer alloc.free(raw);
        try std.testing.expectError(error.GlpHiddenSizeMismatch, parseAndValidate(alloc, raw, .{
            .num_layers = 1,
            .hidden_size = 4,
            .hc_count = 4,
            .is_hc_model = true,
        }));
    }
}
