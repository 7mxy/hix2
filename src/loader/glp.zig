// Pure-Zig weightle.ss GLP (spec_version 1..3) steering loader & conformance validator.
// Attribution: GLP (GGUF Layer Projection) specification & weightle.ss reference design by
// Matthieu Suiche (@msuiche / Matt Suiche) — https://github.com/msuiche/weightless
// (https://weightless.msuiche.com), with thanks to the weightle.ss contributors
// (@mgdowd, @Thireus, @robertelee78, @othexmr, @mrexodia, @TysAIs, @loanengine99-jpg).

const std = @import("std");

pub const ATTRIBUTION = "weightle.ss GLP spec_version 3 by Matt Suiche (@msuiche) - https://github.com/msuiche/weightless";

pub const Mode = enum {
    add,
    project,
};

pub const HookPoint = enum {
    residual_stream_post_layer,
    ffn_out_pre_residual,
    attn_out_pre_residual,
    hc_fold_pre_engram,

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
};

pub const LoadOptions = struct {
    num_layers: u32,
    hidden_size: u32,
    hc_count: u32 = 1,
    is_hc_model: bool = false,
    allow_hook_mismatch: bool = false,
    expected_hook_point: ?HookPoint = null,
    /// Optional bitmask or slice of enabled layer indices (null = all layers present in file).
    layer_filter: ?[]const bool = null,
};

pub const SteeringPlan = struct {
    allocator: std.mem.Allocator,
    spec_version: u32,
    mode: Mode,
    hook_point: HookPoint,
    derived_at: ?[]u8,
    content_sha256: ?[64]u8,
    alpha_default: f32,
    rank: u32,
    orthonormal: bool,
    num_layers: u32,
    hidden_size: u32,
    /// Dense zero-padded direction stack [num_layers, rank, hidden_size] (f32, row-major).
    dirs_f32: []f32,
    /// Dense per-(layer, component) multiplier [num_layers, rank]:
    /// effective alpha for layer L, component j is `alpha_eff * dir_layer_scales[L * rank + j]`
    /// (zero for unsteered/filtered layers so GPU kernels run unconditionally without branches).
    dir_layer_scales: []f32,
    /// Per-layer boolean indicating whether layer L has any non-zero direction.
    layer_active: []bool,
    /// Non-fatal conformance warnings (e.g. derived_at != hook_point).
    warnings: [][]u8,

    pub fn deinit(self: *SteeringPlan) void {
        if (self.derived_at) |d| self.allocator.free(d);
        self.allocator.free(self.dirs_f32);
        self.allocator.free(self.dir_layer_scales);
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

    pub fn layerScales(self: *const SteeringPlan, layer: u32) []const f32 {
        const l: usize = @intCast(layer);
        const r: usize = @intCast(self.rank);
        const start = l * r;
        return self.dir_layer_scales[start .. start + r];
    }
};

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

const TensorEntry = struct {
    layer: u32,
    comp: u32,
    offset: u64,
};

fn parseDirectionName(name: []const u8) !struct { layer: u32, comp: u32 } {
    if (!std.mem.startsWith(u8, name, "direction.")) return error.GlpUnexpectedTensorName;
    const rest = name["direction.".len..];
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
    // GLP steering files are small rank-k dense f32 direction GGUFs (16 MiB cap covers >250k floats*64L).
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
    var alpha_default: f32 = 1.0;
    var rank: u32 = 1;
    var orthonormal_seen = false;
    var orthonormal_val = false;
    var dir_scales_opt: ?[]const u8 = null;
    var layer_scales_opt: ?[]const u8 = null;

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
                    if (v > 3) return error.GlpUnsupportedSpecVersion;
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
            if (rank == 0 or rank > 64) return error.GlpInvalidRank;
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

    // Rule 7-9: spec_version validation
    if (spec_version == 0 or spec_version > 3) return error.GlpUnsupportedSpecVersion;
    if (spec_version == 1 and (rank > 1 or dir_scales_opt != null or layer_scales_opt != null)) {
        return error.GlpFeatureRequiresSpecV2;
    }

    // Rule 3 & 8: hook_point validation
    const hook_point: HookPoint = if (hook_opt) |hs| try HookPoint.fromStr(hs) else .residual_stream_post_layer;
    if (hook_point == .hc_fold_pre_engram) {
        if (spec_version < 3) return error.GlpHookRequiresSpecV3;
        if (!opts.is_hc_model) return error.GlpHookUnsupportedForModel;
    }
    if (opts.expected_hook_point) |exp_hp| {
        if (hook_point != exp_hp and !opts.allow_hook_mismatch) {
            return error.GlpHookPointMismatch;
        }
    }

    // Rule 9: orthonormal required for rank > 1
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

    const tensor_count: usize = @intCast(tensor_count_u64);
    const entries = try allocator.alloc(TensorEntry, tensor_count);
    defer allocator.free(entries);

    var plan_hidden_size: u32 = opts.hidden_size;
    var t_i: usize = 0;
    while (t_i < tensor_count) : (t_i += 1) {
        const name = try rd.readStr();
        const n_dims = try rd.readInt(u32);
        if (n_dims != 1) return error.GlpInvalidTensorRank;
        const d0 = try rd.readInt(u64);
        if (t_i == 0 and hook_point == .residual_stream_post_layer and opts.is_hc_model and opts.hc_count > 1 and
            d0 == @as(u64, opts.hidden_size) * @as(u64, opts.hc_count))
        {
            plan_hidden_size = @intCast(d0);
        }
        if (d0 != plan_hidden_size) return error.GlpHiddenSizeMismatch;

        const ggml_type = try rd.readInt(u32);
        if (ggml_type != 0) return error.GlpUnsupportedTensorDtype; // 0 == GGML_TYPE_F32
        const off = try rd.readInt(u64);
        if ((off % alignment) != 0) return error.GlpMisalignedTensorOffset;

        const parsed = try parseDirectionName(name);
        if (parsed.layer >= opts.num_layers) return error.GlpLayerOutOfRange;
        if (parsed.comp >= rank) return error.GlpComponentOutOfRange;
        // Rule 4: reject direction.0 unless hook_point == residual_stream_post_layer (or explicit allow_hook_mismatch opt-in)
        if (parsed.layer == 0 and hook_point != .residual_stream_post_layer) {
            if (!opts.allow_hook_mismatch) {
                return error.GlpLayer0ForbiddenForHook;
            }
            const msg = try std.fmt.allocPrint(
                allocator,
                "direction.0 allowed via --steer-allow-hook-mismatch for hook_point ({s})",
                .{hook_point.asStr()},
            );
            errdefer allocator.free(msg);
            try warnings_list.append(allocator, msg);
        }

        entries[t_i] = .{
            .layer = parsed.layer,
            .comp = parsed.comp,
            .offset = off,
        };
    }

    const data_start = std.mem.alignForward(usize, rd.pos, alignment);
    if (data_start > bytes.len) return error.UnexpectedEof;
    const tensor_data = bytes[data_start..];

    const n_l: usize = @intCast(opts.num_layers);
    const n_r: usize = @intCast(rank);
    const n_h: usize = @intCast(plan_hidden_size);

    const present = try allocator.alloc(bool, n_l * n_r);
    defer allocator.free(present);
    @memset(present, false);

    const slot_offsets = try allocator.alloc(u64, n_l * n_r);
    defer allocator.free(slot_offsets);
    @memset(slot_offsets, 0);

    const tensor_byte_len = n_h * @sizeOf(f32);
    for (entries) |ent| {
        if (ent.offset > tensor_data.len or tensor_byte_len > tensor_data.len - ent.offset) {
            return error.UnexpectedEof;
        }
        const slot = @as(usize, ent.layer) * n_r + @as(usize, ent.comp);
        if (present[slot]) return error.GlpDuplicateTensor;
        present[slot] = true;
        slot_offsets[slot] = ent.offset;
    }

    var sha_out: ?[64]u8 = null;
    if (sha_opt) |sha_str| {
        if (sha_str.len != 64) return error.GlpInvalidContentSha256;
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        for (0..n_l * n_r) |slot| {
            if (!present[slot]) continue;
            const off: usize = @intCast(slot_offsets[slot]);
            hasher.update(tensor_data[off .. off + tensor_byte_len]);
        }
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        const hex_digest = std.fmt.bytesToHex(digest, .lower);
        var lower_expected: [64]u8 = undefined;
        for (sha_str, 0..) |c, ci| {
            lower_expected[ci] = std.ascii.toLower(c);
        }
        if (!std.mem.eql(u8, &hex_digest, &lower_expected)) {
            return error.GlpContentSha256Mismatch;
        }
        sha_out = hex_digest;
    }

    const dirs_f32 = try allocator.alloc(f32, n_l * n_r * n_h);
    errdefer allocator.free(dirs_f32);
    @memset(dirs_f32, 0.0);

    for (0..n_l * n_r) |slot| {
        if (!present[slot]) continue;
        const off: usize = @intCast(slot_offsets[slot]);
        const src = tensor_data[off .. off + tensor_byte_len];
        const dst = dirs_f32[slot * n_h .. (slot + 1) * n_h];
        for (0..n_h) |hi| {
            const bits = std.mem.readInt(u32, src[hi * 4 ..][0..4], .little);
            const v: f32 = @bitCast(bits);
            if (!std.math.isFinite(v)) return error.GlpNonFiniteTensorValue;
            dst[hi] = v;
        }
    }

    const layer_active = try allocator.alloc(bool, n_l);
    errdefer allocator.free(layer_active);
    @memset(layer_active, false);

    for (0..n_l) |l| {
        var count_present: usize = 0;
        for (0..n_r) |c| {
            if (present[l * n_r + c]) count_present += 1;
        }
        if (count_present == 0) continue;
        if (count_present != n_r) return error.GlpMissingRankComponent;

        // Rule 9: validate orthonormality on rank > 1 and unit norm on rank-1 project in f64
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
        layer_active[l] = if (opts.layer_filter) |lf| lf[l] else true;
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
    for (0..n_l) |l| {
        const active_l = layer_active[l];
        for (0..n_r) |j| {
            if (active_l) {
                const combined = dir_scales[j] * layer_mult[l];
                if (!std.math.isFinite(combined)) return error.GlpNonFiniteScale;
                dir_layer_scales[l * n_r + j] = combined;
            } else {
                dir_layer_scales[l * n_r + j] = 0.0;
            }
        }
        if (!active_l) {
            @memset(dirs_f32[l * n_r * n_h .. (l + 1) * n_r * n_h], 0.0);
        }
    }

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
        .derived_at = derived_copy,
        .content_sha256 = sha_out,
        .alpha_default = alpha_default,
        .rank = rank,
        .orthonormal = orthonormal_val,
        .num_layers = opts.num_layers,
        .hidden_size = plan_hidden_size,
        .dirs_f32 = dirs_f32,
        .dir_layer_scales = dir_layer_scales,
        .layer_active = layer_active,
        .warnings = try warnings_list.toOwnedSlice(allocator),
    };
}

/// CPU reference implementation matching the weightle.ss GLP arithmetic for layer L.
pub fn applySteerHost(
    plan: *const SteeringPlan,
    layer: u32,
    alpha_eff: f32,
    vec: []f32,
) void {
    const h_len: usize = @intCast(plan.hidden_size);
    std.debug.assert(vec.len == h_len);
    const l_idx: usize = @intCast(layer);
    if (!plan.layer_active[l_idx] or alpha_eff == 0.0) return;

    const r: usize = @intCast(plan.rank);
    const dirs = plan.layerDirs(layer);
    const scales = plan.layerScales(layer);

    switch (plan.mode) {
        .add => {
            for (0..r) |j| {
                const eff = alpha_eff * scales[j];
                if (eff == 0.0) continue;
                const d = dirs[j * h_len .. (j + 1) * h_len];
                for (0..h_len) |hi| {
                    vec[hi] += eff * d[hi];
                }
            }
        },
        .project => {
            // Subtract projection along original stream h (computed before modifying stream)
            var dots: [64]f64 = undefined;
            for (0..r) |j| {
                const d = dirs[j * h_len .. (j + 1) * h_len];
                var dot: f64 = 0.0;
                for (0..h_len) |hi| {
                    dot += @as(f64, vec[hi]) * @as(f64, d[hi]);
                }
                dots[j] = dot;
            }
            for (0..r) |j| {
                const coeff: f64 = @as(f64, alpha_eff) * @as(f64, scales[j]) * dots[j];
                if (coeff == 0.0) continue;
                const d = dirs[j * h_len .. (j + 1) * h_len];
                for (0..h_len) |hi| {
                    vec[hi] -= @floatCast(coeff * @as(f64, d[hi]));
                }
            }
        },
    }
}

// ------------------------- Synthetic GGUF Test Builder -------------------------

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
            layer: u32,
            comp: u32,
            data: []const f32,
        };
        const items = try alloc.alloc(CanonItem, tensors.len);
        defer alloc.free(items);
        for (tensors, 0..) |t, ti| {
            const p = try parseDirectionName(t.name);
            items[ti] = .{ .layer = p.layer, .comp = p.comp, .data = t.data };
        }
        std.mem.sort(CanonItem, items, {}, struct {
            fn lessThan(_: void, a: CanonItem, b: CanonItem) bool {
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

    // 5. spec_version = 4 rejected, and hc_fold_pre_engram rejected on non-HC model
    {
        const kvs = [_]TestKvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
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
