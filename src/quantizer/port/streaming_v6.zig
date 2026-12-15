// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Pure-Zig port of `hi2/streaming_v6.py` and `hi2/streaming_common.py`.
//!
//! Scope:
//! - HI2 v6.2 production policy checks (service/pipeline policy semantics,
//!   calibration floors, legacy read-only wire formats, resolved `blk_k`, and
//!   production conformance violations).
//! - Tensor streaming accounting and row-range slicing around the shared
//!   codec descriptor table (`hi2_v6` / `hi2_v6_profiles`).
//! - Source inventory classification, forced-code policy, layer scheduling,
//!   and checkpoint shard handoff planning (including untouched passthrough,
//!   norm overrides, encoded-layer attachment, row-table provider handoff,
//!   dense BF16 -> FP16 conversion, index/config/auxiliary planning).
//! - Resume-state fingerprinting, progress/error state, and an explicit
//!   `start -> layer -> shard -> finish` / `failed` state machine.
//!
//! Architecture: encoding, codec math, tile Viterbi/KIR, preprocessing, and
//! row-table / Engram table quantization live in shared modules. This module
//! is thin planning/IO around those shared pieces and injects a
//! `RowTableProvider` callback instead of reimplementing row-table quantization.
//! Raw encoded field parsing/stack splitting is likewise supplied by the shared
//! format decoder as logical `ParsedLayerTensor` views.
//!
//! Module gate (`hi2_v6` and `hi2_v6_profiles` dependencies):
//!   zig test --dep hi2_v6 --dep hi2_v6_profiles \
//!     -Mroot=src/quantizer/port/streaming_v6.zig \
//!     --dep hi2_v6 -Mhi2_v6_profiles=src/loader/hi2_v6_profiles.zig \
//!     -Mhi2_v6=src/loader/hi2_v6.zig

const std = @import("std");
const v6 = @import("hi2_v6");
const v6p = @import("hi2_v6_profiles");

pub const FORMAT_VERSION_V62: []const u8 = "6.2";
pub const TILE_H_V6: usize = @intCast(v6.TILE_H_V6);
pub const TILE_W_V6: usize = @intCast(v6.TILE_W_V6);
pub const SEED_COL: u32 = v6.SEED_COL;
pub const SEED_ROW: u32 = v6.SEED_ROW_V6;
pub const TENSOR_PREFIX_V6: []const u8 = "hi2v6_";

pub const DEFAULT_CALIB_SEQS: usize = 256;
pub const DEFAULT_SEQ_LEN: usize = 2048;
pub const MIN_CALIB_TOKENS_DENSE: usize = 65_536;
pub const MIN_CALIB_TOKENS_MOE: usize = 131_072;
pub const MIN_QAD_CALIB_TOKENS_DENSE: usize = 262_144;
pub const MIN_QAD_CALIB_TOKENS_MOE: usize = 524_288;
pub const DEFAULT_ROW_TABLE_CHUNK_ROWS: usize = 1_048_576;

pub const DEFAULT_EXCLUDE: []const u8 =
    "(embed|lm_head|norm|\\.mlp\\.gate(\\.weight)?$|router|indexer|conv1d" ++
    "|\\.in_proj_[ab](\\.weight)?$|hyper_connection|\\.ple\\.(key_proj|value_proj|conv1d)" ++
    "|shared_expert_gate|(^|\\.)visual\\.|(^|\\.)mtp\\." ++
    "|ngram_embedding\\.shard_\\d+" ++
    "|engram_layer\\.multi_head_embedding|(^|\\.)vit\\.|(^|\\.)vision_tower\\.|(^|\\.)dfly_layers\\." ++
    "|hc_(attn|mlp)_layer|(attn|ffn)_hc|hc_head|\\.bias$)";

pub const DEFAULT_ROW_TABLE_INCLUDE: []const u8 =
    "(?:^|\\.)(?:embed_tokens\\.weight" ++
    "|ngram_embedding\\.shard_\\d+\\.weight" ++
    "|engram_layer\\.multi_head_embedding(?:\\.[^.]+)*\\.weight" ++
    "|lookup_table\\.weight|engram_table\\.weight)$";

pub const SUPPORTED_ROT_IN = [_]u32{ 128, 256, 512 };
pub const SUPPORTED_ROT_OUT = [_]u32{ 1, 128 };

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn endsWith(a: []const u8, b: []const u8) bool {
    return std.mem.endsWith(u8, a, b);
}

fn startsWith(a: []const u8, b: []const u8) bool {
    return std.mem.startsWith(u8, a, b);
}

fn contains(a: []const u8, b: []const u8) bool {
    return std.mem.indexOf(u8, a, b) != null;
}

fn stripSuffix(a: []const u8, suffix: []const u8) ?[]const u8 {
    if (!endsWith(a, suffix)) return null;
    return a[0 .. a.len - suffix.len];
}

fn stripWeight(a: []const u8) []const u8 {
    return stripSuffix(a, ".weight") orelse a;
}

// ---------------------------------------------------------------------------
// Policy and configuration
// ---------------------------------------------------------------------------

pub const ProductionViolation = enum {
    missing_calibration,
    qad_disabled,
    qad_steps_zero,
    allow_short_calib,
    fast_profile,

    pub fn text(self: ProductionViolation) []const u8 {
        return switch (self) {
            .missing_calibration => "missing calibration runs data-free nearest PTQ only",
            .qad_disabled => "qad=False is PTQ-only; production requires QAD",
            .qad_steps_zero => "qad_steps must be > 0 for production QAD",
            .allow_short_calib => "allow_short_calib is not permitted for production checkpoints",
            .fast_profile => "profile='fast' is not permitted for production checkpoints",
        };
    }
};

pub const ProductionCheck = struct {
    items: [5]ProductionViolation = undefined,
    len: usize = 0,

    pub fn has(self: ProductionCheck) bool {
        return self.len != 0;
    }

    pub fn slice(self: *const ProductionCheck) []const ProductionViolation {
        return self.items[0..self.len];
    }

    fn add(self: *ProductionCheck, violation: ProductionViolation) void {
        if (self.len < self.items.len) {
            self.items[self.len] = violation;
            self.len += 1;
        }
    }
};

pub const StreamingConfig = struct {
    src: []const u8 = "",
    dst: []const u8 = "",
    workdir: ?[]const u8 = null,
    format_version: []const u8 = FORMAT_VERSION_V62,
    mode: []const u8 = "streaming",
    codebook: []const u8 = "u24_trellis",
    profile: []const u8 = "fast",
    target_bpw: f64 = 3.0,
    blk_k: ?u32 = null,
    moe_down_bpw: ?f64 = null,
    expert_protect_frac: f64 = 0.0,
    expert_protect_bpw: ?f64 = null,
    calib_path: ?[]const u8 = null,
    calibrated: bool = false,
    calib_tokens: usize = 0,
    calib_seqs: usize = DEFAULT_CALIB_SEQS,
    seq_len: usize = DEFAULT_SEQ_LEN,
    calib_digest: ?[]const u8 = null,
    allow_short_calib: bool = false,
    is_moe: bool = false,
    rot_in: u32 = 128,
    rot_out: u32 = 1,
    outer_svh: bool = true,
    include: ?[]const u8 = null,
    exclude: ?[]const u8 = null,
    plain6_include: ?[]const u8 = null,
    tier6_include: ?[]const u8 = null,
    plain8_include: ?[]const u8 = null,
    row_table_quant: []const u8 = "none",
    row_table_include: ?[]const u8 = null,
    row_table_bits: u8 = 4,
    damp: f64 = 0.01,
    use_sensitivity: bool = true,
    expert_min_tokens: u32 = 128,
    moe_layout: []const u8 = "auto",
    max_shard_mb: u64 = 4096,
    dense_dtype: []const u8 = "preserve",
    hardlink_untouched: bool = true,
    qad: bool = true,
    qad_steps: u32 = 64,
    qad_batch: u32 = 4,
    qad_val: u32 = 8,
    qad_lr_p: ?f64 = null,
    qad_lr_cb: f64 = 1e-2,
    resume_enabled: bool = true,
    verify: bool = true,
    model_dtype: []const u8 = "auto",
    engram_quant: []const u8 = "none",
    allow_nonproduction: bool = false,
    layers_prefix: []const u8 = "model.layers",

    pub fn effectiveCalibrated(self: StreamingConfig) bool {
        return self.calibrated or self.calib_path != null or self.calib_tokens != 0;
    }

    pub fn effectiveCalibTokens(self: StreamingConfig) !usize {
        if (self.calib_tokens != 0) return self.calib_tokens;
        if (self.calib_path != null) {
            return std.math.mul(usize, self.calib_seqs, self.seq_len) catch error.InvalidCalibTokens;
        }
        return 0;
    }
};

pub const ResolvedPolicy = struct {
    format_version: v6p.FormatVersion,
    format_version_text: []const u8,
    profile: []const u8,
    codebook: []const u8,
    blk_k: u32,
    calibrated: bool,
    calib_tokens: usize,
    qad_enabled: bool,
    production: bool,
};

pub fn minCalibTokens(is_moe: bool, qad: bool) usize {
    if (qad) return if (is_moe) MIN_QAD_CALIB_TOKENS_MOE else MIN_QAD_CALIB_TOKENS_DENSE;
    return if (is_moe) MIN_CALIB_TOKENS_MOE else MIN_CALIB_TOKENS_DENSE;
}

pub fn validateCalibBudget(
    calib_tokens: usize,
    is_moe: bool,
    allow_short_calib: bool,
    qad: bool,
) !usize {
    const required = minCalibTokens(is_moe, qad);
    if (!allow_short_calib and calib_tokens < required) return error.CalibrationBudgetTooSmall;
    return required;
}

fn isSupportedRotIn(v: u32) bool {
    for (SUPPORTED_ROT_IN) |x| if (v == x) return true;
    return false;
}

fn isSupportedRotOut(v: u32) bool {
    for (SUPPORTED_ROT_OUT) |x| if (v == x) return true;
    return false;
}

/// Validate fields and resolve the v6.2 writer policy. Production violations
/// are collected in `out_check` (like `service.resolve_config`); callers that
/// require a production-conformant checkpoint check `out_check.has()` or use
/// `requireStreamingPolicy`. Calibration budget validation runs only when the
/// production policy is clean, matching the reference error precedence.
pub fn checkStreamingPolicy(cfg: StreamingConfig, out_check: *ProductionCheck) !ResolvedPolicy {
    out_check.* = .{};

    const wire = try v6p.requireWritableText(cfg.format_version);
    if (!eql(cfg.mode, "auto") and !eql(cfg.mode, "in_memory") and !eql(cfg.mode, "streaming")) {
        return error.InvalidMode;
    }
    if (!eql(cfg.model_dtype, "auto") and !eql(cfg.model_dtype, "bfloat16") and
        !eql(cfg.model_dtype, "float16") and !eql(cfg.model_dtype, "float32"))
    {
        return error.InvalidModelDtype;
    }
    if (!eql(cfg.dense_dtype, "preserve") and !eql(cfg.dense_dtype, "float16")) {
        return error.InvalidDenseDtype;
    }
    if (!eql(cfg.engram_quant, "none") and !eql(cfg.engram_quant, "int8")) {
        return error.InvalidEngramQuant;
    }
    if (!eql(cfg.moe_layout, "auto") and !eql(cfg.moe_layout, "stacked") and
        !eql(cfg.moe_layout, "per-expert"))
    {
        return error.InvalidMoeLayout;
    }

    const codebook: []const u8 = if (eql(cfg.codebook, "gauss_lm") or eql(cfg.codebook, "gauss_lm_i8"))
        "u24_trellis"
    else
        cfg.codebook;
    if (!eql(codebook, "u24_trellis")) return error.InvalidCodebook;

    if (!eql(cfg.profile, "fast") and !eql(cfg.profile, "quality")) return error.InvalidProfile;

    if (!std.math.isFinite(cfg.target_bpw) or cfg.target_bpw < 1.5 or cfg.target_bpw > 8.0) {
        return error.InvalidTargetBpw;
    }
    if (cfg.moe_down_bpw) |p| {
        if (!std.math.isFinite(p) or p < 1.5 or p > 8.0) return error.InvalidMoeDownBpw;
    }
    if (!std.math.isFinite(cfg.expert_protect_frac) or cfg.expert_protect_frac < 0.0 or
        cfg.expert_protect_frac > 1.0)
    {
        return error.InvalidExpertProtectFrac;
    }
    if (cfg.expert_protect_bpw) |p| {
        if (!std.math.isFinite(p) or p < 1.5 or p > 8.0) return error.InvalidExpertProtectBpw;
    }
    if (!isSupportedRotIn(cfg.rot_in)) return error.InvalidRotIn;
    if (!isSupportedRotOut(cfg.rot_out)) return error.InvalidRotOut;

    const resolved_blk_k: u32 = if (cfg.blk_k) |bk| blk: {
        if (bk != 0 and bk % cfg.rot_in != 0) return error.InvalidBlkK;
        break :blk bk;
    } else if (cfg.target_bpw >= 3.0) cfg.rot_in else 0;

    if (!eql(cfg.row_table_quant, "none") and !eql(cfg.row_table_quant, "int8row") and
        !eql(cfg.row_table_quant, "packedrow"))
    {
        return error.InvalidRowTableQuant;
    }
    if (cfg.row_table_bits != 2 and cfg.row_table_bits != 3 and cfg.row_table_bits != 4) {
        return error.InvalidRowTableBits;
    }
    if (cfg.max_shard_mb == 0) return error.InvalidMaxShardMb;
    if (cfg.calib_seqs == 0 or cfg.seq_len == 0) return error.InvalidCalibBudget;
    if (cfg.qad_batch == 0) return error.InvalidQadBatch;
    if (!std.math.isFinite(cfg.damp) or cfg.damp < 0.0) return error.InvalidDamp;
    if (!std.math.isFinite(cfg.qad_lr_cb) or cfg.qad_lr_cb < 0.0) return error.InvalidLr;
    if (cfg.qad_lr_p) |lr| {
        if (!std.math.isFinite(lr) or lr < 0.0) return error.InvalidLr;
    }

    const calibrated = cfg.effectiveCalibrated();
    const calib_tokens = if (calibrated) try cfg.effectiveCalibTokens() else 0;
    const qad_enabled = calibrated and cfg.qad and cfg.qad_steps > 0;
    const production = !cfg.allow_nonproduction;

    if (production) {
        if (!calibrated) out_check.add(.missing_calibration);
        if (!cfg.qad) out_check.add(.qad_disabled);
        if (cfg.qad_steps == 0) out_check.add(.qad_steps_zero);
        if (cfg.allow_short_calib) out_check.add(.allow_short_calib);
        if (eql(cfg.profile, "fast")) out_check.add(.fast_profile);
    }

    // The reference raises production violations before entering budget
    // validation; non-production runs still enforce the calibration floor.
    if (!out_check.has() and calibrated) {
        _ = try validateCalibBudget(calib_tokens, cfg.is_moe, cfg.allow_short_calib, qad_enabled);
    }

    return .{
        .format_version = wire.version,
        .format_version_text = wire.canonicalVersion(),
        .profile = cfg.profile,
        .codebook = codebook,
        .blk_k = resolved_blk_k,
        .calibrated = calibrated,
        .calib_tokens = calib_tokens,
        .qad_enabled = qad_enabled,
        .production = production,
    };
}

pub fn requireStreamingPolicy(cfg: StreamingConfig) !ResolvedPolicy {
    var check: ProductionCheck = .{};
    const resolved = try checkStreamingPolicy(cfg, &check);
    if (check.has()) return error.ProductionPolicyRejected;
    return resolved;
}

// ---------------------------------------------------------------------------
// DType / Tensor slices
// ---------------------------------------------------------------------------

pub const DType = enum {
    f64,
    f32,
    f16,
    bf16,
    i64,
    i32,
    i16,
    i8,
    u8,
    bool_,

    pub fn isFloat(self: DType) bool {
        return switch (self) {
            .f64, .f32, .f16, .bf16 => true,
            else => false,
        };
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .f64, .i64 => 8,
            .f32, .i32 => 4,
            .f16, .bf16, .i16 => 2,
            .i8, .u8, .bool_ => 1,
        };
    }

    pub fn safetensorsName(self: DType) []const u8 {
        return switch (self) {
            .f64 => "F64",
            .f32 => "F32",
            .f16 => "F16",
            .bf16 => "BF16",
            .i64 => "I64",
            .i32 => "I32",
            .i16 => "I16",
            .i8 => "I8",
            .u8 => "U8",
            .bool_ => "BOOL",
        };
    }
};

pub const TensorData = struct {
    name: []const u8,
    dtype: DType,
    shape: []const usize,
    bytes: []const u8,

    pub fn numel(self: TensorData) !usize {
        var n: usize = 1;
        for (self.shape) |dim| {
            n = std.math.mul(usize, n, dim) catch return error.InvalidTensorShape;
        }
        return n;
    }

    pub fn payloadBytes(self: TensorData) !usize {
        return std.math.mul(usize, try self.numel(), self.dtype.byteSize());
    }

    pub fn validate(self: TensorData) !void {
        if (try self.payloadBytes() != self.bytes.len) return error.InvalidTensorBytes;
    }
};

// ---------------------------------------------------------------------------
// Name matching / routing policy
// ---------------------------------------------------------------------------

pub const NameMatcher = struct {
    ctx: ?*const anyopaque = null,
    matchFn: ?*const fn (ctx: ?*const anyopaque, name: []const u8) bool = null,

    pub fn matches(self: NameMatcher, name: []const u8) bool {
        const f = self.matchFn orelse return false;
        return f(self.ctx, name);
    }
};

fn matchLiteralCtx(ctx: ?*const anyopaque, name: []const u8) bool {
    const needle_ptr: *const []const u8 = @ptrCast(@alignCast(ctx orelse return false));
    return contains(name, needle_ptr.*);
}

pub fn literalMatcher(needle: *const []const u8) NameMatcher {
    return .{ .ctx = @ptrCast(needle), .matchFn = &matchLiteralCtx };
}

fn endsWithWordDot(name: []const u8, word: []const u8) bool {
    if (startsWith(name, word) and name.len > word.len and name[word.len] == '.') return true;
    var start: usize = 0;
    while (start < name.len) {
        const pos = std.mem.indexOfPos(u8, name, start, word) orelse return false;
        const prev_ok = pos > 0 and name[pos - 1] == '.';
        const end = pos + word.len;
        const next_ok = end < name.len and name[end] == '.';
        if (prev_ok and next_ok) return true;
        start = pos + 1;
    }
    return false;
}

fn hasNgramShard(name: []const u8) bool {
    const needle = "ngram_embedding.shard_";
    const pos = std.mem.indexOf(u8, name, needle) orelse return false;
    const after = pos + needle.len;
    if (after >= name.len or !std.ascii.isDigit(name[after])) return false;
    return true;
}

fn matchExcludeCore(name: []const u8, include_embed_head: bool) bool {
    if (include_embed_head and (contains(name, "embed") or contains(name, "lm_head"))) return true;
    const constants = [_][]const u8{
        "norm",
        "router",
        "indexer",
        "conv1d",
        "hyper_connection",
        "shared_expert_gate",
        "engram_layer.multi_head_embedding",
        "hc_head",
        "hc_attn_layer",
        "hc_mlp_layer",
        "attn_hc",
        "ffn_hc",
    };
    for (constants) |needle| if (contains(name, needle)) return true;
    if (endsWith(name, ".mlp.gate") or endsWith(name, ".mlp.gate.weight")) return true;
    if (endsWith(name, ".in_proj_a") or endsWith(name, ".in_proj_a.weight") or
        endsWith(name, ".in_proj_b") or endsWith(name, ".in_proj_b.weight"))
    {
        return true;
    }
    if (contains(name, ".ple.key_proj") or contains(name, ".ple.value_proj") or
        contains(name, ".ple.conv1d"))
    {
        return true;
    }
    const boundary_words = [_][]const u8{ "visual", "mtp", "vit", "vision_tower", "dfly_layers" };
    for (boundary_words) |w| if (endsWithWordDot(name, w)) return true;
    if (hasNgramShard(name)) return true;
    if (endsWith(name, ".bias")) return true;
    return false;
}

fn matchDefaultExclude(_: ?*const anyopaque, name: []const u8) bool {
    return matchExcludeCore(name, true);
}

fn matchHardExcludeV6(_: ?*const anyopaque, name: []const u8) bool {
    return matchExcludeCore(name, false);
}

pub fn defaultExcludeMatcher() NameMatcher {
    return .{ .matchFn = &matchDefaultExclude };
}

pub fn hardExcludeV6Matcher() NameMatcher {
    return .{ .matchFn = &matchHardExcludeV6 };
}

fn matchDefaultRowTableInclude(_: ?*const anyopaque, name: []const u8) bool {
    const exact_suffixes = [_][]const u8{ ".embed_tokens.weight", ".lookup_table.weight", ".engram_table.weight" };
    for (exact_suffixes) |suffix| {
        if (endsWith(name, suffix)) return true;
        if (name.len == suffix.len - 1 and !startsWith(name, ".") and eql(name, suffix[1..])) return true;
    }
    const core = stripSuffix(name, ".weight") orelse return false;
    // ngram_embedding.shard_<digits>.weight
    if (std.mem.lastIndexOfScalar(u8, core, '.')) |dot| {
        const last = core[dot + 1 ..];
        if (startsWith(last, "shard_") and last.len > 6) {
            var all_digits = true;
            for (last[6..]) |c| {
                if (!std.ascii.isDigit(c)) {
                    all_digits = false;
                    break;
                }
            }
            if (all_digits) {
                const before = core[0..dot];
                const prev = if (std.mem.lastIndexOfScalar(u8, before, '.')) |d| before[d + 1 ..] else before;
                if (eql(prev, "ngram_embedding")) return true;
            }
        }
    }
    // engram_layer.multi_head_embedding(?:.[^.]+)*.weight
    const needle = "engram_layer.multi_head_embedding";
    var start: usize = 0;
    while (std.mem.indexOfPos(u8, core, start, needle)) |pos| : (start = pos + 1) {
        const prev_ok = pos == 0 or core[pos - 1] == '.';
        const end = pos + needle.len;
        const next_ok = end == core.len or core[end] == '.';
        if (prev_ok and next_ok) return true;
    }
    return false;
}

pub fn defaultRowTableIncludeMatcher() NameMatcher {
    return .{ .matchFn = &matchDefaultRowTableInclude };
}

pub const ExpertGroup = enum(u2) {
    gate_up,
    w13,
    down,
    w2,

    pub fn name(self: ExpertGroup) []const u8 {
        return switch (self) {
            .gate_up => "gate_up",
            .w13 => "w13",
            .down => "down",
            .w2 => "w2",
        };
    }

    pub fn parts(self: ExpertGroup) []const []const u8 {
        return switch (self) {
            .gate_up => &[_][]const u8{ "gate_proj", "up_proj" },
            .w13 => &[_][]const u8{ "w1", "w3" },
            .down => &[_][]const u8{"down_proj"},
            .w2 => &[_][]const u8{"w2"},
        };
    }
};

pub fn groupForProjection(proj: []const u8) ExpertGroup {
    if (eql(proj, "gate_proj") or eql(proj, "up_proj")) return .gate_up;
    if (eql(proj, "w1") or eql(proj, "w3")) return .w13;
    if (eql(proj, "down_proj")) return .down;
    return .w2;
}

pub const ExpertParts = struct {
    pre: []const u8,
    expert_idx: usize,
    proj: []const u8,
};

fn isWordChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

/// Port of `moe.expert_parts`: `^(?P<pre>.*?\bexperts)\.(?P<e>\d+)\.(?P<proj>[^.]+)(?:\.weight)?$`.
pub fn expertParts(name: []const u8) ?ExpertParts {
    const core = stripSuffix(name, ".weight") orelse name;
    var search: usize = 0;
    while (std.mem.indexOfPos(u8, core, search, "experts")) |pos| : (search = pos + 1) {
        if (pos > 0 and isWordChar(core[pos - 1])) continue;
        var after = pos + "experts".len;
        if (after >= core.len or core[after] != '.') continue;
        // word boundary after "experts" is satisfied by '.' (non-word).
        after += 1;
        const digits_start = after;
        while (after < core.len and std.ascii.isDigit(core[after])) after += 1;
        if (after == digits_start) continue;
        if (after >= core.len or core[after] != '.') continue;
        const e_idx = std.fmt.parseInt(usize, core[digits_start..after], 10) catch continue;
        const proj = core[after + 1 ..];
        if (proj.len == 0) continue;
        if (std.mem.indexOfScalar(u8, proj, '.') != null) continue;
        return .{ .pre = core[0 .. pos + "experts".len], .expert_idx = e_idx, .proj = proj };
    }
    return null;
}

pub const FusedExpertKind = enum { gate_up_proj, down_proj };

pub const FusedExpertParts = struct {
    pre: []const u8,
    kind: FusedExpertKind,
    kind_text: []const u8,
};

/// Port of `moe.fused_expert_parts` for `experts.{gate_up_proj|down_proj}`.
pub fn fusedExpertParts(name: []const u8) ?FusedExpertParts {
    const core = stripSuffix(name, ".weight") orelse name;
    var search: usize = 0;
    while (std.mem.indexOfPos(u8, core, search, "experts")) |pos| : (search = pos + 1) {
        if (pos > 0 and isWordChar(core[pos - 1])) continue;
        var after = pos + "experts".len;
        if (after >= core.len or core[after] != '.') continue;
        after += 1;
        const rest = core[after..];
        if (eql(rest, "gate_up_proj")) {
            return .{ .pre = core[0 .. pos + "experts".len], .kind = .gate_up_proj, .kind_text = "gate_up_proj" };
        }
        if (eql(rest, "down_proj")) {
            return .{ .pre = core[0 .. pos + "experts".len], .kind = .down_proj, .kind_text = "down_proj" };
        }
    }
    return null;
}

fn isMoEW13Proj(tok: []const u8) bool {
    const projs = [_][]const u8{ "gate_proj", "up_proj", "gate_up_proj", "gate_up", "w1", "w3", "w13" };
    for (projs) |p| if (eql(tok, p)) return true;
    return false;
}

fn allDigits(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| if (!std.ascii.isDigit(c)) return false;
    return true;
}

/// Port of `moe.is_moe_w13_name` regex `(?:^|\.)experts?(?:\.\d+)?\.(?:gate_proj|up_proj|gate_up_proj|gate_up|w1|w3|w13)(?:\.|$)`.
pub fn isMoeW13Name(name: []const u8) bool {
    var i: usize = 0;
    while (i <= name.len) {
        const start = i;
        while (i < name.len and name[i] != '.') i += 1;
        const tok = name[start..i];
        if (eql(tok, "experts") or eql(tok, "expert")) {
            var p = if (i < name.len) i + 1 else name.len;
            var q = p;
            while (q < name.len and name[q] != '.') q += 1;
            const tok2 = name[p..q];
            if (allDigits(tok2)) {
                p = if (q < name.len) q + 1 else name.len;
                q = p;
                while (q < name.len and name[q] != '.') q += 1;
            }
            if (isMoEW13Proj(name[p..q])) return true;
        }
        if (i >= name.len) break;
        i += 1;
    }
    return false;
}

pub fn isRotOutAllowed(name: []const u8) bool {
    const allowed = [_][]const u8{ "down_proj", "w2", "o_proj", "out_proj" };
    var it = std.mem.splitScalar(u8, name, '.');
    var found = false;
    while (it.next()) |tok| {
        for (allowed) |a| {
            if (eql(tok, a)) {
                found = true;
                break;
            }
        }
        if (found) break;
    }
    return found and !isMoeW13Name(name);
}

pub const RoleRot = struct {
    rot_in: u32,
    rot_out: u32,
};

/// Port of `resolve_role_rot_v6`, including the MoE w13 unrotated-output guardrail.
pub fn resolveRoleRot(name: []const u8, rot_in: u32, rot_out: u32) !RoleRot {
    if (!isSupportedRotIn(rot_in)) return error.InvalidRotIn;
    if (!isSupportedRotOut(rot_out)) return error.InvalidRotOut;
    const eff_out: u32 = if (rot_out > 1 and isRotOutAllowed(name)) rot_out else 1;
    if (isMoeW13Name(name) and eff_out != 1) return error.MoeW13RotOut;
    return .{ .rot_in = rot_in, .rot_out = eff_out };
}

/// Port of `checkpoint._layer_index`: `^(?:.*\.)?layers\.(\d+)\.(.*)$`.
pub fn layerIndexOfKey(key: []const u8) ?usize {
    var best: ?usize = null;
    var idx: usize = 0;
    while (idx < key.len) : (idx += 1) {
        if (!startsWith(key[idx..], "layers.")) continue;
        if (idx != 0 and key[idx - 1] != '.') continue;
        var p = idx + "layers.".len;
        const d0 = p;
        while (p < key.len and std.ascii.isDigit(key[p])) p += 1;
        if (p == d0) continue;
        if (p >= key.len or key[p] != '.') continue;
        const val = std.fmt.parseInt(usize, key[d0..p], 10) catch continue;
        best = val;
    }
    return best;
}

pub const InventoryMatchers = struct {
    include: ?NameMatcher = null,
    exclude: ?NameMatcher = null,
    plain6_include: ?NameMatcher = null,
    tier6_include: ?NameMatcher = null,
    plain8_include: ?NameMatcher = null,
    row_table_include: ?NameMatcher = null,
};

pub fn resolveForcedV6Code(
    name: []const u8,
    profile: []const u8,
    matchers: InventoryMatchers,
) ?[]const u8 {
    if (matchers.plain8_include) |m| {
        if (m.matches(name)) return "plain8";
    }
    if (matchers.tier6_include) |m| {
        if (m.matches(name)) return if (eql(profile, "fast")) "u24_p3sum_f4" else "u24_p4sum_f4";
    }
    if (matchers.plain6_include) |m| {
        if (m.matches(name)) return "plain6";
    }
    return null;
}

/// Port of `export_v6.is_eligible_v6` (2-D dense FP linear weights).
pub fn isEligibleDenseV6(
    name: []const u8,
    shape: []const usize,
    dtype: DType,
    matchers: InventoryMatchers,
    rot_in: u32,
) bool {
    if (shape.len != 2) return false;
    if (!endsWith(name, ".weight")) return false;
    if (!dtype.isFloat()) return false;
    if (shape[1] == 0 or shape[1] % rot_in != 0) return false;
    if (shape[0] < TILE_H_V6 or shape[0] % TILE_H_V6 != 0) return false;
    if (matchers.row_table_include) |m| if (m.matches(name)) return false;
    if (hardExcludeV6Matcher().matches(name)) return false;
    if (matchers.include) |m| if (!m.matches(name)) return false;
    if (matchers.plain8_include) |m| if (m.matches(name)) return true;
    if (matchers.tier6_include) |m| if (m.matches(name)) return true;
    if (matchers.plain6_include) |m| if (m.matches(name)) return true;
    const excl = matchers.exclude orelse defaultExcludeMatcher();
    return !excl.matches(name);
}

/// Port of `moe.is_fused_expert_tensor` (3-D fused expert matrices).
pub fn isFusedExpertTensor(
    name: []const u8,
    shape: []const usize,
    dtype: DType,
    matchers: InventoryMatchers,
) bool {
    const parts = fusedExpertParts(name) orelse return false;
    if (shape.len != 3 or !dtype.isFloat()) return false;
    if (shape[0] == 0 or shape[2] == 0 or shape[2] % 128 != 0) return false;
    if (parts.kind == .gate_up_proj and (shape[1] == 0 or shape[1] % 2 != 0)) return false;

    var buf0: [768]u8 = undefined;
    var buf1: [768]u8 = undefined;
    const sample0 = if (parts.kind == .gate_up_proj)
        std.fmt.bufPrint(&buf0, "{s}.0.gate_proj.weight", .{parts.pre}) catch return false
    else
        std.fmt.bufPrint(&buf0, "{s}.0.down_proj.weight", .{parts.pre}) catch return false;
    const sample1: ?[]const u8 = if (parts.kind == .gate_up_proj)
        std.fmt.bufPrint(&buf1, "{s}.0.up_proj.weight", .{parts.pre}) catch return false
    else
        null;

    if (matchers.include) |m| {
        var ok = m.matches(name) or m.matches(sample0);
        if (sample1) |s1| ok = ok or m.matches(s1);
        if (!ok) return false;
    }
    const excl = matchers.exclude orelse defaultExcludeMatcher();
    if (excl.matches(name) or excl.matches(sample0)) return false;
    if (sample1) |s1| if (excl.matches(s1)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Tensor streaming views and accounting (shared codec descriptor table)
// ---------------------------------------------------------------------------

pub const MoELayout = enum {
    stacked,
    per_expert,

    pub fn name(self: MoELayout) []const u8 {
        return switch (self) {
            .stacked => "stacked",
            .per_expert => "per-expert",
        };
    }
};

pub fn resolveMoeLayout(cfg_layout: []const u8, fused_count: usize) !MoELayout {
    if (eql(cfg_layout, "auto")) return if (fused_count > 0) .stacked else .per_expert;
    if (eql(cfg_layout, "stacked")) return .stacked;
    if (eql(cfg_layout, "per-expert")) return .per_expert;
    return error.InvalidMoeLayout;
}

/// Local HI2 v6 tensor view. The shared format decoder supplies expanded
/// per-tile `tile_code_id` / `tile_off` (even for slim containers); `slim`
/// records that the wire container omits `tile_off` and stores one codec id
/// per 16-row strip.
pub const Hi2V6Tensor = struct {
    shape: [2]usize,
    codes: []const u32,
    tile_off: []const i32,
    tile_code_id: []const u8,
    row_scale: []const f32,
    rot_in: u32 = 128,
    rot_out: u32 = 1,
    outer_svh: bool = true,
    col_seed: u32 = SEED_COL,
    row_seed: u32 = SEED_ROW,
    col_off: u32 = 0,
    row_off: u32 = 0,
    cb3_a: ?[]const i8 = null,
    cb3_b: ?[]const i8 = null,
    blk_scale: ?[]const u16 = null,
    blk_k: u32 = 0,
    slim: bool = false,

    pub fn nTiles(self: Hi2V6Tensor) !usize {
        if (self.shape[0] == 0 or self.shape[1] == 0) return error.InvalidTensorShape;
        if (self.shape[0] % TILE_H_V6 != 0 or self.shape[1] % TILE_W_V6 != 0) {
            return error.InvalidTensorShape;
        }
        return std.math.mul(usize, self.shape[0] / TILE_H_V6, self.shape[1] / TILE_W_V6) catch
            return error.InvalidTensorShape;
    }

    pub fn validateBasic(self: Hi2V6Tensor) !void {
        const n_tiles = try self.nTiles();
        if (self.row_scale.len != self.shape[0]) return error.InvalidRowScale;
        if (self.tile_code_id.len != n_tiles) return error.InvalidTileCodeIds;
        if (self.tile_off.len != n_tiles + 1) return error.InvalidTileOffsets;
        if (self.tile_off[0] != 0) return error.InvalidTileOffsets;
        var prev: usize = 0;
        for (self.tile_off, 0..) |raw, i| {
            if (raw < 0) return error.InvalidTileOffsets;
            const off: usize = @intCast(raw);
            if (i > 0 and off < prev) return error.InvalidTileOffsets;
            if (off > self.codes.len) return error.InvalidTileOffsets;
            prev = off;
        }
        if (prev != self.codes.len) return error.InvalidTileOffsets;
        for (self.tile_code_id) |cid| {
            if (v6p.codecByIdOrNull(cid) == null) return error.UnknownHi2V6CodeId;
        }
        if (self.blk_scale) |bs| {
            if (self.blk_k == 0 or self.shape[1] % self.blk_k != 0) return error.InvalidBlkScale;
            const n_bk = self.shape[1] / self.blk_k;
            if (bs.len != self.shape[0] * n_bk) return error.InvalidBlkScale;
            for (bs) |bits| {
                if (!isPositiveFiniteF16Bits(bits)) return error.InvalidBlkScale;
            }
        }
    }
};

pub fn tensorNbytesV6(t: Hi2V6Tensor) u64 {
    var total: u64 = 0;
    if (t.slim) {
        const n_rt = t.shape[0] / TILE_H_V6;
        total += @as(u64, t.codes.len) * 4;
        total += n_rt;
        total += @as(u64, t.row_scale.len) * 4;
    } else {
        total += @as(u64, t.codes.len) * 4;
        total += @as(u64, t.tile_off.len) * 4;
        total += t.tile_code_id.len;
        total += @as(u64, t.row_scale.len) * 4;
    }
    if (t.cb3_a) |cb| total += cb.len;
    if (t.cb3_b) |cb| total += cb.len;
    if (t.blk_scale) |bs| total += @as(u64, bs.len) * 2;
    return total;
}

pub fn tensorBpwV6(t: Hi2V6Tensor) f64 {
    const elems: u64 = std.math.mul(u64, @intCast(t.shape[0]), @intCast(t.shape[1])) catch 0;
    const denom = if (elems == 0) 1 else elems;
    return (8.0 * @as(f64, @floatFromInt(tensorNbytesV6(t)))) / @as(f64, @floatFromInt(denom));
}

pub const QuantTotals = struct {
    quantized_layers: u64 = 0,
    quant_bytes: u64 = 0,
    quant_weights: u64 = 0,
    modeled_sum: f64 = 0.0,
    code_weights: [v6.CODES_V6.len]u64 = @splat(0),
    groups_used: [4]bool = .{ false, false, false, false },

    pub fn addTensor(self: *QuantTotals, t: Hi2V6Tensor) !void {
        try t.validateBasic();
        var counts: [v6.CODES_V6.len]u64 = @splat(0);
        for (t.tile_code_id) |cid| {
            if (v6p.codecByIdOrNull(cid) == null) return error.UnknownHi2V6CodeId;
            counts[cid] += 1;
        }
        const weights = std.math.mul(u64, @intCast(t.shape[0]), @intCast(t.shape[1])) catch
            return error.InvalidTensorShape;
        const bytes = tensorNbytesV6(t);
        self.quantized_layers += 1;
        self.quant_bytes += bytes;
        self.quant_weights += weights;
        self.modeled_sum += tensorBpwV6(t) * @as(f64, @floatFromInt(weights));
        for (counts, 0..) |cnt, cid| {
            if (cnt != 0) self.code_weights[cid] += cnt * 256;
        }
    }

    pub fn merge(self: *QuantTotals, other: QuantTotals) void {
        self.quantized_layers += other.quantized_layers;
        self.quant_bytes += other.quant_bytes;
        self.quant_weights += other.quant_weights;
        self.modeled_sum += other.modeled_sum;
        for (other.code_weights, 0..) |cnt, i| self.code_weights[i] += cnt;
        for (other.groups_used, 0..) |used, i| {
            if (used) self.groups_used[i] = true;
        }
    }

    pub fn modeledBpw(self: QuantTotals) f64 {
        const w = if (self.quant_weights == 0) 1 else self.quant_weights;
        return self.modeled_sum / @as(f64, @floatFromInt(w));
    }

    pub fn actualQuantBpw(self: QuantTotals) f64 {
        const w = if (self.quant_weights == 0) 1 else self.quant_weights;
        return (8.0 * @as(f64, @floatFromInt(self.quant_bytes))) / @as(f64, @floatFromInt(w));
    }
};

pub const CodeFraction = struct {
    code: []const u8,
    fraction: f64,
    weights: u64,
};

fn isPositiveFiniteF16Bits(bits: u16) bool {
    const h: f16 = @bitCast(bits);
    const v: f32 = @floatCast(h);
    return std.math.isFinite(v) and v > 0.0;
}

fn codeFractionLess(_: void, a: CodeFraction, b: CodeFraction) bool {
    return std.mem.order(u8, a.code, b.code) == .lt;
}

pub fn codeFractions(allocator: std.mem.Allocator, totals: QuantTotals) ![]CodeFraction {
    var list: std.ArrayList(CodeFraction) = .empty;
    const denom: f64 = @floatFromInt(if (totals.quant_weights == 0) 1 else totals.quant_weights);
    for (totals.code_weights, 0..) |cnt, cid| {
        if (cnt == 0) continue;
        const spec = try v6p.codecById(@intCast(cid));
        try list.append(allocator, .{
            .code = spec.name,
            .fraction = @as(f64, @floatFromInt(cnt)) / denom,
            .weights = cnt,
        });
    }
    const out = try list.toOwnedSlice(allocator);
    std.mem.sort(CodeFraction, out, {}, codeFractionLess);
    return out;
}

pub fn requiresNames(allocator: std.mem.Allocator, totals: QuantTotals) ![][]const u8 {
    const fracs = try codeFractions(allocator, totals);
    const out = try allocator.alloc([]const u8, fracs.len);
    for (fracs, 0..) |f, i| out[i] = f.code;
    return out;
}

pub const SlimLayout = struct {
    tile_code_id: []u8,
    tile_off: []i32,
    n_kt: usize,
};

/// Port of `format_v6.expand_slim_layout_v6`: per-strip codec ids ->
/// expanded per-tile ids and derived offsets using the shared codec registry.
pub fn expandSlimLayoutV6(
    allocator: std.mem.Allocator,
    cid: []const u8,
    codes_len: usize,
    n_rt: usize,
) !SlimLayout {
    if (cid.len != n_rt) return error.InvalidSlimLayout;
    var nws: std.ArrayList(usize) = .empty;
    var tot: usize = 0;
    for (cid) |c| {
        const spec = v6p.codecById(c) catch return error.InvalidSlimCodec;
        if (spec.n_words == 0) return error.InvalidSlimCodec;
        const nw: usize = spec.n_words;
        try nws.append(allocator, nw);
        tot = std.math.add(usize, tot, nw) catch return error.InvalidSlimLayout;
    }
    if (tot == 0 or codes_len % tot != 0) return error.InvalidSlimLayout;
    const n_kt = codes_len / tot;
    const n_tiles = std.math.mul(usize, n_rt, n_kt) catch return error.InvalidSlimLayout;
    const ids = try allocator.alloc(u8, n_tiles);
    const offs = try allocator.alloc(i32, n_tiles + 1);
    var base: usize = 0;
    var out_idx: usize = 0;
    for (0..n_rt) |rt| {
        const nw = nws.items[rt];
        for (0..n_kt) |kt| {
            ids[out_idx] = cid[rt];
            const off = std.math.add(usize, base, std.math.mul(usize, kt, nw) catch return error.InvalidSlimLayout) catch
                return error.InvalidSlimLayout;
            offs[out_idx] = std.math.cast(i32, off) orelse return error.InvalidSlimLayout;
            out_idx += 1;
        }
        base = std.math.add(usize, base, std.math.mul(usize, nw, n_kt) catch return error.InvalidSlimLayout) catch
            return error.InvalidSlimLayout;
    }
    offs[n_tiles] = std.math.cast(i32, codes_len) orelse return error.InvalidSlimLayout;
    return .{ .tile_code_id = ids, .tile_off = offs, .n_kt = n_kt };
}

pub const OwnedHi2V6Tensor = struct {
    arena: std.heap.ArenaAllocator,
    tensor: Hi2V6Tensor,

    pub fn deinit(self: *OwnedHi2V6Tensor) void {
        self.arena.deinit();
    }
};

/// Port of `_slice_v6_row_range`: slice a row-contiguous sub-matrix without
/// re-encoding. The returned tensor owns copied slices in its arena.
pub fn sliceRowRange(
    backing_allocator: std.mem.Allocator,
    t: Hi2V6Tensor,
    r0: usize,
    r1: usize,
) !OwnedHi2V6Tensor {
    const rows = t.shape[0];
    const cols = t.shape[1];
    if (r0 >= r1 or r1 > rows) return error.InvalidRowSlice;
    if (r0 % TILE_H_V6 != 0 or r1 % TILE_H_V6 != 0) return error.InvalidRowSlice;
    if (t.rot_out > 1 and (r0 % t.rot_out != 0 or (r1 - r0) % t.rot_out != 0)) {
        return error.InvalidRowSlice;
    }
    if (cols == 0 or cols % TILE_W_V6 != 0) return error.InvalidTensorShape;

    const n_kt = cols / TILE_W_V6;
    const n_tiles = (rows / TILE_H_V6) * n_kt;
    if (t.tile_off.len < n_tiles + 1) return error.InvalidTileOffsets;
    if (t.tile_code_id.len < n_tiles) return error.InvalidTileCodeIds;
    if (t.row_scale.len != rows) return error.InvalidRowScale;

    const t0 = (r0 / TILE_H_V6) * n_kt;
    const t1 = (r1 / TILE_H_V6) * n_kt;
    if (t1 > n_tiles) return error.InvalidRowSlice;
    const raw_w0 = t.tile_off[t0];
    const raw_w1 = t.tile_off[t1];
    if (raw_w0 < 0 or raw_w1 < raw_w0) return error.InvalidTileOffsets;
    const w0: usize = @intCast(raw_w0);
    const w1: usize = @intCast(raw_w1);
    if (w1 > t.codes.len) return error.InvalidTileOffsets;

    var prev = raw_w0;
    var i = t0;
    while (i <= t1) : (i += 1) {
        const off = t.tile_off[i];
        if (off < prev or off < raw_w0 or off > raw_w1) return error.InvalidTileOffsets;
        prev = off;
    }

    var arena = std.heap.ArenaAllocator.init(backing_allocator);
    errdefer arena.deinit();
    const a = arena.allocator();

    const codes = try a.dupe(u32, t.codes[w0..w1]);
    const tile_off = try a.alloc(i32, t1 - t0 + 1);
    for (tile_off, 0..) |*dst, j| {
        const rel = t.tile_off[t0 + j] - raw_w0;
        if (rel < 0) return error.InvalidTileOffsets;
        dst.* = rel;
    }
    const tile_code_id = try a.dupe(u8, t.tile_code_id[t0..t1]);
    const row_scale = try a.dupe(f32, t.row_scale[r0..r1]);

    var cb3_a: ?[]const i8 = null;
    if (t.cb3_a) |cb| cb3_a = try a.dupe(i8, cb);
    var cb3_b: ?[]const i8 = null;
    if (t.cb3_b) |cb| cb3_b = try a.dupe(i8, cb);

    var blk_scale: ?[]const u16 = null;
    if (t.blk_scale) |bs| {
        if (t.blk_k == 0 or cols % t.blk_k != 0) return error.InvalidBlkScale;
        const n_bk = cols / t.blk_k;
        if (bs.len != rows * n_bk) return error.InvalidBlkScale;
        blk_scale = try a.dupe(u16, bs[r0 * n_bk .. r1 * n_bk]);
    }

    const new_row_off: u32 = if (t.rot_out > 1)
        std.math.add(u32, t.row_off, std.math.cast(u32, r0) orelse return error.InvalidRowSlice) catch
            return error.InvalidRowSlice
    else
        t.row_off;

    return .{
        .arena = arena,
        .tensor = .{
            .shape = .{ r1 - r0, cols },
            .codes = codes,
            .tile_off = tile_off,
            .tile_code_id = tile_code_id,
            .row_scale = row_scale,
            .rot_in = t.rot_in,
            .rot_out = t.rot_out,
            .outer_svh = t.outer_svh,
            .col_seed = t.col_seed,
            .row_seed = t.row_seed,
            .col_off = t.col_off,
            .row_off = new_row_off,
            .cb3_a = cb3_a,
            .cb3_b = cb3_b,
            .blk_scale = blk_scale,
            .blk_k = t.blk_k,
            .slim = false,
        },
    };
}

pub const ExpertStackRef = struct {
    pre: []const u8,
    expert_idx: usize,
    group: ExpertGroup,
};

pub const DatafreeTarget = union(enum) {
    layer_tensor: []const u8,
    expert_stack: ExpertStackRef,
};

/// Port of `_record_datafree_qt_v6` routing/accounting (serialization and
/// stacking are performed by the shared format module).
pub fn recordDatafreeQtV6(
    full_name: []const u8,
    tensor: Hi2V6Tensor,
    moe_layout: MoELayout,
    totals: *QuantTotals,
) !DatafreeTarget {
    try totals.addTensor(tensor);
    if (moe_layout == .stacked) {
        if (expertParts(full_name)) |ep| {
            const grp = groupForProjection(ep.proj);
            totals.groups_used[@intFromEnum(grp)] = true;
            return .{ .expert_stack = .{ .pre = ep.pre, .expert_idx = ep.expert_idx, .group = grp } };
        }
    }
    return .{ .layer_tensor = stripWeight(full_name) };
}

// ---------------------------------------------------------------------------
// Source inventory and layer scheduling
// ---------------------------------------------------------------------------

pub const SourceTensorInfo = struct {
    ckpt_key: []const u8,
    shard: []const u8,
    shape: []const usize,
    dtype: DType,
};

pub const SourceKind = enum { dense, fused };

pub const SourceEntry = struct {
    ckpt_key: []const u8,
    shard: []const u8,
    shape: []const usize,
    layer_idx: ?usize,
    kind: SourceKind,
};

pub const ForcedCode = struct {
    lname: []const u8,
    code: []const u8,
};

pub const Inventory = struct {
    dense: []SourceEntry,
    fused: []SourceEntry,
    forced_codes: []ForcedCode,
};

pub const InventoryOptions = struct {
    rot_in: u32 = 128,
    profile: []const u8 = "fast",
    matchers: InventoryMatchers = .{},
};

fn sourceInfoLess(infos: []const SourceTensorInfo, a: usize, b: usize) bool {
    const sa = infos[a];
    const sb = infos[b];
    const by_shard = std.mem.order(u8, sa.shard, sb.shard);
    if (by_shard != .eq) return by_shard == .lt;
    return std.mem.order(u8, sa.ckpt_key, sb.ckpt_key) == .lt;
}

fn copySourceEntry(allocator: std.mem.Allocator, info: SourceTensorInfo, kind: SourceKind) !SourceEntry {
    return .{
        .ckpt_key = try allocator.dupe(u8, info.ckpt_key),
        .shard = try allocator.dupe(u8, info.shard),
        .shape = try allocator.dupe(usize, info.shape),
        .layer_idx = layerIndexOfKey(info.ckpt_key),
        .kind = kind,
    };
}

/// Port of `_scan_inventory_v6` over injectable tensor descriptors. Results
/// are allocated from `allocator` in sorted (shard, key) order.
pub fn scanInventoryV6(
    allocator: std.mem.Allocator,
    infos: []const SourceTensorInfo,
    opts: InventoryOptions,
) !Inventory {
    const order = try allocator.alloc(usize, infos.len);
    defer allocator.free(order);
    for (order, 0..) |*slot, i| slot.* = i;
    std.mem.sort(usize, order, infos, sourceInfoLess);

    var dense_list: std.ArrayList(SourceEntry) = .empty;
    var fused_list: std.ArrayList(SourceEntry) = .empty;
    var forced_list: std.ArrayList(ForcedCode) = .empty;

    for (order) |idx| {
        const info = infos[idx];
        if (isFusedExpertTensor(info.ckpt_key, info.shape, info.dtype, opts.matchers)) {
            try fused_list.append(allocator, try copySourceEntry(allocator, info, .fused));
            continue;
        }
        if (!isEligibleDenseV6(info.ckpt_key, info.shape, info.dtype, opts.matchers, opts.rot_in)) {
            continue;
        }
        const entry = try copySourceEntry(allocator, info, .dense);
        try dense_list.append(allocator, entry);
        if (resolveForcedV6Code(entry.ckpt_key, opts.profile, opts.matchers)) |forced| {
            try forced_list.append(allocator, .{ .lname = entry.ckpt_key, .code = forced });
        }
    }
    return .{
        .dense = try dense_list.toOwnedSlice(allocator),
        .fused = try fused_list.toOwnedSlice(allocator),
        .forced_codes = try forced_list.toOwnedSlice(allocator),
    };
}

pub fn freeInventory(allocator: std.mem.Allocator, inv: *Inventory) void {
    for (inv.dense) |e| {
        allocator.free(e.ckpt_key);
        allocator.free(e.shard);
        allocator.free(e.shape);
    }
    allocator.free(inv.dense);
    for (inv.fused) |e| {
        allocator.free(e.ckpt_key);
        allocator.free(e.shard);
        allocator.free(e.shape);
    }
    allocator.free(inv.fused);
    allocator.free(inv.forced_codes);
    inv.* = undefined;
}

pub const LayerBinding = struct {
    key: []const u8,
    layer_idx: ?usize,
};

pub fn buildLayerBindings(allocator: std.mem.Allocator, inv: Inventory) ![]LayerBinding {
    const out = try allocator.alloc(LayerBinding, inv.dense.len + inv.fused.len);
    var i: usize = 0;
    for (inv.dense) |e| {
        out[i] = .{ .key = e.ckpt_key, .layer_idx = e.layer_idx };
        i += 1;
    }
    for (inv.fused) |e| {
        out[i] = .{ .key = e.ckpt_key, .layer_idx = e.layer_idx };
        i += 1;
    }
    return out;
}

pub fn tagForLayerAlloc(allocator: std.mem.Allocator, li: ?usize) ![]u8 {
    const idx = li orelse return allocator.dupe(u8, "non_layer");
    return std.fmt.allocPrint(allocator, "layer_{d:0>3}", .{idx});
}

pub const LayerPlan = struct {
    layer_idx: ?usize,
    tag: []const u8,
    dense: []SourceEntry,
    fused: []SourceEntry,
};

pub const Schedule = struct {
    plans: []LayerPlan,
    last_cal_layer: ?usize,
};

fn optionalLayerLess(_: void, a: ?usize, b: ?usize) bool {
    if (a) |av| {
        if (b) |bv| return av < bv;
        return false;
    }
    return b != null;
}

fn optIndexEql(a: ?usize, b: ?usize) bool {
    if (a) |av| {
        if (b) |bv| return av == bv;
        return false;
    }
    return b == null;
}

fn planLess(_: void, a: LayerPlan, b: LayerPlan) bool {
    return optionalLayerLess({}, a.layer_idx, b.layer_idx);
}

/// Build sorted job layers (non-layer `null` first, then ascending layer
/// indices) and split inventory entries into per-layer plans.
pub fn buildSchedule(allocator: std.mem.Allocator, inv: Inventory) !Schedule {
    var layers: std.ArrayList(?usize) = .empty;
    defer layers.deinit(allocator);
    for (inv.dense) |e| {
        var seen = false;
        for (layers.items) |x| {
            if (optIndexEql(x, e.layer_idx)) {
                seen = true;
                break;
            }
        }
        if (!seen) try layers.append(allocator, e.layer_idx);
    }
    for (inv.fused) |e| {
        var seen = false;
        for (layers.items) |x| {
            if (optIndexEql(x, e.layer_idx)) {
                seen = true;
                break;
            }
        }
        if (!seen) try layers.append(allocator, e.layer_idx);
    }
    std.mem.sort(?usize, layers.items, {}, optionalLayerLess);

    var plans: std.ArrayList(LayerPlan) = .empty;
    var last_cal: ?usize = null;
    for (layers.items) |li| {
        var dn: usize = 0;
        for (inv.dense) |e| if (optIndexEql(e.layer_idx, li)) {
            dn += 1;
        };
        var fu: usize = 0;
        for (inv.fused) |e| if (optIndexEql(e.layer_idx, li)) {
            fu += 1;
        };
        const dense = try allocator.alloc(SourceEntry, dn);
        const fused = try allocator.alloc(SourceEntry, fu);
        var di: usize = 0;
        var fi: usize = 0;
        for (inv.dense) |e| {
            if (optIndexEql(e.layer_idx, li)) {
                dense[di] = e;
                di += 1;
            }
        }
        for (inv.fused) |e| {
            if (optIndexEql(e.layer_idx, li)) {
                fused[fi] = e;
                fi += 1;
            }
        }
        if (li) |idx| {
            if (last_cal == null or idx > last_cal.?) last_cal = idx;
        }
        try plans.append(allocator, .{
            .layer_idx = li,
            .tag = try tagForLayerAlloc(allocator, li),
            .dense = dense,
            .fused = fused,
        });
    }
    const plan_slice = try plans.toOwnedSlice(allocator);
    std.mem.sort(LayerPlan, plan_slice, {}, planLess);
    return .{ .plans = plan_slice, .last_cal_layer = last_cal };
}

pub fn freeSchedule(allocator: std.mem.Allocator, sched: *Schedule) void {
    for (sched.plans) |plan| {
        allocator.free(plan.tag);
        allocator.free(plan.dense);
        allocator.free(plan.fused);
    }
    allocator.free(sched.plans);
    sched.* = undefined;
}

// ---------------------------------------------------------------------------
// Resume payloads, progress metadata, fingerprint, and config JSON
// ---------------------------------------------------------------------------

pub const QadLog = struct {
    base_val_mse: ?f64 = null,
    post_val_mse: ?f64 = null,
    accepted: bool = false,
    skipped_steps: u32 = 0,
    elapsed_sec: f64 = 0.0,
    resumed: bool = false,
};

pub const RotMapEntry = struct {
    full_key: []const u8,
    rot_in: u32,
    rot_out: u32,
};

pub const LayerOverride = struct {
    base: []const u8,
    rot_in: u32,
    rot_out: u32,
};

pub const ParsedLayerTensor = struct {
    full_key: []const u8,
    tensor: Hi2V6Tensor,
};

pub const EncodedLayerPayload = struct {
    layer_idx: ?usize = null,
    hi2_version: []const u8 = FORMAT_VERSION_V62,
    fp: []const u8,
    fields: []const TensorData = &.{},
    /// Logical tensors produced/parsed by the shared decoder (for stacked MoE
    /// groups these are the split per-expert tensors, keyed by full logical
    /// weight name such as `model.layers.0.mlp.experts.0.down_proj.weight`).
    tensors: []const ParsedLayerTensor = &.{},
    norm_overrides: []const TensorData = &.{},
    qad_log: ?QadLog = null,
};

pub const ResumeStateInput = struct {
    readable: bool = true,
    fp: []const u8,
    last_layer_idx: usize,
    hidden_q: []const f32 = &.{},
    hidden_c: []const f32 = &.{},
};

pub const ResumeState = struct {
    fp: [12]u8,
    last_layer_idx: usize,
    hidden_q: []f32,
    hidden_c: []f32,
};

pub const ResumedLayerRequest = struct {
    layer_idx: ?usize,
    enc_dir: []const u8,
    fmt_ver: []const u8,
    fp: []const u8,
    dense_list: []const SourceEntry,
    fused_list: []const SourceEntry,
    layers_prefix: []const u8,
    rot_in: u32,
    rot_out: u32,
    outer_svh: bool,
    eff_blk_k: ?u32,
    moe_layout: MoELayout,
    calibrated: bool,
};

pub const ResumedLayer = struct {
    totals: QuantTotals,
    groups_used: [4]bool,
    layer_overrides: []LayerOverride,
    rot_map: []RotMapEntry,
    norm_overrides: []const TensorData,
    encoded_fields: []const TensorData,
    qad_log: ?QadLog,
};

pub const OwnedResumedLayer = struct {
    arena: std.heap.ArenaAllocator,
    layer: ?ResumedLayer,

    pub fn deinit(self: *OwnedResumedLayer) void {
        self.arena.deinit();
    }
};

fn addLayerOverride(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(LayerOverride),
    base: []const u8,
    rot_in: u32,
    rot_out: u32,
) !void {
    for (list.items) |*ov| {
        if (std.mem.eql(u8, ov.base, base)) {
            ov.rot_in = rot_in;
            ov.rot_out = rot_out;
            return;
        }
    }
    try list.append(allocator, .{ .base = base, .rot_in = rot_in, .rot_out = rot_out });
}

fn findParsedTensor(tensors: []const ParsedLayerTensor, full_key: []const u8) ?Hi2V6Tensor {
    for (tensors) |pt| {
        if (std.mem.eql(u8, pt.full_key, full_key)) return pt.tensor;
    }
    return null;
}

const ExpectedGroupCtx = struct {
    pre: []const u8,
    group: ExpertGroup,
};

fn processExpectedResumedTensor(
    allocator: std.mem.Allocator,
    req: ResumedLayerRequest,
    payload: EncodedLayerPayload,
    full_key: []const u8,
    expected_shape: [2]usize,
    group_ctx: ?ExpectedGroupCtx,
    totals: *QuantTotals,
    overrides: *std.ArrayList(LayerOverride),
    rot_map: *std.ArrayList(RotMapEntry),
    groups_used: *[4]bool,
) !?void {
    const ri_ro = resolveRoleRot(full_key, req.rot_in, req.rot_out) catch return null;
    try rot_map.append(allocator, .{
        .full_key = full_key,
        .rot_in = ri_ro.rot_in,
        .rot_out = ri_ro.rot_out,
    });
    if (ri_ro.rot_in != req.rot_in or ri_ro.rot_out != 1) {
        try addLayerOverride(
            allocator,
            overrides,
            stripWeight(full_key),
            ri_ro.rot_in,
            ri_ro.rot_out,
        );
    }
    if (group_ctx) |gc| {
        groups_used[@intFromEnum(gc.group)] = true;
        if (req.rot_out > 1 and (gc.group == .down or gc.group == .w2)) {
            const base = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ gc.pre, gc.group.name() });
            try addLayerOverride(allocator, overrides, base, req.rot_in, req.rot_out);
        }
    }
    const qt = findParsedTensor(payload.tensors, full_key) orelse return null;
    if (qt.shape[0] != expected_shape[0] or qt.shape[1] != expected_shape[1]) return null;
    if (req.eff_blk_k) |bk| {
        if (bk != 0 and qt.blk_scale == null) return null;
    }
    totals.addTensor(qt) catch return null;
    return {};
}

fn loadResumedLayerTensorsInner(
    allocator: std.mem.Allocator,
    req: ResumedLayerRequest,
    payload: EncodedLayerPayload,
) !?ResumedLayer {
    const payload_ver = v6p.parseVersion(payload.hi2_version) catch return null;
    const req_ver = v6p.parseVersion(req.fmt_ver) catch return null;
    if (payload_ver != req_ver) return null;
    if (!std.mem.eql(u8, payload.fp, req.fp)) return null;

    var totals = QuantTotals{};
    var overrides: std.ArrayList(LayerOverride) = .empty;
    var rot_map: std.ArrayList(RotMapEntry) = .empty;
    var groups_used: [4]bool = @splat(false);

    for (req.dense_list) |ent| {
        if (ent.shape.len != 2) return null;
        const ep = expertParts(ent.ckpt_key);
        const gctx: ?ExpectedGroupCtx = if (ep != null and req.moe_layout == .stacked)
            .{ .pre = ep.?.pre, .group = groupForProjection(ep.?.proj) }
        else
            null;
        if (try processExpectedResumedTensor(
            allocator,
            req,
            payload,
            ent.ckpt_key,
            .{ ent.shape[0], ent.shape[1] },
            gctx,
            &totals,
            &overrides,
            &rot_map,
            &groups_used,
        ) == null) return null;
    }

    for (req.fused_list) |ent| {
        if (ent.shape.len != 3) return null;
        const fparts = fusedExpertParts(ent.ckpt_key) orelse return null;
        const e_cnt = ent.shape[0];
        const rows = ent.shape[1];
        const k_f = ent.shape[2];
        if (e_cnt == 0 or rows == 0 or k_f == 0 or k_f % 128 != 0) return null;
        const stacked = req.moe_layout == .stacked;
        if (fparts.kind == .gate_up_proj) {
            if (rows % 2 != 0) return null;
            const inter = rows / 2;
            const grp: ExpertGroup = .gate_up;
            for (0..e_cnt) |e_idx| {
                const pnames = [_][]const u8{ "gate_proj", "up_proj" };
                for (pnames) |pname| {
                    const full_key = try std.fmt.allocPrint(
                        allocator,
                        "{s}.{d}.{s}.weight",
                        .{ fparts.pre, e_idx, pname },
                    );
                    const gctx: ?ExpectedGroupCtx = if (stacked) .{ .pre = fparts.pre, .group = grp } else null;
                    if (try processExpectedResumedTensor(
                        allocator,
                        req,
                        payload,
                        full_key,
                        .{ inter, k_f },
                        gctx,
                        &totals,
                        &overrides,
                        &rot_map,
                        &groups_used,
                    ) == null) return null;
                }
            }
        } else {
            const grp: ExpertGroup = .down;
            for (0..e_cnt) |e_idx| {
                const full_key = try std.fmt.allocPrint(
                    allocator,
                    "{s}.{d}.down_proj.weight",
                    .{ fparts.pre, e_idx },
                );
                const gctx: ?ExpectedGroupCtx = if (stacked) .{ .pre = fparts.pre, .group = grp } else null;
                if (try processExpectedResumedTensor(
                    allocator,
                    req,
                    payload,
                    full_key,
                    .{ rows, k_f },
                    gctx,
                    &totals,
                    &overrides,
                    &rot_map,
                    &groups_used,
                ) == null) return null;
            }
        }
    }

    totals.groups_used = groups_used;
    return .{
        .totals = totals,
        .groups_used = groups_used,
        .layer_overrides = try overrides.toOwnedSlice(allocator),
        .rot_map = try rot_map.toOwnedSlice(allocator),
        .norm_overrides = payload.norm_overrides,
        .encoded_fields = payload.fields,
        .qad_log = payload.qad_log,
    };
}

/// Port of `_load_resumed_layer_tensors_v6` over injected payloads. Returns
/// `null` for any missing/mismatched metadata, tensor, shape, or block-scale
/// requirement; allocation failures propagate.
pub fn loadResumedLayerTensorsAllocated(
    allocator: std.mem.Allocator,
    req: ResumedLayerRequest,
    payload: EncodedLayerPayload,
) !?ResumedLayer {
    return loadResumedLayerTensorsInner(allocator, req, payload);
}

pub fn loadResumedLayerTensors(
    backing_allocator: std.mem.Allocator,
    req: ResumedLayerRequest,
    payload: EncodedLayerPayload,
) !OwnedResumedLayer {
    var arena = std.heap.ArenaAllocator.init(backing_allocator);
    errdefer arena.deinit();
    const layer = try loadResumedLayerTensorsAllocated(arena.allocator(), req, payload);
    return .{ .arena = arena, .layer = layer };
}

// ---------------------------------------------------------------------------
// JSON helpers, run fingerprint, and quantization config payload
// ---------------------------------------------------------------------------

fn appendJsonString(list: *std.ArrayList(u8), allocator: std.mem.Allocator, value: []const u8) !void {
    try list.append(allocator, '"');
    for (value) |ch| {
        switch (ch) {
            '"' => try list.appendSlice(allocator, "\\\""),
            '\\' => try list.appendSlice(allocator, "\\\\"),
            '\n' => try list.appendSlice(allocator, "\\n"),
            '\r' => try list.appendSlice(allocator, "\\r"),
            '\t' => try list.appendSlice(allocator, "\\t"),
            0x08 => try list.appendSlice(allocator, "\\b"),
            0x0c => try list.appendSlice(allocator, "\\f"),
            else => {
                if (ch < 0x20) {
                    const tmp = try std.fmt.allocPrint(allocator, "\\u{x:0>4}", .{ch});
                    defer allocator.free(tmp);
                    try list.appendSlice(allocator, tmp);
                } else {
                    try list.append(allocator, ch);
                }
            },
        }
    }
    try list.append(allocator, '"');
}

fn appendJsonOptionalString(
    list: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    value: ?[]const u8,
) !void {
    if (value) |v| return appendJsonString(list, allocator, v);
    try list.appendSlice(allocator, "null");
}

fn appendJsonInt(list: *std.ArrayList(u8), allocator: std.mem.Allocator, value: anytype) !void {
    const tmp = try std.fmt.allocPrint(allocator, "{d}", .{value});
    defer allocator.free(tmp);
    try list.appendSlice(allocator, tmp);
}

fn appendJsonFiniteFloat(list: *std.ArrayList(u8), allocator: std.mem.Allocator, value: f64) !void {
    if (!std.math.isFinite(value)) return error.InvalidFloat;
    const tmp = try std.fmt.allocPrint(allocator, "{d}", .{value});
    defer allocator.free(tmp);
    try list.appendSlice(allocator, tmp);
    if (std.mem.indexOfAny(u8, tmp, ".eE") == null) try list.appendSlice(allocator, ".0");
}

fn appendJsonOptionalFloat(
    list: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    value: ?f64,
) !void {
    if (value) |v| return appendJsonFiniteFloat(list, allocator, v);
    try list.appendSlice(allocator, "null");
}

fn appendJsonBool(list: *std.ArrayList(u8), allocator: std.mem.Allocator, value: bool) !void {
    try list.appendSlice(allocator, if (value) "true" else "false");
}

fn appendKey(list: *std.ArrayList(u8), allocator: std.mem.Allocator, key: []const u8) !void {
    try appendJsonString(list, allocator, key);
    try list.append(allocator, ':');
}

/// Deterministic 12-hex-char resume fingerprint matching the key set and
/// value semantics of `quantize_streaming_v6`.
pub fn computeFingerprint(
    allocator: std.mem.Allocator,
    cfg: StreamingConfig,
    policy: ResolvedPolicy,
    moe_layout: MoELayout,
) ![12]u8 {
    var json: std.ArrayList(u8) = .empty;
    defer json.deinit(allocator);
    try json.append(allocator, '{');

    try appendKey(&json, allocator, "blk_k");
    try appendJsonInt(&json, allocator, policy.blk_k);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "calib_digest");
    try appendJsonOptionalString(&json, allocator, cfg.calib_digest);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "calib_seqs");
    try appendJsonInt(&json, allocator, cfg.calib_seqs);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "calib_tokens");
    try appendJsonInt(&json, allocator, policy.calib_tokens);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "damp");
    try appendJsonFiniteFloat(&json, allocator, cfg.damp);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "dense_dtype");
    try appendJsonString(&json, allocator, cfg.dense_dtype);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "exclude");
    try appendJsonOptionalString(&json, allocator, cfg.exclude);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "expert_min_tokens");
    try appendJsonInt(&json, allocator, cfg.expert_min_tokens);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "expert_protect_bpw");
    try appendJsonOptionalFloat(&json, allocator, cfg.expert_protect_bpw);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "expert_protect_frac");
    try appendJsonFiniteFloat(&json, allocator, cfg.expert_protect_frac);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "format_version");
    try appendJsonString(&json, allocator, policy.format_version_text);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "include");
    try appendJsonOptionalString(&json, allocator, cfg.include);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "model_dtype");
    try appendJsonString(&json, allocator, cfg.model_dtype);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "moe_down_bpw");
    try appendJsonOptionalFloat(&json, allocator, cfg.moe_down_bpw);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "moe_layout");
    try appendJsonString(&json, allocator, moe_layout.name());

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "outer_svh");
    try appendJsonBool(&json, allocator, cfg.outer_svh);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "plain6_include");
    try appendJsonOptionalString(&json, allocator, cfg.plain6_include);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "plain8_include");
    try appendJsonOptionalString(&json, allocator, cfg.plain8_include);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "profile");
    try appendJsonString(&json, allocator, policy.profile);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "qad");
    try appendJsonBool(&json, allocator, policy.qad_enabled);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "qad_batch");
    try appendJsonInt(&json, allocator, cfg.qad_batch);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "qad_lr_cb");
    try appendJsonFiniteFloat(&json, allocator, cfg.qad_lr_cb);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "qad_lr_p");
    try appendJsonOptionalFloat(&json, allocator, cfg.qad_lr_p);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "qad_steps");
    try appendJsonInt(&json, allocator, cfg.qad_steps);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "qad_val");
    try appendJsonInt(&json, allocator, cfg.qad_val);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "rot_in");
    try appendJsonInt(&json, allocator, cfg.rot_in);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "rot_out");
    try appendJsonInt(&json, allocator, cfg.rot_out);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "row_table_bits");
    try appendJsonInt(&json, allocator, cfg.row_table_bits);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "row_table_include");
    try appendJsonOptionalString(&json, allocator, cfg.row_table_include);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "row_table_quant");
    try appendJsonString(&json, allocator, cfg.row_table_quant);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "seq_len");
    try appendJsonInt(&json, allocator, cfg.seq_len);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "src");
    try appendJsonString(&json, allocator, cfg.src);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "target_bpw");
    try appendJsonFiniteFloat(&json, allocator, cfg.target_bpw);

    try json.append(allocator, ',');
    try appendKey(&json, allocator, "tier6_include");
    try appendJsonOptionalString(&json, allocator, cfg.tier6_include);

    try json.append(allocator, '}');
    const s = try json.toOwnedSlice(allocator);
    defer allocator.free(s);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(s, &digest, .{});
    const hex = "0123456789abcdef";
    var out: [12]u8 = undefined;
    for (0..6) |i| {
        out[i * 2] = hex[digest[i] >> 4];
        out[i * 2 + 1] = hex[digest[i] & 0x0f];
    }
    return out;
}

fn overrideLess(_: void, a: LayerOverride, b: LayerOverride) bool {
    return std.mem.order(u8, a.base, b.base) == .lt;
}

/// Build the v6.2 quantization config payload (`config.json` contents)
/// containing `quantization_config` from totals and layer overrides.
pub fn buildQuantizationConfigJson(
    allocator: std.mem.Allocator,
    policy: ResolvedPolicy,
    cfg: StreamingConfig,
    totals: QuantTotals,
    moe_layout: MoELayout,
    overrides: []const LayerOverride,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(allocator, "{\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":");
    try appendJsonString(&out, allocator, policy.format_version_text);
    try out.appendSlice(allocator, ",\"mode\":\"streaming\",\"codebook\":");
    try appendJsonString(&out, allocator, policy.codebook);
    try out.appendSlice(allocator, ",\"profile\":");
    try appendJsonString(&out, allocator, policy.profile);
    try out.appendSlice(allocator, ",\"transform\":\"fwht_1d\",\"activation_quant\":\"pertok_sym_int8\",\"outer_svh\":");
    try appendJsonBool(&out, allocator, cfg.outer_svh);
    try out.appendSlice(allocator, ",\"rot_in\":");
    try appendJsonInt(&out, allocator, cfg.rot_in);
    try out.appendSlice(allocator, ",\"rot_out\":1,\"col_seed\":");
    try appendJsonInt(&out, allocator, v6.SEED_COL);
    try out.appendSlice(allocator, ",\"row_seed\":");
    try appendJsonInt(&out, allocator, v6.SEED_ROW_V6);
    try out.appendSlice(allocator, ",\"tile\":[");
    try appendJsonInt(&out, allocator, TILE_H_V6);
    try out.append(allocator, ',');
    try appendJsonInt(&out, allocator, TILE_W_V6);
    try out.appendSlice(allocator, "],\"requires\":[");

    const fracs = try codeFractions(allocator, totals);
    for (fracs, 0..) |f, i| {
        if (i != 0) try out.append(allocator, ',');
        try appendJsonString(&out, allocator, f.code);
    }
    try out.appendSlice(allocator, "],\"target_bpw\":");
    try appendJsonFiniteFloat(&out, allocator, cfg.target_bpw);
    try out.appendSlice(allocator, ",\"rounding\":\"");
    try out.appendSlice(allocator, if (policy.calibrated) "gptaq_a8" else "nearest");
    try out.appendSlice(allocator, "\",\"qad\":");
    try appendJsonBool(&out, allocator, policy.qad_enabled);
    try out.appendSlice(allocator, ",\"blk_k\":");
    try appendJsonInt(&out, allocator, policy.blk_k);
    try out.appendSlice(allocator, ",\"tile_alloc\":\"error_v1\",\"moe_layout\":");
    try appendJsonString(&out, allocator, moe_layout.name());

    if (moe_layout == .stacked) {
        var any_group = false;
        for (totals.groups_used) |used| {
            if (used) any_group = true;
        }
        if (any_group) {
            try out.appendSlice(allocator, ",\"moe_stacks\":{");
            var first = true;
            const group_order = [_]ExpertGroup{ .down, .gate_up, .w13, .w2 };
            for (group_order) |grp| {
                if (!totals.groups_used[@intFromEnum(grp)]) continue;
                if (!first) try out.append(allocator, ',');
                first = false;
                try appendJsonString(&out, allocator, grp.name());
                try out.appendSlice(allocator, ":[");
                const parts = grp.parts();
                for (parts, 0..) |p, pi| {
                    if (pi != 0) try out.append(allocator, ',');
                    try appendJsonString(&out, allocator, p);
                }
                try out.append(allocator, ']');
            }
            try out.append(allocator, '}');
        }
    }

    if (cfg.moe_down_bpw) |v| {
        try out.appendSlice(allocator, ",\"moe_down_bpw\":");
        try appendJsonFiniteFloat(&out, allocator, v);
    }
    if (cfg.expert_protect_frac > 0.0) {
        try out.appendSlice(allocator, ",\"expert_protect_frac\":");
        try appendJsonFiniteFloat(&out, allocator, cfg.expert_protect_frac);
    }
    if (cfg.expert_protect_bpw) |v| {
        try out.appendSlice(allocator, ",\"expert_protect_bpw\":");
        try appendJsonFiniteFloat(&out, allocator, v);
    }

    if (overrides.len != 0) {
        const sorted = try allocator.dupe(LayerOverride, overrides);
        std.mem.sort(LayerOverride, sorted, {}, overrideLess);
        try out.appendSlice(allocator, ",\"layer_overrides\":{");
        for (sorted, 0..) |ov, i| {
            if (i != 0) try out.append(allocator, ',');
            try appendJsonString(&out, allocator, ov.base);
            try out.appendSlice(allocator, ":{\"rot_in\":");
            try appendJsonInt(&out, allocator, ov.rot_in);
            try out.appendSlice(allocator, ",\"rot_out\":");
            try appendJsonInt(&out, allocator, ov.rot_out);
            try out.append(allocator, '}');
        }
        try out.append(allocator, '}');
    }
    if (!eql(cfg.row_table_quant, "none")) {
        try out.appendSlice(allocator, ",\"row_table_quant\":");
        try appendJsonString(&out, allocator, cfg.row_table_quant);
    }
    if (!eql(cfg.dense_dtype, "preserve")) {
        try out.appendSlice(allocator, ",\"dense_dtype\":");
        try appendJsonString(&out, allocator, cfg.dense_dtype);
    }
    try out.appendSlice(allocator, "}}");
    return out.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Engram detection and auxiliary-file copy planning (streaming_common)
// ---------------------------------------------------------------------------

pub fn isEngramTable(name: []const u8) bool {
    return contains(name, "lookup_table") or
        contains(name, "multi_head_embedding") or
        endsWith(name, ".engram_table") or
        contains(name, ".engram_embeddings.");
}

pub fn isEngramWeightTensor(name: []const u8, shape: []const usize, dtype: DType) bool {
    return isEngramTable(name) and shape.len == 2 and
        (dtype == .bf16 or dtype == .f16 or dtype == .f32);
}

/// `weight_key` with `.weight` removed, then `.weight_scale_inv` appended.
pub fn engramScaleKey(buf: []u8, weight_key: []const u8) ![]const u8 {
    const base = stripWeight(weight_key);
    return std.fmt.bufPrint(buf, "{s}.weight_scale_inv", .{base});
}

pub const AuxEntry = struct {
    name: []const u8,
    is_dir: bool = false,
    bytes: u64 = 0,
};

pub fn shouldCopyAuxiliary(name: []const u8) bool {
    if (eql(name, "config.json") or eql(name, "model.safetensors.index.json")) return false;
    if (endsWith(name, ".safetensors")) return false;
    if (startsWith(name, ".")) return false;
    return true;
}

/// Port of `_copy_auxiliary_files` selection: top-level non-hidden files and
/// directories except safetensors shards, `config.json` and the shard index.
pub fn auxiliaryCopyPlan(allocator: std.mem.Allocator, entries: []const AuxEntry) ![]AuxEntry {
    var list: std.ArrayList(AuxEntry) = .empty;
    for (entries) |ent| {
        if (shouldCopyAuxiliary(ent.name)) try list.append(allocator, ent);
    }
    return list.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Checkpoint shard handoff (row-table provider is injected)
// ---------------------------------------------------------------------------

pub const RowTableMode = enum {
    none,
    int8row,
    packedrow,

    pub fn name(self: RowTableMode) []const u8 {
        return switch (self) {
            .none => "none",
            .int8row => "int8row",
            .packedrow => "packedrow",
        };
    }

    pub fn parse(text: []const u8) !RowTableMode {
        if (eql(text, "none")) return .none;
        if (eql(text, "int8row")) return .int8row;
        if (eql(text, "packedrow")) return .packedrow;
        return error.InvalidRowTableMode;
    }
};

pub const DenseDtype = enum {
    preserve,
    float16,

    pub fn parse(text: []const u8) !DenseDtype {
        if (eql(text, "preserve")) return .preserve;
        if (eql(text, "float16")) return .float16;
        return error.InvalidDenseDtype;
    }
};

pub const RowTableMetrics = struct {
    key: []const u8,
    base: []const u8,
    mode: RowTableMode,
    shape: [2]usize,
    nmse: f64,
    max_row_nmse: f64,
    min_cosine: f64,
    bytes: u64,
    bpw: f64,
};

pub const RowTableRequest = struct {
    allocator: std.mem.Allocator,
    key: []const u8,
    base: []const u8,
    tensor: TensorData,
    mode: RowTableMode,
    nbits: u8,
    chunk_rows: usize,
};

pub const RowTableOutput = struct {
    fields: []const TensorData,
    metrics: RowTableMetrics,
};

pub const RowTableProvider = struct {
    ctx: ?*anyopaque = null,
    quantizeFn: *const fn (ctx: ?*anyopaque, req: RowTableRequest) anyerror!RowTableOutput,

    pub fn quantize(self: RowTableProvider, req: RowTableRequest) !RowTableOutput {
        return self.quantizeFn(self.ctx, req);
    }
};

pub const LayerMeta = struct {
    tag: []const u8,
    fp: []const u8 = "",
    dir: []const u8 = "",
    file: []const u8 = "",
    quantized_layers: u64 = 0,
    quant_bytes: u64 = 0,
    quant_weights: u64 = 0,
    modeled_sum: f64 = 0.0,
    encoded_fields: []const TensorData = &.{},
    norm_overrides: []const TensorData = &.{},
    qad_log: ?QadLog = null,
};

pub const SourceShard = struct {
    name: []const u8,
    path: []const u8 = "",
    hi2_version: []const u8 = FORMAT_VERSION_V62,
    file_size: u64 = 0,
    hardlinkable: bool = true,
    tensors: []const TensorData,
};

pub const ShardExportOptions = struct {
    format_version: []const u8 = FORMAT_VERSION_V62,
    max_shard_bytes: ?usize = null,
    dense_dtype: DenseDtype = .preserve,
    hardlink_untouched: bool = true,
    row_table_quant: RowTableMode = .none,
    row_table_matcher: ?NameMatcher = null,
    row_table_bits: u8 = 4,
    row_table_provider: ?RowTableProvider = null,
    row_table_chunk_rows: usize = DEFAULT_ROW_TABLE_CHUNK_ROWS,
};

pub const ShardExportInputs = struct {
    source_shards: []const SourceShard,
    layer_bindings: []const LayerBinding = &.{},
    layer_metas: []const LayerMeta = &.{},
    options: ShardExportOptions = .{},
    config_payload: ?[]const u8 = null,
    norm_overrides: []const TensorData = &.{},
    auxiliary: []const AuxEntry = &.{},
    workdir: []const u8 = "",
};

pub const WeightMapOut = struct {
    key: []const u8,
    shard: []const u8,
};

pub const ExportedShard = struct {
    name: []const u8,
    tensors: []const TensorData,
    total_bytes: u64,
    file_size: u64,
    passthrough: bool,
    hardlinked: bool,
    hi2_version: []const u8,
};

pub const ShardExportPlan = struct {
    shards: []const ExportedShard,
    weight_map: []const WeightMapOut,
    index_written: bool,
    index_total_size: u64,
    config_written: bool,
    config_payload: []const u8,
    non_quantized_tensors: u64,
    total_tensor_bytes: u64,
    dst_bytes: u64,
    src_safetensors_bytes: u64,
    total_shards: usize,
    row_table_metrics: []const RowTableMetrics,
    aux_copied: []const AuxEntry,
    hi2_version: []const u8,
};

pub const OwnedShardExport = struct {
    arena: std.heap.ArenaAllocator,
    plan: ShardExportPlan,

    pub fn deinit(self: *OwnedShardExport) void {
        self.arena.deinit();
    }
};

const PendingShard = struct {
    tensors: []const TensorData,
    total_bytes: u64,
    passthrough: bool,
    hardlinked: bool,
    hi2_version: []const u8,
    file_size: u64,
};

const ShardAccumulator = struct {
    allocator: std.mem.Allocator,
    max_shard_bytes: usize,
    version: []const u8,
    buf: std.ArrayList(TensorData) = .empty,
    buf_names: std.StringHashMapUnmanaged(void) = .empty,
    buf_bytes: u64 = 0,
    pending: std.ArrayList(PendingShard) = .empty,
    total_tensor_bytes: u64 = 0,

    fn init(allocator: std.mem.Allocator, max_shard_bytes: usize, version: []const u8) ShardAccumulator {
        return .{
            .allocator = allocator,
            .max_shard_bytes = max_shard_bytes,
            .version = version,
        };
    }

    fn maxBytesU64(self: *const ShardAccumulator) u64 {
        return @intCast(self.max_shard_bytes);
    }

    fn flush(self: *ShardAccumulator) !void {
        if (self.buf.items.len == 0) return;
        const tensors = try self.allocator.dupe(TensorData, self.buf.items);
        const file_size = try estimatedSafetensorsFileSize(self.allocator, tensors, self.version);
        try self.pending.append(self.allocator, .{
            .tensors = tensors,
            .total_bytes = self.buf_bytes,
            .passthrough = false,
            .hardlinked = false,
            .hi2_version = self.version,
            .file_size = file_size,
        });
        self.buf.clearRetainingCapacity();
        self.buf_names.clearRetainingCapacity();
        self.buf_bytes = 0;
    }

    fn addGroup(self: *ShardAccumulator, tensors: []const TensorData) !void {
        if (tensors.len == 0) return;
        var nb: u64 = 0;
        for (tensors) |t| {
            try t.validate();
            nb = std.math.add(u64, nb, @intCast(try t.payloadBytes())) catch return error.InvalidTensorBytes;
        }
        if (self.buf.items.len > 0 and self.buf_bytes + nb > self.maxBytesU64()) {
            try self.flush();
        }
        for (tensors) |t| {
            if (self.buf_names.get(t.name) != null) return error.DuplicateShardTensor;
            try self.buf_names.put(self.allocator, t.name, {});
            try self.buf.append(self.allocator, t);
        }
        self.buf_bytes += nb;
        self.total_tensor_bytes += nb;
        if (self.buf_bytes >= self.maxBytesU64()) try self.flush();
    }

    fn addPassthrough(
        self: *ShardAccumulator,
        tensors: []const TensorData,
        total_bytes: u64,
        hardlinked: bool,
        hi2_version: []const u8,
        file_size: u64,
    ) !void {
        for (tensors) |t| try t.validate();
        try self.pending.append(self.allocator, .{
            .tensors = tensors,
            .total_bytes = total_bytes,
            .passthrough = true,
            .hardlinked = hardlinked,
            .hi2_version = hi2_version,
            .file_size = file_size,
        });
        self.total_tensor_bytes += total_bytes;
    }
};

fn strLess(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn tensorNameLess(_: void, a: TensorData, b: TensorData) bool {
    return std.mem.order(u8, a.name, b.name) == .lt;
}

fn keyShardLess(_: void, a: WeightMapOut, b: WeightMapOut) bool {
    const by_key = std.mem.order(u8, a.key, b.key);
    if (by_key != .eq) return by_key == .lt;
    return std.mem.order(u8, a.shard, b.shard) == .lt;
}

fn bindingLess(_: void, a: LayerBinding, b: LayerBinding) bool {
    return std.mem.order(u8, a.key, b.key) == .lt;
}

fn fieldBase(name: []const u8) []const u8 {
    const mark = ".hi2v6_";
    if (std.mem.lastIndexOf(u8, name, mark)) |idx| return name[0..idx];
    return name;
}

const FieldGroup = struct {
    base: []const u8,
    tensors: std.ArrayList(TensorData) = .empty,
};

fn fieldGroupLess(groups: []const FieldGroup, a: usize, b: usize) bool {
    return std.mem.order(u8, groups[a].base, groups[b].base) == .lt;
}

fn emitEncodedLayerInto(
    allocator: std.mem.Allocator,
    acc: *ShardAccumulator,
    tag: []const u8,
    layer_meta_map: *const std.StringHashMapUnmanaged(usize),
    layer_metas: []const LayerMeta,
    emitted_tags: *std.StringHashMapUnmanaged(void),
) !void {
    const meta_idx = layer_meta_map.get(tag) orelse return error.MissingLayerMeta;
    const meta = layer_metas[meta_idx];
    if (meta.encoded_fields.len != 0) {
        const sorted = try allocator.dupe(TensorData, meta.encoded_fields);
        std.mem.sort(TensorData, sorted, {}, tensorNameLess);
        var groups: std.ArrayList(FieldGroup) = .empty;
        var base_map: std.StringHashMapUnmanaged(usize) = .empty;
        for (sorted) |t| {
            const base = fieldBase(t.name);
            const gi = base_map.get(base) orelse blk: {
                const new_idx = groups.items.len;
                try base_map.put(allocator, base, new_idx);
                try groups.append(allocator, .{ .base = base });
                break :blk new_idx;
            };
            try groups.items[gi].tensors.append(allocator, t);
        }
        const order = try allocator.alloc(usize, groups.items.len);
        for (order, 0..) |*slot, i| slot.* = i;
        std.mem.sort(usize, order, groups.items, fieldGroupLess);
        for (order) |gi| {
            try acc.addGroup(groups.items[gi].tensors.items);
        }
    }
    try emitted_tags.put(allocator, tag, {});
}

fn isRowTableCandidate(
    key: []const u8,
    tensor: TensorData,
    mode: RowTableMode,
    matcher: ?NameMatcher,
) bool {
    if (mode == .none) return false;
    const m = matcher orelse return false;
    if (!m.matches(key)) return false;
    if (tensor.shape.len != 2) return false;
    return tensor.dtype == .bf16 or tensor.dtype == .f16 or tensor.dtype == .f32;
}

fn castBf16ToF16Tensor(allocator: std.mem.Allocator, tensor: TensorData) !TensorData {
    try tensor.validate();
    const bytes = try allocator.alloc(u8, tensor.bytes.len);
    var i: usize = 0;
    while (i < tensor.bytes.len) : (i += 2) {
        const bits = std.mem.readInt(u16, tensor.bytes[i..][0..2], .little);
        const val: f32 = @bitCast(@as(u32, bits) << 16);
        const h: f16 = @floatCast(val);
        const hb: u16 = @bitCast(h);
        std.mem.writeInt(u16, bytes[i..][0..2], hb, .little);
    }
    return .{
        .name = tensor.name,
        .dtype = .f16,
        .shape = tensor.shape,
        .bytes = bytes,
    };
}

/// Deterministic estimate of a safetensors file size (8-byte length prefix,
/// 8-byte aligned JSON header, payload bytes). Used for plan receipts without
/// performing filesystem writes.
pub fn estimatedSafetensorsFileSize(
    allocator: std.mem.Allocator,
    tensors: []const TensorData,
    hi2_version: []const u8,
) !u64 {
    var payload_bytes: u64 = 0;
    for (tensors) |t| {
        try t.validate();
        payload_bytes = std.math.add(u64, payload_bytes, @intCast(try t.payloadBytes())) catch
            return error.InvalidTensorBytes;
    }
    const order = try allocator.alloc(usize, tensors.len);
    for (order, 0..) |*slot, i| slot.* = i;
    const SortCtx = struct {
        ts: []const TensorData,
        fn lt(ctx: @This(), a: usize, b: usize) bool {
            return std.mem.order(u8, ctx.ts[a].name, ctx.ts[b].name) == .lt;
        }
    };
    std.mem.sort(usize, order, SortCtx{ .ts = tensors }, SortCtx.lt);
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(allocator);
    try header.appendSlice(allocator, "{\"__metadata__\":{\"format\":\"pt\",\"hi2_version\":");
    try appendJsonString(&header, allocator, hi2_version);
    try header.append(allocator, '}');
    var offset: u64 = 0;
    for (order) |idx| {
        const t = tensors[idx];
        try header.append(allocator, ',');
        try appendJsonString(&header, allocator, t.name);
        try header.appendSlice(allocator, ":{\"dtype\":");
        try appendJsonString(&header, allocator, t.dtype.safetensorsName());
        try header.appendSlice(allocator, ",\"shape\":[");
        for (t.shape, 0..) |dim, di| {
            if (di != 0) try header.append(allocator, ',');
            try appendJsonInt(&header, allocator, dim);
        }
        try header.appendSlice(allocator, "],\"data_offsets\":[");
        try appendJsonInt(&header, allocator, offset);
        const nb: u64 = @intCast(try t.payloadBytes());
        offset += nb;
        try header.append(allocator, ',');
        try appendJsonInt(&header, allocator, offset);
        try header.appendSlice(allocator, "]}");
    }
    try header.append(allocator, '}');
    const padded_header = ((header.items.len + 7) / 8) * 8;
    return 8 + @as(u64, @intCast(padded_header)) + payload_bytes;
}

/// Port of `_export_sharded_checkpoint_v6` without filesystem I/O. All
/// source/output tensors are slice views; pending shards, hardlink choices,
/// replacement keys, encoded-layer attachment, row-table quantization via the
/// injected provider, dtype casting, index/config emission, and auxiliary
/// copy selection are computed in memory.
pub fn exportShardedCheckpointInto(
    allocator: std.mem.Allocator,
    inputs: ShardExportInputs,
    out_plan: *ShardExportPlan,
) !void {
    const profile = try v6p.requireWritableText(inputs.options.format_version);
    const version = profile.canonicalVersion();
    const max_shard_bytes = inputs.options.max_shard_bytes orelse (4 * 1024 * 1024 * 1024);
    if (max_shard_bytes == 0) return error.InvalidShardBytes;
    if (inputs.options.row_table_quant != .none) {
        const b = inputs.options.row_table_bits;
        if (b != 2 and b != 3 and b != 4) return error.InvalidRowTableBits;
    }

    var shard_index: std.StringHashMapUnmanaged(usize) = .empty;
    var tensor_map: std.StringHashMapUnmanaged(*const TensorData) = .empty;
    var key_to_shard: std.StringHashMapUnmanaged(usize) = .empty;
    var wmap_seed: std.ArrayList(WeightMapOut) = .empty;
    var src_bytes: u64 = 0;

    for (inputs.source_shards, 0..) |sh, si| {
        if (shard_index.get(sh.name) != null) return error.DuplicateSourceShard;
        try shard_index.put(allocator, sh.name, si);
        for (sh.tensors, 0..) |t, ti| {
            if (key_to_shard.get(t.name) != null) return error.DuplicateSourceKey;
            try key_to_shard.put(allocator, t.name, si);
            const ptr = &sh.tensors[ti];
            try tensor_map.put(allocator, t.name, ptr);
            try wmap_seed.append(allocator, .{ .key = t.name, .shard = sh.name });
        }
    }
    std.mem.sort(WeightMapOut, wmap_seed.items, {}, keyShardLess);

    const keys_by_shard = try allocator.alloc(std.ArrayList([]const u8), inputs.source_shards.len);
    for (keys_by_shard) |*l| l.* = .empty;
    for (wmap_seed.items) |e| {
        const si = shard_index.get(e.shard).?;
        try keys_by_shard[si].append(allocator, e.key);
    }
    // Reference iterates `shards = sorted(set(wmap.values()))`; shards with no
    // mapped tensors are not emitted.
    const ShardOrderCtx = struct {
        shards: []const SourceShard,
        fn lt(ctx: @This(), a: usize, b: usize) bool {
            return std.mem.order(u8, ctx.shards[a].name, ctx.shards[b].name) == .lt;
        }
    };
    var shard_order: std.ArrayList(usize) = .empty;
    for (inputs.source_shards, 0..) |_, si| {
        if (keys_by_shard[si].items.len != 0) try shard_order.append(allocator, si);
    }
    std.mem.sort(usize, shard_order.items, ShardOrderCtx{ .shards = inputs.source_shards }, ShardOrderCtx.lt);

    const AttachedTag = struct { tag: []const u8, shard: []const u8 };
    var attach_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    var attach_list: std.ArrayList(AttachedTag) = .empty;
    var replaced_keys: std.StringHashMapUnmanaged(void) = .empty;
    const sorted_bindings = try allocator.dupe(LayerBinding, inputs.layer_bindings);
    std.mem.sort(LayerBinding, sorted_bindings, {}, bindingLess);
    for (sorted_bindings) |b| {
        const si = key_to_shard.get(b.key) orelse return error.UnknownLayerBindingKey;
        const sh_name = inputs.source_shards[si].name;
        try replaced_keys.put(allocator, b.key, {});
        const tag = try tagForLayerAlloc(allocator, b.layer_idx);
        if (attach_map.get(tag) == null) {
            try attach_map.put(allocator, tag, sh_name);
            try attach_list.append(allocator, .{ .tag = tag, .shard = sh_name });
        }
    }

    var layer_meta_map: std.StringHashMapUnmanaged(usize) = .empty;
    for (inputs.layer_metas, 0..) |m, i| {
        if (layer_meta_map.get(m.tag) != null) return error.DuplicateLayerMetaTag;
        try layer_meta_map.put(allocator, m.tag, i);
    }

    var norm_map: std.StringHashMapUnmanaged(usize) = .empty;
    for (inputs.norm_overrides, 0..) |t, i| {
        try norm_map.put(allocator, t.name, i);
    }

    var acc = ShardAccumulator.init(allocator, max_shard_bytes, version);
    var rt_metrics: std.ArrayList(RowTableMetrics) = .empty;
    var non_quant_count: u64 = 0;
    var emitted_tags: std.StringHashMapUnmanaged(void) = .empty;

    for (shard_order.items) |si| {
        const sh = inputs.source_shards[si];
        const sh_keys = keys_by_shard[si].items;
        if (sh.file_size != 0) {
            src_bytes += sh.file_size;
        } else {
            src_bytes += try estimatedSafetensorsFileSize(allocator, sh.tensors, sh.hi2_version);
        }
        var tags_here: std.ArrayList([]const u8) = .empty;
        for (attach_list.items) |at| {
            if (std.mem.eql(u8, at.shard, sh.name) and emitted_tags.get(at.tag) == null) {
                try tags_here.append(allocator, at.tag);
            }
        }
        std.mem.sort([]const u8, tags_here.items, {}, strLess);

        var has_replaced = false;
        var has_norm_ov = false;
        for (sh_keys) |k| {
            if (replaced_keys.get(k) != null) has_replaced = true;
            if (norm_map.get(k) != null) has_norm_ov = true;
        }

        if (!has_replaced and tags_here.items.len == 0 and !has_norm_ov) {
            var needs_cast = false;
            var has_rt = false;
            for (sh_keys) |k| {
                const t = tensor_map.get(k).?.*;
                if (isRowTableCandidate(k, t, inputs.options.row_table_quant, inputs.options.row_table_matcher)) {
                    has_rt = true;
                } else if (inputs.options.dense_dtype == .float16 and t.dtype == .bf16) {
                    needs_cast = true;
                }
            }
            if (!needs_cast and !has_rt) {
                const pass_tensors = try allocator.alloc(TensorData, sh_keys.len);
                var pass_bytes: u64 = 0;
                for (sh_keys, 0..) |k, i| {
                    const t = tensor_map.get(k).?.*;
                    try t.validate();
                    pass_tensors[i] = t;
                    pass_bytes += @intCast(try t.payloadBytes());
                }
                const fsize = if (sh.file_size != 0)
                    sh.file_size
                else
                    try estimatedSafetensorsFileSize(
                        allocator,
                        if (sh.tensors.len != 0) sh.tensors else pass_tensors,
                        sh.hi2_version,
                    );
                const linked = inputs.options.hardlink_untouched and sh.hardlinkable;
                try acc.addPassthrough(pass_tensors, pass_bytes, linked, sh.hi2_version, fsize);
                non_quant_count += sh_keys.len;
                continue;
            }
        }

        for (sh_keys) |k| {
            if (replaced_keys.get(k) != null) continue;
            var t = tensor_map.get(k).?.*;
            try t.validate();

            if (isRowTableCandidate(k, t, inputs.options.row_table_quant, inputs.options.row_table_matcher)) {
                const provider = inputs.options.row_table_provider orelse return error.RowTableProviderUnavailable;
                const base = stripWeight(k);
                const req = RowTableRequest{
                    .allocator = allocator,
                    .key = k,
                    .base = base,
                    .tensor = t,
                    .mode = inputs.options.row_table_quant,
                    .nbits = inputs.options.row_table_bits,
                    .chunk_rows = inputs.options.row_table_chunk_rows,
                };
                const produced = try provider.quantize(req);
                if (produced.fields.len == 0) return error.InvalidRowTableFields;
                for (produced.fields) |f| {
                    if (!startsWith(f.name, base) or f.name.len <= base.len or f.name[base.len] != '.') {
                        return error.InvalidRowTableFields;
                    }
                    try f.validate();
                }
                const m = produced.metrics;
                if (!std.math.isFinite(m.nmse) or !std.math.isFinite(m.max_row_nmse) or
                    !std.math.isFinite(m.min_cosine) or !std.math.isFinite(m.bpw))
                {
                    return error.InvalidRowTableMetrics;
                }
                if (m.key.len != 0 and !std.mem.eql(u8, m.key, k)) return error.InvalidRowTableMetrics;
                if (m.base.len != 0 and !std.mem.eql(u8, m.base, base)) return error.InvalidRowTableMetrics;
                try rt_metrics.append(allocator, .{
                    .key = try allocator.dupe(u8, k),
                    .base = try allocator.dupe(u8, base),
                    .mode = inputs.options.row_table_quant,
                    .shape = .{ t.shape[0], t.shape[1] },
                    .nmse = m.nmse,
                    .max_row_nmse = m.max_row_nmse,
                    .min_cosine = m.min_cosine,
                    .bytes = m.bytes,
                    .bpw = m.bpw,
                });
                try acc.addGroup(produced.fields);
                continue;
            }

            if (norm_map.get(k)) |ni| {
                t = inputs.norm_overrides[ni];
                try t.validate();
            }
            if (inputs.options.dense_dtype == .float16 and t.dtype == .bf16) {
                t = try castBf16ToF16Tensor(allocator, t);
            }
            try acc.addGroup(&.{t});
            non_quant_count += 1;
        }

        for (tags_here.items) |tag| {
            try emitEncodedLayerInto(
                allocator,
                &acc,
                tag,
                &layer_meta_map,
                inputs.layer_metas,
                &emitted_tags,
            );
        }
    }

    var remaining_tags: std.ArrayList([]const u8) = .empty;
    for (inputs.layer_metas) |m| {
        if (emitted_tags.get(m.tag) == null) try remaining_tags.append(allocator, m.tag);
    }
    std.mem.sort([]const u8, remaining_tags.items, {}, strLess);
    for (remaining_tags.items) |tag| {
        try emitEncodedLayerInto(
            allocator,
            &acc,
            tag,
            &layer_meta_map,
            inputs.layer_metas,
            &emitted_tags,
        );
    }
    try acc.flush();

    const total_shards = acc.pending.items.len;
    const plan_shards = try allocator.alloc(ExportedShard, total_shards);
    var weight_map_out: std.ArrayList(WeightMapOut) = .empty;
    var dst_bytes: u64 = 0;
    var index_written = false;
    if (total_shards == 1) {
        const p = acc.pending.items[0];
        const final_name = try allocator.dupe(u8, "model.safetensors");
        dst_bytes += p.file_size;
        for (p.tensors) |t| try weight_map_out.append(allocator, .{ .key = t.name, .shard = final_name });
        plan_shards[0] = .{
            .name = final_name,
            .tensors = p.tensors,
            .total_bytes = p.total_bytes,
            .file_size = p.file_size,
            .passthrough = p.passthrough,
            .hardlinked = p.hardlinked,
            .hi2_version = p.hi2_version,
        };
    } else {
        index_written = true;
        for (acc.pending.items, 0..) |p, i| {
            const final_name = try std.fmt.allocPrint(
                allocator,
                "model-{d:0>5}-of-{d:0>5}.safetensors",
                .{ i + 1, total_shards },
            );
            dst_bytes += p.file_size;
            for (p.tensors) |t| try weight_map_out.append(allocator, .{ .key = t.name, .shard = final_name });
            plan_shards[i] = .{
                .name = final_name,
                .tensors = p.tensors,
                .total_bytes = p.total_bytes,
                .file_size = p.file_size,
                .passthrough = p.passthrough,
                .hardlinked = p.hardlinked,
                .hi2_version = p.hi2_version,
            };
        }
    }

    out_plan.* = .{
        .shards = plan_shards,
        .weight_map = try weight_map_out.toOwnedSlice(allocator),
        .index_written = index_written,
        .index_total_size = acc.total_tensor_bytes,
        .config_written = true,
        .config_payload = inputs.config_payload orelse "{}",
        .non_quantized_tensors = non_quant_count,
        .total_tensor_bytes = acc.total_tensor_bytes,
        .dst_bytes = dst_bytes,
        .src_safetensors_bytes = src_bytes,
        .total_shards = total_shards,
        .row_table_metrics = try rt_metrics.toOwnedSlice(allocator),
        .aux_copied = try auxiliaryCopyPlan(allocator, inputs.auxiliary),
        .hi2_version = version,
    };
}

/// Arena-owning wrapper for `exportShardedCheckpointInto`.
pub fn exportShardedCheckpointV6(
    backing_allocator: std.mem.Allocator,
    inputs: ShardExportInputs,
) !OwnedShardExport {
    var arena = std.heap.ArenaAllocator.init(backing_allocator);
    errdefer arena.deinit();
    var plan: ShardExportPlan = undefined;
    try exportShardedCheckpointInto(arena.allocator(), inputs, &plan);
    return .{ .arena = arena, .plan = plan };
}

// ---------------------------------------------------------------------------
// Streaming state machine: start -> layer -> shard -> finish
// ---------------------------------------------------------------------------

pub const Phase = enum { start, layer, shard, finish, failed };

pub const EventKind = enum {
    started,
    resume_state_loaded,
    resume_state_ignored,
    layer_resumed,
    layer_skipped,
    layer_replay,
    layer_started,
    layer_completed,
    layer_replayed,
    layer_failed,
    shards_ready,
    shard_emitted,
    finished,
    failed,
};

pub const ProgressEvent = struct {
    kind: EventKind,
    phase: Phase,
    layer_idx: ?usize = null,
    tag: []const u8 = "",
    quantized_layers: u64 = 0,
    quant_bytes: u64 = 0,
    quant_weights: u64 = 0,
    modeled_sum: f64 = 0.0,
    shard_index: ?usize = null,
    resumed: bool = false,
    accepted: bool = false,
};

pub const FailureInfo = struct {
    phase: Phase,
    layer_idx: ?usize = null,
    tag: []const u8 = "",
    error_name: []const u8,
    message: []const u8,
    completed_layers: usize,
    resumable: bool,
};

pub const ResumeIgnoreReason = enum {
    disabled,
    not_calibrated,
    unreadable,
    fingerprint_mismatch,
};

pub const LayerContext = struct {
    layer_idx: ?usize,
    tag: []const u8,
    dense: []SourceEntry,
    fused: []SourceEntry,
    calibrated: bool,
    is_last_cal_layer: bool,
};

pub const Step = union(enum) {
    encode: LayerContext,
    datafree: LayerContext,
    replay: LayerContext,
    shard_ready: void,
};

pub const LayerOutcome = struct {
    tensors: []const ParsedLayerTensor = &.{},
    encoded_fields: []const TensorData = &.{},
    norm_overrides: []const TensorData = &.{},
    qad_log: ?QadLog = null,
    hidden_q: ?[]const f32 = null,
    hidden_c: ?[]const f32 = null,
};

pub const QadLayerLog = struct {
    tag: []const u8,
    log: QadLog,
};

pub const StreamingInputs = struct {
    config: StreamingConfig = .{},
    source_infos: []const SourceTensorInfo = &.{},
    matchers: InventoryMatchers = .{},
    encoded_layers: []const EncodedLayerPayload = &.{},
    resume_state: ?ResumeStateInput = null,
    initial_hidden_q: []const f32 = &.{},
    initial_hidden_c: []const f32 = &.{},
};

const PendingStep = enum { encode, datafree, replay };

const ResumeDecision = enum { auto_skip, replay };

const ResolvedMatchers = struct {
    include: ?NameMatcher = null,
    exclude: NameMatcher = .{ .matchFn = &matchDefaultExclude },
    plain6_include: ?NameMatcher = null,
    tier6_include: ?NameMatcher = null,
    plain8_include: ?NameMatcher = null,
    row_table_include: ?NameMatcher = null,

    fn toInventory(self: ResolvedMatchers) InventoryMatchers {
        return .{
            .include = self.include,
            .exclude = self.exclude,
            .plain6_include = self.plain6_include,
            .tier6_include = self.tier6_include,
            .plain8_include = self.plain8_include,
            .row_table_include = self.row_table_include,
        };
    }
};

fn resolveMatchers(cfg: StreamingConfig, supplied: InventoryMatchers) !ResolvedMatchers {
    var out = ResolvedMatchers{};
    if (cfg.include != null) {
        out.include = supplied.include orelse return error.PatternMatcherRequired;
    }
    if (cfg.exclude != null) {
        out.exclude = supplied.exclude orelse return error.PatternMatcherRequired;
    } else if (supplied.exclude) |m| {
        out.exclude = m;
    }
    if (cfg.plain6_include != null) {
        out.plain6_include = supplied.plain6_include orelse return error.PatternMatcherRequired;
    }
    if (cfg.tier6_include != null) {
        out.tier6_include = supplied.tier6_include orelse return error.PatternMatcherRequired;
    }
    if (cfg.plain8_include != null) {
        out.plain8_include = supplied.plain8_include orelse return error.PatternMatcherRequired;
    }
    if (!eql(cfg.row_table_quant, "none")) {
        if (cfg.row_table_include != null) {
            out.row_table_include = supplied.row_table_include orelse return error.PatternMatcherRequired;
        } else {
            out.row_table_include = defaultRowTableIncludeMatcher();
        }
    }
    return out;
}

pub const RunSummary = struct {
    format_version: []const u8,
    quantized_layers: u64,
    quant_bytes: u64,
    quant_weights: u64,
    modeled_bpw: f64,
    actual_quant_bpw: f64,
    calibrated: bool,
    calib_tokens: usize,
    qad_enabled: bool,
    qad_improved_layers: u64,
    qad_kept_layers: u64,
    qad_elapsed_sec: f64,
    moe_layout: MoELayout,
    total_shards: usize,
    non_quantized_tensors: u64,
    total_tensor_bytes: u64,
    dst_bytes: u64,
    src_safetensors_bytes: u64,
    requires: [][]const u8,
    fractions: []const CodeFraction,
};

pub const StreamingMachine = struct {
    arena: std.heap.ArenaAllocator,
    backing: std.mem.Allocator,

    config: StreamingConfig = .{},
    policy: ?ResolvedPolicy = null,
    supplied_matchers: InventoryMatchers = .{},
    resolved_matchers: ResolvedMatchers = .{},
    fingerprint: [12]u8 = @splat('0'),
    fp_slice: []const u8 = "",
    workdir: []const u8 = "",
    enc_dir: []const u8 = "",
    moe_layout: MoELayout = .per_expert,

    inventory: ?Inventory = null,
    schedule: ?Schedule = null,
    layer_bindings: []LayerBinding = &.{},
    input_layers: []const EncodedLayerPayload = &.{},

    phase: Phase = .start,
    phase_log: std.ArrayList(Phase) = .empty,
    events: std.ArrayList(ProgressEvent) = .empty,
    cursor: usize = 0,
    pending: ?PendingStep = null,

    totals: QuantTotals = .{},
    layer_metas: std.ArrayList(LayerMeta) = .empty,
    completed_layers: std.ArrayList(EncodedLayerPayload) = .empty,
    norm_overrides: std.ArrayList(TensorData) = .empty,
    layer_overrides: std.ArrayList(LayerOverride) = .empty,
    qad_logs: std.ArrayList(QadLayerLog) = .empty,
    qad_improved_layers: u64 = 0,
    qad_kept_layers: u64 = 0,
    qad_elapsed_sec: f64 = 0.0,
    resumed_any: bool = false,

    loaded_state: ?ResumeState = null,
    saved_state: ?ResumeState = null,
    current_hidden_q: []f32 = &.{},
    current_hidden_c: []f32 = &.{},
    resume_ignored: ?ResumeIgnoreReason = null,
    failure: ?FailureInfo = null,
    shard_export: ?ShardExportPlan = null,

    pub fn init(backing_allocator: std.mem.Allocator) StreamingMachine {
        return .{
            .arena = std.heap.ArenaAllocator.init(backing_allocator),
            .backing = backing_allocator,
        };
    }

    fn freeF32(self: *StreamingMachine, slice: []f32) void {
        if (slice.len != 0) self.backing.free(slice);
    }

    fn cloneF32(self: *StreamingMachine, src: []const f32) ![]f32 {
        if (src.len == 0) return &.{};
        const out = try self.backing.alloc(f32, src.len);
        @memcpy(out, src);
        return out;
    }

    pub fn deinit(self: *StreamingMachine) void {
        self.freeF32(self.current_hidden_q);
        self.freeF32(self.current_hidden_c);
        if (self.loaded_state) |st| {
            self.freeF32(st.hidden_q);
            self.freeF32(st.hidden_c);
        }
        if (self.saved_state) |st| {
            self.freeF32(st.hidden_q);
            self.freeF32(st.hidden_c);
        }
        self.arena.deinit();
    }

    fn ga(self: *StreamingMachine) std.mem.Allocator {
        return self.arena.allocator();
    }

    fn setCurrentHidden(self: *StreamingMachine, q: ?[]const f32, c: ?[]const f32) !void {
        if (q == null and c == null) return;
        if (q == null or c == null) return error.InvalidHiddenState;
        const qs = q.?;
        const cs = c.?;
        if (qs.len != cs.len) return error.InvalidHiddenState;
        const new_q = try self.cloneF32(qs);
        const new_c = self.cloneF32(cs) catch |err| {
            self.freeF32(new_q);
            return err;
        };
        self.freeF32(self.current_hidden_q);
        self.freeF32(self.current_hidden_c);
        self.current_hidden_q = new_q;
        self.current_hidden_c = new_c;
    }

    fn saveResumeState(self: *StreamingMachine, li: usize) !void {
        const new_q = try self.cloneF32(self.current_hidden_q);
        const new_c = self.cloneF32(self.current_hidden_c) catch |err| {
            self.freeF32(new_q);
            return err;
        };
        if (self.saved_state) |st| {
            self.freeF32(st.hidden_q);
            self.freeF32(st.hidden_c);
        }
        self.saved_state = .{
            .fp = self.fingerprint,
            .last_layer_idx = li,
            .hidden_q = new_q,
            .hidden_c = new_c,
        };
    }

    fn recordFailurePhase(
        self: *StreamingMachine,
        err: anyerror,
        message: []const u8,
        failed_phase: Phase,
        li_override: ?usize,
        tag_override: []const u8,
    ) void {
        if (self.phase == .failed) return;
        const a = self.ga();
        var li = li_override;
        var tag = tag_override;
        if (failed_phase == .layer and li == null and self.schedule != null) {
            const sched = &self.schedule.?;
            if (self.cursor < sched.plans.len) {
                li = sched.plans[self.cursor].layer_idx;
                tag = sched.plans[self.cursor].tag;
            }
        }
        const msg_copy = a.dupe(u8, message) catch "streaming failure";
        const completed = self.completed_layers.items.len;
        const resumable = (failed_phase == .layer or failed_phase == .shard) and
            (self.saved_state != null or completed > 0 or self.layer_metas.items.len > 0 or self.resumed_any);
        self.phase = .failed;
        self.phase_log.append(a, .failed) catch {};
        self.pending = null;
        self.failure = .{
            .phase = failed_phase,
            .layer_idx = li,
            .tag = tag,
            .error_name = @errorName(err),
            .message = msg_copy,
            .completed_layers = completed,
            .resumable = resumable,
        };
        self.events.append(a, .{
            .kind = if (failed_phase == .layer) .layer_failed else .failed,
            .phase = .failed,
            .layer_idx = li,
            .tag = tag,
            .quantized_layers = self.totals.quantized_layers,
            .quant_bytes = self.totals.quant_bytes,
            .quant_weights = self.totals.quant_weights,
            .modeled_sum = self.totals.modeled_sum,
        }) catch {};
    }

    pub fn fail(self: *StreamingMachine, err: anyerror, message: []const u8) void {
        self.recordFailurePhase(err, message, self.phase, null, "");
    }

    pub fn start(self: *StreamingMachine, inputs: StreamingInputs) !void {
        if (self.phase != .start) return error.InvalidPhase;
        try self.phase_log.append(self.ga(), .start);
        self.startInner(inputs) catch |err| {
            if (self.phase != .failed) {
                self.recordFailurePhase(err, "streaming setup failed", .start, null, "");
            }
            return err;
        };
    }

    fn startInner(self: *StreamingMachine, inputs: StreamingInputs) !void {
        const a = self.ga();
        self.config = inputs.config;
        self.supplied_matchers = inputs.matchers;

        var check = ProductionCheck{};
        const resolved = try checkStreamingPolicy(self.config, &check);
        if (check.has()) return error.ProductionPolicyRejected;
        self.policy = resolved;

        self.resolved_matchers = try resolveMatchers(self.config, inputs.matchers);

        const inv = try scanInventoryV6(a, inputs.source_infos, .{
            .rot_in = self.config.rot_in,
            .profile = resolved.profile,
            .matchers = self.resolved_matchers.toInventory(),
        });
        self.inventory = inv;
        if (inv.dense.len == 0 and inv.fused.len == 0) return error.NoEligibleWeights;

        self.moe_layout = try resolveMoeLayout(self.config.moe_layout, inv.fused.len);
        self.schedule = try buildSchedule(a, inv);
        self.layer_bindings = try buildLayerBindings(a, inv);

        const wd = if (self.config.workdir) |w|
            w
        else if (self.config.dst.len != 0)
            try std.fs.path.join(a, &.{ self.config.dst, ".hi2v6_work" })
        else
            ".hi2v6_work";
        self.workdir = wd;
        self.enc_dir = try std.fs.path.join(a, &.{ wd, "encoded" });

        const fp = try computeFingerprint(a, self.config, resolved, self.moe_layout);
        self.fingerprint = fp;
        self.fp_slice = try a.dupe(u8, fp[0..]);

        self.input_layers = inputs.encoded_layers;
        if (inputs.initial_hidden_q.len != inputs.initial_hidden_c.len) return error.InvalidHiddenState;
        try self.setCurrentHidden(
            if (inputs.initial_hidden_q.len != 0) inputs.initial_hidden_q else null,
            if (inputs.initial_hidden_c.len != 0) inputs.initial_hidden_c else null,
        );

        if (inputs.resume_state) |rs| {
            if (!self.config.resume_enabled) {
                self.resume_ignored = .disabled;
            } else if (!resolved.calibrated) {
                self.resume_ignored = .not_calibrated;
            } else if (!rs.readable) {
                self.resume_ignored = .unreadable;
                try self.events.append(a, .{
                    .kind = .resume_state_ignored,
                    .phase = .start,
                    .layer_idx = rs.last_layer_idx,
                });
            } else if (!std.mem.eql(u8, rs.fp, self.fp_slice)) {
                self.resume_ignored = .fingerprint_mismatch;
                try self.events.append(a, .{
                    .kind = .resume_state_ignored,
                    .phase = .start,
                    .layer_idx = rs.last_layer_idx,
                });
            } else if (rs.hidden_q.len != rs.hidden_c.len) {
                self.resume_ignored = .unreadable;
                try self.events.append(a, .{
                    .kind = .resume_state_ignored,
                    .phase = .start,
                    .layer_idx = rs.last_layer_idx,
                });
            } else {
                const q = try self.cloneF32(rs.hidden_q);
                const c = self.cloneF32(rs.hidden_c) catch |err| {
                    self.freeF32(q);
                    return err;
                };
                self.loaded_state = .{
                    .fp = self.fingerprint,
                    .last_layer_idx = rs.last_layer_idx,
                    .hidden_q = q,
                    .hidden_c = c,
                };
                try self.events.append(a, .{
                    .kind = .resume_state_loaded,
                    .phase = .start,
                    .layer_idx = rs.last_layer_idx,
                });
            }
        } else if (!self.config.resume_enabled) {
            self.resume_ignored = .disabled;
        }

        self.phase = .layer;
        try self.phase_log.append(a, .layer);
        try self.events.append(a, .{
            .kind = .started,
            .phase = .layer,
        });
    }

    fn makeContext(self: *StreamingMachine, plan: LayerPlan) LayerContext {
        const is_last = if (self.lastCalLayer()) |last|
            if (plan.layer_idx) |li| li == last else false
        else
            false;
        return .{
            .layer_idx = plan.layer_idx,
            .tag = plan.tag,
            .dense = plan.dense,
            .fused = plan.fused,
            .calibrated = self.policy.?.calibrated,
            .is_last_cal_layer = is_last,
        };
    }

    fn lastCalLayer(self: *StreamingMachine) ?usize {
        if (self.schedule) |sched| return sched.last_cal_layer;
        return null;
    }

    fn findEncodedPayload(self: *StreamingMachine, li: ?usize) ?EncodedLayerPayload {
        for (self.input_layers) |p| {
            if (optIndexEql(p.layer_idx, li)) return p;
        }
        return null;
    }

    fn putOverride(self: *StreamingMachine, base: []const u8, rot_in: u32, rot_out: u32) !void {
        for (self.layer_overrides.items) |*ov| {
            if (std.mem.eql(u8, ov.base, base)) {
                ov.rot_in = rot_in;
                ov.rot_out = rot_out;
                return;
            }
        }
        const copy = try self.ga().dupe(u8, base);
        try self.layer_overrides.append(self.ga(), .{ .base = copy, .rot_in = rot_in, .rot_out = rot_out });
    }

    fn putNormOverride(self: *StreamingMachine, t: TensorData) !void {
        for (self.norm_overrides.items) |*existing| {
            if (std.mem.eql(u8, existing.name, t.name)) {
                existing.* = t;
                return;
            }
        }
        try self.norm_overrides.append(self.ga(), t);
    }

    fn putLayerMeta(self: *StreamingMachine, meta: LayerMeta) !void {
        for (self.layer_metas.items) |*existing| {
            if (std.mem.eql(u8, existing.tag, meta.tag)) {
                existing.* = meta;
                return;
            }
        }
        try self.layer_metas.append(self.ga(), meta);
    }

    fn recordQadLog(self: *StreamingMachine, tag: []const u8, log: QadLog, add_elapsed: bool) !void {
        if (log.accepted) self.qad_improved_layers += 1 else self.qad_kept_layers += 1;
        if (add_elapsed) self.qad_elapsed_sec += log.elapsed_sec;
        for (self.qad_logs.items) |*existing| {
            if (std.mem.eql(u8, existing.tag, tag)) {
                existing.log = log;
                return;
            }
        }
        try self.qad_logs.append(self.ga(), .{ .tag = tag, .log = log });
    }

    fn tryApplyResumedLayer(
        self: *StreamingMachine,
        plan: LayerPlan,
        payload: EncodedLayerPayload,
    ) !?ResumeDecision {
        const a = self.ga();
        const policy = self.policy.?;
        const req = ResumedLayerRequest{
            .layer_idx = plan.layer_idx,
            .enc_dir = self.enc_dir,
            .fmt_ver = policy.format_version_text,
            .fp = self.fp_slice,
            .dense_list = plan.dense,
            .fused_list = plan.fused,
            .layers_prefix = self.config.layers_prefix,
            .rot_in = self.config.rot_in,
            .rot_out = self.config.rot_out,
            .outer_svh = self.config.outer_svh,
            .eff_blk_k = policy.blk_k,
            .moe_layout = self.moe_layout,
            .calibrated = policy.calibrated,
        };
        const resumed_opt = try loadResumedLayerTensorsAllocated(a, req, payload);
        const resumed = resumed_opt orelse return null;

        self.totals.merge(resumed.totals);
        for (resumed.layer_overrides) |ov| try self.putOverride(ov.base, ov.rot_in, ov.rot_out);
        for (payload.norm_overrides) |t| try self.putNormOverride(t);

        var effective_log: ?QadLog = resumed.qad_log;
        if (effective_log) |log| {
            try self.recordQadLog(plan.tag, log, false);
        } else if (policy.calibrated and self.config.qad and self.config.qad_steps > 0 and plan.layer_idx != null) {
            const synthetic = QadLog{
                .accepted = payload.norm_overrides.len > 0,
                .resumed = true,
            };
            effective_log = synthetic;
            try self.recordQadLog(plan.tag, synthetic, false);
        }

        const file_name = try std.fmt.allocPrint(a, "{s}.safetensors", .{plan.tag});
        try self.putLayerMeta(.{
            .tag = plan.tag,
            .fp = self.fp_slice,
            .dir = self.enc_dir,
            .file = file_name,
            .quantized_layers = resumed.totals.quantized_layers,
            .quant_bytes = resumed.totals.quant_bytes,
            .quant_weights = resumed.totals.quant_weights,
            .modeled_sum = resumed.totals.modeled_sum,
            .encoded_fields = payload.fields,
            .norm_overrides = payload.norm_overrides,
            .qad_log = effective_log,
        });
        self.resumed_any = true;

        if (plan.layer_idx == null or !policy.calibrated) {
            try self.events.append(a, .{
                .kind = .layer_resumed,
                .phase = .layer,
                .layer_idx = plan.layer_idx,
                .tag = plan.tag,
                .quantized_layers = resumed.totals.quantized_layers,
                .quant_bytes = resumed.totals.quant_bytes,
                .quant_weights = resumed.totals.quant_weights,
                .modeled_sum = resumed.totals.modeled_sum,
                .resumed = true,
            });
            return .auto_skip;
        }

        if (self.loaded_state) |st| {
            const li = plan.layer_idx.?;
            if (li <= st.last_layer_idx) {
                if (li == st.last_layer_idx) {
                    try self.setCurrentHidden(st.hidden_q, st.hidden_c);
                }
                try self.events.append(a, .{
                    .kind = .layer_skipped,
                    .phase = .layer,
                    .layer_idx = plan.layer_idx,
                    .tag = plan.tag,
                    .quantized_layers = resumed.totals.quantized_layers,
                    .quant_bytes = resumed.totals.quant_bytes,
                    .quant_weights = resumed.totals.quant_weights,
                    .modeled_sum = resumed.totals.modeled_sum,
                    .resumed = true,
                });
                return .auto_skip;
            }
        }
        try self.events.append(a, .{
            .kind = .layer_replay,
            .phase = .layer,
            .layer_idx = plan.layer_idx,
            .tag = plan.tag,
            .quantized_layers = resumed.totals.quantized_layers,
            .quant_bytes = resumed.totals.quant_bytes,
            .quant_weights = resumed.totals.quant_weights,
            .modeled_sum = resumed.totals.modeled_sum,
            .resumed = true,
        });
        return .replay;
    }

    fn advanceCursor(self: *StreamingMachine) void {
        self.cursor += 1;
        self.pending = null;
    }

    pub fn nextStep(self: *StreamingMachine) !Step {
        if (self.phase == .failed) return error.PhaseFailed;
        if (self.phase != .layer) return error.InvalidPhase;
        if (self.pending != null) return error.StepInProgress;
        return self.nextStepInner() catch |err| {
            self.fail(err, "layer step failed");
            return err;
        };
    }

    fn nextStepInner(self: *StreamingMachine) !Step {
        const a = self.ga();
        const sched = &self.schedule.?;
        while (self.cursor < sched.plans.len) {
            const plan = sched.plans[self.cursor];
            const ctx = self.makeContext(plan);

            if (self.config.resume_enabled) {
                if (self.findEncodedPayload(plan.layer_idx)) |payload| {
                    if (try self.tryApplyResumedLayer(plan, payload)) |decision| {
                        switch (decision) {
                            .auto_skip => {
                                self.advanceCursor();
                                continue;
                            },
                            .replay => {
                                self.pending = .replay;
                                return .{ .replay = ctx };
                            },
                        }
                    }
                }
            }

            if (plan.layer_idx == null or !self.policy.?.calibrated) {
                self.pending = .datafree;
                try self.events.append(a, .{
                    .kind = .layer_started,
                    .phase = .layer,
                    .layer_idx = plan.layer_idx,
                    .tag = plan.tag,
                    .quantized_layers = self.totals.quantized_layers,
                    .quant_bytes = self.totals.quant_bytes,
                    .quant_weights = self.totals.quant_weights,
                    .modeled_sum = self.totals.modeled_sum,
                });
                return .{ .datafree = ctx };
            }

            self.pending = .encode;
            try self.events.append(a, .{
                .kind = .layer_started,
                .phase = .layer,
                .layer_idx = plan.layer_idx,
                .tag = plan.tag,
                .quantized_layers = self.totals.quantized_layers,
                .quant_bytes = self.totals.quant_bytes,
                .quant_weights = self.totals.quant_weights,
                .modeled_sum = self.totals.modeled_sum,
            });
            return .{ .encode = ctx };
        }

        self.phase = .shard;
        try self.phase_log.append(a, .shard);
        try self.events.append(a, .{
            .kind = .shards_ready,
            .phase = .shard,
            .quantized_layers = self.totals.quantized_layers,
            .quant_bytes = self.totals.quant_bytes,
            .quant_weights = self.totals.quant_weights,
            .modeled_sum = self.totals.modeled_sum,
        });
        return .{ .shard_ready = {} };
    }

    pub fn completeLayer(self: *StreamingMachine, outcome: LayerOutcome) !void {
        if (self.phase == .failed) return error.PhaseFailed;
        if (self.phase != .layer) return error.InvalidPhase;
        const pending = self.pending orelse return error.NoLayerInProgress;
        if (pending == .replay) return error.WrongStep;
        self.completeLayerInner(outcome) catch |err| {
            self.fail(err, "layer completion failed");
            return err;
        };
    }

    fn completeLayerInner(self: *StreamingMachine, outcome: LayerOutcome) !void {
        const a = self.ga();
        const sched = &self.schedule.?;
        if (self.cursor >= sched.plans.len) return error.InvalidPhase;
        const plan = sched.plans[self.cursor];

        var layer_totals = QuantTotals{};
        for (outcome.tensors) |pt| try layer_totals.addTensor(pt.tensor);

        for (outcome.tensors) |pt| {
            const rot = try resolveRoleRot(pt.full_key, self.config.rot_in, self.config.rot_out);
            if (rot.rot_in != self.config.rot_in or rot.rot_out != 1) {
                try self.putOverride(stripWeight(pt.full_key), rot.rot_in, rot.rot_out);
            }
            if (self.moe_layout == .stacked) {
                if (expertParts(pt.full_key)) |ep| {
                    const grp = groupForProjection(ep.proj);
                    layer_totals.groups_used[@intFromEnum(grp)] = true;
                    if (self.config.rot_out > 1 and (grp == .down or grp == .w2)) {
                        const base = try std.fmt.allocPrint(a, "{s}.{s}", .{ ep.pre, grp.name() });
                        try self.putOverride(base, self.config.rot_in, self.config.rot_out);
                    }
                }
            }
        }

        self.totals.merge(layer_totals);
        for (outcome.norm_overrides) |t| try self.putNormOverride(t);
        const layer_qad_log: ?QadLog = if (self.policy.?.calibrated and plan.layer_idx != null)
            outcome.qad_log
        else
            null;
        if (layer_qad_log) |log| try self.recordQadLog(plan.tag, log, true);

        const file_name = try std.fmt.allocPrint(a, "{s}.safetensors", .{plan.tag});
        try self.putLayerMeta(.{
            .tag = plan.tag,
            .fp = self.fp_slice,
            .dir = self.enc_dir,
            .file = file_name,
            .quantized_layers = layer_totals.quantized_layers,
            .quant_bytes = layer_totals.quant_bytes,
            .quant_weights = layer_totals.quant_weights,
            .modeled_sum = layer_totals.modeled_sum,
            .encoded_fields = outcome.encoded_fields,
            .norm_overrides = outcome.norm_overrides,
            .qad_log = layer_qad_log,
        });
        try self.completed_layers.append(a, .{
            .layer_idx = plan.layer_idx,
            .hi2_version = self.policy.?.format_version_text,
            .fp = self.fp_slice,
            .fields = outcome.encoded_fields,
            .tensors = outcome.tensors,
            .norm_overrides = outcome.norm_overrides,
            .qad_log = layer_qad_log,
        });

        if (self.policy.?.calibrated and plan.layer_idx != null) {
            if (outcome.hidden_q != null or outcome.hidden_c != null) {
                try self.setCurrentHidden(outcome.hidden_q, outcome.hidden_c);
            }
            try self.saveResumeState(plan.layer_idx.?);
        }

        try self.events.append(a, .{
            .kind = .layer_completed,
            .phase = .layer,
            .layer_idx = plan.layer_idx,
            .tag = plan.tag,
            .quantized_layers = layer_totals.quantized_layers,
            .quant_bytes = layer_totals.quant_bytes,
            .quant_weights = layer_totals.quant_weights,
            .modeled_sum = layer_totals.modeled_sum,
            .resumed = false,
            .accepted = if (layer_qad_log) |log| log.accepted else false,
        });
        self.advanceCursor();
    }

    pub fn completeReplay(
        self: *StreamingMachine,
        hidden_q: ?[]const f32,
        hidden_c: ?[]const f32,
    ) !void {
        if (self.phase == .failed) return error.PhaseFailed;
        if (self.phase != .layer) return error.InvalidPhase;
        const pending = self.pending orelse return error.NoLayerInProgress;
        if (pending != .replay) return error.WrongStep;
        self.completeReplayInner(hidden_q, hidden_c) catch |err| {
            self.fail(err, "layer replay failed");
            return err;
        };
    }

    fn completeReplayInner(
        self: *StreamingMachine,
        hidden_q: ?[]const f32,
        hidden_c: ?[]const f32,
    ) !void {
        const a = self.ga();
        const sched = &self.schedule.?;
        const plan = sched.plans[self.cursor];
        const li = plan.layer_idx orelse return error.InvalidPhase;
        const is_last = if (self.lastCalLayer()) |last| li == last else false;
        if (!is_last) {
            if (hidden_q == null or hidden_c == null) return error.InvalidHiddenState;
            try self.setCurrentHidden(hidden_q, hidden_c);
        } else {
            if ((hidden_q == null) != (hidden_c == null)) return error.InvalidHiddenState;
        }
        try self.saveResumeState(li);
        try self.events.append(a, .{
            .kind = .layer_replayed,
            .phase = .layer,
            .layer_idx = plan.layer_idx,
            .tag = plan.tag,
            .resumed = true,
        });
        self.advanceCursor();
    }

    pub fn exportShards(
        self: *StreamingMachine,
        inputs: ShardExportInputs,
    ) !*const ShardExportPlan {
        if (self.phase == .failed) return error.PhaseFailed;
        if (self.phase != .shard) return error.InvalidPhase;
        if (self.pending != null) return error.StepInProgress;
        return self.exportShardsInner(inputs) catch |err| {
            self.fail(err, "checkpoint shard export failed");
            return err;
        };
    }

    fn exportShardsInner(
        self: *StreamingMachine,
        inputs: ShardExportInputs,
    ) !*const ShardExportPlan {
        const a = self.ga();
        const policy = self.policy.?;

        var opts = inputs.options;
        opts.format_version = policy.format_version_text;
        opts.max_shard_bytes = std.math.mul(
            usize,
            std.math.cast(usize, self.config.max_shard_mb) orelse return error.InvalidShardBytes,
            1024 * 1024,
        ) catch return error.InvalidShardBytes;
        opts.dense_dtype = try DenseDtype.parse(self.config.dense_dtype);
        opts.hardlink_untouched = self.config.hardlink_untouched;
        opts.row_table_quant = try RowTableMode.parse(self.config.row_table_quant);
        opts.row_table_matcher = self.resolved_matchers.row_table_include;
        opts.row_table_bits = self.config.row_table_bits;

        var combined_norms: std.ArrayList(TensorData) = .empty;
        for (self.norm_overrides.items) |t| try combined_norms.append(a, t);
        for (inputs.norm_overrides) |t| try combined_norms.append(a, t);

        const config_payload = inputs.config_payload orelse try buildQuantizationConfigJson(
            a,
            policy,
            self.config,
            self.totals,
            self.moe_layout,
            self.layer_overrides.items,
        );

        var plan: ShardExportPlan = undefined;
        try exportShardedCheckpointInto(a, .{
            .source_shards = inputs.source_shards,
            .layer_bindings = self.layer_bindings,
            .layer_metas = self.layer_metas.items,
            .options = opts,
            .config_payload = config_payload,
            .norm_overrides = combined_norms.items,
            .auxiliary = inputs.auxiliary,
            .workdir = self.workdir,
        }, &plan);
        self.shard_export = plan;

        self.phase = .finish;
        try self.phase_log.append(a, .finish);
        for (plan.shards, 0..) |sh, i| {
            try self.events.append(a, .{
                .kind = .shard_emitted,
                .phase = .finish,
                .shard_index = i,
                .tag = sh.name,
                .quantized_layers = self.totals.quantized_layers,
                .quant_bytes = self.totals.quant_bytes,
                .quant_weights = self.totals.quant_weights,
                .modeled_sum = self.totals.modeled_sum,
            });
        }
        try self.events.append(a, .{
            .kind = .finished,
            .phase = .finish,
            .quantized_layers = self.totals.quantized_layers,
            .quant_bytes = self.totals.quant_bytes,
            .quant_weights = self.totals.quant_weights,
            .modeled_sum = self.totals.modeled_sum,
        });
        return &self.shard_export.?;
    }

    pub fn summary(self: *StreamingMachine) !RunSummary {
        if (self.phase != .finish) return error.InvalidPhase;
        const plan = self.shard_export.?;
        const a = self.ga();
        const fractions = try codeFractions(a, self.totals);
        const reqs = try a.alloc([]const u8, fractions.len);
        for (fractions, 0..) |f, i| reqs[i] = f.code;
        const policy = self.policy.?;
        return .{
            .format_version = policy.format_version_text,
            .quantized_layers = self.totals.quantized_layers,
            .quant_bytes = self.totals.quant_bytes,
            .quant_weights = self.totals.quant_weights,
            .modeled_bpw = self.totals.modeledBpw(),
            .actual_quant_bpw = self.totals.actualQuantBpw(),
            .calibrated = policy.calibrated,
            .calib_tokens = policy.calib_tokens,
            .qad_enabled = policy.qad_enabled,
            .qad_improved_layers = self.qad_improved_layers,
            .qad_kept_layers = self.qad_kept_layers,
            .qad_elapsed_sec = self.qad_elapsed_sec,
            .moe_layout = self.moe_layout,
            .total_shards = plan.total_shards,
            .non_quantized_tensors = plan.non_quantized_tensors,
            .total_tensor_bytes = plan.total_tensor_bytes,
            .dst_bytes = plan.dst_bytes,
            .src_safetensors_bytes = plan.src_safetensors_bytes,
            .requires = reqs,
            .fractions = fractions,
        };
    }

    pub fn phaseHistory(self: *StreamingMachine) []const Phase {
        return self.phase_log.items;
    }

    pub fn progressEvents(self: *StreamingMachine) []const ProgressEvent {
        return self.events.items;
    }

    pub fn layerMetas(self: *StreamingMachine) []const LayerMeta {
        return self.layer_metas.items;
    }

    pub fn completedLayerPayloads(self: *StreamingMachine) []const EncodedLayerPayload {
        return self.completed_layers.items;
    }

    pub fn qadLogs(self: *StreamingMachine) []const QadLayerLog {
        return self.qad_logs.items;
    }

    pub fn savedResumeState(self: *StreamingMachine) ?*const ResumeState {
        if (self.saved_state != null) return &self.saved_state.?;
        return null;
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const TestConfig = struct {
    fn production() StreamingConfig {
        return .{
            .src = "model-src",
            .dst = "model-out",
            .format_version = "6.2",
            .mode = "streaming",
            .profile = "quality",
            .target_bpw = 3.0,
            .rot_in = 128,
            .rot_out = 128,
            .outer_svh = true,
            .calibrated = true,
            .calib_tokens = 1_000_000,
            .calib_seqs = 256,
            .seq_len = 2048,
            .qad = true,
            .qad_steps = 64,
            .resume_enabled = true,
        };
    }
};

fn makeTensorView(
    allocator: std.mem.Allocator,
    rows: usize,
    cols: usize,
    cid: u8,
    blk_k: u32,
) !Hi2V6Tensor {
    if (rows == 0 or cols == 0 or rows % TILE_H_V6 != 0 or cols % TILE_W_V6 != 0) {
        return error.InvalidTensorShape;
    }
    const spec = try v6p.codecById(cid);
    const n_kt = cols / TILE_W_V6;
    const n_tiles = (rows / TILE_H_V6) * n_kt;
    const nw: usize = spec.n_words;
    const codes = try allocator.alloc(u32, n_tiles * nw);
    @memset(codes, 0);
    const offs = try allocator.alloc(i32, n_tiles + 1);
    for (offs, 0..) |*o, i| o.* = @intCast(i * nw);
    const ids = try allocator.alloc(u8, n_tiles);
    @memset(ids, cid);
    const scales = try allocator.alloc(f32, rows);
    @memset(scales, 1.0);
    var blk: ?[]u16 = null;
    if (blk_k != 0) {
        if (cols % blk_k != 0) return error.InvalidBlkScale;
        blk = try allocator.alloc(u16, rows * (cols / blk_k));
        const one: u16 = @bitCast(@as(f16, 1.0));
        @memset(blk.?, one);
    }
    return .{
        .shape = .{ rows, cols },
        .codes = codes,
        .tile_off = offs,
        .tile_code_id = ids,
        .row_scale = scales,
        .blk_scale = blk,
        .blk_k = blk_k,
    };
}

fn makeRawTensorBytes(
    allocator: std.mem.Allocator,
    name: []const u8,
    dtype: DType,
    shape: []const usize,
) !TensorData {
    const td = TensorData{
        .name = name,
        .dtype = dtype,
        .shape = shape,
        .bytes = &.{},
    };
    const n = try td.payloadBytes();
    const bytes = try allocator.alloc(u8, n);
    @memset(bytes, 0);
    return .{ .name = name, .dtype = dtype, .shape = shape, .bytes = bytes };
}

test "policy: v6.2 writer policy and production violations" {
    var check = ProductionCheck{};
    try std.testing.expectError(
        error.LegacyReadOnly,
        checkStreamingPolicy(.{ .format_version = "6.0" }, &check),
    );
    check = .{};
    try std.testing.expectError(
        error.LegacyReadOnly,
        checkStreamingPolicy(.{ .format_version = "6.1" }, &check),
    );
    check = .{};
    try std.testing.expectError(
        error.LegacyReadOnly,
        requireStreamingPolicy(.{ .format_version = "6.1" }),
    );

    var cfg = TestConfig.production();
    cfg.format_version = "6.3";
    const pol = try checkStreamingPolicy(cfg, &check);
    try std.testing.expect(!check.has());
    try std.testing.expectEqualStrings("6.2", pol.format_version_text);
    try std.testing.expectEqual(@as(u32, 128), pol.blk_k);
    try std.testing.expect(pol.calibrated);
    try std.testing.expect(pol.qad_enabled);
    try std.testing.expect(pol.production);

    // Low-bit v6.2 drops block scales unless requested.
    cfg = TestConfig.production();
    cfg.target_bpw = 2.5;
    const low = try checkStreamingPolicy(cfg, &check);
    try std.testing.expectEqual(@as(u32, 0), low.blk_k);
    cfg.blk_k = 256;
    const explicit = try checkStreamingPolicy(cfg, &check);
    try std.testing.expectEqual(@as(u32, 256), explicit.blk_k);
    cfg.blk_k = 64;
    try std.testing.expectError(error.InvalidBlkK, checkStreamingPolicy(cfg, &check));

    // Codebook aliases normalize to the v6.2 trellis codebook.
    cfg = TestConfig.production();
    cfg.codebook = "gauss_lm";
    const aliased = try checkStreamingPolicy(cfg, &check);
    try std.testing.expectEqualStrings("u24_trellis", aliased.codebook);

    // All production violations are reported together.
    cfg = StreamingConfig{
        .profile = "fast",
        .calibrated = false,
        .calib_tokens = 0,
        .qad = false,
        .qad_steps = 0,
        .allow_short_calib = true,
        .target_bpw = 3.0,
    };
    const rejected = try checkStreamingPolicy(cfg, &check);
    try std.testing.expect(!rejected.qad_enabled);
    try std.testing.expectEqual(@as(usize, 5), check.len);
    try std.testing.expectError(error.ProductionPolicyRejected, requireStreamingPolicy(cfg));

    // Non-production bypass allows PTQ/no calibration; calibration floor still applies.
    cfg = StreamingConfig{
        .allow_nonproduction = true,
        .profile = "fast",
        .qad = false,
        .target_bpw = 3.0,
    };
    const nonprod = try checkStreamingPolicy(cfg, &check);
    try std.testing.expect(!check.has());
    try std.testing.expect(!nonprod.production);

    cfg = TestConfig.production();
    cfg.calib_tokens = MIN_QAD_CALIB_TOKENS_DENSE - 1;
    try std.testing.expectError(error.CalibrationBudgetTooSmall, checkStreamingPolicy(cfg, &check));
    cfg.allow_nonproduction = true;
    cfg.allow_short_calib = true;
    cfg.calib_tokens = 32;
    _ = try checkStreamingPolicy(cfg, &check);

    cfg = TestConfig.production();
    cfg.is_moe = true;
    cfg.calib_tokens = MIN_QAD_CALIB_TOKENS_MOE - 1;
    try std.testing.expectError(error.CalibrationBudgetTooSmall, checkStreamingPolicy(cfg, &check));
    try std.testing.expectEqual(MIN_QAD_CALIB_TOKENS_MOE, minCalibTokens(true, true));
    try std.testing.expectEqual(MIN_CALIB_TOKENS_DENSE, minCalibTokens(false, false));

    cfg = TestConfig.production();
    cfg.target_bpw = 9.0;
    try std.testing.expectError(error.InvalidTargetBpw, checkStreamingPolicy(cfg, &check));
    cfg = TestConfig.production();
    cfg.rot_in = 64;
    try std.testing.expectError(error.InvalidRotIn, checkStreamingPolicy(cfg, &check));
    cfg = TestConfig.production();
    cfg.rot_out = 64;
    try std.testing.expectError(error.InvalidRotOut, checkStreamingPolicy(cfg, &check));
    cfg = TestConfig.production();
    cfg.profile = "turbo";
    try std.testing.expectError(error.InvalidProfile, checkStreamingPolicy(cfg, &check));
}

test "name routing: experts, fused tensors, rotation guardrails, eligibility and forced codes" {
    const ep = expertParts("model.layers.3.mlp.experts.12.down_proj.weight").?;
    try std.testing.expectEqualStrings("model.layers.3.mlp.experts", ep.pre);
    try std.testing.expectEqual(@as(usize, 12), ep.expert_idx);
    try std.testing.expectEqualStrings("down_proj", ep.proj);
    try std.testing.expect(expertParts("model.layers.0.mlp.gate_proj.weight") == null);
    try std.testing.expectEqual(@as(?usize, 3), layerIndexOfKey("model.layers.3.mlp.experts.12.down_proj.weight"));
    try std.testing.expectEqual(@as(?usize, 1), layerIndexOfKey("layers.1.mlp.up_proj.weight"));
    try std.testing.expectEqual(@as(?usize, null), layerIndexOfKey("model.embed_tokens.weight"));

    const fp = fusedExpertParts("model.layers.7.mlp.experts.gate_up_proj").?;
    try std.testing.expectEqualStrings("model.layers.7.mlp.experts", fp.pre);
    try std.testing.expect(fp.kind == .gate_up_proj);
    const fpd = fusedExpertParts("model.layers.7.mlp.experts.down_proj.weight").?;
    try std.testing.expect(fpd.kind == .down_proj);

    try std.testing.expect(isMoeW13Name("model.layers.0.mlp.experts.0.gate_proj.weight"));
    try std.testing.expect(isMoeW13Name("model.layers.0.mlp.experts.gate_up_proj"));
    try std.testing.expect(!isMoeW13Name("model.layers.0.mlp.experts.0.down_proj.weight"));
    try std.testing.expect(isRotOutAllowed("model.layers.0.mlp.down_proj.weight"));
    try std.testing.expect(isRotOutAllowed("model.layers.0.self_attn.o_proj.weight"));
    try std.testing.expect(!isRotOutAllowed("model.layers.0.self_attn.q_proj.weight"));
    try std.testing.expect(!isRotOutAllowed("model.layers.0.mlp.experts.0.gate_proj.weight"));

    const down_rot = try resolveRoleRot("model.layers.0.mlp.down_proj.weight", 128, 128);
    try std.testing.expectEqual(@as(u32, 128), down_rot.rot_out);
    const q_rot = try resolveRoleRot("model.layers.0.self_attn.q_proj.weight", 256, 128);
    try std.testing.expectEqual(@as(u32, 256), q_rot.rot_in);
    try std.testing.expectEqual(@as(u32, 1), q_rot.rot_out);
    const gate_rot = try resolveRoleRot("model.layers.0.mlp.experts.0.gate_proj.weight", 128, 128);
    try std.testing.expectEqual(@as(u32, 1), gate_rot.rot_out);

    var m = InventoryMatchers{};
    const good_shape = [_]usize{ 32, 128 };
    try std.testing.expect(isEligibleDenseV6("model.layers.0.self_attn.q_proj.weight", &good_shape, .f32, m, 128));
    try std.testing.expect(!isEligibleDenseV6("model.embed_tokens.weight", &good_shape, .f32, m, 128));
    try std.testing.expect(!isEligibleDenseV6("model.lm_head.weight", &good_shape, .f32, m, 128));
    try std.testing.expect(!isEligibleDenseV6("model.layers.0.mlp.gate.weight", &good_shape, .f32, m, 128));
    try std.testing.expect(!isEligibleDenseV6("model.layers.0.input_layernorm.weight", &good_shape, .f32, m, 128));
    try std.testing.expect(!isEligibleDenseV6("model.layers.0.mlp.down_proj.bias", &good_shape, .f32, m, 128));
    const bad_shape = [_]usize{ 15, 128 };
    try std.testing.expect(!isEligibleDenseV6("model.layers.0.mlp.down_proj.weight", &bad_shape, .f32, m, 128));
    const bad_k = [_]usize{ 32, 96 };
    try std.testing.expect(!isEligibleDenseV6("model.layers.0.mlp.down_proj.weight", &bad_k, .f32, m, 128));

    var inc: []const u8 = "q_proj";
    m.include = literalMatcher(&inc);
    try std.testing.expect(isEligibleDenseV6("model.layers.0.self_attn.q_proj.weight", &good_shape, .f32, m, 128));
    try std.testing.expect(!isEligibleDenseV6("model.layers.0.mlp.down_proj.weight", &good_shape, .f32, m, 128));

    m = .{};
    const fused_shape = [_]usize{ 2, 32, 128 };
    try std.testing.expect(isFusedExpertTensor("model.layers.0.mlp.experts.gate_up_proj", &fused_shape, .bf16, m));
    try std.testing.expect(isFusedExpertTensor("model.layers.0.mlp.experts.down_proj", &fused_shape, .f32, m));
    const odd_gu = [_]usize{ 2, 31, 128 };
    try std.testing.expect(!isFusedExpertTensor("model.layers.0.mlp.experts.gate_up_proj", &odd_gu, .bf16, m));
    const bad_fused_k = [_]usize{ 2, 32, 64 };
    try std.testing.expect(!isFusedExpertTensor("model.layers.0.mlp.experts.down_proj", &bad_fused_k, .bf16, m));
    var sample_inc: []const u8 = "model.layers.0.mlp.experts.0.gate_proj.weight";
    m.include = literalMatcher(&sample_inc);
    try std.testing.expect(isFusedExpertTensor("model.layers.0.mlp.experts.gate_up_proj", &fused_shape, .bf16, m));
    var sample_exc: []const u8 = "down_proj";
    m.include = null;
    m.exclude = literalMatcher(&sample_exc);
    try std.testing.expect(!isFusedExpertTensor("model.layers.0.mlp.experts.down_proj", &fused_shape, .bf16, m));
    try std.testing.expect(isFusedExpertTensor("model.layers.0.mlp.experts.gate_up_proj", &fused_shape, .bf16, m));

    var p8: []const u8 = "q_proj";
    var t6: []const u8 = "down_proj";
    var p6: []const u8 = "up_proj";
    m = .{ .plain8_include = literalMatcher(&p8), .tier6_include = literalMatcher(&t6), .plain6_include = literalMatcher(&p6) };
    try std.testing.expectEqualStrings("plain8", resolveForcedV6Code("model.layers.0.self_attn.q_proj.weight", "fast", m).?);
    try std.testing.expectEqualStrings("u24_p3sum_f4", resolveForcedV6Code("model.layers.0.mlp.down_proj.weight", "fast", m).?);
    try std.testing.expectEqualStrings("u24_p4sum_f4", resolveForcedV6Code("model.layers.0.mlp.down_proj.weight", "quality", m).?);
    try std.testing.expectEqualStrings("plain6", resolveForcedV6Code("model.layers.0.mlp.up_proj.weight", "quality", m).?);
    try std.testing.expect(resolveForcedV6Code("model.layers.0.self_attn.k_proj.weight", "quality", m) == null);

    // Default row-table include matcher.
    const rt = defaultRowTableIncludeMatcher();
    try std.testing.expect(rt.matches("model.embed_tokens.weight"));
    try std.testing.expect(rt.matches("embed_tokens.weight"));
    try std.testing.expect(rt.matches("model.ngram_embedding.shard_12.weight"));
    try std.testing.expect(rt.matches("model.engram_layer.multi_head_embedding.weight"));
    try std.testing.expect(rt.matches("model.engram_layer.multi_head_embedding.0.extra.weight"));
    try std.testing.expect(rt.matches("model.lookup_table.weight"));
    try std.testing.expect(!rt.matches("model.ngram_embedding.weight"));
    try std.testing.expect(!rt.matches("model.layers.0.self_attn.q_proj.weight"));
}

test "tensor streaming: slim expansion, byte accounting, row slicing and datafree routing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Slim per-strip codec ids cid 0 (12 words) and cid 8 (24 words).
    const spec0 = try v6p.codecById(0);
    const spec8 = try v6p.codecById(8);
    const n_kt = 2;
    const codes_len = n_kt * (spec0.n_words + spec8.n_words);
    const slim = try expandSlimLayoutV6(a, &.{ 0, 8 }, codes_len, 2);
    try std.testing.expectEqual(@as(usize, 2), slim.n_kt);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 8, 8 }, slim.tile_code_id);
    try std.testing.expectEqualSlices(i32, &.{ 0, 12, 24, 48, @intCast(codes_len) }, slim.tile_off);
    try std.testing.expectError(error.InvalidSlimLayout, expandSlimLayoutV6(a, &.{ 0, 8 }, codes_len + 1, 2));
    try std.testing.expectError(error.InvalidSlimLayout, expandSlimLayoutV6(a, &.{ 0, 8, 8 }, codes_len, 2));
    try std.testing.expectError(error.InvalidSlimCodec, expandSlimLayoutV6(a, &.{200}, 12, 1));

    var t = try makeTensorView(a, 32, 32, 8, 16);
    try t.validateBasic();
    try std.testing.expectEqual(@as(u64, 664), tensorNbytesV6(t));
    t.slim = true;
    try std.testing.expectEqual(@as(u64, 642), tensorNbytesV6(t));
    t.cb3_a = try a.alloc(i8, 8);
    t.cb3_b = try a.alloc(i8, 8);
    @memset(@constCast(t.cb3_a.?), 0);
    @memset(@constCast(t.cb3_b.?), 0);
    try std.testing.expectEqual(@as(u64, 658), tensorNbytesV6(t));
    t.slim = false;
    try std.testing.expectEqual(@as(u64, 680), tensorNbytesV6(t));

    var totals = QuantTotals{};
    try totals.addTensor(t);
    try std.testing.expectEqual(@as(u64, 1), totals.quantized_layers);
    try std.testing.expectEqual(@as(u64, 1024), totals.quant_weights);
    try std.testing.expectEqual(@as(u64, 680), totals.quant_bytes);
    try std.testing.expectApproxEqAbs(@as(f64, 680.0 * 8.0 / 1024.0), totals.modeledBpw(), 1e-12);
    try std.testing.expectEqual(@as(u64, 1024), totals.code_weights[8]);
    const fracs = try codeFractions(a, totals);
    try std.testing.expectEqual(@as(usize, 1), fracs.len);
    try std.testing.expectEqualStrings("u24_tri_k3", fracs[0].code);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), fracs[0].fraction, 1e-12);
    const reqs = try requiresNames(a, totals);
    try std.testing.expectEqual(@as(usize, 1), reqs.len);

    // Row slicing (16-row aligned, preserves columns/tile offsets).
    const big = try makeTensorView(a, 256, 32, 8, 16);
    var sliced = try sliceRowRange(std.testing.allocator, big, 16, 128);
    defer sliced.deinit();
    try std.testing.expectEqual(@as(usize, 112), sliced.tensor.shape[0]);
    try std.testing.expectEqual(@as(usize, 32), sliced.tensor.shape[1]);
    try std.testing.expectEqual(@as(usize, 14 * spec8.n_words), sliced.tensor.codes.len);
    try std.testing.expectEqual(@as(usize, 14 + 1), sliced.tensor.tile_off.len);
    try std.testing.expectEqual(@as(usize, 112), sliced.tensor.row_scale.len);
    try std.testing.expectEqual(@as(usize, 112 * 2), sliced.tensor.blk_scale.?.len);
    try std.testing.expectEqual(@as(u32, 0), sliced.tensor.row_off);
    var sl_totals = QuantTotals{};
    try sl_totals.addTensor(sliced.tensor);
    try std.testing.expectEqual(@as(u64, 112 * 32), sl_totals.quant_weights);
    try std.testing.expectError(error.InvalidRowSlice, sliceRowRange(std.testing.allocator, big, 1, 32));
    try std.testing.expectError(error.InvalidRowSlice, sliceRowRange(std.testing.allocator, big, 0, 512));

    var ro = big;
    ro.rot_out = 128;
    var sliced_ro = try sliceRowRange(std.testing.allocator, ro, 128, 256);
    defer sliced_ro.deinit();
    try std.testing.expectEqual(@as(u32, 128), sliced_ro.tensor.row_off);
    try std.testing.expectError(error.InvalidRowSlice, sliceRowRange(std.testing.allocator, ro, 16, 128));

    // Data-free routing in stacked MoE layout.
    var df_totals = QuantTotals{};
    const expert_t = try makeTensorView(a, 32, 128, 8, 128);
    const route = try recordDatafreeQtV6(
        "model.layers.0.mlp.experts.3.down_proj.weight",
        expert_t,
        .stacked,
        &df_totals,
    );
    switch (route) {
        .expert_stack => |es| {
            try std.testing.expectEqualStrings("model.layers.0.mlp.experts", es.pre);
            try std.testing.expectEqual(@as(usize, 3), es.expert_idx);
            try std.testing.expect(es.group == .down);
        },
        else => return error.UnexpectedRoute,
    }
    try std.testing.expect(df_totals.groups_used[@intFromEnum(ExpertGroup.down)]);
    const layer_route = try recordDatafreeQtV6(
        "model.layers.0.self_attn.q_proj.weight",
        expert_t,
        .stacked,
        &df_totals,
    );
    try std.testing.expectEqualStrings("model.layers.0.self_attn.q_proj", layer_route.layer_tensor);
}

test "inventory and schedule: empty, one-tensor and odd-shard models" {
    // Empty inventory and schedule.
    var inv_empty = try scanInventoryV6(std.testing.allocator, &.{}, .{});
    defer freeInventory(std.testing.allocator, &inv_empty);
    try std.testing.expectEqual(@as(usize, 0), inv_empty.dense.len);
    try std.testing.expectEqual(@as(usize, 0), inv_empty.fused.len);
    var sched_empty = try buildSchedule(std.testing.allocator, inv_empty);
    defer freeSchedule(std.testing.allocator, &sched_empty);
    try std.testing.expectEqual(@as(usize, 0), sched_empty.plans.len);
    try std.testing.expectEqual(@as(?usize, null), sched_empty.last_cal_layer);

    // One-tensor model.
    const one_shape = [_]usize{ 32, 128 };
    const one = [_]SourceTensorInfo{.{
        .ckpt_key = "model.layers.2.self_attn.q_proj.weight",
        .shard = "model-00002-of-00005.safetensors",
        .shape = &one_shape,
        .dtype = .f32,
    }};
    var inv_one = try scanInventoryV6(std.testing.allocator, &one, .{});
    defer freeInventory(std.testing.allocator, &inv_one);
    try std.testing.expectEqual(@as(usize, 1), inv_one.dense.len);
    try std.testing.expectEqual(@as(?usize, 2), inv_one.dense[0].layer_idx);
    var sched_one = try buildSchedule(std.testing.allocator, inv_one);
    defer freeSchedule(std.testing.allocator, &sched_one);
    try std.testing.expectEqual(@as(usize, 1), sched_one.plans.len);
    try std.testing.expectEqualStrings("layer_002", sched_one.plans[0].tag);
    try std.testing.expectEqual(@as(?usize, 2), sched_one.last_cal_layer);

    // Odd shard ordering, non-layer entry, fused entry, forced codes.
    const shape2 = [_]usize{ 32, 128 };
    const fused_shape = [_]usize{ 2, 32, 128 };
    const infos = [_]SourceTensorInfo{
        .{
            .ckpt_key = "model.layers.10.self_attn.q_proj.weight",
            .shard = "shard-2.safetensors",
            .shape = &shape2,
            .dtype = .f32,
        },
        .{
            .ckpt_key = "model.layers.0.mlp.experts.gate_up_proj",
            .shard = "shard-10.safetensors",
            .shape = &fused_shape,
            .dtype = .bf16,
        },
        .{
            .ckpt_key = "model.rotary_emb.weight",
            .shard = "shard-1.safetensors",
            .shape = &shape2,
            .dtype = .f32,
        },
        .{
            .ckpt_key = "model.layers.2.self_attn.q_proj.weight",
            .shard = "shard-2.safetensors",
            .shape = &shape2,
            .dtype = .f32,
        },
        .{
            .ckpt_key = "model.embed_tokens.weight",
            .shard = "shard-1.safetensors",
            .shape = &shape2,
            .dtype = .bf16,
        },
    };
    var p8: []const u8 = "q_proj";
    const matchers = InventoryMatchers{ .plain8_include = literalMatcher(&p8) };
    var inv_odd = try scanInventoryV6(std.testing.allocator, &infos, .{ .matchers = matchers });
    defer freeInventory(std.testing.allocator, &inv_odd);
    try std.testing.expectEqual(@as(usize, 3), inv_odd.dense.len);
    try std.testing.expectEqualStrings("shard-1.safetensors", inv_odd.dense[0].shard);
    try std.testing.expectEqualStrings("model.rotary_emb.weight", inv_odd.dense[0].ckpt_key);
    try std.testing.expectEqualStrings("shard-2.safetensors", inv_odd.dense[1].shard);
    try std.testing.expectEqualStrings("model.layers.10.self_attn.q_proj.weight", inv_odd.dense[1].ckpt_key);
    try std.testing.expectEqualStrings("shard-2.safetensors", inv_odd.dense[2].shard);
    try std.testing.expectEqualStrings("model.layers.2.self_attn.q_proj.weight", inv_odd.dense[2].ckpt_key);
    try std.testing.expectEqual(@as(usize, 1), inv_odd.fused.len);
    try std.testing.expectEqual(@as(usize, 2), inv_odd.forced_codes.len);
    try std.testing.expectEqualStrings("plain8", inv_odd.forced_codes[0].code);
    try std.testing.expectEqualStrings("model.layers.10.self_attn.q_proj.weight", inv_odd.forced_codes[0].lname);
    try std.testing.expectEqualStrings("model.layers.2.self_attn.q_proj.weight", inv_odd.forced_codes[1].lname);

    var sched_odd = try buildSchedule(std.testing.allocator, inv_odd);
    defer freeSchedule(std.testing.allocator, &sched_odd);
    try std.testing.expectEqual(@as(usize, 4), sched_odd.plans.len);
    try std.testing.expectEqual(@as(?usize, null), sched_odd.plans[0].layer_idx);
    try std.testing.expectEqualStrings("non_layer", sched_odd.plans[0].tag);
    try std.testing.expectEqualStrings("layer_000", sched_odd.plans[1].tag);
    try std.testing.expectEqual(@as(usize, 1), sched_odd.plans[1].fused.len);
    try std.testing.expectEqual(@as(usize, 0), sched_odd.plans[1].dense.len);
    try std.testing.expectEqualStrings("layer_002", sched_odd.plans[2].tag);
    try std.testing.expectEqualStrings("layer_010", sched_odd.plans[3].tag);
    try std.testing.expectEqual(@as(?usize, 10), sched_odd.last_cal_layer);
    // Verify binding order: dense then fused.
    const bindings_owned = try buildLayerBindings(std.testing.allocator, inv_odd);
    defer std.testing.allocator.free(bindings_owned);
    try std.testing.expectEqual(@as(usize, 4), bindings_owned.len);
    try std.testing.expectEqualStrings("model.rotary_emb.weight", bindings_owned[0].key);
    try std.testing.expectEqualStrings("model.layers.10.self_attn.q_proj.weight", bindings_owned[1].key);
}

const TestRtCtx = struct {
    calls: usize = 0,
    last_key: []const u8 = "",
    last_base: []const u8 = "",
    last_shape: [2]usize = .{ 0, 0 },
    last_nbits: u8 = 0,
};

fn testRowTableProviderFn(ctx: ?*anyopaque, req: RowTableRequest) anyerror!RowTableOutput {
    const self: *TestRtCtx = @ptrCast(@alignCast(ctx orelse return error.InvalidProvider));
    self.calls += 1;
    self.last_key = req.key;
    self.last_base = req.base;
    self.last_shape = .{ req.tensor.shape[0], req.tensor.shape[1] };
    self.last_nbits = req.nbits;
    const rows = req.tensor.shape[0];
    const cols = req.tensor.shape[1];
    const q_shape = try req.allocator.alloc(usize, 2);
    q_shape[0] = rows;
    q_shape[1] = cols;
    const q_bytes = try req.allocator.alloc(u8, rows * cols);
    @memset(q_bytes, 0);
    const s_shape = try req.allocator.alloc(usize, 1);
    s_shape[0] = rows;
    const s_bytes = try req.allocator.alloc(u8, rows * 2);
    @memset(s_bytes, 0);
    const fields = try req.allocator.alloc(TensorData, 2);
    fields[0] = .{
        .name = try std.fmt.allocPrint(req.allocator, "{s}.hi2v5_row_i8", .{req.base}),
        .dtype = .i8,
        .shape = q_shape,
        .bytes = q_bytes,
    };
    fields[1] = .{
        .name = try std.fmt.allocPrint(req.allocator, "{s}.hi2v5_row_scale", .{req.base}),
        .dtype = .f16,
        .shape = s_shape,
        .bytes = s_bytes,
    };
    const total_bytes: u64 = @intCast(rows * cols + rows * 2);
    const elems: f64 = @floatFromInt(rows * cols);
    return .{
        .fields = fields,
        .metrics = .{
            .key = req.key,
            .base = req.base,
            .mode = req.mode,
            .shape = .{ rows, cols },
            .nmse = 0.01,
            .max_row_nmse = 0.02,
            .min_cosine = 0.99,
            .bytes = total_bytes,
            .bpw = 8.0 * @as(f64, @floatFromInt(total_bytes)) / elems,
        },
    };
}

fn resumedLayerIsNull(
    backing_allocator: std.mem.Allocator,
    req: ResumedLayerRequest,
    payload: EncodedLayerPayload,
) !bool {
    var owned = try loadResumedLayerTensors(backing_allocator, req, payload);
    defer owned.deinit();
    return owned.layer == null;
}

test "resume loader: dense, role overrides, stacked experts and fused expansion" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const tv = try makeTensorView(a, 32, 128, 8, 128);
    const fp = "abcdef012345";
    const qkey = "model.layers.0.self_attn.q_proj.weight";
    const shape = [_]usize{ 32, 128 };

    const field_shape = [_]usize{1};
    const f1 = try makeRawTensorBytes(a, "model.layers.0.self_attn.q_proj.hi2v6_codes", .i32, &field_shape);
    const f2 = try makeRawTensorBytes(a, "model.layers.0.self_attn.q_proj.hi2v6_row_scale", .f32, &field_shape);
    const fields = [_]TensorData{ f1, f2 };
    const norm_t = try makeRawTensorBytes(a, "model.layers.0.self_attn.q_proj.norm_override", .f32, &shape);
    const normals = [_]TensorData{norm_t};
    const payload_tensors = [_]ParsedLayerTensor{.{ .full_key = qkey, .tensor = tv }};
    const qad = QadLog{ .accepted = true, .elapsed_sec = 0.25, .base_val_mse = 0.1, .post_val_mse = 0.05 };

    const entry = SourceEntry{
        .ckpt_key = qkey,
        .shard = "s.safetensors",
        .shape = &shape,
        .layer_idx = 0,
        .kind = .dense,
    };
    const req = ResumedLayerRequest{
        .layer_idx = 0,
        .enc_dir = "work/encoded",
        .fmt_ver = "6.2",
        .fp = fp,
        .dense_list = &.{entry},
        .fused_list = &.{},
        .layers_prefix = "model.layers",
        .rot_in = 128,
        .rot_out = 128,
        .outer_svh = true,
        .eff_blk_k = 128,
        .moe_layout = .per_expert,
        .calibrated = true,
    };
    const payload = EncodedLayerPayload{
        .layer_idx = 0,
        .hi2_version = "6.2",
        .fp = fp,
        .fields = &fields,
        .tensors = &payload_tensors,
        .norm_overrides = &normals,
        .qad_log = qad,
    };
    var owned = try loadResumedLayerTensors(std.testing.allocator, req, payload);
    defer owned.deinit();
    const layer = owned.layer.?;
    try std.testing.expectEqual(@as(u64, 1), layer.totals.quantized_layers);
    try std.testing.expectEqual(@as(u64, 32 * 128), layer.totals.quant_weights);
    try std.testing.expectEqual(tensorNbytesV6(tv), layer.totals.quant_bytes);
    try std.testing.expectEqual(@as(usize, 0), layer.layer_overrides.len);
    try std.testing.expectEqual(@as(usize, 1), layer.rot_map.len);
    try std.testing.expectEqual(@as(u32, 1), layer.rot_map[0].rot_out);
    try std.testing.expectEqual(@as(usize, 2), layer.encoded_fields.len);
    try std.testing.expectEqual(@as(usize, 1), layer.norm_overrides.len);
    try std.testing.expect(layer.qad_log.?.accepted);
    try std.testing.expect(!layer.groups_used[@intFromEnum(ExpertGroup.down)]);

    // Metadata/tensor/shape/block-scale mismatches return null.
    var bad = payload;
    bad.fp = "000000000000";
    try std.testing.expect(try resumedLayerIsNull(std.testing.allocator, req, bad));
    bad = payload;
    bad.hi2_version = "6.1";
    try std.testing.expect(try resumedLayerIsNull(std.testing.allocator, req, bad));
    try std.testing.expect(!try resumedLayerIsNull(std.testing.allocator, req, payload));

    bad = payload;
    bad.tensors = &.{};
    try std.testing.expect(try resumedLayerIsNull(std.testing.allocator, req, bad));
    try std.testing.expect(!try resumedLayerIsNull(std.testing.allocator, req, payload));

    const tv16 = try makeTensorView(a, 16, 128, 8, 128);
    const shape16_tensors = [_]ParsedLayerTensor{.{ .full_key = qkey, .tensor = tv16 }};
    bad = payload;
    bad.tensors = &shape16_tensors;
    try std.testing.expect(try resumedLayerIsNull(std.testing.allocator, req, bad));
    try std.testing.expect(!try resumedLayerIsNull(std.testing.allocator, req, payload));

    const tv_noblk = try makeTensorView(a, 32, 128, 8, 0);
    const noblk_tensors = [_]ParsedLayerTensor{.{ .full_key = qkey, .tensor = tv_noblk }};
    bad = payload;
    bad.tensors = &noblk_tensors;
    try std.testing.expect(try resumedLayerIsNull(std.testing.allocator, req, bad));
    var req_noblk = req;
    req_noblk.eff_blk_k = 0;
    try std.testing.expect(!try resumedLayerIsNull(std.testing.allocator, req_noblk, bad));

    // down_proj rot_out=128 produces an individual layer override.
    const down_key = "model.layers.0.mlp.down_proj.weight";
    const down_entry = SourceEntry{
        .ckpt_key = down_key,
        .shard = "s.safetensors",
        .shape = &shape,
        .layer_idx = 0,
        .kind = .dense,
    };
    const down_tensors = [_]ParsedLayerTensor{.{ .full_key = down_key, .tensor = tv }};
    var down_req = req;
    down_req.dense_list = &.{down_entry};
    down_req.rot_out = 128;
    const down_payload = EncodedLayerPayload{
        .layer_idx = 0,
        .hi2_version = "6.2",
        .fp = fp,
        .fields = &fields,
        .tensors = &down_tensors,
    };
    var down_owned = try loadResumedLayerTensors(std.testing.allocator, down_req, down_payload);
    defer down_owned.deinit();
    const down_layer = down_owned.layer.?;
    try std.testing.expectEqual(@as(usize, 1), down_layer.layer_overrides.len);
    try std.testing.expectEqualStrings("model.layers.0.mlp.down_proj", down_layer.layer_overrides[0].base);
    try std.testing.expectEqual(@as(u32, 128), down_layer.layer_overrides[0].rot_out);
    try std.testing.expectEqual(@as(u32, 128), down_layer.rot_map[0].rot_out);

    // Stacked dense experts: group override plus individual overrides and group tracking.
    const e0_key = "model.layers.0.mlp.experts.0.down_proj.weight";
    const e1_key = "model.layers.0.mlp.experts.1.down_proj.weight";
    const expert_entries = [_]SourceEntry{
        .{ .ckpt_key = e0_key, .shard = "s", .shape = &shape, .layer_idx = 0, .kind = .dense },
        .{ .ckpt_key = e1_key, .shard = "s", .shape = &shape, .layer_idx = 0, .kind = .dense },
    };
    const expert_tensors = [_]ParsedLayerTensor{
        .{ .full_key = e0_key, .tensor = tv },
        .{ .full_key = e1_key, .tensor = tv },
    };
    var stack_req = req;
    stack_req.dense_list = &expert_entries;
    stack_req.moe_layout = .stacked;
    const stack_payload = EncodedLayerPayload{
        .layer_idx = 0,
        .hi2_version = "6.2",
        .fp = fp,
        .fields = &fields,
        .tensors = &expert_tensors,
    };
    var stack_owned = try loadResumedLayerTensors(std.testing.allocator, stack_req, stack_payload);
    defer stack_owned.deinit();
    const stack_layer = stack_owned.layer.?;
    try std.testing.expect(stack_layer.groups_used[@intFromEnum(ExpertGroup.down)]);
    try std.testing.expectEqual(@as(usize, 2), stack_layer.rot_map.len);
    try std.testing.expectEqual(@as(usize, 3), stack_layer.layer_overrides.len);
    var saw_group = false;
    var saw_e0 = false;
    var saw_e1 = false;
    for (stack_layer.layer_overrides) |ov| {
        if (std.mem.eql(u8, ov.base, "model.layers.0.mlp.experts.down")) {
            saw_group = true;
            try std.testing.expectEqual(@as(u32, 128), ov.rot_out);
        }
        if (std.mem.eql(u8, ov.base, "model.layers.0.mlp.experts.0.down_proj")) saw_e0 = true;
        if (std.mem.eql(u8, ov.base, "model.layers.0.mlp.experts.1.down_proj")) saw_e1 = true;
    }
    try std.testing.expect(saw_group and saw_e0 and saw_e1);

    // Fused gate_up_proj expansion into logical tensors in stacked mode.
    const fused_key = "model.layers.0.mlp.experts.gate_up_proj";
    const fused_shape = [_]usize{ 2, 32, 128 };
    const fused_entry = SourceEntry{
        .ckpt_key = fused_key,
        .shard = "s",
        .shape = &fused_shape,
        .layer_idx = 0,
        .kind = .fused,
    };
    const logical_names = [_][]const u8{
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.1.gate_proj.weight",
        "model.layers.0.mlp.experts.1.up_proj.weight",
    };
    var logical_tensors: [4]ParsedLayerTensor = undefined;
    for (logical_names, 0..) |name, i| logical_tensors[i] = .{ .full_key = name, .tensor = tv16 };
    var fused_req = req;
    fused_req.dense_list = &.{};
    fused_req.fused_list = &.{fused_entry};
    fused_req.moe_layout = .stacked;
    const fused_payload = EncodedLayerPayload{
        .layer_idx = 0,
        .hi2_version = "6.2",
        .fp = fp,
        .fields = &fields,
        .tensors = &logical_tensors,
    };
    var fused_owned = try loadResumedLayerTensors(std.testing.allocator, fused_req, fused_payload);
    defer fused_owned.deinit();
    const fused_layer = fused_owned.layer.?;
    try std.testing.expectEqual(@as(u64, 4), fused_layer.totals.quantized_layers);
    try std.testing.expect(fused_layer.groups_used[@intFromEnum(ExpertGroup.gate_up)]);
    try std.testing.expectEqual(@as(usize, 0), fused_layer.layer_overrides.len);
    try std.testing.expectEqual(@as(usize, 4), fused_layer.rot_map.len);

    // Fused down_proj expansion in per-expert mode: individual overrides, no group.
    const fused_down_key = "model.layers.0.mlp.experts.down_proj";
    const fused_down_entry = SourceEntry{
        .ckpt_key = fused_down_key,
        .shard = "s",
        .shape = &fused_shape,
        .layer_idx = 0,
        .kind = .fused,
    };
    const down_logical = [_][]const u8{
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "model.layers.0.mlp.experts.1.down_proj.weight",
    };
    var down_logical_tensors: [2]ParsedLayerTensor = undefined;
    for (down_logical, 0..) |name, i| down_logical_tensors[i] = .{ .full_key = name, .tensor = tv };
    var fused_down_req = req;
    fused_down_req.dense_list = &.{};
    fused_down_req.fused_list = &.{fused_down_entry};
    fused_down_req.moe_layout = .per_expert;
    const fused_down_payload = EncodedLayerPayload{
        .layer_idx = 0,
        .hi2_version = "6.2",
        .fp = fp,
        .fields = &fields,
        .tensors = &down_logical_tensors,
    };
    var fused_down_owned = try loadResumedLayerTensors(std.testing.allocator, fused_down_req, fused_down_payload);
    defer fused_down_owned.deinit();
    const fused_down = fused_down_owned.layer.?;
    try std.testing.expectEqual(@as(u64, 2), fused_down.totals.quantized_layers);
    try std.testing.expect(!fused_down.groups_used[@intFromEnum(ExpertGroup.down)]);
    try std.testing.expectEqual(@as(usize, 2), fused_down.layer_overrides.len);
}

test "shard exporter: empty, one-tensor and odd-shard passthrough" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Empty model: no shards, index is written (total_shards != 1), config written.
    {
        var owned = try exportShardedCheckpointV6(std.testing.allocator, .{ .source_shards = &.{} });
        defer owned.deinit();
        const plan = owned.plan;
        try std.testing.expectEqual(@as(usize, 0), plan.total_shards);
        try std.testing.expect(plan.index_written);
        try std.testing.expectEqual(@as(u64, 0), plan.index_total_size);
        try std.testing.expectEqual(@as(u64, 0), plan.total_tensor_bytes);
        try std.testing.expectEqual(@as(u64, 0), plan.dst_bytes);
        try std.testing.expect(plan.config_written);
        try std.testing.expectEqualStrings("{}", plan.config_payload);
        try std.testing.expectEqual(@as(usize, 0), plan.weight_map.len);
        try std.testing.expectEqual(@as(usize, 0), plan.shards.len);
        try std.testing.expectEqualStrings("6.2", plan.hi2_version);
    }

    // One-tensor model: passthrough shard becomes model.safetensors, no index.
    {
        const shape = [_]usize{ 16, 128 };
        const t = try makeRawTensorBytes(a, "model.layers.0.self_attn.q_proj.weight", .f32, &shape);
        const shard = SourceShard{
            .name = "shard-z.safetensors",
            .file_size = 9000,
            .hardlinkable = true,
            .tensors = &.{t},
        };
        var owned = try exportShardedCheckpointV6(std.testing.allocator, .{
            .source_shards = &.{shard},
        });
        defer owned.deinit();
        const plan = owned.plan;
        try std.testing.expectEqual(@as(usize, 1), plan.total_shards);
        try std.testing.expect(!plan.index_written);
        try std.testing.expectEqual(@as(u64, 8192), plan.total_tensor_bytes);
        try std.testing.expectEqual(@as(u64, 8192), plan.index_total_size);
        try std.testing.expectEqual(@as(u64, 9000), plan.dst_bytes);
        try std.testing.expectEqual(@as(u64, 9000), plan.src_safetensors_bytes);
        try std.testing.expectEqual(@as(u64, 1), plan.non_quantized_tensors);
        try std.testing.expectEqualStrings("model.safetensors", plan.shards[0].name);
        try std.testing.expect(plan.shards[0].passthrough);
        try std.testing.expect(plan.shards[0].hardlinked);
        try std.testing.expectEqual(@as(u64, 9000), plan.shards[0].file_size);
        try std.testing.expectEqual(@as(usize, 1), plan.weight_map.len);
        try std.testing.expectEqualStrings("model.layers.0.self_attn.q_proj.weight", plan.weight_map[0].key);
        try std.testing.expectEqualStrings("model.safetensors", plan.weight_map[0].shard);
    }

    // Odd source shard names are sorted, and multiple output shards write an index.
    {
        const shape = [_]usize{ 16, 128 };
        const t1 = try makeRawTensorBytes(a, "model.layers.0.self_attn.q_proj.weight", .f32, &shape);
        const t2 = try makeRawTensorBytes(a, "model.layers.1.self_attn.k_proj.weight", .f32, &shape);
        const t3 = try makeRawTensorBytes(a, "model.layers.2.self_attn.v_proj.weight", .f32, &shape);
        const shards = [_]SourceShard{
            .{ .name = "shard-10.safetensors", .file_size = 5000, .tensors = &.{t2} },
            .{ .name = "shard-2.safetensors", .file_size = 6000, .tensors = &.{t3} },
            .{ .name = "shard-1.safetensors", .file_size = 7000, .tensors = &.{t1} },
        };
        var owned = try exportShardedCheckpointV6(std.testing.allocator, .{
            .source_shards = &shards,
        });
        defer owned.deinit();
        const plan = owned.plan;
        try std.testing.expectEqual(@as(usize, 3), plan.total_shards);
        try std.testing.expect(plan.index_written);
        try std.testing.expectEqual(@as(u64, 3 * 8192), plan.total_tensor_bytes);
        try std.testing.expectEqual(@as(u64, 18000), plan.dst_bytes);
        try std.testing.expectEqual(@as(u64, 18000), plan.src_safetensors_bytes);
        try std.testing.expectEqual(@as(u64, 3), plan.non_quantized_tensors);
        try std.testing.expectEqualStrings("model-00001-of-00003.safetensors", plan.shards[0].name);
        try std.testing.expectEqualStrings("model-00002-of-00003.safetensors", plan.shards[1].name);
        try std.testing.expectEqualStrings("model-00003-of-00003.safetensors", plan.shards[2].name);
        try std.testing.expectEqualStrings("model.layers.0.self_attn.q_proj.weight", plan.shards[0].tensors[0].name);
        try std.testing.expectEqualStrings("model.layers.1.self_attn.k_proj.weight", plan.shards[1].tensors[0].name);
        try std.testing.expectEqualStrings("model.layers.2.self_attn.v_proj.weight", plan.shards[2].tensors[0].name);
        try std.testing.expectEqual(@as(usize, 3), plan.weight_map.len);
        try std.testing.expectEqualStrings("model-00001-of-00003.safetensors", plan.weight_map[0].shard);
        try std.testing.expectEqualStrings("model-00003-of-00003.safetensors", plan.weight_map[2].shard);
    }

    // Legacy write format is rejected.
    try std.testing.expectError(
        error.LegacyReadOnly,
        exportShardedCheckpointV6(std.testing.allocator, .{
            .source_shards = &.{},
            .options = .{ .format_version = "6.1" },
        }),
    );

    // Deterministic size estimate with alignment, independent of tensor order.
    const s1 = [_]usize{16};
    const s2 = [_]usize{ 4, 4 };
    const d1 = try makeRawTensorBytes(a, "b", .f32, &s1);
    const d2 = try makeRawTensorBytes(a, "a", .f32, &s2);
    const size_ab = try estimatedSafetensorsFileSize(a, &.{ d1, d2 }, "6.2");
    const size_ba = try estimatedSafetensorsFileSize(a, &.{ d2, d1 }, "6.2");
    try std.testing.expectEqual(size_ab, size_ba);
    try std.testing.expect(size_ab > 16 * 4 + 16 * 4);
}

test "shard exporter: replacements, row tables, cast, encoded attach, passthrough and aux" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const shape = [_]usize{ 16, 128 };
    const o_key = "model.layers.0.self_attn.o_proj.weight";
    const embed_key = "model.embed_tokens.weight";
    const cast_key = "model.layers.1.self_attn.q_proj.weight";
    const down_key = "model.layers.2.mlp.down_proj.weight";
    const pass_key = "model.layers.5.self_attn.k_proj.weight";

    const o_t = try makeRawTensorBytes(a, o_key, .f32, &shape);
    const embed_t = try makeRawTensorBytes(a, embed_key, .bf16, &shape);
    const cast_t = try makeRawTensorBytes(a, cast_key, .bf16, &shape);
    const down_t = try makeRawTensorBytes(a, down_key, .f32, &shape);
    const pass_t = try makeRawTensorBytes(a, pass_key, .f32, &shape);

    const shard_a = SourceShard{
        .name = "shard-A.safetensors",
        .hi2_version = "6.2",
        .file_size = 0,
        .hardlinkable = true,
        .tensors = &.{ o_t, embed_t, cast_t, down_t },
    };
    const shard_b = SourceShard{
        .name = "shard-B.safetensors",
        .hi2_version = "6.2",
        .file_size = 7777,
        .hardlinkable = true,
        .tensors = &.{pass_t},
    };

    const codes_shape = [_]usize{ 1, 4 };
    const scale_shape = [_]usize{16};
    const o_codes = try makeRawTensorBytes(a, "model.layers.0.self_attn.o_proj.hi2v6_codes", .i32, &codes_shape);
    const o_scale = try makeRawTensorBytes(a, "model.layers.0.self_attn.o_proj.hi2v6_row_scale", .f32, &scale_shape);
    const q_codes = try makeRawTensorBytes(a, "model.layers.0.self_attn.q_proj.hi2v6_codes", .i32, &codes_shape);
    const q_scale = try makeRawTensorBytes(a, "model.layers.0.self_attn.q_proj.hi2v6_row_scale", .f32, &scale_shape);
    const layer_fields = [_]TensorData{ q_scale, o_scale, q_codes, o_codes };
    const metas = [_]LayerMeta{.{
        .tag = "layer_000",
        .encoded_fields = &layer_fields,
    }};
    const bindings = [_]LayerBinding{.{ .key = o_key, .layer_idx = 0 }};
    const aux_entries = [_]AuxEntry{
        .{ .name = "config.json" },
        .{ .name = "model.safetensors.index.json" },
        .{ .name = "model-00001-of-00002.safetensors" },
        .{ .name = ".hidden" },
        .{ .name = "tokenizer.json" },
        .{ .name = "subdir", .is_dir = true },
    };
    var rt_ctx = TestRtCtx{};
    const inputs = ShardExportInputs{
        .source_shards = &.{ shard_b, shard_a }, // intentionally odd order
        .layer_bindings = &bindings,
        .layer_metas = &metas,
        .auxiliary = &aux_entries,
        .options = .{
            .max_shard_bytes = 3000,
            .dense_dtype = .float16,
            .hardlink_untouched = true,
            .row_table_quant = .int8row,
            .row_table_matcher = defaultRowTableIncludeMatcher(),
            .row_table_bits = 3,
            .row_table_provider = .{ .ctx = &rt_ctx, .quantizeFn = &testRowTableProviderFn },
        },
    };
    var owned = try exportShardedCheckpointV6(std.testing.allocator, inputs);
    defer owned.deinit();
    const plan = owned.plan;

    try std.testing.expectEqual(@as(usize, 1), rt_ctx.calls);
    try std.testing.expectEqualStrings(embed_key, rt_ctx.last_key);
    try std.testing.expectEqualStrings("model.embed_tokens", rt_ctx.last_base);
    try std.testing.expectEqual([2]usize{ 16, 128 }, rt_ctx.last_shape);
    try std.testing.expectEqual(@as(u8, 3), rt_ctx.last_nbits);

    try std.testing.expectEqual(@as(usize, 5), plan.total_shards);
    try std.testing.expect(plan.index_written);
    try std.testing.expectEqual(@as(u64, 22720), plan.total_tensor_bytes);
    try std.testing.expectEqual(@as(u64, 22720), plan.index_total_size);
    try std.testing.expectEqual(@as(u64, 3), plan.non_quantized_tensors);
    try std.testing.expectEqual(@as(usize, 1), plan.row_table_metrics.len);
    try std.testing.expectEqualStrings(embed_key, plan.row_table_metrics[0].key);
    try std.testing.expectEqualStrings("model.embed_tokens", plan.row_table_metrics[0].base);
    try std.testing.expect(plan.row_table_metrics[0].mode == .int8row);
    try std.testing.expectEqual(@as(u64, 2080), plan.row_table_metrics[0].bytes);
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), plan.row_table_metrics[0].nmse, 1e-12);
    try std.testing.expectEqual(@as(usize, 2), plan.aux_copied.len);
    try std.testing.expectEqualStrings("tokenizer.json", plan.aux_copied[0].name);
    try std.testing.expectEqualStrings("subdir", plan.aux_copied[1].name);
    try std.testing.expect(plan.dst_bytes > plan.total_tensor_bytes);
    try std.testing.expectEqual(@as(usize, 9), plan.weight_map.len);

    // Shard 0: row-table fields from embed_tokens.
    try std.testing.expectEqual(@as(usize, 2), plan.shards[0].tensors.len);
    try std.testing.expectEqualStrings("model.embed_tokens.hi2v5_row_i8", plan.shards[0].tensors[0].name);
    try std.testing.expectEqualStrings("model.embed_tokens.hi2v5_row_scale", plan.shards[0].tensors[1].name);
    try std.testing.expectEqual(@as(u64, 2080), plan.shards[0].total_bytes);
    try std.testing.expect(!plan.shards[0].passthrough);

    // Shard 1: dense BF16 -> F16 cast tensor.
    try std.testing.expectEqual(@as(usize, 1), plan.shards[1].tensors.len);
    try std.testing.expectEqualStrings(cast_key, plan.shards[1].tensors[0].name);
    try std.testing.expect(plan.shards[1].tensors[0].dtype == .f16);
    try std.testing.expectEqual(@as(usize, 4096), plan.shards[1].tensors[0].bytes.len);

    // Shard 2: F32 non-replaced tensor stays F32.
    try std.testing.expectEqualStrings(down_key, plan.shards[2].tensors[0].name);
    try std.testing.expect(plan.shards[2].tensors[0].dtype == .f32);

    // Shard 3: untouched passthrough shard (hardlinked copy).
    try std.testing.expect(plan.shards[3].passthrough);
    try std.testing.expect(plan.shards[3].hardlinked);
    try std.testing.expectEqual(@as(u64, 7777), plan.shards[3].file_size);
    try std.testing.expectEqualStrings(pass_key, plan.shards[3].tensors[0].name);

    // Shard 4: encoded layer fields grouped by base, sorted by full name.
    try std.testing.expectEqual(@as(usize, 4), plan.shards[4].tensors.len);
    try std.testing.expectEqualStrings("model.layers.0.self_attn.o_proj.hi2v6_codes", plan.shards[4].tensors[0].name);
    try std.testing.expectEqualStrings("model.layers.0.self_attn.o_proj.hi2v6_row_scale", plan.shards[4].tensors[1].name);
    try std.testing.expectEqualStrings("model.layers.0.self_attn.q_proj.hi2v6_codes", plan.shards[4].tensors[2].name);
    try std.testing.expectEqualStrings("model.layers.0.self_attn.q_proj.hi2v6_row_scale", plan.shards[4].tensors[3].name);
    try std.testing.expectEqual(@as(u64, 160), plan.shards[4].total_bytes);

    // Replaced source tensor is absent from the weight map.
    for (plan.weight_map) |e| {
        try std.testing.expect(!std.mem.eql(u8, e.key, o_key));
    }
    try std.testing.expectEqualStrings("model-00001-of-00005.safetensors", plan.shards[0].name);
    try std.testing.expectEqualStrings("model-00005-of-00005.safetensors", plan.shards[4].name);
    // Passthrough shard is pending index 3 -> shard 4 final name.
    try std.testing.expectEqualStrings(pass_key, plan.weight_map[4].key);
    try std.testing.expectEqualStrings("model-00004-of-00005.safetensors", plan.weight_map[4].shard);
}

test "shard exporter: norm overrides apply dense dtype cast" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const shape = [_]usize{ 16, 128 };
    const key = "model.layers.0.mlp.up_proj.weight";
    const src_t = try makeRawTensorBytes(a, key, .f32, &shape);
    const norm_t = try makeRawTensorBytes(a, key, .bf16, &shape);
    const shards = [_]SourceShard{.{ .name = "shard.safetensors", .tensors = &.{src_t} }};
    var owned = try exportShardedCheckpointV6(std.testing.allocator, .{
        .source_shards = &shards,
        .norm_overrides = &.{norm_t},
        .options = .{ .dense_dtype = .float16 },
    });
    defer owned.deinit();
    const plan = owned.plan;
    try std.testing.expectEqual(@as(usize, 1), plan.total_shards);
    try std.testing.expect(!plan.shards[0].passthrough);
    try std.testing.expectEqual(@as(usize, 1), plan.shards[0].tensors.len);
    try std.testing.expectEqualStrings(key, plan.shards[0].tensors[0].name);
    try std.testing.expect(plan.shards[0].tensors[0].dtype == .f16);
    try std.testing.expectEqual(@as(usize, 4096), plan.shards[0].tensors[0].bytes.len);
    try std.testing.expectEqual(@as(u64, 1), plan.non_quantized_tensors);
    try std.testing.expectEqual(@as(u64, 4096), plan.total_tensor_bytes);
}

test "streaming_common helpers: engram detection, scale keys and auxiliary selection" {
    const shape2 = [_]usize{ 16, 128 };
    const shape1 = [_]usize{128};
    try std.testing.expect(isEngramTable("model.layers.0.engram_layer.multi_head_embedding.weight"));
    try std.testing.expect(isEngramTable("model.lookup_table"));
    try std.testing.expect(isEngramTable("model.layers.0.engram_table"));
    try std.testing.expect(isEngramTable("model.engram_embeddings.0.weight"));
    try std.testing.expect(!isEngramTable("model.layers.0.self_attn.q_proj.weight"));
    try std.testing.expect(isEngramWeightTensor("model.layers.0.engram_layer.multi_head_embedding.weight", &shape2, .bf16));
    try std.testing.expect(isEngramWeightTensor("model.lookup_table", &shape2, .f32));
    try std.testing.expect(!isEngramWeightTensor("model.lookup_table", &shape1, .bf16));
    try std.testing.expect(!isEngramWeightTensor("model.lookup_table", &shape2, .i32));
    try std.testing.expect(!isEngramWeightTensor("model.layers.0.self_attn.q_proj.weight", &shape2, .bf16));

    var buf: [128]u8 = undefined;
    const sk = try engramScaleKey(&buf, "model.layers.0.engram_layer.multi_head_embedding.weight");
    try std.testing.expectEqualStrings(
        "model.layers.0.engram_layer.multi_head_embedding.weight_scale_inv",
        sk,
    );
    const sk2 = try engramScaleKey(&buf, "model.lookup_table");
    try std.testing.expectEqualStrings("model.lookup_table.weight_scale_inv", sk2);

    try std.testing.expect(shouldCopyAuxiliary("tokenizer.json"));
    try std.testing.expect(shouldCopyAuxiliary("subdir"));
    try std.testing.expect(!shouldCopyAuxiliary("config.json"));
    try std.testing.expect(!shouldCopyAuxiliary("model.safetensors.index.json"));
    try std.testing.expect(!shouldCopyAuxiliary("model-00001-of-00002.safetensors"));
    try std.testing.expect(!shouldCopyAuxiliary(".hidden"));
    const entries = [_]AuxEntry{
        .{ .name = "config.json" },
        .{ .name = "model.safetensors.index.json" },
        .{ .name = "model.safetensors" },
        .{ .name = ".gitattributes" },
        .{ .name = "tokenizer.json" },
        .{ .name = "assets", .is_dir = true },
    };
    const copied = try auxiliaryCopyPlan(std.testing.allocator, &entries);
    defer std.testing.allocator.free(copied);
    try std.testing.expectEqual(@as(usize, 2), copied.len);
    try std.testing.expectEqualStrings("tokenizer.json", copied[0].name);
    try std.testing.expectEqualStrings("assets", copied[1].name);
}

fn makeLayerFields(
    allocator: std.mem.Allocator,
    base: []const u8,
    rows: usize,
    codes_len: usize,
) ![2]TensorData {
    const codes_shape = try allocator.alloc(usize, 2);
    codes_shape[0] = 1;
    codes_shape[1] = codes_len;
    const scale_shape = try allocator.alloc(usize, 1);
    scale_shape[0] = rows;
    const codes_name = try std.fmt.allocPrint(allocator, "{s}.hi2v6_codes", .{base});
    const scale_name = try std.fmt.allocPrint(allocator, "{s}.hi2v6_row_scale", .{base});
    var out: [2]TensorData = undefined;
    out[0] = try makeRawTensorBytes(allocator, codes_name, .i32, codes_shape);
    out[1] = try makeRawTensorBytes(allocator, scale_name, .f32, scale_shape);
    return out;
}

fn hasEvent(m: *StreamingMachine, kind: EventKind) bool {
    for (m.progressEvents()) |e| {
        if (e.kind == kind) return true;
    }
    return false;
}

fn hasOverride(list: []const LayerOverride, base: []const u8, rot_out: u32) bool {
    for (list) |ov| {
        if (std.mem.eql(u8, ov.base, base)) return ov.rot_out == rot_out;
    }
    return false;
}

fn countPhase(m: *StreamingMachine, phase: Phase) usize {
    var n: usize = 0;
    for (m.phaseHistory()) |p| {
        if (p == phase) n += 1;
    }
    return n;
}

test "state machine: start -> layer -> shard -> finish on one-tensor model" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const shape = [_]usize{ 32, 128 };
    const infos = [_]SourceTensorInfo{.{
        .ckpt_key = "model.layers.0.self_attn.q_proj.weight",
        .shard = "shard-odd-1.safetensors",
        .shape = &shape,
        .dtype = .f32,
    }};
    var m = StreamingMachine.init(std.testing.allocator);
    defer m.deinit();
    try m.start(.{
        .config = TestConfig.production(),
        .source_infos = &infos,
    });
    try std.testing.expect(m.phase == .layer);
    try std.testing.expectEqual(@as(usize, 1), m.schedule.?.plans.len);
    try std.testing.expectEqual(@as(u32, 128), m.policy.?.blk_k);
    try std.testing.expectEqual(@as(usize, 12), m.fp_slice.len);
    try std.testing.expect(hasEvent(&m, .started));

    // Fingerprint is deterministic for the same config/policy/layout and changes with tuning.
    const fp_same = try computeFingerprint(a, TestConfig.production(), m.policy.?, .per_expert);
    try std.testing.expectEqualSlices(u8, &m.fingerprint, &fp_same);
    var changed_cfg = TestConfig.production();
    changed_cfg.target_bpw = 2.5;
    var check_changed = ProductionCheck{};
    const pol_changed = try checkStreamingPolicy(changed_cfg, &check_changed);
    const fp_changed = try computeFingerprint(a, changed_cfg, pol_changed, .per_expert);
    try std.testing.expect(!std.mem.eql(u8, &m.fingerprint, &fp_changed));

    const step1 = try m.nextStep();
    const ctx1 = switch (step1) {
        .encode => |c| c,
        else => return error.ExpectedEncode,
    };
    try std.testing.expectEqual(@as(?usize, 0), ctx1.layer_idx);
    try std.testing.expectEqualStrings("layer_000", ctx1.tag);
    try std.testing.expect(ctx1.is_last_cal_layer);
    try std.testing.expect(ctx1.calibrated);

    // Wrong completion for an encode step errors without failing the run.
    try std.testing.expectError(error.WrongStep, m.completeReplay(null, null));
    try std.testing.expect(m.phase == .layer);

    const tv = try makeTensorView(a, 32, 128, 8, 128);
    const tensors = [_]ParsedLayerTensor{.{ .full_key = "model.layers.0.self_attn.q_proj.weight", .tensor = tv }};
    const fields = try makeLayerFields(a, "model.layers.0.self_attn.q_proj", 32, tv.codes.len);
    const hq = [_]f32{ 1.0, 2.0 };
    const hc = [_]f32{ 3.0, 4.0 };
    const qlog = QadLog{ .accepted = true, .elapsed_sec = 0.5, .base_val_mse = 0.2, .post_val_mse = 0.1 };
    try m.completeLayer(.{
        .tensors = &tensors,
        .encoded_fields = &fields,
        .qad_log = qlog,
        .hidden_q = &hq,
        .hidden_c = &hc,
    });
    try std.testing.expectEqual(@as(u64, 1), m.totals.quantized_layers);
    try std.testing.expectEqual(@as(u64, 32 * 128), m.totals.quant_weights);
    try std.testing.expectEqual(@as(u64, 1), m.qad_improved_layers);
    try std.testing.expectEqual(@as(u64, 0), m.qad_kept_layers);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), m.qad_elapsed_sec, 1e-12);
    try std.testing.expectEqual(@as(usize, 1), m.layerMetas().len);
    try std.testing.expectEqualStrings("layer_000.safetensors", m.layerMetas()[0].file);
    try std.testing.expect(std.mem.endsWith(u8, m.layerMetas()[0].dir, "encoded"));
    try std.testing.expectEqual(@as(usize, 1), m.qadLogs().len);
    try std.testing.expect(m.qadLogs()[0].log.accepted);
    try std.testing.expectEqual(@as(usize, 1), m.completedLayerPayloads().len);
    const saved = m.savedResumeState().?;
    try std.testing.expectEqual(@as(usize, 0), saved.last_layer_idx);
    try std.testing.expectEqualSlices(f32, &hq, saved.hidden_q);
    try std.testing.expectEqualSlices(f32, &hc, saved.hidden_c);
    try std.testing.expect(hasEvent(&m, .layer_completed));

    const step2 = try m.nextStep();
    switch (step2) {
        .shard_ready => {},
        else => return error.ExpectedShardReady,
    }
    try std.testing.expect(m.phase == .shard);
    try std.testing.expectEqual(@as(usize, 3), m.phaseHistory().len);
    try std.testing.expect(m.phaseHistory()[0] == .start);
    try std.testing.expect(m.phaseHistory()[1] == .layer);
    try std.testing.expect(m.phaseHistory()[2] == .shard);
    try std.testing.expect(hasEvent(&m, .shards_ready));

    const src_t = try makeRawTensorBytes(a, "model.layers.0.self_attn.q_proj.weight", .f32, &shape);
    const source_shards = [_]SourceShard{.{
        .name = "shard-odd-1.safetensors",
        .tensors = &.{src_t},
    }};
    const plan = try m.exportShards(.{ .source_shards = &source_shards });
    try std.testing.expect(m.phase == .finish);
    try std.testing.expectEqual(@as(usize, 4), m.phaseHistory().len);
    try std.testing.expect(m.phaseHistory()[3] == .finish);
    try std.testing.expectEqual(@as(usize, 1), plan.total_shards);
    try std.testing.expect(!plan.index_written);
    try std.testing.expectEqualStrings("model.safetensors", plan.shards[0].name);
    try std.testing.expectEqual(@as(usize, 2), plan.weight_map.len);
    try std.testing.expectEqual(@as(u64, 0), plan.non_quantized_tensors);
    try std.testing.expect(std.mem.indexOf(u8, plan.config_payload, "\"quantization_config\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, plan.config_payload, "\"requires\":[\"u24_tri_k3\"]") != null);
    try std.testing.expect(std.mem.indexOf(u8, plan.config_payload, "\"tile_alloc\":\"error_v1\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, plan.config_payload, "\"blk_k\":128") != null);
    try std.testing.expect(std.mem.indexOf(u8, plan.config_payload, "\"rounding\":\"gptaq_a8\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, plan.config_payload, "\"moe_layout\":\"per-expert\"") != null);
    try std.testing.expect(hasEvent(&m, .shard_emitted));
    try std.testing.expect(hasEvent(&m, .finished));

    const summary = try m.summary();
    try std.testing.expectEqualStrings("6.2", summary.format_version);
    try std.testing.expectEqual(@as(u64, 1), summary.quantized_layers);
    try std.testing.expectEqual(@as(u64, 32 * 128), summary.quant_weights);
    try std.testing.expectEqual(@as(u64, 1), summary.qad_improved_layers);
    try std.testing.expect(summary.calibrated);
    try std.testing.expect(summary.moe_layout == .per_expert);
    try std.testing.expectEqual(@as(usize, 1), summary.total_shards);
    try std.testing.expectEqual(@as(usize, 1), summary.requires.len);
    try std.testing.expectEqualStrings("u24_tri_k3", summary.requires[0]);
    try std.testing.expectApproxEqAbs(expectedModeledBpw(tv), summary.modeled_bpw, 1e-12);

    try std.testing.expectError(error.InvalidPhase, m.nextStep());
    try std.testing.expectError(error.InvalidPhase, m.completeLayer(.{}));
    try std.testing.expectError(error.InvalidPhase, m.exportShards(.{ .source_shards = &source_shards }));
}

fn expectedModeledBpw(t: Hi2V6Tensor) f64 {
    return tensorBpwV6(t);
}

test "state machine: empty model and production rejection fail from start" {
    var m = StreamingMachine.init(std.testing.allocator);
    defer m.deinit();
    try std.testing.expectError(
        error.NoEligibleWeights,
        m.start(.{ .config = TestConfig.production(), .source_infos = &.{} }),
    );
    try std.testing.expect(m.phase == .failed);
    const failure = m.failure.?;
    try std.testing.expectEqualStrings("NoEligibleWeights", failure.error_name);
    try std.testing.expect(failure.phase == .start);
    try std.testing.expect(!failure.resumable);
    try std.testing.expectEqual(@as(usize, 0), failure.completed_layers);
    try std.testing.expectEqual(@as(usize, 2), m.phaseHistory().len);
    try std.testing.expect(m.phaseHistory()[0] == .start);
    try std.testing.expect(m.phaseHistory()[1] == .failed);
    try std.testing.expect(hasEvent(&m, .failed));
    try std.testing.expectError(error.PhaseFailed, m.nextStep());

    var m2 = StreamingMachine.init(std.testing.allocator);
    defer m2.deinit();
    var cfg = TestConfig.production();
    cfg.profile = "fast";
    const shape = [_]usize{ 32, 128 };
    const infos = [_]SourceTensorInfo{.{
        .ckpt_key = "model.layers.0.self_attn.q_proj.weight",
        .shard = "s",
        .shape = &shape,
        .dtype = .f32,
    }};
    try std.testing.expectError(
        error.ProductionPolicyRejected,
        m2.start(.{ .config = cfg, .source_infos = &infos }),
    );
    try std.testing.expect(m2.phase == .failed);
    try std.testing.expectEqualStrings("ProductionPolicyRejected", m2.failure.?.error_name);
    try std.testing.expect(!m2.failure.?.resumable);
}

test "state machine: failure after layer and resume skips cached layer, keeps synthetic QAD and finishes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const shape = [_]usize{ 32, 128 };
    const key0 = "model.layers.0.self_attn.q_proj.weight";
    const key1 = "model.layers.1.self_attn.q_proj.weight";
    const infos = [_]SourceTensorInfo{
        .{ .ckpt_key = key0, .shard = "shard.safetensors", .shape = &shape, .dtype = .f32 },
        .{ .ckpt_key = key1, .shard = "shard.safetensors", .shape = &shape, .dtype = .f32 },
    };

    const tv = try makeTensorView(a, 32, 128, 8, 128);
    const t0 = [_]ParsedLayerTensor{.{ .full_key = key0, .tensor = tv }};
    const t1 = [_]ParsedLayerTensor{.{ .full_key = key1, .tensor = tv }};
    const f0 = try makeLayerFields(a, "model.layers.0.self_attn.q_proj", 32, tv.codes.len);
    const f1 = try makeLayerFields(a, "model.layers.1.self_attn.q_proj", 32, tv.codes.len);
    const hq0 = [_]f32{ 1.0, 2.0 };
    const hc0 = [_]f32{ 3.0, 4.0 };
    const hq1 = [_]f32{ 9.0, 9.0 };
    const hc1 = [_]f32{ 8.0, 8.0 };

    var m1 = StreamingMachine.init(std.testing.allocator);
    defer m1.deinit();
    try m1.start(.{ .config = TestConfig.production(), .source_infos = &infos });
    const s0 = try m1.nextStep();
    switch (s0) {
        .encode => |c| try std.testing.expectEqual(@as(?usize, 0), c.layer_idx),
        else => return error.ExpectedEncode,
    }
    try m1.completeLayer(.{
        .tensors = &t0,
        .encoded_fields = &f0,
        .hidden_q = &hq0,
        .hidden_c = &hc0,
        .qad_log = null,
    });
    const saved1 = m1.savedResumeState().?;
    try std.testing.expectEqual(@as(usize, 0), saved1.last_layer_idx);

    const s1 = try m1.nextStep();
    switch (s1) {
        .encode => |c| {
            try std.testing.expectEqual(@as(?usize, 1), c.layer_idx);
            try std.testing.expect(c.is_last_cal_layer);
        },
        else => return error.ExpectedEncode,
    }
    m1.fail(error.SimulatedForwardOom, "oom on layer 1");
    try std.testing.expect(m1.phase == .failed);
    const fail1 = m1.failure.?;
    try std.testing.expectEqualStrings("SimulatedForwardOom", fail1.error_name);
    try std.testing.expectEqualStrings("oom on layer 1", fail1.message);
    try std.testing.expect(fail1.phase == .layer);
    try std.testing.expectEqual(@as(?usize, 1), fail1.layer_idx);
    try std.testing.expectEqualStrings("layer_001", fail1.tag);
    try std.testing.expectEqual(@as(usize, 1), fail1.completed_layers);
    try std.testing.expect(fail1.resumable);
    try std.testing.expect(hasEvent(&m1, .layer_failed));
    try std.testing.expectError(error.PhaseFailed, m1.nextStep());
    try std.testing.expectError(error.PhaseFailed, m1.completeLayer(.{}));

    // Resume: layer 0 artifact + saved state at layer 0 -> restore hidden and skip layer 0.
    var m2 = StreamingMachine.init(std.testing.allocator);
    defer m2.deinit();
    const completed1 = m1.completedLayerPayloads();
    try std.testing.expectEqual(@as(usize, 1), completed1.len);
    const norm_t = try makeRawTensorBytes(a, "model.layers.1.self_attn.q_proj.norm", .f32, &shape);
    const norms2 = [_]TensorData{norm_t};
    try m2.start(.{
        .config = TestConfig.production(),
        .source_infos = &infos,
        .encoded_layers = completed1,
        .resume_state = .{
            .readable = true,
            .fp = saved1.fp[0..],
            .last_layer_idx = saved1.last_layer_idx,
            .hidden_q = saved1.hidden_q,
            .hidden_c = saved1.hidden_c,
        },
    });
    try std.testing.expect(m2.resume_ignored == null);
    try std.testing.expect(m2.loaded_state != null);
    try std.testing.expect(hasEvent(&m2, .resume_state_loaded));

    const s2 = try m2.nextStep();
    switch (s2) {
        .encode => |c| {
            try std.testing.expectEqual(@as(?usize, 1), c.layer_idx);
            try std.testing.expectEqualStrings("layer_001", c.tag);
        },
        else => return error.ExpectedEncode,
    }
    try std.testing.expect(hasEvent(&m2, .layer_skipped));
    try std.testing.expectEqual(@as(u64, 1), m2.totals.quantized_layers);
    try std.testing.expectEqual(@as(u64, 1), m2.qad_kept_layers);
    try std.testing.expectEqual(@as(u64, 0), m2.qad_improved_layers);
    try std.testing.expectEqual(@as(usize, 1), m2.qadLogs().len);
    try std.testing.expect(m2.qadLogs()[0].log.resumed);
    try std.testing.expect(!m2.qadLogs()[0].log.accepted);
    try std.testing.expectEqual(@as(usize, 1), m2.layerMetas().len);
    try std.testing.expectEqualStrings("layer_000", m2.layerMetas()[0].tag);
    try std.testing.expectEqualSlices(f32, &hq0, m2.current_hidden_q);
    try std.testing.expectEqualSlices(f32, &hc0, m2.current_hidden_c);

    try m2.completeLayer(.{
        .tensors = &t1,
        .encoded_fields = &f1,
        .norm_overrides = &norms2,
        .hidden_q = &hq1,
        .hidden_c = &hc1,
        .qad_log = .{ .accepted = true, .elapsed_sec = 0.25 },
    });
    try std.testing.expectEqual(@as(u64, 2), m2.totals.quantized_layers);
    try std.testing.expectEqual(@as(u64, 1), m2.qad_improved_layers);
    try std.testing.expectEqual(@as(u64, 1), m2.qad_kept_layers);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), m2.qad_elapsed_sec, 1e-12);
    try std.testing.expectEqual(@as(usize, 2), m2.qadLogs().len);
    try std.testing.expectEqual(@as(usize, 2), m2.layerMetas().len);
    try std.testing.expectEqual(@as(usize, 1), m2.layerMetas()[1].norm_overrides.len);
    try std.testing.expectEqual(@as(usize, 1), m2.norm_overrides.items.len);
    const saved2 = m2.savedResumeState().?;
    try std.testing.expectEqual(@as(usize, 1), saved2.last_layer_idx);
    try std.testing.expectEqualSlices(f32, &hq1, saved2.hidden_q);
    try std.testing.expectEqualSlices(f32, &hc1, saved2.hidden_c);

    const s2_shards = try m2.nextStep();
    switch (s2_shards) {
        .shard_ready => {},
        else => return error.ExpectedShardReady,
    }
    const src0 = try makeRawTensorBytes(a, key0, .f32, &shape);
    const src1 = try makeRawTensorBytes(a, key1, .f32, &shape);
    const source_shards = [_]SourceShard{.{
        .name = "shard.safetensors",
        .tensors = &.{ src0, src1 },
    }};
    const plan = try m2.exportShards(.{ .source_shards = &source_shards });
    try std.testing.expectEqual(@as(usize, 1), plan.total_shards);
    try std.testing.expectEqual(@as(usize, 4), plan.weight_map.len);
    try std.testing.expectEqual(@as(u64, 0), plan.non_quantized_tensors);
    try std.testing.expectEqual(@as(usize, 4), plan.shards[0].tensors.len);
    try std.testing.expectEqual(@as(?usize, 1), m2.completedLayerPayloads()[0].layer_idx);
}

test "resume state: artifacts past saved layer replay, and ignore reasons" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const shape = [_]usize{ 32, 128 };
    const key0 = "model.layers.0.self_attn.q_proj.weight";
    const key1 = "model.layers.1.self_attn.q_proj.weight";
    const key2 = "model.layers.2.self_attn.q_proj.weight";
    const infos = [_]SourceTensorInfo{
        .{ .ckpt_key = key0, .shard = "shard.safetensors", .shape = &shape, .dtype = .f32 },
        .{ .ckpt_key = key1, .shard = "shard.safetensors", .shape = &shape, .dtype = .f32 },
        .{ .ckpt_key = key2, .shard = "shard.safetensors", .shape = &shape, .dtype = .f32 },
    };
    const cfg = TestConfig.production();
    var check = ProductionCheck{};
    const pol = try checkStreamingPolicy(cfg, &check);
    const fp_arr = try computeFingerprint(a, cfg, pol, .per_expert);
    const fp_str = try a.dupe(u8, fp_arr[0..]);
    const tv = try makeTensorView(a, 32, 128, 8, 128);

    const one_shape = [_]usize{1};
    const f0 = try makeRawTensorBytes(a, "model.layers.0.self_attn.q_proj.hi2v6_codes", .i32, &one_shape);
    const f1 = try makeRawTensorBytes(a, "model.layers.1.self_attn.q_proj.hi2v6_codes", .i32, &one_shape);
    const f2 = try makeRawTensorBytes(a, "model.layers.2.self_attn.q_proj.hi2v6_codes", .i32, &one_shape);
    const fields = [_]TensorData{ f0, f1, f2 };
    const tensors = [_]ParsedLayerTensor{
        .{ .full_key = key0, .tensor = tv },
        .{ .full_key = key1, .tensor = tv },
        .{ .full_key = key2, .tensor = tv },
    };
    const payloads = [_]EncodedLayerPayload{
        .{ .layer_idx = 0, .hi2_version = "6.2", .fp = fp_str, .fields = fields[0..1], .tensors = tensors[0..1], .qad_log = .{ .accepted = true, .elapsed_sec = 5.0 } },
        .{ .layer_idx = 1, .hi2_version = "6.2", .fp = fp_str, .fields = fields[1..2], .tensors = tensors[1..2] },
        .{ .layer_idx = 2, .hi2_version = "6.2", .fp = fp_str, .fields = fields[2..3], .tensors = tensors[2..3] },
    };
    const hq_state = [_]f32{5.0};
    const hc_state = [_]f32{6.0};
    const hq_replay = [_]f32{7.0};
    const hc_replay = [_]f32{8.0};

    var m = StreamingMachine.init(std.testing.allocator);
    defer m.deinit();
    try m.start(.{
        .config = cfg,
        .source_infos = &infos,
        .encoded_layers = &payloads,
        .resume_state = .{
            .readable = true,
            .fp = fp_str,
            .last_layer_idx = 0,
            .hidden_q = &hq_state,
            .hidden_c = &hc_state,
        },
    });

    const step1 = try m.nextStep();
    const ctx1 = switch (step1) {
        .replay => |c| c,
        else => return error.ExpectedReplay,
    };
    try std.testing.expectEqual(@as(?usize, 1), ctx1.layer_idx);
    try std.testing.expect(!ctx1.is_last_cal_layer);
    try std.testing.expectEqualSlices(f32, &hq_state, m.current_hidden_q);
    try std.testing.expectEqualSlices(f32, &hc_state, m.current_hidden_c);
    try std.testing.expectError(error.WrongStep, m.completeLayer(.{}));
    try m.completeReplay(&hq_replay, &hc_replay);
    try std.testing.expect(hasEvent(&m, .layer_skipped));
    try std.testing.expect(hasEvent(&m, .layer_replayed));
    try std.testing.expectEqual(@as(usize, 1), m.savedResumeState().?.last_layer_idx);
    try std.testing.expectEqualSlices(f32, &hq_replay, m.savedResumeState().?.hidden_q);

    const step2 = try m.nextStep();
    const ctx2 = switch (step2) {
        .replay => |c| c,
        else => return error.ExpectedReplay,
    };
    try std.testing.expectEqual(@as(?usize, 2), ctx2.layer_idx);
    try std.testing.expect(ctx2.is_last_cal_layer);
    try m.completeReplay(null, null);
    try std.testing.expectEqual(@as(usize, 2), m.savedResumeState().?.last_layer_idx);
    try std.testing.expectEqualSlices(f32, &hq_replay, m.savedResumeState().?.hidden_q);
    try std.testing.expectEqualSlices(f32, &hc_replay, m.savedResumeState().?.hidden_c);
    try std.testing.expectEqual(@as(u64, 3), m.totals.quantized_layers);
    try std.testing.expectEqual(@as(usize, 3), m.layerMetas().len);
    try std.testing.expectEqual(@as(usize, 2), m.qad_kept_layers);
    try std.testing.expectEqual(@as(u64, 1), m.qad_improved_layers);
    try std.testing.expectEqual(@as(f64, 0.0), m.qad_elapsed_sec);

    const ready = try m.nextStep();
    switch (ready) {
        .shard_ready => {},
        else => return error.ExpectedShardReady,
    }
    const s0 = try makeRawTensorBytes(a, key0, .f32, &shape);
    const s1 = try makeRawTensorBytes(a, key1, .f32, &shape);
    const s2 = try makeRawTensorBytes(a, key2, .f32, &shape);
    const source_shards = [_]SourceShard{.{ .name = "shard.safetensors", .tensors = &.{ s0, s1, s2 } }};
    const plan = try m.exportShards(.{ .source_shards = &source_shards });
    try std.testing.expectEqual(@as(usize, 1), plan.total_shards);
    try std.testing.expectEqual(@as(usize, 3), plan.weight_map.len);
    try std.testing.expectEqual(@as(usize, 3), plan.shards[0].tensors.len);

    // Ignore reasons: unreadable, fingerprint mismatch, resume disabled, not calibrated.
    {
        var mu = StreamingMachine.init(std.testing.allocator);
        defer mu.deinit();
        try mu.start(.{
            .config = cfg,
            .source_infos = infos[0..1],
            .resume_state = .{ .readable = false, .fp = fp_str, .last_layer_idx = 0 },
        });
        try std.testing.expectEqual(ResumeIgnoreReason.unreadable, mu.resume_ignored.?);
        try std.testing.expect(hasEvent(&mu, .resume_state_ignored));
        try std.testing.expect(mu.loaded_state == null);
        const step = try mu.nextStep();
        switch (step) {
            .encode => {},
            else => return error.ExpectedEncode,
        }
    }
    {
        var mf = StreamingMachine.init(std.testing.allocator);
        defer mf.deinit();
        try mf.start(.{
            .config = cfg,
            .source_infos = infos[0..1],
            .resume_state = .{ .readable = true, .fp = "000000000000", .last_layer_idx = 0 },
        });
        try std.testing.expectEqual(ResumeIgnoreReason.fingerprint_mismatch, mf.resume_ignored.?);
        try std.testing.expect(hasEvent(&mf, .resume_state_ignored));
        try std.testing.expect(mf.loaded_state == null);
    }
    {
        var md = StreamingMachine.init(std.testing.allocator);
        defer md.deinit();
        var cfg_disabled = cfg;
        cfg_disabled.resume_enabled = false;
        try md.start(.{
            .config = cfg_disabled,
            .source_infos = infos[0..1],
            .encoded_layers = payloads[0..1],
        });
        try std.testing.expectEqual(ResumeIgnoreReason.disabled, md.resume_ignored.?);
        const step = try md.nextStep();
        switch (step) {
            .encode => {},
            else => return error.ExpectedEncode,
        }
    }
    {
        var mn = StreamingMachine.init(std.testing.allocator);
        defer mn.deinit();
        var cfg_ptq = TestConfig.production();
        cfg_ptq.allow_nonproduction = true;
        cfg_ptq.calibrated = false;
        cfg_ptq.calib_tokens = 0;
        cfg_ptq.qad = false;
        cfg_ptq.qad_steps = 0;
        cfg_ptq.profile = "fast";
        try mn.start(.{
            .config = cfg_ptq,
            .source_infos = infos[0..1],
            .resume_state = .{ .readable = true, .fp = fp_str, .last_layer_idx = 0 },
        });
        try std.testing.expectEqual(ResumeIgnoreReason.not_calibrated, mn.resume_ignored.?);
        try std.testing.expect(mn.loaded_state == null);
    }
}

test "state machine: datafree and non-layer branches" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const shape = [_]usize{ 32, 128 };
    const key = "model.layers.0.self_attn.q_proj.weight";
    const infos = [_]SourceTensorInfo{.{ .ckpt_key = key, .shard = "shard.safetensors", .shape = &shape, .dtype = .f32 }};
    const tv = try makeTensorView(a, 32, 128, 8, 128);
    const tensors = [_]ParsedLayerTensor{.{ .full_key = key, .tensor = tv }};
    const fields = try makeLayerFields(a, "model.layers.0.self_attn.q_proj", 32, tv.codes.len);

    // Non-calibrated run takes the data-free path and does not save resume state.
    {
        var cfg = TestConfig.production();
        cfg.allow_nonproduction = true;
        cfg.calibrated = false;
        cfg.calib_tokens = 0;
        cfg.qad = false;
        cfg.qad_steps = 0;
        cfg.profile = "fast";
        var m = StreamingMachine.init(std.testing.allocator);
        defer m.deinit();
        try m.start(.{ .config = cfg, .source_infos = &infos });
        try std.testing.expect(!m.policy.?.calibrated);
        const step = try m.nextStep();
        switch (step) {
            .datafree => |c| try std.testing.expectEqual(@as(?usize, 0), c.layer_idx),
            else => return error.ExpectedDatafree,
        }
        try std.testing.expectError(error.WrongStep, m.completeReplay(null, null));
        try m.completeLayer(.{ .tensors = &tensors, .encoded_fields = &fields });
        try std.testing.expect(m.savedResumeState() == null);
        try std.testing.expectEqual(@as(u64, 1), m.totals.quantized_layers);
        const ready = try m.nextStep();
        switch (ready) {
            .shard_ready => {},
            else => return error.ExpectedShardReady,
        }
        const src_t = try makeRawTensorBytes(a, key, .f32, &shape);
        const source_shards = [_]SourceShard{.{ .name = "shard.safetensors", .tensors = &.{src_t} }};
        const plan = try m.exportShards(.{ .source_shards = &source_shards });
        try std.testing.expect(std.mem.indexOf(u8, plan.config_payload, "\"rounding\":\"nearest\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, plan.config_payload, "\"qad\":false") != null);
        const summary = try m.summary();
        try std.testing.expect(!summary.calibrated);
        try std.testing.expect(!summary.qad_enabled);
    }

    // Non-layer (li is None) weights use the data-free branch even when calibrated.
    {
        var needle: []const u8 = "rotary_emb";
        var cfg = TestConfig.production();
        cfg.include = "rotary_emb";
        const non_layer_infos = [_]SourceTensorInfo{.{
            .ckpt_key = "model.rotary_emb.weight",
            .shard = "shard.safetensors",
            .shape = &shape,
            .dtype = .f32,
        }};
        const non_layer_tensors = [_]ParsedLayerTensor{.{ .full_key = "model.rotary_emb.weight", .tensor = tv }};
        const nf = try makeLayerFields(a, "model.rotary_emb", 32, tv.codes.len);
        var m = StreamingMachine.init(std.testing.allocator);
        defer m.deinit();
        try m.start(.{
            .config = cfg,
            .source_infos = &non_layer_infos,
            .matchers = .{ .include = literalMatcher(&needle) },
        });
        try std.testing.expectEqual(@as(usize, 1), m.schedule.?.plans.len);
        try std.testing.expect(m.schedule.?.plans[0].layer_idx == null);
        const step = try m.nextStep();
        switch (step) {
            .datafree => |c| {
                try std.testing.expect(c.layer_idx == null);
                try std.testing.expectEqualStrings("non_layer", c.tag);
            },
            else => return error.ExpectedDatafree,
        }
        try m.completeLayer(.{ .tensors = &non_layer_tensors, .encoded_fields = &nf });
        try std.testing.expect(m.savedResumeState() == null);
        try std.testing.expectEqualStrings("non_layer.safetensors", m.layerMetas()[0].file);
        const ready = try m.nextStep();
        switch (ready) {
            .shard_ready => {},
            else => return error.ExpectedShardReady,
        }
        const src_t = try makeRawTensorBytes(a, "model.rotary_emb.weight", .f32, &shape);
        const source_shards = [_]SourceShard{.{ .name = "shard.safetensors", .tensors = &.{src_t} }};
        const plan = try m.exportShards(.{ .source_shards = &source_shards });
        try std.testing.expectEqual(@as(usize, 1), plan.total_shards);
        try std.testing.expectEqual(@as(usize, 2), plan.weight_map.len);
        try std.testing.expectEqual(@as(u64, 0), plan.non_quantized_tensors);
    }
}

test "state machine: stacked MoE overrides, groups and config payload" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const fused_shape = [_]usize{ 2, 32, 128 };
    const gu_key = "model.layers.0.mlp.experts.gate_up_proj";
    const dn_key = "model.layers.0.mlp.experts.down_proj";
    const infos = [_]SourceTensorInfo{
        .{ .ckpt_key = gu_key, .shard = "shard-moe.safetensors", .shape = &fused_shape, .dtype = .bf16 },
        .{ .ckpt_key = dn_key, .shard = "shard-moe.safetensors", .shape = &fused_shape, .dtype = .bf16 },
    };
    var cfg = TestConfig.production();
    cfg.target_bpw = 3.0;
    var m = StreamingMachine.init(std.testing.allocator);
    defer m.deinit();
    try m.start(.{ .config = cfg, .source_infos = &infos });
    try std.testing.expect(m.moe_layout == .stacked);
    const step = try m.nextStep();
    const ctx = switch (step) {
        .encode => |c| c,
        else => return error.ExpectedEncode,
    };
    try std.testing.expectEqual(@as(usize, 0), ctx.dense.len);
    try std.testing.expectEqual(@as(usize, 2), ctx.fused.len);

    const tv_gu = try makeTensorView(a, 16, 128, 8, 128);
    const tv_dn = try makeTensorView(a, 32, 128, 8, 128);
    const logical = [_]ParsedLayerTensor{
        .{ .full_key = "model.layers.0.mlp.experts.0.gate_proj.weight", .tensor = tv_gu },
        .{ .full_key = "model.layers.0.mlp.experts.0.up_proj.weight", .tensor = tv_gu },
        .{ .full_key = "model.layers.0.mlp.experts.1.gate_proj.weight", .tensor = tv_gu },
        .{ .full_key = "model.layers.0.mlp.experts.1.up_proj.weight", .tensor = tv_gu },
        .{ .full_key = "model.layers.0.mlp.experts.0.down_proj.weight", .tensor = tv_dn },
        .{ .full_key = "model.layers.0.mlp.experts.1.down_proj.weight", .tensor = tv_dn },
    };
    const fshape = [_]usize{1};
    const stacked_fields = [_]TensorData{
        try makeRawTensorBytes(a, "model.layers.0.mlp.experts.gate_up.hi2v6_codes", .i32, &fshape),
        try makeRawTensorBytes(a, "model.layers.0.mlp.experts.down.hi2v6_codes", .i32, &fshape),
    };
    try m.completeLayer(.{ .tensors = &logical, .encoded_fields = &stacked_fields });
    try std.testing.expectEqual(@as(u64, 6), m.totals.quantized_layers);
    try std.testing.expect(m.totals.groups_used[@intFromEnum(ExpertGroup.gate_up)]);
    try std.testing.expect(m.totals.groups_used[@intFromEnum(ExpertGroup.down)]);
    try std.testing.expect(hasOverride(m.layer_overrides.items, "model.layers.0.mlp.experts.down", 128));
    try std.testing.expect(hasOverride(m.layer_overrides.items, "model.layers.0.mlp.experts.0.down_proj", 128));
    try std.testing.expect(hasOverride(m.layer_overrides.items, "model.layers.0.mlp.experts.1.down_proj", 128));
    try std.testing.expectEqual(@as(usize, 3), m.layer_overrides.items.len);

    const ready = try m.nextStep();
    switch (ready) {
        .shard_ready => {},
        else => return error.ExpectedShardReady,
    }
    const src_gu = try makeRawTensorBytes(a, gu_key, .bf16, &fused_shape);
    const src_dn = try makeRawTensorBytes(a, dn_key, .bf16, &fused_shape);
    const source_shards = [_]SourceShard{.{
        .name = "shard-moe.safetensors",
        .tensors = &.{ src_dn, src_gu },
    }};
    const plan = try m.exportShards(.{ .source_shards = &source_shards });
    try std.testing.expectEqual(@as(usize, 1), plan.total_shards);
    try std.testing.expectEqual(@as(usize, 2), plan.weight_map.len);
    try std.testing.expect(std.mem.indexOf(u8, plan.config_payload, "\"moe_layout\":\"stacked\"") != null);
    try std.testing.expect(
        std.mem.indexOf(u8, plan.config_payload, "\"moe_stacks\":{\"down\":[\"down_proj\"],\"gate_up\":[\"gate_proj\",\"up_proj\"]}") != null,
    );
    try std.testing.expect(std.mem.indexOf(u8, plan.config_payload, "\"layer_overrides\":{") != null);
    try std.testing.expect(std.mem.indexOf(u8, plan.config_payload, "\"model.layers.0.mlp.experts.down\":") != null);
    const summary = try m.summary();
    try std.testing.expect(summary.moe_layout == .stacked);
    try std.testing.expectEqual(@as(u64, 6), summary.quantized_layers);
}

test "state machine: shard export failure transitions to failed and stays resumable" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const shape = [_]usize{ 32, 128 };
    const q_key = "model.layers.0.self_attn.q_proj.weight";
    const embed_shape = [_]usize{ 16, 128 };
    const embedding_key = "model.embed_tokens.weight";
    const infos = [_]SourceTensorInfo{.{ .ckpt_key = q_key, .shard = "shard.safetensors", .shape = &shape, .dtype = .f32 }};
    var cfg = TestConfig.production();
    cfg.row_table_quant = "int8row";
    var m = StreamingMachine.init(std.testing.allocator);
    defer m.deinit();
    try m.start(.{ .config = cfg, .source_infos = &infos });
    const step = try m.nextStep();
    switch (step) {
        .encode => {},
        else => return error.ExpectedEncode,
    }
    const tv = try makeTensorView(a, 32, 128, 8, 128);
    const tensors = [_]ParsedLayerTensor{.{ .full_key = q_key, .tensor = tv }};
    const fields = try makeLayerFields(a, "model.layers.0.self_attn.q_proj", 32, tv.codes.len);
    try m.completeLayer(.{ .tensors = &tensors, .encoded_fields = &fields });
    const ready = try m.nextStep();
    switch (ready) {
        .shard_ready => {},
        else => return error.ExpectedShardReady,
    }
    const src_q = try makeRawTensorBytes(a, q_key, .f32, &shape);
    const src_embed = try makeRawTensorBytes(a, embedding_key, .bf16, &embed_shape);
    const source_shards = [_]SourceShard{.{
        .name = "shard.safetensors",
        .tensors = &.{ src_q, src_embed },
    }};
    try std.testing.expectError(
        error.RowTableProviderUnavailable,
        m.exportShards(.{ .source_shards = &source_shards }),
    );
    try std.testing.expect(m.phase == .failed);
    const failure = m.failure.?;
    try std.testing.expectEqualStrings("RowTableProviderUnavailable", failure.error_name);
    try std.testing.expect(failure.phase == .shard);
    try std.testing.expect(failure.resumable);
    try std.testing.expect(hasEvent(&m, .failed));
    try std.testing.expectError(error.PhaseFailed, m.exportShards(.{ .source_shards = &source_shards }));
}

// === APPEND ===
