//! DSpine / DSpine2 speculative drafter configuration, loader metadata wiring,
//! and unified zero-sync HIX2-KIR GPU verify/rollback driver hooks (§10G).
//!
//! All GPU verify & rollback contracts operate directly on the 16-byte VRAM
//! `Hix2SpecVerifyDecision` via `verify_core`, `rollback_core`, `depth_controller`,
//! and `patch_table` — eliminating per-step D2H logit transfers while keeping this
//! module pure CPU-verifiable Zig with zero new environment variables.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const spec = @import("spec.zig");
const driver = @import("driver.zig");
const verify_core = @import("verify_core.zig");
const rollback_core = @import("rollback_core.zig");
const depth_controller = @import("depth_controller.zig");
const patch_table = @import("patch_table.zig");

pub const MAX_DSPINE_BLOCK: u32 = abi.HIX2_SOLOSPEC_MAX_BLOCK;
pub const MAX_DSPINE_TARGET_LAYERS: usize = 8;
pub const MAX_SPINE_WIDTH: u32 = 8;

pub const DSpineVersion = enum(u8) {
    v1 = 1,
    v2 = 2,

    pub fn speculatorMode(self: DSpineVersion) spec.SpeculatorMode {
        return switch (self) {
            .v1 => .dspine,
            .v2 => .dspine2,
        };
    }

    pub fn defaultBlockSize(self: DSpineVersion) u32 {
        return switch (self) {
            .v1 => 8,
            .v2 => 16,
        };
    }

    pub fn defaultSpineWidth(self: DSpineVersion) u32 {
        return switch (self) {
            .v1 => 1,
            .v2 => 2,
        };
    }
};

pub const DSpineConfig = struct {
    version: DSpineVersion = .v2,
    hidden_size: u32 = 2048,
    intermediate_size: u32 = 6144,
    num_hidden_layers: u32 = 4,
    num_attention_heads: u32 = 16,
    num_key_value_heads: u32 = 2,
    head_dim: u32 = 128,
    sliding_window: u32 = 2048,
    vocab_size: u32 = 0,
    rms_norm_eps: f32 = 1.0e-6,
    rope_theta: f32 = 10_000_000.0,
    block_size: u32 = 16,
    mask_token_id: ?u32 = null,
    spine_width: u32 = 2,
    use_context_kv: bool = true,
    selector_rank: u32 = 256,
    selector_top_k: u32 = 16,
    confidence_threshold: f32 = 0.0,
    final_logit_softcapping: f32 = 0.0,
    output_multiplier: f32 = 1.0,
    target_layer_ids: [MAX_DSPINE_TARGET_LAYERS]u32 = @splat(0),
    num_target_layers: u32 = 0,

    pub fn numDraftTokens(self: DSpineConfig) u32 {
        return if (self.block_size > 1) self.block_size - 1 else 0;
    }

    pub fn maxTreeNodes(self: DSpineConfig, active_k: u32) usize {
        if (active_k == 0) return 1;
        if (self.spine_width <= 1) return @as(usize, active_k) + 1;
        const raw = 1 + @as(usize, active_k) * @as(usize, self.spine_width);
        return @min(raw, @as(usize, verify_core.MAX_BLOCK_M));
    }

    pub fn validate(
        self: DSpineConfig,
        target_num_layers: ?u32,
        target_vocab_size: ?u32,
    ) !void {
        if (self.hidden_size == 0 or self.intermediate_size == 0 or self.num_hidden_layers == 0) {
            return error.InvalidDSpineConfig;
        }
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0 or self.head_dim == 0) {
            return error.InvalidDSpineConfig;
        }
        if (self.num_attention_heads % self.num_key_value_heads != 0) {
            return error.InvalidDSpineConfig;
        }
        if (self.block_size < 2 or self.block_size > MAX_DSPINE_BLOCK) {
            return error.InvalidDSpineBlockSize;
        }
        if (self.spine_width == 0 or self.spine_width > MAX_SPINE_WIDTH) {
            return error.InvalidDSpineSpineWidth;
        }
        if (self.selector_top_k > abi.HIX2_SPEC_MAX_SPARSE_CAND) {
            return error.InvalidDSpineSelectorConfig;
        }
        if (self.num_target_layers == 0 or self.num_target_layers > MAX_DSPINE_TARGET_LAYERS) {
            return error.InvalidDSpineTargetLayers;
        }
        if (target_num_layers) |tnl| {
            for (self.target_layer_ids[0..self.num_target_layers]) |tid| {
                if (tid >= tnl) return error.DSpineTargetLayerOutOfRange;
            }
        }
        if (target_vocab_size) |tvs| {
            if (self.vocab_size != 0 and self.vocab_size != tvs and self.selector_top_k == 0) {
                return error.DSpineVocabMismatch;
            }
            if (self.mask_token_id) |mid| {
                if (mid >= tvs) return error.InvalidDSpineMaskTokenId;
            }
        } else if (self.mask_token_id) |mid| {
            if (self.vocab_size != 0 and mid >= self.vocab_size) return error.InvalidDSpineMaskTokenId;
        }
    }

    /// Parses DSpine / DSpine2 JSON metadata (accepting top-level fields or nested
    /// `dspine_config` / `dspine2_config` / `dflash_config` objects).
    pub fn parseJson(allocator: std.mem.Allocator, json_bytes: []const u8) !DSpineConfig {
        return parseJsonWithDefaultVersion(allocator, json_bytes, .v1);
    }

    pub fn parseJsonWithDefaultVersion(
        allocator: std.mem.Allocator,
        json_bytes: []const u8,
        default_version: DSpineVersion,
    ) !DSpineConfig {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
        defer parsed.deinit();
        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidDSpineConfig,
        };

        var version: DSpineVersion = default_version;
        if (root.get("model_type")) |mt| {
            if (mt == .string) {
                if (std.mem.indexOf(u8, mt.string, "dspine2") != null) {
                    version = .v2;
                } else if (std.mem.indexOf(u8, mt.string, "dspine") != null) {
                    version = .v1;
                }
            }
        }
        if (root.get("dspine2_config") != null) version = .v2;
        if (getJsonU32(root, "dspine_version")) |ver| {
            version = if (ver >= 2) .v2 else .v1;
        }

        var cfg = DSpineConfig{
            .version = version,
            .block_size = version.defaultBlockSize(),
            .spine_width = version.defaultSpineWidth(),
            .use_context_kv = (version == .v2),
        };

        try applyConfigObject(&cfg, root);
        if (root.get("rope_parameters")) |rp| {
            if (rp == .object) {
                if (getJsonF32(rp.object, "rope_theta")) |v| cfg.rope_theta = v;
            }
        }
        inline for (.{ "dflash_config", "dspine_config", "dspine2_config" }) |sub_key| {
            if (root.get(sub_key)) |sv| {
                if (sv == .object) try applyConfigObject(&cfg, sv.object);
            }
        }
        return cfg;
    }

    pub fn loadFromFile(allocator: std.mem.Allocator, config_path: []const u8) !DSpineConfig {
        const bytes = try util.common.readFileMalloc(allocator, config_path, 4 * 1024 * 1024);
        defer allocator.free(bytes);
        const default_ver: DSpineVersion = if (std.mem.endsWith(u8, config_path, "dspine2_config.json")) .v2 else .v1;
        return parseJsonWithDefaultVersion(allocator, bytes, default_ver);
    }

    /// Probes a drafter directory for `dspine2_config.json`, `dspine_config.json`,
    /// or `config.json` containing a `dspine` / `dspine2` model type.
    pub fn detectInDir(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !?DSpineConfig {
        const trimmed = std.mem.trimEnd(u8, dir_path, "/");
        const fnames = [_][]const u8{ "dspine2_config.json", "dspine_config.json", "config.json" };
        for (fnames) |fname| {
            const full_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ trimmed, fname });
            defer allocator.free(full_path);
            if (std.Io.Dir.cwd().readFileAlloc(io, full_path, allocator, .limited(4 * 1024 * 1024))) |bytes| {
                defer allocator.free(bytes);
                const is_named = !std.mem.eql(u8, fname, "config.json");
                const has_marker = is_named or
                    std.mem.indexOf(u8, bytes, "dspine2") != null or
                    std.mem.indexOf(u8, bytes, "dspine") != null;
                if (!has_marker) continue;
                const default_ver: DSpineVersion = if (std.mem.eql(u8, fname, "dspine2_config.json")) .v2 else .v1;
                return try parseJsonWithDefaultVersion(allocator, bytes, default_ver);
            } else |_| continue;
        }
        return null;
    }

    /// Builds the causal attention mask for `Hix2SpecVerifyDesc.block_mask_va`.
    /// When `spine_width == 1` builds a linear chain; when `spine_width > 1` builds
    /// a branching spine tree where depth `d` attaches `spine_width` children to the
    /// primary spine node of depth `d - 1` (root = 0).
    pub fn buildBlockMask(self: DSpineConfig, active_k: u32, bank_by_node: bool) !abi.Hix2SpecBlockMaskDesc {
        if (active_k > verify_core.MAX_K) return error.InvalidDraftDepth;
        if (self.spine_width <= 1 or active_k == 0) {
            return verify_core.buildLinearBlockMask(active_k);
        }
        const child_nodes = std.math.mul(usize, @as(usize, active_k), @as(usize, self.spine_width)) catch
            return error.TreeMaskCapacityExceeded;
        if (child_nodes >= verify_core.MAX_BLOCK_M) {
            return error.TreeMaskCapacityExceeded;
        }
        var parents: [verify_core.MAX_BLOCK_M]u32 = @splat(0);
        var len: usize = 1;
        var spine_parent: u32 = 0;
        for (0..active_k) |_| {
            const next_spine: u32 = @intCast(len);
            var added: u32 = 0;
            while (added < self.spine_width) : (added += 1) {
                parents[len] = spine_parent;
                len += 1;
            }
            spine_parent = next_spine;
        }
        return verify_core.buildTreeBlockMask(parents[0..len], bank_by_node);
    }

    /// Overflow-safe VRAM estimate for draft scratch, descriptor ring, and optional context KV.
    pub fn estimateVramBytes(self: DSpineConfig, max_seq_len: u32, kv_elem_bytes: usize) !u64 {
        const blk: u64 = self.block_size;
        const h: u64 = self.hidden_size;
        const v: u64 = if (self.vocab_size != 0) self.vocab_size else 1;
        const taps: u64 = @max(@as(u64, 1), self.num_target_layers);
        const aux_tap_bytes = try checkedMul3(blk, taps, h * 2);
        const logit_bytes = try checkedMul3(blk, v, 4);
        const desc_bytes: u64 =
            @sizeOf(abi.Hix2SpecVerifyDecision) +
            @sizeOf(abi.Hix2SpecBlockMaskDesc) +
            @sizeOf(abi.Hix2SpecVerifyDesc) +
            @sizeOf(abi.Hix2SpecRollbackDesc) +
            @as(u64, abi.HIX2_SPEC_MAX_ROLLBACK_DESCS) * @sizeOf(abi.Hix2SpecRollbackEntry) +
            4096;
        const ctx_kv_bytes: u64 = if (self.use_context_kv) blk_kv: {
            const eff_seq: u64 = if (self.sliding_window > 0) @min(max_seq_len, self.sliding_window) else max_seq_len;
            const kv_dim = try checkedMul3(self.num_key_value_heads, self.head_dim, @max(@as(u64, 1), kv_elem_bytes));
            const two_kv_dim = std.math.mul(u64, 2, kv_dim) catch return error.ArithmeticOverflow;
            break :blk_kv try checkedMul3(eff_seq, self.num_hidden_layers, two_kv_dim);
        } else 0;

        var total: u64 = aux_tap_bytes;
        total = std.math.add(u64, total, logit_bytes) catch return error.ArithmeticOverflow;
        total = std.math.add(u64, total, desc_bytes) catch return error.ArithmeticOverflow;
        total = std.math.add(u64, total, ctx_kv_bytes) catch return error.ArithmeticOverflow;
        const aligned = std.math.add(u64, total, 4095) catch return error.ArithmeticOverflow;
        return aligned & ~@as(u64, 4095);
    }
};

fn checkedMul3(a: u64, b: u64, c: u64) !u64 {
    const ab = std.math.mul(u64, a, b) catch return error.ArithmeticOverflow;
    return std.math.mul(u64, ab, c) catch return error.ArithmeticOverflow;
}

fn applyConfigObject(cfg: *DSpineConfig, obj: std.json.ObjectMap) !void {
    if (getJsonU32(obj, "hidden_size")) |v| cfg.hidden_size = v;
    if (getJsonU32(obj, "intermediate_size")) |v| cfg.intermediate_size = v;
    if (getJsonU32(obj, "num_hidden_layers")) |v| cfg.num_hidden_layers = v;
    if (getJsonU32(obj, "num_attention_heads")) |v| cfg.num_attention_heads = v;
    if (getJsonU32(obj, "num_key_value_heads")) |v| cfg.num_key_value_heads = v;
    if (getJsonU32(obj, "head_dim")) |v| cfg.head_dim = v;
    if (getJsonU32(obj, "sliding_window")) |v| cfg.sliding_window = v;
    if (getJsonU32(obj, "draft_vocab_size") orelse getJsonU32(obj, "vocab_size")) |v| cfg.vocab_size = v;
    if (getJsonF32(obj, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
    if (getJsonF32(obj, "rope_theta")) |v| cfg.rope_theta = v;
    if (getJsonU32(obj, "block_size")) |v| cfg.block_size = v;
    if (getJsonU32(obj, "mask_token_id")) |v| cfg.mask_token_id = v;
    if (getJsonU32(obj, "spine_width")) |v| cfg.spine_width = v;
    if (getJsonBool(obj, "use_context_kv")) |v| cfg.use_context_kv = v;
    if (getJsonU32(obj, "selector_rank")) |v| cfg.selector_rank = v;
    if (getJsonU32(obj, "selector_top_k")) |v| cfg.selector_top_k = v;
    if (getJsonF32(obj, "confidence_threshold")) |v| cfg.confidence_threshold = v;
    if (getJsonF32(obj, "final_logit_softcapping")) |v| cfg.final_logit_softcapping = v;
    if (getJsonF32(obj, "output_multiplier")) |v| cfg.output_multiplier = v;
    if (obj.get("target_layer_ids") orelse obj.get("target_layers")) |tlv| {
        if (tlv == .array) {
            if (tlv.array.items.len > MAX_DSPINE_TARGET_LAYERS) return error.InvalidDSpineTargetLayers;
            var out_i: usize = 0;
            for (tlv.array.items) |item| {
                const lv: u32 = switch (item) {
                    .integer => |iv| if (iv >= 0 and iv <= std.math.maxInt(u32)) @intCast(iv) else continue,
                    else => continue,
                };
                cfg.target_layer_ids[out_i] = lv;
                out_i += 1;
            }
            cfg.num_target_layers = @intCast(out_i);
        }
    }
}

fn getJsonU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .integer => |iv| if (iv >= 0 and iv <= std.math.maxInt(u32)) @intCast(iv) else null,
        else => null,
    };
}

fn getJsonF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .integer => |iv| @floatFromInt(iv),
        .float => |fv| @floatCast(fv),
        else => null,
    };
}

fn getJsonBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .bool => |b| b,
        else => null,
    };
}

/// Converts the 16-byte ABI `Hix2SpecVerifyDecision` into the pure-Zig `driver.ZeroSyncDecisionView`.
pub fn decisionToView(dec: abi.Hix2SpecVerifyDecision) driver.ZeroSyncDecisionView {
    const d = verify_core.decodeDecision(dec);
    return .{
        .n_accepted = d.n_accepted,
        .bonus_or_fix_tok = d.bonus_or_fix_tok,
        .commit_bank_idx = d.commit_bank_idx,
        .ok = d.ok(),
        .all_accepted = d.allAccepted(),
        .tree_mode = d.isTreeMode(),
        .stochastic = d.isStochastic(),
        .fallback_argmax = d.usedFallback(),
        .last_node_idx = d.last_node_idx,
        .active_k_echo = d.active_k_echo,
    };
}

pub const ZeroSyncVerifyOptions = struct {
    cfg: DSpineConfig,
    active_k: u32,
    anchor_tok: u32,
    seed: u64 = 0,
    base_bank: u32 = 0,
    num_banks: u32,
    bank_by_node: bool = false,
    target_logits_va: u64,
    draft_logits_va: u64 = 0,
    draft_tokens_va: u64 = 0,
    draft_cand_ids_va: u64 = 0,
    block_mask_va: u64 = 0,
    out_decision_va: u64,
    rollback_entries_va: u64,
    rollback_plan: rollback_core.RollbackPlan,
    rollback_active_mask: u32 = 0,
    vocab_size: u32,
    draft_vocab_size: u32 = 0,
    flags: u32 = 0,
    top_k: u32 = 0,
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
};

/// Graph-ready descriptor bundle binding GPU verify (`Hix2SpecVerifyDesc`), VRAM-driven
/// rollback (`Hix2SpecRollbackDesc`), causal block/spine mask, and AQL patch args.
pub const ZeroSyncVerifyPlan = struct {
    block_mask: abi.Hix2SpecBlockMaskDesc,
    verify_desc: abi.Hix2SpecVerifyDesc,
    rollback_desc: abi.Hix2SpecRollbackDesc,
    rollback_plan: rollback_core.RollbackPlan,
    patch_args: patch_table.SpecStepPatchArgs,

    pub fn applyPatch(
        self: *const ZeroSyncVerifyPlan,
        hp: [*]u8,
        patches: []const @import("../hal/aql_graph.zig").PatchSlot,
    ) void {
        patch_table.applyStepPatchToSlice(hp, patches, self.patch_args);
    }
};

pub fn buildZeroSyncVerifyPlan(opts: ZeroSyncVerifyOptions) !ZeroSyncVerifyPlan {
    const max_k = opts.cfg.numDraftTokens();
    if (opts.active_k > max_k) return error.InvalidDraftDepth;
    if (opts.num_banks == 0) return error.InvalidBankCount;

    const mask = try opts.cfg.buildBlockMask(opts.active_k, opts.bank_by_node);
    const is_tree = (mask.mode_flags & abi.HIX2_SPEC_MASK_FLAG_TREE) != 0;
    if (is_tree or (opts.flags & abi.HIX2_SPEC_FLAG_TREE_MASK) != 0) {
        if (opts.block_mask_va == 0) return error.NullBlockMaskVa;
    }
    if (is_tree and mask.depth_max != opts.active_k) return error.TreeMaskCapacityExceeded;
    var flags = opts.flags | abi.HIX2_SPEC_FLAG_WRITE_BANK_IDX;
    if (is_tree) flags |= abi.HIX2_SPEC_FLAG_TREE_MASK;
    if (opts.temperature > 0.0 and opts.top_k != 1) flags |= abi.HIX2_SPEC_FLAG_STOCHASTIC;
    if ((flags & abi.HIX2_SPEC_FLAG_STOCHASTIC) != 0 and opts.active_k > 0 and opts.draft_logits_va == 0) {
        return error.MissingDraftLogits;
    }
    const mask_tok = opts.cfg.mask_token_id orelse abi.HIX2_SPEC_MASK_TOKEN_NONE;
    if (opts.cfg.mask_token_id != null) flags |= abi.HIX2_SPEC_FLAG_HAS_MASK_TOKEN;

    const verify_desc = try verify_core.buildVerifyDesc(.{
        .target_logits_va = opts.target_logits_va,
        .draft_logits_va = opts.draft_logits_va,
        .draft_tokens_va = opts.draft_tokens_va,
        .draft_cand_ids_va = opts.draft_cand_ids_va,
        .block_mask_va = if (is_tree or opts.block_mask_va != 0) opts.block_mask_va else 0,
        .out_decision_va = opts.out_decision_va,
        .seed = opts.seed,
        .vocab_size = opts.vocab_size,
        .draft_vocab_size = opts.draft_vocab_size,
        .active_k = opts.active_k,
        .max_k = max_k,
        .anchor_tok = opts.anchor_tok,
        .base_bank = opts.base_bank,
        .num_banks = opts.num_banks,
        .flags = flags,
        .top_k = opts.top_k,
        .mask_token_id = mask_tok,
        .softcap = opts.cfg.final_logit_softcapping,
        .temperature = opts.temperature,
        .top_p = opts.top_p,
    });

    const rollback_desc = try opts.rollback_plan.buildDesc(
        opts.rollback_entries_va,
        opts.out_decision_va,
        opts.num_banks,
        opts.base_bank,
        .restore,
        opts.rollback_active_mask,
    );

    return .{
        .block_mask = mask,
        .verify_desc = verify_desc,
        .rollback_desc = rollback_desc,
        .rollback_plan = opts.rollback_plan,
        .patch_args = .{
            .anchor_tok = opts.anchor_tok,
            .seed = opts.seed,
            .active_k = opts.active_k,
            .bank_idx = opts.base_bank,
            .block_mask_va = if (opts.block_mask_va != 0) opts.block_mask_va else null,
        },
    };
}

/// Unified zero-sync SpeculatorDriver hook: ingest a 16-byte GPU verify decision
/// into `DepthController` and return its decoded pure-Zig view.
pub fn observeGpuDecision(
    ctrl: *depth_controller.DepthController,
    dec: abi.Hix2SpecVerifyDecision,
    drafted_k: u32,
) driver.ZeroSyncDecisionView {
    ctrl.observeDecision(dec, drafted_k);
    return decisionToView(dec);
}

pub const ZeroSyncStepResult = struct {
    decision: abi.Hix2SpecVerifyDecision,
    view: driver.ZeroSyncDecisionView,
    restored_entries: u32,
};

/// CPU end-to-end oracle executing `verify_core` -> 16B VRAM decision ->
/// `rollback_core.simulateRollbackCopy` -> `DepthController.observeDecision`.
pub fn simulateZeroSyncStep(
    allocator: std.mem.Allocator,
    plan: *const ZeroSyncVerifyPlan,
    ctrl: *depth_controller.DepthController,
    draft_tokens: []const u32,
    draft_logits_f32: ?[]const f32,
    cand_ids: ?[]const u32,
    target_logits_f32: []const f32,
    mem: []u8,
    base_va: u64,
) !ZeroSyncStepResult {
    const vd = plan.verify_desc;
    const is_tree = (vd.flags & abi.HIX2_SPEC_FLAG_TREE_MASK) != 0;
    const mask_ptr: ?*const abi.Hix2SpecBlockMaskDesc = if (is_tree) &plan.block_mask else null;
    const is_stoch = (vd.flags & abi.HIX2_SPEC_FLAG_STOCHASTIC) != 0 and vd.temperature > 0.0 and vd.top_k != 1;
    const is_sparse = (vd.flags & abi.HIX2_SPEC_FLAG_DRAFT_SPARSE) != 0;
    const is_hot = (vd.flags & abi.HIX2_SPEC_FLAG_DRAFT_HOT_IDS) != 0 and !is_sparse;
    const write_bank = (vd.flags & abi.HIX2_SPEC_FLAG_WRITE_BANK_IDX) != 0;
    const mask_tok: ?u32 = if ((vd.flags & abi.HIX2_SPEC_FLAG_HAS_MASK_TOKEN) != 0) vd.mask_token_id else null;

    const dec = if (is_stoch)
        try verify_core.verifyStochasticPhiloxF64(
            allocator,
            draft_tokens,
            draft_logits_f32 orelse return error.MissingDraftLogits,
            cand_ids,
            target_logits_f32,
            vd.vocab_size,
            vd.draft_vocab_size,
            vd.active_k,
            mask_ptr,
            is_sparse,
            is_hot,
            vd.softcap,
            vd.temperature,
            vd.top_k,
            vd.top_p,
            mask_tok,
            vd.seed,
            vd.base_bank,
            vd.num_banks,
            write_bank,
        )
    else
        verify_core.verifyGreedyCpu(
            draft_tokens,
            target_logits_f32,
            vd.vocab_size,
            vd.active_k,
            mask_ptr,
            vd.base_bank,
            vd.num_banks,
            write_bank,
        );

    const view = observeGpuDecision(ctrl, dec, vd.active_k);
    const restored = if (view.ok)
        try rollback_core.simulateRollbackCopy(plan.rollback_desc, plan.rollback_plan.slice(), &dec, mem, base_va)
    else
        0;

    return .{
        .decision = dec,
        .view = view,
        .restored_entries = restored,
    };
}

pub const AdjacentInjectionError = error{
    InvalidHiddenSize,
    InvalidBlockSize,
    InvalidResidualScale,
    InvalidInjectScale,
    InvalidEps,
    BufferLengthMismatch,
    InvalidGateShape,
    InvalidNormWeightLength,
    InvalidBufferAliasing,
};

pub const GateLayout = enum {
    none,
    scalar,
    per_channel,
    per_token,
    per_token_channel,
};

pub const AdjacentGate = struct {
    layout: GateLayout = .none,
    values: []const f32 = &.{},

    pub fn valueAt(self: AdjacentGate, row: usize, ch: usize, hidden_size: usize, sigmoid: bool) f32 {
        const raw: f32 = switch (self.layout) {
            .none => 1.0,
            .scalar => self.values[0],
            .per_channel => self.values[ch],
            .per_token => self.values[row],
            .per_token_channel => self.values[row * hidden_size + ch],
        };
        if (self.layout == .none) return 1.0;
        return if (sigmoid) evalSigmoidF32(raw) else raw;
    }
};

pub const BlockSpan = struct {
    block_idx: usize,
    pos_in_block: usize,
    block_start: usize,
    block_end: usize,
    has_prev: bool,
};

/// Specification for DSpine gated adjacent-token hidden-state injection fused
/// with residual scaling and optional RMSNorm (arXiv:2609.36173), matching the
/// single-pass block-boundary semantics of `hix2_dflash2_conv_add_rmsnorm_f32_to_f16`.
///
/// For each token row `t` in `[0, seq_len)` with `pos = t % block_size`:
/// - `pos == 0` (block start): no cross-block predecessor injection.
/// - `pos > 0`: injects `gate(t, d) * inject_scale * x[t - 1, d]`.
pub const AdjacentInjectionSpec = struct {
    hidden_size: usize,
    block_size: usize,
    residual_scale: f32 = 1.0,
    inject_scale: f32 = 1.0,
    rms_norm_eps: f32 = 1.0e-6,
    apply_rmsnorm: bool = true,
    sigmoid_gate: bool = false,

    pub fn fromDSpineConfig(
        cfg: DSpineConfig,
        residual_scale: f32,
        inject_scale: f32,
        sigmoid_gate: bool,
    ) AdjacentInjectionSpec {
        return .{
            .hidden_size = cfg.hidden_size,
            .block_size = cfg.block_size,
            .residual_scale = residual_scale,
            .inject_scale = inject_scale,
            .rms_norm_eps = cfg.rms_norm_eps,
            .apply_rmsnorm = true,
            .sigmoid_gate = sigmoid_gate,
        };
    }

    pub fn validate(self: AdjacentInjectionSpec) AdjacentInjectionError!void {
        if (self.hidden_size == 0) return error.InvalidHiddenSize;
        if (self.block_size == 0) return error.InvalidBlockSize;
        if (!std.math.isFinite(self.residual_scale)) return error.InvalidResidualScale;
        if (!std.math.isFinite(self.inject_scale)) return error.InvalidInjectScale;
        if (!std.math.isFinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0) return error.InvalidEps;
    }
};

pub fn evalSigmoidF32(x: f32) f32 {
    if (x >= 80.0) return 1.0;
    if (x <= -80.0) return 0.0;
    return 1.0 / (1.0 + @exp(-x));
}

pub fn blockSpanForRow(row: usize, seq_len: usize, block_size: usize) BlockSpan {
    if (seq_len == 0 or block_size == 0 or row >= seq_len) {
        return .{
            .block_idx = 0,
            .pos_in_block = 0,
            .block_start = 0,
            .block_end = 0,
            .has_prev = false,
        };
    }
    const block_idx = row / block_size;
    const pos = row % block_size;
    const start = block_idx * block_size;
    const end = @min(start +| block_size, seq_len);
    return .{
        .block_idx = block_idx,
        .pos_in_block = pos,
        .block_start = start,
        .block_end = end,
        .has_prev = (block_size > 1 and pos > 0),
    };
}

fn slicesOverlap(a: []const f32, b: []const f32) bool {
    if (a.len == 0 or b.len == 0) return false;
    const a_start = @intFromPtr(a.ptr);
    const b_start = @intFromPtr(b.ptr);
    const a_end = a_start + a.len * @sizeOf(f32);
    const b_end = b_start + b.len * @sizeOf(f32);
    return a_start < b_end and b_start < a_end;
}

fn validateAdjacentBuffers(
    adj: AdjacentInjectionSpec,
    seq_len: usize,
    x: []const f32,
    residual: []f32,
    out: []f32,
    gate: AdjacentGate,
    norm_weight: ?[]const f32,
) AdjacentInjectionError!usize {
    try adj.validate();
    const total = std.math.mul(usize, seq_len, adj.hidden_size) catch return error.BufferLengthMismatch;
    if (x.len != total or residual.len != total or out.len != total) {
        return error.BufferLengthMismatch;
    }
    if (norm_weight) |nw| {
        if (nw.len != adj.hidden_size) return error.InvalidNormWeightLength;
    }
    const expected_gate_len: usize = switch (gate.layout) {
        .none => 0,
        .scalar => 1,
        .per_channel => adj.hidden_size,
        .per_token => seq_len,
        .per_token_channel => total,
    };
    if (gate.values.len != expected_gate_len) return error.InvalidGateShape;
    // Reject x overlap with residual or out so row-by-row writes cannot clobber x[t - 1] reads.
    if (slicesOverlap(x, residual) or slicesOverlap(x, out)) {
        return error.InvalidBufferAliasing;
    }
    // Allow exact aliasing (residual.ptr == out.ptr) for in-place updates; reject partial overlap.
    if (residual.ptr != out.ptr and slicesOverlap(residual, out)) {
        return error.InvalidBufferAliasing;
    }
    // Reject gate overlap with either out or residual so in-place writes cannot clobber gate reads.
    if (gate.layout != .none and (slicesOverlap(gate.values, out) or slicesOverlap(gate.values, residual))) {
        return error.InvalidBufferAliasing;
    }
    // Reject norm_weight overlap with residual or out so writes cannot corrupt RMSNorm weights.
    if (norm_weight) |nw| {
        if (slicesOverlap(nw, residual) or slicesOverlap(nw, out)) {
            return error.InvalidBufferAliasing;
        }
    }
    return total;
}

/// Fused single-pass DSpine adjacent-token hidden-state injection + residual scaling
/// + optional RMSNorm. Updates `residual` in-place and writes `out`.
/// Zero-alloc; read-only inputs (`x`, `gate.values`, `norm_weight`) must not overlap
/// `residual` or `out`, and `residual` and `out` must be disjoint or identical (exact alias).
pub fn applyAdjacentInjectionFused(
    adj: AdjacentInjectionSpec,
    seq_len: usize,
    x: []const f32,
    residual: []f32,
    out: []f32,
    gate: AdjacentGate,
    norm_weight: ?[]const f32,
) AdjacentInjectionError!void {
    _ = try validateAdjacentBuffers(adj, seq_len, x, residual, out, gate, norm_weight);
    if (seq_len == 0) return;

    const h = adj.hidden_size;
    const h_f: f32 = @floatFromInt(h);
    for (0..seq_len) |row| {
        const span = blockSpanForRow(row, seq_len, adj.block_size);
        const row_off = row * h;
        const prev_off = if (span.has_prev) (row - 1) * h else row_off;

        var sq: f32 = 0.0;
        for (0..h) |d| {
            const cur = x[row_off + d];
            const base_r = residual[row_off + d] * adj.residual_scale + cur;
            const inj: f32 = if (span.has_prev)
                gate.valueAt(row, d, h, adj.sigmoid_gate) * adj.inject_scale * x[prev_off + d]
            else
                0.0;
            const r = base_r + inj;
            residual[row_off + d] = r;
            if (adj.apply_rmsnorm) {
                sq += r * r;
            } else {
                out[row_off + d] = r;
            }
        }
        if (adj.apply_rmsnorm) {
            const inv_rms = 1.0 / @sqrt(sq / h_f + adj.rms_norm_eps);
            for (0..h) |d| {
                const w: f32 = if (norm_weight) |nw| nw[d] else 1.0;
                out[row_off + d] = (residual[row_off + d] * inv_rms) * w;
            }
        }
    }
}

/// Unfused two-pass reference oracle for `applyAdjacentInjectionFused`.
/// Pass 1 writes injected residuals into a temporary buffer and `residual`.
/// Pass 2 applies RMSNorm (or copies verbatim when `apply_rmsnorm == false`) into `out`.
pub fn applyAdjacentInjectionUnfusedRef(
    allocator: std.mem.Allocator,
    adj: AdjacentInjectionSpec,
    seq_len: usize,
    x: []const f32,
    residual: []f32,
    out: []f32,
    gate: AdjacentGate,
    norm_weight: ?[]const f32,
) (AdjacentInjectionError || error{OutOfMemory})!void {
    const total = try validateAdjacentBuffers(adj, seq_len, x, residual, out, gate, norm_weight);
    if (seq_len == 0) return;

    const tmp = try allocator.alloc(f32, total);
    defer allocator.free(tmp);

    const h = adj.hidden_size;
    // Pass 1: residual scaling + gated adjacent-token injection.
    for (0..seq_len) |row| {
        const span = blockSpanForRow(row, seq_len, adj.block_size);
        const row_off = row * h;
        const prev_off = if (span.has_prev) (row - 1) * h else row_off;
        for (0..h) |d| {
            const cur = x[row_off + d];
            const base_r = residual[row_off + d] * adj.residual_scale + cur;
            const inj: f32 = if (span.has_prev)
                gate.valueAt(row, d, h, adj.sigmoid_gate) * adj.inject_scale * x[prev_off + d]
            else
                0.0;
            const r = base_r + inj;
            residual[row_off + d] = r;
            tmp[row_off + d] = r;
        }
    }

    // Pass 2: optional RMSNorm from intermediate buffer.
    if (!adj.apply_rmsnorm) {
        @memcpy(out, tmp);
        return;
    }
    const h_f: f32 = @floatFromInt(h);
    for (0..seq_len) |row| {
        const row_off = row * h;
        var sq: f32 = 0.0;
        for (0..h) |d| {
            const r = tmp[row_off + d];
            sq += r * r;
        }
        const inv_rms = 1.0 / @sqrt(sq / h_f + adj.rms_norm_eps);
        for (0..h) |d| {
            const w: f32 = if (norm_weight) |nw| nw[d] else 1.0;
            out[row_off + d] = (tmp[row_off + d] * inv_rms) * w;
        }
    }
}

test "dspine parses v1/v2 configs, validates bounds, and builds linear/spine masks" {
    const v1 = try DSpineConfig.parseJson(std.testing.allocator,
        \\{
        \\  "model_type": "dspine_drafter",
        \\  "hidden_size": 2048,
        \\  "intermediate_size": 6144,
        \\  "num_hidden_layers": 3,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 128,
        \\  "vocab_size": 32000,
        \\  "target_layer_ids": [4, 12, 20],
        \\  "mask_token_id": 31999
        \\}
    );
    try std.testing.expectEqual(DSpineVersion.v1, v1.version);
    try std.testing.expectEqual(@as(u32, 8), v1.block_size);
    try std.testing.expectEqual(@as(u32, 1), v1.spine_width);
    try std.testing.expect(!v1.use_context_kv);
    try v1.validate(32, 32000);
    const m_lin = try v1.buildBlockMask(3, false);
    try std.testing.expectEqual(@as(u32, 4), m_lin.m_tokens);
    try std.testing.expectEqual(@as(u32, 0), m_lin.mode_flags & abi.HIX2_SPEC_MASK_FLAG_TREE);

    const v2 = try DSpineConfig.parseJson(std.testing.allocator,
        \\{
        \\  "model_type": "dspine2_drafter",
        \\  "vocab_size": 151936,
        \\  "dspine2_config": {
        \\    "hidden_size": 3072,
        \\    "intermediate_size": 8192,
        \\    "num_hidden_layers": 5,
        \\    "num_attention_heads": 24,
        \\    "num_key_value_heads": 4,
        \\    "head_dim": 128,
        \\    "block_size": 16,
        \\    "spine_width": 2,
        \\    "target_layers": [3, 9, 15, 21, 27],
        \\    "mask_token_id": 151643
        \\  }
        \\}
    );
    try std.testing.expectEqual(DSpineVersion.v2, v2.version);
    try std.testing.expectEqual(@as(u32, 16), v2.block_size);
    try std.testing.expectEqual(@as(u32, 2), v2.spine_width);
    try std.testing.expect(v2.use_context_kv);
    try v2.validate(40, 151936);
    const m_tree = try v2.buildBlockMask(3, true);
    try std.testing.expectEqual(@as(u32, 7), m_tree.m_tokens); // root + 3*2 spine nodes
    try std.testing.expectEqual(@as(u32, 3), m_tree.depth_max);
    try std.testing.expect((m_tree.mode_flags & abi.HIX2_SPEC_MASK_FLAG_TREE) != 0);
    try std.testing.expect((m_tree.mode_flags & abi.HIX2_SPEC_MASK_FLAG_BANK_NODE) != 0);

    try std.testing.expectError(error.DSpineTargetLayerOutOfRange, v2.validate(20, 151936));
    var bad_blk = v2;
    bad_blk.block_size = MAX_DSPINE_BLOCK + 1;
    try std.testing.expectError(error.InvalidDSpineBlockSize, bad_blk.validate(40, 151936));
    var bad_mask = v2;
    bad_mask.mask_token_id = 151936;
    try std.testing.expectError(error.InvalidDSpineMaskTokenId, bad_mask.validate(40, 151936));

    const vram_v1 = try v1.estimateVramBytes(8192, 2);
    const vram_v2 = try v2.estimateVramBytes(8192, 2);
    try std.testing.expect(vram_v2 > vram_v1);
}

test "dspine zero-sync verify/rollback plan, patching, and end-to-end simulation" {
    const base_va: u64 = 0x10000;
    var mem: [2048]u8 = @splat(0);
    var rb_plan = rollback_core.RollbackPlan{};
    try rb_plan.add(.kv, base_va + 0, base_va + 256, 64, 64, false);
    try rb_plan.add(.gdn, base_va + 64, base_va + 512, 64, 64, false);
    @memset(mem[256 + 2 * 64 ..][0..64], 0xAB); // bank 2 KV
    @memset(mem[512 + 2 * 64 ..][0..64], 0xCD); // bank 2 GDN

    const cfg_lin = DSpineConfig{
        .version = .v1,
        .vocab_size = 4,
        .block_size = 8,
        .spine_width = 1,
        .use_context_kv = false,
        .num_target_layers = 1,
        .target_layer_ids = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    };

    // Unaligned decision VA must be rejected.
    try std.testing.expectError(error.UnalignedDecisionBuffer, buildZeroSyncVerifyPlan(.{
        .cfg = cfg_lin,
        .active_k = 2,
        .anchor_tok = 0,
        .num_banks = 4,
        .target_logits_va = 0x20000,
        .draft_tokens_va = 0x21000,
        .out_decision_va = 0x22004,
        .rollback_entries_va = 0x23000,
        .rollback_plan = rb_plan,
        .vocab_size = 4,
    }));

    const plan = try buildZeroSyncVerifyPlan(.{
        .cfg = cfg_lin,
        .active_k = 2,
        .anchor_tok = 1,
        .seed = 0x1234_5678_9ABC_DEF0,
        .base_bank = 0,
        .num_banks = 4,
        .target_logits_va = 0x20000,
        .draft_tokens_va = 0x21000,
        .out_decision_va = 0x22000,
        .rollback_entries_va = 0x23000,
        .rollback_plan = rb_plan,
        .vocab_size = 4,
    });

    // Graph-patch verify + rollback descriptors in place.
    var ka: [256]u8 align(16) = @splat(0);
    const v_slots = patch_table.verifyDescPatchSlots(0, 0);
    const r_slot = patch_table.rollbackDescPatchSlot(128, 0);
    const slots = v_slots ++ [_]@import("../hal/aql_graph.zig").PatchSlot{r_slot};
    plan.applyPatch(&ka, &slots);
    const vdesc_patched: *const abi.Hix2SpecVerifyDesc = @ptrCast(@alignCast(&ka[0]));
    const rdesc_patched: *const abi.Hix2SpecRollbackDesc = @ptrCast(@alignCast(&ka[128]));
    try std.testing.expectEqual(@as(u32, 1), vdesc_patched.anchor_tok);
    try std.testing.expectEqual(@as(u32, 2), vdesc_patched.active_k);
    try std.testing.expectEqual(@as(u32, 0), rdesc_patched.fallback_bank);

    // Greedy linear zero-sync step: accept 2/2 -> bank 2 restored into live buffers.
    var ctrl = depth_controller.DepthController.init(7, 8, 0.72, 4, 2, 2);
    const draft_toks = [_]u32{ 2, 3 };
    const target_rows = [_]f32{
        0, 0, 9, 0, // pred 2 (accept)
        0, 0, 0, 9, // pred 3 (accept)
        0, 8, 0, 0, // bonus 1
    };
    const res = try simulateZeroSyncStep(
        std.testing.allocator,
        &plan,
        &ctrl,
        &draft_toks,
        null,
        null,
        &target_rows,
        &mem,
        base_va,
    );
    try std.testing.expect(res.view.ok);
    try std.testing.expect(res.view.all_accepted);
    try std.testing.expectEqual(@as(u32, 2), res.view.n_accepted);
    try std.testing.expectEqual(@as(u32, 1), res.view.bonus_or_fix_tok);
    try std.testing.expectEqual(@as(u32, 2), res.view.commit_bank_idx);
    try std.testing.expectEqual(@as(u32, 2), res.restored_entries);
    try std.testing.expectEqual(@as(u8, 0xAB), mem[0]);
    try std.testing.expectEqual(@as(u8, 0xCD), mem[64]);
    try std.testing.expectEqual(@as(u32, 1), ctrl.sched.verify_steps);

    // Stochastic Philox zero-sync step on DSpine2 spine tree.
    const cfg_tree = DSpineConfig{
        .version = .v2,
        .vocab_size = 4,
        .block_size = 8,
        .spine_width = 2,
        .use_context_kv = true,
        .num_target_layers = 1,
        .target_layer_ids = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    };
    const tree_plan = try buildZeroSyncVerifyPlan(.{
        .cfg = cfg_tree,
        .active_k = 1,
        .anchor_tok = 0,
        .seed = 42,
        .base_bank = 1,
        .num_banks = 4,
        .bank_by_node = true,
        .target_logits_va = 0x20000,
        .draft_logits_va = 0x20800,
        .draft_tokens_va = 0x21000,
        .block_mask_va = 0x21800,
        .out_decision_va = 0x22000,
        .rollback_entries_va = 0x23000,
        .rollback_plan = rb_plan,
        .vocab_size = 4,
        .temperature = 1.0,
    });
    const d_tree_logits = [_]f32{ 0, 5, 0, 0, 0, 0, 5, 0 };
    const t_tree_logits = [_]f32{ 0, 5, 0, 0, 0, 0, 0, 5, 5, 0, 0, 0 };
    const tres = try simulateZeroSyncStep(
        std.testing.allocator,
        &tree_plan,
        &ctrl,
        &[_]u32{ 1, 2 },
        &d_tree_logits,
        null,
        &t_tree_logits,
        &mem,
        base_va,
    );
    try std.testing.expect(tres.view.ok);
    try std.testing.expect(tres.view.tree_mode);
    try std.testing.expect(tres.view.stochastic);
    try std.testing.expectEqual(@as(u32, 2), tres.restored_entries);

    // Invalid GPU decision must NOT trigger rollback or corrupt DepthController.
    const steps_before = ctrl.sched.verify_steps;
    const bad = observeGpuDecision(&ctrl, .{
        .n_accepted = 1,
        .bonus_or_fix_tok = 9,
        .commit_bank_idx = 3,
        .flags = abi.HIX2_SPEC_DEC_INVALID_INPUT,
    }, 2);
    try std.testing.expect(!bad.ok);
    try std.testing.expectEqual(steps_before, ctrl.sched.verify_steps);

    // Regression (PRRT_kwDOWFp85c7JmEKn): tree plan with block_mask_va == 0 must be rejected.
    try std.testing.expectError(error.NullBlockMaskVa, buildZeroSyncVerifyPlan(.{
        .cfg = cfg_tree,
        .active_k = 1,
        .anchor_tok = 0,
        .seed = 42,
        .base_bank = 1,
        .num_banks = 4,
        .bank_by_node = true,
        .target_logits_va = 0x20000,
        .draft_logits_va = 0x20800,
        .draft_tokens_va = 0x21000,
        .block_mask_va = 0,
        .out_decision_va = 0x22000,
        .rollback_entries_va = 0x23000,
        .rollback_plan = rb_plan,
        .vocab_size = 4,
        .temperature = 1.0,
    }));

    // Regression (PRRT_kwDOWFp85c7JmEKt): wide spine tree exceeding 64-node mask capacity must fail fast.
    const cfg_wide = DSpineConfig{
        .version = .v2,
        .vocab_size = 4,
        .block_size = 32,
        .spine_width = 8,
        .use_context_kv = true,
        .num_target_layers = 1,
        .target_layer_ids = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    };
    const m_fit = try cfg_wide.buildBlockMask(7, true); // 1 + 7*8 = 57 <= 64
    try std.testing.expectEqual(@as(u32, 57), m_fit.m_tokens);
    try std.testing.expectEqual(@as(u32, 7), m_fit.depth_max);
    try std.testing.expectError(error.TreeMaskCapacityExceeded, cfg_wide.buildBlockMask(8, true)); // 1 + 8*8 = 65 > 64
    try std.testing.expectError(error.TreeMaskCapacityExceeded, buildZeroSyncVerifyPlan(.{
        .cfg = cfg_wide,
        .active_k = 31,
        .anchor_tok = 0,
        .num_banks = 4,
        .target_logits_va = 0x20000,
        .draft_tokens_va = 0x21000,
        .block_mask_va = 0x21800,
        .out_decision_va = 0x22000,
        .rollback_entries_va = 0x23000,
        .rollback_plan = rb_plan,
        .vocab_size = 4,
    }));
}

test "dspine detects v2 from dspine2_config.json and bounds-checks target_layers" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "dspine2_config.json",
        .data =
        \\{
        \\  "hidden_size": 2048,
        \\  "intermediate_size": 6144,
        \\  "num_hidden_layers": 4,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 128,
        \\  "vocab_size": 32000,
        \\  "target_layers": [1, 4294967296, 5, -2]
        \\}
        ,
    });
    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);
    const detected = (try DSpineConfig.detectInDir(std.testing.allocator, std.testing.io, dir_path)).?;
    try std.testing.expectEqual(DSpineVersion.v2, detected.version);
    try std.testing.expectEqual(@as(u32, 16), detected.block_size);
    try std.testing.expectEqual(@as(u32, 2), detected.spine_width);
    try std.testing.expect(detected.use_context_kv);
    try std.testing.expectEqual(@as(u32, 2), detected.num_target_layers);
    try std.testing.expectEqual(@as(u32, 1), detected.target_layer_ids[0]);
    try std.testing.expectEqual(@as(u32, 5), detected.target_layer_ids[1]);
}

test "dspine rejects stochastic plans with active_k > 0 and zero draft_logits_va" {
    const base_va: u64 = 0x10000;
    var rb_plan = rollback_core.RollbackPlan{};
    try rb_plan.add(.kv, base_va + 0, base_va + 256, 64, 64, false);
    const cfg = DSpineConfig{
        .version = .v1,
        .vocab_size = 4,
        .block_size = 8,
        .spine_width = 1,
        .use_context_kv = false,
        .num_target_layers = 1,
        .target_layer_ids = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    };

    try std.testing.expectError(error.MissingDraftLogits, buildZeroSyncVerifyPlan(.{
        .cfg = cfg,
        .active_k = 2,
        .anchor_tok = 0,
        .num_banks = 4,
        .target_logits_va = 0x20000,
        .draft_logits_va = 0,
        .draft_tokens_va = 0x21000,
        .out_decision_va = 0x22000,
        .rollback_entries_va = 0x23000,
        .rollback_plan = rb_plan,
        .vocab_size = 4,
        .temperature = 0.8,
    }));

    try std.testing.expectError(error.MissingDraftLogits, buildZeroSyncVerifyPlan(.{
        .cfg = cfg,
        .active_k = 1,
        .anchor_tok = 0,
        .num_banks = 4,
        .target_logits_va = 0x20000,
        .draft_logits_va = 0,
        .draft_tokens_va = 0x21000,
        .out_decision_va = 0x22000,
        .rollback_entries_va = 0x23000,
        .rollback_plan = rb_plan,
        .vocab_size = 4,
        .flags = abi.HIX2_SPEC_FLAG_STOCHASTIC,
    }));

    // active_k == 0 requires no draft logits even when stochastic.
    _ = try buildZeroSyncVerifyPlan(.{
        .cfg = cfg,
        .active_k = 0,
        .anchor_tok = 0,
        .num_banks = 4,
        .target_logits_va = 0x20000,
        .draft_logits_va = 0,
        .out_decision_va = 0x22000,
        .rollback_entries_va = 0x23000,
        .rollback_plan = rb_plan,
        .vocab_size = 4,
        .temperature = 0.8,
    });

    // Overflow checks in estimateVramBytes (2 * kv_dim and final 4096-byte alignForward).
    const ovf_cfg = DSpineConfig{
        .version = .v2,
        .block_size = 16,
        .hidden_size = 2048,
        .num_hidden_layers = 1,
        .num_key_value_heads = std.math.maxInt(u32),
        .head_dim = std.math.maxInt(u32),
        .sliding_window = 1,
        .use_context_kv = true,
        .num_target_layers = 1,
        .target_layer_ids = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    };
    try std.testing.expectError(error.ArithmeticOverflow, ovf_cfg.estimateVramBytes(1, 2));

    // Regression (PRRT_kwDOWFp85c7Jn9rJ): reject target_layer_ids / target_layers > MAX_DSPINE_TARGET_LAYERS.
    try std.testing.expectError(error.InvalidDSpineTargetLayers, DSpineConfig.parseJson(std.testing.allocator,
        \\{"target_layer_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8]}
    ));
    try std.testing.expectError(error.InvalidDSpineTargetLayers, DSpineConfig.parseJson(std.testing.allocator,
        \\{"dspine2_config": {"target_layers": [0, 1, 2, 3, 4, 5, 6, 7, 8]}}
    ));
}

fn expectF32SlicesBitEqual(expected: []const f32, actual: []const f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |e, a| {
        try std.testing.expectEqual(@as(u32, @bitCast(e)), @as(u32, @bitCast(a)));
    }
}

test "dspine adjacent-token injection matches unfused two-pass reference bit-for-bit" {
    const allocator = std.testing.allocator;
    const seq_len: usize = 11; // tail partial block with block_size = 4: [0..4), [4..8), [8..11)
    const hidden_size: usize = 6;
    const total = seq_len * hidden_size;

    const x = try allocator.alloc(f32, total);
    defer allocator.free(x);
    const resid_init = try allocator.alloc(f32, total);
    defer allocator.free(resid_init);
    const resid_fused = try allocator.alloc(f32, total);
    defer allocator.free(resid_fused);
    const resid_ref = try allocator.alloc(f32, total);
    defer allocator.free(resid_ref);
    const out_fused = try allocator.alloc(f32, total);
    defer allocator.free(out_fused);
    const out_ref = try allocator.alloc(f32, total);
    defer allocator.free(out_ref);
    const nw = [_]f32{ 0.9, 1.1, 0.75, 1.25, 1.0, 0.85 };

    for (0..total) |i| {
        const fi: f32 = @floatFromInt(@as(i32, @intCast(i % 13)) - 6);
        x[i] = fi * 0.25 + 0.125;
        resid_init[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3))) * 0.5;
    }

    const g_scalar = [_]f32{0.65};
    const g_ch = [_]f32{ -1.2, 0.0, 0.5, 1.8, -0.3, 2.5 };
    const g_tok = [_]f32{ -100.0, -0.5, 0.2, 1.0, 100.0, 0.7, -0.1, 0.4, 0.8, -2.0, 0.3 };
    const g_full = try allocator.alloc(f32, total);
    defer allocator.free(g_full);
    for (0..total) |i| g_full[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.35;

    const gates = [_]AdjacentGate{
        .{ .layout = .none, .values = &.{} },
        .{ .layout = .scalar, .values = &g_scalar },
        .{ .layout = .per_channel, .values = &g_ch },
        .{ .layout = .per_token, .values = &g_tok },
        .{ .layout = .per_token_channel, .values = g_full },
    };

    for (gates) |g| {
        for ([_]bool{ false, true }) |sig| {
            for ([_]bool{ false, true }) |do_norm| {
                const adj = AdjacentInjectionSpec{
                    .hidden_size = hidden_size,
                    .block_size = 4,
                    .residual_scale = 0.75,
                    .inject_scale = 1.25,
                    .rms_norm_eps = 1.0e-5,
                    .apply_rmsnorm = do_norm,
                    .sigmoid_gate = sig,
                };
                @memcpy(resid_fused, resid_init);
                @memcpy(resid_ref, resid_init);
                @memset(out_fused, -999.0);
                @memset(out_ref, -999.0);

                const w_opt: ?[]const f32 = if (do_norm) &nw else null;
                try applyAdjacentInjectionFused(adj, seq_len, x, resid_fused, out_fused, g, w_opt);
                try applyAdjacentInjectionUnfusedRef(allocator, adj, seq_len, x, resid_ref, out_ref, g, w_opt);

                try expectF32SlicesBitEqual(resid_ref, resid_fused);
                try expectF32SlicesBitEqual(out_ref, out_fused);

                // Row 8 is the start of the tail partial block [8..11): must NOT inject row 7.
                const span8 = blockSpanForRow(8, seq_len, 4);
                try std.testing.expectEqual(@as(usize, 2), span8.block_idx);
                try std.testing.expectEqual(@as(usize, 0), span8.pos_in_block);
                try std.testing.expectEqual(@as(usize, 8), span8.block_start);
                try std.testing.expectEqual(@as(usize, 11), span8.block_end);
                try std.testing.expect(!span8.has_prev);
                for (0..hidden_size) |d| {
                    const expected_r = resid_init[8 * hidden_size + d] * 0.75 + x[8 * hidden_size + d];
                    try std.testing.expectEqual(@as(u32, @bitCast(expected_r)), @as(u32, @bitCast(resid_fused[8 * hidden_size + d])));
                }
            }
        }
    }

    // Also verify sigmoid saturation produces strictly finite outputs.
    try std.testing.expectEqual(@as(f32, 1.0), evalSigmoidF32(100.0));
    try std.testing.expectEqual(@as(f32, 0.0), evalSigmoidF32(-100.0));
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), evalSigmoidF32(0.0), 1e-6);
}

test "dspine adjacent-token injection boundary handling, residual scaling, and validation" {
    const allocator = std.testing.allocator;

    // 1. seq_len == 0 is a clean no-op with zero allocations.
    const adj_empty = AdjacentInjectionSpec{ .hidden_size = 4, .block_size = 4 };
    try applyAdjacentInjectionFused(adj_empty, 0, &.{}, &.{}, &.{}, .{}, null);
    try applyAdjacentInjectionUnfusedRef(allocator, adj_empty, 0, &.{}, &.{}, &.{}, .{}, null);

    // 2. block_size == 1 never injects predecessor across rows.
    const x1 = [_]f32{ 1.0, 2.0, 10.0, 20.0, 100.0, 200.0 };
    var r1_fused = [_]f32{ 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var r1_ref = r1_fused;
    var o1_fused: [6]f32 = @splat(0.0);
    var o1_ref: [6]f32 = @splat(0.0);
    const adj_b1 = AdjacentInjectionSpec{
        .hidden_size = 2,
        .block_size = 1,
        .residual_scale = 0.5,
        .inject_scale = 9.0,
        .apply_rmsnorm = false,
    };
    try applyAdjacentInjectionFused(adj_b1, 3, &x1, &r1_fused, &o1_fused, .{}, null);
    try applyAdjacentInjectionUnfusedRef(allocator, adj_b1, 3, &x1, &r1_ref, &o1_ref, .{}, null);
    try expectF32SlicesBitEqual(&r1_ref, &r1_fused);
    try expectF32SlicesBitEqual(&o1_ref, &o1_fused);
    // Exact check: r = resid * 0.5 + x (inject_scale ignored because block_size == 1).
    try expectF32SlicesBitEqual(&[_]f32{ 2.5, 4.0, 12.5, 23.0, 103.5, 204.0 }, &r1_fused);

    // 3. residual_scale == 0.0 drops prior residual cleanly while preserving injection inside block.
    var r0_fused = [_]f32{ 99.0, -99.0, 99.0, -99.0 };
    var r0_ref = r0_fused;
    var o0_fused: [4]f32 = @splat(0.0);
    var o0_ref: [4]f32 = @splat(0.0);
    const adj_r0 = AdjacentInjectionSpec{
        .hidden_size = 2,
        .block_size = 2,
        .residual_scale = 0.0,
        .inject_scale = 2.0,
        .apply_rmsnorm = false,
    };
    try applyAdjacentInjectionFused(adj_r0, 2, x1[0..4], &r0_fused, &o0_fused, .{}, null);
    try applyAdjacentInjectionUnfusedRef(allocator, adj_r0, 2, x1[0..4], &r0_ref, &o0_ref, .{}, null);
    try expectF32SlicesBitEqual(&r0_ref, &r0_fused);
    try expectF32SlicesBitEqual(&[_]f32{ 1.0, 2.0, 12.0, 24.0 }, &r0_fused);

    // 4. fromDSpineConfig propagates geometry and eps.
    const dcfg = DSpineConfig{ .hidden_size = 128, .block_size = 16, .rms_norm_eps = 1.0e-5 };
    const from_cfg = AdjacentInjectionSpec.fromDSpineConfig(dcfg, 0.5, 0.25, true);
    try std.testing.expectEqual(@as(usize, 128), from_cfg.hidden_size);
    try std.testing.expectEqual(@as(usize, 16), from_cfg.block_size);
    try std.testing.expectEqual(@as(f32, 1.0e-5), from_cfg.rms_norm_eps);
    try std.testing.expect(from_cfg.sigmoid_gate);
    try from_cfg.validate();

    // 5. Validation errors.
    var dummy_out: [4]f32 = @splat(0.0);
    var dummy_r: [4]f32 = @splat(0.0);
    try std.testing.expectError(error.InvalidHiddenSize, (AdjacentInjectionSpec{ .hidden_size = 0, .block_size = 2 }).validate());
    try std.testing.expectError(error.InvalidBlockSize, (AdjacentInjectionSpec{ .hidden_size = 2, .block_size = 0 }).validate());
    try std.testing.expectError(error.InvalidResidualScale, (AdjacentInjectionSpec{ .hidden_size = 2, .block_size = 2, .residual_scale = std.math.nan(f32) }).validate());
    try std.testing.expectError(error.InvalidInjectScale, (AdjacentInjectionSpec{ .hidden_size = 2, .block_size = 2, .inject_scale = std.math.inf(f32) }).validate());
    try std.testing.expectError(error.InvalidEps, (AdjacentInjectionSpec{ .hidden_size = 2, .block_size = 2, .rms_norm_eps = -1e-6 }).validate());
    try std.testing.expectError(error.InvalidEps, (AdjacentInjectionSpec{ .hidden_size = 2, .block_size = 2, .rms_norm_eps = 0.0 }).validate());
    try std.testing.expectError(error.BufferLengthMismatch, applyAdjacentInjectionFused(adj_r0, 2, x1[0..2], &dummy_r, &dummy_out, .{}, null));
    try std.testing.expectError(error.InvalidGateShape, applyAdjacentInjectionFused(adj_r0, 2, x1[0..4], &dummy_r, &dummy_out, .{ .layout = .per_channel, .values = &[_]f32{1.0} }, null));
    try std.testing.expectError(error.InvalidNormWeightLength, applyAdjacentInjectionFused(adj_r0, 2, x1[0..4], &dummy_r, &dummy_out, .{}, &[_]f32{1.0}));

    // 6. Aliasing rules: exact residual == out is allowed and matches reference; partial overlap and gate/out overlap are rejected.
    var exact_buf_fused = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var exact_buf_ref = exact_buf_fused;
    const adj_exact = AdjacentInjectionSpec{
        .hidden_size = 2,
        .block_size = 2,
        .residual_scale = 0.5,
        .inject_scale = 1.0,
        .rms_norm_eps = 1.0e-5,
        .apply_rmsnorm = true,
    };
    try applyAdjacentInjectionFused(adj_exact, 2, x1[0..4], &exact_buf_fused, &exact_buf_fused, .{}, null);
    try applyAdjacentInjectionUnfusedRef(allocator, adj_exact, 2, x1[0..4], &exact_buf_ref, &exact_buf_ref, .{}, null);
    try expectF32SlicesBitEqual(&exact_buf_ref, &exact_buf_fused);

    var overlap_buf = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    try std.testing.expectError(
        error.InvalidBufferAliasing,
        applyAdjacentInjectionFused(adj_exact, 2, x1[0..4], overlap_buf[0..4], overlap_buf[2..6], .{}, null),
    );
    try std.testing.expectError(
        error.InvalidBufferAliasing,
        applyAdjacentInjectionUnfusedRef(allocator, adj_exact, 2, x1[0..4], overlap_buf[0..4], overlap_buf[2..6], .{}, null),
    );

    // Gate/out overlap rejected across scalar, per_channel, per_token, and per_token_channel layouts.
    var gate_out_buf = [_]f32{ 0.5, 0.25, 0.75, 1.0 };
    var gate_r = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const overlapping_gates = [_]AdjacentGate{
        .{ .layout = .scalar, .values = gate_out_buf[0..1] },
        .{ .layout = .per_channel, .values = gate_out_buf[0..2] },
        .{ .layout = .per_token, .values = gate_out_buf[0..2] },
        .{ .layout = .per_token_channel, .values = gate_out_buf[0..4] },
    };
    for (overlapping_gates) |og| {
        try std.testing.expectError(
            error.InvalidBufferAliasing,
            applyAdjacentInjectionFused(adj_exact, 2, x1[0..4], &gate_r, &gate_out_buf, og, null),
        );
        try std.testing.expectError(
            error.InvalidBufferAliasing,
            applyAdjacentInjectionUnfusedRef(allocator, adj_exact, 2, x1[0..4], &gate_r, &gate_out_buf, og, null),
        );
    }

    // Gate/residual overlap (with disjoint out) rejected across all non-none gate layouts.
    var gate_res_buf = [_]f32{ 0.5, 0.25, 0.75, 1.0 };
    var gate_disjoint_out: [4]f32 = @splat(0.0);
    const overlapping_res_gates = [_]AdjacentGate{
        .{ .layout = .scalar, .values = gate_res_buf[0..1] },
        .{ .layout = .per_channel, .values = gate_res_buf[0..2] },
        .{ .layout = .per_token, .values = gate_res_buf[0..2] },
        .{ .layout = .per_token_channel, .values = gate_res_buf[0..4] },
    };
    for (overlapping_res_gates) |og| {
        try std.testing.expectError(
            error.InvalidBufferAliasing,
            applyAdjacentInjectionFused(adj_exact, 2, x1[0..4], &gate_res_buf, &gate_disjoint_out, og, null),
        );
        try std.testing.expectError(
            error.InvalidBufferAliasing,
            applyAdjacentInjectionUnfusedRef(allocator, adj_exact, 2, x1[0..4], &gate_res_buf, &gate_disjoint_out, og, null),
        );
    }

    // x overlap with residual or out is rejected for both APIs.
    var x_alias_buf = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var x_disjoint: [4]f32 = @splat(0.0);
    try std.testing.expectError(
        error.InvalidBufferAliasing,
        applyAdjacentInjectionFused(adj_exact, 2, &x_alias_buf, &x_alias_buf, &x_disjoint, .{}, null),
    );
    try std.testing.expectError(
        error.InvalidBufferAliasing,
        applyAdjacentInjectionUnfusedRef(allocator, adj_exact, 2, &x_alias_buf, &x_alias_buf, &x_disjoint, .{}, null),
    );
    try std.testing.expectError(
        error.InvalidBufferAliasing,
        applyAdjacentInjectionFused(adj_exact, 2, &x_alias_buf, &x_disjoint, &x_alias_buf, .{}, null),
    );
    try std.testing.expectError(
        error.InvalidBufferAliasing,
        applyAdjacentInjectionUnfusedRef(allocator, adj_exact, 2, &x_alias_buf, &x_disjoint, &x_alias_buf, .{}, null),
    );

    // norm_weight overlap with residual or out is rejected for both APIs.
    var nw_alias_buf = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var nw_disjoint: [4]f32 = @splat(0.0);
    try std.testing.expectError(
        error.InvalidBufferAliasing,
        applyAdjacentInjectionFused(adj_exact, 2, x1[0..4], &nw_alias_buf, &nw_disjoint, .{}, nw_alias_buf[0..2]),
    );
    try std.testing.expectError(
        error.InvalidBufferAliasing,
        applyAdjacentInjectionUnfusedRef(allocator, adj_exact, 2, x1[0..4], &nw_alias_buf, &nw_disjoint, .{}, nw_alias_buf[0..2]),
    );
    try std.testing.expectError(
        error.InvalidBufferAliasing,
        applyAdjacentInjectionFused(adj_exact, 2, x1[0..4], &nw_disjoint, &nw_alias_buf, .{}, nw_alias_buf[0..2]),
    );
    try std.testing.expectError(
        error.InvalidBufferAliasing,
        applyAdjacentInjectionUnfusedRef(allocator, adj_exact, 2, x1[0..4], &nw_disjoint, &nw_alias_buf, .{}, nw_alias_buf[0..2]),
    );
}
