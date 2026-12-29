//! NVIDIA SoloSpec LoRA adapter & metadata loader.
//! Method & adapter format specification credited to NVIDIA Research (NVlabs/SoloSpec).

const std = @import("std");
const builtin = @import("builtin");
const st = @import("safetensors.zig");

pub const MAX_SOLOSPEC_BLOCK: u32 = 32;
pub const DEFAULT_SOLOSPEC_BLOCK: u32 = 8;
pub const LONG_CTX_CLAMP_THRESHOLD: usize = 131_072;
pub const LONG_CTX_MAX_BLOCK: u32 = 16;
pub const OFFLOAD_MAX_BLOCK: u32 = MAX_SOLOSPEC_BLOCK;
pub const MIN_SNAP_BANKS: usize = 4;
pub const MAX_SNAP_BANKS: usize = 8;
pub const DEFAULT_CARRY_TOPK: u32 = 8;
pub const CARRY_PARTS: usize = 64;
pub const CARRY_TOPK: usize = 8;
pub const MAX_SHARED_ROUTER_EXPERTS: usize = 512;
pub const MAX_SOLOSPEC_MOE_TOPK: u32 = 16;

pub const DEFAULT_MOE_SHARED_ROW_VOTES = [32]f32{
    10.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.5,
    2.0,  1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0,  1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5,
    0.5,  0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
};

pub const SoloSpecMode = enum(u8) {
    two_pass = 0,
    onepass = 1,

    pub fn fromStr(s: []const u8) ?SoloSpecMode {
        if (std.ascii.eqlIgnoreCase(s, "two-pass") or std.ascii.eqlIgnoreCase(s, "two_pass") or std.ascii.eqlIgnoreCase(s, "twopass")) return .two_pass;
        if (std.ascii.eqlIgnoreCase(s, "onepass") or std.ascii.eqlIgnoreCase(s, "one-pass") or std.ascii.eqlIgnoreCase(s, "one_pass")) return .onepass;
        return null;
    }
};

pub const MoeRoutingMode = enum(u8) {
    per_token = 0,
    shared = 1,

    pub fn fromStr(s: []const u8) ?MoeRoutingMode {
        if (std.ascii.eqlIgnoreCase(s, "shared")) return .shared;
        if (std.ascii.eqlIgnoreCase(s, "per_token") or std.ascii.eqlIgnoreCase(s, "per-token") or std.ascii.eqlIgnoreCase(s, "token")) return .per_token;
        return null;
    }
};

pub const PleDraftInputMode = enum(u8) {
    mask = 0,
    top1_carry_or_mask = 1,

    pub fn fromStr(s: []const u8) ?PleDraftInputMode {
        if (std.ascii.eqlIgnoreCase(s, "top1_carry_or_mask")) return .top1_carry_or_mask;
        if (std.ascii.eqlIgnoreCase(s, "mask")) return .mask;
        return null;
    }
};

pub const QsaDraftAttentionMode = enum(u8) {
    bidirectional_block = 0,
    causal = 1,

    pub fn fromStr(s: []const u8) ?QsaDraftAttentionMode {
        if (std.ascii.eqlIgnoreCase(s, "bidirectional_block") or std.ascii.eqlIgnoreCase(s, "bidirectional")) return .bidirectional_block;
        if (std.ascii.eqlIgnoreCase(s, "causal")) return .causal;
        return null;
    }
};

/// Returns true when SoloSpec drafting should enable bidirectional intra-block QSA attention.
pub fn isQsaBidirDraftActive(draft_active: bool, mode: QsaDraftAttentionMode) bool {
    return draft_active and mode == .bidirectional_block;
}

pub fn defaultMoeSharedRowWeights(block_w: usize) [MAX_SOLOSPEC_BLOCK]f32 {
    var out: [MAX_SOLOSPEC_BLOCK]f32 = @splat(0.0);
    const lim = @min(block_w, @as(usize, MAX_SOLOSPEC_BLOCK));
    for (1..lim) |t| {
        const vi = @min(t - 1, DEFAULT_MOE_SHARED_ROW_VOTES.len - 1);
        out[t] = DEFAULT_MOE_SHARED_ROW_VOTES[vi];
    }
    return out;
}

/// Exact host reference of `modeling_solospec.py::_shared_forward` for block-shared MoE draft routing.
pub fn poolSharedMoeDraftRoutingHost(
    allocator: std.mem.Allocator,
    logits: []const f32, // [m_tokens, n_experts]
    m_tokens: usize,
    n_experts: usize,
    top_k: usize,
    row_weights: ?[]const f32,
    norm_topk_prob: bool,
    out_ids: []u32, // [m_tokens, top_k]
    out_wts: []f32, // [m_tokens, top_k]
) !void {
    if (m_tokens == 0 or n_experts == 0 or top_k == 0 or top_k > n_experts) return error.InvalidShape;
    if (logits.len < m_tokens * n_experts or out_ids.len < m_tokens * top_k or out_wts.len < m_tokens * top_k) return error.InvalidShape;

    const probs = try allocator.alloc(f32, m_tokens * n_experts);
    defer allocator.free(probs);
    const pooled = try allocator.alloc(f32, n_experts);
    defer allocator.free(pooled);
    @memset(pooled, 0.0);

    const def_votes = defaultMoeSharedRowWeights(m_tokens);
    for (0..m_tokens) |t| {
        const row = logits[t * n_experts ..][0..n_experts];
        const prow = probs[t * n_experts ..][0..n_experts];
        var mx: f32 = -std.math.inf(f32);
        for (row) |v| {
            if (v > mx) mx = v;
        }
        var sum_e: f64 = 0.0;
        for (row, 0..) |v, ei| {
            const e: f32 = @exp(v - mx);
            prow[ei] = e;
            sum_e += e;
        }
        const inv: f32 = if (sum_e > 0.0) @floatCast(1.0 / sum_e) else 0.0;
        const vote: f32 = if (row_weights) |rw| (if (t < rw.len) rw[t] else 0.0) else def_votes[t];
        for (0..n_experts) |ei| {
            const p = prow[ei] * inv;
            prow[ei] = p;
            pooled[ei] += p * vote;
        }
    }

    const picked = try allocator.alloc(u32, top_k);
    defer allocator.free(picked);
    const used = try allocator.alloc(bool, n_experts);
    defer allocator.free(used);
    @memset(used, false);
    for (0..top_k) |ki| {
        var best_v: f32 = -std.math.inf(f32);
        var best_i: u32 = 0;
        var found = false;
        for (0..n_experts) |ei| {
            if (used[ei]) continue;
            const pv = pooled[ei];
            if (!found or pv > best_v) {
                best_v = pv;
                best_i = @intCast(ei);
                found = true;
            }
        }
        used[best_i] = true;
        picked[ki] = best_i;
    }

    for (0..m_tokens) |t| {
        const prow = probs[t * n_experts ..][0..n_experts];
        var wsum: f32 = 0.0;
        for (0..top_k) |ki| {
            const eid = picked[ki];
            out_ids[t * top_k + ki] = eid;
            const wt = prow[eid];
            out_wts[t * top_k + ki] = wt;
            wsum += wt;
        }
        if (norm_topk_prob) {
            const inv_w = 1.0 / @max(wsum, @as(f32, 1e-9));
            for (0..top_k) |ki| out_wts[t * top_k + ki] *= inv_w;
        }
    }
}

/// Fill PLE draft input token IDs for positions 1..block_w-1 (`dummy_draft_pad[0..k_draft]`):
/// `.top1_carry_or_mask` copies `carry_top1` where carried slots exist and falls back to `mask_token_id`.
pub fn fillPleDraftPad(
    ple_mode: PleDraftInputMode,
    mask_token_id: u32,
    k_draft: usize,
    has_carry: bool,
    carry_len: usize,
    carry_ids: *const [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32,
    out_pad: []u32,
) void {
    std.debug.assert(out_pad.len >= k_draft);
    @memset(out_pad[0..k_draft], mask_token_id);
    if (ple_mode == .top1_carry_or_mask and has_carry) {
        const eff = @min(carry_len, k_draft);
        for (0..eff) |ci| {
            out_pad[ci] = carry_ids[ci * CARRY_TOPK];
        }
    }
}

/// Resolve effective draft MoE active top-k (0 or >= full_topk keeps exact full routing).
pub fn effectiveDraftMoeTopk(full_topk: u32, lossy_topk: u32) u32 {
    if (lossy_topk > 0 and lossy_topk < full_topk) return lossy_topk;
    return full_topk;
}

/// Resolve effective draft MoE active top-k, honoring an explicit CLI lossy override first,
/// then an adapter-configured `moe_top_k`, and otherwise the exact base-model `full_topk`.
pub fn effectiveDraftMoeTopkWithAdapter(full_topk: u32, lossy_topk: u32, adapter_moe_topk: ?u32) u32 {
    if (lossy_topk > 0 and lossy_topk < full_topk) return lossy_topk;
    if (adapter_moe_topk) |ak| {
        if (ak > 0 and ak < full_topk) return ak;
    }
    return full_topk;
}

/// Auto-clamp SoloSpec block size for context length, MoE offload, slot capacity, and remaining room.
pub fn clampBlockSize(
    cfg_block: u32,
    max_room: usize,
    max_chunk: usize,
    ctx_len: usize,
    has_expert_pager: bool,
    min_vram_slots: usize,
    active_moe_topk: u32,
    lossy_topk: u32,
) usize {
    var block_w: usize = @min(@as(usize, cfg_block), @as(usize, MAX_SOLOSPEC_BLOCK));
    if (ctx_len >= LONG_CTX_CLAMP_THRESHOLD) {
        block_w = @min(block_w, @as(usize, LONG_CTX_MAX_BLOCK));
    }
    if (has_expert_pager) {
        block_w = @min(block_w, @as(usize, OFFLOAD_MAX_BLOCK));
        const eff_topk: usize = @max(@as(usize, 1), @as(usize, effectiveDraftMoeTopk(active_moe_topk, lossy_topk)));
        block_w = @min(block_w, min_vram_slots / eff_topk);
    }
    block_w = @min(block_w, @min(max_room, max_chunk));
    return block_w;
}

/// Stride-banked snapshot schedule: maps up to 32-token blocks onto 4..8 GDN/PLE/ring snapshot pools
/// with bounded remainder replay (0..3 tokens when max_banks == 8 and block_w <= 32).
pub const StrideBankSchedule = struct {
    block_w: usize,
    num_banks: usize,
    stride: usize,

    pub fn plan(block_w: usize, min_banks: usize, max_banks: usize) StrideBankSchedule {
        const eff_max: usize = @max(@as(usize, 1), max_banks);
        const eff_min: usize = @max(@as(usize, 1), @min(min_banks, eff_max));
        if (block_w <= 1) {
            return .{ .block_w = block_w, .num_banks = 1, .stride = 1 };
        }
        const stride: usize = @max(@as(usize, 1), (block_w + eff_max - 1) / eff_max);
        const needed: usize = (block_w + stride - 1) / stride;
        const num_banks: usize = @min(eff_max, @max(@min(eff_min, block_w), needed));
        return .{ .block_w = block_w, .num_banks = num_banks, .stride = stride };
    }

    pub fn bankIndexForCommit(self: StrideBankSchedule, commit_n: usize) usize {
        if (self.num_banks <= 1 or self.stride == 0) return 0;
        return @min(self.num_banks - 1, commit_n / self.stride);
    }

    pub fn bankPosOffset(self: StrideBankSchedule, bank_idx: usize) usize {
        const clamped = @min(bank_idx, self.num_banks -| 1);
        return clamped * self.stride;
    }

    pub fn replayLen(self: StrideBankSchedule, commit_n: usize) usize {
        const b = self.bankIndexForCommit(commit_n);
        return commit_n -| self.bankPosOffset(b);
    }

    /// Return the deepest populated bank index (bitmask `valid_mask`) at or before `commit_n`.
    pub fn bestValidBankForCommit(self: StrideBankSchedule, commit_n: usize, valid_mask: u64) usize {
        var best: usize = 0;
        const limit = @min(self.num_banks, @as(usize, 64));
        for (0..limit) |bi| {
            if ((valid_mask & (@as(u64, 1) << @intCast(bi))) == 0) continue;
            if (self.bankPosOffset(bi) <= commit_n) best = bi;
        }
        return best;
    }

    /// Returns the snapshot bank index `1..num_banks-1` captured at `step_idx`, or `null` if
    /// `step_idx` is not an interior bank boundary (bank 0 is the pre-block draft snapshot).
    pub fn bankForStep(self: StrideBankSchedule, step_idx: usize) ?usize {
        if (self.num_banks <= 1 or self.stride == 0 or step_idx == 0 or step_idx >= self.block_w) return null;
        if ((step_idx % self.stride) != 0) return null;
        const bi = step_idx / self.stride;
        if (bi == 0 or bi >= self.num_banks) return null;
        return bi;
    }

    pub fn isBankBoundary(self: StrideBankSchedule, step_idx: usize) bool {
        return self.bankForStep(step_idx) != null;
    }
};

/// Build a capped block-shared expert union across all `[m_tokens, top_k]` draft routing slots.
/// Ranks experts by (resident bonus + occurrence count + total routing weight, tie-break low eid),
/// rewrites `rids`/`rwts` in-place so every slot references only kept experts in `out_uniq[0..kept]`,
/// and renormalizes surviving weights per token.
pub fn buildLossyBlockExpertUnion(
    allocator: std.mem.Allocator,
    rids: []u32,
    rwts: []f32,
    m_tokens: usize,
    top_k: usize,
    n_experts: u32,
    slot_budget: usize,
    resident_mask: ?[]const bool,
    out_uniq: []u32,
) !usize {
    const pairs = m_tokens * top_k;
    if (pairs == 0 or n_experts == 0 or slot_budget == 0 or out_uniq.len == 0) return 0;
    if (rids.len < pairs or rwts.len < pairs) return error.InvalidShape;

    const ne: usize = @intCast(n_experts);
    const counts = try allocator.alloc(u32, ne);
    defer allocator.free(counts);
    @memset(counts, 0);
    const wt_sums = try allocator.alloc(f32, ne);
    defer allocator.free(wt_sums);
    @memset(wt_sums, 0.0);

    for (0..pairs) |pi| {
        const eid = rids[pi];
        if (eid < n_experts) {
            counts[eid] += 1;
            wt_sums[eid] += @max(@as(f32, 0.0), rwts[pi]);
        }
    }

    const Cand = struct { eid: u32, resident: bool, count: u32, wt: f32 };
    var cands: std.ArrayList(Cand) = .empty;
    defer cands.deinit(allocator);
    for (0..ne) |ei| {
        if (counts[ei] == 0) continue;
        const is_res = if (resident_mask) |rm| (ei < rm.len and rm[ei]) else false;
        try cands.append(allocator, .{
            .eid = @intCast(ei),
            .resident = is_res,
            .count = counts[ei],
            .wt = wt_sums[ei],
        });
    }
    if (cands.items.len == 0) return 0;

    std.sort.block(Cand, cands.items, {}, struct {
        fn lessThan(_: void, a: Cand, b: Cand) bool {
            if (a.resident != b.resident) return a.resident;
            if (a.count != b.count) return a.count > b.count;
            if (a.wt != b.wt) return a.wt > b.wt;
            return a.eid < b.eid;
        }
    }.lessThan);

    const cap = @min(cands.items.len, @min(slot_budget, out_uniq.len));
    const kept = try allocator.alloc(bool, ne);
    defer allocator.free(kept);
    @memset(kept, false);
    for (0..cap) |ci| {
        out_uniq[ci] = cands.items[ci].eid;
        kept[cands.items[ci].eid] = true;
    }

    const fallback_eid = out_uniq[0];
    for (0..m_tokens) |t| {
        const base = t * top_k;
        var orig_sum: f32 = 0.0;
        var kept_sum: f32 = 0.0;
        for (0..top_k) |k| {
            const w = @max(@as(f32, 0.0), rwts[base + k]);
            orig_sum += w;
            const eid = rids[base + k];
            if (eid < n_experts and kept[eid]) {
                kept_sum += w;
            } else {
                rids[base + k] = fallback_eid;
                rwts[base + k] = 0.0;
            }
        }
        if (kept_sum > 0.0 and orig_sum > 0.0) {
            const scale = orig_sum / kept_sum;
            for (0..top_k) |k| {
                rwts[base + k] *= scale;
            }
        }
    }
    return cap;
}

pub const ProjectionKind = enum(u8) {
    q_proj = 0,
    k_proj = 1,
    v_proj = 2,
    o_proj = 3,
    in_proj_qkv = 4,
    in_proj_z = 5,
    in_proj_a = 6,
    in_proj_b = 7,
    out_proj = 8,

    pub fn fromStr(s: []const u8) ?ProjectionKind {
        if (std.mem.eql(u8, s, "q_proj")) return .q_proj;
        if (std.mem.eql(u8, s, "k_proj")) return .k_proj;
        if (std.mem.eql(u8, s, "v_proj")) return .v_proj;
        if (std.mem.eql(u8, s, "o_proj")) return .o_proj;
        if (std.mem.eql(u8, s, "in_proj_qkv")) return .in_proj_qkv;
        if (std.mem.eql(u8, s, "in_proj_z")) return .in_proj_z;
        if (std.mem.eql(u8, s, "in_proj_a")) return .in_proj_a;
        if (std.mem.eql(u8, s, "in_proj_b")) return .in_proj_b;
        if (std.mem.eql(u8, s, "out_proj")) return .out_proj;
        return null;
    }

    pub fn isGdn(self: ProjectionKind) bool {
        return switch (self) {
            .in_proj_qkv, .in_proj_z, .in_proj_a, .in_proj_b, .out_proj => true,
            else => false,
        };
    }
};

pub const LiteTreeConfig = struct {
    d_embed: u32 = 0,
    depth: u32 = 0,
    topk: u32 = 0,
    r: u32 = 0,
    d_h: u32 = 0,
    hid: u32 = 0,
    m_h: u32 = 0,
};

pub const AdapterConfig = struct {
    r: u32,
    lora_alpha: f32,
    scaling: f32,
    use_dora: bool = false,
    mode: SoloSpecMode = .two_pass,
    block_size: u32 = DEFAULT_SOLOSPEC_BLOCK,
    trained_width: ?u32 = null,
    recommended_width: ?u32 = null,
    recommended_draft_width: ?u32 = null,
    drop_p_prime: bool = true,
    mask_token_id: ?u32 = null,
    carry_topk: u32 = DEFAULT_CARRY_TOPK,
    lora_off_at_seed: bool = false,
    moe_routing: MoeRoutingMode = .per_token,
    moe_top_k: ?u32 = null,
    moe_shared_row_weights: [MAX_SOLOSPEC_BLOCK]f32 = @splat(0.0),
    moe_shared_row_weights_len: usize = 0,
    ple_draft_input_mode: PleDraftInputMode = .mask,
    qsa_draft_attention: QsaDraftAttentionMode = .bidirectional_block,
    has_litetree: bool = false,
    litetree_enabled: bool = false,
    litetree_num_drafts: u32 = 0,
    litetree_num_candidates: u32 = 0,
    recommended_tree_nodes: u32 = 0,
    batched_tree_verification: bool = false,
    litetree_depth15_path_buf: [128]u8 = @splat(0),
    litetree_depth15_path_len: usize = 0,
    litetree_depth31_path_buf: [128]u8 = @splat(0),
    litetree_depth31_path_len: usize = 0,
    litetree: LiteTreeConfig = .{},

    pub fn litetreeDepth15Path(self: *const AdapterConfig) []const u8 {
        if (self.litetree_depth15_path_len == 0) return "litetree";
        return self.litetree_depth15_path_buf[0..self.litetree_depth15_path_len];
    }

    pub fn litetreeDepth31Path(self: *const AdapterConfig) []const u8 {
        if (self.litetree_depth31_path_len == 0) return "litetree_depth31/litetree";
        return self.litetree_depth31_path_buf[0..self.litetree_depth31_path_len];
    }

    pub fn effectiveRowWeights(self: *const AdapterConfig, block_w: usize) [MAX_SOLOSPEC_BLOCK]f32 {
        var out = defaultMoeSharedRowWeights(block_w);
        if (self.moe_shared_row_weights_len > 0) {
            const lim = @min(block_w, @min(self.moe_shared_row_weights_len, @as(usize, MAX_SOLOSPEC_BLOCK)));
            for (0..lim) |t| out[t] = self.moe_shared_row_weights[t];
            if (lim < block_w and self.moe_shared_row_weights_len > 0) {
                const tail_w = self.moe_shared_row_weights[self.moe_shared_row_weights_len - 1];
                for (lim..@min(block_w, @as(usize, MAX_SOLOSPEC_BLOCK))) |t| out[t] = tail_w;
            }
        }
        return out;
    }
};

pub const LoraPairMeta = struct {
    layer_idx: u32,
    proj: ProjectionKind,
    r: u32,
    in_features: u32,
    out_features: u32,
};

pub const AdapterMetaSummary = struct {
    allocator: std.mem.Allocator,
    cfg: AdapterConfig,
    pairs: []LoraPairMeta,

    pub fn deinit(self: *AdapterMetaSummary) void {
        if (self.pairs.len > 0) self.allocator.free(self.pairs);
    }
};

pub const LoraMatrixPairHost = struct {
    layer_idx: u32,
    proj: ProjectionKind,
    r: u32,
    in_features: u32,
    out_features: u32,
    a_f16: []u16, // [r, in_features]
    b_f16: []u16, // [out_features, r]

    pub fn deinit(self: *LoraMatrixPairHost, allocator: std.mem.Allocator) void {
        if (self.a_f16.len > 0) allocator.free(self.a_f16);
        if (self.b_f16.len > 0) allocator.free(self.b_f16);
    }
};

pub const AdapterBundleHost = struct {
    allocator: std.mem.Allocator,
    cfg: AdapterConfig,
    pairs: []LoraMatrixPairHost,

    pub fn deinit(self: *AdapterBundleHost) void {
        for (self.pairs) |*p| p.deinit(self.allocator);
        if (self.pairs.len > 0) self.allocator.free(self.pairs);
    }
};

pub const ParsedLoraKey = struct {
    layer_idx: u32,
    proj: ProjectionKind,
    is_lora_b: bool,
    is_mlx_lower: bool = false,
};

/// Parse standard HuggingFace PEFT or MLX SoloSpec LoRA tensor names such as:
///   `base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight`
///   `base_model.model.layers.12.linear_attn.out_proj.lora_B.default.weight`
///   `model.layers.0.mixer.in_proj_qkv.lora_A.weight`
///   `model.layers.0.self_attn.q_proj.lora_a` (MLX format)
///   `model.layers.0.self_attn.q_proj.lora_b.weight`
pub fn parseLoraKey(name: []const u8) ?ParsedLoraKey {
    const marker = "layers.";
    const m_idx = std.mem.indexOf(u8, name, marker) orelse return null;
    var rest = name[m_idx + marker.len ..];
    const dot1 = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer_idx = std.fmt.parseInt(u32, rest[0..dot1], 10) catch return null;
    rest = rest[dot1 + 1 ..];

    const dot2 = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const block_kind = rest[0..dot2];
    if (!std.mem.eql(u8, block_kind, "self_attn") and
        !std.mem.eql(u8, block_kind, "linear_attn") and
        !std.mem.eql(u8, block_kind, "mixer"))
    {
        return null;
    }
    rest = rest[dot2 + 1 ..];

    const dot3 = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const proj = ProjectionKind.fromStr(rest[0..dot3]) orelse return null;
    rest = rest[dot3 + 1 ..];

    var is_lora_b = false;
    var is_mlx_lower = false;
    if (std.mem.startsWith(u8, rest, "lora_A.")) {
        if (!std.mem.endsWith(u8, rest, ".weight")) return null;
    } else if (std.mem.startsWith(u8, rest, "lora_B.")) {
        if (!std.mem.endsWith(u8, rest, ".weight")) return null;
        is_lora_b = true;
    } else if (std.mem.eql(u8, rest, "lora_a") or (std.mem.startsWith(u8, rest, "lora_a.") and std.mem.endsWith(u8, rest, ".weight"))) {
        is_mlx_lower = true;
    } else if (std.mem.eql(u8, rest, "lora_b") or (std.mem.startsWith(u8, rest, "lora_b.") and std.mem.endsWith(u8, rest, ".weight"))) {
        is_lora_b = true;
        is_mlx_lower = true;
    } else {
        return null;
    }

    return .{
        .layer_idx = layer_idx,
        .proj = proj,
        .is_lora_b = is_lora_b,
        .is_mlx_lower = is_mlx_lower,
    };
}

fn jsonFloat(v: std.json.Value) ?f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn jsonU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        .float => |f| if (f >= 0.0 and f <= @as(f64, @floatFromInt(std.math.maxInt(u32)))) @intFromFloat(f) else null,
        else => null,
    };
}

pub fn parseAdapterConfigJson(allocator: std.mem.Allocator, bytes: []const u8) !AdapterConfig {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();

    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidAdapterConfig,
    };

    if (obj.get("peft_type")) |pt| {
        if (pt == .string and !std.ascii.eqlIgnoreCase(pt.string, "LORA")) {
            return error.UnsupportedSoloSpecPeftType;
        }
    }
    const use_dora = if (obj.get("use_dora")) |ud| (ud == .bool and ud.bool) else false;
    if (use_dora) return error.UnsupportedSoloSpecDora;

    const use_rslora = if (obj.get("use_rslora")) |ur| (ur == .bool and ur.bool) else false;

    const lora_params_obj: ?std.json.ObjectMap = if (obj.get("lora_parameters")) |lp|
        (if (lp == .object) lp.object else null)
    else
        null;

    const r_val = obj.get("r") orelse obj.get("rank") orelse (if (lora_params_obj) |lp| (lp.get("rank") orelse lp.get("r")) else null) orelse return error.InvalidAdapterConfig;
    const r = jsonU32(r_val) orelse return error.InvalidAdapterConfig;
    if (r == 0) return error.InvalidAdapterConfig;

    const scale_opt: ?f64 = if (obj.get("scale")) |sv|
        jsonFloat(sv)
    else if (lora_params_obj) |lp|
        (if (lp.get("scale")) |sv| jsonFloat(sv) else null)
    else
        null;
    const alpha_opt: ?f64 = if (obj.get("lora_alpha")) |la|
        jsonFloat(la) orelse return error.InvalidAdapterConfig
    else if (lora_params_obj) |lp|
        (if (lp.get("alpha") orelse lp.get("lora_alpha")) |la| jsonFloat(la) else null)
    else
        null;

    const denom: f64 = if (use_rslora) @sqrt(@as(f64, @floatFromInt(r))) else @as(f64, @floatFromInt(r));
    const alpha_f64: f64 = alpha_opt orelse if (scale_opt) |sc| (sc * denom) else @floatFromInt(r);
    const lora_alpha: f32 = @floatCast(alpha_f64);
    const scaling: f32 = if (alpha_opt != null)
        @floatCast(alpha_f64 / denom)
    else if (scale_opt) |sc|
        @floatCast(sc)
    else
        @floatCast(alpha_f64 / denom);

    var cfg = AdapterConfig{
        .r = r,
        .lora_alpha = lora_alpha,
        .scaling = scaling,
        .use_dora = false,
    };

    if (obj.get("mode")) |mv| {
        if (mv == .string) {
            if (SoloSpecMode.fromStr(mv.string)) |m| cfg.mode = m;
        }
    }
    if (obj.get("trained_width")) |tw| {
        if (jsonU32(tw)) |w| {
            cfg.trained_width = w;
            cfg.block_size = @max(@as(u32, 2), @min(w, MAX_SOLOSPEC_BLOCK));
        }
    }
    if (obj.get("block_size") orelse obj.get("draft_block_size") orelse obj.get("width")) |bs| {
        if (jsonU32(bs)) |b| {
            cfg.block_size = @max(@as(u32, 2), @min(b, MAX_SOLOSPEC_BLOCK));
        }
    }
    if (obj.get("mask_token_id")) |mt| {
        if (jsonU32(mt)) |mid| cfg.mask_token_id = mid;
    }
    if (obj.get("carry_top_k") orelse obj.get("carry_topk")) |ck| {
        if (jsonU32(ck)) |c| cfg.carry_topk = @max(@as(u32, 1), @min(c, DEFAULT_CARRY_TOPK));
    }
    if (obj.get("lora_off_at_seed")) |ls| {
        if (ls == .bool) cfg.lora_off_at_seed = ls.bool;
    }
    return cfg;
}

fn copyFixedPath(dst: *[128]u8, out_len: *usize, src: []const u8) !void {
    if (src.len > dst.len) return error.LiteTreePathTooLong;
    @memcpy(dst[0..src.len], src);
    out_len.* = src.len;
}

pub fn applySoloSpecConfigJson(allocator: std.mem.Allocator, cfg: *AdapterConfig, bytes: []const u8) !void {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidSoloSpecConfig,
    };
    if (obj.get("mode")) |mv| {
        if (mv == .string) {
            if (SoloSpecMode.fromStr(mv.string)) |m| cfg.mode = m;
        }
    }
    if (obj.get("trained_width")) |tw| {
        if (jsonU32(tw)) |w| {
            cfg.trained_width = w;
            cfg.block_size = @max(@as(u32, 2), @min(w, MAX_SOLOSPEC_BLOCK));
        }
    }
    if (obj.get("block_size") orelse obj.get("draft_block_size") orelse obj.get("width")) |bs| {
        if (jsonU32(bs)) |b| {
            cfg.block_size = @max(@as(u32, 2), @min(b, MAX_SOLOSPEC_BLOCK));
        }
    }
    if (obj.get("mask_token_id")) |mt| {
        if (jsonU32(mt)) |mid| cfg.mask_token_id = mid;
    }
    if (obj.get("carry_top_k") orelse obj.get("carry_topk")) |ck| {
        if (jsonU32(ck)) |c| cfg.carry_topk = @max(@as(u32, 1), @min(c, DEFAULT_CARRY_TOPK));
    }
    if (obj.get("lora_off_at_seed")) |ls| {
        if (ls == .bool) cfg.lora_off_at_seed = ls.bool;
    }
    if (obj.get("moe_routing")) |mr| {
        if (mr == .string) {
            if (MoeRoutingMode.fromStr(mr.string)) |m| cfg.moe_routing = m;
        }
    }
    if (obj.get("moe_top_k")) |mtk| {
        const k = jsonU32(mtk) orelse return error.InvalidSoloSpecMoeTopK;
        if (k == 0 or k > MAX_SOLOSPEC_MOE_TOPK) return error.InvalidSoloSpecMoeTopK;
        cfg.moe_top_k = k;
    }
    if (obj.get("moe_shared_row_weights")) |rwv| {
        if (rwv == .array) {
            const n = @min(rwv.array.items.len, @as(usize, MAX_SOLOSPEC_BLOCK));
            var valid_n: usize = 0;
            for (0..n) |i| {
                if (jsonFloat(rwv.array.items[i])) |fv| {
                    cfg.moe_shared_row_weights[valid_n] = @floatCast(fv);
                    valid_n += 1;
                }
            }
            cfg.moe_shared_row_weights_len = valid_n;
        }
    }
    if (obj.get("ple_draft_input_mode")) |pm| {
        if (pm == .string) {
            if (PleDraftInputMode.fromStr(pm.string)) |m| cfg.ple_draft_input_mode = m;
        }
    }
    if (obj.get("qsa_draft_attention")) |qa| {
        if (qa == .string) {
            if (QsaDraftAttentionMode.fromStr(qa.string)) |m| cfg.qsa_draft_attention = m;
        }
    }
    if (obj.get("litetree_enabled")) |le| {
        if (le == .bool) cfg.litetree_enabled = le.bool;
    }
    if (obj.get("litetree_num_drafts")) |ld| {
        if (jsonU32(ld)) |v| cfg.litetree_num_drafts = v;
    }
    if (obj.get("litetree_num_candidates")) |lc| {
        if (jsonU32(lc)) |v| cfg.litetree_num_candidates = v;
    }
    if (obj.get("recommended_tree_nodes")) |rn| {
        if (jsonU32(rn)) |v| cfg.recommended_tree_nodes = @min(v, MAX_SOLOSPEC_BLOCK);
    }
    if (obj.get("batched_tree_verification")) |bt| {
        if (bt == .bool) cfg.batched_tree_verification = bt.bool;
    }
    if (obj.get("litetree_depth15_path")) |p15| {
        if (p15 == .string and p15.string.len > 0) {
            try copyFixedPath(&cfg.litetree_depth15_path_buf, &cfg.litetree_depth15_path_len, p15.string);
        }
    }
    if (obj.get("litetree_depth31_path")) |p31| {
        if (p31 == .string and p31.string.len > 0) {
            try copyFixedPath(&cfg.litetree_depth31_path_buf, &cfg.litetree_depth31_path_len, p31.string);
        }
    }
    if (obj.get("recommended_mlx_decode")) |rmd| {
        if (rmd == .object) {
            if (rmd.object.get("width")) |wv| {
                if (jsonU32(wv)) |w| {
                    if (w >= 2 and w <= MAX_SOLOSPEC_BLOCK) cfg.recommended_width = w;
                }
            }
            if (rmd.object.get("draft_width")) |dwv| {
                if (jsonU32(dwv)) |dw| {
                    if (dw >= 1 and dw <= MAX_SOLOSPEC_BLOCK) cfg.recommended_draft_width = dw;
                }
            }
            if (rmd.object.get("drop_p_prime")) |dp| {
                if (dp == .bool) cfg.drop_p_prime = dp.bool;
            }
        }
    }
}

fn isSoloSpecAdapterConfigJson(allocator: std.mem.Allocator, bytes: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{ .ignore_unknown_fields = true }) catch return false;
    defer parsed.deinit();
    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return false,
    };
    if (obj.get("model_type")) |mt| {
        if (mt == .string and std.mem.indexOf(u8, mt.string, "solospec") != null) return true;
    }
    return obj.get("trained_width") != null or obj.get("recommended_mlx_decode") != null;
}

pub fn parseLiteTreeConfigJson(allocator: std.mem.Allocator, bytes: []const u8) !LiteTreeConfig {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidLiteTreeConfig,
    };
    var lt = LiteTreeConfig{};
    if (obj.get("d_embed")) |v| lt.d_embed = jsonU32(v) orelse 0;
    if (obj.get("depth")) |v| lt.depth = jsonU32(v) orelse 0;
    if (obj.get("K") orelse obj.get("topk")) |v| lt.topk = jsonU32(v) orelse 0;
    if (obj.get("r")) |v| lt.r = jsonU32(v) orelse 0;
    if (obj.get("d_h")) |v| lt.d_h = jsonU32(v) orelse 0;
    if (obj.get("hid")) |v| lt.hid = jsonU32(v) orelse 0;
    if (obj.get("m_h")) |v| lt.m_h = jsonU32(v) orelse 0;
    return lt;
}

/// Resolve the SoloSpec mask token ID (default `<|fim_pad|>`) from HuggingFace `tokenizer.json`.
pub fn resolveMaskTokenIdFromTokenizerJson(allocator: std.mem.Allocator, bytes: []const u8) ?u32 {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{ .ignore_unknown_fields = true }) catch return null;
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return null,
    };
    const candidates = [_][]const u8{ "<|fim_pad|>", "<|mask|>", "[MASK]", "<mask>" };
    const added_tokens = if (root.get("added_tokens")) |at| (if (at == .array) at.array.items else null) else null;
    const model_vocab = if (root.get("model")) |m| (if (m == .object) blk_v: {
        if (m.object.get("vocab")) |vocab| {
            if (vocab == .object) break :blk_v vocab.object;
        }
        break :blk_v null;
    } else null) else null;

    for (candidates) |cand| {
        if (added_tokens) |items| {
            for (items) |item| {
                if (item != .object) continue;
                const cval = item.object.get("content") orelse continue;
                if (cval == .string and std.mem.eql(u8, cval.string, cand)) {
                    if (item.object.get("id")) |idv| {
                        if (jsonU32(idv)) |id| return id;
                    }
                }
            }
        }
        if (model_vocab) |vocab| {
            if (vocab.get(cand)) |idv| {
                if (jsonU32(idv)) |id| return id;
            }
        }
    }
    return null;
}

fn bf16ToF16Bits(bf: u16) u16 {
    const f_u32: u32 = @as(u32, bf) << 16;
    const f: f32 = @bitCast(f_u32);
    const h: f16 = @floatCast(f);
    return @bitCast(h);
}

fn convertTensorToF16Alloc(
    allocator: std.mem.Allocator,
    sf: *const st.SafetensorsFile,
    tm: *const st.TensorMeta,
) ![]u16 {
    const n = tm.numel();
    const raw = sf.tensorBytes(tm);
    const out = try allocator.alloc(u16, n);
    errdefer allocator.free(out);

    switch (tm.dtype) {
        .f16 => {
            if (raw.len != n * 2) return error.InvalidTensorSize;
            const src = std.mem.bytesAsSlice(u16, raw);
            if (@alignOf(u16) <= 2) {
                @memcpy(out, src);
            } else {
                for (0..n) |i| out[i] = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            }
        },
        .bf16 => {
            if (raw.len != n * 2) return error.InvalidTensorSize;
            for (0..n) |i| {
                const bf = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                out[i] = bf16ToF16Bits(bf);
            }
        },
        .f32 => {
            if (raw.len != n * 4) return error.InvalidTensorSize;
            for (0..n) |i| {
                const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                const fv: f32 = @bitCast(bits);
                const hv: f16 = @floatCast(fv);
                out[i] = @bitCast(hv);
            }
        },
        else => return error.UnsupportedSoloSpecDType,
    }
    return out;
}

const PendingPair = struct {
    layer_idx: u32,
    proj: ProjectionKind,
    r: u32 = 0,
    in_features: u32 = 0,
    out_features: u32 = 0,
    a_f16: ?[]u16 = null,
    b_f16: ?[]u16 = null,
};

fn transposeF16Alloc(allocator: std.mem.Allocator, src: []const u16, rows: u32, cols: u32) ![]u16 {
    const out = try allocator.alloc(u16, @as(usize, rows) * @as(usize, cols));
    for (0..@as(usize, rows)) |r| {
        for (0..@as(usize, cols)) |c| {
            out[c * @as(usize, rows) + r] = src[r * @as(usize, cols) + c];
        }
    }
    return out;
}

fn ingestSafetensorsFile(
    allocator: std.mem.Allocator,
    sf: *const st.SafetensorsFile,
    expected_r: u32,
    map: *std.AutoHashMap(u64, PendingPair),
) !void {
    for (sf.tensors) |*tm| {
        const pk = parseLoraKey(tm.name) orelse continue;
        if (tm.ndim != 2) return error.InvalidLoraTensorRank;
        if (tm.shape[0] == 0 or tm.shape[1] == 0) return error.InvalidLoraTensorShape;
        const rows = std.math.cast(u32, tm.shape[0]) orelse return error.InvalidLoraTensorShape;
        const cols = std.math.cast(u32, tm.shape[1]) orelse return error.InvalidLoraTensorShape;

        const key: u64 = (@as(u64, pk.layer_idx) << 8) | @backingInt(pk.proj);
        const gop = try map.getOrPut(key);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{
                .layer_idx = pk.layer_idx,
                .proj = pk.proj,
            };
        }

        if (!pk.is_lora_b) {
            if (gop.value_ptr.a_f16 != null) return error.DuplicateLoraMatrix;
            const need_transpose = (pk.is_mlx_lower and cols == expected_r) or (rows != expected_r and cols == expected_r);
            if (!need_transpose and rows != expected_r) return error.LoraRankMismatch;
            const raw_f16 = try convertTensorToF16Alloc(allocator, sf, tm);
            const f16_data = if (need_transpose) blk_tr: {
                defer allocator.free(raw_f16);
                break :blk_tr try transposeF16Alloc(allocator, raw_f16, rows, cols);
            } else raw_f16;
            errdefer allocator.free(f16_data);
            gop.value_ptr.r = expected_r;
            gop.value_ptr.in_features = if (need_transpose) rows else cols;
            gop.value_ptr.a_f16 = f16_data;
        } else {
            if (gop.value_ptr.b_f16 != null) return error.DuplicateLoraMatrix;
            const need_transpose = (pk.is_mlx_lower and rows == expected_r) or (cols != expected_r and rows == expected_r);
            if (!need_transpose and cols != expected_r) return error.LoraRankMismatch;
            const raw_f16 = try convertTensorToF16Alloc(allocator, sf, tm);
            const f16_data = if (need_transpose) blk_tr: {
                defer allocator.free(raw_f16);
                break :blk_tr try transposeF16Alloc(allocator, raw_f16, rows, cols);
            } else raw_f16;
            errdefer allocator.free(f16_data);
            gop.value_ptr.r = expected_r;
            gop.value_ptr.out_features = if (need_transpose) cols else rows;
            gop.value_ptr.b_f16 = f16_data;
        }
    }
}

pub fn loadSafetensorsFromSlice(
    allocator: std.mem.Allocator,
    cfg: AdapterConfig,
    st_slices: []const []const u8,
) !AdapterBundleHost {
    var map = std.AutoHashMap(u64, PendingPair).init(allocator);
    defer {
        var it = map.valueIterator();
        while (it.next()) |p| {
            if (p.a_f16) |a| allocator.free(a);
            if (p.b_f16) |b| allocator.free(b);
        }
        map.deinit();
    }

    for (st_slices) |slice| {
        var sf = try st.SafetensorsFile.fromSlice(allocator, slice);
        defer sf.deinit();
        try ingestSafetensorsFile(allocator, &sf, cfg.r, &map);
    }

    return finalizePendingMap(allocator, cfg, &map);
}

fn finalizePendingMap(
    allocator: std.mem.Allocator,
    cfg: AdapterConfig,
    map: *std.AutoHashMap(u64, PendingPair),
) !AdapterBundleHost {
    var list: std.ArrayList(LoraMatrixPairHost) = .empty;
    errdefer {
        for (list.items) |*p| p.deinit(allocator);
        list.deinit(allocator);
    }

    var it = map.valueIterator();
    while (it.next()) |pp| {
        const a = pp.a_f16 orelse return error.IncompleteLoraPair;
        const b = pp.b_f16 orelse return error.IncompleteLoraPair;
        try list.append(allocator, .{
            .layer_idx = pp.layer_idx,
            .proj = pp.proj,
            .r = pp.r,
            .in_features = pp.in_features,
            .out_features = pp.out_features,
            .a_f16 = a,
            .b_f16 = b,
        });
        pp.a_f16 = null;
        pp.b_f16 = null;
    }

    const pairs = try list.toOwnedSlice(allocator);
    if (pairs.len == 0) return error.EmptySoloSpecAdapter;
    std.sort.block(LoraMatrixPairHost, pairs, {}, struct {
        fn lessThan(_: void, lhs: LoraMatrixPairHost, rhs: LoraMatrixPairHost) bool {
            if (lhs.layer_idx != rhs.layer_idx) return lhs.layer_idx < rhs.layer_idx;
            return @backingInt(lhs.proj) < @backingInt(rhs.proj);
        }
    }.lessThan);

    return .{
        .allocator = allocator,
        .cfg = cfg,
        .pairs = pairs,
    };
}

fn readOptionalFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    max_bytes: usize,
) !?[]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_bytes)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
}

fn openAndIngestSafetensorsPath(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    expected_r: u32,
    map: *std.AutoHashMap(u64, PendingPair),
) !void {
    if (builtin.os.tag == .linux) {
        var sf = try st.SafetensorsFile.open(allocator, path);
        defer sf.deinit();
        try ingestSafetensorsFile(allocator, &sf, expected_r, map);
    } else {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(2 * 1024 * 1024 * 1024));
        defer allocator.free(bytes);
        var sf = try st.SafetensorsFile.fromSlice(allocator, bytes);
        defer sf.deinit();
        try ingestSafetensorsFile(allocator, &sf, expected_r, map);
    }
}

fn readSafetensorsHeaderPairs(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    expected_r: u32,
    map: *std.AutoHashMap(u64, LoraPairMeta),
) !void {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.openFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    var len_buf: [8]u8 = undefined;
    const len_n = try file.readPositionalAll(io, &len_buf, 0);
    if (len_n < 8) return error.InvalidSafetensors;
    const hdr_len_u64 = std.mem.readInt(u64, &len_buf, .little);
    if (hdr_len_u64 == 0 or hdr_len_u64 > 64 * 1024 * 1024) return error.InvalidSafetensors;
    const hdr_len: usize = @intCast(hdr_len_u64);

    const hdr_buf = try allocator.alloc(u8, hdr_len);
    defer allocator.free(hdr_buf);
    const hdr_n = try file.readPositionalAll(io, hdr_buf, 8);
    if (hdr_n < hdr_len) return error.InvalidSafetensors;

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, hdr_buf, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |obj| obj,
        else => return error.InvalidSafetensors,
    };

    var it = root.iterator();
    while (it.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) continue;
        const pk = parseLoraKey(entry.key_ptr.*) orelse continue;
        const obj = switch (entry.value_ptr.*) {
            .object => |o| o,
            else => return error.InvalidSafetensors,
        };
        const shape_val = obj.get("shape") orelse return error.InvalidSafetensors;
        const shape_arr = switch (shape_val) {
            .array => |a| a,
            else => return error.InvalidSafetensors,
        };
        if (shape_arr.items.len != 2) return error.InvalidLoraTensorRank;
        const rows = jsonU32(shape_arr.items[0]) orelse return error.InvalidSafetensors;
        const cols = jsonU32(shape_arr.items[1]) orelse return error.InvalidSafetensors;
        if (rows == 0 or cols == 0) return error.InvalidLoraTensorShape;

        const key: u64 = (@as(u64, pk.layer_idx) << 8) | @backingInt(pk.proj);
        const gop = try map.getOrPut(key);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{
                .layer_idx = pk.layer_idx,
                .proj = pk.proj,
                .r = expected_r,
                .in_features = 0,
                .out_features = 0,
            };
        }
        if (!pk.is_lora_b) {
            const need_transpose = (pk.is_mlx_lower and cols == expected_r) or (rows != expected_r and cols == expected_r);
            if (!need_transpose and rows != expected_r) return error.LoraRankMismatch;
            if (gop.value_ptr.in_features != 0) return error.DuplicateLoraMatrix;
            gop.value_ptr.r = expected_r;
            gop.value_ptr.in_features = if (need_transpose) rows else cols;
        } else {
            const need_transpose = (pk.is_mlx_lower and rows == expected_r) or (cols != expected_r and rows == expected_r);
            if (!need_transpose and cols != expected_r) return error.LoraRankMismatch;
            if (gop.value_ptr.out_features != 0) return error.DuplicateLoraMatrix;
            gop.value_ptr.r = expected_r;
            gop.value_ptr.out_features = if (need_transpose) cols else rows;
        }
    }
}

pub fn loadLiteTreeConfigForBlock(
    allocator: std.mem.Allocator,
    io: std.Io,
    adapter_dir: []const u8,
    cfg: *const AdapterConfig,
    block_size: u32,
) !?LiteTreeConfig {
    const dir = std.mem.trimEnd(u8, adapter_dir, "/");
    const rel_order = if (block_size > 16)
        [_][]const u8{ cfg.litetreeDepth31Path(), cfg.litetreeDepth15Path() }
    else
        [_][]const u8{ cfg.litetreeDepth15Path(), cfg.litetreeDepth31Path() };
    for (rel_order) |raw_rel| {
        const rel = std.mem.trim(u8, raw_rel, "/");
        if (rel.len == 0) continue;
        const lt_cfg_path = try std.fmt.allocPrint(allocator, "{s}/{s}/config.json", .{ dir, rel });
        defer allocator.free(lt_cfg_path);
        if (try readOptionalFile(allocator, io, lt_cfg_path, 4 * 1024 * 1024)) |lt_bytes| {
            defer allocator.free(lt_bytes);
            return try parseLiteTreeConfigJson(allocator, lt_bytes);
        }
    }
    return null;
}

fn loadAdapterConfigs(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
) !AdapterConfig {
    const ac_path = try std.fmt.allocPrint(allocator, "{s}/adapter_config.json", .{dir});
    defer allocator.free(ac_path);
    const ac_bytes = try std.Io.Dir.cwd().readFileAlloc(io, ac_path, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(ac_bytes);
    var cfg = try parseAdapterConfigJson(allocator, ac_bytes);

    const sj_path = try std.fmt.allocPrint(allocator, "{s}/solospec.json", .{dir});
    defer allocator.free(sj_path);
    if (try readOptionalFile(allocator, io, sj_path, 4 * 1024 * 1024)) |sj_bytes| {
        defer allocator.free(sj_bytes);
        try applySoloSpecConfigJson(allocator, &cfg, sj_bytes);
    }

    const sc_path = try std.fmt.allocPrint(allocator, "{s}/solospec_config.json", .{dir});
    defer allocator.free(sc_path);
    if (try readOptionalFile(allocator, io, sc_path, 4 * 1024 * 1024)) |sc_bytes| {
        defer allocator.free(sc_bytes);
        try applySoloSpecConfigJson(allocator, &cfg, sc_bytes);
    }

    const cj_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir});
    defer allocator.free(cj_path);
    if (try readOptionalFile(allocator, io, cj_path, 4 * 1024 * 1024)) |cj_bytes| {
        defer allocator.free(cj_bytes);
        if (isSoloSpecAdapterConfigJson(allocator, cj_bytes)) {
            try applySoloSpecConfigJson(allocator, &cfg, cj_bytes);
        }
    }

    if (try loadLiteTreeConfigForBlock(allocator, io, dir, &cfg, cfg.block_size)) |lt_cfg| {
        cfg.litetree = lt_cfg;
        cfg.has_litetree = true;
    }
    return cfg;
}

/// Estimate per-rank VRAM needed for LiteTree head weights + scoring scratch.
pub fn computeSoloSpecLiteTreeVramBytes(lt: LiteTreeConfig, max_block: usize) usize {
    if (lt.d_embed == 0 or lt.r == 0 or lt.topk == 0 or lt.d_h == 0 or lt.hid == 0 or lt.m_h == 0 or lt.depth == 0) return 0;
    const de: usize = lt.d_embed;
    const dh: usize = lt.d_h;
    const r: usize = lt.r;
    const mh: usize = lt.m_h;
    const hid: usize = lt.hid;
    const depth: usize = @max(@as(usize, 1), @min(max_block -| 1, @as(usize, lt.depth)));
    const k: usize = lt.topk;
    const mlp_in: usize = 2 + 2 * mh;
    const weights_floats = r * de * 2 + de + mh * dh + @as(usize, lt.depth) * mh + hid * mlp_in + hid * 2 + 3;
    const weights_bytes = weights_floats * 4 + 4096;
    const scratch_bytes =
        depth * CARRY_PARTS * k * 8 + // cand part vals + ids
        depth * CARRY_PARTS * 8 + // cand part ml
        depth * k * 8 + // cand ids + lp
        (depth * k + 1) * r * 4 + // u
        depth * k * r * 4 + // v
        depth * k * 4 + // unary
        depth * mh * 4 + // h_feat
        depth * (k + 1) * k * 4 + // out_scores
        MAX_SOLOSPEC_BLOCK * 8 + // tree_mask[32] u64
        16 * 1024;
    return weights_bytes + scratch_bytes;
}

fn resolveSingleAdapterSafetensorsPath(allocator: std.mem.Allocator, io: std.Io, dir: []const u8) ![]u8 {
    const candidates = [_][]const u8{ "adapter_model.safetensors", "adapters.safetensors" };
    for (candidates) |nm| {
        const p = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, nm });
        if (std.Io.Dir.cwd().access(io, p, .{})) |_| {
            return p;
        } else |_| {
            allocator.free(p);
        }
    }
    return try std.fmt.allocPrint(allocator, "{s}/adapter_model.safetensors", .{dir});
}

/// Read SoloSpec adapter config and LoRA tensor shapes from safetensors JSON headers only (zero weight payload I/O).
pub fn loadAdapterMetaSummary(
    allocator: std.mem.Allocator,
    io: std.Io,
    adapter_dir: []const u8,
) !AdapterMetaSummary {
    const dir = std.mem.trimEnd(u8, adapter_dir, "/");
    const cfg = try loadAdapterConfigs(allocator, io, dir);

    var map = std.AutoHashMap(u64, LoraPairMeta).init(allocator);
    defer map.deinit();

    const index_st_path = try std.fmt.allocPrint(allocator, "{s}/adapter_model.safetensors.index.json", .{dir});
    defer allocator.free(index_st_path);

    if (try readOptionalFile(allocator, io, index_st_path, 16 * 1024 * 1024)) |idx_bytes| {
        defer allocator.free(idx_bytes);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidAdapterIndex,
        };
        const wm = root.get("weight_map") orelse return error.InvalidAdapterIndex;
        if (wm != .object) return error.InvalidAdapterIndex;

        var seen = std.StringHashMap(void).init(allocator);
        defer seen.deinit();
        var wm_it = wm.object.iterator();
        while (wm_it.next()) |entry| {
            if (entry.value_ptr.* != .string) continue;
            const shard_rel = entry.value_ptr.string;
            if (seen.contains(shard_rel)) continue;
            try seen.put(shard_rel, {});
            const shard_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, shard_rel });
            defer allocator.free(shard_path);
            try readSafetensorsHeaderPairs(allocator, io, shard_path, cfg.r, &map);
        }
    } else {
        const single_st_path = try resolveSingleAdapterSafetensorsPath(allocator, io, dir);
        defer allocator.free(single_st_path);
        try readSafetensorsHeaderPairs(allocator, io, single_st_path, cfg.r, &map);
    }

    var list: std.ArrayList(LoraPairMeta) = .empty;
    errdefer list.deinit(allocator);
    var it = map.valueIterator();
    while (it.next()) |pm| {
        if (pm.in_features == 0 or pm.out_features == 0) return error.IncompleteLoraPair;
        try list.append(allocator, pm.*);
    }
    const pairs = try list.toOwnedSlice(allocator);
    if (pairs.len == 0) return error.EmptySoloSpecAdapter;
    return .{
        .allocator = allocator,
        .cfg = cfg,
        .pairs = pairs,
    };
}

/// Compute per-rank TP-sliced LoRA input/output dimensions for a SoloSpec adapter projection.
pub fn slicedLoraDims(
    proj: ProjectionKind,
    in_features: u32,
    out_features: u32,
    H: u32,
    D: u32,
    sh: anytype,
) error{ShapeMismatch}!struct { in_dim: u32, out_dim: u32 } {
    return switch (proj) {
        .q_proj => blk: {
            if (in_features != H) return error.ShapeMismatch;
            if (out_features < sh.qsa_q_row_off + sh.qsa_q_rows_local) return error.ShapeMismatch;
            break :blk .{ .in_dim = H, .out_dim = sh.qsa_q_rows_local };
        },
        .k_proj, .v_proj => blk: {
            if (in_features != H) return error.ShapeMismatch;
            const rows_loc = sh.qsa_kv_rows_local;
            const row_off = sh.qsa_kv_row_off;
            if (out_features < row_off + rows_loc or rows_loc != sh.h_kv_local * D) return error.ShapeMismatch;
            break :blk .{ .in_dim = H, .out_dim = rows_loc };
        },
        .o_proj => blk: {
            const cols_loc = sh.qsa_o_k_slice;
            if (out_features != H or in_features < sh.qsa_o_k_lo + cols_loc) return error.ShapeMismatch;
            break :blk .{ .in_dim = cols_loc, .out_dim = H };
        },
        .in_proj_qkv => blk: {
            if (in_features != H) return error.ShapeMismatch;
            const max_end = @max(sh.gdn_q_row_off + sh.k_dim_local, @max(sh.gdn_k_row_off + sh.k_dim_local, sh.gdn_v_row_off + sh.v_dim_local));
            if (out_features < max_end) return error.ShapeMismatch;
            break :blk .{ .in_dim = H, .out_dim = sh.c_gdn_local };
        },
        .in_proj_z => blk: {
            if (in_features != H or out_features < sh.gdn_z_row_off + sh.v_dim_local) return error.ShapeMismatch;
            break :blk .{ .in_dim = H, .out_dim = sh.v_dim_local };
        },
        .in_proj_a, .in_proj_b => blk: {
            if (in_features != H or out_features < sh.gdn_hv_lo + sh.h_v_local) return error.ShapeMismatch;
            break :blk .{ .in_dim = H, .out_dim = sh.h_v_local };
        },
        .out_proj => blk: {
            if (out_features != H or in_features < sh.gdn_out_k_lo + sh.v_dim_local) return error.ShapeMismatch;
            break :blk .{ .in_dim = sh.v_dim_local, .out_dim = H };
        },
    };
}

/// Shared architectural validation for SoloSpec LoRA adapter configs across
/// Qwen4, Muse-Glimmer, Mistral-5, and Inkling-2.
pub fn validateAdapterForArch(
    cfg: *const AdapterConfig,
    num_layers: u32,
    vocab_size: u32,
    n_routed_experts: u32,
) !void {
    if (num_layers == 0 or vocab_size == 0) return error.InvalidSoloSpecArchConfig;
    if (cfg.r == 0) return error.InvalidSoloSpecRank;
    if (cfg.block_size < 2 or cfg.block_size > MAX_SOLOSPEC_BLOCK) return error.InvalidSoloSpecBlockSize;
    if (cfg.mask_token_id) |mid| {
        if (mid >= vocab_size) return error.InvalidSoloSpecMaskTokenId;
    }
    if (cfg.moe_top_k) |ak| {
        if (ak == 0 or ak > n_routed_experts or ak > MAX_SOLOSPEC_MOE_TOPK) {
            return error.InvalidSoloSpecMoeTopK;
        }
    }
    if (cfg.carry_topk > CARRY_TOPK) return error.InvalidSoloSpecCarryTopK;
}

fn checkedMulAdd(a: usize, b: usize, c: usize, extra: usize) !usize {
    const ab = std.math.mul(usize, a, b) catch return error.ArithmeticOverflow;
    const abc = std.math.mul(usize, ab, c) catch return error.ArithmeticOverflow;
    return std.math.add(usize, abc, extra) catch return error.ArithmeticOverflow;
}

/// Overflow-checked per-rank runtime scratch + snapshot pool VRAM calculation for SoloSpec
/// sized to `max_block` (up to `MAX_SOLOSPEC_BLOCK = 32`).
pub fn checkedSoloSpecRuntimeScratchBytesForBlock(
    max_block: usize,
    r: u32,
    H: u32,
    v_loc: usize,
    fixed_snap_stride: usize,
    snap_pool_count: usize,
) !usize {
    const blk: usize = @max(@as(usize, 2), @min(max_block, @as(usize, MAX_SOLOSPEC_BLOCK)));
    const sz_mid = try checkedMulAdd(blk, @as(usize, r), 2, 256);
    const sz_in_ids = try checkedMulAdd(blk, CARRY_TOPK, 4, 256);
    const sz_in_wts = sz_in_ids;
    const sz_vfh = try checkedMulAdd(blk, @as(usize, H), 2, 256);
    const sz_logits = try checkedMulAdd(blk, v_loc, 4, 256);
    const sz_preds = try checkedMulAdd(blk, 1, 4, 256);
    const sz_argmax = try checkedMulAdd(blk, 64, 4, 256);
    const sz_cpart = try checkedMulAdd(blk, CARRY_PARTS * CARRY_TOPK, 4, 256);
    const sz_cvec = try checkedMulAdd(blk, CARRY_TOPK, 4, 256);
    const snap_each = std.math.add(usize, @max(fixed_snap_stride, 256), 256) catch return error.ArithmeticOverflow;
    const total_snap = std.math.mul(usize, snap_pool_count, snap_each) catch return error.ArithmeticOverflow;

    var total: usize = 64 * 1024;
    const terms = [_]usize{
        sz_mid, sz_in_ids, sz_in_wts, sz_vfh,
        sz_logits, sz_logits,
        sz_preds, sz_preds, sz_preds, sz_preds,
        sz_argmax, sz_argmax,
        sz_cpart, sz_cpart,
        sz_cvec, sz_cvec,
        total_snap,
    };
    for (terms) |t| {
        total = std.math.add(usize, total, t) catch return error.ArithmeticOverflow;
    }
    return total;
}

/// Compute per-rank runtime scratch + snapshot pool VRAM bytes for SoloSpec sized to `max_block`.
pub fn computeSoloSpecRuntimeScratchBytesForBlock(
    max_block: usize,
    r: u32,
    H: u32,
    v_loc: usize,
    fixed_snap_stride: usize,
    snap_pool_count: usize,
) usize {
    return checkedSoloSpecRuntimeScratchBytesForBlock(
        max_block,
        r,
        H,
        v_loc,
        fixed_snap_stride,
        snap_pool_count,
    ) catch std.math.maxInt(usize);
}

/// Conservative per-rank runtime scratch + snapshot pool VRAM estimate sized for MAX_SOLOSPEC_BLOCK.
/// Callers with adapter metadata should prefer computeSoloSpecRuntimeScratchBytesForBlock(meta.cfg.block_size, ...).
pub fn computeSoloSpecRuntimeScratchBytes(
    r: u32,
    H: u32,
    v_loc: usize,
    fixed_snap_stride: usize,
    snap_pool_count: usize,
) usize {
    return computeSoloSpecRuntimeScratchBytesForBlock(
        MAX_SOLOSPEC_BLOCK,
        r,
        H,
        v_loc,
        fixed_snap_stride,
        snap_pool_count,
    );
}

/// Load a complete SoloSpec LoRA adapter bundle from a local adapter directory.
pub fn loadAdapterDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    adapter_dir: []const u8,
) !AdapterBundleHost {
    const dir = std.mem.trimEnd(u8, adapter_dir, "/");
    const cfg = try loadAdapterConfigs(allocator, io, dir);

    var map = std.AutoHashMap(u64, PendingPair).init(allocator);
    defer {
        var it = map.valueIterator();
        while (it.next()) |p| {
            if (p.a_f16) |a| allocator.free(a);
            if (p.b_f16) |b| allocator.free(b);
        }
        map.deinit();
    }

    const index_st_path = try std.fmt.allocPrint(allocator, "{s}/adapter_model.safetensors.index.json", .{dir});
    defer allocator.free(index_st_path);

    if (try readOptionalFile(allocator, io, index_st_path, 16 * 1024 * 1024)) |idx_bytes| {
        defer allocator.free(idx_bytes);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidAdapterIndex,
        };
        const wm = root.get("weight_map") orelse return error.InvalidAdapterIndex;
        if (wm != .object) return error.InvalidAdapterIndex;

        var seen = std.StringHashMap(void).init(allocator);
        defer seen.deinit();
        var wm_it = wm.object.iterator();
        while (wm_it.next()) |entry| {
            if (entry.value_ptr.* != .string) continue;
            const shard_rel = entry.value_ptr.string;
            if (seen.contains(shard_rel)) continue;
            try seen.put(shard_rel, {});
            const shard_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, shard_rel });
            defer allocator.free(shard_path);
            try openAndIngestSafetensorsPath(allocator, io, shard_path, cfg.r, &map);
        }
    } else {
        const single_st_path = try resolveSingleAdapterSafetensorsPath(allocator, io, dir);
        defer allocator.free(single_st_path);
        try openAndIngestSafetensorsPath(allocator, io, single_st_path, cfg.r, &map);
    }

    return finalizePendingMap(allocator, cfg, &map);
}

pub fn sliceRowsF16(
    allocator: std.mem.Allocator,
    src: []const u16,
    total_cols: u32,
    row_start: u32,
    row_count: u32,
) ![]u16 {
    const out = try allocator.alloc(u16, @as(usize, row_count) * @as(usize, total_cols));
    const start_elem = @as(usize, row_start) * @as(usize, total_cols);
    @memcpy(out, src[start_elem .. start_elem + out.len]);
    return out;
}

pub fn sliceColsF16(
    allocator: std.mem.Allocator,
    src: []const u16,
    rows: u32,
    total_cols: u32,
    col_start: u32,
    col_count: u32,
) ![]u16 {
    const out = try allocator.alloc(u16, @as(usize, rows) * @as(usize, col_count));
    for (0..@as(usize, rows)) |ri| {
        const s_off = ri * @as(usize, total_cols) + @as(usize, col_start);
        const d_off = ri * @as(usize, col_count);
        @memcpy(out[d_off .. d_off + @as(usize, col_count)], src[s_off .. s_off + @as(usize, col_count)]);
    }
    return out;
}

pub fn prepareDraftInputs(
    anchor_tok: u32,
    mask_token_id: u32,
    block_w: usize,
    carry_len: usize,
    carry_ids: *const [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32,
    carry_wts: *const [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32,
    out_ids: *[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32,
    out_wts: *[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32,
) void {
    @memset(out_ids, mask_token_id);
    @memset(out_wts, 0.0);
    for (0..block_w) |row| {
        out_wts[row * CARRY_TOPK] = 1.0;
    }
    out_ids[0] = anchor_tok;

    const eff_carry = @min(carry_len, block_w -| 1);
    for (0..eff_carry) |ci| {
        const dst_row = (1 + ci) * CARRY_TOPK;
        const src_row = ci * CARRY_TOPK;
        @memcpy(out_ids[dst_row .. dst_row + CARRY_TOPK], carry_ids[src_row .. src_row + CARRY_TOPK]);
        @memcpy(out_wts[dst_row .. dst_row + CARRY_TOPK], carry_wts[src_row .. src_row + CARRY_TOPK]);
    }
}

pub fn mergePartCandidatesHost(
    tp_world: usize,
    m_tokens: usize,
    topk: usize,
    vocab_offs: []const u32,
    part_vals: []const f32,
    part_ids: []const u32,
    out_argmax: ?*[MAX_SOLOSPEC_BLOCK]u32,
    out_carry_ids: ?*[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32,
    out_carry_wts: ?*[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32,
) void {
    const row_cand = CARRY_PARTS * topk;
    const per_rank = m_tokens * row_cand;
    for (0..m_tokens) |t| {
        var best_v: [CARRY_TOPK]f32 = @splat(-1.0e30);
        var best_id: [CARRY_TOPK]u32 = @splat(std.math.maxInt(u32));
        for (0..tp_world) |r| {
            const base = r * per_rank + t * row_cand;
            const v_off = vocab_offs[r];
            for (0..row_cand) |ci| {
                const raw_id = part_ids[base + ci];
                if (raw_id == std.math.maxInt(u32)) continue;
                const gid = raw_id + v_off;
                const val = part_vals[base + ci];
                var dup = false;
                for (0..topk) |k| {
                    if (best_id[k] == gid) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                var ins: ?usize = null;
                for (0..topk) |k| {
                    if (val > best_v[k] or (val == best_v[k] and gid < best_id[k])) {
                        ins = k;
                        break;
                    }
                }
                if (ins) |pos| {
                    var j: usize = topk - 1;
                    while (j > pos) : (j -= 1) {
                        best_v[j] = best_v[j - 1];
                        best_id[j] = best_id[j - 1];
                    }
                    best_v[pos] = val;
                    best_id[pos] = gid;
                }
            }
        }
        if (out_argmax) |oa| oa[t] = best_id[0];
        if (out_carry_ids) |cids| {
            if (out_carry_wts) |cwts| {
                const max_v = best_v[0];
                var sum_e: f32 = 0.0;
                for (0..topk) |k| {
                    const e = if (best_id[k] != std.math.maxInt(u32)) @exp(best_v[k] - max_v) else 0.0;
                    cids[t * CARRY_TOPK + k] = if (best_id[k] != std.math.maxInt(u32)) best_id[k] else best_id[0];
                    cwts[t * CARRY_TOPK + k] = e;
                    sum_e += e;
                }
                const inv_e: f32 = if (sum_e > 0.0) (1.0 / sum_e) else 1.0;
                for (0..topk) |k| cwts[t * CARRY_TOPK + k] *= inv_e;
                for (topk..CARRY_TOPK) |k| {
                    cids[t * CARRY_TOPK + k] = best_id[0];
                    cwts[t * CARRY_TOPK + k] = 0.0;
                }
            }
        }
    }
}

pub fn extractCarryFromLogitsHost(
    logits: []const f32,
    m_tokens: usize,
    vocab_size: usize,
    softcap: f32,
    mask_token_id: u32,
    topk: usize,
    out_ids: *[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32,
    out_wts: *[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32,
) void {
    const eff_k = @min(topk, CARRY_TOPK);
    for (0..m_tokens) |t| {
        const row = logits[t * vocab_size ..][0..vocab_size];
        var best_v: [CARRY_TOPK]f32 = @splat(-std.math.inf(f32));
        var best_id: [CARRY_TOPK]u32 = @splat(0);
        var selected: [CARRY_TOPK]bool = @splat(false);
        for (row, 0..) |raw_v, vid_usize| {
            const vid: u32 = @intCast(vid_usize);
            if (vid == mask_token_id) continue;
            const val: f32 = if (softcap > 0.0) @floatCast(std.math.tanh(@as(f64, raw_v) / @as(f64, softcap)) * @as(f64, softcap)) else raw_v;
            if (!std.math.isFinite(val)) continue;
            var ins: ?usize = null;
            for (0..eff_k) |k| {
                if (!selected[k] or val > best_v[k]) {
                    ins = k;
                    break;
                }
            }
            if (ins) |pos| {
                var j: usize = eff_k - 1;
                while (j > pos) : (j -= 1) {
                    best_v[j] = best_v[j - 1];
                    best_id[j] = best_id[j - 1];
                    selected[j] = selected[j - 1];
                }
                best_v[pos] = val;
                best_id[pos] = vid;
                selected[pos] = true;
            }
        }
        const fallback_id: u32 = if (selected[0]) best_id[0] else 0;
        const max_v: f32 = if (selected[0]) best_v[0] else 0.0;
        var sum_e: f32 = 0.0;
        for (0..eff_k) |k| {
            if (selected[k]) {
                const e = @exp(best_v[k] - max_v);
                out_ids[t * CARRY_TOPK + k] = best_id[k];
                out_wts[t * CARRY_TOPK + k] = e;
                sum_e += e;
            } else {
                out_ids[t * CARRY_TOPK + k] = fallback_id;
                out_wts[t * CARRY_TOPK + k] = 0.0;
            }
        }
        const inv: f32 = if (sum_e > 0.0) 1.0 / sum_e else 1.0;
        for (0..eff_k) |k| out_wts[t * CARRY_TOPK + k] *= inv;
        for (eff_k..CARRY_TOPK) |k| {
            out_ids[t * CARRY_TOPK + k] = fallback_id;
            out_wts[t * CARRY_TOPK + k] = 0.0;
        }
    }
}

test "parseAdapterConfigJson validates LORA, scaling, DoRA rejection, and optional fields" {
    const alloc = std.testing.allocator;
    const cfg = try parseAdapterConfigJson(alloc,
        \\{
        \\  "peft_type": "LORA",
        \\  "r": 128,
        \\  "lora_alpha": 256,
        \\  "use_dora": false,
        \\  "block_size": 16,
        \\  "mask_token_id": 248077,
        \\  "carry_topk": 8,
        \\  "lora_off_at_seed": true
        \\}
    );
    try std.testing.expectEqual(@as(u32, 128), cfg.r);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), cfg.scaling, 1e-6);
    try std.testing.expectEqual(@as(u32, 16), cfg.block_size);
    try std.testing.expectEqual(@as(?u32, 248077), cfg.mask_token_id);
    try std.testing.expect(cfg.lora_off_at_seed);

    const clamped_hi = try parseAdapterConfigJson(alloc,
        \\{"peft_type": "LORA", "r": 16, "lora_alpha": 32, "block_size": 64}
    );
    try std.testing.expectEqual(MAX_SOLOSPEC_BLOCK, clamped_hi.block_size);

    try std.testing.expectError(error.UnsupportedSoloSpecDora, parseAdapterConfigJson(alloc,
        \\{"peft_type": "LORA", "r": 64, "lora_alpha": 128, "use_dora": true}
    ));

    const rslora = try parseAdapterConfigJson(alloc,
        \\{"peft_type": "LORA", "r": 16, "lora_alpha": 32, "use_rslora": true}
    );
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), rslora.scaling, 1e-6);
}

test "parseLoraKey routes QSA, GDN, and mixer LoRA keys" {
    const k1 = parseLoraKey("base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight").?;
    try std.testing.expectEqual(@as(u32, 3), k1.layer_idx);
    try std.testing.expectEqual(ProjectionKind.q_proj, k1.proj);
    try std.testing.expect(!k1.is_lora_b);

    const k2 = parseLoraKey("base_model.model.layers.17.linear_attn.out_proj.lora_B.default.weight").?;
    try std.testing.expectEqual(@as(u32, 17), k2.layer_idx);
    try std.testing.expectEqual(ProjectionKind.out_proj, k2.proj);
    try std.testing.expect(k2.is_lora_b);

    const k3 = parseLoraKey("model.layers.2.linear_attn.in_proj_qkv.lora_A.weight").?;
    try std.testing.expectEqual(ProjectionKind.in_proj_qkv, k3.proj);
    try std.testing.expect(k3.proj.isGdn());

    try std.testing.expect(parseLoraKey("model.layers.0.mlp.gate_proj.lora_A.weight") == null);
}

test "resolveMaskTokenIdFromTokenizerJson detects <|fim_pad|>" {
    const alloc = std.testing.allocator;
    const tok_json =
        \\{
        \\  "added_tokens": [
        \\    {"id": 248076, "content": "<|fim_middle|>"},
        \\    {"id": 248077, "content": "<|fim_pad|>"}
        \\  ]
        \\}
    ;
    try std.testing.expectEqual(@as(?u32, 248077), resolveMaskTokenIdFromTokenizerJson(alloc, tok_json));

    const tok_pri =
        \\{
        \\  "added_tokens": [{"id": 99, "content": "[MASK]"}],
        \\  "model": {"vocab": {"<|fim_pad|>": 248077}}
        \\}
    ;
    try std.testing.expectEqual(@as(?u32, 248077), resolveMaskTokenIdFromTokenizerJson(alloc, tok_pri));
}

test "loadSafetensorsFromSlice converts BF16/F32 LoRA tensors and slices for TP" {
    const alloc = std.testing.allocator;

    // Build minimal synthetic safetensors with 1 BF16 lora_A [2, 4] and 1 F32 lora_B [6, 2]
    const hdr =
        \\{"base_model.model.layers.5.self_attn.o_proj.lora_A.weight":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]},"base_model.model.layers.5.self_attn.o_proj.lora_B.weight":{"dtype":"F32","shape":[6,2],"data_offsets":[16,64]}}
    ;
    var buf = try alloc.alloc(u8, 8 + hdr.len + 64);
    defer alloc.free(buf);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8 .. 8 + hdr.len], hdr);
    const pay = buf[8 + hdr.len ..];

    // BF16 for 1.5 is 0x3FC0, 2.0 is 0x4000
    for (0..8) |i| {
        const val_f32: f32 = @as(f32, @floatFromInt(i + 1)) * 0.5;
        const bf: u16 = @intCast(@as(u32, @bitCast(val_f32)) >> 16);
        std.mem.writeInt(u16, pay[i * 2 ..][0..2], bf, .little);
    }
    for (0..12) |i| {
        const val_f32: f32 = -@as(f32, @floatFromInt(i + 1)) * 0.25;
        std.mem.writeInt(u32, pay[16 + i * 4 ..][0..4], @bitCast(val_f32), .little);
    }

    const cfg = AdapterConfig{ .r = 2, .lora_alpha = 4.0, .scaling = 2.0 };
    var bundle = try loadSafetensorsFromSlice(alloc, cfg, &.{buf});
    defer bundle.deinit();

    try std.testing.expectEqual(@as(usize, 1), bundle.pairs.len);
    const p = bundle.pairs[0];
    try std.testing.expectEqual(@as(u32, 5), p.layer_idx);
    try std.testing.expectEqual(ProjectionKind.o_proj, p.proj);
    try std.testing.expectEqual(@as(u32, 4), p.in_features);
    try std.testing.expectEqual(@as(u32, 6), p.out_features);
    const a0: f32 = @floatCast(@as(f16, @bitCast(p.a_f16[0])));
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), a0, 1e-2);
    const b1: f32 = @floatCast(@as(f16, @bitCast(p.b_f16[1])));
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), b1, 1e-3);

    const a_col_slice = try sliceColsF16(alloc, p.a_f16, p.r, p.in_features, 2, 2);
    defer alloc.free(a_col_slice);
    try std.testing.expectEqual(p.a_f16[2], a_col_slice[0]);
    try std.testing.expectEqual(p.a_f16[6], a_col_slice[2]);
}

test "SoloSpec prediction carry extraction, shift, and TP candidate merge" {
    var ids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(0);
    var wts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(0.0);

    const logits = [_]f32{
        0.1, 1.0,  3.0, -1.0, 99.0, 2.0,
        4.0, -2.0, 0.0, 4.0,  50.0, -5.0,
    };
    extractCarryFromLogitsHost(&logits, 2, 6, 0.0, 4, 3, &ids, &wts);
    try std.testing.expectEqual(@as(u32, 2), ids[0]);
    try std.testing.expectEqual(@as(u32, 5), ids[1]);
    try std.testing.expectEqual(@as(u32, 1), ids[2]);
    try std.testing.expect(ids[0] != 4 and ids[1] != 4 and ids[2] != 4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), wts[0] + wts[1] + wts[2], 1e-5);

    var draft_ids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = undefined;
    var draft_wts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = undefined;
    prepareDraftInputs(42, 4, 4, 1, &ids, &wts, &draft_ids, &draft_wts);
    try std.testing.expectEqual(@as(u32, 42), draft_ids[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), draft_wts[0], 1e-6);
    try std.testing.expectEqual(@as(u32, 2), draft_ids[CARRY_TOPK + 0]);
    try std.testing.expectEqual(@as(u32, 5), draft_ids[CARRY_TOPK + 1]);
    try std.testing.expectEqual(@as(u32, 4), draft_ids[2 * CARRY_TOPK]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), draft_wts[2 * CARRY_TOPK], 1e-6);
    try std.testing.expectEqual(@as(u32, 4), draft_ids[3 * CARRY_TOPK]);

    const m_toks: usize = 1;
    const tk: usize = 2;
    const rc = CARRY_PARTS * tk;
    const pv = try std.testing.allocator.alloc(f32, 2 * rc);
    defer std.testing.allocator.free(pv);
    const pi = try std.testing.allocator.alloc(u32, 2 * rc);
    defer std.testing.allocator.free(pi);
    @memset(pv, -1.0e30);
    @memset(pi, std.math.maxInt(u32));
    pv[0] = 2.5;
    pi[0] = 7;
    pv[rc + 0] = 4.5;
    pi[rc + 0] = 3;
    pv[rc + 1] = 1.5;
    pi[rc + 1] = 1;
    var am: [MAX_SOLOSPEC_BLOCK]u32 = @splat(0);
    var mc_ids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(0);
    var mc_wts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(0.0);
    mergePartCandidatesHost(2, m_toks, tk, &.{ 0, 100 }, pv, pi, &am, &mc_ids, &mc_wts);
    try std.testing.expectEqual(@as(u32, 103), am[0]);
    try std.testing.expectEqual(@as(u32, 103), mc_ids[0]);
    try std.testing.expectEqual(@as(u32, 7), mc_ids[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), mc_wts[0] + mc_wts[1], 1e-5);

    var mc_ids_only: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(0);
    var mc_wts_only: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(0.0);
    mergePartCandidatesHost(2, m_toks, tk, &.{ 0, 100 }, pv, pi, null, &mc_ids_only, &mc_wts_only);
    try std.testing.expectEqualSlices(u32, &mc_ids, &mc_ids_only);
    try std.testing.expectApproxEqAbs(mc_wts[0], mc_wts_only[0], 1e-6);

    var u_ids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(99);
    var u_wts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(99.0);
    const edge_logits = [_]f32{ 9.0, -1.0e30 };
    extractCarryFromLogitsHost(&edge_logits, 1, 2, 0.0, 0, 2, &u_ids, &u_wts);
    try std.testing.expectEqual(@as(u32, 1), u_ids[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), u_wts[0], 1e-6);
    try std.testing.expectEqual(@as(u32, 1), u_ids[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), u_wts[1], 1e-6);
}

test "loadSafetensorsFromSlice rejects empty bundles and duplicate projections" {
    const alloc = std.testing.allocator;
    const empty_hdr = "{}";
    var empty_buf = try alloc.alloc(u8, 8 + empty_hdr.len);
    defer alloc.free(empty_buf);
    std.mem.writeInt(u64, empty_buf[0..8], empty_hdr.len, .little);
    @memcpy(empty_buf[8..], empty_hdr);
    const cfg = AdapterConfig{ .r = 2, .lora_alpha = 4.0, .scaling = 2.0 };
    try std.testing.expectError(error.EmptySoloSpecAdapter, loadSafetensorsFromSlice(alloc, cfg, &.{empty_buf}));

    const dup_hdr =
        \\{"base_model.model.layers.0.self_attn.q_proj.lora_A.weight":{"dtype":"F16","shape":[2,4],"data_offsets":[0,16]},"base_model.model.layers.0.self_attn.q_proj.lora_B.weight":{"dtype":"F16","shape":[4,2],"data_offsets":[16,32]}}
    ;
    var dup_buf = try alloc.alloc(u8, 8 + dup_hdr.len + 32);
    defer alloc.free(dup_buf);
    std.mem.writeInt(u64, dup_buf[0..8], dup_hdr.len, .little);
    @memcpy(dup_buf[8 .. 8 + dup_hdr.len], dup_hdr);
    @memset(dup_buf[8 + dup_hdr.len ..], 0);
    try std.testing.expectError(error.DuplicateLoraMatrix, loadSafetensorsFromSlice(alloc, cfg, &.{ dup_buf, dup_buf }));
}

test "SoloSpec clampBlockSize, StrideBankSchedule, lossy MoE union, and TP=4 carry merge" {
    const alloc = std.testing.allocator;

    // Auto-clamp: 32 -> 16 at ctx >= 128K, 32 -> 8 under MoE offload, respects slot/lossy_topk budget.
    try std.testing.expectEqual(@as(usize, 32), clampBlockSize(32, 64, 512, 65_536, false, 0, 8, 0));
    try std.testing.expectEqual(@as(usize, 16), clampBlockSize(32, 64, 512, 131_072, false, 0, 8, 0));
    try std.testing.expectEqual(@as(usize, 16), clampBlockSize(32, 64, 512, 262_144, false, 0, 8, 0));
    try std.testing.expectEqual(@as(usize, 8), clampBlockSize(32, 64, 512, 65_536, true, 64, 8, 0));
    try std.testing.expectEqual(@as(usize, 4), clampBlockSize(32, 64, 512, 65_536, true, 32, 8, 0));
    try std.testing.expectEqual(@as(usize, 8), clampBlockSize(32, 64, 512, 65_536, true, 32, 8, 4));
    // With OFFLOAD_MAX_BLOCK raised to 32 (§10A), abundant VRAM slots scale up to block 32 safely.
    try std.testing.expectEqual(@as(usize, 32), OFFLOAD_MAX_BLOCK);
    try std.testing.expectEqual(@as(usize, 32), clampBlockSize(32, 64, 512, 65_536, true, 256, 8, 0));
    try std.testing.expectEqual(@as(usize, 6), clampBlockSize(32, 6, 512, 65_536, false, 0, 8, 0));

    // Monotonic overflow-checked scratch sizing across block sizes 8 -> 16 -> 32.
    const scr8 = try checkedSoloSpecRuntimeScratchBytesForBlock(8, 64, 3072, 65536, 4096, 8);
    const scr16 = try checkedSoloSpecRuntimeScratchBytesForBlock(16, 64, 3072, 65536, 4096, 8);
    const scr32 = try checkedSoloSpecRuntimeScratchBytesForBlock(32, 64, 3072, 65536, 4096, 8);
    try std.testing.expect(scr8 < scr16 and scr16 < scr32);
    try std.testing.expectEqual(scr32, try checkedSoloSpecRuntimeScratchBytesForBlock(64, 64, 3072, 65536, 4096, 8));
    try std.testing.expectError(error.ArithmeticOverflow, checkedSoloSpecRuntimeScratchBytesForBlock(32, 64, 3072, std.math.maxInt(usize) / 2, 4096, 8));

    // Shared architecture validation for Mistral-5 / Inkling-2 rollout.
    const valid_cfg = AdapterConfig{ .r = 64, .lora_alpha = 128.0, .scaling = 2.0, .block_size = 32, .mask_token_id = 200000, .moe_top_k = 8, .carry_topk = 8 };
    try validateAdapterForArch(&valid_cfg, 44, 262144, 512);
    var bad_mask = valid_cfg;
    bad_mask.mask_token_id = 262144;
    try std.testing.expectError(error.InvalidSoloSpecMaskTokenId, validateAdapterForArch(&bad_mask, 44, 262144, 512));
    var bad_topk = valid_cfg;
    bad_topk.moe_top_k = 17;
    try std.testing.expectError(error.InvalidSoloSpecMoeTopK, validateAdapterForArch(&bad_topk, 44, 262144, 512));
    try std.testing.expectEqual(@as(u32, 4), effectiveDraftMoeTopk(8, 4));
    try std.testing.expectEqual(@as(u32, 8), effectiveDraftMoeTopk(8, 0));
    try std.testing.expectEqual(@as(u32, 8), effectiveDraftMoeTopk(8, 12));

    // Stride-banked snapshots: 4..8 banks, 0..3 remainder replay at block_w <= 32.
    const s8 = StrideBankSchedule.plan(8, MIN_SNAP_BANKS, MAX_SNAP_BANKS);
    try std.testing.expectEqual(@as(usize, 8), s8.num_banks);
    try std.testing.expectEqual(@as(usize, 1), s8.stride);
    for (0..8) |c| try std.testing.expectEqual(@as(usize, 0), s8.replayLen(c));

    const s16 = StrideBankSchedule.plan(16, MIN_SNAP_BANKS, MAX_SNAP_BANKS);
    try std.testing.expectEqual(@as(usize, 8), s16.num_banks);
    try std.testing.expectEqual(@as(usize, 2), s16.stride);
    try std.testing.expectEqual(@as(usize, 7), s16.bankIndexForCommit(15));
    try std.testing.expectEqual(@as(usize, 1), s16.replayLen(15));

    const s32 = StrideBankSchedule.plan(32, MIN_SNAP_BANKS, MAX_SNAP_BANKS);
    try std.testing.expectEqual(@as(usize, 8), s32.num_banks);
    try std.testing.expectEqual(@as(usize, 4), s32.stride);
    for (0..32) |c| {
        const rep = s32.replayLen(c);
        try std.testing.expect(rep <= 3);
        try std.testing.expectEqual(c, s32.bankPosOffset(s32.bankIndexForCommit(c)) + rep);
    }
    try std.testing.expectEqual(@as(usize, 0), s32.bestValidBankForCommit(19, 1));
    try std.testing.expectEqual(@as(usize, 2), s32.bestValidBankForCommit(11, 0b0000_0101));
    try std.testing.expectEqual(@as(usize, 4), s32.bestValidBankForCommit(19, 0b0001_0001));
    try std.testing.expect(!s32.isBankBoundary(0));
    try std.testing.expectEqual(@as(?usize, null), s32.bankForStep(3));
    try std.testing.expectEqual(@as(?usize, 1), s32.bankForStep(4));
    try std.testing.expectEqual(@as(?usize, 7), s32.bankForStep(28));
    try std.testing.expectEqual(@as(?usize, null), s32.bankForStep(32));
    try std.testing.expectEqual(@as(?usize, 1), s16.bankForStep(2));
    try std.testing.expectEqual(@as(?usize, 7), s8.bankForStep(7));

    // Lossy block-shared expert union prefers resident & frequent experts, caps to slot_budget, renormalizes weights.
    var rids = [_]u32{ 1, 2, 1, 3, 4, 5 };
    var rwts = [_]f32{ 0.6, 0.4, 0.5, 0.5, 0.7, 0.3 };
    var resident = [_]bool{ false, false, false, true, false, false }; // expert 3 is resident
    var uniq: [4]u32 = undefined;
    const kept_n = try buildLossyBlockExpertUnion(alloc, &rids, &rwts, 3, 2, 6, 2, &resident, &uniq);
    try std.testing.expectEqual(@as(usize, 2), kept_n);
    try std.testing.expectEqual(@as(u32, 3), uniq[0]); // resident first
    try std.testing.expectEqual(@as(u32, 1), uniq[1]); // most frequent non-resident next
    for (rids) |rid| try std.testing.expect(rid == 3 or rid == 1);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), rwts[0] + rwts[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), rwts[2] + rwts[3], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), rwts[4] + rwts[5], 1e-5);

    // TP=4 carry merge across m_tokens = 16 with tie-break and sentinel 0xFFFFFFFF handling.
    const w: usize = 4;
    const m_toks: usize = 16;
    const tk: usize = 4;
    const rc = CARRY_PARTS * tk;
    const pv = try alloc.alloc(f32, w * m_toks * rc);
    defer alloc.free(pv);
    const pi = try alloc.alloc(u32, w * m_toks * rc);
    defer alloc.free(pi);
    @memset(pv, -1.0e30);
    @memset(pi, std.math.maxInt(u32));
    for (0..m_toks) |t| {
        // Tie at value 5.0 between rank 2 gid=205 and rank 1 gid=102 -> gid 102 must win.
        pv[(1 * m_toks + t) * rc + 0] = 5.0;
        pi[(1 * m_toks + t) * rc + 0] = 2;
        pv[(2 * m_toks + t) * rc + 0] = 5.0;
        pi[(2 * m_toks + t) * rc + 0] = 5;
        // Duplicate of gid 102 must be suppressed.
        pv[(1 * m_toks + t) * rc + 1] = 5.0;
        pi[(1 * m_toks + t) * rc + 1] = 2;
        pv[(3 * m_toks + t) * rc + 0] = 4.0;
        pi[(3 * m_toks + t) * rc + 0] = 9;
        pv[(0 * m_toks + t) * rc + 0] = 3.0;
        pi[(0 * m_toks + t) * rc + 0] = @intCast(t);
    }
    var am: [MAX_SOLOSPEC_BLOCK]u32 = @splat(0);
    var cids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(0);
    var cwts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(0.0);
    mergePartCandidatesHost(w, m_toks, tk, &.{ 0, 100, 200, 300 }, pv, pi, &am, &cids, &cwts);
    for (0..m_toks) |t| {
        try std.testing.expectEqual(@as(u32, 102), am[t]);
        try std.testing.expectEqual(@as(u32, 102), cids[t * CARRY_TOPK + 0]);
        try std.testing.expectEqual(@as(u32, 205), cids[t * CARRY_TOPK + 1]);
        try std.testing.expectEqual(@as(u32, 309), cids[t * CARRY_TOPK + 2]);
        try std.testing.expectEqual(@as(u32, @intCast(t)), cids[t * CARRY_TOPK + 3]);
        var wsum: f32 = 0.0;
        for (0..tk) |k| wsum += cwts[t * CARRY_TOPK + k];
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), wsum, 1e-5);
    }
}

test "SharkQuant solospec_config.json parsing, PLE top1 carry pad, and shared MoE routing" {
    const alloc = std.testing.allocator;
    var cfg = try parseAdapterConfigJson(alloc,
        \\{"peft_type":"LORA","r":128,"lora_alpha":256,"use_dora":false}
    );
    try applySoloSpecConfigJson(alloc, &cfg,
        \\{
        \\  "base_model": "ukisai/Swift-Qwen4-35B-A3B",
        \\  "model_type": "qwen4_moe",
        \\  "mask_token_id": 248063,
        \\  "carry_top_k": 8,
        \\  "block_size": 16,
        \\  "moe_routing": "shared",
        \\  "moe_top_k": 8,
        \\  "moe_shared_row_weights": [0, 10, 8, 7, 6, 5, 4, 3, 2.5, 2, 1.5, 1, 1, 1, 1, 1],
        \\  "ple_draft_input_mode": "top1_carry_or_mask",
        \\  "qsa_draft_attention": "bidirectional_block",
        \\  "litetree_enabled": true,
        \\  "litetree_num_drafts": 7,
        \\  "litetree_num_candidates": 20,
        \\  "batched_tree_verification": true,
        \\  "recommended_tree_nodes": 12,
        \\  "litetree_depth15_path": "litetree",
        \\  "litetree_depth31_path": "litetree_depth31/litetree",
        \\  "mode": "two-pass"
        \\}
    );
    try std.testing.expectEqual(@as(?u32, 248063), cfg.mask_token_id);
    try std.testing.expectEqual(@as(u32, 8), cfg.carry_topk);
    try std.testing.expectEqual(@as(u32, 16), cfg.block_size);
    try std.testing.expectEqual(SoloSpecMode.two_pass, cfg.mode);
    try std.testing.expectEqual(MoeRoutingMode.shared, cfg.moe_routing);
    try std.testing.expectEqual(@as(?u32, 8), cfg.moe_top_k);
    try std.testing.expectEqual(@as(usize, 16), cfg.moe_shared_row_weights_len);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), cfg.moe_shared_row_weights[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), cfg.moe_shared_row_weights[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), cfg.moe_shared_row_weights[8], 1e-6);
    try std.testing.expectEqual(PleDraftInputMode.top1_carry_or_mask, cfg.ple_draft_input_mode);
    try std.testing.expectEqual(QsaDraftAttentionMode.bidirectional_block, cfg.qsa_draft_attention);
    try std.testing.expect(cfg.litetree_enabled);
    try std.testing.expectEqual(@as(u32, 7), cfg.litetree_num_drafts);
    try std.testing.expectEqual(@as(u32, 20), cfg.litetree_num_candidates);
    try std.testing.expectEqual(@as(u32, 12), cfg.recommended_tree_nodes);
    try std.testing.expect(cfg.batched_tree_verification);
    try std.testing.expectEqualStrings("litetree", cfg.litetreeDepth15Path());
    try std.testing.expectEqualStrings("litetree_depth31/litetree", cfg.litetreeDepth31Path());

    // PLE draft input fill: top1_carry_or_mask uses carry_top1 where valid, else mask_token_id.
    var cids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(0);
    cids[0 * CARRY_TOPK] = 777;
    cids[1 * CARRY_TOPK] = 888;
    var pad: [4]u32 = undefined;
    fillPleDraftPad(.top1_carry_or_mask, 248063, 4, true, 2, &cids, &pad);
    try std.testing.expectEqualSlices(u32, &.{ 777, 888, 248063, 248063 }, &pad);
    fillPleDraftPad(.mask, 248063, 4, true, 2, &cids, &pad);
    try std.testing.expectEqualSlices(u32, &.{ 248063, 248063, 248063, 248063 }, &pad);

    // Block-shared MoE routing ignores row 0 (weight 0), pools rows 1..2, broadcasts identical IDs, renormalizes.
    const rlogits = [_]f32{
        20.0, 0.0, 0.0, 0.0, // row 0: weight 0 -> expert 0 must NOT win!
        0.0, 10.0, 9.0, 0.0, // row 1: weight 10 -> experts 1, 2 dominate
        0.0, 8.0, 10.0, 0.0, // row 2: weight 8  -> experts 2, 1 dominate
    };
    var out_ids: [3 * 2]u32 = undefined;
    var out_wts: [3 * 2]f32 = undefined;
    const rw = [_]f32{ 0.0, 10.0, 8.0 };
    try poolSharedMoeDraftRoutingHost(alloc, &rlogits, 3, 4, 2, &rw, true, &out_ids, &out_wts);
    // Pooled: row 1 (w=10) ~ [0, 7.31, 2.69, 0] + row 2 (w=8) ~ [0, 0.95, 7.05, 0] => [0, 8.26, 9.74, 0]
    try std.testing.expectEqual(@as(u32, 2), out_ids[0]);
    try std.testing.expectEqual(@as(u32, 1), out_ids[1]);
    try std.testing.expectEqualSlices(u32, out_ids[0..2], out_ids[2..4]);
    try std.testing.expectEqualSlices(u32, out_ids[0..2], out_ids[4..6]);
    for (0..3) |t| {
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), out_wts[t * 2] + out_wts[t * 2 + 1], 1e-5);
    }

    // LiteTree VRAM estimate sanity.
    const lt_vram = computeSoloSpecLiteTreeVramBytes(.{
        .d_embed = 2048,
        .depth = 15,
        .topk = 20,
        .r = 256,
        .d_h = 2048,
        .hid = 256,
        .m_h = 32,
    }, 16);
    try std.testing.expect(lt_vram > 4 * 1024 * 1024 and lt_vram < 32 * 1024 * 1024);

    // Oversized LiteTree paths (>128 B) must be rejected rather than truncated.
    var long_path_buf: [129]u8 = @splat('a');
    const long_p15 = try std.fmt.allocPrint(alloc, "{{\"litetree_depth15_path\":\"{s}\"}}", .{&long_path_buf});
    defer alloc.free(long_p15);
    const long_p31 = try std.fmt.allocPrint(alloc, "{{\"litetree_depth31_path\":\"{s}\"}}", .{&long_path_buf});
    defer alloc.free(long_p31);
    try std.testing.expectError(error.LiteTreePathTooLong, applySoloSpecConfigJson(alloc, &cfg, long_p15));
    try std.testing.expectError(error.LiteTreePathTooLong, applySoloSpecConfigJson(alloc, &cfg, long_p31));

    // Adapter moe_top_k validation and precedence against CLI lossy override.
    try std.testing.expectError(error.InvalidSoloSpecMoeTopK, applySoloSpecConfigJson(alloc, &cfg, "{\"moe_top_k\":0}"));
    try std.testing.expectError(error.InvalidSoloSpecMoeTopK, applySoloSpecConfigJson(alloc, &cfg, "{\"moe_top_k\":17}"));
    try std.testing.expectEqual(@as(u32, 4), effectiveDraftMoeTopkWithAdapter(8, 0, 4));
    try std.testing.expectEqual(@as(u32, 3), effectiveDraftMoeTopkWithAdapter(8, 3, 4));
    try std.testing.expectEqual(@as(u32, 8), effectiveDraftMoeTopkWithAdapter(8, 0, 12));
    try std.testing.expectEqual(@as(u32, 8), effectiveDraftMoeTopkWithAdapter(8, 0, null));

    // QSA draft attention mode gating: causal adapters must NOT enable bidir flags.
    try std.testing.expect(isQsaBidirDraftActive(true, .bidirectional_block));
    try std.testing.expect(!isQsaBidirDraftActive(true, .causal));
    try std.testing.expect(!isQsaBidirDraftActive(false, .bidirectional_block));
    try std.testing.expectEqual(QsaDraftAttentionMode.causal, QsaDraftAttentionMode.fromStr("causal").?);
}

test "MLX One-Pass Glimmer adapter config, lowercase keys, and transposed matrix loading" {
    const alloc = std.testing.allocator;
    const cfg_peft = try parseAdapterConfigJson(alloc,
        \\{"peft_type":"LORA","mode":"onepass","r":64,"lora_alpha":128,"trained_width":16,"mask_token_id":201818}
    );
    try std.testing.expectEqual(SoloSpecMode.onepass, cfg_peft.mode);
    try std.testing.expectEqual(@as(u32, 64), cfg_peft.r);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), cfg_peft.scaling, 1e-6);
    try std.testing.expectEqual(@as(?u32, 16), cfg_peft.trained_width);
    try std.testing.expectEqual(@as(u32, 16), cfg_peft.block_size);
    try std.testing.expectEqual(@as(?u32, 201818), cfg_peft.mask_token_id);

    const cfg_mlx = try parseAdapterConfigJson(alloc,
        \\{"mode":"onepass","lora_parameters":{"rank":64,"scale":2.0,"dropout":0.0},"trained_width":8,"mask_token_id":201818}
    );
    try std.testing.expectEqual(SoloSpecMode.onepass, cfg_mlx.mode);
    try std.testing.expectEqual(@as(u32, 64), cfg_mlx.r);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), cfg_mlx.scaling, 1e-6);
    try std.testing.expectEqual(@as(?u32, 8), cfg_mlx.trained_width);
    try std.testing.expectEqual(@as(?u32, 201818), cfg_mlx.mask_token_id);

    const pk_a = parseLoraKey("model.layers.5.self_attn.q_proj.lora_a").?;
    try std.testing.expectEqual(@as(u32, 5), pk_a.layer_idx);
    try std.testing.expectEqual(ProjectionKind.q_proj, pk_a.proj);
    try std.testing.expect(!pk_a.is_lora_b);
    try std.testing.expect(pk_a.is_mlx_lower);

    const pk_b = parseLoraKey("model.layers.5.self_attn.q_proj.lora_b.weight").?;
    try std.testing.expect(pk_b.is_lora_b);
    try std.testing.expect(pk_b.is_mlx_lower);

    const a_vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const b_vals = [_]f32{ 10, 20, 30, 40, 50, 60 };
    const hdr =
        \\{"model.layers.0.self_attn.q_proj.lora_a":{"dtype":"F32","shape":[4,2],"data_offsets":[0,32]},"model.layers.0.self_attn.q_proj.lora_b":{"dtype":"F32","shape":[2,3],"data_offsets":[32,56]}}
    ;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(alloc);
    var hdr_len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_le, @intCast(hdr.len), .little);
    try buf.appendSlice(alloc, &hdr_len_le);
    try buf.appendSlice(alloc, hdr);
    try buf.appendSlice(alloc, std.mem.sliceAsBytes(&a_vals));
    try buf.appendSlice(alloc, std.mem.sliceAsBytes(&b_vals));

    var bundle = try loadSafetensorsFromSlice(alloc, .{
        .r = 2,
        .lora_alpha = 4.0,
        .scaling = 2.0,
        .mode = .onepass,
    }, &.{buf.items});
    defer bundle.deinit();
    try std.testing.expectEqual(@as(usize, 1), bundle.pairs.len);
    const p = bundle.pairs[0];
    try std.testing.expectEqual(@as(u32, 2), p.r);
    try std.testing.expectEqual(@as(u32, 4), p.in_features);
    try std.testing.expectEqual(@as(u32, 3), p.out_features);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), @as(f32, @floatCast(@as(f16, @bitCast(p.a_f16[0])))), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), @as(f32, @floatCast(@as(f16, @bitCast(p.a_f16[1])))), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), @as(f32, @floatCast(@as(f16, @bitCast(p.a_f16[4])))), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), @as(f32, @floatCast(@as(f16, @bitCast(p.b_f16[0])))), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 40.0), @as(f32, @floatCast(@as(f16, @bitCast(p.b_f16[1])))), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 30.0), @as(f32, @floatCast(@as(f16, @bitCast(p.b_f16[4])))), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 60.0), @as(f32, @floatCast(@as(f16, @bitCast(p.b_f16[5])))), 1e-3);
}

test "oneiron Muse-Glimmer-1.5-30B-SoloSpec-MLX exact config bundle and PEFT F32 key layout" {
    const alloc = std.testing.allocator;
    var cfg = try parseAdapterConfigJson(alloc,
        \\{"base_model_name_or_path":"meta-models/Muse-Glimmer-1.5-30B-INT4","bias":"none","inference_mode":true,"lora_alpha":128,"lora_dropout":0.0,"peft_type":"LORA","r":64,"target_modules":["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj"],"task_type":"CAUSAL_LM"}
    );
    try applySoloSpecConfigJson(alloc, &cfg,
        \\{"mask_token_id":201818,"mode":"onepass","width":12}
    );
    const cj =
        \\{"model_type":"muse_glimmer_solospec_adapter","mode":"onepass","dtype":"float32","runtime_dtype":"float16","r":64,"lora_alpha":128,"trained_width":12,"mask_token_id":201818,"recommended_mlx_decode":{"width":3,"draft_width":5,"packed_rows":8,"carry_k":0,"drop_p_prime":true,"compiled":true,"adaptive":true,"tau":1.5}}
    ;
    try std.testing.expect(isSoloSpecAdapterConfigJson(alloc, cj));
    try std.testing.expect(!isSoloSpecAdapterConfigJson(alloc, "{\"model_type\":\"muse_glimmer_text\"}"));
    try applySoloSpecConfigJson(alloc, &cfg, cj);

    try std.testing.expectEqual(SoloSpecMode.onepass, cfg.mode);
    try std.testing.expectEqual(@as(u32, 64), cfg.r);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), cfg.scaling, 1e-6);
    try std.testing.expectEqual(@as(?u32, 12), cfg.trained_width);
    try std.testing.expectEqual(@as(?u32, 201818), cfg.mask_token_id);
    try std.testing.expectEqual(@as(?u32, 3), cfg.recommended_width);
    try std.testing.expectEqual(@as(?u32, 5), cfg.recommended_draft_width);
    try std.testing.expect(cfg.drop_p_prime);

    // Exact PEFT key prefix and F32 matrix layout for all 4 self_attn projections.
    const kq = parseLoraKey("base_model.model.model.language_model.layers.51.self_attn.q_proj.lora_A.weight").?;
    try std.testing.expectEqual(@as(u32, 51), kq.layer_idx);
    try std.testing.expectEqual(ProjectionKind.q_proj, kq.proj);
    try std.testing.expect(!kq.is_lora_b);
    try std.testing.expect(!kq.is_mlx_lower);
    const kv = parseLoraKey("base_model.model.model.language_model.layers.0.self_attn.v_proj.lora_B.weight").?;
    try std.testing.expectEqual(ProjectionKind.v_proj, kv.proj);
    try std.testing.expect(kv.is_lora_b);
    const ko = parseLoraKey("base_model.model.model.language_model.layers.17.self_attn.o_proj.lora_B.weight").?;
    try std.testing.expectEqual(ProjectionKind.o_proj, ko.proj);
    try std.testing.expect(ko.is_lora_b);

    const a_f32 = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 }; // [r=2, in=4]
    const b_f32 = [_]f32{ 9, 10, 11, 12, 13, 14 }; // [out=3, r=2]
    const hdr =
        \\{"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]},"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight":{"dtype":"F32","shape":[3,2],"data_offsets":[32,56]}}
    ;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(alloc);
    var hdr_len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_le, @intCast(hdr.len), .little);
    try buf.appendSlice(alloc, &hdr_len_le);
    try buf.appendSlice(alloc, hdr);
    try buf.appendSlice(alloc, std.mem.sliceAsBytes(&a_f32));
    try buf.appendSlice(alloc, std.mem.sliceAsBytes(&b_f32));

    var bundle = try loadSafetensorsFromSlice(alloc, .{
        .r = 2,
        .lora_alpha = 4.0,
        .scaling = 2.0,
        .mode = .onepass,
    }, &.{buf.items});
    defer bundle.deinit();
    try std.testing.expectEqual(@as(usize, 1), bundle.pairs.len);
    try std.testing.expectEqual(@as(u32, 4), bundle.pairs[0].in_features);
    try std.testing.expectEqual(@as(u32, 3), bundle.pairs[0].out_features);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), @as(f32, @floatCast(@as(f16, @bitCast(bundle.pairs[0].a_f16[0])))), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), @as(f32, @floatCast(@as(f16, @bitCast(bundle.pairs[0].a_f16[1])))), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 9.0), @as(f32, @floatCast(@as(f16, @bitCast(bundle.pairs[0].b_f16[0])))), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), @as(f32, @floatCast(@as(f16, @bitCast(bundle.pairs[0].b_f16[1])))), 1e-3);
}
