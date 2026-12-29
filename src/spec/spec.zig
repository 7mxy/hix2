const std = @import("std");
const util = @import("util");

pub const suffix_recycle = @import("suffix_recycle.zig");
pub const litetree = @import("litetree.zig");
pub const solospec_core = @import("solospec_core.zig");
pub const driver = @import("driver.zig");
pub const SuffixSpecMode = suffix_recycle.SuffixSpecMode;
pub const LiteTreeMode = litetree.LiteTreeMode;
pub const SoloSpecBlockMode = litetree.SoloSpecBlockMode;
pub const parseSuffixSpecMode = suffix_recycle.parseSuffixSpecMode;
pub const suffixSpecModeName = suffix_recycle.suffixSpecModeName;
pub const parseLiteTreeMode = litetree.parseLiteTreeMode;
pub const liteTreeModeName = litetree.liteTreeModeName;
pub const parseSoloSpecBlockMode = litetree.parseSoloSpecBlockMode;
pub const soloSpecBlockModeName = litetree.soloSpecBlockModeName;

/// Speculative decoding backend selection across architectures.
pub const SpeculatorMode = enum {
    auto,
    none,
    mtp,
    dflash2,
    dspark,
    solospec,
    dspine,
    dspine2,
};

pub fn parseSpeculatorMode(raw: []const u8) !SpeculatorMode {
    if (std.mem.eql(u8, raw, "auto")) return .auto;
    if (std.mem.eql(u8, raw, "none") or std.mem.eql(u8, raw, "off")) return .none;
    if (std.mem.eql(u8, raw, "mtp")) return .mtp;
    if (std.mem.eql(u8, raw, "dflash2")) return .dflash2;
    if (std.mem.eql(u8, raw, "dspark")) return .dspark;
    if (std.mem.eql(u8, raw, "solospec")) return .solospec;
    if (std.mem.eql(u8, raw, "dspine")) return .dspine;
    if (std.mem.eql(u8, raw, "dspine2")) return .dspine2;
    return error.InvalidArgument;
}

pub fn speculatorModeName(mode: SpeculatorMode) []const u8 {
    return switch (mode) {
        .auto => "auto",
        .none => "none",
        .mtp => "mtp",
        .dflash2 => "dflash2",
        .dspark => "dspark",
        .solospec => "solospec",
        .dspine => "dspine",
        .dspine2 => "dspine2",
    };
}

/// MTP multi-step speculative draft depth selection (`auto` uses concurrency-adaptive K).
pub const MtpStepsMode = enum(u8) {
    auto = 0,
    k1 = 1,
    k2 = 2,
    k3 = 3,
};

pub fn parseMtpStepsMode(raw: []const u8) !MtpStepsMode {
    if (std.ascii.eqlIgnoreCase(raw, "auto")) return .auto;
    if (std.mem.eql(u8, raw, "1")) return .k1;
    if (std.mem.eql(u8, raw, "2")) return .k2;
    if (std.mem.eql(u8, raw, "3")) return .k3;
    return error.InvalidArgument;
}

pub const VerifyResult = struct {
    n_accepted: usize,
    bonus_or_fix_tok: u32,
};

pub const StochasticVerifyResult = VerifyResult;

pub const argmaxF32 = util.common.argmaxF32;

pub fn verifyGreedy(
    draft_tokens: []const u32,
    target_logits_rows: []const f32,
    vocab_size: usize,
) VerifyResult {
    const k = draft_tokens.len;
    std.debug.assert(target_logits_rows.len == (k + 1) * vocab_size);
    for (0..k) |i| {
        const pred = argmaxF32(target_logits_rows[i * vocab_size ..][0..vocab_size]);
        if (pred != draft_tokens[i]) {
            return .{ .n_accepted = i, .bonus_or_fix_tok = pred };
        }
    }
    const bonus = argmaxF32(target_logits_rows[k * vocab_size ..][0..vocab_size]);
    return .{ .n_accepted = k, .bonus_or_fix_tok = bonus };
}

fn nextRandU01(state: *u64) f64 {
    return util.sampling.nextPrngU01(state, 0);
}

pub fn softmaxTempF64(logits: []const f32, temp: f64, probs: []f64) void {
    var mx: f64 = -std.math.inf(f64);
    for (logits) |v| {
        const fv: f64 = if (std.math.isNan(v)) -1.0e30 else @as(f64, v) / temp;
        if (fv > mx) mx = fv;
    }
    var sum: f64 = 0.0;
    if (!std.math.isFinite(mx)) {
        @memset(probs, 0.0);
        if (probs.len > 0) probs[0] = 1.0;
        return;
    }
    for (logits, 0..) |v, i| {
        const fv: f64 = if (std.math.isNan(v)) -1.0e30 else @as(f64, v) / temp;
        const e = @exp(fv - mx);
        probs[i] = e;
        sum += e;
    }
    const inv = if (sum > 0.0) 1.0 / sum else 0.0;
    for (probs) |*p| p.* *= inv;
}

pub fn sampleCategorical(probs: []const f64, rng_state: *u64) u32 {
    const u = nextRandU01(rng_state);
    var cum: f64 = 0.0;
    for (probs, 0..) |p, i| {
        cum += p;
        if (u < cum) return @intCast(i);
    }
    return @intCast(probs.len - 1);
}

pub fn applyTopKTopP(probs: []f64, top_k: u32, top_p: f64, tmp_idx: []usize) void {
    const V = probs.len;
    const use_top_p = (top_p > 0.0 and top_p < 1.0);
    if ((top_k == 0 or top_k >= V) and !use_top_p) return;

    const k_lim: usize = if (top_k > 0 and top_k < V) @intCast(top_k) else V;
    for (0..V) |i| tmp_idx[i] = i;

    if (use_top_p or k_lim < V) {
        if (!use_top_p and k_lim <= 128) {
            for (0..k_lim) |i| {
                var best = i;
                var best_p = probs[tmp_idx[i]];
                for (i + 1..V) |j| {
                    const pj = probs[tmp_idx[j]];
                    if (pj > best_p) {
                        best_p = pj;
                        best = j;
                    }
                }
                const sw = tmp_idx[i];
                tmp_idx[i] = tmp_idx[best];
                tmp_idx[best] = sw;
            }
        } else {
            const Ctx = struct { p: []const f64 };
            std.mem.sort(usize, tmp_idx, Ctx{ .p = probs }, struct {
                fn lessThan(ctx: Ctx, a: usize, b: usize) bool {
                    return ctx.p[a] > ctx.p[b];
                }
            }.lessThan);
        }
    }

    var tot_k: f64 = 0.0;
    for (0..k_lim) |i| tot_k += probs[tmp_idx[i]];
    const target_p = top_p * tot_k;

    var keep: usize = 0;
    var cum: f64 = 0.0;
    while (keep < k_lim) {
        cum += probs[tmp_idx[keep]];
        keep += 1;
        if (use_top_p and cum >= target_p) {
            if (top_k == 0 or top_k >= V or top_k > 1024) {
                const cutoff_p = probs[tmp_idx[keep - 1]];
                while (keep < k_lim and probs[tmp_idx[keep]] == cutoff_p) : (keep += 1) {}
            }
            break;
        }
    }
    if (keep == 0) keep = 1;

    for (keep..V) |i| probs[tmp_idx[i]] = 0.0;
    var sum: f64 = 0.0;
    for (0..keep) |i| sum += probs[tmp_idx[i]];
    if (sum > 0.0) {
        const inv = 1.0 / sum;
        for (0..keep) |i| probs[tmp_idx[i]] *= inv;
    }
}

pub fn verifyStochastic(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits_rows: []const f32,
    target_logits_rows: []const f32,
    vocab_size: usize,
    temp: f64,
    rng_state: *u64,
) !VerifyResult {
    const k = draft_tokens.len;
    std.debug.assert(draft_logits_rows.len == k * vocab_size);
    std.debug.assert(target_logits_rows.len == (k + 1) * vocab_size);
    const p = try allocator.alloc(f64, vocab_size);
    defer allocator.free(p);
    const q = try allocator.alloc(f64, vocab_size);
    defer allocator.free(q);

    for (0..k) |i| {
        softmaxTempF64(target_logits_rows[i * vocab_size ..][0..vocab_size], temp, p);
        softmaxTempF64(draft_logits_rows[i * vocab_size ..][0..vocab_size], temp, q);
        const dt = draft_tokens[i];
        const pv = p[dt];
        const qv = q[dt];
        const r = nextRandU01(rng_state);
        if (qv > 0.0 and r * qv < pv) continue;

        var res_sum: f64 = 0.0;
        for (0..vocab_size) |v| {
            const d = @max(0.0, p[v] - q[v]);
            p[v] = d;
            res_sum += d;
        }
        if (res_sum > 0.0) {
            const inv = 1.0 / res_sum;
            for (p) |*pv_ref| pv_ref.* *= inv;
            return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
        }
        softmaxTempF64(target_logits_rows[i * vocab_size ..][0..vocab_size], temp, p);
        return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
    }
    softmaxTempF64(target_logits_rows[k * vocab_size ..][0..vocab_size], temp, p);
    return .{ .n_accepted = k, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
}

pub const VerifyScratch = struct {
    p: []f64 = &.{},
    q: []f64 = &.{},
    t_row: []f32 = &.{},
    d_row: []f32 = &.{},
    tmp_idx: []usize = &.{},

    pub fn ensure(self: *VerifyScratch, allocator: std.mem.Allocator, vocab_size: usize) !void {
        if (self.p.len >= vocab_size) return;
        self.deinit(allocator);
        self.p = try allocator.alloc(f64, vocab_size);
        errdefer self.deinit(allocator);
        self.q = try allocator.alloc(f64, vocab_size);
        self.t_row = try allocator.alloc(f32, vocab_size);
        self.d_row = try allocator.alloc(f32, vocab_size);
        self.tmp_idx = try allocator.alloc(usize, vocab_size);
    }

    pub fn deinit(self: *VerifyScratch, allocator: std.mem.Allocator) void {
        if (self.p.len > 0) allocator.free(self.p);
        if (self.q.len > 0) allocator.free(self.q);
        if (self.t_row.len > 0) allocator.free(self.t_row);
        if (self.d_row.len > 0) allocator.free(self.d_row);
        if (self.tmp_idx.len > 0) allocator.free(self.tmp_idx);
        self.* = .{};
    }
};

fn fillSoftcappedRow(raw_row: []const f32, out_sc: []f32, sc: f32) void {
    if (sc > 0.0) {
        for (raw_row, 0..) |rv, vi| {
            out_sc[vi] = util.sampling.applySoftcap(rv, sc);
        }
    } else {
        @memcpy(out_sc, raw_row);
    }
}

pub fn verifyStochasticFiltered(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits_f16: []const u16,
    hot_ids: ?[]const u32,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rng_state: *u64,
) !VerifyResult {
    var vs: VerifyScratch = .{};
    defer vs.deinit(allocator);
    return verifyStochasticFilteredWithScratch(
        allocator,
        &vs,
        draft_tokens,
        draft_logits_f16,
        hot_ids,
        target_logits_f32,
        vocab_size,
        softcap,
        temp,
        top_k,
        top_p,
        rng_state,
    );
}

pub fn verifyStochasticFilteredWithScratch(
    allocator: std.mem.Allocator,
    vs: *VerifyScratch,
    draft_tokens: []const u32,
    draft_logits_f16: []const u16,
    hot_ids: ?[]const u32,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rng_state: *u64,
) !VerifyResult {
    const k = draft_tokens.len;
    const d_vocab = if (hot_ids) |h| h.len else vocab_size;
    std.debug.assert(draft_logits_f16.len == k * d_vocab);
    std.debug.assert(target_logits_f32.len == (k + 1) * vocab_size);

    try vs.ensure(allocator, vocab_size);
    const p = vs.p[0..vocab_size];
    const q = vs.q[0..vocab_size];
    const t_row = vs.t_row[0..vocab_size];
    const d_row = vs.d_row[0..vocab_size];
    const tmp_idx = vs.tmp_idx[0..vocab_size];

    for (0..k) |i| {
        fillSoftcappedRow(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, softcap);
        softmaxTempF64(t_row, temp, p);
        applyTopKTopP(p, top_k, top_p, tmp_idx);

        const src_d = draft_logits_f16[i * d_vocab ..][0..d_vocab];
        if (hot_ids) |hids| {
            @memset(d_row, -1.0e30);
            for (hids, 0..) |gid, li| {
                d_row[gid] = @floatCast(@as(f16, @bitCast(src_d[li])));
            }
        } else {
            for (src_d, 0..) |hv, vi| {
                d_row[vi] = @floatCast(@as(f16, @bitCast(hv)));
            }
        }
        softmaxTempF64(d_row, temp, q);
        applyTopKTopP(q, top_k, top_p, tmp_idx);

        const dt = draft_tokens[i];
        const pv = p[dt];
        const qv = q[dt];
        const r = nextRandU01(rng_state);
        if (qv > 0.0 and r * qv < pv) continue;

        var res_sum: f64 = 0.0;
        for (0..vocab_size) |v| {
            res_sum += @max(0.0, p[v] - q[v]);
        }
        if (res_sum > 0.0) {
            for (0..vocab_size) |v| p[v] = @max(0.0, p[v] - q[v]) / res_sum;
            return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
        }
        fillSoftcappedRow(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, softcap);
        softmaxTempF64(t_row, temp, p);
        applyTopKTopP(p, top_k, top_p, tmp_idx);
        return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
    }

    fillSoftcappedRow(target_logits_f32[k * vocab_size ..][0..vocab_size], t_row, softcap);
    softmaxTempF64(t_row, temp, p);
    applyTopKTopP(p, top_k, top_p, tmp_idx);
    return .{ .n_accepted = k, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
}

/// Lossless stochastic speculative verification when each draft position has a per-step
/// sparse candidate list (`cand_ids[i, 0..cand_k]`, `realized_scores[i, 0..cand_k]`,
/// as in DFlash2's path-conditioned candidate selector).
pub fn verifyStochasticSparseTopKWithScratch(
    allocator: std.mem.Allocator,
    vs: *VerifyScratch,
    draft_tokens: []const u32,
    cand_ids: []const u32,
    realized_scores: []const f32,
    cand_k: usize,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rng_state: *u64,
) !VerifyResult {
    const k = draft_tokens.len;
    std.debug.assert(cand_k > 0 and cand_k <= 64);
    std.debug.assert(cand_ids.len == k * cand_k);
    std.debug.assert(realized_scores.len == k * cand_k);
    std.debug.assert(target_logits_f32.len == (k + 1) * vocab_size);

    try vs.ensure(allocator, vocab_size);
    const p = vs.p[0..vocab_size];
    const q = vs.q[0..vocab_size];
    const t_row = vs.t_row[0..vocab_size];
    const tmp_idx = vs.tmp_idx[0..vocab_size];
    var q_sparse: [64]f64 = undefined;
    var q_idx: [64]usize = undefined;

    for (0..k) |i| {
        fillSoftcappedRow(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, softcap);
        softmaxTempF64(t_row, temp, p);
        applyTopKTopP(p, top_k, top_p, tmp_idx);

        const c_row = cand_ids[i * cand_k ..][0..cand_k];
        const s_row = realized_scores[i * cand_k ..][0..cand_k];
        softmaxTempF64(s_row, temp, q_sparse[0..cand_k]);
        applyTopKTopP(q_sparse[0..cand_k], top_k, top_p, q_idx[0..cand_k]);

        const dt = draft_tokens[i];
        const pv = p[dt];
        var qv: f64 = 0.0;
        for (c_row, 0..) |cid, j| {
            if (cid == dt) qv += q_sparse[j];
        }
        const r = nextRandU01(rng_state);
        if (qv > 0.0 and r * qv < pv) continue;

        @memcpy(q, p);
        for (c_row, 0..) |cid, j| {
            if (cid < vocab_size) {
                q[cid] = @max(0.0, q[cid] - q_sparse[j]);
            }
        }
        var res_sum: f64 = 0.0;
        for (0..vocab_size) |v| res_sum += q[v];
        if (res_sum > 0.0) {
            const inv = 1.0 / res_sum;
            for (0..vocab_size) |v| p[v] = q[v] * inv;
            return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
        }
        return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
    }

    fillSoftcappedRow(target_logits_f32[k * vocab_size ..][0..vocab_size], t_row, softcap);
    softmaxTempF64(t_row, temp, p);
    applyTopKTopP(p, top_k, top_p, tmp_idx);
    return .{ .n_accepted = k, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
}

pub fn prepareProbRowFromLogits(
    raw_logits: []const f32,
    work_row: []f32,
    out_probs: []f64,
    tmp_idx: []usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    mask_token_id_opt: ?u32,
) void {
    fillSoftcappedRow(raw_logits, work_row, softcap);
    if (mask_token_id_opt) |mid| {
        if (mid < work_row.len) work_row[mid] = -std.math.inf(f32);
    }
    softmaxTempF64(work_row, temp, out_probs);
    applyTopKTopP(out_probs, top_k, top_p, tmp_idx);
}

/// Lossless stochastic speculative verification when draft logits are full-vocab f32
/// (e.g. Qwen4 MTP sharing the target f32 LM head), optionally suppressing a draft mask token after softcapping.
pub fn verifyStochasticF32WithMaskAndScratch(
    allocator: std.mem.Allocator,
    vs: *VerifyScratch,
    draft_tokens: []const u32,
    draft_logits_f32: []const f32,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    draft_mask_token_id: ?u32,
    rng_state: *u64,
) !VerifyResult {
    const k = draft_tokens.len;
    std.debug.assert(draft_logits_f32.len == k * vocab_size);
    std.debug.assert(target_logits_f32.len == (k + 1) * vocab_size);

    try vs.ensure(allocator, vocab_size);
    const p = vs.p[0..vocab_size];
    const q = vs.q[0..vocab_size];
    const t_row = vs.t_row[0..vocab_size];
    const d_row = vs.d_row[0..vocab_size];
    const tmp_idx = vs.tmp_idx[0..vocab_size];

    for (0..k) |i| {
        prepareProbRowFromLogits(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, p, tmp_idx, softcap, temp, top_k, top_p, null);
        prepareProbRowFromLogits(draft_logits_f32[i * vocab_size ..][0..vocab_size], d_row, q, tmp_idx, softcap, temp, top_k, top_p, draft_mask_token_id);

        const dt = draft_tokens[i];
        const pv = p[dt];
        const qv = q[dt];
        const r = nextRandU01(rng_state);
        if (qv > 0.0 and r * qv < pv) continue;

        var res_sum: f64 = 0.0;
        for (0..vocab_size) |v| {
            res_sum += @max(0.0, p[v] - q[v]);
        }
        if (res_sum > 0.0) {
            for (0..vocab_size) |v| p[v] = @max(0.0, p[v] - q[v]) / res_sum;
            return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
        }
        prepareProbRowFromLogits(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, p, tmp_idx, softcap, temp, top_k, top_p, null);
        return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
    }

    prepareProbRowFromLogits(target_logits_f32[k * vocab_size ..][0..vocab_size], t_row, p, tmp_idx, softcap, temp, top_k, top_p, null);
    return .{ .n_accepted = k, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
}

/// Lossless stochastic speculative verification when draft logits are full-vocab f32
/// (e.g. Qwen4 MTP sharing the target f32 LM head).
pub fn verifyStochasticF32WithScratch(
    allocator: std.mem.Allocator,
    vs: *VerifyScratch,
    draft_tokens: []const u32,
    draft_logits_f32: []const f32,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rng_state: *u64,
) !VerifyResult {
    return verifyStochasticF32WithMaskAndScratch(
        allocator,
        vs,
        draft_tokens,
        draft_logits_f32,
        target_logits_f32,
        vocab_size,
        softcap,
        temp,
        top_k,
        top_p,
        null,
        rng_state,
    );
}

/// Cross-request acceptance prior tracker for speculative decoding.
/// Aggregates final acceptance EMAs from retired requests that had enough
/// verify steps (`min_observations`) using a running mean before settling into an
/// exponential moving average (`half_life_seqs`), so new requests inherit
/// workload-calibrated starting priors across prose/code/math shifts.
pub const SpecPriorTracker = struct {
    default_prior: f64 = 0.72,
    ema_prior: f64 = 0.72,
    half_life_seqs: f64 = 32.0,
    min_retired_seqs: u32 = 4,
    min_observations: u32 = 8,
    min_prior: f64 = 0.25,
    max_prior: f64 = 0.95,
    retired_count: u64 = 0,

    pub fn observeRetire(self: *SpecPriorTracker, final_ema: f64, verify_steps: u32) void {
        if (verify_steps < self.min_observations or !std.math.isFinite(final_ema)) return;
        const clamped = std.math.clamp(final_ema, self.min_prior, self.max_prior);
        const settle_floor = 1.0 - std.math.exp2(-1.0 / @max(1.0, self.half_life_seqs));
        const n_f: f64 = @floatFromInt(self.retired_count + 1);
        const w = @max(settle_floor, 1.0 / n_f);
        self.ema_prior = if (self.retired_count == 0)
            clamped
        else
            self.ema_prior + w * (clamped - self.ema_prior);
        self.retired_count += 1;
    }

    pub fn seedNewRequest(self: *const SpecPriorTracker) f64 {
        if (self.retired_count < self.min_retired_seqs) return self.default_prior;
        return std.math.clamp(self.ema_prior, self.min_prior, self.max_prior);
    }

    pub fn reset(self: *SpecPriorTracker) void {
        self.ema_prior = self.default_prior;
        self.retired_count = 0;
    }
};

/// Adaptive speculative draft-length controller with dynamic depth-0 bypass,
/// exponential cooldown probe backoff, and cross-request prior carry-over so
/// low-acceptance stretches avoid wasted draft passes while still recovering.
pub const AdaptiveSpecSchedule = struct {
    max_draft: u32 = 7,
    ema_accept: f64 = 0.72,
    initial_ema: f64 = 0.72,
    decay: f64 = 0.85,
    min_ema: f64 = 0.35,
    cooldown_interval: u32 = 64,
    cooldown_steps: u32 = 0,
    probe_k: u32 = 1,
    verify_steps: u32 = 0,
    depth0_bypass: bool = false,
    probe_backoff_shift: u5 = 0,
    probe_backoff_max: u5 = 0,
    max_probe_interval: u32 = 512,
    k7_ema: f64 = 0.82,
    k5_ema: f64 = 0.68,
    k4_ema: f64 = 0.52,
    k3_ema: f64 = 2.0,
    k2_ema: f64 = 0.35,
    is_sparse_moe: bool = false,

    pub fn effectiveProbeInterval(self: *const AdaptiveSpecSchedule) u32 {
        return driver.effectiveProbeInterval(
            self.cooldown_interval,
            self.probe_backoff_shift,
            self.probe_backoff_max,
            self.max_probe_interval,
        );
    }

    pub fn selectKDense(self: *const AdaptiveSpecSchedule, batch_size: u32) u32 {
        if (batch_size == 0 or batch_size >= 4) return 0;
        if (batch_size == 3) return if (self.ema_accept >= 0.75) @min(self.max_draft, 2) else 0;
        if (batch_size == 2) {
            if (self.ema_accept >= 0.65) return @min(self.max_draft, 3);
            if (self.ema_accept >= 0.45) return @min(self.max_draft, 2);
            return 0;
        }
        if (self.ema_accept >= self.k7_ema) return @min(self.max_draft, 7);
        if (self.ema_accept >= self.k5_ema) return @min(self.max_draft, 5);
        if (self.ema_accept >= self.k4_ema) return @min(self.max_draft, 4);
        if (self.ema_accept >= self.k3_ema) return @min(self.max_draft, 3);
        if (self.ema_accept >= self.k2_ema) return @min(self.max_draft, 2);
        if (self.ema_accept >= self.min_ema) return @min(self.max_draft, 1);
        return 0;
    }

    /// Sparse-MoE concurrency-adaptive depth schedule (MoESD-style):
    /// Preserves dense behavior for `c <= 3`, replaces the hard `c >= 4 => 0` cliff
    /// with a cost/acceptance-gated `k = 1..2` band for `c = 4..7` where sparse expert
    /// activation remains memory-bandwidth-bound, and tapers cleanly to `0` at `c >= 8`
    /// or low acceptance.
    pub fn selectKSparseMoe(self: *const AdaptiveSpecSchedule, batch_size: u32) u32 {
        if (batch_size == 0 or self.max_draft == 0) return 0;
        if (batch_size <= 3) return self.selectKDense(batch_size);
        if (batch_size >= 8) return 0;
        if (!std.math.isFinite(self.ema_accept) or self.ema_accept < self.min_ema) return 0;

        const alpha = std.math.clamp(self.ema_accept, 0.0, 1.0);
        const per_tok_overhead = 0.08 * @as(f64, @floatFromInt(batch_size));
        const min_speedup: f64 = 1.05;

        const gain_k1 = (1.0 + alpha) / (1.0 + per_tok_overhead);
        const gain_k2 = (1.0 + alpha + alpha * alpha) / (1.0 + 2.0 * per_tok_overhead);

        if (self.max_draft >= 2 and gain_k2 >= min_speedup and gain_k2 > gain_k1) {
            return 2;
        }
        if (gain_k1 >= min_speedup) {
            return 1;
        }
        return 0;
    }

    pub fn selectK(self: *const AdaptiveSpecSchedule, batch_size: u32) u32 {
        if (self.is_sparse_moe) return self.selectKSparseMoe(batch_size);
        return self.selectKDense(batch_size);
    }

    /// Select draft count for a decode step; if below `min_ema` at small batch,
    /// enters depth-0 bypass and periodically emits a small re-probe (`probe_k`)
    /// after `effectiveProbeInterval()` non-speculative steps (with optional
    /// exponential backoff on repeated low-acceptance probes).
    pub fn stepSelectK(self: *AdaptiveSpecSchedule, batch_size: u32) u32 {
        const k = self.selectK(batch_size);
        if (k > 0) {
            self.cooldown_steps = 0;
            self.depth0_bypass = false;
            self.probe_backoff_shift = 0;
            return k;
        }
        const bypass_cap: u32 = if (self.is_sparse_moe) 7 else 2;
        if (batch_size > 0 and batch_size <= bypass_cap and self.max_draft > 0) {
            self.depth0_bypass = true;
            const interval = self.effectiveProbeInterval();
            if (interval > 0) {
                self.cooldown_steps +%= 1;
                if (self.cooldown_steps >= interval) {
                    self.cooldown_steps = 0;
                    if (self.probe_backoff_shift < self.probe_backoff_max) {
                        self.probe_backoff_shift += 1;
                    }
                    return @min(self.max_draft, @max(@as(u32, 1), self.probe_k));
                }
            }
        }
        return 0;
    }

    pub fn observe(self: *AdaptiveSpecSchedule, accepted: u32, drafted: u32) void {
        if (drafted == 0) return;
        const rate = @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(drafted));
        driver.observeEmaWithBypass(
            &self.ema_accept,
            &self.verify_steps,
            &self.cooldown_steps,
            &self.depth0_bypass,
            &self.probe_backoff_shift,
            rate,
            self.decay,
            self.min_ema,
        );
    }

    pub fn resetForRequest(self: *AdaptiveSpecSchedule) void {
        self.resetWithPrior(self.initial_ema);
    }

    pub fn resetWithPrior(self: *AdaptiveSpecSchedule, prior_ema: f64) void {
        self.ema_accept = prior_ema;
        self.cooldown_steps = 0;
        self.verify_steps = 0;
        self.depth0_bypass = false;
        self.probe_backoff_shift = 0;
    }

    pub fn observeRetire(self: *const AdaptiveSpecSchedule, prior: *SpecPriorTracker) void {
        prior.observeRetire(self.ema_accept, self.verify_steps);
    }

    pub fn seedFromPrior(self: *AdaptiveSpecSchedule, prior: *const SpecPriorTracker) void {
        self.resetWithPrior(prior.seedNewRequest());
    }
};

test "spec AdaptiveSpecSchedule recovers via cooldown and request reset" {
    var sched = AdaptiveSpecSchedule{
        .max_draft = 4,
        .ema_accept = 0.72,
        .initial_ema = 0.72,
        .cooldown_interval = 4,
    };
    for (0..30) |_| sched.observe(0, 4);
    try std.testing.expectEqual(@as(u32, 0), sched.selectK(1));
    try std.testing.expectEqual(@as(u32, 0), sched.stepSelectK(1));
    try std.testing.expectEqual(@as(u32, 0), sched.stepSelectK(1));
    try std.testing.expectEqual(@as(u32, 0), sched.stepSelectK(1));
    try std.testing.expectEqual(@as(u32, 1), sched.stepSelectK(1));
    sched.observe(1, 1);
    try std.testing.expect(sched.selectK(1) >= 2);

    for (0..30) |_| sched.observe(0, 4);
    try std.testing.expectEqual(@as(u32, 0), sched.selectK(1));
    sched.resetForRequest();
    try std.testing.expect(sched.selectK(1) >= 4);

    // 1-step MTP mode (max_draft = 1): selects K=1 until EMA drops below min_ema,
    // then cools down and re-probes.
    var mtp_sched = AdaptiveSpecSchedule{
        .max_draft = 1,
        .ema_accept = 0.70,
        .initial_ema = 0.70,
        .min_ema = 0.35,
        .cooldown_interval = 4,
        .probe_k = 1,
    };
    try std.testing.expectEqual(@as(u32, 1), mtp_sched.selectK(1));
    try std.testing.expectEqual(@as(u32, 1), mtp_sched.selectK(2));
    for (0..25) |_| mtp_sched.observe(0, 1);
    try std.testing.expectEqual(@as(u32, 0), mtp_sched.selectK(1));
    for (0..3) |_| try std.testing.expectEqual(@as(u32, 0), mtp_sched.stepSelectK(1));
    try std.testing.expectEqual(@as(u32, 1), mtp_sched.stepSelectK(1));

    var q4_sched = AdaptiveSpecSchedule{
        .max_draft = 3,
        .ema_accept = 0.65,
        .initial_ema = 0.65,
        .decay = 0.85,
        .min_ema = 0.42,
        .k2_ema = 0.74,
        .k3_ema = 0.88,
        .k4_ema = 2.0,
        .k5_ema = 2.0,
        .k7_ema = 2.0,
        .cooldown_interval = 24,
        .probe_k = 1,
    };
    try std.testing.expectEqual(@as(u32, 1), q4_sched.selectK(1));
    for (0..12) |_| q4_sched.observe(1, 1);
    try std.testing.expectEqual(@as(u32, 3), q4_sched.selectK(1));
    for (0..10) |_| q4_sched.observe(0, 3);
    try std.testing.expectEqual(@as(u32, 0), q4_sched.selectK(1));
}

test "spec depth-0 bypass exponential probe backoff and cross-request prior carry-over" {
    var prior = SpecPriorTracker{
        .default_prior = 0.72,
        .ema_prior = 0.72,
        .min_retired_seqs = 4,
        .min_observations = 8,
        .min_prior = 0.25,
        .max_prior = 0.92,
    };

    var sched = AdaptiveSpecSchedule{
        .max_draft = 5,
        .ema_accept = 0.72,
        .initial_ema = 0.72,
        .min_ema = 0.35,
        .cooldown_interval = 4,
        .probe_k = 1,
        .probe_backoff_max = 2,
        .max_probe_interval = 64,
    };

    // Collapse EMA below min_ema -> enters depth-0 bypass and backs off 4 -> 8 -> 16 on failed probes.
    for (0..25) |_| sched.observe(0, 4);
    try std.testing.expectEqual(@as(u32, 0), sched.selectK(1));
    try std.testing.expectEqual(@as(u32, 4), sched.effectiveProbeInterval());
    for (0..3) |_| try std.testing.expectEqual(@as(u32, 0), sched.stepSelectK(1));
    try std.testing.expect(sched.depth0_bypass);
    try std.testing.expectEqual(@as(u32, 1), sched.stepSelectK(1)); // 1st probe at 4
    sched.observe(0, 1); // failed probe
    try std.testing.expectEqual(@as(u32, 8), sched.effectiveProbeInterval());
    for (0..7) |_| try std.testing.expectEqual(@as(u32, 0), sched.stepSelectK(1));
    try std.testing.expectEqual(@as(u32, 1), sched.stepSelectK(1)); // 2nd probe at 8
    sched.observe(0, 1); // failed probe
    try std.testing.expectEqual(@as(u32, 16), sched.effectiveProbeInterval());

    // Successful probe clears depth-0 bypass and resets backoff shift to 0.
    sched.observe(1, 1);
    try std.testing.expect(!sched.depth0_bypass);
    try std.testing.expectEqual(@as(u5, 0), sched.probe_backoff_shift);
    try std.testing.expect(sched.stepSelectK(1) >= 2);

    // Short request (< min_observations) must not skew prior.
    var short_sched = AdaptiveSpecSchedule{ .ema_accept = 0.10, .verify_steps = 3 };
    short_sched.observeRetire(&prior);
    try std.testing.expectEqual(@as(u64, 0), prior.retired_count);
    try std.testing.expectApproxEqAbs(@as(f64, 0.72), prior.seedNewRequest(), 1e-6);

    // Four high-acceptance retired requests shift prior upward cleanly.
    for (0..4) |_| {
        var r = AdaptiveSpecSchedule{ .ema_accept = 0.90, .verify_steps = 16 };
        r.observeRetire(&prior);
    }
    try std.testing.expectEqual(@as(u64, 4), prior.retired_count);
    try std.testing.expect(prior.seedNewRequest() > 0.85);

    var seeded = AdaptiveSpecSchedule{};
    seeded.seedFromPrior(&prior);
    try std.testing.expect(seeded.ema_accept > 0.85);
    try std.testing.expectEqual(@as(u32, 0), seeded.verify_steps);
    try std.testing.expect(!seeded.depth0_bypass);

    // Low-acceptance workload shifts prior down smoothly, clamped at min_prior.
    for (0..32) |_| {
        var low_r = AdaptiveSpecSchedule{ .ema_accept = 0.05, .verify_steps = 16 };
        low_r.observeRetire(&prior);
    }
    try std.testing.expect(prior.seedNewRequest() >= prior.min_prior);
    try std.testing.expect(prior.seedNewRequest() < 0.45);
}

test "spec verifyGreedy and verifyStochasticF32WithScratch preserve target distribution" {
    const V: usize = 4;
    const draft_toks = [_]u32{ 1, 2 };
    var target_rows: [3 * V]f32 = .{
        -5.0, 4.0,  -5.0, -5.0,
        -5.0, -5.0, 5.0,  -5.0,
        -5.0, -5.0, -5.0, 6.0,
    };
    const gr = verifyGreedy(&draft_toks, &target_rows, V);
    try std.testing.expectEqual(@as(usize, 2), gr.n_accepted);
    try std.testing.expectEqual(@as(u32, 3), gr.bonus_or_fix_tok);

    var target_2rows: [2 * V]f32 = .{
        1.2,  0.3, -0.4, -0.9,
        -0.3, 0.9, 0.2,  -1.1,
    };
    const draft_row: [V]f32 = .{ 0.1, 1.4, -0.2, -1.0 };
    var p_exact: [V]f64 = undefined;
    var q_exact: [V]f64 = undefined;
    softmaxTempF64(target_2rows[0..V], 1.0, &p_exact);
    softmaxTempF64(&draft_row, 1.0, &q_exact);

    var vs: VerifyScratch = .{};
    defer vs.deinit(std.testing.allocator);
    var rng: u64 = 0x1234_5678_9abc_def0;
    var counts: [V]usize = .{ 0, 0, 0, 0 };
    const N: usize = 16_000;
    for (0..N) |_| {
        const dt = sampleCategorical(&q_exact, &rng);
        const res = try verifyStochasticF32WithScratch(
            std.testing.allocator,
            &vs,
            &[_]u32{dt},
            &draft_row,
            &target_2rows,
            V,
            0.0,
            1.0,
            0,
            1.0,
            &rng,
        );
        const tok = if (res.n_accepted >= 1) dt else res.bonus_or_fix_tok;
        counts[tok] += 1;
    }
    var tvd: f64 = 0.0;
    for (0..V) |v| {
        const emp = @as(f64, @floatFromInt(counts[v])) / @as(f64, @floatFromInt(N));
        tvd += 0.5 * @abs(emp - p_exact[v]);
    }
    try std.testing.expect(tvd < 0.015);

    // Sparse per-step candidate verification preserves exact target distribution too.
    const cand_ids = [_]u32{ 1, 0, 2 };
    const sparse_scores = [_]f32{ 1.4, 0.1, -0.2 };
    var q_sp: [3]f64 = undefined;
    softmaxTempF64(&sparse_scores, 1.0, &q_sp);
    var sp_counts: [V]usize = .{ 0, 0, 0, 0 };
    for (0..N) |_| {
        const pick = sampleCategorical(&q_sp, &rng);
        const dt = cand_ids[pick];
        const res = try verifyStochasticSparseTopKWithScratch(
            std.testing.allocator,
            &vs,
            &[_]u32{dt},
            &cand_ids,
            &sparse_scores,
            3,
            &target_2rows,
            V,
            0.0,
            1.0,
            0,
            1.0,
            &rng,
        );
        const tok = if (res.n_accepted >= 1) dt else res.bonus_or_fix_tok;
        sp_counts[tok] += 1;
    }
    var sp_tvd: f64 = 0.0;
    for (0..V) |v| {
        const emp = @as(f64, @floatFromInt(sp_counts[v])) / @as(f64, @floatFromInt(N));
        sp_tvd += 0.5 * @abs(emp - p_exact[v]);
    }
    try std.testing.expect(sp_tvd < 0.015);

    try std.testing.expectEqual(SpeculatorMode.solospec, try parseSpeculatorMode("solospec"));
    try std.testing.expectEqualStrings("solospec", speculatorModeName(.solospec));
    try std.testing.expectEqual(SpeculatorMode.dspine, try parseSpeculatorMode("dspine"));
    try std.testing.expectEqualStrings("dspine", speculatorModeName(.dspine));
    try std.testing.expectEqual(SpeculatorMode.dspine2, try parseSpeculatorMode("dspine2"));
    try std.testing.expectEqualStrings("dspine2", speculatorModeName(.dspine2));
    try std.testing.expectEqual(MtpStepsMode.auto, try parseMtpStepsMode("auto"));
    try std.testing.expectEqual(MtpStepsMode.auto, try parseMtpStepsMode("AUTO"));
    try std.testing.expectEqual(MtpStepsMode.k1, try parseMtpStepsMode("1"));
    try std.testing.expectEqual(MtpStepsMode.k2, try parseMtpStepsMode("2"));
    try std.testing.expectEqual(MtpStepsMode.k3, try parseMtpStepsMode("3"));
    try std.testing.expectError(error.InvalidArgument, parseMtpStepsMode("4"));
    try std.testing.expectError(error.InvalidArgument, parseMtpStepsMode("bogus"));

    // Top-k followed by top-p applies nucleus mass to the renormalized top-k mass.
    var probs_kp = [_]f64{ 0.4, 0.25, 0.15, 0.1, 0.1 };
    var idx_kp: [5]usize = undefined;
    applyTopKTopP(&probs_kp, 2, 0.9, &idx_kp);
    try std.testing.expect(probs_kp[0] > 0.0);
    try std.testing.expect(probs_kp[1] > 0.0);
    try std.testing.expectEqual(@as(f64, 0.0), probs_kp[2]);

    // Non-positive top_p disables nucleus filtering (matches util.sampling.sampleFromLogits).
    var probs_zero = [_]f64{ 0.5, 0.3, 0.2 };
    var idx_zero: [3]usize = undefined;
    applyTopKTopP(&probs_zero, 0, 0.0, &idx_zero);
    try std.testing.expectEqualSlices(f64, &[_]f64{ 0.5, 0.3, 0.2 }, &probs_zero);

    var probs_k_zero = [_]f64{ 0.5, 0.3, 0.2 };
    applyTopKTopP(&probs_k_zero, 2, 0.0, &idx_zero);
    try std.testing.expect(probs_k_zero[0] > 0.0 and probs_k_zero[1] > 0.0);
    try std.testing.expectEqual(@as(f64, 0.0), probs_k_zero[2]);

    // Ties at the top_p cutoff are preserved when top_k == 0 (matching sampleFromLogits threshold filtering).
    var probs_tie = [_]f64{ 0.4, 0.3, 0.3 };
    var idx_tie: [3]usize = undefined;
    applyTopKTopP(&probs_tie, 0, 0.6, &idx_tie);
    try std.testing.expect(probs_tie[0] > 0.0);
    try std.testing.expect(probs_tie[1] > 0.0);
    try std.testing.expectEqual(probs_tie[1], probs_tie[2]);
}

test "spec sparse-MoE medium-batch schedule preserves dense defaults and tapers cleanly" {
    // Dense defaults must remain completely unchanged.
    const dense = AdaptiveSpecSchedule{
        .max_draft = 7,
        .ema_accept = 0.90,
        .initial_ema = 0.90,
    };
    try std.testing.expect(!dense.is_sparse_moe);
    try std.testing.expectEqual(@as(u32, 7), dense.selectK(1));
    try std.testing.expectEqual(@as(u32, 3), dense.selectK(2));
    try std.testing.expectEqual(@as(u32, 2), dense.selectK(3));
    for (4..16) |bs| {
        try std.testing.expectEqual(@as(u32, 0), dense.selectK(@intCast(bs)));
    }

    // Sparse-MoE schedule preserves c<=3 identically, enables k=1..2 for c=4..7
    // when acceptance/cost justifies it, and tapers to 0 at c>=8 or low acceptance.
    var moe = AdaptiveSpecSchedule{
        .max_draft = 7,
        .ema_accept = 0.90,
        .initial_ema = 0.90,
        .is_sparse_moe = true,
        .cooldown_interval = 4,
        .probe_k = 1,
    };
    try std.testing.expectEqual(dense.selectK(1), moe.selectK(1));
    try std.testing.expectEqual(dense.selectK(2), moe.selectK(2));
    try std.testing.expectEqual(dense.selectK(3), moe.selectK(3));
    try std.testing.expectEqual(@as(u32, 0), moe.selectK(0));

    for (4..8) |bs| {
        const k = moe.selectK(@intCast(bs));
        try std.testing.expect(k >= 1 and k <= 2);
    }
    try std.testing.expectEqual(@as(u32, 2), moe.selectK(4));
    try std.testing.expectEqual(@as(u32, 2), moe.selectK(7));

    // Moderate acceptance selects k=1 at c=4..5 and tapers at higher c.
    moe.ema_accept = 0.55;
    try std.testing.expectEqual(@as(u32, 1), moe.selectK(4));
    try std.testing.expectEqual(@as(u32, 1), moe.selectK(5));
    try std.testing.expectEqual(@as(u32, 0), moe.selectK(7));

    // Respects max_draft = 1 cap.
    moe.max_draft = 1;
    moe.ema_accept = 0.90;
    try std.testing.expectEqual(@as(u32, 1), moe.selectK(4));
    moe.max_draft = 7;

    // High batch size (c >= 8) always returns 0.
    moe.ema_accept = 0.99;
    for (8..17) |bs| {
        try std.testing.expectEqual(@as(u32, 0), moe.selectK(@intCast(bs)));
    }

    // Low acceptance tapers to 0 and non-finite EMA returns 0 safely.
    moe.ema_accept = 0.25;
    for (4..8) |bs| {
        try std.testing.expectEqual(@as(u32, 0), moe.selectK(@intCast(bs)));
    }
    moe.ema_accept = std.math.nan(f64);
    try std.testing.expectEqual(@as(u32, 0), moe.selectK(4));

    // Cooldown re-probe works in medium-batch sparse-MoE mode too.
    moe.ema_accept = 0.25;
    for (0..3) |_| try std.testing.expectEqual(@as(u32, 0), moe.stepSelectK(5));
    try std.testing.expect(moe.depth0_bypass);
    try std.testing.expectEqual(@as(u32, 1), moe.stepSelectK(5));

    // Monotonicity check: non-increasing in batch_size for fixed alpha, non-decreasing in alpha for fixed batch_size.
    for ([_]f64{ 0.35, 0.50, 0.65, 0.80, 0.95 }) |alpha| {
        moe.ema_accept = alpha;
        var prev_k = moe.selectKSparseMoe(4);
        for (5..10) |bs| {
            const cur_k = moe.selectKSparseMoe(@intCast(bs));
            try std.testing.expect(cur_k <= prev_k);
            prev_k = cur_k;
        }
    }
}

test {
    _ = suffix_recycle;
    _ = litetree;
    _ = driver;
}
