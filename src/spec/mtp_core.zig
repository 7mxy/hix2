//! Shared MTP / DSpark speculative decoding core reused across Qwen4 (`src/model/qwen4/mtp.zig`)
//! and DeepSeek-V4.1 (`src/model/deepseek41/mtp.zig`, `src/model/deepseek41/engine.zig`).
//!
//! Pure-Zig module (depends only on `std`, `abi`, `util`, `spec.zig`, and `driver.zig`).
//! Includes:
//!   - Q4 shadow `lm_head_q4` quantizer and streaming FITQ 2.0 builder (supports both
//!     Qwen4 `H <= 4096` and DeepSeek-V4.1 `H = 7168` / `<= 8192`).
//!   - Renewal-identity adaptive draft-depth scheduler (`MtpDepthState`).
//!   - Batched banked-verify pool indexing, copy-descriptor builders, TP-sharded global
//!     argmax selection, and stop-token draft trimming.

const std = @import("std");
const abi = @import("abi");
const spec = @import("spec.zig");
const driver = @import("driver.zig");

pub const MAX_MTP_DRAFT: usize = 7;
pub const MAX_VERIFY_ROWS: usize = MAX_MTP_DRAFT + 1;
pub const NUM_VERIFY_BANKS: usize = MAX_VERIFY_ROWS;
pub const NUM_BANK_POOLS: usize = NUM_VERIFY_BANKS - 1;

pub const Q4_LM_GROUP: usize = 128;
pub const Q4_LM_STRIP_ROWS: usize = 16;

/// Metadata for a draft-only Q4 shadow LM head (`H` multiple of 128).
pub const Q4LmHeadSpec = struct {
    vocab_local: u32,
    hidden_size: u32,
    col_off: u32 = 0,
    rot_in: u32 = 0,
};

/// Host-owned Q4 shadow LM head buffers (`w_q4`: `[vocab_local, hidden/2]`, `w_scale`: fp16 `[vocab_local, hidden/128]`).
pub const Q4LmHeadHost = struct {
    w_q4: []u8,
    w_scale: []u16,
    spec: Q4LmHeadSpec,

    pub fn deinit(self: *Q4LmHeadHost, allocator: std.mem.Allocator) void {
        allocator.free(self.w_q4);
        allocator.free(self.w_scale);
        self.* = undefined;
    }

    pub fn totalBytes(self: Q4LmHeadHost) usize {
        return self.w_q4.len + self.w_scale.len * @sizeOf(u16);
    }
};

/// Quantizes one 128-element FP32 group into symmetric signed Q4 (`[-7, +7]` biased by `+8`)
/// packed as `[q[b] | (q[b+4] << 4)]` per sub-block of 8, matching `hix2_qwen4_mtp_q4_lm_argmax_part`.
pub fn quantizeQ4LmGroup(vals_f: *const [Q4_LM_GROUP]f32, dst_q4_grp: *[Q4_LM_GROUP / 2]u8, dst_sc: *u16) void {
    var g_amax: f32 = 0.0;
    for (vals_f) |wf| {
        const av = @abs(wf);
        if (av > g_amax) g_amax = av;
    }
    const g_sc_h: f16 = @floatCast(if (g_amax > 0.0) g_amax / 7.0 else 0.0);
    dst_sc.* = @bitCast(g_sc_h);
    const g_sc_f: f32 = @floatCast(g_sc_h);
    const inv_g: f32 = if (g_sc_f != 0.0) (1.0 / g_sc_f) else 0.0;
    var sub: usize = 0;
    while (sub < Q4_LM_GROUP) : (sub += 8) {
        const out_b = sub >> 1;
        for (0..4) |b| {
            const q0: i32 = @intFromFloat(std.math.clamp(@round(vals_f[sub + b] * inv_g), -7.0, 7.0));
            const q1: i32 = @intFromFloat(std.math.clamp(@round(vals_f[sub + 4 + b] * inv_g), -7.0, 7.0));
            const p0: u8 = @intCast(q0 + 8);
            const p1: u8 = @intCast(q1 + 8);
            dst_q4_grp[out_b + b] = p0 | (p1 << 4);
        }
    }
}

/// Quantizes a full row of length `H` (multiple of 128) into packed Q4 + FP16 group scales.
pub fn quantizeQ4LmRow(row_f: []const f32, dst_q4_row: []u8, dst_sc_row: []u16) void {
    const h = row_f.len;
    std.debug.assert(h > 0 and (h & (Q4_LM_GROUP - 1)) == 0);
    const n_groups = h >> 7;
    std.debug.assert(dst_q4_row.len == (h >> 1) and dst_sc_row.len == n_groups);
    for (0..n_groups) |grp| {
        quantizeQ4LmGroup(
            row_f[grp * Q4_LM_GROUP ..][0..Q4_LM_GROUP],
            dst_q4_row[grp * (Q4_LM_GROUP / 2) ..][0 .. Q4_LM_GROUP / 2],
            &dst_sc_row[grp],
        );
    }
}

/// Streams row-independent (`rot_out <= 1`) original-basis FP32 rows from a FITQ 2.0 source
/// and builds a Q4 shadow LM head without allocating the full `[vocab, H]` matrix.
/// Returns `null` when the source lacks `decodeLmHeadRowsF32`, shape/alignment does not match,
/// or `hidden_size > max_hidden`.
pub fn buildQ4LmHeadFromSource(
    allocator: std.mem.Allocator,
    src: anytype,
    tensor_name: []const u8,
    row_start: usize,
    vocab_local: usize,
    hidden_size: usize,
    max_hidden: usize,
) !?Q4LmHeadHost {
    const SrcT = @TypeOf(src.*);
    if (comptime !@hasDecl(SrcT, "decodeLmHeadRowsF32")) return null;
    if (hidden_size == 0 or hidden_size > max_hidden or (hidden_size & (Q4_LM_GROUP - 1)) != 0) return null;
    if (!src.hasRecord(tensor_name)) return null;
    if (vocab_local == 0 or (row_start % Q4_LM_STRIP_ROWS) != 0 or (vocab_local % Q4_LM_STRIP_ROWS) != 0) return null;
    const meta = src.lookupMeta(tensor_name) catch return null;
    if (meta.rank != 2 or meta.shape[1] != hidden_size or row_start + vocab_local > meta.shape[0]) return null;

    const n_groups: usize = hidden_size >> 7;
    const w_q4 = try allocator.alloc(u8, vocab_local * (hidden_size >> 1));
    errdefer allocator.free(w_q4);
    const w_scale = try allocator.alloc(u16, vocab_local * n_groups);
    errdefer allocator.free(w_scale);
    const strip_f32 = try allocator.alloc(f32, Q4_LM_STRIP_ROWS * hidden_size);
    defer allocator.free(strip_f32);

    var r_off: usize = 0;
    while (r_off < vocab_local) : (r_off += Q4_LM_STRIP_ROWS) {
        const ok = try src.decodeLmHeadRowsF32(tensor_name, row_start + r_off, Q4_LM_STRIP_ROWS, strip_f32);
        if (!ok) {
            allocator.free(w_q4);
            allocator.free(w_scale);
            return null;
        }
        for (0..Q4_LM_STRIP_ROWS) |dr| {
            quantizeQ4LmRow(
                strip_f32[dr * hidden_size ..][0..hidden_size],
                w_q4[(r_off + dr) * (hidden_size >> 1) ..][0 .. hidden_size >> 1],
                w_scale[(r_off + dr) * n_groups ..][0..n_groups],
            );
        }
    }

    return .{
        .w_q4 = w_q4,
        .w_scale = w_scale,
        .spec = .{
            .vocab_local = @intCast(vocab_local),
            .hidden_size = @intCast(hidden_size),
            .col_off = 0,
            .rot_in = 0,
        },
    };
}

/// Pure-Zig dot-product reference matching `hix2_qwen4_mtp_q4_lm_argmax_part` nibble layout.
pub fn q4LmDotRowRef(x_i8: []const i8, x_sc: f32, q4_row: []const u8, sc_row: []const u16) f32 {
    const h = x_i8.len;
    const n_groups = h >> 7;
    std.debug.assert(q4_row.len == (h >> 1) and sc_row.len == n_groups);
    var acc: f32 = 0.0;
    for (0..n_groups) |grp| {
        var g_dot: i32 = 0;
        const g_q4 = q4_row[grp * 64 ..][0..64];
        const g_x = x_i8[grp * 128 ..][0..128];
        var sub: usize = 0;
        while (sub < 128) : (sub += 8) {
            const out_b = sub >> 1;
            for (0..4) |b| {
                const byte = g_q4[out_b + b];
                const q0: i32 = @as(i32, byte & 0x0F) - 8;
                const q1: i32 = @as(i32, byte >> 4) - 8;
                g_dot += q0 * @as(i32, g_x[sub + b]);
                g_dot += q1 * @as(i32, g_x[sub + 4 + b]);
            }
        }
        const g_sc: f32 = @floatCast(@as(f16, @bitCast(sc_row[grp])));
        acc += @as(f32, @floatFromInt(g_dot)) * g_sc;
    }
    return acc * x_sc;
}

/// Renewal-identity adaptive draft-depth tracker shared by MTP runtimes.
pub const MtpDepthState = struct {
    token_alpha_ema: f64 = 0.72,
    alpha_trials_ema: f64 = 1.0,
    initial_alpha: f64 = 0.72,
    alpha_decay: f64 = 0.85,
    min_alpha: f64 = 0.40,
    alpha_cooldown_interval: u32 = 12,
    alpha_cooldown_steps: u32 = 0,
    probe_k: u32 = 2,
    verify_steps: u32 = 0,
    depth0_bypass: bool = false,
    alpha_backoff_shift: u5 = 0,
    alpha_backoff_max: u5 = 1,
    max_probe_interval: u32 = 512,

    pub fn resetWithPrior(self: *MtpDepthState, prior_alpha: f64) void {
        self.token_alpha_ema = prior_alpha;
        self.alpha_trials_ema = 1.0;
        self.alpha_cooldown_steps = 0;
        self.verify_steps = 0;
        self.depth0_bypass = false;
        self.alpha_backoff_shift = 0;
    }

    pub fn effectiveProbeInterval(self: *const MtpDepthState) u32 {
        return driver.effectiveProbeInterval(
            self.alpha_cooldown_interval,
            self.alpha_backoff_shift,
            self.alpha_backoff_max,
            self.max_probe_interval,
        );
    }

    /// Updates per-token conditional acceptance using the exact unbiased renewal
    /// ratio-of-EMAs `E[accepted] / E[trials]` where `trials = min(accepted + 1, drafted)`.
    /// Avoids the Jensen downward bias of averaging per-step `accepted / trials` ratios.
    pub fn observeTokenAlpha(self: *MtpDepthState, accepted: u32, drafted: u32) void {
        if (drafted == 0) return;
        const trials: u32 = if (accepted < drafted) accepted + 1 else drafted;
        const acc_f: f64 = @floatFromInt(accepted);
        const tri_f: f64 = @floatFromInt(trials);
        const step_alpha = acc_f / tri_f;
        const d = self.alpha_decay;
        const prev_tri = if (self.alpha_trials_ema > 0.0) self.alpha_trials_ema else 1.0;
        const prev_acc = self.token_alpha_ema * prev_tri;
        const new_tri = d * prev_tri + (1.0 - d) * tri_f;
        const new_acc = d * prev_acc + (1.0 - d) * acc_f;
        const was_bypassed = self.depth0_bypass;

        self.alpha_trials_ema = new_tri;
        self.token_alpha_ema = if (new_tri > 0.0) new_acc / new_tri else 0.0;
        if (was_bypassed and step_alpha >= self.min_alpha) {
            self.token_alpha_ema = @max(self.token_alpha_ema, self.min_alpha);
        }
        self.verify_steps +|= 1;
        self.alpha_cooldown_steps = 0;
        if (self.token_alpha_ema >= self.min_alpha) {
            self.depth0_bypass = false;
            self.alpha_backoff_shift = 0;
        }
    }

    /// Non-mutating adaptive draft length query (used for post-step prefetch planning
    /// so cooldown counters advance strictly once per decode step).
    pub fn peekAdaptiveK(
        self: *const MtpDepthState,
        batch_size: u32,
        max_draft_cap: u32,
        zero_replay_verify: bool,
        max_room: usize,
    ) u32 {
        if (batch_size == 0 or max_room <= 1) return 0;
        const cap: u32 = @min(
            max_draft_cap,
            @min(@as(u32, MAX_MTP_DRAFT), @as(u32, @intCast(@min(max_room - 1, MAX_MTP_DRAFT)))),
        );
        if (cap == 0) return 0;

        const a = self.token_alpha_ema;
        var k: u32 = 0;
        if (batch_size == 1) {
            if (a >= 0.92) {
                k = 7;
            } else if (a >= 0.88) {
                k = 6;
            } else if (a >= 0.82) {
                k = 5;
            } else if (a >= 0.74) {
                k = 4;
            } else if (a >= 0.58) {
                k = 3;
            } else if (a >= self.min_alpha) {
                k = 2;
            } else if (a >= 0.22) {
                k = 1;
            }
        } else if (zero_replay_verify) {
            if (batch_size == 2) {
                if (a >= 0.76) k = 5 else if (a >= 0.62) k = 4 else if (a >= 0.46) k = 3 else if (a >= 0.32) k = 2;
            } else if (batch_size <= 4) {
                if (a >= 0.74) k = 4 else if (a >= 0.55) k = 3 else if (a >= 0.38) k = 2;
            } else {
                if (a >= 0.68) k = 3 else if (a >= 0.45) k = 2;
            }
        } else {
            if (batch_size == 2) {
                if (a >= 0.76) k = 4 else if (a >= 0.62) k = 3 else if (a >= 0.50) k = 2;
            } else if (batch_size <= 4) {
                if (a >= 0.66) k = 3 else if (a >= 0.56) k = 2;
            } else {
                if (a >= 0.74) k = 3 else if (a >= 0.62) k = 2;
            }
        }
        return if (k > 0) @min(cap, k) else 0;
    }

    /// Selects adaptive MTP draft length with depth-0 bypass and exponential probe backoff.
    pub fn selectAdaptiveK(
        self: *MtpDepthState,
        batch_size: u32,
        max_draft_cap: u32,
        zero_replay_verify: bool,
        max_room: usize,
    ) u32 {
        const k = self.peekAdaptiveK(batch_size, max_draft_cap, zero_replay_verify, max_room);
        if (k > 0) {
            self.alpha_cooldown_steps = 0;
            self.depth0_bypass = false;
            self.alpha_backoff_shift = 0;
            return k;
        }
        if (batch_size == 0 or max_room <= 1) return 0;
        const cap: u32 = @min(
            max_draft_cap,
            @min(@as(u32, MAX_MTP_DRAFT), @as(u32, @intCast(@min(max_room - 1, MAX_MTP_DRAFT)))),
        );
        if (cap == 0) return 0;

        if (self.token_alpha_ema < self.min_alpha) {
            self.depth0_bypass = true;
            const eff_interval = self.effectiveProbeInterval();
            if (eff_interval > 0) {
                self.alpha_cooldown_steps +%= 1;
                if (self.alpha_cooldown_steps >= eff_interval) {
                    self.alpha_cooldown_steps = 0;
                    if (self.alpha_backoff_shift < self.alpha_backoff_max) {
                        self.alpha_backoff_shift += 1;
                    }
                    return @min(cap, @max(@as(u32, 1), self.probe_k));
                }
            }
        } else {
            self.depth0_bypass = false;
            self.alpha_backoff_shift = 0;
            if (self.alpha_cooldown_interval > 0) {
                self.alpha_cooldown_steps +%= 1;
                if (self.alpha_cooldown_steps >= self.alpha_cooldown_interval) {
                    self.alpha_cooldown_steps = 0;
                    return @min(cap, @max(@as(u32, 1), self.probe_k));
                }
            }
        }
        return 0;
    }
};

/// Self-calibrating per-batch-regime speculative cost guard.
/// Compares measured `ns / emitted_token` of batched speculative verify against
/// batched AR decode (including MTP sync cost) with zero hardcoded device constants.
pub const BatchSpecCostGuard = struct {
    pub const NUM_REGIMES: usize = 3; // B==2, B==3, B>=4
    pub const WARMUP_SAMPLES: u32 = 4;
    pub const PROBE_INTERVAL: u32 = 64;
    pub const EMA_DECAY: f64 = 0.80;
    pub const ENTER_BYPASS_RATIO: f64 = 1.02;
    pub const EXIT_BYPASS_RATIO: f64 = 0.98;

    const Regime = struct {
        spec_ns_per_tok: f64 = 0.0,
        ar_ns_per_tok: f64 = 0.0,
        spec_samples: u32 = 0,
        ar_samples: u32 = 0,
        bypassed: bool = false,
        bypass_steps: u32 = 0,
    };

    regimes: [NUM_REGIMES]Regime = @splat(.{}),

    pub fn regimeIndex(batch_size: usize) ?usize {
        if (batch_size < 2) return null;
        if (batch_size == 2) return 0;
        if (batch_size == 3) return 1;
        return 2;
    }

    pub fn isBypassed(self: *const BatchSpecCostGuard, batch_size: usize) bool {
        const idx = regimeIndex(batch_size) orelse return false;
        return self.regimes[idx].bypassed;
    }

    pub fn shouldBypass(self: *BatchSpecCostGuard, batch_size: usize) bool {
        const idx = regimeIndex(batch_size) orelse return false;
        const r = &self.regimes[idx];
        if (r.spec_samples < WARMUP_SAMPLES) return false;
        if (r.ar_samples < WARMUP_SAMPLES) return true;
        if (r.bypassed) {
            r.bypass_steps +%= 1;
            if (r.bypass_steps >= PROBE_INTERVAL) {
                r.bypass_steps = 0;
                return false;
            }
            return true;
        }
        return false;
    }

    fn updateEma(cur: f64, samples: u32, sample: f64) f64 {
        if (samples == 0) return sample;
        const eff_d = if (samples < WARMUP_SAMPLES)
            @as(f64, @floatFromInt(samples)) / @as(f64, @floatFromInt(samples + 1))
        else
            EMA_DECAY;
        return eff_d * cur + (1.0 - eff_d) * sample;
    }

    fn recompute(r: *Regime) void {
        if (r.spec_samples < WARMUP_SAMPLES or r.ar_samples < WARMUP_SAMPLES) return;
        if (r.ar_ns_per_tok <= 0.0) return;
        const ratio = r.spec_ns_per_tok / r.ar_ns_per_tok;
        if (!r.bypassed and ratio > ENTER_BYPASS_RATIO) {
            r.bypassed = true;
            r.bypass_steps = 0;
        } else if (r.bypassed and ratio < EXIT_BYPASS_RATIO) {
            r.bypassed = false;
            r.bypass_steps = 0;
        }
    }

    pub fn observeSpec(self: *BatchSpecCostGuard, batch_size: usize, step_ns: i128, emitted_toks: usize) void {
        const idx = regimeIndex(batch_size) orelse return;
        if (step_ns <= 0 or emitted_toks == 0) return;
        const r = &self.regimes[idx];
        const sample = @as(f64, @floatFromInt(step_ns)) / @as(f64, @floatFromInt(emitted_toks));
        r.spec_ns_per_tok = updateEma(r.spec_ns_per_tok, r.spec_samples, sample);
        r.spec_samples +|= 1;
        recompute(r);
    }

    pub fn observeAr(self: *BatchSpecCostGuard, batch_size: usize, step_ns: i128, emitted_toks: usize) void {
        const idx = regimeIndex(batch_size) orelse return;
        if (step_ns <= 0 or emitted_toks == 0) return;
        const r = &self.regimes[idx];
        const sample = @as(f64, @floatFromInt(step_ns)) / @as(f64, @floatFromInt(emitted_toks));
        r.ar_ns_per_tok = updateEma(r.ar_ns_per_tok, r.ar_samples, sample);
        r.ar_samples +|= 1;
        recompute(r);
    }

    fn logTransition(batch_size: usize, prev: bool, r: *const Regime) void {
        if (r.bypassed != prev) {
            std.log.info("[hix2-mtp] batch_cost_guard B={d} bypassed={} spec_ms_tok={d:.2} ar_ms_tok={d:.2}", .{ batch_size, r.bypassed, r.spec_ns_per_tok / 1.0e6, r.ar_ns_per_tok / 1.0e6 });
        }
    }

    pub fn observeSpecAndLog(self: *BatchSpecCostGuard, batch_size: usize, step_ns: i128, emitted_toks: usize) void {
        const idx = regimeIndex(batch_size) orelse return;
        const prev = self.regimes[idx].bypassed;
        self.observeSpec(batch_size, step_ns, emitted_toks);
        logTransition(batch_size, prev, &self.regimes[idx]);
    }

    pub fn observeArAndLog(self: *BatchSpecCostGuard, batch_size: usize, step_ns: i128, emitted_toks: usize) void {
        const idx = regimeIndex(batch_size) orelse return;
        const prev = self.regimes[idx].bypassed;
        self.observeAr(batch_size, step_ns, emitted_toks);
        logTransition(batch_size, prev, &self.regimes[idx]);
    }
};

/// Picks global argmax token ID across vocab-sharded ranks with lowest-ID tie-breaking.
pub fn pickGlobalArgmaxPair(vals: []const f32, local_ids: []const u32, vocab_offs: []const u32) u32 {
    var best_val: f32 = -std.math.inf(f32);
    var best_id: u32 = 0;
    for (vals, local_ids, vocab_offs, 0..) |v, lid, voff, i| {
        const gid = voff + lid;
        if (i == 0 or v > best_val or (v == best_val and gid < best_id)) {
            best_val = v;
            best_id = gid;
        }
    }
    return best_id;
}

pub const StopTrimResult = struct {
    keep_acc: usize,
    stopped_in_drafts: bool,
};

/// Truncates accepted drafts at the first token that triggers a stop predicate.
pub fn trimAcceptedAtStop(
    ctx: anytype,
    accepted_drafts: []const u32,
    comptime willStopFn: fn (@TypeOf(ctx), u32, usize) bool,
) StopTrimResult {
    for (accepted_drafts, 0..) |dtok, ai| {
        if (willStopFn(ctx, dtok, ai)) {
            return .{ .keep_acc = ai, .stopped_in_drafts = true };
        }
    }
    return .{ .keep_acc = accepted_drafts.len, .stopped_in_drafts = false };
}

pub fn batchVerifySnapPoolIndex(batch_idx: usize, bucket_ver_n: usize, bank_idx: usize) usize {
    std.debug.assert(bucket_ver_n > 1);
    std.debug.assert(bank_idx >= 1 and bank_idx < bucket_ver_n);
    return batch_idx * (bucket_ver_n - 1) + (bank_idx - 1);
}

pub fn buildZeroCopyDesc(addr_va: u64) abi.Hix2BatchCopyDesc {
    return .{
        .src_va = addr_va,
        .dst_va = addr_va,
        .count_u32 = 0,
        .pad = 0,
    };
}

pub fn buildD2DCopyDesc(src_va: u64, dst_va: u64, bytes: usize) abi.Hix2BatchCopyDesc {
    return .{
        .src_va = src_va,
        .dst_va = dst_va,
        .count_u32 = @intCast(bytes / 4),
        .pad = 0,
    };
}

/// Checks if a greedy MTP draft/verify step agrees across `draft_toks`, returning the verify result.
pub inline fn verifyGreedyPreds(draft_toks: []const u32, ver_preds: []const u32) spec.VerifyResult {
    return driver.verifyGreedyPreds(draft_toks, ver_preds);
}

test "mtp_core Q4 shadow lm_head quantizer matches reference dot product for H=2560 and H=7168" {
    inline for (.{ 2560, 7168 }) |H| {
        var row_f: [H]f32 = undefined;
        var x_i8: [H]i8 = undefined;
        for (0..H) |i| {
            row_f[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 15)) - 7)) * 0.25;
            x_i8[i] = @intCast(@as(i32, @intCast(i % 21)) - 10);
        }
        var q4_row: [H / 2]u8 = undefined;
        var sc_row: [H / 128]u16 = undefined;
        quantizeQ4LmRow(&row_f, &q4_row, &sc_row);

        var ref_dot: f32 = 0.0;
        for (0..H) |i| ref_dot += row_f[i] * @as(f32, @floatFromInt(x_i8[i]));
        const q4_dot = q4LmDotRowRef(&x_i8, 1.0, &q4_row, &sc_row);
        try std.testing.expectApproxEqRel(ref_dot, q4_dot, 0.02);
    }
}

test "mtp_core buildQ4LmHeadFromSource streams strips cleanly up to max_hidden" {
    const MockSrc = struct {
        shape: [2]usize,
        calls: usize = 0,
        pub fn hasRecord(_: *const @This(), name: []const u8) bool {
            return std.mem.eql(u8, name, "head.weight");
        }
        pub fn lookupMeta(self: *const @This(), _: []const u8) !struct { rank: usize, shape: [2]usize } {
            return .{ .rank = 2, .shape = self.shape };
        }
        pub fn decodeLmHeadRowsF32(self: *@This(), _: []const u8, row_start: usize, row_count: usize, out_rk: []f32) !bool {
            self.calls += 1;
            const h = self.shape[1];
            for (0..row_count) |dr| {
                const v: f32 = @floatFromInt((row_start + dr) % 7 + 1);
                @memset(out_rk[dr * h ..][0..h], v * 0.1);
            }
            return true;
        }
    };

    var src = MockSrc{ .shape = .{ 64, 7168 } };
    // Rejected under Qwen4's 4096 cap.
    try std.testing.expect((try buildQ4LmHeadFromSource(std.testing.allocator, &src, "head.weight", 0, 32, 7168, 4096)) == null);
    // Accepted under DS4.1's 8192 cap, streaming 2 strips of 16 rows.
    var built = (try buildQ4LmHeadFromSource(std.testing.allocator, &src, "head.weight", 16, 32, 7168, 8192)).?;
    defer built.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 2), src.calls);
    try std.testing.expectEqual(@as(u32, 32), built.spec.vocab_local);
    try std.testing.expectEqual(@as(u32, 7168), built.spec.hidden_size);
    try std.testing.expectEqual(@as(usize, 32 * 3584), built.w_q4.len);
    try std.testing.expectEqual(@as(usize, 32 * 56), built.w_scale.len);
}

test "mtp_core MtpDepthState adaptive K, bypass backoff, argmax tie-break, stop trim, and pool index" {
    var ds = MtpDepthState{};
    try std.testing.expectEqual(@as(u32, 3), ds.peekAdaptiveK(1, 7, true, 64));
    try std.testing.expectEqual(@as(u32, 3), ds.peekAdaptiveK(4, 7, true, 64));
    try std.testing.expectEqual(@as(u32, 2), ds.peekAdaptiveK(8, 7, false, 64));

    for (0..30) |_| ds.observeTokenAlpha(0, 4);
    try std.testing.expectEqual(@as(u32, 0), ds.peekAdaptiveK(1, 7, true, 64));
    for (0..11) |_| try std.testing.expectEqual(@as(u32, 0), ds.selectAdaptiveK(1, 7, true, 64));
    try std.testing.expect(ds.depth0_bypass);
    try std.testing.expectEqual(@as(u32, 2), ds.selectAdaptiveK(1, 7, true, 64));
    try std.testing.expectEqual(@as(u32, 24), ds.effectiveProbeInterval());
    ds.resetWithPrior(0.93);
    try std.testing.expectEqual(@as(u32, 7), ds.peekAdaptiveK(1, 7, true, 64));

    // Exact renewal ratio-of-EMAs eliminates Jensen downward bias across draft depths.
    var unbiased = MtpDepthState{ .alpha_decay = 0.99 };
    // Exact geometric(p=0.50) at k=4: E[acc] / E[tri] = 15/30 = 0.500 (whereas E[acc/tri] = 0.3177).
    var rng = std.Random.DefaultPrng.init(0x5eed);
    const rand = rng.random();
    var sum_ema: f64 = 0.0;
    const n_iters: usize = 4000;
    for (0..n_iters) |_| {
        var acc: u32 = 0;
        for (0..4) |_| {
            if (rand.float(f64) < 0.50) acc += 1 else break;
        }
        unbiased.observeTokenAlpha(acc, 4);
        if (unbiased.verify_steps > 500) sum_ema += unbiased.token_alpha_ema;
    }
    const mean_ema = sum_ema / @as(f64, @floatFromInt(n_iters - 500));
    try std.testing.expectApproxEqAbs(@as(f64, 0.50), mean_ema, 0.03);
    // Low-but-viable band [0.22, min_alpha) drops gracefully to k=1 at c=1 instead of AR bypass.
    var k1_band = MtpDepthState{ .token_alpha_ema = 0.28 };
    try std.testing.expectEqual(@as(u32, 1), k1_band.selectAdaptiveK(1, 7, true, 64));
    try std.testing.expect(!k1_band.depth0_bypass);
    try std.testing.expectEqual(@as(u32, 0), k1_band.peekAdaptiveK(2, 7, true, 64));
    // Active k=1 uses the exact unbiased update without bypass clamping.
    k1_band.observeTokenAlpha(1, 1);
    try std.testing.expectApproxEqAbs(@as(f64, 0.85 * 0.28 + 0.15 * 1.0), k1_band.token_alpha_ema, 1e-9);

    try std.testing.expectEqual(@as(u32, 1005), pickGlobalArgmaxPair(&.{ 1.5, 2.0, 2.0 }, &.{ 9, 5, 1 }, &.{ 0, 1000, 2000 }));

    const Ctx = struct { stop_id: u32 };
    const tr = trimAcceptedAtStop(Ctx{ .stop_id = 42 }, &.{ 10, 42, 99 }, struct {
        fn stop(ctx: Ctx, tok: u32, _: usize) bool {
            return tok == ctx.stop_id;
        }
    }.stop);
    try std.testing.expectEqual(@as(usize, 1), tr.keep_acc);
    try std.testing.expect(tr.stopped_in_drafts);

    try std.testing.expectEqual(@as(usize, 0), batchVerifySnapPoolIndex(0, 4, 1));
    try std.testing.expectEqual(@as(usize, 5), batchVerifySnapPoolIndex(1, 4, 3));
    const zc = buildZeroCopyDesc(0x1000);
    try std.testing.expectEqual(@as(u32, 0), zc.count_u32);
    const d2d = buildD2DCopyDesc(0x1000, 0x2000, 256);
    try std.testing.expectEqual(@as(u32, 64), d2d.count_u32);
}

test "BatchSpecCostGuard bypasses slower batched MTP and recovers on probe" {
    var g = BatchSpecCostGuard{};
    try std.testing.expect(!g.shouldBypass(1));
    for (0..BatchSpecCostGuard.WARMUP_SAMPLES) |_| {
        try std.testing.expect(!g.shouldBypass(4));
        g.observeSpec(4, 52_000_000, 4); // 13.0 ms/tok
    }
    try std.testing.expect(!g.shouldBypass(2)); // Regime isolation: B=2 unaffected.
    for (0..BatchSpecCostGuard.WARMUP_SAMPLES) |_| {
        try std.testing.expect(g.shouldBypass(4));
        g.observeAr(4, 38_000_000, 4); // 9.5 ms/tok
    }
    try std.testing.expect(g.regimes[2].bypassed);
    for (0..BatchSpecCostGuard.PROBE_INTERVAL - 1) |_| {
        try std.testing.expect(g.shouldBypass(4));
    }
    try std.testing.expect(!g.shouldBypass(4));
    for (0..12) |_| {
        g.observeSpec(4, 24_000_000, 4); // 6.0 ms/tok < 9.5 ms/tok
    }
    try std.testing.expect(!g.regimes[2].bypassed);
    try std.testing.expect(!g.shouldBypass(4));
    for (0..BatchSpecCostGuard.WARMUP_SAMPLES) |_| {
        try std.testing.expect(!g.shouldBypass(2));
        g.observeSpec(2, 20_000_000, 4); // 5.0 ms/tok
    }
    for (0..BatchSpecCostGuard.WARMUP_SAMPLES) |_| {
        try std.testing.expect(g.shouldBypass(2));
        g.observeAr(2, 18_000_000, 2); // 9.0 ms/tok
    }
    try std.testing.expect(!g.regimes[0].bypassed);
    try std.testing.expect(!g.shouldBypass(2));
}
