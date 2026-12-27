//! Clean-room Apache-2.0 O(1) Constant-Memory KV-Cache (`KirKvO1`).
//!
//! Implemented strictly from first principles and open literature:
//!   - Complementary Learning Systems two-tier memory (exact episodic ring + associative state)
//!   - Trust-region-clipped delta-rule fast weights (bounded update norm over 262K+ tokens)
//!   - Shannon surprisal + top-2 margin intrinsic salience scoring
//!   - 128-byte n-gram Bloom fingerprint & fail-closed spill guard escalating to `KvPager`/`KvOffload`
//!
//! Memory is strictly O(1) in sequence length L across 4K -> 262K+ tokens.
const std = @import("std");
const kv_pager = @import("kv_pager.zig");
const hal = @import("../hal/hal.zig");
pub const vram_arbiter = @import("vram_arbiter.zig");

test {
    _ = vram_arbiter;
}

pub const VERSION: u32 = 1;
pub const BLOOM_BYTES: usize = 128;
pub const BLOOM_BITS: usize = BLOOM_BYTES * 8;
pub const MAX_HEAD_DIM: usize = 256;
pub const MAX_TOPK: usize = 64;
pub const TOPK_INVALID_IDX: u32 = 0xFFFF_FFFF;
pub const SNAPSHOT_MAGIC: u64 = 0x314F_564B_5849_4831; // "1HIXKVO1" LE
pub const KV_BLOCK_SIZE: usize = kv_pager.BLOCK_SIZE;

pub const LM_MODE_FULL_INT8: u32 = 0;
pub const LM_MODE_SKETCH_CALIB: u32 = 1;

pub const LM_FLAG_QUEST_RANGE: u32 = 1 << 0;
pub const LM_FLAG_CALIB_PROJ: u32 = 1 << 1;
pub const LM_FLAG_HEAD_SUM: u32 = 1 << 2;

pub const SAL_FLAG_EXT_BOOST: u32 = 1 << 0;
pub const SAL_FLAG_READ_ONLY_EMA: u32 = 1 << 1;

pub const KV_MODE_FP16: u32 = @backingInt(kv_pager.KvCacheMode.fp16);
pub const KV_MODE_INT8_PER32: u32 = @backingInt(kv_pager.KvCacheMode.int8_per32);
/// Planar symmetric group-32 INT8 with f16 scales (zero-point=0), matching Mistral-5 DSA KV pool
/// (`int8[pool_recs][dim]` followed by `f16[pool_recs][dim/32]`, e.g. `17*d` bytes/block for `block_size=16`).
pub const KV_MODE_INT8_PLANAR_SYM: u32 = 2;

/// Matches `struct Hix2KvO1SalienceArgs` in `abi/common/hix2_kv_o1_abi.h` (104 bytes).
pub const SalienceArgs = extern struct {
    logits_va: u64 = 0,
    target_ids_va: u64 = 0,
    h_ema_va: u64 = 0,
    ext_boost_va: u64 = 0,
    out_salience_va: u64 = 0,
    out_surprisal_va: u64 = 0,
    out_margin_va: u64 = 0,
    out_top1_id_va: u64 = 0,
    n_rows: u32 = 0,
    vocab_size: u32 = 0,
    logits_stride: u32 = 0,
    flags: u32 = 0,
    w_surprisal: f32 = 1.0,
    w_fork: f32 = 0.5,
    w_ext: f32 = 1.0,
    ema_alpha: f32 = 0.05,
    eps: f32 = 1e-6,
    pad0: u32 = 0,
};

/// Matches `struct Hix2KvO1FwDeltaArgs` in `abi/common/hix2_kv_o1_abi.h` (80 bytes).
pub const FwDeltaArgs = extern struct {
    k_va: u64 = 0,
    v_va: u64 = 0,
    state_s_va: u64 = 0,
    norm_z_va: u64 = 0,
    err_ratio_va: u64 = 0,
    n_tokens: u32 = 0,
    n_kv_heads: u32 = 0,
    d_k: u32 = 0,
    d_v: u32 = 0,
    gamma: f32 = 0.999,
    eta: f32 = 0.5,
    trust_max_norm: f32 = 2.0,
    eps: f32 = 1e-6,
    flags: u32 = 0,
    pad0: u32 = 0,
};

/// Matches `struct Hix2KvO1FwQueryFuseArgs` in `abi/common/hix2_kv_o1_abi.h` (80 bytes).
pub const FwQueryFuseArgs = extern struct {
    q_va: u64 = 0,
    state_s_va: u64 = 0,
    norm_z_va: u64 = 0,
    exact_out_va: u64 = 0,
    fused_out_va: u64 = 0,
    gate_va: u64 = 0,
    n_q_heads: u32 = 0,
    n_kv_heads: u32 = 0,
    d_k: u32 = 0,
    d_v: u32 = 0,
    gate_logit: f32 = 0.0,
    eps: f32 = 1e-6,
    flags: u32 = 0,
    pad0: u32 = 0,
};

/// Matches `struct Hix2KvO1FwDeltaKvBlockArgs` in `abi/common/hix2_kv_o1_abi.h` (88 bytes).
pub const FwDeltaKvBlockArgs = extern struct {
    kv_pool_va: u64 = 0,
    state_s_va: u64 = 0,
    norm_z_va: u64 = 0,
    err_ratio_va: u64 = 0,
    v_pool_va: u64 = 0,
    block_idx: u32 = 0,
    n_tokens: u32 = 0,
    block_size: u32 = KV_BLOCK_SIZE,
    n_kv_heads: u32 = 0,
    d_k: u32 = 0,
    d_v: u32 = 0,
    kv_mode: u32 = KV_MODE_INT8_PER32,
    gamma: f32 = 0.999,
    eta: f32 = 0.5,
    trust_max_norm: f32 = 2.0,
    eps: f32 = 1e-6,
    flags: u32 = 0,
};

/// Matches `struct Hix2KvO1LandmarkUpdateArgs` in `abi/common/hix2_kv_o1_abi.h` (96 bytes).
pub const LandmarkUpdateArgs = extern struct {
    k_pool_va: u64 = 0,
    proj_va: u64 = 0,
    lm_data_va: u64 = 0,
    lm_scale_va: u64 = 0,
    lm_range_data_va: u64 = 0,
    lm_range_scale_va: u64 = 0,
    block_idx: u32 = 0,
    lm_slot_idx: u32 = 0,
    n_tokens: u32 = 0,
    block_size: u32 = KV_BLOCK_SIZE,
    n_kv_heads: u32 = 0,
    d_k: u32 = 0,
    d_lm: u32 = 0,
    d_v: u32 = 0,
    kv_mode: u32 = KV_MODE_INT8_PER32,
    lm_mode: u32 = LM_MODE_FULL_INT8,
    flags: u32 = 0,
    eps: f32 = 1e-6,
};

/// Matches `struct Hix2KvO1LandmarkScoreArgs` in `abi/common/hix2_kv_o1_abi.h` (72 bytes).
pub const LandmarkScoreArgs = extern struct {
    q_i8_va: u64 = 0,
    q_scale_va: u64 = 0,
    lm_data_va: u64 = 0,
    lm_scale_va: u64 = 0,
    lm_range_data_va: u64 = 0,
    lm_range_scale_va: u64 = 0,
    out_scores_va: u64 = 0,
    n_blocks: u32 = 0,
    n_kv_heads: u32 = 0,
    d_lm: u32 = 0,
    flags: u32 = 0,
};

/// Matches `struct Hix2KvO1LandmarkTopkArgs` in `abi/common/hix2_kv_o1_abi.h` (40 bytes).
pub const LandmarkTopkArgs = extern struct {
    scores_va: u64 = 0,
    out_indices_va: u64 = 0,
    out_scores_va: u64 = 0,
    n_blocks: u32 = 0,
    k_select: u32 = 0,
    flags: u32 = 0,
    min_score: f32 = -std.math.inf(f32),
};

/// Matches `struct Hix2KvO1LandmarkMergeArgs` in `abi/common/hix2_kv_o1_abi.h` (64 bytes).
pub const LandmarkMergeArgs = extern struct {
    o0_va: u64 = 0,
    lse0_va: u64 = 0,
    o1_va: u64 = 0,
    lse1_va: u64 = 0,
    out_o_va: u64 = 0,
    out_lse_va: u64 = 0,
    n_q_heads: u32 = 0,
    d_v: u32 = 0,
    eps: f32 = 1e-6,
    flags: u32 = 0,
};

comptime {
    if (@sizeOf(SalienceArgs) != 104) @compileError("SalienceArgs must be 104 bytes");
    if (@sizeOf(FwDeltaArgs) != 80) @compileError("FwDeltaArgs must be 80 bytes");
    if (@sizeOf(FwQueryFuseArgs) != 80) @compileError("FwQueryFuseArgs must be 80 bytes");
    if (@sizeOf(FwDeltaKvBlockArgs) != 88) @compileError("FwDeltaKvBlockArgs must be 88 bytes");
    if (@sizeOf(LandmarkUpdateArgs) != 96) @compileError("LandmarkUpdateArgs must be 96 bytes");
    if (@sizeOf(LandmarkScoreArgs) != 72) @compileError("LandmarkScoreArgs must be 72 bytes");
    if (@sizeOf(LandmarkTopkArgs) != 40) @compileError("LandmarkTopkArgs must be 40 bytes");
    if (@sizeOf(LandmarkMergeArgs) != 64) @compileError("LandmarkMergeArgs must be 64 bytes");
}

pub const EscalationDecision = enum(u8) {
    stay_o1 = 0,
    spill_to_pager = 1,
};

pub const SpillReason = packed struct(u8) {
    eviction_pressure: bool = false,
    high_residual_error: bool = false,
    bloom_saturated: bool = false,
    pinned_evicted: bool = false,
    _reserved: u4 = 0,

    pub fn any(self: SpillReason) bool {
        return @as(u8, @bitCast(self)) != 0;
    }
};

pub const EscalationStatus = struct {
    decision: EscalationDecision,
    reason: SpillReason,
    eviction_pressure: f32,
    err_ratio_ema: f32,
    bloom_saturation: f32,
    overflow_token_pos: ?u64,
};

/// Compact 128-byte (1024-bit) multi-hash Bloom fingerprint over pinned token n-grams.
pub const BloomSummary128 = struct {
    bits: [BLOOM_BYTES]u8 = @splat(0),

    fn splitmix64(x_in: u64) u64 {
        var x = x_in +% 0x9E37_79B9_7F4A_7C15;
        x = (x ^ (x >> 30)) *% 0xBF58_476D_1CE4_E5B9;
        x = (x ^ (x >> 27)) *% 0x94D0_49BB_1331_11EB;
        return x ^ (x >> 31);
    }

    pub fn hashNgram(tokens: []const u32) u64 {
        var h: u64 = 0xCBF2_9CE4_8422_2325 ^ @as(u64, tokens.len);
        for (tokens) |tok| {
            h = splitmix64(h ^ (@as(u64, tok) *% 0xD6E8_FEB8_6659_FD93));
        }
        return h;
    }

    pub fn insertNgram(self: *BloomSummary128, tokens: []const u32) void {
        if (tokens.len == 0) return;
        const base = hashNgram(tokens);
        var k: u64 = 0;
        while (k < 4) : (k += 1) {
            const h = splitmix64(base ^ (k *% 0x517C_C1B7_2722_0A95));
            const bit_idx: usize = @intCast(h & (BLOOM_BITS - 1));
            self.bits[bit_idx >> 3] |= (@as(u8, 1) << @intCast(bit_idx & 7));
        }
    }

    pub fn mayContainNgram(self: *const BloomSummary128, tokens: []const u32) bool {
        if (tokens.len == 0) return false;
        const base = hashNgram(tokens);
        var k: u64 = 0;
        while (k < 4) : (k += 1) {
            const h = splitmix64(base ^ (k *% 0x517C_C1B7_2722_0A95));
            const bit_idx: usize = @intCast(h & (BLOOM_BITS - 1));
            if ((self.bits[bit_idx >> 3] & (@as(u8, 1) << @intCast(bit_idx & 7))) == 0) {
                return false;
            }
        }
        return true;
    }

    pub fn popcount(self: *const BloomSummary128) usize {
        var c: usize = 0;
        for (self.bits) |b| c += @popCount(b);
        return c;
    }

    pub fn saturation(self: *const BloomSummary128) f32 {
        return @as(f32, @floatFromInt(self.popcount())) / @as(f32, @floatFromInt(BLOOM_BITS));
    }

    pub fn merge(self: *BloomSummary128, other: *const BloomSummary128) void {
        for (&self.bits, other.bits) |*dst, src| dst.* |= src;
    }
};

pub const KvO1Config = struct {
    num_layers: usize,
    num_kv_heads: usize,
    head_dim_k: usize,
    head_dim_v: usize,
    sink_tokens: usize = 4,
    recent_window: usize = 64,
    salience_cap: usize = 64,
    salience_pin_threshold: f32 = 1.5,
    gamma: f32 = 0.999,
    eta: f32 = 0.5,
    trust_max_norm: f32 = 2.0,
    eps: f32 = 1e-6,
    w_surprisal: f32 = 1.0,
    w_fork: f32 = 0.5,
    w_ext: f32 = 1.0,
    ema_alpha: f32 = 0.05,
    gate_logit: f32 = 0.0,
    spill_err_ratio_threshold: f32 = 0.85,
    spill_eviction_pressure_threshold: f32 = 0.90,
    spill_bloom_saturation_threshold: f32 = 0.95,
    spill_min_consecutive_high_err: u32 = 8,
    spill_err_ema_warmup: u64 = 16,

    pub fn validate(self: KvO1Config) !void {
        if (self.num_layers == 0 or self.num_kv_heads == 0) return error.InvalidConfig;
        if (self.head_dim_k == 0 or self.head_dim_k > MAX_HEAD_DIM or (self.head_dim_k % 32) != 0) {
            return error.InvalidConfig;
        }
        if (self.head_dim_v == 0 or self.head_dim_v > MAX_HEAD_DIM or (self.head_dim_v % 32) != 0) {
            return error.InvalidConfig;
        }
        if (self.sink_tokens + self.recent_window == 0) return error.InvalidConfig;
        if (!(self.gamma > 0.0 and self.gamma <= 1.0)) return error.InvalidConfig;
        if (!(self.eta >= 0.0 and self.eta <= 1.0)) return error.InvalidConfig;
        if (!(self.trust_max_norm >= 0.0)) return error.InvalidConfig;
        if (!(self.eps > 0.0)) return error.InvalidConfig;
    }

    pub fn tier0Slots(self: KvO1Config) usize {
        return self.sink_tokens + self.recent_window + self.salience_cap;
    }

    /// Deterministic bit-level fingerprint binding snapshots to all geometry and
    /// behavior-affecting config fields (fails closed on any parameter drift).
    pub fn fingerprint(self: KvO1Config) u64 {
        comptime {
            if (@typeInfo(KvO1Config).@"struct".field_names.len != 22) {
                @compileError("KvO1Config field count changed; update KvO1Config.fingerprint()");
            }
        }
        var h: u64 = 0xCBF2_9CE4_8422_2325;
        h = fnv1a64U64(h, @intCast(self.num_layers));
        h = fnv1a64U64(h, @intCast(self.num_kv_heads));
        h = fnv1a64U64(h, @intCast(self.head_dim_k));
        h = fnv1a64U64(h, @intCast(self.head_dim_v));
        h = fnv1a64U64(h, @intCast(self.sink_tokens));
        h = fnv1a64U64(h, @intCast(self.recent_window));
        h = fnv1a64U64(h, @intCast(self.salience_cap));
        h = fnv1a64F32(h, self.salience_pin_threshold);
        h = fnv1a64F32(h, self.gamma);
        h = fnv1a64F32(h, self.eta);
        h = fnv1a64F32(h, self.trust_max_norm);
        h = fnv1a64F32(h, self.eps);
        h = fnv1a64F32(h, self.w_surprisal);
        h = fnv1a64F32(h, self.w_fork);
        h = fnv1a64F32(h, self.w_ext);
        h = fnv1a64F32(h, self.ema_alpha);
        h = fnv1a64F32(h, self.gate_logit);
        h = fnv1a64F32(h, self.spill_err_ratio_threshold);
        h = fnv1a64F32(h, self.spill_eviction_pressure_threshold);
        h = fnv1a64F32(h, self.spill_bloom_saturation_threshold);
        h = fnv1a64U64(h, @intCast(self.spill_min_consecutive_high_err));
        h = fnv1a64U64(h, self.spill_err_ema_warmup);
        return h;
    }

    pub fn kvHeadRecordBytesK(self: KvO1Config) usize {
        return kv_pager.headRecordBytes(.int8_per32, self.head_dim_k);
    }

    pub fn kvHeadRecordBytesV(self: KvO1Config) usize {
        return kv_pager.headRecordBytes(.int8_per32, self.head_dim_v);
    }

    pub fn budget(self: KvO1Config) KvO1Budget {
        const slots = self.tier0Slots();
        const k_rec = self.kvHeadRecordBytesK();
        const v_rec = self.kvHeadRecordBytesV();
        const tier0_kv_bytes = slots * self.num_layers * self.num_kv_heads * (k_rec + v_rec);
        const tier0_meta_bytes = slots * @sizeOf(SlotMeta);
        const tier0_total = tier0_kv_bytes + tier0_meta_bytes;
        const s_bytes = self.num_layers * self.num_kv_heads * self.head_dim_k * self.head_dim_v * @sizeOf(f32);
        const z_bytes = self.num_layers * self.num_kv_heads * self.head_dim_k * @sizeOf(f32);
        const tier1_total = s_bytes + z_bytes;
        const tier2_total = @sizeOf(KvO1SpillGuard);
        const total = tier0_total + tier1_total + tier2_total;
        const denom: f32 = if (total > 0) @floatFromInt(total) else 1.0;
        return .{
            .tier0_int8_bytes = tier0_total,
            .tier1_fast_weight_bytes = tier1_total,
            .tier2_guard_bytes = tier2_total,
            .total_bytes = total,
            .tier0_fraction = @as(f32, @floatFromInt(tier0_total)) / denom,
            .tier1_fraction = @as(f32, @floatFromInt(tier1_total)) / denom,
            .kv_pager_int8_block_bytes = if (self.head_dim_k == self.head_dim_v)
                kv_pager.bytesPerBlock(.int8_per32, self.num_kv_heads, self.head_dim_k, KV_BLOCK_SIZE)
            else
                KV_BLOCK_SIZE * self.num_kv_heads * (k_rec + v_rec),
        };
    }
};

pub const KvO1Budget = struct {
    tier0_int8_bytes: usize,
    tier1_fast_weight_bytes: usize,
    tier2_guard_bytes: usize,
    total_bytes: usize,
    tier0_fraction: f32,
    tier1_fraction: f32,
    kv_pager_int8_block_bytes: usize,
};

pub const SlotKind = enum(u8) {
    empty = 0,
    sink = 1,
    recent = 2,
    pinned = 3,
};

pub const SlotMeta = extern struct {
    token_id: u32 = 0,
    kind: u8 = @backingInt(SlotKind.empty),
    ngram_len: u8 = 0,
    pad0: [2]u8 = @splat(0),
    token_pos: u64 = 0,
    salience: f32 = 0.0,
    prev1: u32 = 0,
    prev2: u32 = 0,
    pad1: u32 = 0,

    pub fn insertNgramSuffixes(self: SlotMeta, bloom: *BloomSummary128) void {
        var uni = [_]u32{self.token_id};
        bloom.insertNgram(&uni);
        if (self.ngram_len >= 2) {
            var bi = [_]u32{ self.prev1, self.token_id };
            bloom.insertNgram(&bi);
        }
        if (self.ngram_len >= 3) {
            var tri = [_]u32{ self.prev2, self.prev1, self.token_id };
            bloom.insertNgram(&tri);
        }
    }
};

/// Tier 2 fail-closed spill guard tracking eviction pressure, 128B Bloom n-grams,
/// and fast-weight residual error ratio `||e||_2 / ||v||_2`.
pub const KvO1SpillGuard = struct {
    bloom: BloomSummary128 = .{},
    pinned_admitted_count: u64 = 0,
    evicted_salient_count: u64 = 0,
    fw_update_count: u64 = 0,
    err_ratio_ema: f32 = 0.0,
    last_err_ratio: f32 = 0.0,
    consecutive_high_err: u32 = 0,
    escalated: bool = false,
    overflow_token_pos: u64 = std.math.maxInt(u64),
    reason: SpillReason = .{},

    pub fn recordPin(self: *KvO1SpillGuard, ngram: []const u32) void {
        self.pinned_admitted_count += 1;
        self.bloom.insertNgram(ngram);
    }

    pub fn recordPinMeta(self: *KvO1SpillGuard, meta: SlotMeta) void {
        self.pinned_admitted_count += 1;
        meta.insertNgramSuffixes(&self.bloom);
    }

    pub fn recordEvictedSalient(self: *KvO1SpillGuard, token_pos: u64, cfg: KvO1Config) void {
        self.evicted_salient_count += 1;
        self.reason.pinned_evicted = true;
        const pressure = self.evictionPressure(cfg);
        if (pressure >= cfg.spill_eviction_pressure_threshold) {
            self.reason.eviction_pressure = true;
            self.markEscalated(token_pos);
        }
    }

    pub fn recordEvictedSalientBlock(self: *KvO1SpillGuard, first_token_pos: u64, n_tokens: usize, cfg: KvO1Config) void {
        if (n_tokens == 0) return;
        self.evicted_salient_count += n_tokens;
        self.reason.pinned_evicted = true;
        const pressure = self.evictionPressure(cfg);
        if (pressure >= cfg.spill_eviction_pressure_threshold) {
            self.reason.eviction_pressure = true;
            self.markEscalated(first_token_pos);
        }
    }

    pub fn recordFwErrorRatio(self: *KvO1SpillGuard, err_ratio: f32, token_pos: u64, cfg: KvO1Config) void {
        const clamped = if (std.math.isFinite(err_ratio) and err_ratio >= 0.0) err_ratio else 1.0e6;
        self.last_err_ratio = clamped;
        if (self.fw_update_count == 0) {
            self.err_ratio_ema = clamped;
        } else {
            self.err_ratio_ema = (1.0 - cfg.ema_alpha) * self.err_ratio_ema + cfg.ema_alpha * clamped;
        }
        self.fw_update_count += 1;

        if (clamped >= cfg.spill_err_ratio_threshold) {
            self.consecutive_high_err +|= 1;
        } else {
            self.consecutive_high_err = 0;
        }

        const ema_tripped = self.fw_update_count >= cfg.spill_err_ema_warmup and
            self.err_ratio_ema >= cfg.spill_err_ratio_threshold;
        if (self.consecutive_high_err >= cfg.spill_min_consecutive_high_err or ema_tripped) {
            self.reason.high_residual_error = true;
            self.markEscalated(token_pos);
        }
    }

    pub fn evictionPressure(self: *const KvO1SpillGuard, cfg: KvO1Config) f32 {
        if (cfg.salience_cap == 0) return if (self.evicted_salient_count > 0) 1.0 else 0.0;
        const raw = @as(f32, @floatFromInt(self.evicted_salient_count)) /
            @as(f32, @floatFromInt(cfg.salience_cap));
        return @min(raw, 1.0);
    }

    fn markEscalated(self: *KvO1SpillGuard, token_pos: u64) void {
        if (!self.escalated) {
            self.escalated = true;
            self.overflow_token_pos = token_pos;
        }
    }

    pub fn evaluateEscalation(self: *KvO1SpillGuard, cfg: KvO1Config, current_pos: u64) EscalationStatus {
        const pressure = self.evictionPressure(cfg);
        const sat = self.bloom.saturation();
        if (pressure >= cfg.spill_eviction_pressure_threshold) {
            self.reason.eviction_pressure = true;
            self.markEscalated(current_pos);
        }
        if (sat >= cfg.spill_bloom_saturation_threshold) {
            self.reason.bloom_saturated = true;
            self.markEscalated(current_pos);
        }
        return .{
            .decision = if (self.escalated or self.reason.eviction_pressure or self.reason.high_residual_error or self.reason.bloom_saturated)
                .spill_to_pager
            else
                .stay_o1,
            .reason = self.reason,
            .eviction_pressure = pressure,
            .err_ratio_ema = self.err_ratio_ema,
            .bloom_saturation = sat,
            .overflow_token_pos = if (self.escalated) self.overflow_token_pos else null,
        };
    }

    pub fn reset(self: *KvO1SpillGuard) void {
        self.* = .{};
    }
};

// ---------------------------------------------------------------------------
// Scalar helpers matching HIP/Metal kernels bit-for-formula
// ---------------------------------------------------------------------------
pub fn sigmoidStable(x: f32) f32 {
    if (x >= 0.0) {
        const e = @exp(-x);
        return 1.0 / (1.0 + e);
    }
    const e = @exp(x);
    return e / (1.0 + e);
}

pub fn phiPositive(x: f32) f32 {
    return if (x >= 0.0) (x + 1.0) else @exp(x);
}

pub fn f16RoundTrip(x: f32) f32 {
    return @floatCast(@as(f16, @floatCast(x)));
}

pub fn quantizeInt8Per32(src_f16: []const u16, dst_bytes: []u8) void {
    const dim = src_f16.len;
    std.debug.assert((dim % 32) == 0);
    const n_groups = dim / 32;
    std.debug.assert(dst_bytes.len == dim + 4 * n_groups);
    const scales_bytes = dst_bytes[dim..];
    var g: usize = 0;
    while (g < n_groups) : (g += 1) {
        const base = g * 32;
        var amax: f32 = 0.0;
        for (0..32) |i| {
            const h: f16 = @bitCast(src_f16[base + i]);
            const v: f32 = @floatCast(h);
            amax = @max(amax, @abs(v));
        }
        const scale: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
        const inv_scale: f32 = if (scale > 0.0) 1.0 / scale else 0.0;
        const s_bits: u32 = @bitCast(scale);
        std.mem.writeInt(u32, scales_bytes[g * 4 ..][0..4], s_bits, .little);
        for (0..32) |i| {
            const h: f16 = @bitCast(src_f16[base + i]);
            const v: f32 = @floatCast(h);
            const q_f = @round(v * inv_scale);
            const q_clamped = std.math.clamp(q_f, -127.0, 127.0);
            const q_i8: i8 = @intFromFloat(q_clamped);
            dst_bytes[base + i] = @bitCast(q_i8);
        }
    }
}

pub fn dequantizeInt8Per32(src_bytes: []const u8, dst_f32: []f32) void {
    const dim = dst_f32.len;
    std.debug.assert((dim % 32) == 0);
    const n_groups = dim / 32;
    std.debug.assert(src_bytes.len == dim + 4 * n_groups);
    const scales_bytes = src_bytes[dim..];
    var g: usize = 0;
    while (g < n_groups) : (g += 1) {
        const base = g * 32;
        const s_bits = std.mem.readInt(u32, scales_bytes[g * 4 ..][0..4], .little);
        const scale: f32 = @bitCast(s_bits);
        for (0..32) |i| {
            const q_i8: i8 = @bitCast(src_bytes[base + i]);
            dst_f32[base + i] = @as(f32, @floatFromInt(q_i8)) * scale;
        }
    }
}

/// Group-32 affine `(f16 scale, f16 zero)` quantization matching `hix2_kv_quant_group32_write`
/// in `kernels/hip/common/hix2_common.h` and `glimmer_ops.hip/glimmer_ops.metal` (144 B for d=128).
pub fn quantizeInt8Per32AffineF16(src_f16: []const u16, dst_bytes: []u8) void {
    const dim = src_f16.len;
    std.debug.assert((dim % 32) == 0);
    const n_groups = dim / 32;
    std.debug.assert(dst_bytes.len == dim + 4 * n_groups);
    const meta_bytes = dst_bytes[dim..];
    var g: usize = 0;
    while (g < n_groups) : (g += 1) {
        const base = g * 32;
        var lo: f32 = @floatCast(@as(f16, @bitCast(src_f16[base])));
        var hi: f32 = lo;
        for (1..32) |i| {
            const v: f32 = @floatCast(@as(f16, @bitCast(src_f16[base + i])));
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const zero: f32 = 0.5 * (lo + hi);
        const scale: f32 = @max((hi - lo) * (1.0 / 254.0), 1.0e-6);
        const s_h: u16 = @bitCast(@as(f16, @floatCast(scale)));
        const z_h: u16 = @bitCast(@as(f16, @floatCast(zero)));
        const meta_word: u32 = @as(u32, s_h) | (@as(u32, z_h) << 16);
        std.mem.writeInt(u32, meta_bytes[g * 4 ..][0..4], meta_word, .little);
        const s_q: f32 = @floatCast(@as(f16, @bitCast(s_h)));
        const z_q: f32 = @floatCast(@as(f16, @bitCast(z_h)));
        for (0..32) |i| {
            const v: f32 = @floatCast(@as(f16, @bitCast(src_f16[base + i])));
            const qi_f = @round((v - z_q) / s_q);
            const qi_c = std.math.clamp(qi_f, -127.0, 127.0);
            const qi: i8 = @intFromFloat(qi_c);
            dst_bytes[base + i] = @bitCast(qi);
        }
    }
}

/// Group-32 affine `(f16 scale, f16 zero)` dequantization matching `glimmer_dequant_kv_group32`
/// and `kvo1_read_kv_elem_f32` (`val = q * sc + zp`).
pub fn dequantizeInt8Per32AffineF16(src_bytes: []const u8, dst_f32: []f32) void {
    const dim = dst_f32.len;
    std.debug.assert((dim % 32) == 0);
    const n_groups = dim / 32;
    std.debug.assert(src_bytes.len == dim + 4 * n_groups);
    const meta_bytes = src_bytes[dim..];
    var g: usize = 0;
    while (g < n_groups) : (g += 1) {
        const base = g * 32;
        const meta_word = std.mem.readInt(u32, meta_bytes[g * 4 ..][0..4], .little);
        const s_h: u16 = @intCast(meta_word & 0xFFFF);
        const z_h: u16 = @intCast(meta_word >> 16);
        const sc: f32 = @floatCast(@as(f16, @bitCast(s_h)));
        const zp: f32 = @floatCast(@as(f16, @bitCast(z_h)));
        for (0..32) |i| {
            const q_i8: i8 = @bitCast(src_bytes[base + i]);
            dst_f32[base + i] = @as(f32, @floatFromInt(q_i8)) * sc + zp;
        }
    }
}

// ---------------------------------------------------------------------------
// CPU Reference Implementations for the 3 GPU Kernels
// ---------------------------------------------------------------------------
pub const SalienceResult = struct {
    salience: f32,
    surprisal: f32,
    margin: f32,
    top1_id: u32,
};

pub fn salienceScoreCpu(
    logits: []const f32,
    target_id: ?u32,
    h_ema: ?*f32,
    ext_boost: f32,
    w_surprisal: f32,
    w_fork: f32,
    w_ext: f32,
    ema_alpha: f32,
    eps_in: f32,
    read_only_ema: bool,
) SalienceResult {
    std.debug.assert(logits.len > 0);
    const eps = @max(eps_in, 1e-12);
    var m1: f32 = logits[0];
    var idx1: u32 = 0;
    var m2: f32 = -std.math.inf(f32);
    var sum_exp: f32 = 1.0;

    for (logits[1..], 1..) |x, i| {
        if (x > m1) {
            sum_exp = sum_exp * @exp(m1 - x) + 1.0;
            m2 = m1;
            m1 = x;
            idx1 = @intCast(i);
        } else {
            if (x > m2) m2 = x;
            sum_exp += @exp(x - m1);
        }
    }

    const log_z = m1 + @log(@max(sum_exp, eps));
    const y_logit = if (target_id) |tid|
        (if (tid < logits.len) logits[tid] else m1)
    else
        m1;
    const surprisal = @max(0.0, log_z - y_logit);
    const h_prev: f32 = if (h_ema) |p| p.* else 0.0;
    const excess = @max(0.0, surprisal - h_prev);
    const margin = if (logits.len >= 2 and std.math.isFinite(m2)) @max(0.0, m1 - m2) else 0.0;
    const ext = @max(0.0, ext_boost);
    const salience = w_surprisal * excess + w_fork * (1.0 / (1.0 + margin)) + w_ext * ext;
    if (h_ema) |p| {
        if (!read_only_ema) {
            p.* = (1.0 - ema_alpha) * h_prev + ema_alpha * surprisal;
        }
    }
    return .{
        .salience = salience,
        .surprisal = surprisal,
        .margin = margin,
        .top1_id = idx1,
    };
}

/// CPU reference matching `hix2_kvo1_fw_delta_update_f16` for one token & one KV head.
pub fn fwDeltaUpdateSingleHeadCpu(
    k_f16: []const u16,
    v_f16: []const u16,
    state_s: []f32,
    norm_z: []f32,
    gamma: f32,
    eta: f32,
    trust_max_norm: f32,
    eps_in: f32,
) f32 {
    const d_k = k_f16.len;
    const d_v = v_f16.len;
    std.debug.assert(d_k <= MAX_HEAD_DIM and d_v <= MAX_HEAD_DIM);
    std.debug.assert(state_s.len == d_k * d_v and norm_z.len == d_k);
    const eps = @max(eps_in, 1e-12);

    var phi: [MAX_HEAD_DIM]f32 = undefined;
    var err_buf: [MAX_HEAD_DIM]f32 = undefined;

    var phi_sq: f32 = 0.0;
    for (0..d_k) |i| {
        const h: f16 = @bitCast(k_f16[i]);
        const p = phiPositive(@floatCast(h));
        phi[i] = p;
        phi_sq += p * p;
    }
    const inv_phi = 1.0 / @sqrt(phi_sq + eps);
    var z_dot: f32 = 0.0;
    for (0..d_k) |i| {
        phi[i] *= inv_phi;
        z_dot += phi[i] * (gamma * norm_z[i]);
    }

    var err_sq: f32 = 0.0;
    var v_sq: f32 = 0.0;
    for (0..d_v) |j| {
        var pred: f32 = 0.0;
        for (0..d_k) |i| {
            pred += phi[i] * state_s[i * d_v + j];
        }
        const vh: f16 = @bitCast(v_f16[j]);
        const vj: f32 = @floatCast(vh);
        const ej = vj - gamma * pred;
        err_buf[j] = ej;
        err_sq += ej * ej;
        v_sq += vj * vj;
    }

    const err_norm = @sqrt(err_sq);
    const v_norm = @sqrt(v_sq);
    const eta_eff: f32 = if (trust_max_norm > 0.0 and eta * err_norm > trust_max_norm)
        trust_max_norm / @max(err_norm, eps)
    else
        eta;
    const eta_z = std.math.clamp(eta_eff, 0.0, 1.0);

    for (0..d_k) |i| {
        const row = state_s[i * d_v ..][0..d_v];
        const pi = phi[i];
        for (0..d_v) |j| {
            row[j] = gamma * row[j] + (eta_eff * err_buf[j]) * pi;
        }
    }
    const z_delta = eta_z * (1.0 - z_dot);
    for (0..d_k) |i| {
        norm_z[i] = gamma * norm_z[i] + z_delta * phi[i];
    }
    return err_norm / @max(v_norm, eps);
}

/// Quantizes one row of `src_f16` into planar symmetric group-32 INT8 + f16 scales
/// matching `mistral5_ops.hip:1132-1158` (`dst_q`: `[dim] i8`, `dst_sc`: `[dim/32] u16` f16 bits).
pub fn quantizeInt8PlanarSymF16(src_f16: []const u16, dst_q: []u8, dst_sc: []u8) void {
    const dim = src_f16.len;
    std.debug.assert((dim & 31) == 0);
    const n_grp = dim / 32;
    std.debug.assert(dst_q.len == dim and dst_sc.len == n_grp * 2);
    for (0..n_grp) |g| {
        const base = g * 32;
        var amax: f32 = 0.0;
        for (0..32) |i| {
            const v: f32 = @floatCast(@as(f16, @bitCast(src_f16[base + i])));
            amax = @max(amax, @abs(v));
        }
        const sc_h: f16 = @floatCast(amax * (1.0 / 127.0));
        const sc_f: f32 = @floatCast(sc_h);
        const inv: f32 = if (sc_f > 0.0) (1.0 / sc_f) else 0.0;
        for (0..32) |i| {
            const v: f32 = @floatCast(@as(f16, @bitCast(src_f16[base + i])));
            const q_f = @round(v * inv);
            const q_i: i32 = std.math.clamp(@as(i32, @intFromFloat(q_f)), -127, 127);
            dst_q[base + i] = @bitCast(@as(i8, @intCast(q_i)));
        }
        std.mem.writeInt(u16, dst_sc[g * 2 ..][0..2], @bitCast(sc_h), .little);
    }
}

/// Dequantizes one row of planar symmetric group-32 INT8 + f16 scales matching `mistral5_ops.hip`.
pub fn dequantizeInt8PlanarSymF16(src_q: []const u8, src_sc: []const u8, dst_f32: []f32) void {
    const dim = dst_f32.len;
    std.debug.assert((dim & 31) == 0);
    const n_grp = dim / 32;
    std.debug.assert(src_q.len == dim and src_sc.len == n_grp * 2);
    for (0..n_grp) |g| {
        const sc_bits = std.mem.readInt(u16, src_sc[g * 2 ..][0..2], .little);
        const sc: f32 = @floatCast(@as(f16, @bitCast(sc_bits)));
        const base = g * 32;
        for (0..32) |i| {
            const qv: i8 = @bitCast(src_q[base + i]);
            dst_f32[base + i] = @as(f32, @floatFromInt(qv)) * sc;
        }
    }
}

/// CPU reference matching `hix2_kvo1_fw_delta_update_kv_block` (FP16, affine INT8_PER32,
/// and planar symmetric INT8_PLANAR_SYM; interleaved or separate K/V pools).
pub fn fwDeltaUpdateKvBlockCpu(
    kv_pool_bytes: []const u8,
    block_idx: u32,
    n_tokens: u32,
    block_size: u32,
    n_kv_heads: u32,
    d_k: u32,
    d_v: u32,
    kv_mode: u32,
    state_s: []f32,
    norm_z: []f32,
    err_ratio_out: ?[]f32,
    gamma: f32,
    eta: f32,
    trust_max_norm: f32,
    eps_in: f32,
) void {
    fwDeltaUpdateKvBlockExCpu(
        kv_pool_bytes,
        null,
        block_idx,
        n_tokens,
        block_size,
        n_kv_heads,
        d_k,
        d_v,
        kv_mode,
        state_s,
        norm_z,
        err_ratio_out,
        gamma,
        eta,
        trust_max_norm,
        eps_in,
    );
}

/// Extended CPU reference supporting optional separate `v_pool_bytes` and `KV_MODE_INT8_PLANAR_SYM`.
pub fn fwDeltaUpdateKvBlockExCpu(
    kv_pool_bytes: []const u8,
    v_pool_bytes_opt: ?[]const u8,
    block_idx: u32,
    n_tokens: u32,
    block_size: u32,
    n_kv_heads: u32,
    d_k: u32,
    d_v: u32,
    kv_mode: u32,
    state_s: []f32,
    norm_z: []f32,
    err_ratio_out: ?[]f32,
    gamma: f32,
    eta: f32,
    trust_max_norm: f32,
    eps_in: f32,
) void {
    if (n_tokens == 0 or block_size == 0 or n_tokens > block_size or n_kv_heads == 0) return;
    if (d_k == 0 or d_k > MAX_HEAD_DIM or d_v == 0 or d_v > MAX_HEAD_DIM) return;
    if (kv_mode != KV_MODE_FP16 and kv_mode != KV_MODE_INT8_PER32 and kv_mode != KV_MODE_INT8_PLANAR_SYM) return;
    if (kv_mode != KV_MODE_FP16 and ((d_k & 31) != 0 or (d_v & 31) != 0)) return;

    const eps = @max(eps_in, 1e-12);
    const dk: usize = d_k;
    const dv: usize = d_v;
    const n_h: usize = n_kv_heads;
    const bs: usize = block_size;
    const is_planar_sym = (kv_mode == KV_MODE_INT8_PLANAR_SYM);
    const k_groups: usize = dk / 32;
    const v_groups: usize = dv / 32;
    const k_rec_bytes: usize = if (kv_mode == KV_MODE_FP16) dk * 2 else if (is_planar_sym) dk else dk + k_groups * 4;
    const v_rec_bytes: usize = if (kv_mode == KV_MODE_FP16) dv * 2 else if (is_planar_sym) dv else dv + v_groups * 4;
    const pool_recs: usize = n_h * bs;
    const k_data_bytes: usize = pool_recs * k_rec_bytes;
    const v_data_bytes: usize = pool_recs * v_rec_bytes;
    const k_pool_bytes: usize = if (is_planar_sym) k_data_bytes + pool_recs * k_groups * 2 else k_data_bytes;
    const v_pool_bytes_blk: usize = if (is_planar_sym) v_data_bytes + pool_recs * v_groups * 2 else v_data_bytes;
    const v_src: []const u8 = v_pool_bytes_opt orelse kv_pool_bytes;
    const k_blk_base: usize = if (v_pool_bytes_opt != null)
        @as(usize, block_idx) * k_pool_bytes
    else
        @as(usize, block_idx) * (k_pool_bytes + v_pool_bytes_blk);
    const v_blk_base: usize = if (v_pool_bytes_opt != null)
        @as(usize, block_idx) * v_pool_bytes_blk
    else
        k_blk_base + k_pool_bytes;

    var k_f32: [MAX_HEAD_DIM]f32 = undefined;
    var v_f32: [MAX_HEAD_DIM]f32 = undefined;
    var phi: [MAX_HEAD_DIM]f32 = undefined;
    var err_buf: [MAX_HEAD_DIM]f32 = undefined;

    for (0..n_h) |h| {
        const s_slice = state_s[h * dk * dv ..][0 .. dk * dv];
        const z_slice = norm_z[h * dk ..][0..dk];
        const head_row_base = h * bs;
        const k_head_base = k_blk_base + head_row_base * k_rec_bytes;
        const v_head_base = v_blk_base + head_row_base * v_rec_bytes;
        const k_sc_base = k_blk_base + k_data_bytes + head_row_base * k_groups * 2;
        const v_sc_base = v_blk_base + v_data_bytes + head_row_base * v_groups * 2;

        for (0..n_tokens) |t| {
            const k_rec = kv_pool_bytes[k_head_base + t * k_rec_bytes ..][0..k_rec_bytes];
            const v_rec = v_src[v_head_base + t * v_rec_bytes ..][0..v_rec_bytes];
            if (kv_mode == KV_MODE_FP16) {
                for (0..dk) |i| {
                    const bits = std.mem.readInt(u16, k_rec[i * 2 ..][0..2], .little);
                    k_f32[i] = @floatCast(@as(f16, @bitCast(bits)));
                }
                for (0..dv) |j| {
                    const bits = std.mem.readInt(u16, v_rec[j * 2 ..][0..2], .little);
                    v_f32[j] = @floatCast(@as(f16, @bitCast(bits)));
                }
            } else if (is_planar_sym) {
                const k_sc = kv_pool_bytes[k_sc_base + t * k_groups * 2 ..][0 .. k_groups * 2];
                const v_sc = v_src[v_sc_base + t * v_groups * 2 ..][0 .. v_groups * 2];
                dequantizeInt8PlanarSymF16(k_rec, k_sc, k_f32[0..dk]);
                dequantizeInt8PlanarSymF16(v_rec, v_sc, v_f32[0..dv]);
            } else {
                dequantizeInt8Per32AffineF16(k_rec, k_f32[0..dk]);
                dequantizeInt8Per32AffineF16(v_rec, v_f32[0..dv]);
            }

            var phi_sq: f32 = 0.0;
            for (0..dk) |i| {
                const p = phiPositive(k_f32[i]);
                phi[i] = p;
                phi_sq += p * p;
            }
            const inv_phi = 1.0 / @sqrt(phi_sq + eps);
            var z_dot: f32 = 0.0;
            for (0..dk) |i| {
                phi[i] *= inv_phi;
                z_dot += phi[i] * (gamma * z_slice[i]);
            }

            var err_sq: f32 = 0.0;
            var v_sq: f32 = 0.0;
            for (0..dv) |j| {
                var pred: f32 = 0.0;
                for (0..dk) |i| {
                    pred += phi[i] * s_slice[i * dv + j];
                }
                const ej = v_f32[j] - gamma * pred;
                err_buf[j] = ej;
                err_sq += ej * ej;
                v_sq += v_f32[j] * v_f32[j];
            }

            const err_norm = @sqrt(err_sq);
            const v_norm = @sqrt(v_sq);
            const eta_eff: f32 = if (trust_max_norm > 0.0 and eta * err_norm > trust_max_norm)
                trust_max_norm / @max(err_norm, eps)
            else
                eta;
            const eta_z = std.math.clamp(eta_eff, 0.0, 1.0);
            if (err_ratio_out) |ep| {
                ep[t * n_h + h] = err_norm / @max(v_norm, eps);
            }

            for (0..dk) |i| {
                const row = s_slice[i * dv ..][0..dv];
                const pi = phi[i];
                for (0..dv) |j| {
                    row[j] = gamma * row[j] + (eta_eff * err_buf[j]) * pi;
                }
            }
            const z_delta = eta_z * (1.0 - z_dot);
            for (0..dk) |i| {
                z_slice[i] = gamma * z_slice[i] + z_delta * phi[i];
            }
        }
    }
}

/// CPU reference matching `hix2_kvo1_fw_query_fuse_f16` for one query head.
pub fn fwQueryFuseSingleHeadCpu(
    q_f16: []const u16,
    state_s: []const f32,
    norm_z: []const f32,
    exact_out_f16: []const u16,
    fused_out_f16: []u16,
    gate_logit: f32,
    eps_in: f32,
) void {
    const d_k = q_f16.len;
    const d_v = exact_out_f16.len;
    std.debug.assert(d_k <= MAX_HEAD_DIM and d_v <= MAX_HEAD_DIM);
    std.debug.assert(state_s.len == d_k * d_v and norm_z.len == d_k and fused_out_f16.len == d_v);
    const eps = @max(eps_in, 1e-12);

    var phi: [MAX_HEAD_DIM]f32 = undefined;
    var phi_sq: f32 = 0.0;
    for (0..d_k) |i| {
        const qh: f16 = @bitCast(q_f16[i]);
        const p = phiPositive(@floatCast(qh));
        phi[i] = p;
        phi_sq += p * p;
    }
    const inv_phi = 1.0 / @sqrt(phi_sq + eps);
    var raw_z_dot: f32 = 0.0;
    for (0..d_k) |i| {
        phi[i] *= inv_phi;
        raw_z_dot += phi[i] * norm_z[i];
    }
    const z_dot = @max(0.0, raw_z_dot);
    const alpha_exact = sigmoidStable(gate_logit);
    const fw_conf = z_dot / (z_dot + eps);
    const w_fw = (1.0 - alpha_exact) * fw_conf;
    const norm = alpha_exact + w_fw;
    const inv_denom = 1.0 / (z_dot + eps);

    for (0..d_v) |j| {
        var num: f32 = 0.0;
        for (0..d_k) |i| {
            num += phi[i] * state_s[i * d_v + j];
        }
        const o_fw = num * inv_denom;
        const oh: f16 = @bitCast(exact_out_f16[j]);
        const o_exact: f32 = @floatCast(oh);
        const o_fused = if (norm > 0.0) ((alpha_exact * o_exact + w_fw * o_fw) / norm) else o_exact;
        fused_out_f16[j] = @bitCast(@as(f16, @floatCast(o_fused)));
    }
}

// ---------------------------------------------------------------------------
// Snapshot header compatible with radix_tree.zig prefix hashes
// ---------------------------------------------------------------------------
const SnapshotHeader = extern struct {
    magic: u64,
    version: u32,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim_k: u32,
    head_dim_v: u32,
    sink_tokens: u32,
    recent_window: u32,
    salience_cap: u32,
    prefix_hash: u64,
    prefix_len: u64,
    total_tokens_seen: u64,
    sink_filled: u64,
    recent_filled: u64,
    recent_write_idx: u64,
    h_ema: f32,
    prev_count: u8,
    pad0: [3]u8,
    prev_tokens: [2]u32,
    config_fingerprint: u64,
    payload_bytes: u64,
    checksum: u64,
};

fn fnv1a64Update(h_in: u64, bytes: []const u8) u64 {
    var h = h_in;
    for (bytes) |b| {
        h ^= b;
        h *%= 0x0000_0100_0000_01B3;
    }
    return h;
}

fn fnv1a64U64(h_in: u64, v: u64) u64 {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, v, .little);
    return fnv1a64Update(h_in, &buf);
}

fn fnv1a64F32(h_in: u64, v: f32) u64 {
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, @bitCast(v), .little);
    return fnv1a64Update(h_in, &buf);
}

fn snapshotChecksum(bytes: []const u8) u64 {
    const csum_off = @offsetOf(SnapshotHeader, "checksum");
    var h: u64 = 0xCBF2_9CE4_8422_2325;
    h = fnv1a64Update(h, bytes[0..csum_off]);
    h = fnv1a64Update(h, bytes[@sizeOf(SnapshotHeader)..]);
    return h;
}

/// Strictly O(1) fixed-budget three-tier KV-cache manager (CPU host store + reference).
pub const KvO1Cache = struct {
    allocator: std.mem.Allocator,
    cfg: KvO1Config,
    budget: KvO1Budget,
    k_rec_bytes: usize,
    v_rec_bytes: usize,
    slot_k_stride: usize,
    slot_v_stride: usize,

    // Tier 0: fixed-cap INT8 per-32 KV slots + metadata
    tier0_k: []u8,
    tier0_v: []u8,
    tier0_meta: []SlotMeta,

    // Tier 1: fixed-size FP32 trust-region fast-weight state
    state_s: []f32,
    norm_z: []f32,

    // Tier 2: fail-closed spill guard & running state
    spill_guard: KvO1SpillGuard = .{},
    h_ema: f32 = 0.0,
    total_tokens_seen: u64 = 0,
    sink_filled: usize = 0,
    recent_filled: usize = 0,
    recent_write_idx: usize = 0,
    prev_tokens: [2]u32 = .{ 0, 0 },
    prev_count: u8 = 0,

    // Scratch buffers reused per evicted token (allocated once, O(1))
    scratch_k_f32: []f32,
    scratch_v_f32: []f32,
    scratch_k_f16: []u16,
    scratch_v_f16: []u16,

    pub fn init(allocator: std.mem.Allocator, cfg: KvO1Config) !KvO1Cache {
        try cfg.validate();
        const slots = cfg.tier0Slots();
        const k_rec = cfg.kvHeadRecordBytesK();
        const v_rec = cfg.kvHeadRecordBytesV();
        const slot_k_stride = cfg.num_layers * cfg.num_kv_heads * k_rec;
        const slot_v_stride = cfg.num_layers * cfg.num_kv_heads * v_rec;

        const tier0_k = try allocator.alloc(u8, slots * slot_k_stride);
        errdefer allocator.free(tier0_k);
        const tier0_v = try allocator.alloc(u8, slots * slot_v_stride);
        errdefer allocator.free(tier0_v);
        const tier0_meta = try allocator.alloc(SlotMeta, slots);
        errdefer allocator.free(tier0_meta);
        @memset(tier0_k, 0);
        @memset(tier0_v, 0);
        @memset(tier0_meta, SlotMeta{});

        const s_len = cfg.num_layers * cfg.num_kv_heads * cfg.head_dim_k * cfg.head_dim_v;
        const z_len = cfg.num_layers * cfg.num_kv_heads * cfg.head_dim_k;
        const state_s = try allocator.alloc(f32, s_len);
        errdefer allocator.free(state_s);
        const norm_z = try allocator.alloc(f32, z_len);
        errdefer allocator.free(norm_z);
        @memset(state_s, 0.0);
        @memset(norm_z, 0.0);

        const scratch_k_f32 = try allocator.alloc(f32, cfg.head_dim_k);
        errdefer allocator.free(scratch_k_f32);
        const scratch_v_f32 = try allocator.alloc(f32, cfg.head_dim_v);
        errdefer allocator.free(scratch_v_f32);
        const scratch_k_f16 = try allocator.alloc(u16, cfg.head_dim_k);
        errdefer allocator.free(scratch_k_f16);
        const scratch_v_f16 = try allocator.alloc(u16, cfg.head_dim_v);
        errdefer allocator.free(scratch_v_f16);

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .budget = cfg.budget(),
            .k_rec_bytes = k_rec,
            .v_rec_bytes = v_rec,
            .slot_k_stride = slot_k_stride,
            .slot_v_stride = slot_v_stride,
            .tier0_k = tier0_k,
            .tier0_v = tier0_v,
            .tier0_meta = tier0_meta,
            .state_s = state_s,
            .norm_z = norm_z,
            .scratch_k_f32 = scratch_k_f32,
            .scratch_v_f32 = scratch_v_f32,
            .scratch_k_f16 = scratch_k_f16,
            .scratch_v_f16 = scratch_v_f16,
        };
    }

    pub fn deinit(self: *KvO1Cache) void {
        self.allocator.free(self.tier0_k);
        self.allocator.free(self.tier0_v);
        self.allocator.free(self.tier0_meta);
        self.allocator.free(self.state_s);
        self.allocator.free(self.norm_z);
        self.allocator.free(self.scratch_k_f32);
        self.allocator.free(self.scratch_v_f32);
        self.allocator.free(self.scratch_k_f16);
        self.allocator.free(self.scratch_v_f16);
        self.* = undefined;
    }

    /// Exact backing bytes owned by Tier 0 + Tier 1 + Tier 2 guard (strictly O(1) in L).
    pub fn totalAllocatedBytes(self: *const KvO1Cache) usize {
        return self.tier0_k.len +
            self.tier0_v.len +
            self.tier0_meta.len * @sizeOf(SlotMeta) +
            self.state_s.len * @sizeOf(f32) +
            self.norm_z.len * @sizeOf(f32) +
            @sizeOf(KvO1SpillGuard);
    }

    fn recentBase(self: *const KvO1Cache) usize {
        return self.cfg.sink_tokens;
    }

    fn pinnedBase(self: *const KvO1Cache) usize {
        return self.cfg.sink_tokens + self.cfg.recent_window;
    }

    fn writeSlotQuantized(
        self: *KvO1Cache,
        slot_idx: usize,
        meta: SlotMeta,
        k_f16: []const u16,
        v_f16: []const u16,
    ) void {
        self.tier0_meta[slot_idx] = meta;
        const k_dst_slot = self.tier0_k[slot_idx * self.slot_k_stride ..][0..self.slot_k_stride];
        const v_dst_slot = self.tier0_v[slot_idx * self.slot_v_stride ..][0..self.slot_v_stride];
        const n_lh = self.cfg.num_layers * self.cfg.num_kv_heads;
        for (0..n_lh) |lh| {
            quantizeInt8Per32(
                k_f16[lh * self.cfg.head_dim_k ..][0..self.cfg.head_dim_k],
                k_dst_slot[lh * self.k_rec_bytes ..][0..self.k_rec_bytes],
            );
            quantizeInt8Per32(
                v_f16[lh * self.cfg.head_dim_v ..][0..self.cfg.head_dim_v],
                v_dst_slot[lh * self.v_rec_bytes ..][0..self.v_rec_bytes],
            );
        }
    }

    fn compressSlotToFastWeights(self: *KvO1Cache, slot_idx: usize, token_pos: u64) void {
        const k_src_slot = self.tier0_k[slot_idx * self.slot_k_stride ..][0..self.slot_k_stride];
        const v_src_slot = self.tier0_v[slot_idx * self.slot_v_stride ..][0..self.slot_v_stride];
        const d_k = self.cfg.head_dim_k;
        const d_v = self.cfg.head_dim_v;
        const n_lh = self.cfg.num_layers * self.cfg.num_kv_heads;

        var max_err_ratio: f32 = 0.0;
        for (0..n_lh) |lh| {
            dequantizeInt8Per32(k_src_slot[lh * self.k_rec_bytes ..][0..self.k_rec_bytes], self.scratch_k_f32);
            dequantizeInt8Per32(v_src_slot[lh * self.v_rec_bytes ..][0..self.v_rec_bytes], self.scratch_v_f32);
            for (0..d_k) |i| self.scratch_k_f16[i] = @bitCast(@as(f16, @floatCast(self.scratch_k_f32[i])));
            for (0..d_v) |j| self.scratch_v_f16[j] = @bitCast(@as(f16, @floatCast(self.scratch_v_f32[j])));

            const s_slice = self.state_s[lh * d_k * d_v ..][0 .. d_k * d_v];
            const z_slice = self.norm_z[lh * d_k ..][0..d_k];
            const err_r = fwDeltaUpdateSingleHeadCpu(
                self.scratch_k_f16,
                self.scratch_v_f16,
                s_slice,
                z_slice,
                self.cfg.gamma,
                self.cfg.eta,
                self.cfg.trust_max_norm,
                self.cfg.eps,
            );
            max_err_ratio = @max(max_err_ratio, err_r);
        }
        self.spill_guard.recordFwErrorRatio(max_err_ratio, token_pos, self.cfg);
    }

    fn findPinnedVictim(self: *const KvO1Cache) struct { slot: usize, meta: SlotMeta } {
        const base = self.pinnedBase();
        var best_slot = base;
        var best_meta = self.tier0_meta[base];
        if (best_meta.kind == @backingInt(SlotKind.empty)) {
            return .{ .slot = best_slot, .meta = best_meta };
        }
        for (1..self.cfg.salience_cap) |i| {
            const idx = base + i;
            const m = self.tier0_meta[idx];
            if (m.kind == @backingInt(SlotKind.empty)) {
                return .{ .slot = idx, .meta = m };
            }
            if (m.salience < best_meta.salience or
                (m.salience == best_meta.salience and m.token_pos < best_meta.token_pos))
            {
                best_slot = idx;
                best_meta = m;
            }
        }
        return .{ .slot = best_slot, .meta = best_meta };
    }

    /// Append one token across all `(layer, kv_head)` entries in O(1) memory.
    /// `k_f16` layout: `[num_layers * num_kv_heads * head_dim_k]` packed IEEE f16 bits.
    /// `v_f16` layout: `[num_layers * num_kv_heads * head_dim_v]` packed IEEE f16 bits.
    pub fn appendToken(
        self: *KvO1Cache,
        token_id: u32,
        salience: f32,
        k_f16: []const u16,
        v_f16: []const u16,
    ) EscalationStatus {
        const n_lh = self.cfg.num_layers * self.cfg.num_kv_heads;
        std.debug.assert(k_f16.len == n_lh * self.cfg.head_dim_k);
        std.debug.assert(v_f16.len == n_lh * self.cfg.head_dim_v);

        const pos = self.total_tokens_seen;
        self.total_tokens_seen += 1;

        const meta_prev1: u32 = switch (self.prev_count) {
            0 => 0,
            1 => self.prev_tokens[0],
            else => self.prev_tokens[1],
        };
        const meta_prev2: u32 = if (self.prev_count >= 2) self.prev_tokens[0] else 0;
        const ngram_len: u8 = switch (self.prev_count) {
            0 => 1,
            1 => 2,
            else => 3,
        };
        if (self.prev_count == 0) {
            self.prev_tokens[0] = token_id;
            self.prev_count = 1;
        } else if (self.prev_count == 1) {
            self.prev_tokens[1] = token_id;
            self.prev_count = 2;
        } else {
            self.prev_tokens[0] = self.prev_tokens[1];
            self.prev_tokens[1] = token_id;
        }

        const incoming_meta = SlotMeta{
            .token_id = token_id,
            .kind = @backingInt(SlotKind.recent),
            .ngram_len = ngram_len,
            .token_pos = pos,
            .salience = salience,
            .prev1 = meta_prev1,
            .prev2 = meta_prev2,
        };

        // 1) Fill immutable attention-sink slots first.
        if (self.sink_filled < self.cfg.sink_tokens) {
            var sink_meta = incoming_meta;
            sink_meta.kind = @backingInt(SlotKind.sink);
            self.writeSlotQuantized(self.sink_filled, sink_meta, k_f16, v_f16);
            self.sink_filled += 1;
            return self.spill_guard.evaluateEscalation(self.cfg, pos);
        }

        // 2) If recent_window == 0, route directly to salience pool / Tier 1.
        if (self.cfg.recent_window == 0) {
            self.routeAgedCandidate(incoming_meta, k_f16, v_f16);
            return self.spill_guard.evaluateEscalation(self.cfg, pos);
        }

        // 3) Insert into recent sliding-window ring; age out oldest on wrap.
        const slot_idx = self.recentBase() + self.recent_write_idx;
        if (self.recent_filled < self.cfg.recent_window) {
            self.writeSlotQuantized(slot_idx, incoming_meta, k_f16, v_f16);
            self.recent_filled += 1;
            self.recent_write_idx = (self.recent_write_idx + 1) % self.cfg.recent_window;
            return self.spill_guard.evaluateEscalation(self.cfg, pos);
        }

        const aged_meta = self.tier0_meta[slot_idx];
        const aged_pin = self.cfg.salience_cap > 0 and aged_meta.salience >= self.cfg.salience_pin_threshold;
        if (aged_pin) {
            const victim = self.findPinnedVictim();
            if (victim.meta.kind == @backingInt(SlotKind.empty)) {
                self.copySlot(victim.slot, slot_idx);
                var pm = aged_meta;
                pm.kind = @backingInt(SlotKind.pinned);
                self.tier0_meta[victim.slot] = pm;
                self.spill_guard.recordPinMeta(pm);
            } else if (aged_meta.salience > victim.meta.salience) {
                // Displace lower-salience pinned slot into Tier 1 & record eviction pressure.
                self.compressSlotToFastWeights(victim.slot, victim.meta.token_pos);
                self.spill_guard.recordEvictedSalient(victim.meta.token_pos, self.cfg);
                self.copySlot(victim.slot, slot_idx);
                var pm = aged_meta;
                pm.kind = @backingInt(SlotKind.pinned);
                self.tier0_meta[victim.slot] = pm;
                self.spill_guard.recordPinMeta(pm);
            } else {
                // Candidate is salient but below every pinned slot: compress + flag spill pressure.
                self.compressSlotToFastWeights(slot_idx, aged_meta.token_pos);
                self.spill_guard.recordEvictedSalient(aged_meta.token_pos, self.cfg);
            }
        } else {
            self.compressSlotToFastWeights(slot_idx, aged_meta.token_pos);
        }

        // Overwrite recent slot with incoming token and advance ring cursor.
        self.writeSlotQuantized(slot_idx, incoming_meta, k_f16, v_f16);
        self.recent_write_idx = (self.recent_write_idx + 1) % self.cfg.recent_window;
        if (salience >= self.cfg.salience_pin_threshold) {
            incoming_meta.insertNgramSuffixes(&self.spill_guard.bloom);
        }
        return self.spill_guard.evaluateEscalation(self.cfg, pos);
    }

    fn routeAgedCandidate(
        self: *KvO1Cache,
        meta: SlotMeta,
        k_f16: []const u16,
        v_f16: []const u16,
    ) void {
        if (self.cfg.salience_cap > 0 and meta.salience >= self.cfg.salience_pin_threshold) {
            const victim = self.findPinnedVictim();
            if (victim.meta.kind == @backingInt(SlotKind.empty) or meta.salience > victim.meta.salience) {
                if (victim.meta.kind != @backingInt(SlotKind.empty)) {
                    self.compressSlotToFastWeights(victim.slot, victim.meta.token_pos);
                    self.spill_guard.recordEvictedSalient(victim.meta.token_pos, self.cfg);
                }
                var pm = meta;
                pm.kind = @backingInt(SlotKind.pinned);
                self.writeSlotQuantized(victim.slot, pm, k_f16, v_f16);
                self.spill_guard.recordPinMeta(pm);
                return;
            }
            self.spill_guard.recordEvictedSalient(meta.token_pos, self.cfg);
        }
        const d_k = self.cfg.head_dim_k;
        const d_v = self.cfg.head_dim_v;
        const n_lh = self.cfg.num_layers * self.cfg.num_kv_heads;
        var max_err: f32 = 0.0;
        for (0..n_lh) |lh| {
            const r = fwDeltaUpdateSingleHeadCpu(
                k_f16[lh * d_k ..][0..d_k],
                v_f16[lh * d_v ..][0..d_v],
                self.state_s[lh * d_k * d_v ..][0 .. d_k * d_v],
                self.norm_z[lh * d_k ..][0..d_k],
                self.cfg.gamma,
                self.cfg.eta,
                self.cfg.trust_max_norm,
                self.cfg.eps,
            );
            max_err = @max(max_err, r);
        }
        self.spill_guard.recordFwErrorRatio(max_err, meta.token_pos, self.cfg);
    }

    fn copySlot(self: *KvO1Cache, dst_slot: usize, src_slot: usize) void {
        const kd = self.tier0_k[dst_slot * self.slot_k_stride ..][0..self.slot_k_stride];
        const ks = self.tier0_k[src_slot * self.slot_k_stride ..][0..self.slot_k_stride];
        @memcpy(kd, ks);
        const vd = self.tier0_v[dst_slot * self.slot_v_stride ..][0..self.slot_v_stride];
        const vs = self.tier0_v[src_slot * self.slot_v_stride ..][0..self.slot_v_stride];
        @memcpy(vd, vs);
    }

    pub fn containsTokenPos(self: *const KvO1Cache, token_pos: u64) bool {
        for (self.tier0_meta) |m| {
            if (m.kind != @backingInt(SlotKind.empty) and m.token_pos == token_pos) return true;
        }
        return false;
    }

    pub fn pinnedCount(self: *const KvO1Cache) usize {
        var c: usize = 0;
        for (self.tier0_meta[self.pinnedBase()..]) |m| {
            if (m.kind == @backingInt(SlotKind.pinned)) c += 1;
        }
        return c;
    }

    pub fn fastWeightFrobNorm(self: *const KvO1Cache) f64 {
        var sum_sq: f64 = 0.0;
        for (self.state_s) |v| {
            const d: f64 = v;
            sum_sq += d * d;
        }
        return @sqrt(sum_sq);
    }

    /// Serializes full O(1) cache state keyed by `radix_tree.zig` prefix hash/length.
    pub fn serializeSnapshot(
        self: *const KvO1Cache,
        allocator: std.mem.Allocator,
        prefix_hash: u64,
        prefix_len: u64,
    ) ![]u8 {
        return writeSnapshotBytes(
            allocator,
            self.cfg,
            self.tier0_k,
            self.tier0_v,
            self.tier0_meta,
            self.state_s,
            self.norm_z,
            &self.spill_guard,
            self.h_ema,
            self.total_tokens_seen,
            self.sink_filled,
            self.recent_filled,
            self.recent_write_idx,
            self.prev_count,
            self.prev_tokens,
            prefix_hash,
            prefix_len,
        );
    }

    pub fn deserializeSnapshot(
        self: *KvO1Cache,
        bytes: []const u8,
        expected_prefix_hash: ?u64,
    ) !struct { prefix_hash: u64, prefix_len: u64 } {
        const res = try readSnapshotBytes(
            self.cfg,
            bytes,
            expected_prefix_hash,
            self.tier0_k,
            self.tier0_v,
            self.tier0_meta,
            self.state_s,
            self.norm_z,
            &self.spill_guard,
        );
        self.total_tokens_seen = res.total_tokens_seen;
        self.sink_filled = res.sink_filled;
        self.recent_filled = res.recent_filled;
        self.recent_write_idx = res.recent_write_idx;
        self.h_ema = res.h_ema;
        self.prev_count = res.prev_count;
        self.prev_tokens = res.prev_tokens;
        return .{ .prefix_hash = res.prefix_hash, .prefix_len = res.prefix_len };
    }
};

pub const SnapshotMeta = struct {
    prefix_hash: u64,
    prefix_len: u64,
    total_tokens_seen: u64,
    sink_filled: usize,
    recent_filled: usize,
    recent_write_idx: usize,
    h_ema: f32,
    prev_count: u8,
    prev_tokens: [2]u32,
};

fn writeSnapshotBytes(
    allocator: std.mem.Allocator,
    cfg: KvO1Config,
    tier0_k: ?[]const u8,
    tier0_v: ?[]const u8,
    tier0_meta: []const SlotMeta,
    state_s: []const f32,
    norm_z: []const f32,
    spill_guard: *const KvO1SpillGuard,
    h_ema: f32,
    total_tokens_seen: u64,
    sink_filled: usize,
    recent_filled: usize,
    recent_write_idx: usize,
    prev_count: u8,
    prev_tokens: [2]u32,
    prefix_hash: u64,
    prefix_len: u64,
) ![]u8 {
    const slots = cfg.tier0Slots();
    const k_len = slots * cfg.num_layers * cfg.num_kv_heads * cfg.kvHeadRecordBytesK();
    const v_len = slots * cfg.num_layers * cfg.num_kv_heads * cfg.kvHeadRecordBytesV();
    const meta_bytes = std.mem.sliceAsBytes(tier0_meta);
    const s_bytes = std.mem.sliceAsBytes(state_s);
    const z_bytes = std.mem.sliceAsBytes(norm_z);
    const guard_bytes: []const u8 = std.mem.asBytes(spill_guard);
    const payload_len = k_len + v_len + meta_bytes.len + s_bytes.len + z_bytes.len + guard_bytes.len;
    const total_len = @sizeOf(SnapshotHeader) + payload_len;

    const out = try allocator.alloc(u8, total_len);
    errdefer allocator.free(out);
    var off: usize = @sizeOf(SnapshotHeader);
    if (tier0_k) |tk| {
        std.debug.assert(tk.len == k_len);
        @memcpy(out[off .. off + k_len], tk);
    } else {
        @memset(out[off .. off + k_len], 0);
    }
    off += k_len;
    if (tier0_v) |tv| {
        std.debug.assert(tv.len == v_len);
        @memcpy(out[off .. off + v_len], tv);
    } else {
        @memset(out[off .. off + v_len], 0);
    }
    off += v_len;
    const tail_chunks = [_][]const u8{ meta_bytes, s_bytes, z_bytes, guard_bytes };
    for (tail_chunks) |chunk| {
        @memcpy(out[off .. off + chunk.len], chunk);
        off += chunk.len;
    }

    var hdr = SnapshotHeader{
        .magic = SNAPSHOT_MAGIC,
        .version = VERSION,
        .num_layers = @intCast(cfg.num_layers),
        .num_kv_heads = @intCast(cfg.num_kv_heads),
        .head_dim_k = @intCast(cfg.head_dim_k),
        .head_dim_v = @intCast(cfg.head_dim_v),
        .sink_tokens = @intCast(cfg.sink_tokens),
        .recent_window = @intCast(cfg.recent_window),
        .salience_cap = @intCast(cfg.salience_cap),
        .prefix_hash = prefix_hash,
        .prefix_len = prefix_len,
        .total_tokens_seen = total_tokens_seen,
        .sink_filled = sink_filled,
        .recent_filled = recent_filled,
        .recent_write_idx = recent_write_idx,
        .h_ema = h_ema,
        .prev_count = prev_count,
        .pad0 = @splat(0),
        .prev_tokens = prev_tokens,
        .config_fingerprint = cfg.fingerprint(),
        .payload_bytes = payload_len,
        .checksum = 0,
    };
    @memcpy(out[0..@sizeOf(SnapshotHeader)], std.mem.asBytes(&hdr));
    hdr.checksum = snapshotChecksum(out);
    @memcpy(out[0..@sizeOf(SnapshotHeader)], std.mem.asBytes(&hdr));
    return out;
}

fn readSnapshotBytes(
    cfg: KvO1Config,
    bytes: []const u8,
    expected_prefix_hash: ?u64,
    tier0_k: ?[]u8,
    tier0_v: ?[]u8,
    tier0_meta: []SlotMeta,
    state_s: []f32,
    norm_z: []f32,
    spill_guard: *KvO1SpillGuard,
) !SnapshotMeta {
    if (bytes.len < @sizeOf(SnapshotHeader)) return error.InvalidSnapshot;
    var hdr: SnapshotHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), bytes[0..@sizeOf(SnapshotHeader)]);
    if (hdr.magic != SNAPSHOT_MAGIC or hdr.version != VERSION) return error.InvalidSnapshot;
    if (hdr.num_layers != cfg.num_layers or
        hdr.num_kv_heads != cfg.num_kv_heads or
        hdr.head_dim_k != cfg.head_dim_k or
        hdr.head_dim_v != cfg.head_dim_v or
        hdr.sink_tokens != cfg.sink_tokens or
        hdr.recent_window != cfg.recent_window or
        hdr.salience_cap != cfg.salience_cap or
        hdr.config_fingerprint != cfg.fingerprint())
    {
        return error.SnapshotConfigMismatch;
    }
    if (expected_prefix_hash) |ph| {
        if (hdr.prefix_hash != ph) return error.SnapshotPrefixMismatch;
    }

    const slots = cfg.tier0Slots();
    const k_len = slots * cfg.num_layers * cfg.num_kv_heads * cfg.kvHeadRecordBytesK();
    const v_len = slots * cfg.num_layers * cfg.num_kv_heads * cfg.kvHeadRecordBytesV();
    const meta_bytes = std.mem.sliceAsBytes(tier0_meta);
    const s_bytes = std.mem.sliceAsBytes(state_s);
    const z_bytes = std.mem.sliceAsBytes(norm_z);
    const guard_bytes = std.mem.asBytes(spill_guard);
    const expected_payload = k_len + v_len + meta_bytes.len + s_bytes.len + z_bytes.len + guard_bytes.len;
    if (hdr.payload_bytes != expected_payload or bytes.len != @sizeOf(SnapshotHeader) + expected_payload) {
        return error.InvalidSnapshot;
    }
    if (snapshotChecksum(bytes) != hdr.checksum) return error.SnapshotCorrupted;

    // Validate all restored ring/pool indices and counters before mutating outputs.
    if (hdr.sink_filled > cfg.sink_tokens) return error.InvalidSnapshot;
    if (hdr.recent_filled > cfg.recent_window) return error.InvalidSnapshot;
    if (cfg.recent_window == 0) {
        if (hdr.recent_write_idx != 0) return error.InvalidSnapshot;
    } else {
        if (hdr.recent_write_idx >= cfg.recent_window) return error.InvalidSnapshot;
        if (hdr.recent_filled < cfg.recent_window and hdr.recent_write_idx != hdr.recent_filled) {
            return error.InvalidSnapshot;
        }
    }
    if (hdr.sink_filled < cfg.sink_tokens and (hdr.recent_filled != 0 or hdr.recent_write_idx != 0)) {
        return error.InvalidSnapshot;
    }
    if (hdr.prev_count > 2) return error.InvalidSnapshot;
    if (hdr.total_tokens_seen < hdr.sink_filled + hdr.recent_filled) return error.InvalidSnapshot;
    if (!std.math.isFinite(hdr.h_ema)) return error.InvalidSnapshot;

    const payload = bytes[@sizeOf(SnapshotHeader)..];
    const meta_off = k_len + v_len;
    const meta_payload = payload[meta_off .. meta_off + meta_bytes.len];
    for (0..tier0_meta.len) |i| {
        var m: SlotMeta = undefined;
        @memcpy(std.mem.asBytes(&m), meta_payload[i * @sizeOf(SlotMeta) ..][0..@sizeOf(SlotMeta)]);
        if (m.ngram_len > 3) return error.InvalidSnapshot;
    }
    var off: usize = 0;
    if (tier0_k) |tk| @memcpy(tk, payload[off .. off + k_len]);
    off += k_len;
    if (tier0_v) |tv| @memcpy(tv, payload[off .. off + v_len]);
    off += v_len;
    @memcpy(meta_bytes, payload[off .. off + meta_bytes.len]);
    off += meta_bytes.len;
    @memcpy(s_bytes, payload[off .. off + s_bytes.len]);
    off += s_bytes.len;
    @memcpy(z_bytes, payload[off .. off + z_bytes.len]);
    off += z_bytes.len;
    @memcpy(guard_bytes, payload[off .. off + guard_bytes.len]);

    return .{
        .prefix_hash = hdr.prefix_hash,
        .prefix_len = hdr.prefix_len,
        .total_tokens_seen = hdr.total_tokens_seen,
        .sink_filled = @intCast(hdr.sink_filled),
        .recent_filled = @intCast(hdr.recent_filled),
        .recent_write_idx = @intCast(hdr.recent_write_idx),
        .h_ema = hdr.h_ema,
        .prev_count = hdr.prev_count,
        .prev_tokens = hdr.prev_tokens,
    };
}

// ---------------------------------------------------------------------------
// Phase 2: Live Device Runtime, Radix Snapshot Store & QSA/KvPager Bridges
// ---------------------------------------------------------------------------

pub const KvO1Mode = enum(u2) {
    off = 0,
    shadow_observe = 1,
    active_fuse = 2,
};

pub const Tier0BlockSplit = struct {
    total_blocks: u32,
    sink_blocks: u32,
    pinned_blocks: u32,
    window_blocks: u32,
};

pub const KvO1EngineOptions = struct {
    mode: KvO1Mode = .off,
    sink_tokens: usize = 4,
    recent_window: usize = 64,
    salience_cap: usize = 64,
    salience_pin_threshold: f32 = 1.5,
    gamma: f32 = 0.999,
    eta: f32 = 0.5,
    trust_max_norm: f32 = 2.0,
    eps: f32 = 1e-6,
    w_surprisal: f32 = 1.0,
    w_fork: f32 = 0.5,
    w_ext: f32 = 1.0,
    ema_alpha: f32 = 0.05,
    gate_logit: f32 = 0.0,
    spill_err_ratio_threshold: f32 = 0.85,
    spill_eviction_pressure_threshold: f32 = 0.90,
    spill_bloom_saturation_threshold: f32 = 0.95,
    spill_min_consecutive_high_err: u32 = 8,
    spill_err_ema_warmup: u64 = 16,
    max_snapshot_entries: usize = 32,
    max_delta_chunk: u32 = 512,
    max_delta_tiles: u32 = 4,
    max_logit_rows: u32 = 16,
    fuse_during_prefill: bool = false,
    tier0_budget_tokens: u32 = 4096,
    tier0_reserve_blocks: u32 = 0,

    pub const MIN_TIER0_BUDGET_TOKENS: u32 = 256;
    pub const TIER0_STAGING_BLOCKS: u32 = 2;

    /// Builds `KvO1EngineOptions` from a Tier-0 token budget rounded to 16-token blocks
    /// (minimum 256 tokens), auto-splitting into `[sink | pinned (~25%) | recent_window]`.
    pub fn fromBudget(mode: KvO1Mode, budget_tokens: u32) KvO1EngineOptions {
        const clamped = @max(MIN_TIER0_BUDGET_TOKENS, budget_tokens);
        const total_blks: u32 = std.math.divCeil(u32, clamped, KV_BLOCK_SIZE) catch (MIN_TIER0_BUDGET_TOKENS / KV_BLOCK_SIZE);
        const sink_blks: u32 = @max(@as(u32, 1), @min(@as(u32, 4), total_blks / 4));
        const pinned_blks: u32 = @max(@as(u32, 1), total_blks / 4);
        const window_blks: u32 = total_blks - sink_blks - pinned_blks;
        return .{
            .mode = mode,
            .sink_tokens = @as(usize, sink_blks) * KV_BLOCK_SIZE,
            .salience_cap = @as(usize, pinned_blks) * KV_BLOCK_SIZE,
            .recent_window = @as(usize, window_blks) * KV_BLOCK_SIZE,
            .tier0_budget_tokens = total_blks * @as(u32, KV_BLOCK_SIZE),
        };
    }

    pub fn tier0Blocks(self: KvO1EngineOptions) u32 {
        const clamped = @max(MIN_TIER0_BUDGET_TOKENS, self.tier0_budget_tokens);
        return std.math.divCeil(u32, clamped, KV_BLOCK_SIZE) catch (MIN_TIER0_BUDGET_TOKENS / KV_BLOCK_SIZE);
    }

    pub fn tier0BlockSplit(self: KvO1EngineOptions) Tier0BlockSplit {
        const total_blks = self.tier0Blocks();
        const bs: usize = KV_BLOCK_SIZE;
        if (self.sink_tokens >= bs and
            (self.sink_tokens % bs) == 0 and
            (self.salience_cap % bs) == 0 and
            (self.recent_window % bs) == 0 and
            (self.sink_tokens + self.salience_cap + self.recent_window) == @as(usize, total_blks) * bs and
            self.recent_window >= bs)
        {
            return .{
                .total_blocks = total_blks,
                .sink_blocks = @intCast(self.sink_tokens / bs),
                .pinned_blocks = @intCast(self.salience_cap / bs),
                .window_blocks = @intCast(self.recent_window / bs),
            };
        }
        const sink_blks: u32 = @max(@as(u32, 1), @min(@as(u32, 4), total_blks / 4));
        const pinned_blks: u32 = @max(@as(u32, 1), total_blks / 4);
        const window_blks: u32 = total_blks - sink_blks - pinned_blks;
        return .{
            .total_blocks = total_blks,
            .sink_blocks = sink_blks,
            .pinned_blocks = pinned_blks,
            .window_blocks = window_blks,
        };
    }

    /// Total physical global blocks allocated per active sequence in true-O(1) `.active_fuse` mode:
    /// `tier0_blocks + chunk_headroom + staging_blocks (+ optional tier2_reserve)`.
    pub fn perSeqTier0Blocks(self: KvO1EngineOptions, max_chunk: u32) u32 {
        const chunk_headroom: u32 = if (max_chunk == 0)
            1
        else
            (std.math.divCeil(u32, max_chunk, KV_BLOCK_SIZE) catch 1);
        return self.tier0Blocks() + chunk_headroom + TIER0_STAGING_BLOCKS + self.tier0_reserve_blocks;
    }

    pub fn validate(self: KvO1EngineOptions) !void {
        if (self.mode == .off) return;
        if (self.max_delta_chunk == 0 or self.max_delta_tiles == 0 or self.max_logit_rows == 0) return error.InvalidConfig;
    }

    /// Returns a copy whose `max_delta_tiles` covers `max_tokens_per_step` with
    /// disjoint `err_ratio` telemetry slices per tile (zero overwrite).
    pub fn withMinDeltaTokens(self: KvO1EngineOptions, max_tokens_per_step: u32) KvO1EngineOptions {
        var out = self;
        if (self.mode == .off or self.max_delta_chunk == 0 or max_tokens_per_step == 0) return out;
        const need_tiles = std.math.divCeil(u32, max_tokens_per_step, self.max_delta_chunk) catch std.math.maxInt(u32);
        if (need_tiles > out.max_delta_tiles) out.max_delta_tiles = need_tiles;
        return out;
    }

    pub fn toConfig(
        self: KvO1EngineOptions,
        num_tracked_layers: usize,
        num_kv_heads: usize,
        head_dim_k: usize,
        head_dim_v: usize,
    ) !KvO1Config {
        try self.validate();
        const cfg = KvO1Config{
            .num_layers = num_tracked_layers,
            .num_kv_heads = num_kv_heads,
            .head_dim_k = head_dim_k,
            .head_dim_v = head_dim_v,
            .sink_tokens = self.sink_tokens,
            .recent_window = self.recent_window,
            .salience_cap = self.salience_cap,
            .salience_pin_threshold = self.salience_pin_threshold,
            .gamma = self.gamma,
            .eta = self.eta,
            .trust_max_norm = self.trust_max_norm,
            .eps = self.eps,
            .w_surprisal = self.w_surprisal,
            .w_fork = self.w_fork,
            .w_ext = self.w_ext,
            .ema_alpha = self.ema_alpha,
            .gate_logit = self.gate_logit,
            .spill_err_ratio_threshold = self.spill_err_ratio_threshold,
            .spill_eviction_pressure_threshold = self.spill_eviction_pressure_threshold,
            .spill_bloom_saturation_threshold = self.spill_bloom_saturation_threshold,
            .spill_min_consecutive_high_err = self.spill_min_consecutive_high_err,
            .spill_err_ema_warmup = self.spill_err_ema_warmup,
        };
        try cfg.validate();
        return cfg;
    }
};

pub const KvO1Kernels = struct {
    salience_score: hal.KernelDesc,
    fw_delta_update: hal.KernelDesc,
    fw_delta_update_kv_block: hal.KernelDesc,
    fw_query_fuse: hal.KernelDesc,

    pub fn fromModule(device: hal.DeviceHAL, mod: hal.ModuleHandle) !KvO1Kernels {
        return .{
            .salience_score = try device.getKernel(mod, "hix2_kvo1_salience_score_f32"),
            .fw_delta_update = try device.getKernel(mod, "hix2_kvo1_fw_delta_update_f16"),
            .fw_delta_update_kv_block = try device.getKernel(mod, "hix2_kvo1_fw_delta_update_kv_block"),
            .fw_query_fuse = try device.getKernel(mod, "hix2_kvo1_fw_query_fuse_f16"),
        };
    }

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
    ) !KvO1Kernels {
        const mod_name = if (device.gfxTarget(dev_idx) == hal.METAL_GFX_TARGET)
            "kv_o1_metal.metallib"
        else
            "kv_o1_kir.hsaco";
        const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, mod_name);
        return fromModule(device, mod);
    }
};

/// Per-sequence bounded O(1) Tier-0 block tracker maintaining chronological logical layout
/// `[sink_blocks | pinned_blocks | window_blocks]` (+ optional partial tail block).
/// Pinned blocks use a binary min-salience heap (tie-broken by oldest `first_token_pos`) so
/// high-salience needles survive across 262K+ streams while zero blocks are evicted while
/// `completedBlocks() <= budget_blocks` (`z == 0` => exact passthrough).
pub const KvO1Tier0Tracker = struct {
    pub const BlockEntry = struct {
        first_token_pos: u64 = 0,
        max_salience: f32 = 0.0,
        heap_pos: u32 = 0,
    };

    pub const EvictionPlan = struct {
        victim_lb: u32,
        victim_first_token_pos: u64,
        victim_max_salience: f32,
        displaced_pinned: bool,
        salient_evicted: bool,
        pinned_victim_idx: u32,
    };

    pub const PROMPT_SKETCH_LEN: usize = 1024;
    pub const MAX_PROMPT_NOVELTY_SALIENCE: f32 = 0.95;

    allocator: std.mem.Allocator,
    split: Tier0BlockSplit,
    sink_blocks: []BlockEntry,
    sink_len: u32 = 0,
    pinned_blocks: []BlockEntry,
    pinned_heap: []u32,
    pinned_len: u32 = 0,
    window_blocks: []BlockEntry,
    window_head: usize = 0,
    window_len: u32 = 0,
    tail_first_token_pos: u64 = 0,
    tail_max_salience: f32 = 0.0,
    tail_tokens: u32 = 0,
    tail_prompt_novelty_sum: f32 = 0.0,
    tail_prompt_novelty_count: u32 = 0,
    prompt_prev_tok: u32 = 0,
    prompt_has_prev_tok: bool = false,
    prompt_sketch: [PROMPT_SKETCH_LEN]u16 = @splat(0),
    evicted_blocks: u64 = 0,
    evicted_salient_blocks: u64 = 0,
    dropped_blocks: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, split: Tier0BlockSplit, max_extra_blocks: u32) !KvO1Tier0Tracker {
        if (split.total_blocks == 0 or split.sink_blocks + split.pinned_blocks + split.window_blocks != split.total_blocks) {
            return error.InvalidConfig;
        }
        const sink = try allocator.alloc(BlockEntry, split.sink_blocks);
        errdefer allocator.free(sink);
        const pinned = try allocator.alloc(BlockEntry, split.pinned_blocks);
        errdefer allocator.free(pinned);
        const heap = try allocator.alloc(u32, split.pinned_blocks);
        errdefer allocator.free(heap);
        const win_cap: usize = @as(usize, split.window_blocks) + @as(usize, @max(max_extra_blocks, 1));
        const window = try allocator.alloc(BlockEntry, win_cap);
        errdefer allocator.free(window);
        @memset(sink, .{});
        @memset(pinned, .{});
        @memset(heap, 0);
        @memset(window, .{});
        return .{
            .allocator = allocator,
            .split = split,
            .sink_blocks = sink,
            .pinned_blocks = pinned,
            .pinned_heap = heap,
            .window_blocks = window,
        };
    }

    pub fn deinit(self: *KvO1Tier0Tracker) void {
        self.allocator.free(self.window_blocks);
        self.allocator.free(self.pinned_heap);
        self.allocator.free(self.pinned_blocks);
        self.allocator.free(self.sink_blocks);
        self.* = undefined;
    }

    pub fn reset(self: *KvO1Tier0Tracker) void {
        self.sink_len = 0;
        self.pinned_len = 0;
        self.window_head = 0;
        self.window_len = 0;
        self.tail_first_token_pos = 0;
        self.tail_max_salience = 0.0;
        self.tail_tokens = 0;
        self.tail_prompt_novelty_sum = 0.0;
        self.tail_prompt_novelty_count = 0;
        self.prompt_prev_tok = 0;
        self.prompt_has_prev_tok = false;
        @memset(&self.prompt_sketch, 0);
        self.evicted_blocks = 0;
        self.evicted_salient_blocks = 0;
        self.dropped_blocks = 0;
    }

    pub fn completedBlocks(self: *const KvO1Tier0Tracker) u32 {
        return self.sink_len + self.pinned_len + self.window_len;
    }

    pub fn tailTokens(self: *const KvO1Tier0Tracker) u32 {
        return self.tail_tokens;
    }

    pub fn activeLogicalTokens(self: *const KvO1Tier0Tracker) u32 {
        return self.completedBlocks() * @as(u32, KV_BLOCK_SIZE) + self.tail_tokens;
    }

    pub fn shouldEvict(self: *const KvO1Tier0Tracker) bool {
        return self.completedBlocks() > self.split.total_blocks;
    }

    pub fn spillBlocksUsed(self: *const KvO1Tier0Tracker, reserve_blocks: u32) u32 {
        if (reserve_blocks == 0) return 0;
        return @min(self.completedBlocks() -| self.split.total_blocks, reserve_blocks);
    }

    pub fn spillBlocksRemaining(self: *const KvO1Tier0Tracker, reserve_blocks: u32) u32 {
        return (self.split.total_blocks +| reserve_blocks) -| self.completedBlocks();
    }

    pub fn shouldDropEscalated(self: *const KvO1Tier0Tracker, reserve_blocks: u32) bool {
        return self.completedBlocks() > (self.split.total_blocks +| reserve_blocks);
    }

    fn entryLess(a: BlockEntry, b: BlockEntry) bool {
        if (a.max_salience != b.max_salience) return a.max_salience < b.max_salience;
        return a.first_token_pos < b.first_token_pos;
    }

    fn heapSwap(self: *KvO1Tier0Tracker, hp_a: u32, hp_b: u32) void {
        const ia = self.pinned_heap[hp_a];
        const ib = self.pinned_heap[hp_b];
        self.pinned_heap[hp_a] = ib;
        self.pinned_heap[hp_b] = ia;
        self.pinned_blocks[ia].heap_pos = hp_b;
        self.pinned_blocks[ib].heap_pos = hp_a;
    }

    fn heapSiftUp(self: *KvO1Tier0Tracker, start: u32) void {
        var cur = start;
        while (cur > 0) {
            const parent = (cur - 1) / 2;
            if (entryLess(self.pinned_blocks[self.pinned_heap[cur]], self.pinned_blocks[self.pinned_heap[parent]])) {
                self.heapSwap(cur, parent);
                cur = parent;
            } else break;
        }
    }

    fn heapSiftDown(self: *KvO1Tier0Tracker, start: u32) void {
        var cur = start;
        while (true) {
            const left = cur * 2 + 1;
            if (left >= self.pinned_len) break;
            const right = left + 1;
            var best = left;
            if (right < self.pinned_len and
                entryLess(self.pinned_blocks[self.pinned_heap[right]], self.pinned_blocks[self.pinned_heap[left]]))
            {
                best = right;
            }
            if (entryLess(self.pinned_blocks[self.pinned_heap[best]], self.pinned_blocks[self.pinned_heap[cur]])) {
                self.heapSwap(cur, best);
                cur = best;
            } else break;
        }
    }

    fn windowAt(self: *const KvO1Tier0Tracker, idx: usize) BlockEntry {
        return self.window_blocks[(self.window_head + idx) % self.window_blocks.len];
    }

    fn pushWindow(self: *KvO1Tier0Tracker, entry: BlockEntry) void {
        std.debug.assert(self.window_len < self.window_blocks.len);
        const dst = (self.window_head + self.window_len) % self.window_blocks.len;
        self.window_blocks[dst] = entry;
        self.window_len += 1;
    }

    fn popWindowFront(self: *KvO1Tier0Tracker) BlockEntry {
        std.debug.assert(self.window_len > 0);
        const e = self.window_blocks[self.window_head];
        self.window_head = (self.window_head + 1) % self.window_blocks.len;
        self.window_len -= 1;
        return e;
    }

    fn pushPinned(self: *KvO1Tier0Tracker, entry_in: BlockEntry) void {
        std.debug.assert(self.pinned_len < self.split.pinned_blocks);
        const idx = self.pinned_len;
        var entry = entry_in;
        entry.heap_pos = idx;
        self.pinned_blocks[idx] = entry;
        self.pinned_heap[idx] = idx;
        self.pinned_len += 1;
        self.heapSiftUp(idx);
    }

    fn observeSketchKey(self: *KvO1Tier0Tracker, key: u64) f32 {
        const h1: usize = @intCast(BloomSummary128.splitmix64(key ^ 0x9E37_79B9_7F4A_7C15) & (PROMPT_SKETCH_LEN - 1));
        const h2: usize = @intCast(BloomSummary128.splitmix64(key ^ 0xBF58_476D_1CE4_E5B9) & (PROMPT_SKETCH_LEN - 1));
        const c1 = self.prompt_sketch[h1];
        const c2 = self.prompt_sketch[h2];
        const count = @min(c1, c2);
        if (c1 < std.math.maxInt(u16)) self.prompt_sketch[h1] = c1 + 1;
        if (c2 < std.math.maxInt(u16)) self.prompt_sketch[h2] = c2 + 1;
        return 1.0 / @as(f32, @floatFromInt(1 + @as(u32, count)));
    }

    /// O(1)-memory unigram+bigram Count-Min Sketch novelty score in `[0.0, 1.0]`
    /// so multi-chunk prefill blocks are ranked before Tier-0 eviction without extra
    /// full-vocab `lm_head` matmuls.
    pub fn observePromptNovelty(self: *KvO1Tier0Tracker, tok: u32) f32 {
        const uni_key: u64 = 0x517C_C1B7_2722_0A95 ^ @as(u64, tok);
        const uni_nov = self.observeSketchKey(uni_key);
        const bi_nov: f32 = if (self.prompt_has_prev_tok) blk_bi: {
            const bi_key: u64 = (@as(u64, self.prompt_prev_tok) << 32) | @as(u64, tok);
            break :blk_bi self.observeSketchKey(bi_key);
        } else uni_nov;
        self.prompt_prev_tok = tok;
        self.prompt_has_prev_tok = true;
        return 0.5 * (uni_nov + bi_nov);
    }

    /// Advances a token chunk while scoring prompt blocks via `observePromptNovelty`
    /// (capped at `MAX_PROMPT_NOVELTY_SALIENCE < default salience_pin_threshold = 1.5`
    /// so ordinary prose novelty never triggers false-positive escalation, while rare
    /// needle blocks stay pinned over repeated filler). Optional `last_logit_sal` applies
    /// to the final token of the chunk when logits were computed.
    pub fn advanceChunkWithPromptSalience(
        self: *KvO1Tier0Tracker,
        pos_start: u64,
        toks: []const u32,
        last_logit_sal: f32,
    ) void {
        for (toks, 0..) |tok, ti| {
            const nov = self.observePromptNovelty(tok);
            self.tail_prompt_novelty_sum += nov;
            self.tail_prompt_novelty_count += 1;
            const logit_sal: f32 = if (ti + 1 == toks.len) last_logit_sal else 0.0;
            var eff_sal: f32 = logit_sal;
            if (self.tail_tokens + 1 == KV_BLOCK_SIZE and self.tail_prompt_novelty_count > 0) {
                const mean_nov = self.tail_prompt_novelty_sum / @as(f32, @floatFromInt(self.tail_prompt_novelty_count));
                const prompt_sal = @min(MAX_PROMPT_NOVELTY_SALIENCE, mean_nov);
                eff_sal = @max(eff_sal, prompt_sal);
                self.tail_prompt_novelty_sum = 0.0;
                self.tail_prompt_novelty_count = 0;
            }
            self.advanceToken(pos_start + ti, eff_sal);
        }
    }

    pub fn advanceToken(self: *KvO1Tier0Tracker, actual_pos: u64, salience: f32) void {
        self.advanceTokenEx(actual_pos, salience, 0.0);
    }

    pub fn advanceTokenEx(self: *KvO1Tier0Tracker, actual_pos: u64, salience: f32, ext_boost: f32) void {
        const s_raw = (if (std.math.isFinite(salience)) @max(0.0, salience) else 0.0) +
            (if (std.math.isFinite(ext_boost)) @max(0.0, ext_boost) else 0.0);
        if (self.tail_tokens == 0) {
            self.tail_first_token_pos = actual_pos;
            self.tail_max_salience = s_raw;
        } else {
            self.tail_max_salience = @max(self.tail_max_salience, s_raw);
        }
        self.tail_tokens += 1;
        if (self.tail_tokens < KV_BLOCK_SIZE) return;

        const completed = BlockEntry{
            .first_token_pos = self.tail_first_token_pos,
            .max_salience = self.tail_max_salience,
        };
        self.tail_tokens = 0;
        self.tail_max_salience = 0.0;

        if (self.sink_len < self.split.sink_blocks) {
            self.sink_blocks[self.sink_len] = completed;
            self.sink_len += 1;
            return;
        }

        self.pushWindow(completed);
        while (self.pinned_len < self.split.pinned_blocks and self.window_len > self.split.window_blocks) {
            const aged = self.popWindowFront();
            self.pushPinned(aged);
        }
    }

    fn selectVictim(self: *const KvO1Tier0Tracker, pin_threshold: f32) ?EvictionPlan {
        if (self.window_len == 0) return null;
        const aged = self.windowAt(0);
        if (self.split.pinned_blocks > 0 and self.pinned_len == self.split.pinned_blocks) {
            const weakest_idx = self.pinned_heap[0];
            const weakest = self.pinned_blocks[weakest_idx];
            if (aged.max_salience > weakest.max_salience) {
                return .{
                    .victim_lb = self.split.sink_blocks + weakest_idx,
                    .victim_first_token_pos = weakest.first_token_pos,
                    .victim_max_salience = weakest.max_salience,
                    .displaced_pinned = true,
                    .salient_evicted = (weakest.max_salience >= pin_threshold),
                    .pinned_victim_idx = weakest_idx,
                };
            }
        }
        return .{
            .victim_lb = self.split.sink_blocks + self.pinned_len,
            .victim_first_token_pos = aged.first_token_pos,
            .victim_max_salience = aged.max_salience,
            .displaced_pinned = false,
            .salient_evicted = (aged.max_salience >= pin_threshold),
            .pinned_victim_idx = 0,
        };
    }

    fn applyVictimRemoval(self: *KvO1Tier0Tracker, plan: EvictionPlan) void {
        if (plan.displaced_pinned) {
            const aged = self.popWindowFront();
            const v_idx = plan.pinned_victim_idx;
            std.debug.assert(v_idx < self.pinned_len);
            const victim_hp = self.pinned_blocks[v_idx].heap_pos;
            if (v_idx + 1 < self.pinned_len) {
                std.mem.copyForwards(
                    BlockEntry,
                    self.pinned_blocks[v_idx .. self.pinned_len - 1],
                    self.pinned_blocks[v_idx + 1 .. self.pinned_len],
                );
            }
            const last_idx = self.pinned_len - 1;
            self.pinned_blocks[last_idx] = aged;
            for (0..self.pinned_len) |h| {
                if (self.pinned_heap[h] > v_idx) self.pinned_heap[h] -= 1;
            }
            self.pinned_heap[victim_hp] = last_idx;
            self.pinned_blocks[last_idx].heap_pos = victim_hp;
            self.heapSiftUp(victim_hp);
            self.heapSiftDown(victim_hp);
        } else {
            _ = self.popWindowFront();
        }
    }

    /// Selects the next victim block without mutating tracker state so GPU
    /// `fw_delta_update_kv_block` can execute and pass telemetry checks first.
    pub fn planEviction(self: *const KvO1Tier0Tracker, pin_threshold: f32) ?EvictionPlan {
        if (!self.shouldEvict()) return null;
        return self.selectVictim(pin_threshold);
    }

    /// Selects a victim block to drop for an escalated slot once `tier0_reserve_blocks` is
    /// exhausted (preserves sinks & high-salience pinned blocks; never fuses into frozen Tier 1).
    pub fn planDropForEscalated(self: *const KvO1Tier0Tracker, pin_threshold: f32) ?EvictionPlan {
        return self.selectVictim(pin_threshold);
    }

    /// Commits a previously planned eviction after GPU `fw_delta_update_kv_block` has completed
    /// and passed fail-closed error checks. Keeps `[sink | pinned | window]` strictly chronological.
    pub fn commitEviction(self: *KvO1Tier0Tracker, plan: EvictionPlan) void {
        self.applyVictimRemoval(plan);
        self.evicted_blocks += 1;
        if (plan.salient_evicted) self.evicted_salient_blocks += 1;
    }

    /// Commits a post-escalation bounded drop without Tier-1 fusion or salient-eviction accounting.
    pub fn commitDrop(self: *KvO1Tier0Tracker, plan: EvictionPlan) void {
        self.applyVictimRemoval(plan);
        self.dropped_blocks += 1;
    }

    pub fn containsTokenPos(self: *const KvO1Tier0Tracker, token_pos: u64) bool {
        const bs: u64 = KV_BLOCK_SIZE;
        for (self.sink_blocks[0..self.sink_len]) |b| {
            if (token_pos >= b.first_token_pos and token_pos < b.first_token_pos + bs) return true;
        }
        for (self.pinned_blocks[0..self.pinned_len]) |b| {
            if (token_pos >= b.first_token_pos and token_pos < b.first_token_pos + bs) return true;
        }
        for (0..self.window_len) |i| {
            const b = self.windowAt(i);
            if (token_pos >= b.first_token_pos and token_pos < b.first_token_pos + bs) return true;
        }
        if (self.tail_tokens > 0 and
            token_pos >= self.tail_first_token_pos and
            token_pos < self.tail_first_token_pos + self.tail_tokens)
        {
            return true;
        }
        return false;
    }

    pub fn verifyHeapInvariant(self: *const KvO1Tier0Tracker) bool {
        for (0..self.pinned_len) |hp| {
            const idx = self.pinned_heap[hp];
            if (idx >= self.pinned_len) return false;
            if (self.pinned_blocks[idx].heap_pos != hp) return false;
            if (hp > 0) {
                const parent = (hp - 1) / 2;
                if (entryLess(self.pinned_blocks[idx], self.pinned_blocks[self.pinned_heap[parent]])) return false;
            }
        }
        return true;
    }
};

pub const DEVICE_ALIGN: usize = 256;

pub const KvO1DeviceLayout = struct {
    state_s_off: usize,
    state_s_slot_bytes: usize,
    state_s_layer_bytes: usize,
    norm_z_off: usize,
    norm_z_slot_bytes: usize,
    norm_z_layer_bytes: usize,
    err_ratio_off: usize,
    err_ratio_tile_bytes: usize,
    err_ratio_layer_bytes: usize,
    h_ema_off: usize,
    out_sal_off: usize,
    out_surp_off: usize,
    out_marg_off: usize,
    out_top1_off: usize,
    rope_pos_off: usize,
    rope_pos_cap: usize,
    total_bytes: usize,
};

pub fn computeDeviceLayout(
    cfg: KvO1Config,
    max_seqs: usize,
    max_delta_chunk: u32,
    max_logit_rows: u32,
) KvO1DeviceLayout {
    return computeDeviceLayoutEx(cfg, max_seqs, max_delta_chunk, 1, max_logit_rows);
}

pub fn computeDeviceLayoutEx(
    cfg: KvO1Config,
    max_seqs: usize,
    max_delta_chunk: u32,
    max_delta_tiles: u32,
    max_logit_rows: u32,
) KvO1DeviceLayout {
    const dk_dv = cfg.head_dim_k * cfg.head_dim_v;
    const s_layer_bytes = cfg.num_kv_heads * dk_dv * @sizeOf(f32);
    const s_slot_bytes = std.mem.alignForward(usize, cfg.num_layers * s_layer_bytes, DEVICE_ALIGN);
    const z_layer_bytes = cfg.num_kv_heads * cfg.head_dim_k * @sizeOf(f32);
    const z_slot_bytes = std.mem.alignForward(usize, cfg.num_layers * z_layer_bytes, DEVICE_ALIGN);
    const err_tile_bytes = std.mem.alignForward(
        usize,
        @as(usize, @max(max_delta_chunk, 1)) * cfg.num_kv_heads * @sizeOf(f32),
        DEVICE_ALIGN,
    );
    const err_layer_bytes = @as(usize, @max(max_delta_tiles, 1)) * err_tile_bytes;
    const lr = @as(usize, @max(max_logit_rows, 1));
    const n_seqs = @max(max_seqs, 1);

    var off: usize = 0;
    const state_s_off = off;
    off += n_seqs * s_slot_bytes;
    off = std.mem.alignForward(usize, off, DEVICE_ALIGN);

    const norm_z_off = off;
    off += n_seqs * z_slot_bytes;
    off = std.mem.alignForward(usize, off, DEVICE_ALIGN);

    const err_ratio_off = off;
    off += cfg.num_layers * err_layer_bytes;
    off = std.mem.alignForward(usize, off, DEVICE_ALIGN);

    const h_ema_off = off;
    off += std.mem.alignForward(usize, n_seqs * @sizeOf(f32), DEVICE_ALIGN);

    const out_sal_off = off;
    off += std.mem.alignForward(usize, lr * @sizeOf(f32), DEVICE_ALIGN);

    const out_surp_off = off;
    off += std.mem.alignForward(usize, lr * @sizeOf(f32), DEVICE_ALIGN);

    const out_marg_off = off;
    off += std.mem.alignForward(usize, lr * @sizeOf(f32), DEVICE_ALIGN);

    const out_top1_off = off;
    off += std.mem.alignForward(usize, lr * @sizeOf(u32), DEVICE_ALIGN);

    const rope_cap: usize = @max(
        @as(usize, @max(max_delta_chunk, 1)) * @as(usize, @max(max_delta_tiles, 1)),
        lr,
    );
    const rope_pos_off = off;
    off += std.mem.alignForward(usize, rope_cap * @sizeOf(u32), DEVICE_ALIGN);

    return .{
        .state_s_off = state_s_off,
        .state_s_slot_bytes = s_slot_bytes,
        .state_s_layer_bytes = s_layer_bytes,
        .norm_z_off = norm_z_off,
        .norm_z_slot_bytes = z_slot_bytes,
        .norm_z_layer_bytes = z_layer_bytes,
        .err_ratio_off = err_ratio_off,
        .err_ratio_tile_bytes = err_tile_bytes,
        .err_ratio_layer_bytes = err_layer_bytes,
        .h_ema_off = h_ema_off,
        .out_sal_off = out_sal_off,
        .out_surp_off = out_surp_off,
        .out_marg_off = out_marg_off,
        .out_top1_off = out_top1_off,
        .rope_pos_off = rope_pos_off,
        .rope_pos_cap = rope_cap,
        .total_bytes = @max(off, DEVICE_ALIGN),
    };
}

/// Strictly O(1)-in-sequence-length VRAM estimate for live `KirKvO1` runtime.
pub fn estimateDeviceBytes(
    opts: KvO1EngineOptions,
    num_tracked_layers: usize,
    num_kv_heads: usize,
    head_dim_k: usize,
    head_dim_v: usize,
    max_seqs: usize,
) !u64 {
    if (opts.mode == .off or num_tracked_layers == 0) return 0;
    const cfg = try opts.toConfig(num_tracked_layers, num_kv_heads, head_dim_k, head_dim_v);
    return @intCast(computeDeviceLayoutEx(cfg, max_seqs, opts.max_delta_chunk, opts.max_delta_tiles, opts.max_logit_rows).total_bytes);
}

/// Domain-separated RadixTree cache salt ensuring `.off`, `.shadow_observe`,
/// `.active_fuse`, and distinct `KvO1Config` parameter sets never share prefix blocks.
pub fn mixCacheSalt(base_salt: u128, cfg: KvO1Config, mode: KvO1Mode) u128 {
    if (mode == .off) return base_salt;
    const fp = cfg.fingerprint();
    const tag: u64 = 0x4B56_4F31_5F50_4832 ^ @as(u64, @backingInt(mode)); // "KVO1_PH2"
    var lo: u64 = @truncate(base_salt);
    var hi: u64 = @truncate(base_salt >> 64);
    lo = BloomSummary128.splitmix64(lo ^ fp ^ tag);
    hi = BloomSummary128.splitmix64(hi ^ fp ^ (tag *% 0x9E37_79B9_7F4A_7C15));
    return (@as(u128, hi) << 64) | @as(u128, lo);
}

/// Block-aligned prefix hash keyed to `radix_tree.BLOCK_SIZE` (16 tokens) and salt.
pub fn computePrefixHash(tokens: []const u32, salt: u128) u64 {
    const aligned_len = (tokens.len / KV_BLOCK_SIZE) * KV_BLOCK_SIZE;
    var h: u64 = 0xCBF2_9CE4_8422_2325 ^ @as(u64, aligned_len);
    const lo: u64 = @truncate(salt);
    const hi: u64 = @truncate(salt >> 64);
    if (salt != 0) {
        h = fnv1a64U64(h, lo);
        h = fnv1a64U64(h, hi);
    }
    var i: usize = 0;
    while (i < aligned_len) : (i += 1) {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, tokens[i], .little);
        h = fnv1a64Update(h, &b);
    }
    return h;
}

pub const KvO1EscalationAction = enum(u8) {
    stay_o1 = 0,
    spill_to_pager = 1,
    evict_radix_and_spill = 2,
    reject_backpressure = 3,
};

pub fn resolveEscalationAction(
    status: EscalationStatus,
    pager_free_blocks: usize,
    evictable_blocks: usize,
    need_blocks: usize,
) KvO1EscalationAction {
    if (status.decision == .stay_o1) return .stay_o1;
    if (pager_free_blocks >= need_blocks) return .spill_to_pager;
    if (pager_free_blocks + evictable_blocks >= need_blocks) return .evict_radix_and_spill;
    return .reject_backpressure;
}

pub const KvO1QsaBudget = struct {
    kvo1_tier0_bytes: u64,
    kvo1_tier1_bytes: u64,
    kvo1_tier2_bytes: u64,
    qsa_ring_bytes: u64,
    qsa_host_bytes: u64,
    total_vram_bytes: u64,
    tier1_overhead_ratio: f32,
};

/// External salience boost adapter for `qsa_kvstream` working-set pressure.
/// Feeds `Hix2KvO1SalienceArgs.ext_boost_va` when `HIX2_KVO1_SAL_FLAG_EXT_BOOST` is set.
pub fn computeQsaExtBoost(
    selected_blocks: usize,
    resident_blocks: usize,
    overflow_latched: bool,
    boost_scale: f32,
) f32 {
    if (!(boost_scale > 0.0) or !std.math.isFinite(boost_scale)) return 0.0;
    if (overflow_latched) return boost_scale;
    if (resident_blocks == 0) return if (selected_blocks > 0) boost_scale else 0.0;
    const pressure = @as(f32, @floatFromInt(selected_blocks)) /
        @as(f32, @floatFromInt(resident_blocks));
    const clamped = std.math.clamp(pressure, 0.0, 1.0);
    return clamped * boost_scale;
}

/// Non-double-counting VRAM budget joining `KirKvO1` Tier 1 fast weights with `qsa_kvstream`.
pub fn planQsaBudget(
    cfg: KvO1Config,
    qsa_ring_bytes: u64,
    qsa_host_bytes: u64,
) KvO1QsaBudget {
    const b = cfg.budget();
    const total_vram = qsa_ring_bytes + @as(u64, b.tier1_fast_weight_bytes) + @as(u64, b.tier2_guard_bytes);
    const denom: f32 = if (total_vram > 0) @floatFromInt(total_vram) else 1.0;
    return .{
        .kvo1_tier0_bytes = b.tier0_int8_bytes,
        .kvo1_tier1_bytes = b.tier1_fast_weight_bytes,
        .kvo1_tier2_bytes = b.tier2_guard_bytes,
        .qsa_ring_bytes = qsa_ring_bytes,
        .qsa_host_bytes = qsa_host_bytes,
        .total_vram_bytes = total_vram,
        .tier1_overhead_ratio = @as(f32, @floatFromInt(b.tier1_fast_weight_bytes)) / denom,
    };
}

/// Bounded LRU snapshot store keyed by `(prefix_hash, salt)` using Phase 1's
/// checksum- and fingerprint-validated snapshot wire format.
pub const KvO1SnapshotStore = struct {
    const Key = struct {
        prefix_hash: u64,
        salt: u128,
    };
    const Entry = struct {
        key: Key,
        bytes: []u8,
        last_tick: u64,
    };

    allocator: std.mem.Allocator,
    max_entries: usize,
    entries: std.ArrayList(Entry) = .empty,
    tick: u64 = 1,
    hits: u64 = 0,
    misses: u64 = 0,
    stores: u64 = 0,
    evictions: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, max_entries: usize) KvO1SnapshotStore {
        return .{
            .allocator = allocator,
            .max_entries = max_entries,
        };
    }

    pub fn deinit(self: *KvO1SnapshotStore) void {
        for (self.entries.items) |ent| self.allocator.free(ent.bytes);
        self.entries.deinit(self.allocator);
    }

    pub fn clear(self: *KvO1SnapshotStore) void {
        for (self.entries.items) |ent| self.allocator.free(ent.bytes);
        self.entries.clearRetainingCapacity();
    }

    pub fn count(self: *const KvO1SnapshotStore) usize {
        return self.entries.items.len;
    }

    pub fn put(self: *KvO1SnapshotStore, prefix_hash: u64, salt: u128, bytes: []const u8) !void {
        if (self.max_entries == 0) return;
        const key = Key{ .prefix_hash = prefix_hash, .salt = salt };
        const t = self.tick;
        self.tick += 1;

        for (self.entries.items) |*ent| {
            if (ent.key.prefix_hash == key.prefix_hash and ent.key.salt == key.salt) {
                const dup = try self.allocator.dupe(u8, bytes);
                self.allocator.free(ent.bytes);
                ent.bytes = dup;
                ent.last_tick = t;
                self.stores += 1;
                return;
            }
        }

        if (self.entries.items.len >= self.max_entries) {
            var oldest_idx: usize = 0;
            var oldest_tick: u64 = self.entries.items[0].last_tick;
            for (self.entries.items[1..], 1..) |ent, idx| {
                if (ent.last_tick < oldest_tick) {
                    oldest_tick = ent.last_tick;
                    oldest_idx = idx;
                }
            }
            const removed = self.entries.swapRemove(oldest_idx);
            self.allocator.free(removed.bytes);
            self.evictions += 1;
        }

        const dup = try self.allocator.dupe(u8, bytes);
        errdefer self.allocator.free(dup);
        try self.entries.append(self.allocator, .{
            .key = key,
            .bytes = dup,
            .last_tick = t,
        });
        self.stores += 1;
    }

    pub fn get(self: *KvO1SnapshotStore, prefix_hash: u64, salt: u128) ?[]const u8 {
        for (self.entries.items) |*ent| {
            if (ent.key.prefix_hash == prefix_hash and ent.key.salt == salt) {
                ent.last_tick = self.tick;
                self.tick += 1;
                self.hits += 1;
                return ent.bytes;
            }
        }
        self.misses += 1;
        return null;
    }

    pub const PrefixMatch = struct {
        prefix_hash: u64,
        prefix_len: usize,
        bytes: []const u8,
    };

    /// Probes block-aligned prefix lengths from `max_len` down to `KV_BLOCK_SIZE`,
    /// recording at most one hit or miss against store counters.
    pub fn findLongestAligned(
        self: *KvO1SnapshotStore,
        tokens: []const u32,
        max_len: usize,
        salt: u128,
    ) ?PrefixMatch {
        if (self.entries.items.len == 0) {
            if (max_len >= KV_BLOCK_SIZE) self.misses += 1;
            return null;
        }
        const capped = @min(tokens.len, max_len);
        var len = (capped / KV_BLOCK_SIZE) * KV_BLOCK_SIZE;
        while (len >= KV_BLOCK_SIZE) : (len -= KV_BLOCK_SIZE) {
            const ph = computePrefixHash(tokens[0..len], salt);
            for (self.entries.items) |*ent| {
                if (ent.key.prefix_hash == ph and ent.key.salt == salt) {
                    ent.last_tick = self.tick;
                    self.tick += 1;
                    self.hits += 1;
                    return .{
                        .prefix_hash = ph,
                        .prefix_len = len,
                        .bytes = ent.bytes,
                    };
                }
            }
        }
        self.misses += 1;
        return null;
    }
};

pub const KvO1RuntimeStats = struct {
    mode: KvO1Mode,
    tracked_layers: usize,
    max_seqs: usize,
    active_o1_slots: usize,
    escalated_slots: usize,
    allocated_vram_bytes: usize,
    total_query_fuses: u64,
    total_delta_updates: u64,
    total_salience_scores: u64,
    total_tokens_observed: u64,
    total_escalations: u64,
    last_max_err_ratio: f32,
    last_salience: f32,
    tier0_evicted_blocks: u64 = 0,
    tier0_active_tokens: u32 = 0,
    tier0_spill_blocks_used: u64 = 0,
    tier0_dropped_blocks: u64 = 0,
    arbiter_bound: bool = false,
};

/// Live GPU/CPU runtime for `KirKvO1` Phase 2/3 reusing audited
/// `kv_o1_kir.hsaco` (RDNA1/2/3 Wave32) and `kv_o1_metal.metallib` (Metal 4/3.2).
/// Strictly O(1) VRAM across `4K -> 262K+` and 100% AQL-graph capturable (zero
/// host syncs inside submit helpers; telemetry readback occurs post-waitSignal).
pub const KvO1Runtime = struct {
    const SlotState = struct {
        guard: KvO1SpillGuard = .{},
        ring_meta: []SlotMeta,
        tier0: ?KvO1Tier0Tracker = null,
        escalated: bool = false,
        tokens_seen: u64 = 0,
        sink_filled: usize = 0,
        recent_filled: usize = 0,
        recent_write_idx: usize = 0,
        prev_tokens: [2]u32 = .{ 0, 0 },
        prev_count: u8 = 0,
        h_ema_host: f32 = 0.0,
        last_salience: f32 = 0.0,
        last_surprisal: f32 = 0.0,
        last_margin: f32 = 0.0,
        last_top1_id: u32 = 0,
        last_err_ratio: f32 = 0.0,
    };

    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    kernels: KvO1Kernels,
    opts: KvO1EngineOptions,
    cfg: KvO1Config,
    max_seqs: usize,
    layout: KvO1DeviceLayout,
    dev_buf: hal.GpuBuf,
    tracked_layer_map: []i32,
    slots: []SlotState,
    host_err_scratch: []f32,
    host_zero_chunk: []u8,

    total_query_fuses: u64 = 0,
    total_delta_updates: u64 = 0,
    total_salience_scores: u64 = 0,
    total_tokens_observed: u64 = 0,
    total_escalations: u64 = 0,
    last_max_err_ratio: f32 = 0.0,
    last_salience: f32 = 0.0,
    arbiter: ?*vram_arbiter.VramBudgetArbiter = null,
    staging_ring: ?*vram_arbiter.SharedStagingRing = null,
    sdma_arbiter: ?*vram_arbiter.SdmaPriorityArbiter = null,
    arbiter_kv_tier0_bytes: u64 = 0,
    arbiter_kv_landmark_bytes: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        total_model_layers: usize,
        tracked_layers: []const usize,
        num_kv_heads: usize,
        head_dim_k: usize,
        head_dim_v: usize,
        max_seqs: usize,
        opts: KvO1EngineOptions,
    ) !KvO1Runtime {
        const kernels = try KvO1Kernels.load(allocator, io, device, dev_idx, hsaco_dir);
        return initFromKernels(
            allocator,
            device,
            dev_idx,
            kernels,
            mem_kind,
            total_model_layers,
            tracked_layers,
            num_kv_heads,
            head_dim_k,
            head_dim_v,
            max_seqs,
            opts,
        );
    }

    pub fn initFromKernels(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kernels: KvO1Kernels,
        mem_kind: hal.MemKind,
        total_model_layers: usize,
        tracked_layers: []const usize,
        num_kv_heads: usize,
        head_dim_k: usize,
        head_dim_v: usize,
        max_seqs: usize,
        opts: KvO1EngineOptions,
    ) !KvO1Runtime {
        if (opts.mode == .off or tracked_layers.len == 0 or max_seqs == 0) return error.InvalidConfig;
        const cfg = try opts.toConfig(tracked_layers.len, num_kv_heads, head_dim_k, head_dim_v);
        const layout = computeDeviceLayoutEx(cfg, max_seqs, opts.max_delta_chunk, opts.max_delta_tiles, opts.max_logit_rows);

        const dev_buf = try device.allocMem(dev_idx, layout.total_bytes, mem_kind);
        errdefer device.freeMem(dev_buf);

        const tracked_layer_map = try allocator.alloc(i32, total_model_layers);
        errdefer allocator.free(tracked_layer_map);
        @memset(tracked_layer_map, -1);
        for (tracked_layers, 0..) |li, ti| {
            if (li >= total_model_layers) return error.InvalidConfig;
            if (tracked_layer_map[li] != -1) return error.InvalidConfig;
            tracked_layer_map[li] = @intCast(ti);
        }

        const slots = try allocator.alloc(SlotState, max_seqs);
        errdefer allocator.free(slots);
        const meta_len = cfg.tier0Slots();
        const tier0_split = opts.tier0BlockSplit();
        const max_extra_blks: u32 = (std.math.divCeil(u32, @as(u32, @intCast(opts.max_delta_chunk * opts.max_delta_tiles)), KV_BLOCK_SIZE) catch 1) +
            KvO1EngineOptions.TIER0_STAGING_BLOCKS + opts.tier0_reserve_blocks;
        var inited_slots: usize = 0;
        errdefer {
            for (0..inited_slots) |si| {
                if (slots[si].tier0) |*t0| t0.deinit();
                allocator.free(slots[si].ring_meta);
            }
        }
        for (slots) |*sl| {
            const meta = try allocator.alloc(SlotMeta, meta_len);
            errdefer allocator.free(meta);
            @memset(meta, SlotMeta{});
            const t0: ?KvO1Tier0Tracker = if (opts.mode == .active_fuse)
                try KvO1Tier0Tracker.init(allocator, tier0_split, max_extra_blks)
            else
                null;
            sl.* = .{ .ring_meta = meta, .tier0 = t0 };
            inited_slots += 1;
        }

        const err_len = @as(usize, opts.max_delta_chunk) * cfg.num_kv_heads;
        const host_err_scratch = try allocator.alloc(f32, err_len);
        errdefer allocator.free(host_err_scratch);
        @memset(host_err_scratch, 0.0);

        const host_zero_chunk = try allocator.alloc(u8, 64 * 1024);
        errdefer allocator.free(host_zero_chunk);
        @memset(host_zero_chunk, 0);

        var rt = KvO1Runtime{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_idx,
            .kernels = kernels,
            .opts = opts,
            .cfg = cfg,
            .max_seqs = max_seqs,
            .layout = layout,
            .dev_buf = dev_buf,
            .tracked_layer_map = tracked_layer_map,
            .slots = slots,
            .host_err_scratch = host_err_scratch,
            .host_zero_chunk = host_zero_chunk,
        };
        try rt.zeroDeviceRange(0, layout.total_bytes);
        return rt;
    }

    pub fn deinit(self: *KvO1Runtime) void {
        self.releaseArbiter();
        self.allocator.free(self.host_zero_chunk);
        self.allocator.free(self.host_err_scratch);
        for (self.slots) |*sl| {
            if (sl.tier0) |*t0| t0.deinit();
            self.allocator.free(sl.ring_meta);
        }
        self.allocator.free(self.slots);
        self.allocator.free(self.tracked_layer_map);
        self.device.freeMem(self.dev_buf);
    }

    /// Registers this runtime's Tier-0 KV + optional Tier-1 landmark VRAM bytes with a
    /// shared `VramBudgetArbiter`, failing closed (with full rollback) on watermark violation.
    pub fn bindArbiter(
        self: *KvO1Runtime,
        arbiter: *vram_arbiter.VramBudgetArbiter,
        staging_ring: ?*vram_arbiter.SharedStagingRing,
        sdma_arbiter: ?*vram_arbiter.SdmaPriorityArbiter,
        landmark_bytes: u64,
    ) !void {
        if (self.arbiter != null) self.releaseArbiter();
        const tier0_bytes: u64 = @intCast(self.layout.total_bytes);
        try arbiter.grant(.kv_tier0, tier0_bytes);
        errdefer arbiter.release(.kv_tier0, tier0_bytes);
        if (landmark_bytes > 0) {
            try arbiter.grant(.kv_landmark, landmark_bytes);
        }
        self.arbiter = arbiter;
        self.staging_ring = staging_ring;
        self.sdma_arbiter = sdma_arbiter;
        self.arbiter_kv_tier0_bytes = tier0_bytes;
        self.arbiter_kv_landmark_bytes = landmark_bytes;
    }

    pub fn releaseArbiter(self: *KvO1Runtime) void {
        if (self.arbiter) |arb| {
            if (self.arbiter_kv_tier0_bytes > 0) arb.release(.kv_tier0, self.arbiter_kv_tier0_bytes);
            if (self.arbiter_kv_landmark_bytes > 0) arb.release(.kv_landmark, self.arbiter_kv_landmark_bytes);
        }
        self.arbiter = null;
        self.staging_ring = null;
        self.sdma_arbiter = null;
        self.arbiter_kv_tier0_bytes = 0;
        self.arbiter_kv_landmark_bytes = 0;
    }

    /// Reserves pinned staging capacity on `hal.SdmaLane.bulk` for cold KV demand fetch.
    pub fn acquireKvFetchStaging(self: *KvO1Runtime, bytes: u64) bool {
        if (self.staging_ring) |ring| {
            if (!ring.tryAcquire(.bulk, bytes)) return false;
        }
        if (self.sdma_arbiter) |sdma| sdma.enqueue(.bulk);
        return true;
    }

    pub fn releaseKvFetchStaging(self: *KvO1Runtime, bytes: u64) !void {
        if (self.staging_ring) |ring| {
            try ring.releaseChecked(.bulk, bytes);
        }
    }

    fn zeroDeviceRange(self: *KvO1Runtime, off: usize, len: usize) !void {
        if (len == 0) return;
        var pos: usize = 0;
        while (pos < len) {
            const n = @min(self.host_zero_chunk.len, len - pos);
            try self.device.copyH2D(self.dev_buf, off + pos, self.host_zero_chunk[0..n]);
            pos += n;
        }
    }

    pub fn trackedIndexForLayer(self: *const KvO1Runtime, layer_idx: usize) ?usize {
        if (layer_idx >= self.tracked_layer_map.len) return null;
        const ti = self.tracked_layer_map[layer_idx];
        return if (ti >= 0) @intCast(ti) else null;
    }

    pub fn isSlotActive(self: *const KvO1Runtime, seq_idx: usize) bool {
        if (self.opts.mode == .off or seq_idx >= self.max_seqs) return false;
        return !self.slots[seq_idx].escalated;
    }

    pub fn effectiveModeForSlot(self: *const KvO1Runtime, seq_idx: usize) KvO1Mode {
        return if (self.isSlotActive(seq_idx)) self.opts.mode else .off;
    }

    pub fn stateSVa(self: *const KvO1Runtime, seq_idx: usize, tracked_idx: usize) u64 {
        return self.dev_buf.va + self.layout.state_s_off +
            seq_idx * self.layout.state_s_slot_bytes +
            tracked_idx * self.layout.state_s_layer_bytes;
    }

    pub fn normZVa(self: *const KvO1Runtime, seq_idx: usize, tracked_idx: usize) u64 {
        return self.dev_buf.va + self.layout.norm_z_off +
            seq_idx * self.layout.norm_z_slot_bytes +
            tracked_idx * self.layout.norm_z_layer_bytes;
    }

    pub fn maxDeltaTokensPerStep(self: *const KvO1Runtime) u64 {
        return @as(u64, self.opts.max_delta_chunk) * @as(u64, self.opts.max_delta_tiles);
    }

    pub fn errRatioTileVa(self: *const KvO1Runtime, tracked_idx: usize, tile_idx: u32) u64 {
        return self.dev_buf.va + self.layout.err_ratio_off +
            tracked_idx * self.layout.err_ratio_layer_bytes +
            @as(usize, tile_idx) * self.layout.err_ratio_tile_bytes;
    }

    pub fn errRatioVa(self: *const KvO1Runtime, tracked_idx: usize) u64 {
        return self.errRatioTileVa(tracked_idx, 0);
    }

    pub fn hEmaVa(self: *const KvO1Runtime, seq_idx: usize) u64 {
        return self.dev_buf.va + self.layout.h_ema_off + seq_idx * @sizeOf(f32);
    }

    pub fn outSalienceVa(self: *const KvO1Runtime) u64 {
        return self.dev_buf.va + self.layout.out_sal_off;
    }

    pub fn outSurprisalVa(self: *const KvO1Runtime) u64 {
        return self.dev_buf.va + self.layout.out_surp_off;
    }

    pub fn outMarginVa(self: *const KvO1Runtime) u64 {
        return self.dev_buf.va + self.layout.out_marg_off;
    }

    pub fn outTop1IdVa(self: *const KvO1Runtime) u64 {
        return self.dev_buf.va + self.layout.out_top1_off;
    }

    pub fn ropePosVa(self: *const KvO1Runtime) u64 {
        return self.dev_buf.va + self.layout.rope_pos_off;
    }

    pub fn uploadRopePos(self: *KvO1Runtime, pos_start: u32, m_tokens: u32) !void {
        if (m_tokens == 0) return;
        if (m_tokens > self.layout.rope_pos_cap) return error.InvalidConfig;
        var stack_buf: [64]u32 = undefined;
        const heap_buf: ?[]u32 = if (m_tokens > stack_buf.len) try self.allocator.alloc(u32, m_tokens) else null;
        defer if (heap_buf) |hb| self.allocator.free(hb);
        const dst = if (heap_buf) |hb| hb else stack_buf[0..m_tokens];
        for (dst, 0..) |*p, t| p.* = pos_start + @as(u32, @intCast(t));
        try self.device.copyH2D(self.dev_buf, self.layout.rope_pos_off, std.mem.sliceAsBytes(dst));
    }

    pub fn activeLogicalTokens(self: *const KvO1Runtime, seq_idx: usize) u32 {
        if (seq_idx >= self.max_seqs) return 0;
        const t0 = if (self.slots[seq_idx].tier0) |*tr| tr else return 0;
        return t0.activeLogicalTokens();
    }

    /// Resets both device fast-weight state and host spill guard for `seq_idx`.
    pub fn resetSlot(self: *KvO1Runtime, seq_idx: usize) !void {
        if (seq_idx >= self.max_seqs) return error.InvalidSlot;
        const sl = &self.slots[seq_idx];
        @memset(sl.ring_meta, SlotMeta{});
        if (sl.tier0) |*t0| t0.reset();
        sl.guard.reset();
        sl.escalated = false;
        sl.tokens_seen = 0;
        sl.sink_filled = 0;
        sl.recent_filled = 0;
        sl.recent_write_idx = 0;
        sl.prev_tokens = .{ 0, 0 };
        sl.prev_count = 0;
        sl.h_ema_host = 0.0;
        sl.last_salience = 0.0;
        sl.last_surprisal = 0.0;
        sl.last_margin = 0.0;
        sl.last_top1_id = 0;
        sl.last_err_ratio = 0.0;

        try self.zeroDeviceRange(
            self.layout.state_s_off + seq_idx * self.layout.state_s_slot_bytes,
            self.layout.state_s_slot_bytes,
        );
        try self.zeroDeviceRange(
            self.layout.norm_z_off + seq_idx * self.layout.norm_z_slot_bytes,
            self.layout.norm_z_slot_bytes,
        );
        const zero_ema: [1]f32 = .{0.0};
        try self.device.copyH2D(
            self.dev_buf,
            self.layout.h_ema_off + seq_idx * @sizeOf(f32),
            std.mem.sliceAsBytes(&zero_ema),
        );
    }

    pub fn escalateSlot(self: *KvO1Runtime, seq_idx: usize, token_pos: u64) void {
        if (seq_idx >= self.max_seqs) return;
        const sl = &self.slots[seq_idx];
        if (!sl.escalated) {
            sl.escalated = true;
            sl.guard.markEscalated(token_pos);
            self.total_escalations += 1;
        }
    }

    /// Launches `hix2_kvo1_fw_query_fuse_f16` strictly before `submitDeltaUpdateLayer`.
    /// Safe for in-place aliasing (`exact_out_va == fused_out_va`) and AQL graph capture.
    pub fn submitQueryFuseRows(
        self: *KvO1Runtime,
        q: hal.QueueHandle,
        seq_idx: usize,
        tracked_idx: usize,
        q_va: u64,
        exact_out_va: u64,
        fused_out_va: u64,
        m_tokens: u32,
        n_q_heads: u32,
        opts: hal.DispatchOpts,
    ) !void {
        if (self.effectiveModeForSlot(seq_idx) != .active_fuse) return;
        if (tracked_idx >= self.cfg.num_layers or m_tokens == 0 or n_q_heads == 0) return;
        if ((n_q_heads % self.cfg.num_kv_heads) != 0) return error.InvalidConfig;

        const q_row_bytes: u64 = @as(u64, n_q_heads) * self.cfg.head_dim_k * @sizeOf(u16);
        const o_row_bytes: u64 = @as(u64, n_q_heads) * self.cfg.head_dim_v * @sizeOf(u16);
        const s_va = self.stateSVa(seq_idx, tracked_idx);
        const z_va = self.normZVa(seq_idx, tracked_idx);

        for (0..m_tokens) |r| {
            const args = FwQueryFuseArgs{
                .q_va = q_va + @as(u64, r) * q_row_bytes,
                .state_s_va = s_va,
                .norm_z_va = z_va,
                .exact_out_va = exact_out_va + @as(u64, r) * o_row_bytes,
                .fused_out_va = fused_out_va + @as(u64, r) * o_row_bytes,
                .gate_va = 0,
                .n_q_heads = n_q_heads,
                .n_kv_heads = @intCast(self.cfg.num_kv_heads),
                .d_k = @intCast(self.cfg.head_dim_k),
                .d_v = @intCast(self.cfg.head_dim_v),
                .gate_logit = self.cfg.gate_logit,
                .eps = self.cfg.eps,
            };
            const row_opts: hal.DispatchOpts = if (r == 0) opts else .{ .barrier = false };
            try self.device.submitKernelEx(
                q,
                self.kernels.fw_query_fuse,
                .{ n_q_heads, 1, 1 },
                .{ 128, 1, 1 },
                0,
                std.mem.asBytes(&args),
                null,
                row_opts,
            );
            self.total_query_fuses += 1;
        }
    }

    /// Launches `hix2_kvo1_fw_delta_update_f16` on newly finalized K/V tokens.
    /// Tiles `n_tokens` by `opts.max_delta_chunk` into disjoint `err_ratio` slices
    /// so every tile's residual is preserved for `syncStepTelemetry` (fails closed
    /// if `n_tokens > max_delta_chunk * max_delta_tiles`).
    pub fn submitDeltaUpdateLayer(
        self: *KvO1Runtime,
        q: hal.QueueHandle,
        seq_idx: usize,
        tracked_idx: usize,
        k_va: u64,
        v_va: u64,
        n_tokens: u32,
        opts: hal.DispatchOpts,
    ) !void {
        if (!self.isSlotActive(seq_idx) or tracked_idx >= self.cfg.num_layers or n_tokens == 0) return;
        if (@as(u64, n_tokens) > self.maxDeltaTokensPerStep()) return error.DeltaTokensExceedTelemetryCap;

        const k_tok_bytes: u64 = @as(u64, self.cfg.num_kv_heads) * self.cfg.head_dim_k * @sizeOf(u16);
        const v_tok_bytes: u64 = @as(u64, self.cfg.num_kv_heads) * self.cfg.head_dim_v * @sizeOf(u16);
        const s_va = self.stateSVa(seq_idx, tracked_idx);
        const z_va = self.normZVa(seq_idx, tracked_idx);
        const tile_cap = self.opts.max_delta_chunk;

        var start: u32 = 0;
        var tile_idx: u32 = 0;
        while (start < n_tokens) : (tile_idx += 1) {
            const tile = @min(tile_cap, n_tokens - start);
            const args = FwDeltaArgs{
                .k_va = k_va + @as(u64, start) * k_tok_bytes,
                .v_va = v_va + @as(u64, start) * v_tok_bytes,
                .state_s_va = s_va,
                .norm_z_va = z_va,
                .err_ratio_va = self.errRatioTileVa(tracked_idx, tile_idx),
                .n_tokens = tile,
                .n_kv_heads = @intCast(self.cfg.num_kv_heads),
                .d_k = @intCast(self.cfg.head_dim_k),
                .d_v = @intCast(self.cfg.head_dim_v),
                .gamma = self.cfg.gamma,
                .eta = self.cfg.eta,
                .trust_max_norm = self.cfg.trust_max_norm,
                .eps = self.cfg.eps,
            };
            try self.device.submitKernelEx(
                q,
                self.kernels.fw_delta_update,
                .{ @intCast(self.cfg.num_kv_heads), 1, 1 },
                .{ 128, 1, 1 },
                0,
                std.mem.asBytes(&args),
                null,
                if (start == 0) opts else .{ .barrier = true },
            );
            self.total_delta_updates += 1;
            start += tile;
        }
    }

    /// Interleaves per-row query fusion with its 1-token delta-rule update so
    /// multi-row prefill fusion (`fuse_during_prefill = true`) advances Tier 1
    /// state identically to token-by-token decoding, writing each row's residual
    /// into its exact disjoint `(tile_idx, row_in_tile)` telemetry slot.
    pub fn submitFusedDeltaRows(
        self: *KvO1Runtime,
        q: hal.QueueHandle,
        seq_idx: usize,
        tracked_idx: usize,
        q_va: u64,
        k_va: u64,
        v_va: u64,
        exact_out_va: u64,
        fused_out_va: u64,
        m_tokens: u32,
        n_q_heads: u32,
        opts: hal.DispatchOpts,
    ) !void {
        if (self.effectiveModeForSlot(seq_idx) != .active_fuse) return;
        if (tracked_idx >= self.cfg.num_layers or m_tokens == 0 or n_q_heads == 0) return;
        if ((n_q_heads % self.cfg.num_kv_heads) != 0) return error.InvalidConfig;
        if (@as(u64, m_tokens) > self.maxDeltaTokensPerStep()) return error.DeltaTokensExceedTelemetryCap;

        const q_row_bytes: u64 = @as(u64, n_q_heads) * self.cfg.head_dim_k * @sizeOf(u16);
        const o_row_bytes: u64 = @as(u64, n_q_heads) * self.cfg.head_dim_v * @sizeOf(u16);
        const k_tok_bytes: u64 = @as(u64, self.cfg.num_kv_heads) * self.cfg.head_dim_k * @sizeOf(u16);
        const v_tok_bytes: u64 = @as(u64, self.cfg.num_kv_heads) * self.cfg.head_dim_v * @sizeOf(u16);
        const err_row_bytes: u64 = @as(u64, self.cfg.num_kv_heads) * @sizeOf(f32);
        const tile_cap: u32 = self.opts.max_delta_chunk;
        const s_va = self.stateSVa(seq_idx, tracked_idx);
        const z_va = self.normZVa(seq_idx, tracked_idx);

        var r: u32 = 0;
        while (r < m_tokens) : (r += 1) {
            const q_args = FwQueryFuseArgs{
                .q_va = q_va + @as(u64, r) * q_row_bytes,
                .state_s_va = s_va,
                .norm_z_va = z_va,
                .exact_out_va = exact_out_va + @as(u64, r) * o_row_bytes,
                .fused_out_va = fused_out_va + @as(u64, r) * o_row_bytes,
                .gate_va = 0,
                .n_q_heads = n_q_heads,
                .n_kv_heads = @intCast(self.cfg.num_kv_heads),
                .d_k = @intCast(self.cfg.head_dim_k),
                .d_v = @intCast(self.cfg.head_dim_v),
                .gate_logit = self.cfg.gate_logit,
                .eps = self.cfg.eps,
            };
            try self.device.submitKernelEx(
                q,
                self.kernels.fw_query_fuse,
                .{ n_q_heads, 1, 1 },
                .{ 128, 1, 1 },
                0,
                std.mem.asBytes(&q_args),
                null,
                if (r == 0) opts else .{ .barrier = true },
            );
            self.total_query_fuses += 1;

            const tile_idx: u32 = r / tile_cap;
            const row_in_tile: u64 = r % tile_cap;
            const d_args = FwDeltaArgs{
                .k_va = k_va + @as(u64, r) * k_tok_bytes,
                .v_va = v_va + @as(u64, r) * v_tok_bytes,
                .state_s_va = s_va,
                .norm_z_va = z_va,
                .err_ratio_va = self.errRatioTileVa(tracked_idx, tile_idx) + row_in_tile * err_row_bytes,
                .n_tokens = 1,
                .n_kv_heads = @intCast(self.cfg.num_kv_heads),
                .d_k = @intCast(self.cfg.head_dim_k),
                .d_v = @intCast(self.cfg.head_dim_v),
                .gamma = self.cfg.gamma,
                .eta = self.cfg.eta,
                .trust_max_norm = self.cfg.trust_max_norm,
                .eps = self.cfg.eps,
            };
            try self.device.submitKernelEx(
                q,
                self.kernels.fw_delta_update,
                .{ @intCast(self.cfg.num_kv_heads), 1, 1 },
                .{ 128, 1, 1 },
                0,
                std.mem.asBytes(&d_args),
                null,
                .{ .barrier = true },
            );
            self.total_delta_updates += 1;
        }
    }

    /// Launches `hix2_kvo1_fw_delta_update_f16` for one sequence inside a batched shadow step,
    /// writing `err_ratio` into the caller's disjoint `[err_row_offset .. err_row_offset + n_tokens)`
    /// slice of tile 0 so concurrent slots never overwrite one another's residual telemetry.
    pub fn submitDeltaUpdateLayerSlice(
        self: *KvO1Runtime,
        q: hal.QueueHandle,
        seq_idx: usize,
        tracked_idx: usize,
        k_va: u64,
        v_va: u64,
        n_tokens: u32,
        err_row_offset: u32,
        opts: hal.DispatchOpts,
    ) !void {
        if (!self.isSlotActive(seq_idx) or tracked_idx >= self.cfg.num_layers or n_tokens == 0) return;
        if (@as(u64, err_row_offset) + @as(u64, n_tokens) > self.opts.max_delta_chunk) {
            return error.DeltaTokensExceedTelemetryCap;
        }
        const err_byte_off: u64 = @as(u64, err_row_offset) * self.cfg.num_kv_heads * @sizeOf(f32);
        const args = FwDeltaArgs{
            .k_va = k_va,
            .v_va = v_va,
            .state_s_va = self.stateSVa(seq_idx, tracked_idx),
            .norm_z_va = self.normZVa(seq_idx, tracked_idx),
            .err_ratio_va = self.errRatioTileVa(tracked_idx, 0) + err_byte_off,
            .n_tokens = n_tokens,
            .n_kv_heads = @intCast(self.cfg.num_kv_heads),
            .d_k = @intCast(self.cfg.head_dim_k),
            .d_v = @intCast(self.cfg.head_dim_v),
            .gamma = self.cfg.gamma,
            .eta = self.cfg.eta,
            .trust_max_norm = self.cfg.trust_max_norm,
            .eps = self.cfg.eps,
            .flags = 0,
        };
        try self.device.submitKernelEx(
            q,
            self.kernels.fw_delta_update,
            .{ @intCast(self.cfg.num_kv_heads), 1, 1 },
            .{ 128, 1, 1 },
            0,
            std.mem.asBytes(&args),
            null,
            opts,
        );
        self.total_delta_updates += 1;
    }

    /// Post-`waitSignal` telemetry sync for one slot inside a batched shadow step.
    /// Reads disjoint `err_ratio[err_row_offset .. err_row_offset + n_delta_tokens)` across all
    /// tracked layers, records token metadata using the slot's already-aggregated `last_salience`
    /// when `has_salience` is true, and evaluates escalation independently per slot.
    pub fn syncErrRatioSlice(
        self: *KvO1Runtime,
        seq_idx: usize,
        toks: []const u32,
        err_row_offset: u32,
        n_delta_tokens: u32,
        has_salience: bool,
    ) !EscalationStatus {
        if (seq_idx >= self.max_seqs) return error.InvalidSlot;
        if (@as(u64, err_row_offset) + @as(u64, n_delta_tokens) > self.opts.max_delta_chunk) {
            return error.DeltaTokensExceedTelemetryCap;
        }
        const sl = &self.slots[seq_idx];
        var max_err: f32 = 0.0;
        var saw_non_finite = false;
        const any_delta = n_delta_tokens > 0 and self.cfg.num_kv_heads > 0;
        if (any_delta) {
            const count = @as(usize, n_delta_tokens) * self.cfg.num_kv_heads;
            const err_byte_off: usize = @as(usize, err_row_offset) * self.cfg.num_kv_heads * @sizeOf(f32);
            const dst = self.host_err_scratch[0..count];
            for (0..self.cfg.num_layers) |ti| {
                try self.device.copyD2H(
                    std.mem.sliceAsBytes(dst),
                    self.dev_buf,
                    self.layout.err_ratio_off + ti * self.layout.err_ratio_layer_bytes + err_byte_off,
                );
                for (dst) |ev| {
                    if (!std.math.isFinite(ev) or ev < 0.0) {
                        max_err = 1.0e6;
                        saw_non_finite = true;
                    } else if (ev > max_err) {
                        max_err = ev;
                    }
                }
            }
        }
        sl.last_err_ratio = max_err;
        self.last_max_err_ratio = max_err;

        const token_sal_last: f32 = if (has_salience) sl.last_salience else 0.0;
        for (toks, 0..) |tok, i| {
            const sal_t: f32 = if (i + 1 == toks.len) token_sal_last else 0.0;
            recordSlotTokenMeta(sl, self.cfg, tok, sal_t);
        }
        self.total_tokens_observed += toks.len;

        const cur_pos: u64 = if (sl.tokens_seen > 0) sl.tokens_seen - 1 else 0;
        if (any_delta or saw_non_finite) {
            sl.guard.recordFwErrorRatio(max_err, cur_pos, self.cfg);
        }
        if (saw_non_finite) {
            sl.guard.reason.high_residual_error = true;
            sl.guard.markEscalated(cur_pos);
        }
        const status = sl.guard.evaluateEscalation(self.cfg, cur_pos);
        if (status.decision == .spill_to_pager and !sl.escalated) {
            sl.escalated = true;
            self.total_escalations += 1;
        }
        return status;
    }

    /// Launches `hix2_kvo1_fw_delta_update_kv_block` reading post-RoPE `(K, V)` directly from
    /// `kv_pool_va` at physical block `block_idx` with zero host KV copy and zero extra scratch.
    pub fn submitDeltaUpdateKvBlock(
        self: *KvO1Runtime,
        q: hal.QueueHandle,
        seq_idx: usize,
        tracked_idx: usize,
        kv_pool_va: u64,
        block_idx: u32,
        n_tokens: u32,
        block_size: u32,
        kv_mode: u32,
        tile_idx: u32,
        opts: hal.DispatchOpts,
    ) !void {
        return self.submitDeltaUpdateKvBlockEx(
            q,
            seq_idx,
            tracked_idx,
            kv_pool_va,
            0,
            block_idx,
            n_tokens,
            block_size,
            kv_mode,
            tile_idx,
            opts,
        );
    }

    /// Extended paged KV block delta update supporting optional separate `v_pool_va`
    /// (`0` => interleaved `[K | V]` in `kv_pool_va`) and `KV_MODE_INT8_PLANAR_SYM`.
    pub fn submitDeltaUpdateKvBlockEx(
        self: *KvO1Runtime,
        q: hal.QueueHandle,
        seq_idx: usize,
        tracked_idx: usize,
        kv_pool_va: u64,
        v_pool_va: u64,
        block_idx: u32,
        n_tokens: u32,
        block_size: u32,
        kv_mode: u32,
        tile_idx: u32,
        opts: hal.DispatchOpts,
    ) !void {
        if (!self.isSlotActive(seq_idx) or tracked_idx >= self.cfg.num_layers or n_tokens == 0) return;
        if (n_tokens > block_size or block_size == 0) return error.InvalidConfig;
        if (tile_idx >= self.opts.max_delta_tiles) return error.DeltaTokensExceedTelemetryCap;
        if (n_tokens > self.opts.max_delta_chunk) return error.DeltaTokensExceedTelemetryCap;
        const args = FwDeltaKvBlockArgs{
            .kv_pool_va = kv_pool_va,
            .state_s_va = self.stateSVa(seq_idx, tracked_idx),
            .norm_z_va = self.normZVa(seq_idx, tracked_idx),
            .err_ratio_va = self.errRatioTileVa(tracked_idx, tile_idx),
            .v_pool_va = v_pool_va,
            .block_idx = block_idx,
            .n_tokens = n_tokens,
            .block_size = block_size,
            .n_kv_heads = @intCast(self.cfg.num_kv_heads),
            .d_k = @intCast(self.cfg.head_dim_k),
            .d_v = @intCast(self.cfg.head_dim_v),
            .kv_mode = kv_mode,
            .gamma = self.cfg.gamma,
            .eta = self.cfg.eta,
            .trust_max_norm = self.cfg.trust_max_norm,
            .eps = self.cfg.eps,
            .flags = 0,
        };
        try self.device.submitKernelEx(
            q,
            self.kernels.fw_delta_update_kv_block,
            .{ @intCast(self.cfg.num_kv_heads), 1, 1 },
            .{ 128, 1, 1 },
            0,
            std.mem.asBytes(&args),
            null,
            opts,
        );
        self.total_delta_updates += 1;
    }

    /// Updates host + device salience state after cross-rank TP shard aggregation.
    pub fn applyAggregatedSalience(
        self: *KvO1Runtime,
        seq_idx: usize,
        salience: f32,
        surprisal: f32,
        margin: f32,
        top1_id: u32,
        new_h_ema: f32,
    ) !void {
        if (seq_idx >= self.max_seqs) return error.InvalidSlot;
        const sl = &self.slots[seq_idx];
        sl.last_salience = if (std.math.isFinite(salience)) salience else 0.0;
        sl.last_surprisal = if (std.math.isFinite(surprisal)) surprisal else 0.0;
        sl.last_margin = if (std.math.isFinite(margin)) margin else 0.0;
        sl.last_top1_id = top1_id;
        self.last_salience = sl.last_salience;
        if (std.math.isFinite(new_h_ema)) {
            sl.h_ema_host = new_h_ema;
            const ema_v: [1]f32 = .{new_h_ema};
            try self.device.copyH2D(
                self.dev_buf,
                self.layout.h_ema_off + seq_idx * @sizeOf(f32),
                std.mem.sliceAsBytes(&ema_v),
            );
        }
    }

    /// Reads raw shard salience stats (m1_logit, surprisal=lse-m1, margin=m1-m2, top1_local_id)
    /// for cross-rank TP aggregation.
    pub fn readShardSalienceRaw(self: *KvO1Runtime) !struct {
        surprisal: f32,
        margin: f32,
        top1_local_id: u32,
    } {
        var surp: [1]f32 = .{0.0};
        var marg: [1]f32 = .{0.0};
        var top1: [1]u32 = .{0};
        try self.device.copyD2H(std.mem.sliceAsBytes(&surp), self.dev_buf, self.layout.out_surp_off);
        try self.device.copyD2H(std.mem.sliceAsBytes(&marg), self.dev_buf, self.layout.out_marg_off);
        try self.device.copyD2H(std.mem.sliceAsBytes(&top1), self.dev_buf, self.layout.out_top1_off);
        return .{
            .surprisal = surp[0],
            .margin = marg[0],
            .top1_local_id = top1[0],
        };
    }

    /// Post-`waitSignal` telemetry readback for salience-only steps (Phase 3 Tier-0 `.active_fuse`,
    /// where `fw_delta_update_kv_block` runs only on block eviction rather than every token).
    pub fn syncSalienceOnly(
        self: *KvO1Runtime,
        seq_idx: usize,
        n_logit_rows: u32,
    ) !f32 {
        if (seq_idx >= self.max_seqs) return error.InvalidSlot;
        const sl = &self.slots[seq_idx];
        if (n_logit_rows == 0 or n_logit_rows > self.opts.max_logit_rows) return 0.0;
        const last_idx = @as(usize, n_logit_rows) - 1;
        var sal: [1]f32 = .{0.0};
        var surp: [1]f32 = .{0.0};
        var marg: [1]f32 = .{0.0};
        var top1: [1]u32 = .{0};
        try self.device.copyD2H(std.mem.sliceAsBytes(&sal), self.dev_buf, self.layout.out_sal_off + last_idx * @sizeOf(f32));
        try self.device.copyD2H(std.mem.sliceAsBytes(&surp), self.dev_buf, self.layout.out_surp_off + last_idx * @sizeOf(f32));
        try self.device.copyD2H(std.mem.sliceAsBytes(&marg), self.dev_buf, self.layout.out_marg_off + last_idx * @sizeOf(f32));
        try self.device.copyD2H(std.mem.sliceAsBytes(&top1), self.dev_buf, self.layout.out_top1_off + last_idx * @sizeOf(u32));
        sl.last_salience = if (std.math.isFinite(sal[0])) sal[0] else 0.0;
        sl.last_surprisal = if (std.math.isFinite(surp[0])) surp[0] else 0.0;
        sl.last_margin = if (std.math.isFinite(marg[0])) marg[0] else 0.0;
        sl.last_top1_id = top1[0];
        self.last_salience = sl.last_salience;
        if (n_logit_rows == 1) {
            var ema_v: [1]f32 = .{0.0};
            try self.device.copyD2H(std.mem.sliceAsBytes(&ema_v), self.dev_buf, self.layout.h_ema_off + seq_idx * @sizeOf(f32));
            if (std.math.isFinite(ema_v[0])) {
                sl.h_ema_host = ema_v[0];
            } else {
                sl.guard.reason.high_residual_error = true;
                self.escalateSlot(seq_idx, sl.tokens_seen);
            }
        }
        return sl.last_salience;
    }

    /// Post-`waitSignal` error-ratio check for an evicted block (`submitDeltaUpdateKvBlock`).
    /// On high residual or non-finite values, marks the slot escalated so callers leave the
    /// victim block intact (spilling into reserve if available).
    pub fn syncEvictionTelemetry(
        self: *KvO1Runtime,
        seq_idx: usize,
        victim_first_token_pos: u64,
        n_tokens: u32,
        tile_idx: u32,
    ) !EscalationStatus {
        if (seq_idx >= self.max_seqs) return error.InvalidSlot;
        if (tile_idx >= self.opts.max_delta_tiles or n_tokens > self.opts.max_delta_chunk) {
            return error.DeltaTokensExceedTelemetryCap;
        }
        const sl = &self.slots[seq_idx];
        var max_err: f32 = 0.0;
        var saw_non_finite = false;
        const count = @as(usize, n_tokens) * self.cfg.num_kv_heads;
        if (count > 0) {
            const dst = self.host_err_scratch[0..count];
            for (0..self.cfg.num_layers) |ti| {
                try self.device.copyD2H(
                    std.mem.sliceAsBytes(dst),
                    self.dev_buf,
                    self.layout.err_ratio_off +
                        ti * self.layout.err_ratio_layer_bytes +
                        @as(usize, tile_idx) * self.layout.err_ratio_tile_bytes,
                );
                for (dst) |ev| {
                    if (!std.math.isFinite(ev) or ev < 0.0) {
                        max_err = 1.0e6;
                        saw_non_finite = true;
                    } else if (ev > max_err) {
                        max_err = ev;
                    }
                }
            }
        }
        sl.last_err_ratio = max_err;
        self.last_max_err_ratio = max_err;
        sl.guard.recordFwErrorRatio(max_err, victim_first_token_pos, self.cfg);
        if (saw_non_finite) {
            sl.guard.reason.high_residual_error = true;
            sl.guard.markEscalated(victim_first_token_pos);
        }
        const status = sl.guard.evaluateEscalation(self.cfg, victim_first_token_pos);
        if (status.decision == .spill_to_pager and !sl.escalated) {
            sl.escalated = true;
            self.total_escalations += 1;
        }
        return status;
    }

    /// Bounded crash-free Tier-2 fallback for an escalated slot in `.active_fuse` Tier-0 mode
    /// (no `max_seq_len` backing pool exists): retains up to `tier0_reserve_blocks` beyond
    /// `tier0_budget_tokens` with Tier 1 frozen, then drops oldest eligible blocks (preserving
    /// sinks & high-salience pinned blocks) and compacts `pager` without fusing corrupted/stale
    /// data into Tier 1 `(S, z)`.
    ///
    /// **CRITICAL GPU BARRIER CONTRACT:** Callers MUST wait for all prior GPU kernels reading
    /// this sequence's global KV blocks (`waitSignal` / `syncQueue`) before calling this helper.
    pub fn dropEscalatedOverflow(
        self: *KvO1Runtime,
        pager: *kv_pager.KvPager,
        seq_idx: usize,
    ) !u32 {
        if (seq_idx >= self.max_seqs) return error.InvalidSlot;
        if (self.isSlotActive(seq_idx)) return 0;
        const t0 = if (self.slots[seq_idx].tier0) |*tr| tr else return 0;
        var dropped: u32 = 0;
        while (t0.shouldDropEscalated(self.opts.tier0_reserve_blocks)) {
            const plan = t0.planDropForEscalated(self.cfg.salience_pin_threshold) orelse break;
            t0.commitDrop(plan);
            for (0..self.tracked_layer_map.len) |li| {
                if (self.tracked_layer_map[li] < 0) continue;
                _ = try pager.evictLogicalBlockAndCompact(li, seq_idx, plan.victim_lb);
            }
            dropped += 1;
        }
        return dropped;
    }

    /// Accounts for one cache-hit AQL graph replay whose kernels were captured
    /// earlier (so `total_*` telemetry reflects actual executions, not only captures).
    pub fn recordGraphReplay(self: *KvO1Runtime, mode: KvO1Mode, m_tokens: u32, has_logits: bool) void {
        self.recordGraphReplayEx(mode, m_tokens, has_logits, false);
    }

    /// Extended replay accounting: when `tier0_eviction_mode == true`, `.active_fuse`
    /// graphs do NOT execute per-token `fw_delta_update` (deltas run only on eviction).
    pub fn recordGraphReplayEx(
        self: *KvO1Runtime,
        mode: KvO1Mode,
        m_tokens: u32,
        has_logits: bool,
        tier0_eviction_mode: bool,
    ) void {
        if (mode == .off or m_tokens == 0) return;
        const layers: u64 = self.cfg.num_layers;
        const interleaved = (mode == .active_fuse and !tier0_eviction_mode and self.opts.fuse_during_prefill and m_tokens > 1);
        if (mode == .active_fuse and (m_tokens == 1 or self.opts.fuse_during_prefill)) {
            self.total_query_fuses += layers * @as(u64, m_tokens);
        }
        if (!(tier0_eviction_mode and mode == .active_fuse)) {
            const delta_launches: u64 = if (interleaved)
                @as(u64, m_tokens)
            else
                (std.math.divCeil(u32, m_tokens, self.opts.max_delta_chunk) catch 1);
            self.total_delta_updates += layers * delta_launches;
        }
        if (has_logits) self.total_salience_scores += 1;
    }

    /// Launches `hix2_kvo1_salience_score_f32` on post-softcap logits.
    /// Sets `SAL_FLAG_READ_ONLY_EMA` whenever `n_rows != 1`.
    pub fn submitScoreSalience(
        self: *KvO1Runtime,
        q: hal.QueueHandle,
        seq_idx: usize,
        logits_va: u64,
        n_rows: u32,
        vocab_size: u32,
        logits_stride: u32,
        target_ids_va: u64,
        ext_boost_va: u64,
        opts: hal.DispatchOpts,
    ) !void {
        if (!self.isSlotActive(seq_idx) or n_rows == 0 or vocab_size == 0) return;
        if (n_rows > self.opts.max_logit_rows) return error.InvalidConfig;

        var flags: u32 = 0;
        if (ext_boost_va != 0) flags |= SAL_FLAG_EXT_BOOST;
        if (n_rows != 1) flags |= SAL_FLAG_READ_ONLY_EMA;

        const args = SalienceArgs{
            .logits_va = logits_va,
            .target_ids_va = target_ids_va,
            .h_ema_va = self.hEmaVa(seq_idx),
            .ext_boost_va = ext_boost_va,
            .out_salience_va = self.outSalienceVa(),
            .out_surprisal_va = self.outSurprisalVa(),
            .out_margin_va = self.outMarginVa(),
            .out_top1_id_va = self.outTop1IdVa(),
            .n_rows = n_rows,
            .vocab_size = vocab_size,
            .logits_stride = logits_stride,
            .flags = flags,
            .w_surprisal = self.cfg.w_surprisal,
            .w_fork = self.cfg.w_fork,
            .w_ext = self.cfg.w_ext,
            .ema_alpha = self.cfg.ema_alpha,
            .eps = self.cfg.eps,
        };
        try self.device.submitKernelEx(
            q,
            self.kernels.salience_score,
            .{ n_rows, 1, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&args),
            null,
            opts,
        );
        self.total_salience_scores += 1;
    }

    fn recordSlotTokenMeta(sl: *SlotState, cfg: KvO1Config, token_id: u32, salience: f32) void {
        const pos = sl.tokens_seen;
        sl.tokens_seen += 1;

        const meta_prev1: u32 = switch (sl.prev_count) {
            0 => 0,
            1 => sl.prev_tokens[0],
            else => sl.prev_tokens[1],
        };
        const meta_prev2: u32 = if (sl.prev_count >= 2) sl.prev_tokens[0] else 0;
        const ngram_len: u8 = switch (sl.prev_count) {
            0 => 1,
            1 => 2,
            else => 3,
        };
        if (sl.prev_count == 0) {
            sl.prev_tokens[0] = token_id;
            sl.prev_count = 1;
        } else if (sl.prev_count == 1) {
            sl.prev_tokens[1] = token_id;
            sl.prev_count = 2;
        } else {
            sl.prev_tokens[0] = sl.prev_tokens[1];
            sl.prev_tokens[1] = token_id;
        }

        const incoming = SlotMeta{
            .token_id = token_id,
            .kind = @backingInt(SlotKind.recent),
            .ngram_len = ngram_len,
            .token_pos = pos,
            .salience = salience,
            .prev1 = meta_prev1,
            .prev2 = meta_prev2,
        };

        if (sl.sink_filled < cfg.sink_tokens) {
            var sm = incoming;
            sm.kind = @backingInt(SlotKind.sink);
            sl.ring_meta[sl.sink_filled] = sm;
            sl.sink_filled += 1;
            return;
        }

        const pinned_base = cfg.sink_tokens + cfg.recent_window;
        if (cfg.recent_window == 0) {
            routeSlotMetaPinned(sl, cfg, pinned_base, incoming);
            return;
        }
        const slot_idx = cfg.sink_tokens + sl.recent_write_idx;
        if (sl.recent_filled < cfg.recent_window) {
            sl.ring_meta[slot_idx] = incoming;
            sl.recent_filled += 1;
            sl.recent_write_idx = (sl.recent_write_idx + 1) % cfg.recent_window;
            return;
        }
        const aged = sl.ring_meta[slot_idx];
        if (cfg.salience_cap > 0 and aged.salience >= cfg.salience_pin_threshold) {
            routeSlotMetaPinned(sl, cfg, pinned_base, aged);
        }
        sl.ring_meta[slot_idx] = incoming;
        sl.recent_write_idx = (sl.recent_write_idx + 1) % cfg.recent_window;
        if (salience >= cfg.salience_pin_threshold) {
            incoming.insertNgramSuffixes(&sl.guard.bloom);
        }
    }

    fn routeSlotMetaPinned(sl: *SlotState, cfg: KvO1Config, pinned_base: usize, cand: SlotMeta) void {
        if (cfg.salience_cap == 0 or cand.salience < cfg.salience_pin_threshold) return;
        var best_idx = pinned_base;
        var best_m = sl.ring_meta[pinned_base];
        if (best_m.kind != @backingInt(SlotKind.empty)) {
            for (1..cfg.salience_cap) |i| {
                const idx = pinned_base + i;
                const m = sl.ring_meta[idx];
                if (m.kind == @backingInt(SlotKind.empty)) {
                    best_idx = idx;
                    best_m = m;
                    break;
                }
                if (m.salience < best_m.salience or
                    (m.salience == best_m.salience and m.token_pos < best_m.token_pos))
                {
                    best_idx = idx;
                    best_m = m;
                }
            }
        }
        if (best_m.kind == @backingInt(SlotKind.empty)) {
            var pm = cand;
            pm.kind = @backingInt(SlotKind.pinned);
            sl.ring_meta[best_idx] = pm;
            sl.guard.recordPinMeta(pm);
        } else if (cand.salience > best_m.salience) {
            sl.guard.recordEvictedSalient(best_m.token_pos, cfg);
            var pm = cand;
            pm.kind = @backingInt(SlotKind.pinned);
            sl.ring_meta[best_idx] = pm;
            sl.guard.recordPinMeta(pm);
        } else {
            sl.guard.recordEvictedSalient(cand.token_pos, cfg);
        }
    }

    /// Post-`waitSignal` telemetry sync: reads compact `err_ratio` + salience results,
    /// updates the slot's ring metadata / Bloom filter / spill guard, and atomically
    /// escalates to `.spill_to_pager` on any residual/eviction/Bloom/non-finite trip.
    pub fn syncStepTelemetry(
        self: *KvO1Runtime,
        seq_idx: usize,
        toks: []const u32,
        n_delta_tokens: u32,
        n_logit_rows: u32,
    ) !EscalationStatus {
        if (seq_idx >= self.max_seqs) return error.InvalidSlot;
        if (@as(u64, n_delta_tokens) > self.maxDeltaTokensPerStep()) return error.DeltaTokensExceedTelemetryCap;
        const sl = &self.slots[seq_idx];
        const tile_cap: usize = self.opts.max_delta_chunk;

        var max_err: f32 = 0.0;
        var saw_non_finite = false;
        const any_delta = n_delta_tokens > 0 and self.cfg.num_kv_heads > 0;
        if (any_delta) {
            for (0..self.cfg.num_layers) |ti| {
                var rem: usize = n_delta_tokens;
                var tile_idx: usize = 0;
                while (rem > 0) : (tile_idx += 1) {
                    const tile_rows = @min(tile_cap, rem);
                    const count = tile_rows * self.cfg.num_kv_heads;
                    const dst = self.host_err_scratch[0..count];
                    try self.device.copyD2H(
                        std.mem.sliceAsBytes(dst),
                        self.dev_buf,
                        self.layout.err_ratio_off +
                            ti * self.layout.err_ratio_layer_bytes +
                            tile_idx * self.layout.err_ratio_tile_bytes,
                    );
                    for (dst) |ev| {
                        if (!std.math.isFinite(ev) or ev < 0.0) {
                            max_err = 1.0e6;
                            saw_non_finite = true;
                        } else if (ev > max_err) {
                            max_err = ev;
                        }
                    }
                    rem -= tile_rows;
                }
            }
        }
        sl.last_err_ratio = max_err;
        self.last_max_err_ratio = max_err;

        if (n_logit_rows > 0 and n_logit_rows <= self.opts.max_logit_rows) {
            const last_idx = @as(usize, n_logit_rows) - 1;
            var sal: [1]f32 = .{0.0};
            var surp: [1]f32 = .{0.0};
            var marg: [1]f32 = .{0.0};
            var top1: [1]u32 = .{0};
            try self.device.copyD2H(std.mem.sliceAsBytes(&sal), self.dev_buf, self.layout.out_sal_off + last_idx * @sizeOf(f32));
            try self.device.copyD2H(std.mem.sliceAsBytes(&surp), self.dev_buf, self.layout.out_surp_off + last_idx * @sizeOf(f32));
            try self.device.copyD2H(std.mem.sliceAsBytes(&marg), self.dev_buf, self.layout.out_marg_off + last_idx * @sizeOf(f32));
            try self.device.copyD2H(std.mem.sliceAsBytes(&top1), self.dev_buf, self.layout.out_top1_off + last_idx * @sizeOf(u32));
            sl.last_salience = if (std.math.isFinite(sal[0])) sal[0] else 0.0;
            sl.last_surprisal = if (std.math.isFinite(surp[0])) surp[0] else 0.0;
            sl.last_margin = if (std.math.isFinite(marg[0])) marg[0] else 0.0;
            sl.last_top1_id = top1[0];
            self.last_salience = sl.last_salience;
            if (n_logit_rows == 1) {
                var ema_v: [1]f32 = .{0.0};
                try self.device.copyD2H(std.mem.sliceAsBytes(&ema_v), self.dev_buf, self.layout.h_ema_off + seq_idx * @sizeOf(f32));
                if (std.math.isFinite(ema_v[0])) {
                    sl.h_ema_host = ema_v[0];
                } else {
                    max_err = 1.0e6;
                    saw_non_finite = true;
                }
            }
        }

        const token_sal_last: f32 = if (n_logit_rows > 0) sl.last_salience else 0.0;
        for (toks, 0..) |tok, i| {
            const sal_t: f32 = if (i + 1 == toks.len) token_sal_last else 0.0;
            recordSlotTokenMeta(sl, self.cfg, tok, sal_t);
        }
        self.total_tokens_observed += toks.len;

        const cur_pos: u64 = if (sl.tokens_seen > 0) sl.tokens_seen - 1 else 0;
        if (any_delta or saw_non_finite) {
            sl.guard.recordFwErrorRatio(max_err, cur_pos, self.cfg);
        }
        if (saw_non_finite) {
            sl.guard.reason.high_residual_error = true;
            sl.guard.markEscalated(cur_pos);
        }
        const status = sl.guard.evaluateEscalation(self.cfg, cur_pos);
        if (status.decision == .spill_to_pager and !sl.escalated) {
            sl.escalated = true;
            self.total_escalations += 1;
        }
        return status;
    }

    pub fn saveSlotSnapshot(
        self: *const KvO1Runtime,
        allocator: std.mem.Allocator,
        seq_idx: usize,
        prefix_hash: u64,
        prefix_len: u64,
    ) ![]u8 {
        if (seq_idx >= self.max_seqs) return error.InvalidSlot;
        const sl = &self.slots[seq_idx];
        if (sl.escalated) return error.SlotEscalated;

        const s_len = self.cfg.num_layers * self.cfg.num_kv_heads * self.cfg.head_dim_k * self.cfg.head_dim_v;
        const z_len = self.cfg.num_layers * self.cfg.num_kv_heads * self.cfg.head_dim_k;
        const s_host = try allocator.alloc(f32, s_len);
        defer allocator.free(s_host);
        const z_host = try allocator.alloc(f32, z_len);
        defer allocator.free(z_host);

        try self.device.copyD2H(
            std.mem.sliceAsBytes(s_host),
            self.dev_buf,
            self.layout.state_s_off + seq_idx * self.layout.state_s_slot_bytes,
        );
        try self.device.copyD2H(
            std.mem.sliceAsBytes(z_host),
            self.dev_buf,
            self.layout.norm_z_off + seq_idx * self.layout.norm_z_slot_bytes,
        );
        var ema_v: [1]f32 = .{sl.h_ema_host};
        try self.device.copyD2H(
            std.mem.sliceAsBytes(&ema_v),
            self.dev_buf,
            self.layout.h_ema_off + seq_idx * @sizeOf(f32),
        );

        return writeSnapshotBytes(
            allocator,
            self.cfg,
            null,
            null,
            sl.ring_meta,
            s_host,
            z_host,
            &sl.guard,
            ema_v[0],
            sl.tokens_seen,
            sl.sink_filled,
            sl.recent_filled,
            sl.recent_write_idx,
            sl.prev_count,
            sl.prev_tokens,
            prefix_hash,
            prefix_len,
        );
    }

    pub fn restoreSlotSnapshot(
        self: *KvO1Runtime,
        allocator: std.mem.Allocator,
        seq_idx: usize,
        bytes: []const u8,
        expected_prefix_hash: u64,
        expected_prefix_len: ?u64,
    ) !SnapshotMeta {
        if (seq_idx >= self.max_seqs) return error.InvalidSlot;
        const s_len = self.cfg.num_layers * self.cfg.num_kv_heads * self.cfg.head_dim_k * self.cfg.head_dim_v;
        const z_len = self.cfg.num_layers * self.cfg.num_kv_heads * self.cfg.head_dim_k;
        const meta_tmp = try allocator.alloc(SlotMeta, self.cfg.tier0Slots());
        defer allocator.free(meta_tmp);
        const s_tmp = try allocator.alloc(f32, s_len);
        defer allocator.free(s_tmp);
        const z_tmp = try allocator.alloc(f32, z_len);
        defer allocator.free(z_tmp);
        var guard_tmp: KvO1SpillGuard = .{};

        const meta = try readSnapshotBytes(
            self.cfg,
            bytes,
            expected_prefix_hash,
            null,
            null,
            meta_tmp,
            s_tmp,
            z_tmp,
            &guard_tmp,
        );
        if (expected_prefix_len) |epl| {
            if (meta.prefix_len != epl or meta.total_tokens_seen != epl) return error.SnapshotPrefixMismatch;
        }

        try self.device.copyH2D(
            self.dev_buf,
            self.layout.state_s_off + seq_idx * self.layout.state_s_slot_bytes,
            std.mem.sliceAsBytes(s_tmp),
        );
        try self.device.copyH2D(
            self.dev_buf,
            self.layout.norm_z_off + seq_idx * self.layout.norm_z_slot_bytes,
            std.mem.sliceAsBytes(z_tmp),
        );
        const ema_v: [1]f32 = .{meta.h_ema};
        try self.device.copyH2D(
            self.dev_buf,
            self.layout.h_ema_off + seq_idx * @sizeOf(f32),
            std.mem.sliceAsBytes(&ema_v),
        );

        const sl = &self.slots[seq_idx];
        @memcpy(sl.ring_meta, meta_tmp);
        sl.guard = guard_tmp;
        sl.escalated = guard_tmp.escalated;
        sl.tokens_seen = meta.total_tokens_seen;
        sl.sink_filled = meta.sink_filled;
        sl.recent_filled = meta.recent_filled;
        sl.recent_write_idx = meta.recent_write_idx;
        sl.h_ema_host = meta.h_ema;
        sl.prev_count = meta.prev_count;
        sl.prev_tokens = meta.prev_tokens;
        return meta;
    }

    pub fn stats(self: *const KvO1Runtime) KvO1RuntimeStats {
        var active_o1: usize = 0;
        var escalated: usize = 0;
        var evicted_blks: u64 = 0;
        var max_active_toks: u32 = 0;
        var spill_used: u64 = 0;
        var dropped_blks: u64 = 0;
        for (self.slots) |sl| {
            if (sl.escalated) {
                escalated += 1;
            } else {
                active_o1 += 1;
            }
            if (sl.tier0) |t0| {
                evicted_blks += t0.evicted_blocks;
                spill_used += t0.spillBlocksUsed(self.opts.tier0_reserve_blocks);
                dropped_blks += t0.dropped_blocks;
                const at = t0.activeLogicalTokens();
                if (at > max_active_toks) max_active_toks = at;
            }
        }
        return .{
            .mode = self.opts.mode,
            .tracked_layers = self.cfg.num_layers,
            .max_seqs = self.max_seqs,
            .active_o1_slots = active_o1,
            .escalated_slots = escalated,
            .allocated_vram_bytes = self.layout.total_bytes,
            .total_query_fuses = self.total_query_fuses,
            .total_delta_updates = self.total_delta_updates,
            .total_salience_scores = self.total_salience_scores,
            .total_tokens_observed = self.total_tokens_observed,
            .total_escalations = self.total_escalations,
            .last_max_err_ratio = self.last_max_err_ratio,
            .last_salience = self.last_salience,
            .tier0_evicted_blocks = evicted_blks,
            .tier0_active_tokens = max_active_toks,
            .tier0_spill_blocks_used = spill_used,
            .tier0_dropped_blocks = dropped_blks,
            .arbiter_bound = self.arbiter != null,
        };
    }
};

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------
fn fillTestF16(dst: []u16, seed_in: u64, scale: f32) void {
    var x = seed_in;
    for (dst) |*out| {
        x = BloomSummary128.splitmix64(x);
        const u = @as(f32, @floatFromInt(x & 0xFFFF)) / 32768.0 - 1.0;
        out.* = @bitCast(@as(f16, @floatCast(u * scale)));
    }
}

test "KirKvO1 budget split and O(1) memory flatness across 4K -> 262K" {
    const alloc = std.testing.allocator;
    // Production-scale 32L x 8H x 128d budget check: Tier 0 <= 15%, Tier 1 >= 85%, ~18.7 MiB flat.
    const prod_cfg = KvO1Config{
        .num_layers = 32,
        .num_kv_heads = 8,
        .head_dim_k = 128,
        .head_dim_v = 128,
        .sink_tokens = 4,
        .recent_window = 16,
        .salience_cap = 16,
    };
    const b = prod_cfg.budget();
    try std.testing.expect(b.tier0_fraction <= 0.15);
    try std.testing.expect(b.tier1_fraction >= 0.85);
    try std.testing.expect(b.total_bytes > 16 * 1024 * 1024 and b.total_bytes < 28 * 1024 * 1024);

    // Compact live cache streamed across 4,096 -> 262,144 tokens stays byte-for-byte O(1).
    const cfg = KvO1Config{
        .num_layers = 1,
        .num_kv_heads = 1,
        .head_dim_k = 32,
        .head_dim_v = 32,
        .sink_tokens = 4,
        .recent_window = 16,
        .salience_cap = 8,
        .gamma = 0.999,
        .eta = 0.5,
        .trust_max_norm = 2.0,
        .spill_eviction_pressure_threshold = 0.95,
    };
    var cache = try KvO1Cache.init(alloc, cfg);
    defer cache.deinit();
    const bytes_0 = cache.totalAllocatedBytes();
    var k: [32]u16 = undefined;
    var v: [32]u16 = undefined;

    for (0..4096) |t| {
        fillTestF16(&k, 1000 + t * 3, 1.0);
        fillTestF16(&v, 2000 + t * 5, 1.0);
        _ = cache.appendToken(@intCast(t % 5000), 0.2, &k, &v);
    }
    const bytes_4k = cache.totalAllocatedBytes();
    try std.testing.expectEqual(bytes_0, bytes_4k);

    // Stream through 262,144 total tokens and confirm bounded norm & exact byte flatness.
    for (4096..262144) |t| {
        fillTestF16(&k, 1000 + t * 3, 1.0);
        fillTestF16(&v, 2000 + t * 5, 1.0);
        _ = cache.appendToken(@intCast(t % 5000), 0.2, &k, &v);
    }
    const bytes_262k = cache.totalAllocatedBytes();
    try std.testing.expectEqual(bytes_0, bytes_262k);
    const norm = cache.fastWeightFrobNorm();
    try std.testing.expect(std.math.isFinite(norm));
    try std.testing.expect(norm > 0.0 and norm < 200.0);
}

test "KirKvO1 synthetic needle pinning survives 262K stream" {
    const alloc = std.testing.allocator;
    const cfg = KvO1Config{
        .num_layers = 1,
        .num_kv_heads = 1,
        .head_dim_k = 32,
        .head_dim_v = 32,
        .sink_tokens = 4,
        .recent_window = 16,
        .salience_cap = 8,
        .salience_pin_threshold = 2.0,
    };
    var cache = try KvO1Cache.init(alloc, cfg);
    defer cache.deinit();

    var k: [32]u16 = undefined;
    var v: [32]u16 = undefined;
    const needle_pos: u64 = 1234;
    const needle_tok: u32 = 424242;

    for (0..262144) |t| {
        fillTestF16(&k, 5000 + t, 0.5);
        fillTestF16(&v, 9000 + t, 0.5);
        const sal: f32 = if (t == needle_pos) 9.5 else 0.3;
        const tok: u32 = if (t == needle_pos) needle_tok else @intCast(t % 1000);
        _ = cache.appendToken(tok, sal, &k, &v);
    }
    try std.testing.expect(cache.containsTokenPos(0)); // attention sink
    try std.testing.expect(cache.containsTokenPos(needle_pos)); // pinned needle
    try std.testing.expect(cache.containsTokenPos(262143)); // recent window
    try std.testing.expectEqual(@as(usize, 1), cache.pinnedCount());
    var single_ng: [1]u32 = .{needle_tok};
    try std.testing.expect(cache.spill_guard.bloom.mayContainNgram(&single_ng));
}

test "KirKvO1 trust-region delta rule exact recall and INT8 per-32 round-trip" {
    var k: [32]u16 = undefined;
    var v: [32]u16 = undefined;
    var fused: [32]u16 = undefined;
    var exact_zero: [32]u16 = @splat(0);
    var s: [32 * 32]f32 = @splat(0.0);
    var z: [32]f32 = @splat(0.0);
    fillTestF16(&k, 77, 1.0);
    fillTestF16(&v, 99, 0.75);

    // Single write with eta=1, high trust_max_norm should recall v almost exactly when queried with q=k.
    const err0 = fwDeltaUpdateSingleHeadCpu(&k, &v, &s, &z, 1.0, 1.0, 100.0, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), err0, 1e-4);
    fwQueryFuseSingleHeadCpu(&k, &s, &z, &exact_zero, &fused, -20.0, 1e-6);
    for (0..32) |j| {
        const vh: f16 = @bitCast(v[j]);
        const fh: f16 = @bitCast(fused[j]);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(vh)), @as(f32, @floatCast(fh)), 1e-2);
    }

    // Empty Tier 1 must pass exact_out through unattenuated.
    var s_empty: [32 * 32]f32 = @splat(0.0);
    var z_empty: [32]f32 = @splat(0.0);
    fwQueryFuseSingleHeadCpu(&k, &s_empty, &z_empty, &v, &fused, 0.0, 1e-6);
    try std.testing.expectEqualSlices(u16, &v, &fused);

    // INT8 per-32 round-trip matches KvPager headRecordBytes.
    var qbuf: [36]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 36), kv_pager.headRecordBytes(.int8_per32, 32));
    quantizeInt8Per32(&v, &qbuf);
    var deq: [32]f32 = undefined;
    dequantizeInt8Per32(&qbuf, &deq);
    for (0..32) |j| {
        const vh: f16 = @bitCast(v[j]);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(vh)), deq[j], 1e-2);
    }
}

test "KirKvO1 fail-closed spill escalation and radix snapshot round-trip" {
    const alloc = std.testing.allocator;
    const cfg = KvO1Config{
        .num_layers = 1,
        .num_kv_heads = 1,
        .head_dim_k = 32,
        .head_dim_v = 32,
        .sink_tokens = 2,
        .recent_window = 4,
        .salience_cap = 2,
        .salience_pin_threshold = 1.0,
        .spill_eviction_pressure_threshold = 0.5,
        .spill_err_ratio_threshold = 0.90,
        .spill_min_consecutive_high_err = 3,
    };
    var cache = try KvO1Cache.init(alloc, cfg);
    defer cache.deinit();

    var k: [32]u16 = undefined;
    var v: [32]u16 = undefined;
    for (0..20) |t| {
        fillTestF16(&k, 300 + t, 1.0);
        fillTestF16(&v, 600 + t, 1.0);
        _ = cache.appendToken(@intCast(t + 10), 5.0 + @as(f32, @floatFromInt(t)), &k, &v);
    }
    const status = cache.spill_guard.evaluateEscalation(cfg, cache.total_tokens_seen);
    try std.testing.expectEqual(EscalationDecision.spill_to_pager, status.decision);
    try std.testing.expect(status.reason.eviction_pressure);
    try std.testing.expect(status.overflow_token_pos != null);

    // Snapshot round-trip keyed by radix prefix hash.
    const prefix_hash: u64 = 0xDEAD_BEEF_CAFE_BABE;
    const snap = try cache.serializeSnapshot(alloc, prefix_hash, 20);
    defer alloc.free(snap);

    var restored = try KvO1Cache.init(alloc, cfg);
    defer restored.deinit();
    const meta = try restored.deserializeSnapshot(snap, prefix_hash);
    try std.testing.expectEqual(prefix_hash, meta.prefix_hash);
    try std.testing.expectEqual(@as(u64, 20), meta.prefix_len);
    try std.testing.expectEqual(cache.total_tokens_seen, restored.total_tokens_seen);
    try std.testing.expectEqualSlices(u8, cache.tier0_k, restored.tier0_k);
    try std.testing.expectEqualSlices(f32, cache.state_s, restored.state_s);

    // Corruption and prefix mismatch must fail closed.
    try std.testing.expectError(error.SnapshotPrefixMismatch, restored.deserializeSnapshot(snap, 0x1234));
    const bad_payload = try alloc.dupe(u8, snap);
    defer alloc.free(bad_payload);
    bad_payload[bad_payload.len - 1] ^= 0x55;
    try std.testing.expectError(error.SnapshotCorrupted, restored.deserializeSnapshot(bad_payload, prefix_hash));

    // Header corruption (recent_write_idx bit-flip) is caught by checksum AND by bounds check even with valid checksum.
    const bad_hdr_raw = try alloc.dupe(u8, snap);
    defer alloc.free(bad_hdr_raw);
    bad_hdr_raw[@offsetOf(SnapshotHeader, "recent_write_idx")] ^= 0x10;
    try std.testing.expectError(error.SnapshotCorrupted, restored.deserializeSnapshot(bad_hdr_raw, prefix_hash));

    const bad_hdr_resigned = try alloc.dupe(u8, snap);
    defer alloc.free(bad_hdr_resigned);
    var bad_hdr: SnapshotHeader = undefined;
    @memcpy(std.mem.asBytes(&bad_hdr), bad_hdr_resigned[0..@sizeOf(SnapshotHeader)]);
    bad_hdr.recent_write_idx = cfg.recent_window; // out of range
    @memcpy(bad_hdr_resigned[0..@sizeOf(SnapshotHeader)], std.mem.asBytes(&bad_hdr));
    bad_hdr.checksum = snapshotChecksum(bad_hdr_resigned);
    @memcpy(bad_hdr_resigned[0..@sizeOf(SnapshotHeader)], std.mem.asBytes(&bad_hdr));
    var untouched = try KvO1Cache.init(alloc, cfg);
    defer untouched.deinit();
    try std.testing.expectError(error.InvalidSnapshot, untouched.deserializeSnapshot(bad_hdr_resigned, prefix_hash));
    try std.testing.expectEqual(@as(u64, 0), untouched.total_tokens_seen);

    // Out-of-range prev_count and sink_filled with valid checksum must also fail closed.
    bad_hdr.recent_write_idx = cache.recent_write_idx;
    bad_hdr.prev_count = 3;
    @memcpy(bad_hdr_resigned[0..@sizeOf(SnapshotHeader)], std.mem.asBytes(&bad_hdr));
    bad_hdr.checksum = snapshotChecksum(bad_hdr_resigned);
    @memcpy(bad_hdr_resigned[0..@sizeOf(SnapshotHeader)], std.mem.asBytes(&bad_hdr));
    try std.testing.expectError(error.InvalidSnapshot, untouched.deserializeSnapshot(bad_hdr_resigned, prefix_hash));

    // N-gram history (prev_tokens, prev_count) stays bit-identical across snapshot/resume.
    var live = try KvO1Cache.init(alloc, cfg);
    defer live.deinit();
    for (0..6) |t| {
        fillTestF16(&k, 900 + t, 1.0);
        fillTestF16(&v, 950 + t, 1.0);
        _ = live.appendToken(@intCast(100 + t), 0.2, &k, &v);
    }
    const mid_snap = try live.serializeSnapshot(alloc, prefix_hash, 6);
    defer alloc.free(mid_snap);
    var resumed = try KvO1Cache.init(alloc, cfg);
    defer resumed.deinit();
    _ = try resumed.deserializeSnapshot(mid_snap, prefix_hash);
    fillTestF16(&k, 999, 1.0);
    fillTestF16(&v, 998, 1.0);
    _ = live.appendToken(777, 9.0, &k, &v);
    _ = resumed.appendToken(777, 9.0, &k, &v);
    const trigram = [_]u32{ 104, 105, 777 };
    try std.testing.expect(live.spill_guard.bloom.mayContainNgram(&trigram));
    try std.testing.expect(resumed.spill_guard.bloom.mayContainNgram(&trigram));
    try std.testing.expectEqualSlices(u8, &live.spill_guard.bloom.bits, &resumed.spill_guard.bloom.bits);
    try std.testing.expectEqual(live.prev_count, resumed.prev_count);
    try std.testing.expectEqual(live.prev_tokens, resumed.prev_tokens);
    try std.testing.expectEqualSlices(u8, live.tier0_k, resumed.tier0_k);
    try std.testing.expectEqualSlices(f32, live.state_s, resumed.state_s);
}

test "KirKvO1 salience CPU reference handles surprisal and decision-fork margin" {
    const peaked = [_]f32{ 10.0, 0.0, 0.0, 0.0 };
    const forked = [_]f32{ 5.0, 4.9, 0.0, 0.0 };
    var ema1: f32 = 0.0;
    var ema2: f32 = 0.0;

    const r_easy = salienceScoreCpu(&peaked, 0, &ema1, 0.0, 1.0, 0.5, 1.0, 0.1, 1e-6, false);
    const r_hard = salienceScoreCpu(&forked, 1, &ema2, 0.0, 1.0, 0.5, 1.0, 0.1, 1e-6, false);
    const r_boost = salienceScoreCpu(&peaked, 0, null, 2.0, 1.0, 0.5, 1.0, 0.1, 1e-6, true);

    try std.testing.expectEqual(@as(u32, 0), r_easy.top1_id);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), r_easy.margin, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), r_hard.margin, 1e-4);
    try std.testing.expect(r_hard.salience > r_easy.salience);
    try std.testing.expect(r_boost.salience > r_easy.salience + 1.9);
}

test "KirKvO1 early recent-window pin preserves full n-gram on promotion and replacement" {
    const alloc = std.testing.allocator;
    const cfg = KvO1Config{
        .num_layers = 1,
        .num_kv_heads = 1,
        .head_dim_k = 32,
        .head_dim_v = 32,
        .sink_tokens = 2,
        .recent_window = 4,
        .salience_cap = 1,
        .salience_pin_threshold = 2.0,
    };
    var cache = try KvO1Cache.init(alloc, cfg);
    defer cache.deinit();

    var k: [32]u16 = undefined;
    var v: [32]u16 = undefined;
    const tokens = [_]struct { tok: u32, sal: f32 }{
        .{ .tok = 10, .sal = 0.1 }, // sink 0
        .{ .tok = 20, .sal = 0.1 }, // sink 1
        .{ .tok = 30, .sal = 0.2 }, // recent 0 (filling)
        .{ .tok = 40, .sal = 0.2 }, // recent 1 (filling)
        .{ .tok = 50, .sal = 8.0 }, // recent 2 (filling, salient! ngram=[30,40,50])
        .{ .tok = 60, .sal = 0.2 }, // recent 3 (finishes filling)
    };
    for (tokens, 0..) |entry, t| {
        fillTestF16(&k, 1200 + t, 1.0);
        fillTestF16(&v, 1300 + t, 1.0);
        _ = cache.appendToken(entry.tok, entry.sal, &k, &v);
    }

    // Snapshot while token 50 is still inside recent_window (not yet promoted).
    const prefix_hash: u64 = 0x1122_3344_5566_7788;
    const snap = try cache.serializeSnapshot(alloc, prefix_hash, 6);
    defer alloc.free(snap);
    var restored = try KvO1Cache.init(alloc, cfg);
    defer restored.deinit();
    _ = try restored.deserializeSnapshot(snap, prefix_hash);

    // Age token 50 out of recent_window into the empty pinned slot on both caches.
    for ([_]u32{ 70, 80, 90 }, 0..) |tok, i| {
        fillTestF16(&k, 1400 + i, 1.0);
        fillTestF16(&v, 1500 + i, 1.0);
        _ = cache.appendToken(tok, 0.2, &k, &v);
        _ = restored.appendToken(tok, 0.2, &k, &v);
    }
    const uni1 = [_]u32{50};
    const bi1 = [_]u32{ 40, 50 };
    const tri1 = [_]u32{ 30, 40, 50 };
    try std.testing.expect(cache.spill_guard.bloom.mayContainNgram(&uni1));
    try std.testing.expect(cache.spill_guard.bloom.mayContainNgram(&bi1));
    try std.testing.expect(cache.spill_guard.bloom.mayContainNgram(&tri1));
    try std.testing.expect(restored.spill_guard.bloom.mayContainNgram(&uni1));
    try std.testing.expect(restored.spill_guard.bloom.mayContainNgram(&bi1));
    try std.testing.expect(restored.spill_guard.bloom.mayContainNgram(&tri1));
    try std.testing.expectEqualSlices(u8, &cache.spill_guard.bloom.bits, &restored.spill_guard.bloom.bits);

    // Exercise the replacement branch (salience_cap == 1): promote a higher-salience token 51
    // from an early-style context (80, 90, 51) and verify its full unigram/bigram/trigram.
    var early_rep = try KvO1Cache.init(alloc, cfg);
    defer early_rep.deinit();
    const rep_seq = [_]struct { tok: u32, sal: f32 }{
        .{ .tok = 1, .sal = 0.1 }, // sink 0
        .{ .tok = 2, .sal = 0.1 }, // sink 1
        .{ .tok = 11, .sal = 5.0 }, // recent 0 (promoted first, empty-slot branch)
        .{ .tok = 31, .sal = 0.2 }, // recent 1
        .{ .tok = 41, .sal = 0.2 }, // recent 2
        .{ .tok = 51, .sal = 9.0 }, // recent 3 (promoted second, replacement branch; ngram=[31,41,51])
        .{ .tok = 71, .sal = 0.2 },
        .{ .tok = 72, .sal = 0.2 },
        .{ .tok = 73, .sal = 0.2 },
        .{ .tok = 74, .sal = 0.2 },
    };
    for (rep_seq, 0..) |entry, t| {
        fillTestF16(&k, 1600 + t, 1.0);
        fillTestF16(&v, 1700 + t, 1.0);
        _ = early_rep.appendToken(entry.tok, entry.sal, &k, &v);
    }
    const uni2 = [_]u32{51};
    const bi2 = [_]u32{ 41, 51 };
    const tri2 = [_]u32{ 31, 41, 51 };
    try std.testing.expect(early_rep.spill_guard.bloom.mayContainNgram(&uni2));
    try std.testing.expect(early_rep.spill_guard.bloom.mayContainNgram(&bi2));
    try std.testing.expect(early_rep.spill_guard.bloom.mayContainNgram(&tri2));
}

test "KirKvO1 snapshot rejects mismatches in behavior-affecting config fields" {
    const alloc = std.testing.allocator;
    const base_cfg = KvO1Config{
        .num_layers = 1,
        .num_kv_heads = 1,
        .head_dim_k = 32,
        .head_dim_v = 32,
        .sink_tokens = 2,
        .recent_window = 4,
        .salience_cap = 2,
    };
    var src = try KvO1Cache.init(alloc, base_cfg);
    defer src.deinit();
    var k: [32]u16 = undefined;
    var v: [32]u16 = undefined;
    fillTestF16(&k, 2100, 1.0);
    fillTestF16(&v, 2200, 1.0);
    _ = src.appendToken(42, 3.0, &k, &v);

    const prefix_hash: u64 = 0xABCD_1234_5678_EF01;
    const snap = try src.serializeSnapshot(alloc, prefix_hash, 1);
    defer alloc.free(snap);

    var drifted = [_]KvO1Config{ base_cfg, base_cfg, base_cfg, base_cfg, base_cfg, base_cfg, base_cfg, base_cfg, base_cfg, base_cfg, base_cfg, base_cfg, base_cfg, base_cfg, base_cfg };
    drifted[0].gamma = 0.99;
    drifted[1].eta = 0.25;
    drifted[2].trust_max_norm = 4.0;
    drifted[3].salience_pin_threshold = 2.5;
    drifted[4].spill_err_ratio_threshold = 0.70;
    drifted[5].spill_eviction_pressure_threshold = 0.60;
    drifted[6].spill_bloom_saturation_threshold = 0.80;
    drifted[7].spill_min_consecutive_high_err = 4;
    drifted[8].spill_err_ema_warmup = 32;
    drifted[9].eps = 1e-5;
    drifted[10].w_surprisal = 2.0;
    drifted[11].w_fork = 0.25;
    drifted[12].w_ext = 1.5;
    drifted[13].ema_alpha = 0.1;
    drifted[14].gate_logit = 1.0;

    for (drifted) |alt_cfg| {
        var dst = try KvO1Cache.init(alloc, alt_cfg);
        defer dst.deinit();
        try std.testing.expectError(error.SnapshotConfigMismatch, dst.deserializeSnapshot(snap, prefix_hash));
        try std.testing.expectEqual(@as(u64, 0), dst.total_tokens_seen);
    }
}

const MockKvO1Hal = struct {
    allocator: std.mem.Allocator,
    bufs: std.ArrayList([]align(16) u8) = .empty,
    next_handle: u64 = 1,
    fuse_calls: usize = 0,
    delta_calls: usize = 0,
    sal_calls: usize = 0,
    last_sal_flags: u32 = 0,
    last_fuse_args: FwQueryFuseArgs = .{},
    last_delta_args: FwDeltaArgs = .{},
    last_sal_args: SalienceArgs = .{},
    inject_non_finite_err: bool = false,
    inject_err_val: f32 = 0.0,
    inject_delta_tile_idx: ?usize = null,
    inject_delta_tile_err: f32 = 0.0,
    delta_tile_cursor: usize = 0,
    execute_oracle: bool = true,
    next_sig: usize = 0,
    sig_vals: [8]u64 = @splat(0),

    fn deinit(self: *MockKvO1Hal) void {
        for (self.bufs.items) |b| self.allocator.free(b);
        self.bufs.deinit(self.allocator);
    }

    fn dummyKernels() KvO1Kernels {
        const mk = struct {
            fn k(sym: u64) hal.KernelDesc {
                return .{
                    .module_idx = 0,
                    .symbol_ptr = sym,
                    .kernarg_size = 0,
                    .group_segment_size = 0,
                    .private_segment_size = 0,
                    .hidden_offset = null,
                };
            }
        }.k;
        return .{
            .salience_score = mk(1),
            .fw_delta_update = mk(2),
            .fw_query_fuse = mk(3),
            .fw_delta_update_kv_block = mk(4),
        };
    }

    fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
        return error.Unsupported;
    }
    fn deinitFn(_: *anyopaque) void {}
    fn allocMem(ctx: *anyopaque, dev: u32, size: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        const b = self.allocator.alignedAlloc(u8, .fromByteUnits(16), @max(size, 64)) catch return error.OutOfMemory;
        @memset(b, 0xAA);
        self.bufs.append(self.allocator, b) catch return error.OutOfMemory;
        const h = self.next_handle;
        self.next_handle += 1;
        return .{ .va = @intFromPtr(b.ptr), .size = size, .handle = h, .host_ptr = b.ptr, .kind = kind, .dev_idx = dev };
    }
    fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
        return error.Unsupported;
    }
    fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
    fn enablePeer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
        return error.Unsupported;
    }
    fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
        return error.Unsupported;
    }
    fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
        return error.Unsupported;
    }
    fn createQueue(_: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
        return .{ .dev_idx = dev, .idx = 1 };
    }
    fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
    fn submitKernel(ctx: *anyopaque, q: hal.QueueHandle, k: hal.KernelDesc, grid: [3]u32, block: [3]u32, lds: u32, args: []const u8, sig: ?*hal.Signal) hal.Error!void {
        return submitKernelEx(ctx, q, k, grid, block, lds, args, sig, .{});
    }
    fn submitKernelEx(ctx: *anyopaque, _: hal.QueueHandle, k: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, args: []const u8, sig: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        if (k.symbol_ptr == 1) {
            var a: SalienceArgs = undefined;
            @memcpy(std.mem.asBytes(&a), args);
            self.sal_calls += 1;
            self.last_sal_flags = a.flags;
            self.last_sal_args = a;
            if (self.execute_oracle) {
                const logits: [*]const f32 = @ptrFromInt(a.logits_va);
                const h_ema: ?*f32 = if (a.h_ema_va != 0) @ptrFromInt(a.h_ema_va) else null;
                const out_sal: [*]f32 = @ptrFromInt(a.out_salience_va);
                const out_surp: [*]f32 = @ptrFromInt(a.out_surprisal_va);
                const out_marg: [*]f32 = @ptrFromInt(a.out_margin_va);
                const out_top1: [*]u32 = @ptrFromInt(a.out_top1_id_va);
                const ro = (a.flags & SAL_FLAG_READ_ONLY_EMA) != 0 or a.n_rows != 1;
                for (0..a.n_rows) |r| {
                    const row = logits[r * a.logits_stride ..][0..a.vocab_size];
                    const tid_opt: ?u32 = if (a.target_ids_va != 0) @as([*]const u32, @ptrFromInt(a.target_ids_va))[r] else null;
                    const ext: f32 = if ((a.flags & SAL_FLAG_EXT_BOOST) != 0 and a.ext_boost_va != 0)
                        @as([*]const f32, @ptrFromInt(a.ext_boost_va))[r]
                    else
                        0.0;
                    const res = salienceScoreCpu(row, tid_opt, h_ema, ext, a.w_surprisal, a.w_fork, a.w_ext, a.ema_alpha, a.eps, ro);
                    out_sal[r] = res.salience;
                    out_surp[r] = res.surprisal;
                    out_marg[r] = res.margin;
                    out_top1[r] = res.top1_id;
                }
            }
        } else if (k.symbol_ptr == 2) {
            var a: FwDeltaArgs = undefined;
            @memcpy(std.mem.asBytes(&a), args);
            self.delta_calls += 1;
            self.last_delta_args = a;
            if (self.execute_oracle) {
                const k_p: [*]const u16 = @ptrFromInt(a.k_va);
                const v_p: [*]const u16 = @ptrFromInt(a.v_va);
                const s_p: [*]f32 = @ptrFromInt(a.state_s_va);
                const z_p: [*]f32 = @ptrFromInt(a.norm_z_va);
                const e_p: ?[*]f32 = if (a.err_ratio_va != 0) @ptrFromInt(a.err_ratio_va) else null;
                for (0..a.n_tokens) |t| {
                    for (0..a.n_kv_heads) |h| {
                        const th = t * a.n_kv_heads + h;
                        var er = fwDeltaUpdateSingleHeadCpu(
                            k_p[th * a.d_k ..][0..a.d_k],
                            v_p[th * a.d_v ..][0..a.d_v],
                            s_p[h * a.d_k * a.d_v ..][0 .. a.d_k * a.d_v],
                            z_p[h * a.d_k ..][0..a.d_k],
                            a.gamma,
                            a.eta,
                            a.trust_max_norm,
                            a.eps,
                        );
                        const cur_tile = self.delta_tile_cursor;
                        if (self.inject_delta_tile_idx) |target_tile| {
                            if (cur_tile == target_tile) {
                                er = self.inject_delta_tile_err;
                            } else {
                                er = 0.1;
                            }
                        } else if (self.inject_non_finite_err) {
                            er = std.math.nan(f32);
                        } else if (self.inject_err_val > 0.0) {
                            er = self.inject_err_val;
                        }
                        if (e_p) |ep| ep[th] = er;
                    }
                }
                self.delta_tile_cursor += 1;
            }
        } else if (k.symbol_ptr == 3) {
            var a: FwQueryFuseArgs = undefined;
            @memcpy(std.mem.asBytes(&a), args);
            self.fuse_calls += 1;
            self.last_fuse_args = a;
            if (self.execute_oracle) {
                const q_p: [*]const u16 = @ptrFromInt(a.q_va);
                const s_p: [*]const f32 = @ptrFromInt(a.state_s_va);
                const z_p: [*]const f32 = @ptrFromInt(a.norm_z_va);
                const exact_p: [*]const u16 = @ptrFromInt(a.exact_out_va);
                const fused_p: [*]u16 = @ptrFromInt(a.fused_out_va);
                const q_per_kv = a.n_q_heads / a.n_kv_heads;
                for (0..a.n_q_heads) |qh| {
                    const kvh = qh / q_per_kv;
                    fwQueryFuseSingleHeadCpu(
                        q_p[qh * a.d_k ..][0..a.d_k],
                        s_p[kvh * a.d_k * a.d_v ..][0 .. a.d_k * a.d_v],
                        z_p[kvh * a.d_k ..][0..a.d_k],
                        exact_p[qh * a.d_v ..][0..a.d_v],
                        fused_p[qh * a.d_v ..][0..a.d_v],
                        a.gate_logit,
                        a.eps,
                    );
                }
            }
        } else if (k.symbol_ptr == 4) {
            var a: FwDeltaKvBlockArgs = undefined;
            @memcpy(std.mem.asBytes(&a), args);
            self.delta_calls += 1;
            if (self.execute_oracle) {
                const k_rec_bytes: usize = if (a.kv_mode == KV_MODE_FP16) a.d_k * 2 else a.d_k + (a.d_k / 32) * 4;
                const v_rec_bytes: usize = if (a.kv_mode == KV_MODE_FP16) a.d_v * 2 else a.d_v + (a.d_v / 32) * 4;
                const pool_recs: usize = @as(usize, a.n_kv_heads) * a.block_size;
                const blk_bytes: usize = pool_recs * (k_rec_bytes + v_rec_bytes);
                const pool_len: usize = (@as(usize, a.block_idx) + 1) * blk_bytes;
                const pool_p: [*]const u8 = @ptrFromInt(a.kv_pool_va);
                const s_p: [*]f32 = @ptrFromInt(a.state_s_va);
                const z_p: [*]f32 = @ptrFromInt(a.norm_z_va);
                const s_len: usize = @as(usize, a.n_kv_heads) * a.d_k * a.d_v;
                const z_len: usize = @as(usize, a.n_kv_heads) * a.d_k;
                const e_len: usize = @as(usize, a.n_tokens) * a.n_kv_heads;
                const e_opt: ?[]f32 = if (a.err_ratio_va != 0) @as([*]f32, @ptrFromInt(a.err_ratio_va))[0..e_len] else null;
                fwDeltaUpdateKvBlockCpu(
                    pool_p[0..pool_len],
                    a.block_idx,
                    a.n_tokens,
                    a.block_size,
                    a.n_kv_heads,
                    a.d_k,
                    a.d_v,
                    a.kv_mode,
                    s_p[0..s_len],
                    z_p[0..z_len],
                    e_opt,
                    a.gamma,
                    a.eta,
                    a.trust_max_norm,
                    a.eps,
                );
                if (e_opt) |ep| {
                    if (self.inject_non_finite_err) {
                        @memset(ep, std.math.nan(f32));
                    } else if (self.inject_err_val > 0.0) {
                        @memset(ep, self.inject_err_val);
                    }
                }
            }
        }
        if (sig) |s| s.host_ptr.?.* = 0;
    }
    fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
    fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, sig: ?*hal.Signal) hal.Error!void {
        if (sig) |s| s.host_ptr.?.* = 0;
    }
    fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
    fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
        return true;
    }
    fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
    fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
    fn copyH2D(_: *anyopaque, buf: hal.GpuBuf, off: usize, src: []const u8) hal.Error!void {
        const dst: [*]u8 = @ptrFromInt(buf.va);
        @memcpy(dst[off .. off + src.len], src);
    }
    fn copyD2H(_: *anyopaque, dst: []u8, buf: hal.GpuBuf, off: usize) hal.Error!void {
        const src: [*]const u8 = @ptrFromInt(buf.va);
        @memcpy(dst, src[off .. off + dst.len]);
    }
    fn allocSignal(ctx: *anyopaque, _: u32) hal.Error!hal.Signal {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        const idx = self.next_sig;
        self.next_sig += 1;
        return .{ .handle_va = @intFromPtr(&self.sig_vals[idx]), .host_ptr = @ptrCast(&self.sig_vals[idx]) };
    }
    fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
    fn simdCount(_: *anyopaque, _: u32) u32 {
        return 144;
    }
    fn gfxTarget(_: *anyopaque, _: u32) u32 {
        return 100300;
    }
    fn beginGraph(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
    fn endGraph(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
    fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}

    const vtable = hal.DeviceHAL.VTable{
        .initDevices = initDevices,
        .deinit = deinitFn,
        .allocMem = allocMem,
        .importDmabuf = importDmabuf,
        .freeMem = freeMem,
        .enablePeerAccess = enablePeer,
        .loadHsaco = loadHsaco,
        .getKernel = getKernel,
        .createQueue = createQueue,
        .destroyQueue = destroyQueue,
        .submitKernel = submitKernel,
        .submitKernelEx = submitKernelEx,
        .flushQueue = flushQueue,
        .submitBarrier = submitBarrier,
        .waitSignal = waitSignal,
        .pollSignal = pollSignal,
        .submitCopyAsync = submitCopyAsync,
        .submitCopyBatchAsync = submitCopyBatchAsync,
        .copyH2D = copyH2D,
        .copyD2H = copyD2H,
        .allocSignal = allocSignal,
        .freeSignal = freeSignal,
        .simdCount = simdCount,
        .gfxTarget = gfxTarget,
        .beginGraphCapture = beginGraph,
        .endGraphCapture = endGraph,
        .replayGraph = replayGraph,
    };
};

test "KirKvO1 Phase 2 live runtime matches Phase 1 oracle, tiles deltas, and fails closed" {
    const alloc = std.testing.allocator;
    var mock = MockKvO1Hal{ .allocator = alloc };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockKvO1Hal.vtable };
    const q = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };

    const opts = KvO1EngineOptions{
        .mode = .active_fuse,
        .sink_tokens = 2,
        .recent_window = 4,
        .salience_cap = 2,
        .salience_pin_threshold = 1.0,
        .gamma = 1.0,
        .eta = 1.0,
        .trust_max_norm = 100.0,
        .gate_logit = -20.0,
        .spill_err_ratio_threshold = 0.85,
        .spill_min_consecutive_high_err = 2,
        .max_delta_chunk = 2,
        .max_logit_rows = 4,
    };
    const tracked = [_]usize{ 3, 7 };
    const est_bytes = try estimateDeviceBytes(opts, tracked.len, 1, 32, 32, 2);
    var rt = try KvO1Runtime.initFromKernels(
        alloc,
        dev,
        0,
        MockKvO1Hal.dummyKernels(),
        .device_cached,
        8,
        &tracked,
        1,
        32,
        32,
        2,
        opts,
    );
    defer rt.deinit();

    // Exact budget match and tracked-layer mapping (SWA layers map to null).
    try std.testing.expectEqual(est_bytes, @as(u64, rt.layout.total_bytes));
    try std.testing.expectEqual(@as(?usize, null), rt.trackedIndexForLayer(0));
    try std.testing.expectEqual(@as(?usize, 0), rt.trackedIndexForLayer(3));
    try std.testing.expectEqual(@as(?usize, 1), rt.trackedIndexForLayer(7));

    // Step 0: empty Tier 1 query fusion must pass exact_out through unchanged.
    var k: [32]u16 = undefined;
    var v: [32]u16 = undefined;
    var exact_out: [32]u16 = undefined;
    fillTestF16(&k, 101, 1.0);
    fillTestF16(&v, 202, 0.75);
    fillTestF16(&exact_out, 303, 0.5);
    const saved_exact = exact_out;
    try rt.submitQueryFuseRows(q, 0, 0, @intFromPtr(&k), @intFromPtr(&exact_out), @intFromPtr(&exact_out), 1, 1, .{ .barrier = true });
    try std.testing.expectEqualSlices(u16, &saved_exact, &exact_out);

    // Delta update writes (k, v) on layer 3; querying with q=k recalls v matching Phase 1 oracle.
    try rt.submitDeltaUpdateLayer(q, 0, 0, @intFromPtr(&k), @intFromPtr(&v), 1, .{ .barrier = true });
    var exact_zero: [32]u16 = @splat(0);
    try rt.submitQueryFuseRows(q, 0, 0, @intFromPtr(&k), @intFromPtr(&exact_zero), @intFromPtr(&exact_zero), 1, 1, .{ .barrier = true });
    for (0..32) |j| {
        const vh: f16 = @bitCast(v[j]);
        const fh: f16 = @bitCast(exact_zero[j]);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(vh)), @as(f32, @floatCast(fh)), 1e-2);
    }

    // Salience scoring clears READ_ONLY_EMA for n_rows=1 and sets it for n_rows>1.
    const logits_1 = [_]f32{ 5.0, 4.9, 0.0, 0.0 };
    try rt.submitScoreSalience(q, 0, @intFromPtr(&logits_1), 1, 4, 4, 0, 0, .{ .barrier = true });
    try std.testing.expectEqual(@as(u32, 0), mock.last_sal_flags & SAL_FLAG_READ_ONLY_EMA);
    const logits_2 = [_]f32{ 5.0, 4.9, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0 };
    try rt.submitScoreSalience(q, 0, @intFromPtr(&logits_2), 2, 4, 4, 0, 0, .{ .barrier = true });
    try std.testing.expectEqual(SAL_FLAG_READ_ONLY_EMA, mock.last_sal_flags & SAL_FLAG_READ_ONLY_EMA);

    // Tiling: n_tokens=5 with max_delta_chunk=2 dispatches 3 delta kernels without overflowing err_ratio.
    var k5: [5 * 32]u16 = undefined;
    var v5: [5 * 32]u16 = undefined;
    fillTestF16(&k5, 404, 1.0);
    fillTestF16(&v5, 505, 0.5);
    const before_dc = mock.delta_calls;
    try rt.submitDeltaUpdateLayer(q, 0, 1, @intFromPtr(&k5), @intFromPtr(&v5), 5, .{ .barrier = true });
    try std.testing.expectEqual(before_dc + 3, mock.delta_calls);

    // Non-finite error ratio must fail closed and escalate slot 0 while slot 1 stays active.
    mock.inject_non_finite_err = true;
    try rt.submitDeltaUpdateLayer(q, 0, 0, @intFromPtr(&k), @intFromPtr(&v), 1, .{ .barrier = true });
    mock.inject_non_finite_err = false;
    const esc0 = try rt.syncStepTelemetry(0, &.{42}, 1, 1);
    try std.testing.expectEqual(EscalationDecision.spill_to_pager, esc0.decision);
    try std.testing.expect(esc0.reason.high_residual_error);
    try std.testing.expect(!rt.isSlotActive(0));
    try std.testing.expect(rt.isSlotActive(1));

    // Once escalated, further query/delta/salience submits for slot 0 are bypassed cleanly.
    const fc_esc = mock.fuse_calls;
    const dc_esc = mock.delta_calls;
    const sc_esc = mock.sal_calls;
    try rt.submitQueryFuseRows(q, 0, 0, @intFromPtr(&k), @intFromPtr(&exact_zero), @intFromPtr(&exact_zero), 1, 1, .{ .barrier = true });
    try rt.submitDeltaUpdateLayer(q, 0, 0, @intFromPtr(&k), @intFromPtr(&v), 1, .{ .barrier = true });
    try rt.submitScoreSalience(q, 0, @intFromPtr(&logits_1), 1, 4, 4, 0, 0, .{ .barrier = true });
    try std.testing.expectEqual(fc_esc, mock.fuse_calls);
    try std.testing.expectEqual(dc_esc, mock.delta_calls);
    try std.testing.expectEqual(sc_esc, mock.sal_calls);

    // Snapshot save rejects escalated slot; resetSlot re-arms slot 0 cleanly.
    try std.testing.expectError(error.SlotEscalated, rt.saveSlotSnapshot(alloc, 0, 0xAAAA, 16));
    try rt.resetSlot(0);
    try std.testing.expect(rt.isSlotActive(0));
    const st = rt.stats();
    try std.testing.expectEqual(@as(usize, 2), st.active_o1_slots);
    try std.testing.expectEqual(@as(usize, 0), st.escalated_slots);
    try std.testing.expectEqual(@as(u64, 1), st.total_escalations);

    // Shadow observe mode runs delta/salience but never modifies exact_out.
    var rt_shadow = try KvO1Runtime.initFromKernels(
        alloc,
        dev,
        0,
        MockKvO1Hal.dummyKernels(),
        .device_cached,
        8,
        &tracked,
        1,
        32,
        32,
        1,
        .{ .mode = .shadow_observe, .sink_tokens = 2, .recent_window = 4, .salience_cap = 2 },
    );
    defer rt_shadow.deinit();
    const fc_sh = mock.fuse_calls;
    try rt_shadow.submitQueryFuseRows(q, 0, 0, @intFromPtr(&k), @intFromPtr(&exact_out), @intFromPtr(&exact_out), 1, 1, .{ .barrier = true });
    try std.testing.expectEqual(fc_sh, mock.fuse_calls);
    try std.testing.expectEqualSlices(u16, &saved_exact, &exact_out);
}

test "KirKvO1 Phase 2 snapshot store LRU, salt isolation, cross-restore, and QSA bridge" {
    const alloc = std.testing.allocator;
    var mock = MockKvO1Hal{ .allocator = alloc };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockKvO1Hal.vtable };
    const q = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };

    const opts = KvO1EngineOptions{
        .mode = .active_fuse,
        .sink_tokens = 2,
        .recent_window = 4,
        .salience_cap = 2,
        .gamma = 0.99,
        .eta = 0.5,
        .trust_max_norm = 4.0,
        .max_snapshot_entries = 2,
    };
    const tracked = [_]usize{3};
    var rt = try KvO1Runtime.initFromKernels(
        alloc,
        dev,
        0,
        MockKvO1Hal.dummyKernels(),
        .device_cached,
        4,
        &tracked,
        1,
        32,
        32,
        2,
        opts,
    );
    defer rt.deinit();

    // Salt isolation across modes and config drift.
    const cfg_a = try opts.toConfig(1, 1, 32, 32);
    var opts_b = opts;
    opts_b.eta = 0.25;
    const cfg_b = try opts_b.toConfig(1, 1, 32, 32);
    try std.testing.expectEqual(@as(u128, 7), mixCacheSalt(7, cfg_a, .off));
    try std.testing.expect(mixCacheSalt(7, cfg_a, .shadow_observe) != mixCacheSalt(7, cfg_a, .active_fuse));
    try std.testing.expect(mixCacheSalt(7, cfg_a, .active_fuse) != mixCacheSalt(7, cfg_b, .active_fuse));

    // Populate slot 0, save snapshot, restore into slot 1 AND into Phase 1 CPU KvO1Cache.
    var k: [32]u16 = undefined;
    var v: [32]u16 = undefined;
    fillTestF16(&k, 701, 1.0);
    fillTestF16(&v, 802, 0.5);
    try rt.submitDeltaUpdateLayer(q, 0, 0, @intFromPtr(&k), @intFromPtr(&v), 1, .{ .barrier = true });
    _ = try rt.syncStepTelemetry(0, &.{10}, 1, 0);

    var toks: [32]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    const salt = mixCacheSalt(0, cfg_a, .active_fuse);
    const ph = computePrefixHash(&toks, salt);
    const snap = try rt.saveSlotSnapshot(alloc, 0, ph, 32);
    defer alloc.free(snap);

    var cpu_cache = try KvO1Cache.init(alloc, cfg_a);
    defer cpu_cache.deinit();
    const cpu_meta = try cpu_cache.deserializeSnapshot(snap, ph);
    try std.testing.expectEqual(ph, cpu_meta.prefix_hash);
    try std.testing.expectEqual(@as(u64, 32), cpu_meta.prefix_len);
    try std.testing.expect(cpu_cache.fastWeightFrobNorm() > 0.0);

    const restored_meta = try rt.restoreSlotSnapshot(alloc, 1, snap, ph, null);
    try std.testing.expectEqual(@as(u64, 1), restored_meta.total_tokens_seen);
    try std.testing.expectError(error.SnapshotPrefixMismatch, rt.restoreSlotSnapshot(alloc, 1, snap, ph ^ 1, null));
    try std.testing.expectError(error.SnapshotPrefixMismatch, rt.restoreSlotSnapshot(alloc, 1, snap, ph, 32));

    // Bounded LRU SnapshotStore evicts oldest entry on cap overflow.
    var store = KvO1SnapshotStore.init(alloc, 2);
    defer store.deinit();
    try store.put(1, salt, snap);
    try store.put(2, salt, snap);
    try std.testing.expect(store.get(1, salt) != null); // refreshes key 1
    try store.put(3, salt, snap); // evicts key 2
    try std.testing.expectEqual(@as(usize, 2), store.count());
    try std.testing.expectEqual(@as(u64, 1), store.evictions);
    try std.testing.expect(store.get(2, salt) == null);
    try std.testing.expect(store.get(1, salt) != null);
    try std.testing.expect(store.get(3, salt) != null);

    // QSA external boost & budget math (zero double-counting Tier 0 vs QSA ring).
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), computeQsaExtBoost(16, 32, false, 1.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), computeQsaExtBoost(1, 32, true, 2.0), 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), computeQsaExtBoost(8, 32, false, 0.0));
    const qb = planQsaBudget(cfg_a, 1024 * 1024, 8 * 1024 * 1024);
    try std.testing.expectEqual(@as(u64, 1024 * 1024) + qb.kvo1_tier1_bytes + qb.kvo1_tier2_bytes, qb.total_vram_bytes);
    try std.testing.expect(qb.tier1_overhead_ratio > 0.0 and qb.tier1_overhead_ratio < 0.05);

    // Escalation action resolution.
    const stay = EscalationStatus{ .decision = .stay_o1, .reason = .{}, .eviction_pressure = 0, .err_ratio_ema = 0, .bloom_saturation = 0, .overflow_token_pos = null };
    const spill = EscalationStatus{ .decision = .spill_to_pager, .reason = .{ .high_residual_error = true }, .eviction_pressure = 0, .err_ratio_ema = 0.95, .bloom_saturation = 0, .overflow_token_pos = 10 };
    try std.testing.expectEqual(KvO1EscalationAction.stay_o1, resolveEscalationAction(stay, 0, 0, 10));
    try std.testing.expectEqual(KvO1EscalationAction.spill_to_pager, resolveEscalationAction(spill, 16, 0, 8));
    try std.testing.expectEqual(KvO1EscalationAction.evict_radix_and_spill, resolveEscalationAction(spill, 4, 6, 8));
    try std.testing.expectEqual(KvO1EscalationAction.reject_backpressure, resolveEscalationAction(spill, 4, 3, 8));

    // Invalid option validation fails closed.
    var bad_opts = opts;
    bad_opts.max_delta_chunk = 0;
    try std.testing.expectError(error.InvalidConfig, bad_opts.validate());
    var bad_tiles = opts;
    bad_tiles.max_delta_tiles = 0;
    try std.testing.expectError(error.InvalidConfig, bad_tiles.validate());

    // findLongestAligned probes downward to exact block boundary with single hit/miss accounting.
    var align_store = KvO1SnapshotStore.init(alloc, 4);
    defer align_store.deinit();
    var p48: [48]u32 = undefined;
    for (&p48, 0..) |*t, i| t.* = @intCast(i + 100);
    const ph32 = computePrefixHash(p48[0..32], salt);
    const snap32 = try rt.saveSlotSnapshot(alloc, 0, ph32, 32);
    defer alloc.free(snap32);
    try align_store.put(ph32, salt, snap32);
    const hit = align_store.findLongestAligned(&p48, 47, salt) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 32), hit.prefix_len);
    try std.testing.expectEqual(ph32, hit.prefix_hash);
    try std.testing.expectEqual(@as(u64, 1), align_store.hits);
    try std.testing.expectEqual(@as(u64, 0), align_store.misses);
    try std.testing.expect(align_store.findLongestAligned(&p48, 15, salt) == null);
    try std.testing.expectEqual(@as(u64, 1), align_store.misses);
}

test "KirKvO1 Phase 2 multi-tile delta preserves earlier high/NaN residual and counts graph replays" {
    const alloc = std.testing.allocator;
    var mock = MockKvO1Hal{ .allocator = alloc };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockKvO1Hal.vtable };
    const q = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };

    const base_opts = KvO1EngineOptions{
        .mode = .active_fuse,
        .sink_tokens = 2,
        .recent_window = 4,
        .salience_cap = 2,
        .max_delta_chunk = 2,
        .max_delta_tiles = 3,
        .spill_err_ratio_threshold = 0.85,
        .spill_min_consecutive_high_err = 1,
    };
    const bumped = base_opts.withMinDeltaTokens(9);
    try std.testing.expectEqual(@as(u32, 5), bumped.max_delta_tiles);

    const tracked = [_]usize{ 1, 3 };
    var rt = try KvO1Runtime.initFromKernels(
        alloc,
        dev,
        0,
        MockKvO1Hal.dummyKernels(),
        .device_cached,
        4,
        &tracked,
        1,
        32,
        32,
        2,
        base_opts,
    );
    defer rt.deinit();

    // Exceeding max_delta_chunk * max_delta_tiles (2 * 3 = 6) fails closed instead of overwriting.
    var k7: [7 * 32]u16 = undefined;
    var v7: [7 * 32]u16 = undefined;
    fillTestF16(&k7, 111, 1.0);
    fillTestF16(&v7, 222, 0.5);
    try std.testing.expectError(error.DeltaTokensExceedTelemetryCap, rt.submitDeltaUpdateLayer(q, 0, 0, @intFromPtr(&k7), @intFromPtr(&v7), 7, .{ .barrier = true }));
    try std.testing.expectError(error.DeltaTokensExceedTelemetryCap, rt.syncStepTelemetry(0, &.{ 1, 2, 3, 4, 5, 6, 7 }, 7, 0));

    // High residual in tile 0 (0.95) must still escalate even when tiles 1 and 2 are clean (0.10).
    mock.delta_tile_cursor = 0;
    mock.inject_delta_tile_idx = 0;
    mock.inject_delta_tile_err = 0.95;
    try rt.submitDeltaUpdateLayer(q, 0, 0, @intFromPtr(&k7), @intFromPtr(&v7), 5, .{ .barrier = true });
    mock.inject_delta_tile_idx = null;
    const esc_hi = try rt.syncStepTelemetry(0, &.{ 1, 2, 3, 4, 5 }, 5, 0);
    try std.testing.expectEqual(EscalationDecision.spill_to_pager, esc_hi.decision);
    try std.testing.expect(esc_hi.reason.high_residual_error);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), rt.last_max_err_ratio, 1e-5);
    try std.testing.expect(!rt.isSlotActive(0));

    // NaN in tile 0 must still escalate slot 1 even when tiles 1 and 2 are clean (0.10).
    mock.delta_tile_cursor = 0;
    mock.inject_delta_tile_idx = 0;
    mock.inject_delta_tile_err = std.math.nan(f32);
    try rt.submitDeltaUpdateLayer(q, 1, 0, @intFromPtr(&k7), @intFromPtr(&v7), 5, .{ .barrier = true });
    mock.inject_delta_tile_idx = null;
    const esc_nan = try rt.syncStepTelemetry(1, &.{ 1, 2, 3, 4, 5 }, 5, 0);
    try std.testing.expectEqual(EscalationDecision.spill_to_pager, esc_nan.decision);
    try std.testing.expect(esc_nan.reason.high_residual_error);
    try std.testing.expect(!rt.isSlotActive(1));

    // Graph replay accounting increments fuse/delta/salience counters accurately per mode.
    try rt.resetSlot(0);
    const before = rt.stats();
    rt.recordGraphReplay(.off, 1, true);
    try std.testing.expectEqual(before.total_query_fuses, rt.stats().total_query_fuses);
    try std.testing.expectEqual(before.total_delta_updates, rt.stats().total_delta_updates);
    try std.testing.expectEqual(before.total_salience_scores, rt.stats().total_salience_scores);

    rt.recordGraphReplay(.active_fuse, 1, true);
    rt.recordGraphReplay(.active_fuse, 1, true);
    try std.testing.expectEqual(before.total_query_fuses + 4, rt.stats().total_query_fuses); // 2 layers * 1 row * 2 replays
    try std.testing.expectEqual(before.total_delta_updates + 4, rt.stats().total_delta_updates); // 2 layers * 1 tile * 2 replays
    try std.testing.expectEqual(before.total_salience_scores + 2, rt.stats().total_salience_scores);

    rt.recordGraphReplay(.shadow_observe, 5, false); // 3 delta tiles * 2 layers, zero fuses (no prefill fuse)
    try std.testing.expectEqual(before.total_query_fuses + 4, rt.stats().total_query_fuses);
    try std.testing.expectEqual(before.total_delta_updates + 10, rt.stats().total_delta_updates);
    try std.testing.expectEqual(before.total_salience_scores + 2, rt.stats().total_salience_scores);

    // Interleaved multi-row prefill fusion must match token-by-token decoding bit-for-bit
    // and preserve each row's residual in its disjoint (tile_idx, row_in_tile) slot.
    var pf_opts = base_opts;
    pf_opts.fuse_during_prefill = true;
    pf_opts.spill_min_consecutive_high_err = 99;
    pf_opts.spill_err_ema_warmup = 99;
    var rt_inter = try KvO1Runtime.initFromKernels(
        alloc,
        dev,
        0,
        MockKvO1Hal.dummyKernels(),
        .device_cached,
        4,
        &tracked,
        1,
        32,
        32,
        2,
        pf_opts,
    );
    defer rt_inter.deinit();

    var q_rows: [5 * 32]u16 = undefined;
    var k_rows: [5 * 32]u16 = undefined;
    var v_rows: [5 * 32]u16 = undefined;
    var exact_inter: [5 * 32]u16 = undefined;
    var exact_seq: [5 * 32]u16 = undefined;
    fillTestF16(&q_rows, 301, 1.0);
    fillTestF16(&k_rows, 401, 1.0);
    fillTestF16(&v_rows, 501, 0.75);
    fillTestF16(&exact_inter, 601, 0.5);
    exact_seq = exact_inter;

    // Slot 0: single interleaved multi-row call.
    mock.delta_tile_cursor = 0;
    try rt_inter.submitFusedDeltaRows(
        q,
        0,
        0,
        @intFromPtr(&q_rows),
        @intFromPtr(&k_rows),
        @intFromPtr(&v_rows),
        @intFromPtr(&exact_inter),
        @intFromPtr(&exact_inter),
        5,
        1,
        .{ .barrier = true },
    );

    // Slot 1: explicit token-by-token reference loop.
    for (0..5) |r| {
        try rt_inter.submitQueryFuseRows(
            q,
            1,
            0,
            @intFromPtr(&q_rows[r * 32]),
            @intFromPtr(&exact_seq[r * 32]),
            @intFromPtr(&exact_seq[r * 32]),
            1,
            1,
            .{ .barrier = true },
        );
        try rt_inter.submitDeltaUpdateLayer(
            q,
            1,
            0,
            @intFromPtr(&k_rows[r * 32]),
            @intFromPtr(&v_rows[r * 32]),
            1,
            .{ .barrier = true },
        );
    }
    try std.testing.expectEqualSlices(u16, &exact_seq, &exact_inter);

    // Replay accounting for interleaved active_fuse counts 1 delta launch per row per layer.
    const st_pre = rt_inter.stats();
    rt_inter.recordGraphReplay(.active_fuse, 5, true);
    try std.testing.expectEqual(st_pre.total_query_fuses + 10, rt_inter.stats().total_query_fuses); // 2 layers * 5 rows
    try std.testing.expectEqual(st_pre.total_delta_updates + 10, rt_inter.stats().total_delta_updates); // 2 layers * 5 interleaved deltas
    try std.testing.expectEqual(st_pre.total_salience_scores + 1, rt_inter.stats().total_salience_scores);

    // Verify high residual in row 0 (tile 0, row 0) still escalates when rows 1..4 are clean.
    try rt_inter.resetSlot(0);
    rt_inter.cfg.spill_min_consecutive_high_err = 1;
    mock.delta_tile_cursor = 0;
    mock.inject_delta_tile_idx = 0;
    mock.inject_delta_tile_err = 0.96;
    try rt_inter.submitFusedDeltaRows(
        q,
        0,
        0,
        @intFromPtr(&q_rows),
        @intFromPtr(&k_rows),
        @intFromPtr(&v_rows),
        @intFromPtr(&exact_inter),
        @intFromPtr(&exact_inter),
        5,
        1,
        .{ .barrier = true },
    );
    mock.inject_delta_tile_idx = null;
    const esc_inter = try rt_inter.syncStepTelemetry(0, &.{ 1, 2, 3, 4, 5 }, 5, 0);
    try std.testing.expectEqual(EscalationDecision.spill_to_pager, esc_inter.decision);
    try std.testing.expect(esc_inter.reason.high_residual_error);
}

test "KirKvO1 Phase 3 FwDeltaKvBlockArgs, affine INT8_PER32, fromBudget, and 262K Tier0 tracker" {
    const alloc = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(FwDeltaKvBlockArgs));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(FwDeltaKvBlockArgs, "kv_pool_va"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(FwDeltaKvBlockArgs, "v_pool_va"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(FwDeltaKvBlockArgs, "block_idx"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(FwDeltaKvBlockArgs, "kv_mode"));
    try std.testing.expectEqual(@as(usize, 84), @offsetOf(FwDeltaKvBlockArgs, "flags"));

    // fromBudget enforces min 256 tokens, rounds to 16-token blocks, and splits cleanly.
    const ob_min = KvO1EngineOptions.fromBudget(.active_fuse, 64);
    try std.testing.expectEqual(@as(u32, 256), ob_min.tier0_budget_tokens);
    const sp_min = ob_min.tier0BlockSplit();
    try std.testing.expectEqual(@as(u32, 16), sp_min.total_blocks);
    try std.testing.expectEqual(@as(u32, 4), sp_min.sink_blocks);
    try std.testing.expectEqual(@as(u32, 4), sp_min.pinned_blocks);
    try std.testing.expectEqual(@as(u32, 8), sp_min.window_blocks);

    const ob_round = KvO1EngineOptions.fromBudget(.active_fuse, 300);
    try std.testing.expectEqual(@as(u32, 304), ob_round.tier0_budget_tokens);
    const sp_4k = KvO1EngineOptions.fromBudget(.active_fuse, 4096).tier0BlockSplit();
    try std.testing.expectEqual(@as(u32, 256), sp_4k.total_blocks);
    try std.testing.expectEqual(@as(u32, 4), sp_4k.sink_blocks);
    try std.testing.expectEqual(@as(u32, 64), sp_4k.pinned_blocks);
    try std.testing.expectEqual(@as(u32, 188), sp_4k.window_blocks);

    // Affine f16 scale+zero INT8_PER32 matches glimmer_ops layout (144 B for d=128).
    var src128: [128]u16 = undefined;
    fillTestF16(&src128, 888, 1.5);
    var rec144: [144]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 144), kv_pager.headRecordBytes(.int8_per32, 128));
    quantizeInt8Per32AffineF16(&src128, &rec144);
    var deq128: [128]f32 = undefined;
    dequantizeInt8Per32AffineF16(&rec144, &deq128);
    for (0..128) |j| {
        const ref: f32 = @floatCast(@as(f16, @bitCast(src128[j])));
        try std.testing.expectApproxEqAbs(ref, deq128[j], 2e-2);
    }

    // KvO1Tier0Tracker: zero eviction before budget, min-heap invariant, needle retention over 262K.
    var tracker = try KvO1Tier0Tracker.init(alloc, sp_min, 4);
    defer tracker.deinit();
    const needle_pos: u64 = 5000 * 16 + 7;
    const late_needle_pos: u64 = 12000 * 16 + 3;
    for (0..262_144) |pos| {
        const sal: f32 = if (pos == needle_pos) 9.0 else if (pos == late_needle_pos) 12.0 else 0.2;
        const ext: f32 = if (pos == needle_pos) 1.5 else 0.0;
        tracker.advanceTokenEx(pos, sal, ext);
        if (pos < 256) {
            try std.testing.expect(!tracker.shouldEvict());
            try std.testing.expectEqual(@as(u32, @intCast(pos + 1)), tracker.activeLogicalTokens());
        }
        while (tracker.planEviction(1.5)) |plan| {
            try std.testing.expect(plan.victim_lb >= sp_min.sink_blocks);
            tracker.commitEviction(plan);
            try std.testing.expect(tracker.verifyHeapInvariant());
        }
        try std.testing.expect(tracker.activeLogicalTokens() < 256 + KV_BLOCK_SIZE);
        if ((pos + 1) % KV_BLOCK_SIZE == 0) {
            try std.testing.expect(tracker.activeLogicalTokens() <= 256);
        }
    }
    try std.testing.expect(tracker.containsTokenPos(0)); // sink retained
    try std.testing.expect(tracker.containsTokenPos(needle_pos)); // pinned needle retained
    try std.testing.expect(tracker.containsTokenPos(late_needle_pos)); // later stronger needle retained
    try std.testing.expect(tracker.containsTokenPos(262_143)); // recent window retained
    try std.testing.expect(tracker.evicted_blocks == (262_144 / 16) - 16);

    // Runtime submitDeltaUpdateKvBlock parity vs fwDeltaUpdateSingleHeadCpu (FP16) & fail-closed telemetry.
    var mock = MockKvO1Hal{ .allocator = alloc };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockKvO1Hal.vtable };
    const q = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };
    const opts = KvO1EngineOptions.fromBudget(.active_fuse, 256);
    const tracked = [_]usize{3};
    var rt = try KvO1Runtime.initFromKernels(alloc, dev, 0, MockKvO1Hal.dummyKernels(), .device_cached, 4, &tracked, 2, 128, 128, 1, opts);
    defer rt.deinit();

    const blk_bytes = kv_pager.bytesPerBlock(.fp16, 2, 128, KV_BLOCK_SIZE);
    const pool = try alloc.alloc(u8, 2 * blk_bytes);
    defer alloc.free(pool);
    @memset(pool, 0);
    const pool_recs: usize = 2 * KV_BLOCK_SIZE;
    const k_stride: usize = pool_recs * 128 * 2;
    var k_ref_all: [2 * 16 * 128]u16 = undefined;
    var v_ref_all: [2 * 16 * 128]u16 = undefined;
    for (0..2) |h| {
        for (0..16) |t| {
            const idx = (h * 16 + t) * 128;
            fillTestF16(k_ref_all[idx..][0..128], 3000 + h * 100 + t, 1.0);
            fillTestF16(v_ref_all[idx..][0..128], 4000 + h * 100 + t, 0.75);
            const dst_k = blk_bytes + (h * 16 + t) * 128 * 2;
            const dst_v = dst_k + k_stride;
            @memcpy(pool[dst_k .. dst_k + 256], std.mem.sliceAsBytes(k_ref_all[idx..][0..128]));
            @memcpy(pool[dst_v .. dst_v + 256], std.mem.sliceAsBytes(v_ref_all[idx..][0..128]));
        }
    }
    var s_cpu = try alloc.alloc(f32, 2 * 128 * 128);
    defer alloc.free(s_cpu);
    var z_cpu = try alloc.alloc(f32, 2 * 128);
    defer alloc.free(z_cpu);
    @memset(s_cpu, 0.0);
    @memset(z_cpu, 0.0);
    for (0..2) |h| {
        for (0..16) |t| {
            const idx = (h * 16 + t) * 128;
            _ = fwDeltaUpdateSingleHeadCpu(
                k_ref_all[idx..][0..128],
                v_ref_all[idx..][0..128],
                s_cpu[h * 128 * 128 ..][0 .. 128 * 128],
                z_cpu[h * 128 ..][0..128],
                opts.gamma,
                opts.eta,
                opts.trust_max_norm,
                opts.eps,
            );
        }
    }

    try rt.submitDeltaUpdateKvBlock(q, 0, 0, @intFromPtr(pool.ptr), 1, 16, KV_BLOCK_SIZE, KV_MODE_FP16, 0, .{ .barrier = true });
    const s_gpu = try alloc.alloc(f32, 2 * 128 * 128);
    defer alloc.free(s_gpu);
    const z_gpu = try alloc.alloc(f32, 2 * 128);
    defer alloc.free(z_gpu);
    try dev.copyD2H(std.mem.sliceAsBytes(s_gpu), rt.dev_buf, rt.layout.state_s_off);
    try dev.copyD2H(std.mem.sliceAsBytes(z_gpu), rt.dev_buf, rt.layout.norm_z_off);
    for (s_cpu, s_gpu) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
    for (z_cpu, z_gpu) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);

    const esc_ok = try rt.syncEvictionTelemetry(0, 0, 16, 0);
    try std.testing.expectEqual(EscalationDecision.stay_o1, esc_ok.decision);
    try std.testing.expect(rt.isSlotActive(0));

    // Zero-double-counting exact parity for pos < tier0_budget:
    // while completedBlocks() <= 16 (pos 0..270), zero blocks evict so S == 0, z == 0,
    // and submitQueryFuseRows returns exact_out bit-for-bit identically.
    try rt.resetSlot(0);
    var q_test: [2 * 128]u16 = undefined;
    var exact_test: [2 * 128]u16 = undefined;
    fillTestF16(&q_test, 5111, 1.0);
    fillTestF16(&exact_test, 5222, 0.5);
    const exact_saved = exact_test;
    const dc_zero = mock.delta_calls;
    for (0..256) |p| {
        rt.slots[0].tier0.?.advanceToken(p, 0.5);
        try std.testing.expect(rt.slots[0].tier0.?.planEviction(rt.cfg.salience_pin_threshold) == null);
    }
    try rt.submitQueryFuseRows(q, 0, 0, @intFromPtr(&q_test), @intFromPtr(&exact_test), @intFromPtr(&exact_test), 1, 2, .{ .barrier = true });
    try std.testing.expectEqualSlices(u16, &exact_saved, &exact_test);
    try std.testing.expectEqual(dc_zero, mock.delta_calls);

    // replay accounting with tier0_eviction_mode does NOT count per-token delta updates.
    const st_before = rt.stats();
    rt.recordGraphReplayEx(.active_fuse, 1, true, true);
    try std.testing.expectEqual(st_before.total_query_fuses + 1, rt.stats().total_query_fuses);
    try std.testing.expectEqual(st_before.total_delta_updates, rt.stats().total_delta_updates);
    try std.testing.expectEqual(st_before.total_salience_scores + 1, rt.stats().total_salience_scores);

    // Non-finite eviction telemetry escalates slot 0 cleanly.
    mock.inject_non_finite_err = true;
    try rt.submitDeltaUpdateKvBlock(q, 0, 0, @intFromPtr(pool.ptr), 1, 16, KV_BLOCK_SIZE, KV_MODE_FP16, 0, .{ .barrier = true });
    mock.inject_non_finite_err = false;
    const esc_bad = try rt.syncEvictionTelemetry(0, 64, 16, 0);
    try std.testing.expectEqual(EscalationDecision.spill_to_pager, esc_bad.decision);
    try std.testing.expect(esc_bad.reason.high_residual_error);
    try std.testing.expect(!rt.isSlotActive(0));
}

test "KirKvO1 Phase 3 escalated slots spill into reserve then drop bounded without OutOfMemory" {
    const alloc = std.testing.allocator;
    const cases = [_]u32{ 0, 2 };
    for (cases) |reserve_blks| {
        var mock = MockKvO1Hal{ .allocator = alloc };
        defer mock.deinit();
        const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockKvO1Hal.vtable };
        const q = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };

        var opts = KvO1EngineOptions.fromBudget(.active_fuse, 256); // 16 blocks: sink=4, pinned=4, window=8
        opts.tier0_reserve_blocks = reserve_blks;
        const max_chunk: u32 = 32; // 2-block chunk headroom
        const per_seq_blks: usize = opts.perSeqTier0Blocks(max_chunk); // 16 + 2 + 2 + reserve
        const tracked = [_]usize{1};
        const specs = [_]kv_pager.KvLayerSpec{ .{ .window = 2048 }, .{ .window = 0 } };
        var pager = try kv_pager.KvPager.init(alloc, null, null, .fp16, &specs, 1, per_seq_blks, per_seq_blks * KV_BLOCK_SIZE, 2, 128);
        defer pager.deinit();

        var rt = try KvO1Runtime.initFromKernels(alloc, dev, 0, MockKvO1Hal.dummyKernels(), .device_cached, 2, &tracked, 2, 128, 128, 1, opts);
        defer rt.deinit();

        const blk_bytes = kv_pager.bytesPerBlock(.fp16, 2, 128, KV_BLOCK_SIZE);
        const pool = try alloc.alloc(u8, blk_bytes);
        defer alloc.free(pool);
        @memset(pool, 0);

        const needle_pos: usize = 5 * KV_BLOCK_SIZE + 3; // inside pinned block after fill
        const total_stream_tokens: usize = (per_seq_blks + 16) * KV_BLOCK_SIZE; // far past budget + headroom + reserve
        var escalated_at_tok: ?usize = null;
        var delta_at_escalation: u64 = 0;

        for (0..total_stream_tokens) |pos| {
            const logical_pos = rt.activeLogicalTokens(0);
            _ = try pager.ensureSlot(0, 1, logical_pos);
            const sal: f32 = if (pos == needle_pos) 10.0 else 0.2;
            rt.slots[0].tier0.?.advanceToken(pos, sal);

            if (rt.isSlotActive(0)) {
                if (rt.slots[0].tier0.?.planEviction(rt.cfg.salience_pin_threshold)) |plan| {
                    // Inject non-finite residual on the very first eviction to trigger .spill_to_pager.
                    mock.inject_non_finite_err = true;
                    try rt.submitDeltaUpdateKvBlock(q, 0, 0, @intFromPtr(pool.ptr), 0, KV_BLOCK_SIZE, KV_BLOCK_SIZE, KV_MODE_FP16, 0, .{ .barrier = true });
                    mock.inject_non_finite_err = false;
                    const esc = try rt.syncEvictionTelemetry(0, plan.victim_first_token_pos, KV_BLOCK_SIZE, 0);
                    try std.testing.expectEqual(EscalationDecision.spill_to_pager, esc.decision);
                    escalated_at_tok = pos;
                    delta_at_escalation = rt.stats().total_delta_updates;
                }
            }
            // Post-escalation fallback must retain up to reserve_blks and then drop without fusing or OOM.
            _ = try rt.dropEscalatedOverflow(&pager, 0);
            try std.testing.expect(rt.slots[0].tier0.?.completedBlocks() <= 16 + reserve_blks);
            try std.testing.expect(rt.slots[0].tier0.?.verifyHeapInvariant());
        }

        try std.testing.expect(escalated_at_tok != null);
        const st = rt.stats();
        // Tier 1 delta updates freeze immediately upon escalation (no corrupted fusion on drops).
        try std.testing.expectEqual(delta_at_escalation, st.total_delta_updates);
        try std.testing.expectEqual(@as(u64, 0), st.tier0_evicted_blocks);
        try std.testing.expectEqual(@as(u64, reserve_blks), st.tier0_spill_blocks_used);
        try std.testing.expectEqual(@as(u32, 0), rt.slots[0].tier0.?.spillBlocksRemaining(reserve_blks));
        const expected_dropped: u64 = (total_stream_tokens / KV_BLOCK_SIZE) - (16 + @as(u64, reserve_blks));
        try std.testing.expectEqual(expected_dropped, st.tier0_dropped_blocks);
        try std.testing.expectEqual((16 + reserve_blks) * @as(u32, KV_BLOCK_SIZE), st.tier0_active_tokens);
        // Sinks, pinned needle, and tail block remain intact throughout post-escalation streaming.
        try std.testing.expect(rt.slots[0].tier0.?.containsTokenPos(0));
        try std.testing.expect(rt.slots[0].tier0.?.containsTokenPos(needle_pos));
        try std.testing.expect(rt.slots[0].tier0.?.containsTokenPos(total_stream_tokens - 1));
    }
}

test "KirKvO1 batched shadow disjoint err_ratio slices isolate concurrent slot escalation" {
    const alloc = std.testing.allocator;
    var mock = MockKvO1Hal{ .allocator = alloc };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockKvO1Hal.vtable };
    const q = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };

    const tracked = [_]usize{0};
    var opts = KvO1EngineOptions.fromBudget(.shadow_observe, 256);
    opts.max_delta_chunk = 8;
    var rt = try KvO1Runtime.initFromKernels(alloc, dev, 0, MockKvO1Hal.dummyKernels(), .device_cached, 1, &tracked, 1, 128, 128, 2, opts);
    defer rt.deinit();

    var kv_dummy: [128]u16 = @splat(0);
    try rt.submitDeltaUpdateLayerSlice(q, 0, 0, @intFromPtr(&kv_dummy), @intFromPtr(&kv_dummy), 1, 0, .{ .barrier = true });
    try rt.submitDeltaUpdateLayerSlice(q, 1, 0, @intFromPtr(&kv_dummy), @intFromPtr(&kv_dummy), 1, 1, .{ .barrier = true });
    try std.testing.expectEqual(@as(u64, 2), rt.stats().total_delta_updates);
    try std.testing.expectError(
        error.DeltaTokensExceedTelemetryCap,
        rt.submitDeltaUpdateLayerSlice(q, 1, 0, @intFromPtr(&kv_dummy), @intFromPtr(&kv_dummy), 2, 7, .{ .barrier = true }),
    );

    // Inject a bad err_ratio strictly into slot 1's slice (offset 1); slot 0 (offset 0) stays healthy.
    const bad_err: [1]f32 = .{std.math.nan(f32)};
    const err_off_1 = rt.layout.err_ratio_off + @sizeOf(f32);
    try dev.copyH2D(rt.dev_buf, err_off_1, std.mem.sliceAsBytes(&bad_err));

    try rt.applyAggregatedSalience(0, 1.2, 0.8, 0.4, 7, 0.5);
    try rt.applyAggregatedSalience(1, 0.3, 0.2, 1.1, 9, 0.4);
    const t0 = [_]u32{42};
    const t1 = [_]u32{99};
    const s0 = try rt.syncErrRatioSlice(0, &t0, 0, 1, true);
    const s1 = try rt.syncErrRatioSlice(1, &t1, 1, 1, true);
    try std.testing.expectEqual(EscalationDecision.stay_o1, s0.decision);
    try std.testing.expect(rt.isSlotActive(0));
    try std.testing.expectEqual(EscalationDecision.spill_to_pager, s1.decision);
    try std.testing.expect(!rt.isSlotActive(1));
    try std.testing.expectEqual(@as(u64, 2), rt.stats().total_tokens_observed);
}

test "KirKvO1 planar symmetric INT8 and separate v_pool_va match Mistral-5 DSA layout byte-for-byte" {
    const alloc = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(FwDeltaKvBlockArgs));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(FwDeltaKvBlockArgs, "v_pool_va"));

    const d: usize = 256;
    const bs: usize = KV_BLOCK_SIZE; // 16
    const n_grp: usize = d / 32; // 8
    const data_bytes: usize = bs * d; // 4096
    const sc_bytes: usize = bs * n_grp * 2; // 256
    const blk_stride: usize = data_bytes + sc_bytes; // 4352 == 256 * 17 == m5_kv_i8_blk_stride(256)
    try std.testing.expectEqual(@as(usize, d * 17), blk_stride);

    const n_blks: usize = 3;
    const blk_idx: u32 = 1;
    const k_sep = try alloc.alloc(u8, n_blks * blk_stride);
    defer alloc.free(k_sep);
    const v_sep = try alloc.alloc(u8, n_blks * blk_stride);
    defer alloc.free(v_sep);
    const kv_interleaved = try alloc.alloc(u8, n_blks * blk_stride * 2);
    defer alloc.free(kv_interleaved);
    @memset(k_sep, 0xA5);
    @memset(v_sep, 0x5A);
    @memset(kv_interleaved, 0x3C);

    var prng = std.Random.DefaultPrng.init(0xC0DE_5151_ABCD_1234);
    const rand = prng.random();
    var k_f16: [d]u16 = undefined;
    var v_f16: [d]u16 = undefined;
    const n_tok: usize = 11;

    // Populate block `blk_idx` identically in separate K/V pools (non-streaming) and interleaved [K|V] (streaming).
    const k_base = @as(usize, blk_idx) * blk_stride;
    const v_base = @as(usize, blk_idx) * blk_stride;
    const kv_base = @as(usize, blk_idx) * blk_stride * 2;
    for (0..n_tok) |t| {
        for (&k_f16) |*x| x.* = @bitCast(@as(f16, @floatCast(rand.float(f32) * 4.0 - 2.0)));
        for (&v_f16) |*x| x.* = @bitCast(@as(f16, @floatCast(rand.float(f32) * 3.0 - 1.5)));
        quantizeInt8PlanarSymF16(
            &k_f16,
            k_sep[k_base + t * d ..][0..d],
            k_sep[k_base + data_bytes + t * n_grp * 2 ..][0 .. n_grp * 2],
        );
        quantizeInt8PlanarSymF16(
            &v_f16,
            v_sep[v_base + t * d ..][0..d],
            v_sep[v_base + data_bytes + t * n_grp * 2 ..][0 .. n_grp * 2],
        );
    }
    // Verify byte-exact copy matches mistral5_ops.hip:1132-1158 offsets directly.
    @memcpy(kv_interleaved[kv_base..][0..blk_stride], k_sep[k_base..][0..blk_stride]);
    @memcpy(kv_interleaved[kv_base + blk_stride ..][0..blk_stride], v_sep[v_base..][0..blk_stride]);

    // Check dequantization matches inline mistral5_ops.hip formula (`int8(q) * f16(sc)`).
    var k_deq: [d]f32 = undefined;
    dequantizeInt8PlanarSymF16(
        k_sep[k_base..][0..d],
        k_sep[k_base + data_bytes ..][0 .. n_grp * 2],
        &k_deq,
    );
    for (0..d) |i| {
        const qv: i8 = @bitCast(k_sep[k_base + i]);
        const sc_u16 = std.mem.readInt(u16, k_sep[k_base + data_bytes + (i >> 5) * 2 ..][0..2], .little);
        const expected: f32 = @as(f32, @floatFromInt(qv)) * @as(f32, @floatCast(@as(f16, @bitCast(sc_u16))));
        try std.testing.expectEqual(expected, k_deq[i]);
    }

    const s_sep = try alloc.alloc(f32, d * d);
    defer alloc.free(s_sep);
    const z_sep = try alloc.alloc(f32, d);
    defer alloc.free(z_sep);
    const er_sep = try alloc.alloc(f32, n_tok);
    defer alloc.free(er_sep);
    const s_int = try alloc.alloc(f32, d * d);
    defer alloc.free(s_int);
    const z_int = try alloc.alloc(f32, d);
    defer alloc.free(z_int);
    const er_int = try alloc.alloc(f32, n_tok);
    defer alloc.free(er_int);
    @memset(s_sep, 0.0);
    @memset(z_sep, 0.0);
    @memset(er_sep, 0.0);
    @memset(s_int, 0.0);
    @memset(z_int, 0.0);
    @memset(er_int, 0.0);

    fwDeltaUpdateKvBlockExCpu(k_sep, v_sep, blk_idx, @intCast(n_tok), KV_BLOCK_SIZE, 1, d, d, KV_MODE_INT8_PLANAR_SYM, s_sep, z_sep, er_sep, 0.995, 0.6, 1.5, 1e-6);
    fwDeltaUpdateKvBlockExCpu(kv_interleaved, null, blk_idx, @intCast(n_tok), KV_BLOCK_SIZE, 1, d, d, KV_MODE_INT8_PLANAR_SYM, s_int, z_int, er_int, 0.995, 0.6, 1.5, 1e-6);

    try std.testing.expectEqualSlices(f32, s_sep, s_int);
    try std.testing.expectEqualSlices(f32, z_sep, z_int);
    try std.testing.expectEqualSlices(f32, er_sep, er_int);
}

// ===========================================================================
// Tier-1 Query-Conditioned Landmark Recall (matches hix2_kvo1_landmark_* kernels)
// ===========================================================================

pub const Tier1LandmarkMode = enum(u32) {
    full_int8 = LM_MODE_FULL_INT8,
    sketch_calib = LM_MODE_SKETCH_CALIB,
};

fn quantizeSymI8Scalar(v: f32, inv_sc: f32) i8 {
    if (!std.math.isFinite(v) or !std.math.isFinite(inv_sc)) return 0;
    const q = @round(v * inv_sc);
    if (!std.math.isFinite(q)) return 0;
    const clamped = std.math.clamp(q, -127.0, 127.0);
    return @intFromFloat(clamped);
}

fn quantizeNonNegI8Scalar(v: f32, inv_sc: f32) i8 {
    if (!std.math.isFinite(v) or !std.math.isFinite(inv_sc)) return 0;
    const q = @round(v * inv_sc);
    if (!std.math.isFinite(q)) return 0;
    const clamped = std.math.clamp(q, 0.0, 127.0);
    return @intFromFloat(clamped);
}

fn computeSymScaleF16Bits(amax: f32, eps: f32) u16 {
    const min_pos_f16: f32 = 5.9604644775390625e-8; // 2^-24 (0x0001)
    const max_pos_f16: f32 = 65504.0; // 0x7BFF
    if (std.math.isNan(amax) or !(amax > 0.0)) return 0;
    if (!std.math.isFinite(amax)) return @bitCast(@as(f16, max_pos_f16));
    const floor_sc = @max(eps * (1.0 / 127.0), min_pos_f16);
    const sc = @min(@max(amax / 127.0, floor_sc), max_pos_f16);
    return @bitCast(@as(f16, @floatCast(sc)));
}

fn absI8Sat(v: i8) i32 {
    return if (v == -128) 127 else if (v < 0) -@as(i32, v) else @as(i32, v);
}

/// GPU-resident layout mirror and CPU reference implementation for `KirKvO1`
/// Tier-1 Landmark Recall (`LM_MODE_FULL_INT8` and `LM_MODE_SKETCH_CALIB`).
pub const Tier1LandmarkTable = struct {
    allocator: std.mem.Allocator,
    mode: Tier1LandmarkMode,
    n_blocks_cap: usize,
    n_kv_heads: usize,
    d_k: usize,
    d_lm: usize,
    use_quest_range: bool,
    eps: f32,
    /// `[n_blocks_cap, n_kv_heads, d_lm]` symmetric INT8 mean-key landmarks.
    lm_data: []i8,
    /// `[n_blocks_cap, n_kv_heads]` f16 scale bits (stored as u16).
    lm_scale: []u16,
    /// Optional Quest half-range `(max - min) / 2` in symmetric INT8.
    lm_range_data: ?[]i8,
    /// Optional Quest half-range f16 scale bits.
    lm_range_scale: ?[]u16,
    /// Optional calibrated `[d_k, d_lm]` row-major f32 projection matrix (`SKETCH_CALIB`).
    proj: ?[]f32,

    pub fn init(
        allocator: std.mem.Allocator,
        mode: Tier1LandmarkMode,
        n_blocks_cap: usize,
        n_kv_heads: usize,
        d_k: usize,
        d_lm: usize,
        use_quest_range: bool,
    ) !Tier1LandmarkTable {
        if (n_blocks_cap == 0 or n_kv_heads == 0) return error.InvalidConfig;
        if (d_k == 0 or d_k > MAX_HEAD_DIM) return error.InvalidConfig;
        if (d_lm < 4 or d_lm > MAX_HEAD_DIM or (d_lm & 3) != 0) return error.InvalidConfig;
        if (mode == .full_int8 and d_lm != d_k) return error.InvalidConfig;

        const data_len = try std.math.mul(usize, try std.math.mul(usize, n_blocks_cap, n_kv_heads), d_lm);
        const scale_len = try std.math.mul(usize, n_blocks_cap, n_kv_heads);

        const lm_data = try allocator.alloc(i8, data_len);
        errdefer allocator.free(lm_data);
        const lm_scale = try allocator.alloc(u16, scale_len);
        errdefer allocator.free(lm_scale);
        @memset(lm_data, 0);
        @memset(lm_scale, 0);

        var lm_range_data: ?[]i8 = null;
        var lm_range_scale: ?[]u16 = null;
        errdefer if (lm_range_data) |p| allocator.free(p);
        errdefer if (lm_range_scale) |p| allocator.free(p);
        if (use_quest_range) {
            const rd = try allocator.alloc(i8, data_len);
            errdefer allocator.free(rd);
            const rs = try allocator.alloc(u16, scale_len);
            @memset(rd, 0);
            @memset(rs, 0);
            lm_range_data = rd;
            lm_range_scale = rs;
        }

        var proj: ?[]f32 = null;
        errdefer if (proj) |p| allocator.free(p);
        if (mode == .sketch_calib) {
            const p = try allocator.alloc(f32, d_k * d_lm);
            @memset(p, 0.0);
            proj = p;
        }

        return .{
            .allocator = allocator,
            .mode = mode,
            .n_blocks_cap = n_blocks_cap,
            .n_kv_heads = n_kv_heads,
            .d_k = d_k,
            .d_lm = d_lm,
            .use_quest_range = use_quest_range,
            .eps = 1e-6,
            .lm_data = lm_data,
            .lm_scale = lm_scale,
            .lm_range_data = lm_range_data,
            .lm_range_scale = lm_range_scale,
            .proj = proj,
        };
    }

    pub fn deinit(self: *Tier1LandmarkTable) void {
        if (self.proj) |p| self.allocator.free(p);
        if (self.lm_range_scale) |p| self.allocator.free(p);
        if (self.lm_range_data) |p| self.allocator.free(p);
        self.allocator.free(self.lm_scale);
        self.allocator.free(self.lm_data);
        self.* = undefined;
    }

    pub fn reset(self: *Tier1LandmarkTable) void {
        @memset(self.lm_data, 0);
        @memset(self.lm_scale, 0);
        if (self.lm_range_data) |p| @memset(p, 0);
        if (self.lm_range_scale) |p| @memset(p, 0);
    }

    pub fn setProjection(self: *Tier1LandmarkTable, proj_row_major: []const f32) !void {
        const dst = self.proj orelse return error.ProjectionNotEnabled;
        if (proj_row_major.len != dst.len) return error.InvalidProjectionShape;
        @memcpy(dst, proj_row_major);
    }

    pub fn bytesUsed(self: *const Tier1LandmarkTable) usize {
        var total: usize = self.lm_data.len + self.lm_scale.len * @sizeOf(u16);
        if (self.lm_range_data) |p| total += p.len;
        if (self.lm_range_scale) |p| total += p.len * @sizeOf(u16);
        if (self.proj) |p| total += p.len * @sizeOf(f32);
        return total;
    }

    fn writeHeadStats(
        self: *Tier1LandmarkTable,
        slot_idx: usize,
        head_idx: usize,
        mean_k: []const f32,
        half_range_k: ?[]const f32,
    ) void {
        const lm_head_idx = slot_idx * self.n_kv_heads + head_idx;
        const out_mean = self.lm_data[lm_head_idx * self.d_lm ..][0..self.d_lm];
        var pm: [MAX_HEAD_DIM]f32 = undefined;
        var pr: [MAX_HEAD_DIM]f32 = undefined;

        if (self.mode == .sketch_calib) {
            const p = self.proj.?;
            for (0..self.d_lm) |j| {
                var am: f32 = 0.0;
                var ar: f32 = 0.0;
                for (0..self.d_k) |i| {
                    const w = p[i * self.d_lm + j];
                    am = @mulAdd(f32, mean_k[i], w, am);
                    if (half_range_k) |hr| {
                        ar = @mulAdd(f32, hr[i], @abs(w), ar);
                    }
                }
                pm[j] = am;
                pr[j] = ar;
            }
        } else {
            @memcpy(pm[0..self.d_lm], mean_k[0..self.d_lm]);
            if (half_range_k) |hr| {
                @memcpy(pr[0..self.d_lm], hr[0..self.d_lm]);
            }
        }

        var amax_m: f32 = 0.0;
        for (0..self.d_lm) |j| amax_m = @max(amax_m, @abs(pm[j]));
        const sc_m_bits = computeSymScaleF16Bits(amax_m, self.eps);
        const sc_m: f32 = @floatCast(@as(f16, @bitCast(sc_m_bits)));
        const inv_m: f32 = if (sc_m > 0.0) (1.0 / sc_m) else 0.0;
        self.lm_scale[lm_head_idx] = sc_m_bits;
        for (0..self.d_lm) |j| out_mean[j] = quantizeSymI8Scalar(pm[j], inv_m);

        if (self.use_quest_range and half_range_k != null) {
            const out_r = self.lm_range_data.?[lm_head_idx * self.d_lm ..][0..self.d_lm];
            var amax_r: f32 = 0.0;
            for (0..self.d_lm) |j| amax_r = @max(amax_r, @abs(pr[j]));
            const sc_r_bits = computeSymScaleF16Bits(amax_r, self.eps);
            const sc_r: f32 = @floatCast(@as(f16, @bitCast(sc_r_bits)));
            const inv_r: f32 = if (sc_r > 0.0) (1.0 / sc_r) else 0.0;
            self.lm_range_scale.?[lm_head_idx] = sc_r_bits;
            for (0..self.d_lm) |j| out_r[j] = quantizeNonNegI8Scalar(pr[j], inv_r);
        }
    }

    /// Updates landmark `slot_idx` from `[n_kv_heads, n_tokens, d_k]` f32 keys.
    pub fn updateFromKeys(
        self: *Tier1LandmarkTable,
        slot_idx: usize,
        keys_f32: []const f32,
        n_tokens: usize,
    ) !void {
        if (slot_idx >= self.n_blocks_cap) return error.InvalidSlotIndex;
        if (n_tokens == 0) return error.InvalidTokenCount;
        if (keys_f32.len < self.n_kv_heads * n_tokens * self.d_k) return error.BufferTooSmall;
        const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(n_tokens));
        var mean_k: [MAX_HEAD_DIM]f32 = undefined;
        var mn_k: [MAX_HEAD_DIM]f32 = undefined;
        var mx_k: [MAX_HEAD_DIM]f32 = undefined;
        var hr_k: [MAX_HEAD_DIM]f32 = undefined;

        for (0..self.n_kv_heads) |h| {
            @memset(mean_k[0..self.d_k], 0.0);
            @memset(mn_k[0..self.d_k], std.math.floatMax(f32));
            @memset(mx_k[0..self.d_k], -std.math.floatMax(f32));
            for (0..n_tokens) |t| {
                const row = keys_f32[(h * n_tokens + t) * self.d_k ..][0..self.d_k];
                for (0..self.d_k) |i| {
                    const v = row[i];
                    mean_k[i] += v;
                    if (self.use_quest_range) {
                        mn_k[i] = @min(mn_k[i], v);
                        mx_k[i] = @max(mx_k[i], v);
                    }
                }
            }
            for (0..self.d_k) |i| {
                mean_k[i] *= inv_n;
                if (self.use_quest_range) hr_k[i] = 0.5 * (mx_k[i] - mn_k[i]);
            }
            self.writeHeadStats(slot_idx, h, mean_k[0..self.d_k], if (self.use_quest_range) hr_k[0..self.d_k] else null);
        }
    }

    /// Updates landmark `slot_idx` directly from a paged KV pool block (`FP16`, `INT8_PER32`, `INT8_PLANAR_SYM`).
    /// Pass `d_v = 0` for separate K pools, or `d_v > 0` for interleaved `[K|V]` pools.
    pub fn updateFromKvBlockBytes(
        self: *Tier1LandmarkTable,
        slot_idx: usize,
        k_pool_bytes: []const u8,
        block_idx: usize,
        n_tokens: usize,
        block_size: usize,
        d_v: usize,
        kv_mode: u32,
    ) !void {
        if (slot_idx >= self.n_blocks_cap) return error.InvalidSlotIndex;
        if (n_tokens == 0 or block_size == 0 or n_tokens > block_size) return error.InvalidTokenCount;
        if (kv_mode != KV_MODE_FP16 and kv_mode != KV_MODE_INT8_PER32 and kv_mode != KV_MODE_INT8_PLANAR_SYM) {
            return error.InvalidKvMode;
        }
        if (kv_mode != KV_MODE_FP16 and ((self.d_k & 31) != 0 or (d_v & 31) != 0)) {
            return error.UnalignedInt8HeadDim;
        }
        const is_planar = (kv_mode == KV_MODE_INT8_PLANAR_SYM);
        const k_groups = self.d_k >> 5;
        const v_groups = d_v >> 5;
        const k_rec_bytes: usize = if (kv_mode == KV_MODE_FP16)
            try std.math.mul(usize, self.d_k, 2)
        else if (is_planar)
            self.d_k
        else
            try std.math.add(usize, self.d_k, try std.math.mul(usize, k_groups, 4));
        const v_rec_bytes: usize = if (kv_mode == KV_MODE_FP16)
            try std.math.mul(usize, d_v, 2)
        else if (is_planar)
            d_v
        else
            try std.math.add(usize, d_v, try std.math.mul(usize, v_groups, 4));
        const pool_recs = try std.math.mul(usize, self.n_kv_heads, block_size);
        const k_data_bytes = try std.math.mul(usize, pool_recs, k_rec_bytes);
        const k_pool_blk_bytes = if (is_planar)
            try std.math.add(usize, k_data_bytes, try std.math.mul(usize, pool_recs, try std.math.mul(usize, k_groups, 2)))
        else
            k_data_bytes;
        const v_pool_blk_bytes: usize = if (d_v > 0) blk_v: {
            const v_data_bytes = try std.math.mul(usize, pool_recs, v_rec_bytes);
            break :blk_v if (is_planar)
                try std.math.add(usize, v_data_bytes, try std.math.mul(usize, pool_recs, try std.math.mul(usize, v_groups, 2)))
            else
                v_data_bytes;
        } else 0;
        const total_blk_bytes = try std.math.add(usize, k_pool_blk_bytes, v_pool_blk_bytes);
        const k_blk_base = try std.math.mul(usize, block_idx, total_blk_bytes);
        const k_blk_end = try std.math.add(usize, k_blk_base, k_pool_blk_bytes);
        if (k_blk_end > k_pool_bytes.len) return error.BufferTooSmall;

        const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(n_tokens));
        var mean_k: [MAX_HEAD_DIM]f32 = undefined;
        var mn_k: [MAX_HEAD_DIM]f32 = undefined;
        var mx_k: [MAX_HEAD_DIM]f32 = undefined;
        var hr_k: [MAX_HEAD_DIM]f32 = undefined;
        var row_f32: [MAX_HEAD_DIM]f32 = undefined;

        for (0..self.n_kv_heads) |h| {
            @memset(mean_k[0..self.d_k], 0.0);
            @memset(mn_k[0..self.d_k], std.math.floatMax(f32));
            @memset(mx_k[0..self.d_k], -std.math.floatMax(f32));
            for (0..n_tokens) |t| {
                const rec_idx = h * block_size + t;
                const rec = k_pool_bytes[k_blk_base + rec_idx * k_rec_bytes ..][0..k_rec_bytes];
                if (kv_mode == KV_MODE_FP16) {
                    for (0..self.d_k) |i| {
                        const bits = std.mem.readInt(u16, rec[i * 2 ..][0..2], .little);
                        row_f32[i] = @floatCast(@as(f16, @bitCast(bits)));
                    }
                } else if (is_planar) {
                    const sc_off = k_blk_base + k_data_bytes + rec_idx * k_groups * 2;
                    dequantizeInt8PlanarSymF16(rec, k_pool_bytes[sc_off..][0 .. k_groups * 2], row_f32[0..self.d_k]);
                } else {
                    dequantizeInt8Per32AffineF16(rec, row_f32[0..self.d_k]);
                }
                for (0..self.d_k) |i| {
                    const v = row_f32[i];
                    mean_k[i] += v;
                    if (self.use_quest_range) {
                        mn_k[i] = @min(mn_k[i], v);
                        mx_k[i] = @max(mx_k[i], v);
                    }
                }
            }
            for (0..self.d_k) |i| {
                mean_k[i] *= inv_n;
                if (self.use_quest_range) hr_k[i] = 0.5 * (mx_k[i] - mn_k[i]);
            }
            self.writeHeadStats(slot_idx, h, mean_k[0..self.d_k], if (self.use_quest_range) hr_k[0..self.d_k] else null);
        }
    }

    /// Quantizes `[n_kv_heads, d_k]` f32 query into `[n_kv_heads, d_lm]` symmetric INT8 + per-head f32 scale.
    pub fn quantizeQuery(
        self: *const Tier1LandmarkTable,
        q_f32: []const f32,
        q_i8_out: []i8,
        q_scale_out: []f32,
    ) !void {
        if (q_f32.len < self.n_kv_heads * self.d_k) return error.BufferTooSmall;
        if (q_i8_out.len < self.n_kv_heads * self.d_lm) return error.BufferTooSmall;
        if (q_scale_out.len < self.n_kv_heads) return error.BufferTooSmall;
        var pq: [MAX_HEAD_DIM]f32 = undefined;

        for (0..self.n_kv_heads) |h| {
            const qh = q_f32[h * self.d_k ..][0..self.d_k];
            if (self.mode == .sketch_calib) {
                const p = self.proj.?;
                for (0..self.d_lm) |j| {
                    var acc: f32 = 0.0;
                    for (0..self.d_k) |i| {
                        acc = @mulAdd(f32, qh[i], p[i * self.d_lm + j], acc);
                    }
                    pq[j] = acc;
                }
            } else {
                @memcpy(pq[0..self.d_lm], qh[0..self.d_lm]);
            }
            var amax: f32 = 0.0;
            for (0..self.d_lm) |j| amax = @max(amax, @abs(pq[j]));
            const sc: f32 = if (amax > 0.0) @max(amax / 127.0, 1e-12) else 0.0;
            const inv_sc: f32 = if (sc > 0.0) (1.0 / sc) else 0.0;
            q_scale_out[h] = sc;
            const dst = q_i8_out[h * self.d_lm ..][0..self.d_lm];
            for (0..self.d_lm) |j| dst[j] = quantizeSymI8Scalar(pq[j], inv_sc);
        }
    }

    /// CPU reference matching `hix2_kvo1_landmark_score_i8` bit-for-formula.
    pub fn scoreAll(
        self: *const Tier1LandmarkTable,
        q_i8: []const i8,
        q_scales: ?[]const f32,
        n_blocks: usize,
        use_head_sum: bool,
        out_scores: []f32,
    ) !void {
        if (n_blocks > self.n_blocks_cap) return error.InvalidBlockCount;
        if (q_i8.len < self.n_kv_heads * self.d_lm) return error.BufferTooSmall;
        if (out_scores.len < n_blocks) return error.BufferTooSmall;

        const use_quest = self.use_quest_range and self.lm_range_data != null and self.lm_range_scale != null;
        for (0..n_blocks) |blk| {
            var agg: f32 = if (use_head_sum) 0.0 else -std.math.floatMax(f32);
            for (0..self.n_kv_heads) |h| {
                const bh = blk * self.n_kv_heads + h;
                const qh = q_i8[h * self.d_lm ..][0..self.d_lm];
                const lh = self.lm_data[bh * self.d_lm ..][0..self.d_lm];
                var dot_m: i32 = 0;
                var dot_r: i32 = 0;
                if (use_quest) {
                    const rh = self.lm_range_data.?[bh * self.d_lm ..][0..self.d_lm];
                    for (0..self.d_lm) |i| {
                        dot_m += @as(i32, qh[i]) * @as(i32, lh[i]);
                        dot_r += absI8Sat(qh[i]) * @as(i32, rh[i]);
                    }
                } else {
                    for (0..self.d_lm) |i| {
                        dot_m += @as(i32, qh[i]) * @as(i32, lh[i]);
                    }
                }
                const q_sc: f32 = if (q_scales) |qs| qs[h] else 1.0;
                const lm_sc: f32 = @floatCast(@as(f16, @bitCast(self.lm_scale[bh])));
                var sc = q_sc * lm_sc * @as(f32, @floatFromInt(dot_m));
                if (use_quest) {
                    const r_sc: f32 = @floatCast(@as(f16, @bitCast(self.lm_range_scale.?[bh])));
                    sc += q_sc * r_sc * @as(f32, @floatFromInt(dot_r));
                }
                agg = if (use_head_sum) (agg + sc) else @max(agg, sc);
            }
            out_scores[blk] = agg;
        }
    }

    /// Deterministic top-K matching `hix2_kvo1_landmark_topk_select` (score desc, index asc).
    /// Any unused trailing slots (up to `min(k_select, MAX_TOPK, out_indices.len)`) are
    /// filled with `TOPK_INVALID_IDX` (`0xFFFFFFFF`) and `-inf` in `out_scores`.
    pub fn selectTopK(
        scores: []const f32,
        k_select: usize,
        min_score: f32,
        out_indices: []u32,
        out_scores: ?[]f32,
    ) usize {
        if (k_select == 0 or out_indices.len == 0) return 0;
        const out_lim = @min(@min(k_select, MAX_TOPK), out_indices.len);
        const k_lim = @min(out_lim, scores.len);
        var has_prev = false;
        var prev_val: f32 = std.math.inf(f32);
        var prev_idx: u32 = 0;
        var selected: usize = 0;

        while (selected < k_lim) : (selected += 1) {
            var best_val: f32 = -std.math.inf(f32);
            var best_idx: u32 = TOPK_INVALID_IDX;
            for (scores, 0..) |s, i_usize| {
                if (std.math.isNan(s) or s < min_score) continue;
                const i: u32 = @intCast(i_usize);
                if (has_prev) {
                    const after_prev = (s < prev_val) or (s == prev_val and i > prev_idx);
                    if (!after_prev) continue;
                }
                if (s > best_val or (s == best_val and i < best_idx)) {
                    best_val = s;
                    best_idx = i;
                }
            }
            if (best_idx == TOPK_INVALID_IDX) break;
            out_indices[selected] = best_idx;
            if (out_scores) |os| {
                if (selected < os.len) os[selected] = best_val;
            }
            has_prev = true;
            prev_val = best_val;
            prev_idx = best_idx;
        }

        // Fill unused trailing slots with invalid-index and -inf sentinels.
        for (selected..out_lim) |slot| {
            out_indices[slot] = TOPK_INVALID_IDX;
            if (out_scores) |os| {
                if (slot < os.len) os[slot] = -std.math.inf(f32);
            }
        }
        return selected;
    }

    /// Online-softmax LSE merge matching `hix2_kvo1_landmark_merge_attn_f16`.
    pub fn mergeAttentionF16(
        o0: []const u16,
        lse0: f32,
        o1: []const u16,
        lse1: f32,
        out_o: []u16,
        eps: f32,
    ) f32 {
        std.debug.assert(o0.len == o1.len and o0.len == out_o.len);
        const ok0 = std.math.isFinite(lse0);
        const ok1 = std.math.isFinite(lse1);
        if (ok0 and ok1) {
            const safe_eps = @max(eps, 1e-12);
            const m = @max(lse0, lse1);
            const e0 = @exp(lse0 - m);
            const e1 = @exp(lse1 - m);
            const denom = @max(e0 + e1, safe_eps);
            const w0 = e0 / denom;
            const w1 = e1 / denom;
            for (o0, o1, out_o) |a_bits, b_bits, *dst| {
                const a: f32 = @floatCast(@as(f16, @bitCast(a_bits)));
                const b: f32 = @floatCast(@as(f16, @bitCast(b_bits)));
                dst.* = @bitCast(@as(f16, @floatCast(w0 * a + w1 * b)));
            }
            return m + @log(denom);
        }
        if (ok0) {
            @memcpy(out_o, o0);
            return lse0;
        }
        if (ok1) {
            @memcpy(out_o, o1);
            return lse1;
        }
        @memset(out_o, 0);
        return -std.math.inf(f32);
    }
};

test "Tier1LandmarkTable ABI sizes, FULL_INT8/SKETCH_CALIB update/score/topk/merge parity" {
    const alloc = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(LandmarkUpdateArgs));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(LandmarkScoreArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(LandmarkTopkArgs));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(LandmarkMergeArgs));
    try std.testing.expectEqual(@as(usize, 76), @offsetOf(LandmarkUpdateArgs, "d_v"));

    // FULL_INT8 with Quest half-range on a separate planar-sym INT8 K pool.
    var tbl = try Tier1LandmarkTable.init(alloc, .full_int8, 4, 2, 64, 64, true);
    defer tbl.deinit();
    const n_heads: usize = 2;
    const bs: usize = 16;
    const d_k: usize = 64;
    const n_grp = d_k / 32;
    const recs = n_heads * bs;
    const data_bytes = recs * d_k;
    const blk_bytes = data_bytes + recs * n_grp * 2;
    const pool = try alloc.alloc(u8, blk_bytes * 2);
    defer alloc.free(pool);
    @memset(pool, 0);

    var k_f16: [d_k]u16 = undefined;
    for (0..n_heads) |h| {
        for (0..bs) |t| {
            for (0..d_k) |i| {
                const v: f32 = if (h == 0 and t == 7 and i == 3) 4.0 else 0.01 * @as(f32, @floatFromInt((i + t) % 7));
                k_f16[i] = @bitCast(@as(f16, @floatCast(v)));
            }
            const rec_idx = h * bs + t;
            quantizeInt8PlanarSymF16(
                &k_f16,
                pool[blk_bytes + rec_idx * d_k ..][0..d_k],
                pool[blk_bytes + data_bytes + rec_idx * n_grp * 2 ..][0 .. n_grp * 2],
            );
        }
    }
    try tbl.updateFromKvBlockBytes(1, pool, 1, bs, bs, 0, KV_MODE_INT8_PLANAR_SYM);

    var q_f32: [n_heads * d_k]f32 = @splat(0.0);
    q_f32[3] = 2.0; // targets head 0 dim 3 spike at slot 7
    var q_i8: [n_heads * d_k]i8 = undefined;
    var q_sc: [n_heads]f32 = undefined;
    try tbl.quantizeQuery(&q_f32, &q_i8, &q_sc);

    var scores: [4]f32 = undefined;
    try tbl.scoreAll(&q_i8, &q_sc, 4, false, &scores);
    try std.testing.expect(scores[1] > 4.0); // Quest upper bound covers single-token spike of 4.0 * 2.0

    // Deterministic tie-breaking: lower block index wins.
    const tied = [_]f32{ 1.0, 5.0, 5.0, 2.0, std.math.nan(f32), 5.0 };
    var idx: [4]u32 = undefined;
    var out_s: [4]f32 = undefined;
    const got = Tier1LandmarkTable.selectTopK(&tied, 4, 0.0, &idx, &out_s);
    try std.testing.expectEqual(@as(usize, 4), got);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 1, 2, 5, 3 }, &idx);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 5.0, 5.0, 5.0, 2.0 }, &out_s);

    // SKETCH_CALIB projects [d_k=64 -> d_lm=16] and stays compact.
    var tbl_sc = try Tier1LandmarkTable.init(alloc, .sketch_calib, 16_384, 4, 64, 16, false);
    defer tbl_sc.deinit();
    try std.testing.expect(tbl_sc.bytesUsed() <= 2 * 1024 * 1024);

    // Online-softmax LSE merge + non-finite passthrough.
    const o0 = [_]u16{ @bitCast(@as(f16, 1.0)), @bitCast(@as(f16, 3.0)) };
    const o1 = [_]u16{ @bitCast(@as(f16, 5.0)), @bitCast(@as(f16, 7.0)) };
    var om: [2]u16 = undefined;
    const lse_same = Tier1LandmarkTable.mergeAttentionF16(&o0, 2.0, &o1, 2.0, &om, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0 + @log(@as(f32, 2.0))), lse_same, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), @as(f32, @floatCast(@as(f16, @bitCast(om[0])))), 1e-2);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), @as(f32, @floatCast(@as(f16, @bitCast(om[1])))), 1e-2);
    const lse_pass = Tier1LandmarkTable.mergeAttentionF16(&o0, 1.5, &o1, -std.math.inf(f32), &om, 1e-6);
    try std.testing.expectEqual(@as(f32, 1.5), lse_pass);
    try std.testing.expectEqualSlices(u16, &o0, &om);
}

test "Tier1LandmarkTable edge-case hardening: NaN/Inf quantize, f16 scale clamp, masked merge, align/overflow" {
    // 1. NaN and +/-Inf return 0 in symmetric and non-negative INT8 quantizers.
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        try std.testing.expectEqual(@as(i8, 0), quantizeSymI8Scalar(bad, 1.0));
        try std.testing.expectEqual(@as(i8, 0), quantizeNonNegI8Scalar(bad, 1.0));
    }
    try std.testing.expectEqual(@as(i8, 0), quantizeSymI8Scalar(1.0, std.math.inf(f32)));
    try std.testing.expectEqual(@as(i8, 0), quantizeNonNegI8Scalar(1.0, std.math.nan(f32)));

    // 2. FP16 landmark scale guards NaN, +Inf, overflow > 65504*127, and subnormal underflow < 3e-6.
    try std.testing.expectEqual(@as(u16, 0), computeSymScaleF16Bits(0.0, 1e-6));
    try std.testing.expectEqual(@as(u16, 0), computeSymScaleF16Bits(std.math.nan(f32), 1e-6));
    try std.testing.expectEqual(@as(u16, 0x7BFF), computeSymScaleF16Bits(std.math.inf(f32), 1e-6));
    try std.testing.expectEqual(@as(u16, 0x7BFF), computeSymScaleF16Bits(1.0e8, 1e-6)); // > 65504 * 127
    const tiny_bits = computeSymScaleF16Bits(1.0e-7, 1e-6); // 0 < amax < 3e-6
    try std.testing.expectEqual(@as(u16, 0x0001), tiny_bits);
    const tiny_f32: f32 = @floatCast(@as(f16, @bitCast(tiny_bits)));
    try std.testing.expect(tiny_f32 > 0.0 and std.math.isFinite(tiny_f32));

    // 3. Masked-out tier containing NaN/Inf must NEVER poison active tier output.
    const nan_h: u16 = 0x7E00;
    const inf_h: u16 = 0x7C00;
    const poisoned = [_]u16{ nan_h, inf_h };
    const clean = [_]u16{ @bitCast(@as(f16, 2.5)), @bitCast(@as(f16, -1.25)) };
    var out_o: [2]u16 = undefined;

    const l0 = Tier1LandmarkTable.mergeAttentionF16(&clean, 3.0, &poisoned, -std.math.inf(f32), &out_o, 1e-6);
    try std.testing.expectEqual(@as(f32, 3.0), l0);
    try std.testing.expectEqualSlices(u16, &clean, &out_o);

    const l1 = Tier1LandmarkTable.mergeAttentionF16(&poisoned, std.math.nan(f32), &clean, -0.5, &out_o, 1e-6);
    try std.testing.expectEqual(@as(f32, -0.5), l1);
    try std.testing.expectEqualSlices(u16, &clean, &out_o);

    const l_none = Tier1LandmarkTable.mergeAttentionF16(&poisoned, -std.math.inf(f32), &poisoned, std.math.nan(f32), &out_o, 1e-6);
    try std.testing.expectEqual(-std.math.inf(f32), l_none);
    try std.testing.expectEqualSlices(u16, &[_]u16{ 0, 0 }, &out_o);

    // 4. INT8 alignment check and checked block_idx multiplication overflow.
    const alloc = std.testing.allocator;
    var unaligned_tbl = try Tier1LandmarkTable.init(alloc, .full_int8, 1, 1, 36, 36, false);
    defer unaligned_tbl.deinit();
    var dummy: [256]u8 = @splat(0);
    try std.testing.expectError(
        error.UnalignedInt8HeadDim,
        unaligned_tbl.updateFromKvBlockBytes(0, &dummy, 0, 1, 16, 0, KV_MODE_INT8_PER32),
    );
    var aligned_tbl = try Tier1LandmarkTable.init(alloc, .full_int8, 1, 1, 32, 32, false);
    defer aligned_tbl.deinit();
    try std.testing.expectError(
        error.UnalignedInt8HeadDim,
        aligned_tbl.updateFromKvBlockBytes(0, &dummy, 0, 1, 16, 12, KV_MODE_INT8_PLANAR_SYM),
    );
    try std.testing.expectError(
        error.Overflow,
        aligned_tbl.updateFromKvBlockBytes(0, &dummy, std.math.maxInt(usize), 1, 16, 0, KV_MODE_FP16),
    );
}

test "KvO1Runtime VramBudgetArbiter bind, rollback, staging, and release lifecycle" {
    const alloc = std.testing.allocator;
    var mock = MockKvO1Hal{ .allocator = alloc };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockKvO1Hal.vtable };

    const tracked = [_]usize{0};
    const opts = KvO1EngineOptions.fromBudget(.active_fuse, 256);

    var rt = try KvO1Runtime.initFromKernels(alloc, dev, 0, MockKvO1Hal.dummyKernels(), .device_cached, 1, &tracked, 2, 128, 128, 1, opts);

    var arb = try vram_arbiter.VramBudgetArbiter.init(256 * 1024 * 1024, 16 * 1024 * 1024);
    var ring = try vram_arbiter.SharedStagingRing.init(64 * 1024 * 1024);
    var sdma = vram_arbiter.SdmaPriorityArbiter{};

    // Atomic rollback if landmark grant exceeds watermark.
    try std.testing.expectError(
        error.VramWatermarkExceeded,
        rt.bindArbiter(&arb, &ring, &sdma, 250 * 1024 * 1024),
    );
    try std.testing.expectEqual(@as(u64, 0), arb.totalAllocated());
    try std.testing.expect(!rt.stats().arbiter_bound);

    // Valid bind tracks exact bytes and releases cleanly on deinit.
    try rt.bindArbiter(&arb, &ring, &sdma, 4 * 1024 * 1024);
    try std.testing.expect(rt.stats().arbiter_bound);
    try std.testing.expectEqual(@as(u64, @intCast(rt.layout.total_bytes)), arb.classBytes(.kv_tier0));
    try std.testing.expectEqual(@as(u64, 4 * 1024 * 1024), arb.classBytes(.kv_landmark));

    // Bulk staging acquire/release routes through SharedStagingRing + SdmaPriorityArbiter.
    try std.testing.expect(rt.acquireKvFetchStaging(8 * 1024 * 1024));
    try std.testing.expectEqual(@as(u64, 8 * 1024 * 1024), ring.in_flight_bulk_bytes);
    try std.testing.expectEqual(hal.SdmaLane.bulk, sdma.nextDispatch().?.lane);
    try rt.releaseKvFetchStaging(8 * 1024 * 1024);
    try std.testing.expectEqual(@as(u64, 0), ring.in_flight_bulk_bytes);

    rt.deinit();
    try std.testing.expectEqual(@as(u64, 0), arb.totalAllocated());
}
