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

pub const VERSION: u32 = 1;
pub const BLOOM_BYTES: usize = 128;
pub const BLOOM_BITS: usize = BLOOM_BYTES * 8;
pub const MAX_HEAD_DIM: usize = 256;
pub const SNAPSHOT_MAGIC: u64 = 0x314F_564B_5849_4831; // "1HIXKVO1" LE
pub const KV_BLOCK_SIZE: usize = kv_pager.BLOCK_SIZE;

pub const SAL_FLAG_EXT_BOOST: u32 = 1 << 0;
pub const SAL_FLAG_READ_ONLY_EMA: u32 = 1 << 1;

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

comptime {
    if (@sizeOf(SalienceArgs) != 104) @compileError("SalienceArgs must be 104 bytes");
    if (@sizeOf(FwDeltaArgs) != 80) @compileError("FwDeltaArgs must be 80 bytes");
    if (@sizeOf(FwQueryFuseArgs) != 80) @compileError("FwQueryFuseArgs must be 80 bytes");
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
        const meta_bytes = std.mem.sliceAsBytes(self.tier0_meta);
        const s_bytes = std.mem.sliceAsBytes(self.state_s);
        const z_bytes = std.mem.sliceAsBytes(self.norm_z);
        const guard_bytes: []const u8 = std.mem.asBytes(&self.spill_guard);
        const payload_len = self.tier0_k.len + self.tier0_v.len + meta_bytes.len +
            s_bytes.len + z_bytes.len + guard_bytes.len;
        const total_len = @sizeOf(SnapshotHeader) + payload_len;

        const out = try allocator.alloc(u8, total_len);
        errdefer allocator.free(out);
        var off: usize = @sizeOf(SnapshotHeader);
        const chunks = [_][]const u8{ self.tier0_k, self.tier0_v, meta_bytes, s_bytes, z_bytes, guard_bytes };
        for (chunks) |chunk| {
            @memcpy(out[off .. off + chunk.len], chunk);
            off += chunk.len;
        }

        var hdr = SnapshotHeader{
            .magic = SNAPSHOT_MAGIC,
            .version = VERSION,
            .num_layers = @intCast(self.cfg.num_layers),
            .num_kv_heads = @intCast(self.cfg.num_kv_heads),
            .head_dim_k = @intCast(self.cfg.head_dim_k),
            .head_dim_v = @intCast(self.cfg.head_dim_v),
            .sink_tokens = @intCast(self.cfg.sink_tokens),
            .recent_window = @intCast(self.cfg.recent_window),
            .salience_cap = @intCast(self.cfg.salience_cap),
            .prefix_hash = prefix_hash,
            .prefix_len = prefix_len,
            .total_tokens_seen = self.total_tokens_seen,
            .sink_filled = self.sink_filled,
            .recent_filled = self.recent_filled,
            .recent_write_idx = self.recent_write_idx,
            .h_ema = self.h_ema,
            .prev_count = self.prev_count,
            .pad0 = @splat(0),
            .prev_tokens = self.prev_tokens,
            .config_fingerprint = self.cfg.fingerprint(),
            .payload_bytes = payload_len,
            .checksum = 0,
        };
        @memcpy(out[0..@sizeOf(SnapshotHeader)], std.mem.asBytes(&hdr));
        hdr.checksum = snapshotChecksum(out);
        @memcpy(out[0..@sizeOf(SnapshotHeader)], std.mem.asBytes(&hdr));
        return out;
    }

    pub fn deserializeSnapshot(
        self: *KvO1Cache,
        bytes: []const u8,
        expected_prefix_hash: ?u64,
    ) !struct { prefix_hash: u64, prefix_len: u64 } {
        if (bytes.len < @sizeOf(SnapshotHeader)) return error.InvalidSnapshot;
        var hdr: SnapshotHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr), bytes[0..@sizeOf(SnapshotHeader)]);
        if (hdr.magic != SNAPSHOT_MAGIC or hdr.version != VERSION) return error.InvalidSnapshot;
        if (hdr.num_layers != self.cfg.num_layers or
            hdr.num_kv_heads != self.cfg.num_kv_heads or
            hdr.head_dim_k != self.cfg.head_dim_k or
            hdr.head_dim_v != self.cfg.head_dim_v or
            hdr.sink_tokens != self.cfg.sink_tokens or
            hdr.recent_window != self.cfg.recent_window or
            hdr.salience_cap != self.cfg.salience_cap or
            hdr.config_fingerprint != self.cfg.fingerprint())
        {
            return error.SnapshotConfigMismatch;
        }
        if (expected_prefix_hash) |ph| {
            if (hdr.prefix_hash != ph) return error.SnapshotPrefixMismatch;
        }

        const meta_bytes = std.mem.sliceAsBytes(self.tier0_meta);
        const s_bytes = std.mem.sliceAsBytes(self.state_s);
        const z_bytes = std.mem.sliceAsBytes(self.norm_z);
        const guard_bytes = std.mem.asBytes(&self.spill_guard);
        const expected_payload = self.tier0_k.len + self.tier0_v.len + meta_bytes.len +
            s_bytes.len + z_bytes.len + guard_bytes.len;
        if (hdr.payload_bytes != expected_payload or bytes.len != @sizeOf(SnapshotHeader) + expected_payload) {
            return error.InvalidSnapshot;
        }
        if (snapshotChecksum(bytes) != hdr.checksum) return error.SnapshotCorrupted;

        // Validate all restored ring/pool indices and counters before mutating self.
        if (hdr.sink_filled > self.cfg.sink_tokens) return error.InvalidSnapshot;
        if (hdr.recent_filled > self.cfg.recent_window) return error.InvalidSnapshot;
        if (self.cfg.recent_window == 0) {
            if (hdr.recent_write_idx != 0) return error.InvalidSnapshot;
        } else {
            if (hdr.recent_write_idx >= self.cfg.recent_window) return error.InvalidSnapshot;
            if (hdr.recent_filled < self.cfg.recent_window and hdr.recent_write_idx != hdr.recent_filled) {
                return error.InvalidSnapshot;
            }
        }
        if (hdr.sink_filled < self.cfg.sink_tokens and (hdr.recent_filled != 0 or hdr.recent_write_idx != 0)) {
            return error.InvalidSnapshot;
        }
        if (hdr.prev_count > 2) return error.InvalidSnapshot;
        if (hdr.total_tokens_seen < hdr.sink_filled + hdr.recent_filled) return error.InvalidSnapshot;
        if (!std.math.isFinite(hdr.h_ema)) return error.InvalidSnapshot;

        const payload = bytes[@sizeOf(SnapshotHeader)..];
        const meta_off = self.tier0_k.len + self.tier0_v.len;
        const meta_payload = payload[meta_off .. meta_off + meta_bytes.len];
        for (0..self.tier0_meta.len) |i| {
            var m: SlotMeta = undefined;
            @memcpy(std.mem.asBytes(&m), meta_payload[i * @sizeOf(SlotMeta) ..][0..@sizeOf(SlotMeta)]);
            if (m.ngram_len > 3) return error.InvalidSnapshot;
        }
        var off: usize = 0;
        @memcpy(self.tier0_k, payload[off .. off + self.tier0_k.len]);
        off += self.tier0_k.len;
        @memcpy(self.tier0_v, payload[off .. off + self.tier0_v.len]);
        off += self.tier0_v.len;
        @memcpy(meta_bytes, payload[off .. off + meta_bytes.len]);
        off += meta_bytes.len;
        @memcpy(s_bytes, payload[off .. off + s_bytes.len]);
        off += s_bytes.len;
        @memcpy(z_bytes, payload[off .. off + z_bytes.len]);
        off += z_bytes.len;
        @memcpy(guard_bytes, payload[off .. off + guard_bytes.len]);

        self.total_tokens_seen = hdr.total_tokens_seen;
        self.sink_filled = @intCast(hdr.sink_filled);
        self.recent_filled = @intCast(hdr.recent_filled);
        self.recent_write_idx = @intCast(hdr.recent_write_idx);
        self.h_ema = hdr.h_ema;
        self.prev_count = hdr.prev_count;
        self.prev_tokens = hdr.prev_tokens;
        return .{ .prefix_hash = hdr.prefix_hash, .prefix_len = hdr.prefix_len };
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
