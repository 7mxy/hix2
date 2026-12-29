const std = @import("std");

pub inline fn alignUpU32(val: u32, alignment: u32) u32 {
    const a = @max(@as(u32, 1), alignment);
    return ((val + a - 1) / a) * a;
}

pub inline fn alignDownU32(val: u32, alignment: u32) u32 {
    const a = @max(@as(u32, 1), alignment);
    return (val / a) * a;
}

pub const PrefillChunkInput = struct {
    cu_count: u32,
    tp_world: u32 = 1,
    avail_scratch_vram: u64 = 0,
    scratch_base_bytes: u64 = 0,
    scratch_bytes_per_tok: u64 = 0,
    min_chunk: u32 = 256,
    max_chunk_cap: u32 = 1024,
    align_step: u32 = 64,
    cu_tok_mult: u32 = 8,
};

/// Selects a hardware- and VRAM-bounded prefill `max_chunk`:
///   target_m = alignUp(clamp(cu * cu_tok_mult, min_chunk, max_chunk_cap), align_step)
///   fit_m    = alignDown((avail_scratch_vram -| scratch_base_bytes) / scratch_bytes_per_tok, align_step)
/// Returns `min(target_m, fit_m)` clamped to `>= align_step` so tight-VRAM GPUs
/// never OOM while high-CU / high-VRAM GPUs saturate compute.
pub fn selectPrefillChunk(in: PrefillChunkInput) u32 {
    const step = @max(@as(u32, 1), in.align_step);
    const cu = @max(@as(u32, 1), in.cu_count);
    const mult = @max(@as(u32, 1), in.cu_tok_mult);
    const min_c = alignUpU32(@max(in.min_chunk, step), step);
    const max_c = @max(min_c, alignDownU32(in.max_chunk_cap, step));
    const raw_target = std.math.clamp(cu *| mult, min_c, max_c);
    const target_m = @min(max_c, alignUpU32(raw_target, step));

    if (in.scratch_bytes_per_tok > 0) {
        const usable = in.avail_scratch_vram -| in.scratch_base_bytes;
        const max_fit_u64 = @min(@as(u64, max_c), usable / in.scratch_bytes_per_tok);
        const fit_m = alignDownU32(@intCast(max_fit_u64), step);
        return @max(step, @min(target_m, fit_m));
    }
    return target_m;
}

/// Selects prefill chunk size, expanding cap/multiplier when MoE weight offload
/// is active so layer-by-layer H2D expert transfers are amortized across more
/// tokens while remaining bounded by `in.avail_scratch_vram`.
pub fn selectOffloadPrefillChunk(
    in: PrefillChunkInput,
    offload_active: bool,
    offload_cap: u32,
    offload_mult: u32,
) u32 {
    var eff = in;
    if (offload_active) {
        eff.max_chunk_cap = @max(in.max_chunk_cap, offload_cap);
        eff.cu_tok_mult = @max(in.cu_tok_mult, offload_mult);
    }
    return selectPrefillChunk(eff);
}

/// Extends `selectOffloadPrefillChunk` with an HRM latency balance target so
/// static prefill scratch sizing covers `ceil(h2d_ms_per_layer / compute_ms_per_tok)`
/// when MoE offload is active, still bounded by `max_chunk_cap` and VRAM.
pub fn selectOffloadPrefillChunkHrm(
    in: PrefillChunkInput,
    offload_active: bool,
    offload_cap: u32,
    offload_mult: u32,
    h2d_ms_per_layer: f64,
    compute_ms_per_tok: f64,
) u32 {
    var eff = in;
    if (offload_active) {
        eff.max_chunk_cap = @max(in.max_chunk_cap, offload_cap);
        eff.cu_tok_mult = @max(in.cu_tok_mult, offload_mult);
        if (std.math.isFinite(h2d_ms_per_layer) and std.math.isFinite(compute_ms_per_tok) and
            h2d_ms_per_layer > 0.0 and compute_ms_per_tok > 0.0)
        {
            const ratio = @ceil(h2d_ms_per_layer / compute_ms_per_tok);
            const step = @max(@as(u32, 1), eff.align_step);
            const needed_u32: u32 = if (ratio >= @as(f64, @floatFromInt(eff.max_chunk_cap)))
                eff.max_chunk_cap
            else
                @min(eff.max_chunk_cap, alignUpU32(@intFromFloat(ratio), step));
            eff.min_chunk = @min(eff.max_chunk_cap, @max(eff.min_chunk, needed_u32));
        }
    }
    return selectPrefillChunk(eff);
}

pub const AdaptiveChunkInput = struct {
    /// Remaining unprefilled tokens for the active prefill request.
    pf_remaining: u32,
    /// Already-processed KV tokens in the active prefill request.
    pf_kv_len: u32 = 0,
    /// Active decode slots sharing the step (0 = pure prefill).
    n_dec: usize = 0,
    /// Longest active decode sequence KV length in the step.
    max_dec_kv_len: u32 = 0,
    /// Hard lower bound for a mixed-step prefill chunk before `pf_remaining` clamp.
    min_chunk: u32 = 64,
    /// Hard upper bound determined by pre-allocated scratch (zero reallocation).
    max_scratch_chunk: u32,
    /// Token alignment step (e.g. KV block size or GEMM tile M).
    align_step: u32 = 16,
    /// Baseline mixed-step cap at short context and `n_dec == 1`.
    base_mixed_cap: u32 = 512,
    /// Active MoE weight offload mode (enables HRM transfer-hiding balance).
    offload_active: bool = false,
    /// Minimum chunk tokens needed to hide per-layer H2D/NVMe prefetch latency
    /// (`h2d_ms_per_layer / compute_ms_per_tok`). `<= 0` or non-finite disables uplift.
    offload_prefetch_ratio: f32 = 0.0,
    /// Mixed-step decode-ITL budget scale in `[0.25, 1.0]` used under offload.
    /// Values `<= 0` or non-finite default to `1.0`.
    itl_budget_scale: f32 = 1.0,
};

inline fn lerpDescU64(x: u64, x0: u64, x1: u64, y0: u64, y1: u64) u64 {
    const span = x1 - x0;
    const drop = y0 - y1;
    return y0 - ((x - x0) * drop) / span;
}

/// Q1024 context-length shrink factor across 32K..512K+ KV tokens.
/// Hits 1.00 (<=32K), 0.75 (64K), 0.50 (128K), 0.375 (200K), 0.25 (262K), 0.125 (512K+).
fn kvContextScaleQ1024(eff_kv: u64) u64 {
    const k32: u64 = 32 * 1024;
    const k64: u64 = 64 * 1024;
    const k128: u64 = 128 * 1024;
    const k200: u64 = 200 * 1024;
    const k262: u64 = 262_144;
    const k512: u64 = 512 * 1024;
    if (eff_kv <= k32) return 1024;
    if (eff_kv <= k64) return lerpDescU64(eff_kv, k32, k64, 1024, 768);
    if (eff_kv <= k128) return lerpDescU64(eff_kv, k64, k128, 768, 512);
    if (eff_kv <= k200) return lerpDescU64(eff_kv, k128, k200, 512, 384);
    if (eff_kv <= k262) return lerpDescU64(eff_kv, k200, k262, 384, 256);
    if (eff_kv <= k512) return lerpDescU64(eff_kv, k262, k512, 256, 128);
    return 128;
}

/// Closed-form, zero-reallocation adaptive prefill chunk policy combining:
/// - Sarathi-Serve mixed-step shrinking across `n_dec` and `max(pf_kv_len, max_dec_kv_len)`
/// - MoE-Lightning HRM transfer-hiding balance when `offload_active` is true
/// Pure prefill (`n_dec == 0`) expands to `max_scratch_chunk`. Always bounded to
/// `[min(min_chunk, max_scratch_chunk), max_scratch_chunk]` and clamped to `pf_remaining`.
pub fn selectAdaptivePrefillChunk(in: AdaptiveChunkInput) u32 {
    if (in.pf_remaining == 0 or in.max_scratch_chunk == 0) return 0;
    const eff_max = in.max_scratch_chunk;
    const eff_min = @min(in.min_chunk, eff_max);

    if (in.n_dec == 0) {
        return @min(in.pf_remaining, eff_max);
    }

    const step = @max(@as(u32, 1), in.align_step);
    const base = std.math.clamp(in.base_mixed_cap, eff_min, eff_max);
    const eff_kv: u64 = @max(@as(u64, in.pf_kv_len), @as(u64, in.max_dec_kv_len));
    const kv_q1024 = kvContextScaleQ1024(eff_kv);
    const dec_den: u64 = 7 +| @as(u64, in.n_dec);

    const raw_u64 = (@as(u64, base) * kv_q1024 * 8) / (1024 * dec_den);
    const raw_u32: u32 = @intCast(@min(@as(u64, eff_max), raw_u64));
    var target = std.math.clamp(alignDownU32(raw_u32, step), eff_min, eff_max);

    if (in.offload_active) {
        const hrm_cap = if (in.itl_budget_scale > 0.0 and std.math.isFinite(in.itl_budget_scale)) blk: {
            const s = std.math.clamp(@as(f64, @floatCast(in.itl_budget_scale)), 0.25, 1.0);
            const scaled = @floor(@as(f64, @floatFromInt(base)) * s);
            const scaled_u32: u32 = @intFromFloat(@max(0.0, scaled));
            break :blk std.math.clamp(scaled_u32, eff_min, eff_max);
        } else base;

        const ratio_f: f64 = @floatCast(in.offload_prefetch_ratio);
        if (std.math.isFinite(ratio_f) and ratio_f > 0.0) {
            const ceil_f = @ceil(ratio_f);
            const ratio_u32: u32 = if (ceil_f >= @as(f64, @floatFromInt(hrm_cap)))
                hrm_cap
            else
                @intFromFloat(ceil_f);
            const hrm_need = if (ratio_u32 >= hrm_cap) hrm_cap else @min(hrm_cap, alignUpU32(ratio_u32, step));
            target = @max(target, hrm_need);
        }
        target = @min(target, hrm_cap);
    }

    return @min(in.pf_remaining, std.math.clamp(target, eff_min, eff_max));
}

/// Halves `start_chunk` down to `min_chunk` until `fitsFn(ctx, chunk)` returns true.
pub fn resolveChunkWithFallback(
    start_chunk: u32,
    min_chunk: u32,
    ctx: anytype,
    comptime fitsFn: fn (@TypeOf(ctx), u32) bool,
) u32 {
    var chunk = start_chunk;
    while (chunk > min_chunk and !fitsFn(ctx, chunk)) {
        chunk = @max(min_chunk, chunk / 2);
    }
    return chunk;
}

pub const MixedPolicyConfig = struct {
    cu_count: u32,
    tp_world: u32 = 1,
    /// Matrix tile M-granularity (e.g. 32 for HI2 v5 / Qwen4, 64 for FP16 dense GEMM).
    tile_bm: u32,
    /// Minimum total batch tokens `M_tot` to stay on the fused-GEMM fast path
    /// (e.g. 64 on Qwen4 where `M <= 32` hits `dense_gemv` fallback; 0 = `tile_bm`).
    min_fast_m: u32 = 0,
    /// Optional initial total batch token cap when mixed prefill+decode starts
    /// (0 = legacy heuristic: `2 * tile_bm` if `eff_cus >= 160` else `tile_bm`).
    init_fast_m: u32 = 0,
    /// Maximum total batch tokens `M_tot` before a slower fallback path or ITL cap kicks in
    /// (e.g. 128 for Qwen4 mixed ITL headroom, or `max_chunk` for FP16 dense models).
    fast_path_max_m: u32,
    max_chunk: u32,
    /// Optional absolute mixed-step ITL target in ms (`0.0` = ratio-only mode).
    /// When > 0, `observeStep` adapts `cap_mult` within `[min_mult, max_mult]`
    /// against `max(target_mixed_itl_ms, ema_decode_ms * max_itl_ratio)` so fast
    /// B=1 decode (e.g. 12ms megakernel) does not collapse mixed batches below `min_fast_m`.
    target_mixed_itl_ms: f64 = 0.0,
    max_itl_ratio: f64 = 2.5,
    spike_itl_ratio: f64 = 3.0,
    upscale_itl_ratio: f64 = 1.6,
};

/// Dynamic total-token cap for mixed prefill + decode steps.
/// Caps TOTAL `n_decode + n_prefill` to a multiple of `tile_bm`, preventing
/// `tile_bm + n_decode` tile spills and guarding decode ITL via step-latency EMA.
pub const MixedBatchPolicy = struct {
    cfg: MixedPolicyConfig,
    cap_mult: u32,
    min_mult: u32,
    max_mult: u32,
    ema_decode_ms: f64 = 0.0,
    ema_mixed_ms: f64 = 0.0,
    decode_samples: u32 = 0,
    mixed_samples: u32 = 0,
    probe_cooldown: u32 = 0,

    pub fn init(cfg: MixedPolicyConfig) MixedBatchPolicy {
        const bm = @max(@as(u32, 1), cfg.tile_bm);
        const max_m = @min(@max(cfg.max_chunk, bm), @max(bm, cfg.fast_path_max_m));
        const max_mult = @max(@as(u32, 1), max_m / bm);
        const min_m_req = if (cfg.min_fast_m > 0) @min(cfg.min_fast_m, max_m) else bm;
        const min_mult = std.math.clamp((min_m_req + bm - 1) / bm, 1, max_mult);
        const eff_cus = @max(@as(u32, 1), cfg.cu_count) *| @max(@as(u32, 1), cfg.tp_world);
        const raw_init: u32 = if (cfg.init_fast_m > 0)
            @max(@as(u32, 1), cfg.init_fast_m / bm)
        else if (max_mult >= 2 and eff_cus >= 160)
            2
        else
            1;
        const init_mult = std.math.clamp(raw_init, min_mult, max_mult);
        return .{
            .cfg = cfg,
            .cap_mult = init_mult,
            .min_mult = min_mult,
            .max_mult = max_mult,
        };
    }

    /// Total batch token cap (`n_decode + prefill_toks`), aligned to `tile_bm`.
    pub fn mixedTotalCap(self: *const MixedBatchPolicy, n_decode: usize) usize {
        if (n_decode == 0) return self.cfg.max_chunk;
        const bm: usize = @max(@as(usize, 1), self.cfg.tile_bm);
        return @min(@as(usize, self.cfg.max_chunk), @as(usize, self.cap_mult) * bm);
    }

    /// Remaining token budget available for prefill when `n_decode` slots are decoding.
    pub fn prefillBudget(self: *const MixedBatchPolicy, n_decode: usize) usize {
        if (n_decode == 0) return self.cfg.max_chunk;
        const cap = self.mixedTotalCap(n_decode);
        return cap -| n_decode;
    }

    /// Updates decode/mixed step EMAs and adapts `cap_mult` within `[min_mult, max_mult]`.
    pub fn observeStep(self: *MixedBatchPolicy, n_decode: usize, n_prefill: usize, step_ms: f64) void {
        if (n_decode == 0 or step_ms <= 0.0 or !std.math.isFinite(step_ms)) return;
        const alpha: f64 = 0.25;
        if (n_prefill == 0) {
            self.ema_decode_ms = if (self.decode_samples == 0)
                step_ms
            else
                (1.0 - alpha) * self.ema_decode_ms + alpha * step_ms;
            self.decode_samples +|= 1;
            return;
        }

        const full_cap = self.mixedTotalCap(n_decode);
        const bm: usize = @max(@as(usize, 1), self.cfg.tile_bm);
        const is_substantial = (n_decode + n_prefill) >= @min(full_cap, @max(bm, (full_cap * 3) / 4));
        if (is_substantial) {
            self.ema_mixed_ms = if (self.mixed_samples == 0)
                step_ms
            else
                (1.0 - alpha) * self.ema_mixed_ms + alpha * step_ms;
            self.mixed_samples +|= 1;
        }

        if (self.cfg.target_mixed_itl_ms > 0.0) {
            const ceil_ms = if (self.ema_decode_ms > 0.0)
                @max(self.cfg.target_mixed_itl_ms, self.ema_decode_ms * self.cfg.max_itl_ratio)
            else
                self.cfg.target_mixed_itl_ms;
            const spike_ms = ceil_ms * 1.25;
            const ema_over = is_substantial and self.mixed_samples >= 3 and self.ema_mixed_ms > ceil_ms;
            if ((ema_over or step_ms > spike_ms) and self.cap_mult > self.min_mult) {
                self.cap_mult -= 1;
                self.mixed_samples = 0;
                self.ema_mixed_ms = 0.0;
                self.probe_cooldown = 16;
                return;
            }
            if (self.probe_cooldown > 0) {
                self.probe_cooldown -= 1;
                return;
            }
            if (is_substantial and self.mixed_samples >= 4 and self.ema_mixed_ms < ceil_ms * 0.80 and self.cap_mult < self.max_mult) {
                self.cap_mult += 1;
                self.mixed_samples = 0;
                self.ema_mixed_ms = 0.0;
                self.probe_cooldown = 8;
            }
            return;
        }

        if (self.ema_decode_ms <= 0.0) return;
        const ema_ratio = if (self.mixed_samples > 0) self.ema_mixed_ms / self.ema_decode_ms else 0.0;
        const inst_ratio = step_ms / self.ema_decode_ms;

        if (((is_substantial and self.mixed_samples > 0 and ema_ratio > self.cfg.max_itl_ratio) or inst_ratio > self.cfg.spike_itl_ratio) and self.cap_mult > self.min_mult) {
            self.cap_mult -= 1;
            self.mixed_samples = 0;
            self.ema_mixed_ms = 0.0;
            self.probe_cooldown = 16;
            return;
        }
        if (self.probe_cooldown > 0) {
            self.probe_cooldown -= 1;
            return;
        }
        if (is_substantial and self.mixed_samples >= 4 and ema_ratio < self.cfg.upscale_itl_ratio and self.cap_mult < self.max_mult) {
            self.cap_mult += 1;
            self.mixed_samples = 0;
            self.ema_mixed_ms = 0.0;
            self.probe_cooldown = 8;
        }
    }
};

test "selectPrefillChunk scales by CU count and respects VRAM cap" {
    // V620 (72 CUs) with ample scratch budget -> 72 * 8 = 576 (default), or 768 with cu_tok_mult=11
    const v620 = selectPrefillChunk(.{
        .cu_count = 72,
        .avail_scratch_vram = 512 * 1024 * 1024,
        .scratch_base_bytes = 16 * 1024 * 1024,
        .scratch_bytes_per_tok = 480 * 1024,
    });
    try std.testing.expectEqual(@as(u32, 576), v620);

    const v620_q4 = selectPrefillChunk(.{
        .cu_count = 72,
        .avail_scratch_vram = 512 * 1024 * 1024,
        .scratch_base_bytes = 16 * 1024 * 1024,
        .scratch_bytes_per_tok = 480 * 1024,
        .max_chunk_cap = 768,
        .cu_tok_mult = 11,
    });
    try std.testing.expectEqual(@as(u32, 768), v620_q4);

    // Tight 24 GB XTX (96 CUs, raw target 768) bounded by ~260 MiB scratch budget -> 512 (never 1024)
    const xtx_tight = selectPrefillChunk(.{
        .cu_count = 96,
        .avail_scratch_vram = 260 * 1024 * 1024,
        .scratch_base_bytes = 12 * 1024 * 1024,
        .scratch_bytes_per_tok = 480 * 1024,
    });
    try std.testing.expectEqual(@as(u32, 512), xtx_tight);

    // Very small GPU (16 CUs) -> clamped up to min_chunk = 256
    const small_gpu = selectPrefillChunk(.{ .cu_count = 16 });
    try std.testing.expectEqual(@as(u32, 256), small_gpu);

    // Huge GPU (160 CUs) -> clamped to max_chunk_cap = 1024
    const big_gpu = selectPrefillChunk(.{ .cu_count = 160 });
    try std.testing.expectEqual(@as(u32, 1024), big_gpu);

    // Offload-aware chunk expansion scales up to 2048 when scratch fits, stays bounded when tight
    const off_xtx = selectOffloadPrefillChunk(.{
        .cu_count = 96,
        .avail_scratch_vram = 2 * 1024 * 1024 * 1024,
        .scratch_base_bytes = 64 * 1024 * 1024,
        .scratch_bytes_per_tok = 480 * 1024,
        .max_chunk_cap = 768,
        .cu_tok_mult = 11,
    }, true, 2048, 29);
    try std.testing.expectEqual(@as(u32, 2048), off_xtx);

    const off_tight = selectOffloadPrefillChunk(.{
        .cu_count = 96,
        .avail_scratch_vram = 512 * 1024 * 1024,
        .scratch_base_bytes = 64 * 1024 * 1024,
        .scratch_bytes_per_tok = 480 * 1024,
        .max_chunk_cap = 768,
        .cu_tok_mult = 11,
    }, true, 2048, 29);
    try std.testing.expectEqual(@as(u32, 896), off_tight);

    // Exhausted budget (0 or <= scratch_base_bytes) with per-token cost clamps to align_step, never unbounded
    try std.testing.expectEqual(@as(u32, 64), selectOffloadPrefillChunk(.{
        .cu_count = 96,
        .avail_scratch_vram = 0,
        .scratch_base_bytes = 32 * 1024 * 1024,
        .scratch_bytes_per_tok = 860 * 1024,
        .max_chunk_cap = 768,
        .cu_tok_mult = 11,
    }, true, 1024, 29));
    try std.testing.expectEqual(@as(u32, 64), selectOffloadPrefillChunk(.{
        .cu_count = 96,
        .avail_scratch_vram = 16 * 1024 * 1024,
        .scratch_base_bytes = 32 * 1024 * 1024,
        .scratch_bytes_per_tok = 860 * 1024,
        .max_chunk_cap = 768,
        .cu_tok_mult = 11,
    }, true, 1024, 29));

    const Ctx = struct {
        max_fit: u32,
        fn fits(self: @This(), chunk: u32) bool {
            return chunk <= self.max_fit;
        }
    };
    try std.testing.expectEqual(@as(u32, 2048), resolveChunkWithFallback(2048, 512, Ctx{ .max_fit = 2048 }, Ctx.fits));
    try std.testing.expectEqual(@as(u32, 1024), resolveChunkWithFallback(2048, 512, Ctx{ .max_fit = 1500 }, Ctx.fits));
    try std.testing.expectEqual(@as(u32, 512), resolveChunkWithFallback(2048, 512, Ctx{ .max_fit = 256 }, Ctx.fits));
}

test "MixedBatchPolicy prevents BM=32 tile spill and adapts on EMA latency" {
    // Qwen4 HI2 v5: tile_bm=32, min_fast_m=64 avoids M=32 dense_gemv cliff, adapts within [64, 128]
    var q4 = MixedBatchPolicy.init(.{
        .cu_count = 72,
        .tp_world = 1,
        .tile_bm = 32,
        .min_fast_m = 64,
        .init_fast_m = 128,
        .fast_path_max_m = 128,
        .max_chunk = 576,
        .target_mixed_itl_ms = 78.0,
    });
    try std.testing.expectEqual(@as(usize, 128), q4.mixedTotalCap(1));
    try std.testing.expectEqual(@as(usize, 127), q4.prefillBudget(1));
    try std.testing.expectEqual(@as(usize, 126), q4.prefillBudget(2));
    try std.testing.expectEqual(@as(usize, 124), q4.prefillBudget(4));
    try std.testing.expectEqual(@as(usize, 576), q4.prefillBudget(0));

    // Fast B=1 decode (12ms) + sustained M=128 > 78ms (3+ substantial steps) steps down to 96
    q4.observeStep(1, 0, 12.0);
    q4.observeStep(1, 127, 82.0);
    q4.observeStep(1, 127, 82.0);
    try std.testing.expectEqual(@as(usize, 128), q4.mixedTotalCap(1));
    q4.observeStep(1, 127, 82.0);
    try std.testing.expectEqual(@as(usize, 96), q4.mixedTotalCap(1));
    // Partial remainder chunk (e.g. 14 tokens) must not upscale cap_mult
    for (0..6) |_| q4.observeStep(1, 14, 42.0);
    try std.testing.expectEqual(@as(usize, 96), q4.mixedTotalCap(1));
    // Sustained 96-token overload steps down to 64, and stays floored at min_fast_m=64
    for (0..20) |_| q4.observeStep(1, 95, 95.0);
    try std.testing.expectEqual(@as(usize, 64), q4.mixedTotalCap(1));
    for (0..20) |_| q4.observeStep(1, 63, 95.0);
    try std.testing.expectEqual(@as(usize, 64), q4.mixedTotalCap(1));

    // Small unit-test max_chunk=32 safely clamps min_fast_m=64 down to 32
    var q4_small = MixedBatchPolicy.init(.{
        .cu_count = 72,
        .tp_world = 1,
        .tile_bm = 32,
        .min_fast_m = 64,
        .init_fast_m = 128,
        .fast_path_max_m = 128,
        .max_chunk = 32,
        .target_mixed_itl_ms = 78.0,
    });
    try std.testing.expectEqual(@as(usize, 32), q4_small.mixedTotalCap(1));
    try std.testing.expectEqual(@as(usize, 31), q4_small.prefillBudget(1));

    // Dense FP16 model (Inkling2 / LFM3): tile_bm=64, fast_path_max_m=576
    var dense = MixedBatchPolicy.init(.{
        .cu_count = 72,
        .tp_world = 1,
        .tile_bm = 64,
        .fast_path_max_m = 576,
        .max_chunk = 576,
    });
    try std.testing.expectEqual(@as(usize, 64), dense.mixedTotalCap(1));
    try std.testing.expectEqual(@as(usize, 63), dense.prefillBudget(1));

    // Fast mixed steps (< 1.6x decode) scale up to 128
    dense.observeStep(1, 0, 10.0);
    for (0..4) |_| dense.observeStep(1, 63, 14.0);
    try std.testing.expectEqual(@as(usize, 128), dense.mixedTotalCap(1));
    try std.testing.expectEqual(@as(usize, 126), dense.prefillBudget(2));

    // Spike (> 3.0x decode) steps down immediately back to 64
    dense.observeStep(1, 127, 45.0);
    try std.testing.expectEqual(@as(usize, 64), dense.mixedTotalCap(1));
}

test "selectAdaptivePrefillChunk shrinks across 64K-262K+ and c=1..16 while respecting bounds" {
    const k64: u32 = 64 * 1024;
    const k128: u32 = 128 * 1024;
    const k200: u32 = 200 * 1024;
    const k262: u32 = 262_144;
    const k512: u32 = 512 * 1024;

    // Pure prefill expands to max_scratch_chunk regardless of KV length or offload.
    for ([_]u32{ 0, k64, k128, k200, k262, k512 }) |kv| {
        try std.testing.expectEqual(@as(u32, 2048), selectAdaptivePrefillChunk(.{
            .pf_remaining = 4096,
            .pf_kv_len = kv,
            .n_dec = 0,
            .max_scratch_chunk = 2048,
        }));
    }

    // c=1 mixed decode smoothly shrinks 512 -> 384 -> 256 -> 192 -> 128 -> 64.
    try std.testing.expectEqual(@as(u32, 512), selectAdaptivePrefillChunk(.{ .pf_remaining = 4096, .pf_kv_len = 0, .n_dec = 1, .max_scratch_chunk = 2048 }));
    try std.testing.expectEqual(@as(u32, 384), selectAdaptivePrefillChunk(.{ .pf_remaining = 4096, .pf_kv_len = k64, .n_dec = 1, .max_scratch_chunk = 2048 }));
    try std.testing.expectEqual(@as(u32, 256), selectAdaptivePrefillChunk(.{ .pf_remaining = 4096, .pf_kv_len = k128, .n_dec = 1, .max_scratch_chunk = 2048 }));
    try std.testing.expectEqual(@as(u32, 192), selectAdaptivePrefillChunk(.{ .pf_remaining = 4096, .pf_kv_len = k200, .n_dec = 1, .max_scratch_chunk = 2048 }));
    try std.testing.expectEqual(@as(u32, 128), selectAdaptivePrefillChunk(.{ .pf_remaining = 4096, .pf_kv_len = k262, .n_dec = 1, .max_scratch_chunk = 2048 }));
    try std.testing.expectEqual(@as(u32, 64), selectAdaptivePrefillChunk(.{ .pf_remaining = 4096, .pf_kv_len = k512, .n_dec = 1, .max_scratch_chunk = 2048 }));

    // Long active decode KV protects decode ITL even when prefill request just started.
    try std.testing.expectEqual(@as(u32, 128), selectAdaptivePrefillChunk(.{
        .pf_remaining = 4096,
        .pf_kv_len = 0,
        .n_dec = 1,
        .max_dec_kv_len = k262,
        .max_scratch_chunk = 2048,
    }));

    // Monotonic non-increasing across both concurrency (c=1,4,8,16) and context (64K..262K+).
    const kvs = [_]u32{ 0, k64, k128, k200, k262, k512 };
    const cs = [_]usize{ 1, 4, 8, 16 };
    for (kvs, 0..) |kv, ki| {
        var prev_c: u32 = std.math.maxInt(u32);
        for (cs) |c| {
            const got = selectAdaptivePrefillChunk(.{
                .pf_remaining = 4096,
                .pf_kv_len = kv,
                .n_dec = c,
                .min_chunk = 64,
                .max_scratch_chunk = 2048,
                .align_step = 16,
            });
            try std.testing.expect(got >= 64 and got <= 2048);
            try std.testing.expect(got <= prev_c);
            prev_c = got;
            if (ki > 0) {
                const prev_kv = selectAdaptivePrefillChunk(.{
                    .pf_remaining = 4096,
                    .pf_kv_len = kvs[ki - 1],
                    .n_dec = c,
                    .min_chunk = 64,
                    .max_scratch_chunk = 2048,
                    .align_step = 16,
                });
                try std.testing.expect(got <= prev_kv);
            }
        }
    }

    // Specific concurrency checks at 128K and 262K.
    try std.testing.expectEqual(@as(u32, 176), selectAdaptivePrefillChunk(.{ .pf_remaining = 4096, .pf_kv_len = k128, .n_dec = 4, .max_scratch_chunk = 2048 }));
    try std.testing.expectEqual(@as(u32, 128), selectAdaptivePrefillChunk(.{ .pf_remaining = 4096, .pf_kv_len = k128, .n_dec = 8, .max_scratch_chunk = 2048 }));
    try std.testing.expectEqual(@as(u32, 80), selectAdaptivePrefillChunk(.{ .pf_remaining = 4096, .pf_kv_len = k128, .n_dec = 16, .max_scratch_chunk = 2048 }));
    try std.testing.expectEqual(@as(u32, 64), selectAdaptivePrefillChunk(.{ .pf_remaining = 4096, .pf_kv_len = k262, .n_dec = 16, .max_scratch_chunk = 2048 }));

    // Edge cases: zero lengths, pf_remaining < min_chunk, min_chunk > max_scratch_chunk, align_step = 0.
    try std.testing.expectEqual(@as(u32, 0), selectAdaptivePrefillChunk(.{ .pf_remaining = 0, .max_scratch_chunk = 1024 }));
    try std.testing.expectEqual(@as(u32, 0), selectAdaptivePrefillChunk(.{ .pf_remaining = 512, .max_scratch_chunk = 0 }));
    try std.testing.expectEqual(@as(u32, 37), selectAdaptivePrefillChunk(.{ .pf_remaining = 37, .n_dec = 1, .min_chunk = 64, .max_scratch_chunk = 1024 }));
    try std.testing.expectEqual(@as(u32, 256), selectAdaptivePrefillChunk(.{ .pf_remaining = 1024, .n_dec = 1, .min_chunk = 512, .max_scratch_chunk = 256 }));
    try std.testing.expectEqual(@as(u32, 12), selectAdaptivePrefillChunk(.{ .pf_remaining = 100, .n_dec = 1, .min_chunk = 12, .max_scratch_chunk = 12, .align_step = 16 }));
    try std.testing.expectEqual(@as(u32, 128), selectAdaptivePrefillChunk(.{ .pf_remaining = 1024, .pf_kv_len = k262, .n_dec = 1, .min_chunk = 64, .max_scratch_chunk = 1024, .align_step = 0 }));
}

test "selectAdaptivePrefillChunk and selectOffloadPrefillChunkHrm balance MoE offload H2D ratio" {
    const k128: u32 = 128 * 1024;

    // Resident (offload_active = false) ignores offload_prefetch_ratio.
    try std.testing.expectEqual(@as(u32, 256), selectAdaptivePrefillChunk(.{
        .pf_remaining = 4096,
        .pf_kv_len = k128,
        .n_dec = 1,
        .max_scratch_chunk = 2048,
        .align_step = 64,
        .offload_active = false,
        .offload_prefetch_ratio = 320.0,
    }));

    // Offload active with H2D ratio 320 lifts 128K c=1 chunk from 256 -> 320 (<= base_mixed_cap 512).
    try std.testing.expectEqual(@as(u32, 320), selectAdaptivePrefillChunk(.{
        .pf_remaining = 4096,
        .pf_kv_len = k128,
        .n_dec = 1,
        .max_scratch_chunk = 2048,
        .align_step = 64,
        .offload_active = true,
        .offload_prefetch_ratio = 320.0,
    }));

    // Huge H2D ratio stays clamped to base_mixed_cap (512) so mixed decode ITL is bounded.
    try std.testing.expectEqual(@as(u32, 512), selectAdaptivePrefillChunk(.{
        .pf_remaining = 4096,
        .pf_kv_len = k128,
        .n_dec = 1,
        .max_scratch_chunk = 2048,
        .align_step = 64,
        .offload_active = true,
        .offload_prefetch_ratio = 1000.0,
    }));

    // Tight ITL budget scale caps HRM uplift (512 * 0.5 = 256).
    try std.testing.expectEqual(@as(u32, 256), selectAdaptivePrefillChunk(.{
        .pf_remaining = 4096,
        .pf_kv_len = k128,
        .n_dec = 1,
        .max_scratch_chunk = 2048,
        .align_step = 64,
        .offload_active = true,
        .offload_prefetch_ratio = 512.0,
        .itl_budget_scale = 0.5,
    }));

    // Non-finite ratios / budget scales are safely ignored without panicking.
    try std.testing.expectEqual(@as(u32, 256), selectAdaptivePrefillChunk(.{
        .pf_remaining = 4096,
        .pf_kv_len = k128,
        .n_dec = 1,
        .max_scratch_chunk = 2048,
        .align_step = 64,
        .offload_active = true,
        .offload_prefetch_ratio = std.math.nan(f32),
        .itl_budget_scale = std.math.inf(f32),
    }));
    try std.testing.expectEqual(@as(u32, 256), selectAdaptivePrefillChunk(.{
        .pf_remaining = 4096,
        .pf_kv_len = k128,
        .n_dec = 1,
        .max_scratch_chunk = 2048,
        .align_step = 64,
        .offload_active = true,
        .offload_prefetch_ratio = std.math.inf(f32),
    }));
    // Very large finite ratio saturates cleanly to hrm_cap (512).
    try std.testing.expectEqual(@as(u32, 512), selectAdaptivePrefillChunk(.{
        .pf_remaining = 4096,
        .pf_kv_len = k128,
        .n_dec = 1,
        .max_scratch_chunk = 2048,
        .align_step = 64,
        .offload_active = true,
        .offload_prefetch_ratio = 1.0e20,
    }));

    // Init-time HRM offload sizing covers ceil(h2d/compute) while staying VRAM-bounded.
    const hrm_ample = selectOffloadPrefillChunkHrm(.{
        .cu_count = 72,
        .avail_scratch_vram = 2 * 1024 * 1024 * 1024,
        .scratch_base_bytes = 64 * 1024 * 1024,
        .scratch_bytes_per_tok = 480 * 1024,
        .max_chunk_cap = 768,
        .cu_tok_mult = 11,
    }, true, 2048, 12, 2.0, 0.002);
    try std.testing.expectEqual(@as(u32, 1024), hrm_ample);

    const hrm_tight = selectOffloadPrefillChunkHrm(.{
        .cu_count = 72,
        .avail_scratch_vram = 512 * 1024 * 1024,
        .scratch_base_bytes = 64 * 1024 * 1024,
        .scratch_bytes_per_tok = 480 * 1024,
        .max_chunk_cap = 768,
        .cu_tok_mult = 11,
    }, true, 2048, 12, 2.0, 0.002);
    try std.testing.expectEqual(@as(u32, 896), hrm_tight);

    const hrm_resident = selectOffloadPrefillChunkHrm(.{
        .cu_count = 72,
        .avail_scratch_vram = 2 * 1024 * 1024 * 1024,
        .scratch_base_bytes = 64 * 1024 * 1024,
        .scratch_bytes_per_tok = 480 * 1024,
        .max_chunk_cap = 768,
        .cu_tok_mult = 11,
    }, false, 2048, 29, 2.0, 0.002);
    try std.testing.expectEqual(@as(u32, 768), hrm_resident);
}
