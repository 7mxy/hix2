//! Pure, zero-dependency capability-driven host dispatch policy for RDNA1/2/3.
//! Derives runtime scheduling strictly from hardware properties with zero arch-string checks.

const std = @import("std");

pub const ArchCaps = struct {
    l3_infinity_cache_mb: u32,
    cu_count: u32,
    vgprs_per_simd: u32,
    vgpr_granule: u32,
    has_wmma_i8: bool,
    has_dot4_i8: bool,
    l2_mb: u32,
    vram_bytes: u64,
    max_waves_per_simd: u32 = 16,
};

pub const GemmMode = enum {
    wave32_sdot4,
    wmma_i8,
};

/// Decide whether a streaming weight load should bypass LLC/Infinity Cache (SLC).
/// Returns `false` when the device has no L3/MALL (`l3_infinity_cache_mb == 0`, e.g. RDNA1),
/// or when the access is not a single-pass streaming weight.
/// Uses the 75% LLC residency threshold matching `tools/kir/targets.zig:llcThresholdBytes`.
pub fn shouldUseSlc(
    caps: ArchCaps,
    working_set_bytes: u64,
    is_streaming_weight: bool,
) bool {
    if (!is_streaming_weight or caps.l3_infinity_cache_mb == 0) return false;
    const llc_bytes = @as(u64, caps.l3_infinity_cache_mb) * 1024 * 1024;
    const threshold_bytes = (llc_bytes * 3) / 4;
    return working_set_bytes > threshold_bytes;
}

/// Choose a dynamic Split-K factor from live CU count and tile geometry so small
/// spatial grids fill ~2 CTAs/CU without over-splitting short K dimensions.
pub fn chooseSplitK(
    caps: ArchCaps,
    m_tiles: u32,
    n_tiles: u32,
    k_tiles: u32,
    max_sk: u32,
) u32 {
    if (m_tiles == 0 or n_tiles == 0 or k_tiles <= 1 or max_sk <= 1) return 1;
    const cus = @max(@as(u32, 1), caps.cu_count);
    const spatial = @as(u64, m_tiles) * @as(u64, n_tiles);
    const target_ctas = @as(u64, 2) * cus;
    if (spatial >= target_ctas) return 1;

    const want_u64 = (target_ctas + spatial - 1) / spatial;
    const by_k = @max(@as(u32, 1), k_tiles / 4);
    const cap_u64: u64 = @min(by_k, max_sk);
    return @max(@as(u32, 1), @as(u32, @intCast(@min(want_u64, cap_u64))));
}

/// Return achievable Wave32 waves/SIMD for a kernel allocating `vgprs` VGPRs,
/// honoring the device's VGPR pool size, allocation granule, and wave ceiling.
pub fn defaultMinWavesForVgprs(caps: ArchCaps, vgprs: u32) u32 {
    const gran = @max(@as(u32, 1), caps.vgpr_granule);
    const clamped = @max(@as(u32, 1), vgprs);
    const alloc = @max(gran, ((clamped + gran - 1) / gran) * gran);
    if (caps.vgprs_per_simd < alloc) return 0;
    return @min(caps.max_waves_per_simd, caps.vgprs_per_simd / alloc);
}

/// Select the INT8 GEMM execution mode purely from hardware capability flags.
pub fn selectGemmMode(caps: ArchCaps, prefer_wmma: bool) GemmMode {
    if (prefer_wmma and caps.has_wmma_i8) return .wmma_i8;
    return .wave32_sdot4;
}

/// Epilogue / synchronization mode for work-centric Stream-K GEMM decomposition.
pub const StreamKEpilogueMode = enum {
    /// Full output tiles only; zero cross-CTA reduction or spin-wait barriers.
    data_parallel,
    /// Non-spinning, wait-free atomic-epilogue partial reduction.
    /// Deadlock-safe under arbitrary scheduling order and dynamic `SET_CU_MASK`.
    split_k_atomic,
    /// Cooperative Stream-K barrier reduction.
    /// Only emitted when `!cu_mask_restricted` and `max_concurrent_wgs >= stream_k_ctas`.
    stream_k_barrier,
};

/// Shared safety guard for cooperative inter-CTA barriers (`verify_mega`,
/// Stream-K barrier epilogue, and device-wide spin barriers). Under a
/// restricted `AMDKFD_IOC_SET_CU_MASK` partition, fewer CUs are schedulable
/// than the kernel's residency assumption, so cross-CTA spin-wait barriers can
/// deadlock. Always returns `false` when `cu_mask_restricted` is `true`.
pub inline fn canUseInterCtaBarrier(cu_mask_restricted: bool) bool {
    return !cu_mask_restricted;
}

/// Work-centric Stream-K GEMM partition plan derived strictly from `ArchCaps`.
pub const StreamKTilePlan = struct {
    mode: StreamKEpilogueMode,
    full_cu_count: u32,
    active_cu_count: u32,
    max_concurrent_wgs: u32,
    m_tiles: u32,
    n_tiles: u32,
    k_tiles: u32,
    total_output_tiles: u64,
    total_k_iters: u64,
    full_output_tiles: u64,
    split_output_tiles: u64,
    dp_tiles: u64,
    sk_tiles: u64,
    stream_k_ctas: u32,
    data_parallel_ctas: u32,
    total_ctas: u32,
    iters_per_sk_cta_min: u64,
    iters_per_sk_cta_max: u64,
    data_parallel_waves: u32,
    tail_wave_tiles: u64,
    cu_mask_restricted: bool,
    barrier_safe: bool,
    deadlock_guard_triggered: bool,
    split_k_factor: u32,
};

/// Exact K-iteration and output-tile range covered by one Stream-K CTA.
pub const StreamKTileRange = struct {
    cta_id: u32,
    tile_begin: u64,
    tile_end: u64,
    iter_begin: u64,
    iter_end: u64,
    is_split: bool,
};

/// Compute effective active CU count strictly from `ArchCaps.cu_count` and an optional
/// dynamic `SET_CU_MASK` popcount override (`null` uses full `caps.cu_count`; `0` stays `0`).
pub fn resolveActiveCuCount(caps: ArchCaps, active_cu_override: ?u32) u32 {
    if (active_cu_override) |active| return @min(caps.cu_count, active);
    return caps.cu_count;
}

/// Deterministic work-centric Stream-K GEMM decomposition planner (Osama et al. hybrid DP+SK).
///
/// Splits the final tail-plus-one wave across `active_cu_count` CTAs to eliminate tail-wave
/// quantization while keeping earlier full waves pure data-parallel (zero split overhead).
///
/// Deadlock-safety guard (mandatory):
///   Whenever dynamic `SET_CU_MASK` restricts active CUs (`active_cu_count < full_cu_count`)
///   or `max_concurrent_wgs < stream_k_ctas`, this planner NEVER emits `.stream_k_barrier`;
///   it deterministically falls back to wait-free `.split_k_atomic` (or `.data_parallel`
///   when K is unsplittable or `max_concurrent_wgs == 0`).
pub fn planStreamKGemm(
    caps: ArchCaps,
    m_tiles: u32,
    n_tiles: u32,
    k_tiles: u32,
    active_cu_override: ?u32,
    max_concurrent_wgs_override: ?u32,
    allow_barrier: bool,
) StreamKTilePlan {
    const full_cus = caps.cu_count;
    const active_cus = resolveActiveCuCount(caps, active_cu_override);
    const cu_mask_restricted = active_cus < full_cus;
    const max_wgs: u32 = max_concurrent_wgs_override orelse active_cus;

    const total_tiles: u64 = @as(u64, m_tiles) * @as(u64, n_tiles);
    const total_iters: u64 = total_tiles * @as(u64, k_tiles);

    if (full_cus == 0 or active_cus == 0 or m_tiles == 0 or n_tiles == 0 or k_tiles == 0) {
        return .{
            .mode = .data_parallel,
            .full_cu_count = full_cus,
            .active_cu_count = active_cus,
            .max_concurrent_wgs = max_wgs,
            .m_tiles = m_tiles,
            .n_tiles = n_tiles,
            .k_tiles = k_tiles,
            .total_output_tiles = total_tiles,
            .total_k_iters = total_iters,
            .full_output_tiles = 0,
            .split_output_tiles = 0,
            .dp_tiles = 0,
            .sk_tiles = 0,
            .stream_k_ctas = 0,
            .data_parallel_ctas = 0,
            .total_ctas = 0,
            .iters_per_sk_cta_min = 0,
            .iters_per_sk_cta_max = 0,
            .data_parallel_waves = 0,
            .tail_wave_tiles = 0,
            .cu_mask_restricted = cu_mask_restricted,
            .barrier_safe = false,
            .deadlock_guard_triggered = false,
            .split_k_factor = 1,
        };
    }

    const active_cus_u64: u64 = active_cus;
    const dp_waves_u64: u64 = (total_tiles + active_cus_u64 - 1) / active_cus_u64;
    const dp_waves: u32 = @intCast(@min(@as(u64, std.math.maxInt(u32)), dp_waves_u64));
    const tail_rem: u64 = total_tiles % active_cus_u64;
    const dp_ctas: u32 = @intCast(@min(@as(u64, std.math.maxInt(u32)), total_tiles));

    // Exact wave fit (no tail wave) or unsplittable K==1: pure data-parallel.
    if ((tail_rem == 0 and total_tiles >= active_cus_u64) or k_tiles == 1) {
        return .{
            .mode = .data_parallel,
            .full_cu_count = full_cus,
            .active_cu_count = active_cus,
            .max_concurrent_wgs = max_wgs,
            .m_tiles = m_tiles,
            .n_tiles = n_tiles,
            .k_tiles = k_tiles,
            .total_output_tiles = total_tiles,
            .total_k_iters = total_iters,
            .full_output_tiles = total_tiles,
            .split_output_tiles = 0,
            .dp_tiles = total_tiles,
            .sk_tiles = 0,
            .stream_k_ctas = 0,
            .data_parallel_ctas = dp_ctas,
            .total_ctas = dp_ctas,
            .iters_per_sk_cta_min = 0,
            .iters_per_sk_cta_max = 0,
            .data_parallel_waves = dp_waves,
            .tail_wave_tiles = tail_rem,
            .cu_mask_restricted = cu_mask_restricted,
            .barrier_safe = canUseInterCtaBarrier(cu_mask_restricted) and max_wgs >= active_cus,
            .deadlock_guard_triggered = false,
            .split_k_factor = 1,
        };
    }

    // Zero resident WG budget cannot sustain cooperative Stream-K; fall back cleanly to DP.
    if (max_wgs == 0) {
        return .{
            .mode = .data_parallel,
            .full_cu_count = full_cus,
            .active_cu_count = active_cus,
            .max_concurrent_wgs = 0,
            .m_tiles = m_tiles,
            .n_tiles = n_tiles,
            .k_tiles = k_tiles,
            .total_output_tiles = total_tiles,
            .total_k_iters = total_iters,
            .full_output_tiles = total_tiles,
            .split_output_tiles = 0,
            .dp_tiles = total_tiles,
            .sk_tiles = 0,
            .stream_k_ctas = 0,
            .data_parallel_ctas = dp_ctas,
            .total_ctas = dp_ctas,
            .iters_per_sk_cta_min = 0,
            .iters_per_sk_cta_max = 0,
            .data_parallel_waves = dp_waves,
            .tail_wave_tiles = tail_rem,
            .cu_mask_restricted = cu_mask_restricted,
            .barrier_safe = false,
            .deadlock_guard_triggered = allow_barrier,
            .split_k_factor = 1,
        };
    }

    // Hybrid DP+SK: peel off (full_waves - 1) full DP waves when total_tiles >= 2 * active_cus.
    const full_dp_waves: u64 = total_tiles / active_cus_u64;
    const dp_tiles: u64 = if (full_dp_waves >= 2) (full_dp_waves - 1) * active_cus_u64 else 0;
    const sk_tiles: u64 = total_tiles - dp_tiles;
    const k_u64: u64 = k_tiles;
    const sk_iters: u64 = sk_tiles * k_u64;
    const sk_ctas: u32 = @intCast(@min(active_cus_u64, sk_iters));
    const sk_ctas_u64: u64 = sk_ctas;

    const iters_min: u64 = sk_iters / sk_ctas_u64;
    const iters_max: u64 = (sk_iters + sk_ctas_u64 - 1) / sk_ctas_u64;

    // Count exact split tiles and maximum CTAs overlapping any single SK tile.
    var split_sk_tiles: u64 = 0;
    var has_last_split = false;
    var last_split_tile: u64 = 0;
    var cur_tile_splits: u32 = 1;
    var max_splits_per_tile: u32 = 1;

    var c: u64 = 1;
    while (c < sk_ctas_u64) : (c += 1) {
        const b: u64 = @intCast((@as(u128, c) * @as(u128, sk_iters)) / @as(u128, sk_ctas_u64));
        if (b % k_u64 != 0) {
            const t_idx = b / k_u64;
            if (!has_last_split or t_idx != last_split_tile) {
                split_sk_tiles += 1;
                has_last_split = true;
                last_split_tile = t_idx;
                cur_tile_splits = 2;
            } else {
                cur_tile_splits += 1;
            }
            if (cur_tile_splits > max_splits_per_tile) max_splits_per_tile = cur_tile_splits;
        }
    }

    const full_output_tiles = dp_tiles + (sk_tiles - split_sk_tiles);
    const needs_cross_cta_sync = split_sk_tiles > 0;
    const barrier_safe = canUseInterCtaBarrier(cu_mask_restricted) and (max_wgs >= sk_ctas);

    const mode: StreamKEpilogueMode = if (!needs_cross_cta_sync)
        .data_parallel
    else if (allow_barrier and barrier_safe)
        .stream_k_barrier
    else
        .split_k_atomic;

    const deadlock_guard_triggered = allow_barrier and needs_cross_cta_sync and !barrier_safe;
    const dp_ctas_out: u32 = @intCast(@min(@as(u64, std.math.maxInt(u32)), dp_tiles));
    const total_ctas_out: u32 = @intCast(@min(@as(u64, std.math.maxInt(u32)), @as(u64, dp_ctas_out) + @as(u64, sk_ctas)));

    return .{
        .mode = mode,
        .full_cu_count = full_cus,
        .active_cu_count = active_cus,
        .max_concurrent_wgs = max_wgs,
        .m_tiles = m_tiles,
        .n_tiles = n_tiles,
        .k_tiles = k_tiles,
        .total_output_tiles = total_tiles,
        .total_k_iters = total_iters,
        .full_output_tiles = full_output_tiles,
        .split_output_tiles = split_sk_tiles,
        .dp_tiles = dp_tiles,
        .sk_tiles = sk_tiles,
        .stream_k_ctas = if (needs_cross_cta_sync) sk_ctas else 0,
        .data_parallel_ctas = if (needs_cross_cta_sync) dp_ctas_out else total_ctas_out,
        .total_ctas = total_ctas_out,
        .iters_per_sk_cta_min = iters_min,
        .iters_per_sk_cta_max = iters_max,
        .data_parallel_waves = dp_waves,
        .tail_wave_tiles = tail_rem,
        .cu_mask_restricted = cu_mask_restricted,
        .barrier_safe = barrier_safe,
        .deadlock_guard_triggered = deadlock_guard_triggered,
        .split_k_factor = if (needs_cross_cta_sync) max_splits_per_tile else 1,
    };
}

/// Return the exact deterministic `(tile_begin..tile_end, iter_begin..iter_end)` range
/// assigned to Stream-K CTA `sk_cta_idx`.
pub fn streamKTileRange(plan: StreamKTilePlan, sk_cta_idx: u32) ?StreamKTileRange {
    if (plan.stream_k_ctas == 0 or sk_cta_idx >= plan.stream_k_ctas) return null;
    const k_u64: u64 = plan.k_tiles;
    const sk_iters: u64 = plan.sk_tiles * k_u64;
    const sk_ctas_u64: u64 = plan.stream_k_ctas;
    const idx: u64 = sk_cta_idx;
    const iter_begin: u64 = @intCast((@as(u128, idx) * @as(u128, sk_iters)) / @as(u128, sk_ctas_u64));
    const iter_end: u64 = @intCast((@as(u128, idx + 1) * @as(u128, sk_iters)) / @as(u128, sk_ctas_u64));
    const tile_begin: u64 = plan.dp_tiles + iter_begin / k_u64;
    const tile_end: u64 = plan.dp_tiles + (iter_end + k_u64 - 1) / k_u64;
    return .{
        .cta_id = sk_cta_idx,
        .tile_begin = tile_begin,
        .tile_end = tile_end,
        .iter_begin = plan.dp_tiles * k_u64 + iter_begin,
        .iter_end = plan.dp_tiles * k_u64 + iter_end,
        .is_split = (iter_begin % k_u64 != 0) or (iter_end % k_u64 != 0),
    };
}

const CAPS_GFX1011 = ArchCaps{
    .l3_infinity_cache_mb = 0,
    .cu_count = 36,
    .vgprs_per_simd = 1024,
    .vgpr_granule = 16,
    .has_wmma_i8 = false,
    .has_dot4_i8 = true,
    .l2_mb = 4,
    .vram_bytes = 16 * 1024 * 1024 * 1024,
    .max_waves_per_simd = 20,
};

const CAPS_GFX1030 = ArchCaps{
    .l3_infinity_cache_mb = 128,
    .cu_count = 72,
    .vgprs_per_simd = 1024,
    .vgpr_granule = 16,
    .has_wmma_i8 = false,
    .has_dot4_i8 = true,
    .l2_mb = 4,
    .vram_bytes = 32 * 1024 * 1024 * 1024,
};

const CAPS_GFX1100 = ArchCaps{
    .l3_infinity_cache_mb = 96,
    .cu_count = 96,
    .vgprs_per_simd = 1536,
    .vgpr_granule = 24,
    .has_wmma_i8 = true,
    .has_dot4_i8 = true,
    .l2_mb = 6,
    .vram_bytes = 24 * 1024 * 1024 * 1024,
};

const CAPS_GFX1102 = ArchCaps{
    .l3_infinity_cache_mb = 32,
    .cu_count = 32,
    .vgprs_per_simd = 1024,
    .vgpr_granule = 16,
    .has_wmma_i8 = true,
    .has_dot4_i8 = true,
    .l2_mb = 4,
    .vram_bytes = 8 * 1024 * 1024 * 1024,
};

test "shouldUseSlc respects L3/MALL presence, streaming flag, and LLC threshold" {
    const mib: u64 = 1024 * 1024;

    // RDNA1 (gfx1011) has no Infinity Cache / MALL -> never bypass LLC.
    try std.testing.expect(!shouldUseSlc(CAPS_GFX1011, 256 * mib, true));
    try std.testing.expect(!shouldUseSlc(CAPS_GFX1011, 0, true));

    // RDNA2 (gfx1030, 128 MiB L3 -> 96 MiB threshold).
    try std.testing.expect(!shouldUseSlc(CAPS_GFX1030, 64 * mib, true));
    try std.testing.expect(!shouldUseSlc(CAPS_GFX1030, 96 * mib, true));
    try std.testing.expect(shouldUseSlc(CAPS_GFX1030, 97 * mib, true));
    try std.testing.expect(!shouldUseSlc(CAPS_GFX1030, 256 * mib, false));

    // RDNA3 (gfx1100, 96 MiB L3 -> 72 MiB threshold).
    try std.testing.expect(!shouldUseSlc(CAPS_GFX1100, 72 * mib, true));
    try std.testing.expect(shouldUseSlc(CAPS_GFX1100, 80 * mib, true));
    try std.testing.expect(!shouldUseSlc(CAPS_GFX1100, 80 * mib, false));

    // RDNA3 Navi33 (gfx1102, 32 MiB L3 -> 24 MiB threshold).
    try std.testing.expect(!shouldUseSlc(CAPS_GFX1102, 24 * mib, true));
    try std.testing.expect(shouldUseSlc(CAPS_GFX1102, 25 * mib, true));
}

test "chooseSplitK scales monotonically with live CU count and respects K/max caps" {
    try std.testing.expectEqual(@as(u32, 4), chooseSplitK(CAPS_GFX1102, 4, 4, 64, 16));
    try std.testing.expectEqual(@as(u32, 5), chooseSplitK(CAPS_GFX1011, 4, 4, 64, 16));
    try std.testing.expectEqual(@as(u32, 9), chooseSplitK(CAPS_GFX1030, 4, 4, 64, 16));
    try std.testing.expectEqual(@as(u32, 12), chooseSplitK(CAPS_GFX1100, 4, 4, 64, 16));

    // Respects max_sk and k_tiles / 4 caps.
    try std.testing.expectEqual(@as(u32, 4), chooseSplitK(CAPS_GFX1100, 2, 2, 64, 4));
    try std.testing.expectEqual(@as(u32, 3), chooseSplitK(CAPS_GFX1100, 2, 2, 12, 16));

    // Large spatial grid or degenerate inputs never split.
    try std.testing.expectEqual(@as(u32, 1), chooseSplitK(CAPS_GFX1030, 16, 16, 64, 16));
    try std.testing.expectEqual(@as(u32, 1), chooseSplitK(CAPS_GFX1030, 0, 4, 64, 16));
    try std.testing.expectEqual(@as(u32, 1), chooseSplitK(CAPS_GFX1030, 4, 4, 1, 16));
    try std.testing.expectEqual(@as(u32, 1), chooseSplitK(CAPS_GFX1030, 4, 4, 64, 1));
}

test "defaultMinWavesForVgprs separates gfx1100 (1536/24) from gfx1102 (1024/16)" {
    // gfx1011 (1024, gran 16, max 20 waves/SIMD)
    try std.testing.expectEqual(@as(u32, 20), defaultMinWavesForVgprs(CAPS_GFX1011, 0));
    try std.testing.expectEqual(@as(u32, 20), defaultMinWavesForVgprs(CAPS_GFX1011, 48));
    try std.testing.expectEqual(@as(u32, 16), defaultMinWavesForVgprs(CAPS_GFX1011, 64));
    try std.testing.expectEqual(@as(u32, 8), defaultMinWavesForVgprs(CAPS_GFX1011, 128));

    // gfx1030 (1024, gran 16, max 16 waves/SIMD)
    try std.testing.expectEqual(@as(u32, 16), defaultMinWavesForVgprs(CAPS_GFX1030, 48));
    try std.testing.expectEqual(@as(u32, 16), defaultMinWavesForVgprs(CAPS_GFX1030, 64));
    try std.testing.expectEqual(@as(u32, 12), defaultMinWavesForVgprs(CAPS_GFX1030, 65));
    try std.testing.expectEqual(@as(u32, 8), defaultMinWavesForVgprs(CAPS_GFX1030, 128));
    try std.testing.expectEqual(@as(u32, 5), defaultMinWavesForVgprs(CAPS_GFX1030, 192));

    // gfx1100 (1536, gran 24, max 16 waves/SIMD)
    try std.testing.expectEqual(@as(u32, 16), defaultMinWavesForVgprs(CAPS_GFX1100, 96));
    try std.testing.expectEqual(@as(u32, 10), defaultMinWavesForVgprs(CAPS_GFX1100, 128));
    try std.testing.expectEqual(@as(u32, 8), defaultMinWavesForVgprs(CAPS_GFX1100, 192));
    try std.testing.expectEqual(@as(u32, 6), defaultMinWavesForVgprs(CAPS_GFX1100, 240));

    // gfx1102 (1024, gran 16, max 16 waves/SIMD) — must NOT inherit gfx1100/1101 pool.
    try std.testing.expectEqual(@as(u32, 10), defaultMinWavesForVgprs(CAPS_GFX1102, 96));
    try std.testing.expectEqual(@as(u32, 8), defaultMinWavesForVgprs(CAPS_GFX1102, 128));
    try std.testing.expectEqual(@as(u32, 5), defaultMinWavesForVgprs(CAPS_GFX1102, 192));
}

test "selectGemmMode dispatches purely from has_wmma_i8 capability" {
    try std.testing.expectEqual(GemmMode.wave32_sdot4, selectGemmMode(CAPS_GFX1011, false));
    try std.testing.expectEqual(GemmMode.wave32_sdot4, selectGemmMode(CAPS_GFX1011, true));
    try std.testing.expectEqual(GemmMode.wave32_sdot4, selectGemmMode(CAPS_GFX1030, false));
    try std.testing.expectEqual(GemmMode.wave32_sdot4, selectGemmMode(CAPS_GFX1030, true));
    try std.testing.expectEqual(GemmMode.wave32_sdot4, selectGemmMode(CAPS_GFX1100, false));
    try std.testing.expectEqual(GemmMode.wmma_i8, selectGemmMode(CAPS_GFX1100, true));
    try std.testing.expectEqual(GemmMode.wave32_sdot4, selectGemmMode(CAPS_GFX1102, false));
    try std.testing.expectEqual(GemmMode.wmma_i8, selectGemmMode(CAPS_GFX1102, true));
}

fn expectStreamKPartitionExact(plan: StreamKTilePlan) !void {
    if (plan.total_ctas == 0) {
        try std.testing.expectEqual(@as(u64, 0), plan.full_output_tiles);
        try std.testing.expectEqual(@as(u64, 0), plan.split_output_tiles);
        try std.testing.expectEqual(@as(u32, 0), plan.stream_k_ctas);
        return;
    }
    try std.testing.expectEqual(plan.total_output_tiles, plan.full_output_tiles + plan.split_output_tiles);
    try std.testing.expectEqual(plan.total_output_tiles, plan.dp_tiles + plan.sk_tiles);
    try std.testing.expect(plan.iters_per_sk_cta_max - plan.iters_per_sk_cta_min <= 1);
    if (plan.cu_mask_restricted or plan.max_concurrent_wgs < plan.stream_k_ctas) {
        try std.testing.expect(plan.mode != .stream_k_barrier);
    }
    if (plan.stream_k_ctas == 0) return;

    const k_u64: u64 = plan.k_tiles;
    var cursor: u64 = plan.dp_tiles * k_u64;
    for (0..plan.stream_k_ctas) |ci| {
        const r = streamKTileRange(plan, @intCast(ci)).?;
        try std.testing.expectEqual(cursor, r.iter_begin);
        try std.testing.expect(r.iter_end > r.iter_begin);
        const span = r.iter_end - r.iter_begin;
        try std.testing.expect(span >= plan.iters_per_sk_cta_min);
        try std.testing.expect(span <= plan.iters_per_sk_cta_max);
        cursor = r.iter_end;
    }
    try std.testing.expectEqual(plan.total_k_iters, cursor);
    try std.testing.expect(streamKTileRange(plan, plan.stream_k_ctas) == null);
}

test "planStreamKGemm handles 36/72/96 CUs, arbitrary CU counts, and odd (M,N,K)" {
    for ([_]ArchCaps{ CAPS_GFX1011, CAPS_GFX1030, CAPS_GFX1100 }) |caps| {
        // Exact full wave -> data-parallel, zero split tiles.
        const exact = planStreamKGemm(caps, 1, caps.cu_count, 64, null, null, true);
        try std.testing.expectEqual(StreamKEpilogueMode.data_parallel, exact.mode);
        try std.testing.expectEqual(@as(u64, 0), exact.split_output_tiles);
        try std.testing.expectEqual(@as(u32, 1), exact.split_k_factor);
        try expectStreamKPartitionExact(exact);

        // Tail wave of 1 tile -> cooperative Stream-K splits cus+1 tiles across cus CTAs.
        const tail1 = planStreamKGemm(caps, 1, caps.cu_count + 1, 64, null, null, true);
        try std.testing.expectEqual(StreamKEpilogueMode.stream_k_barrier, tail1.mode);
        try std.testing.expect(!tail1.deadlock_guard_triggered);
        try std.testing.expectEqual(caps.cu_count, tail1.stream_k_ctas);
        try expectStreamKPartitionExact(tail1);

        // 2 waves + 1 tail tile peels 1 full DP wave and splits cus+1 tiles.
        const w2_tail = planStreamKGemm(caps, 1, 2 * caps.cu_count + 1, 64, null, null, true);
        try std.testing.expectEqual(@as(u64, caps.cu_count), w2_tail.dp_tiles);
        try std.testing.expectEqual(@as(u64, caps.cu_count + 1), w2_tail.sk_tiles);
        try expectStreamKPartitionExact(w2_tail);
    }

    // Arbitrary non-multiple CU counts and odd (M, N, K) tile counts.
    for ([_]u32{ 13, 29, 37, 53, 81 }) |odd_cus| {
        var caps = CAPS_GFX1030;
        caps.cu_count = odd_cus;
        const p = planStreamKGemm(caps, 7, 11, 19, null, null, false);
        try std.testing.expectEqual(StreamKEpilogueMode.split_k_atomic, p.mode);
        try std.testing.expectEqual(odd_cus, p.active_cu_count);
        try std.testing.expect(!p.deadlock_guard_triggered);
        try expectStreamKPartitionExact(p);
    }

    // Under-filled grid with short K (sk_iters < active_cus) caps stream_k_ctas to sk_iters.
    const tiny_k = planStreamKGemm(CAPS_GFX1030, 1, 3, 2, null, null, true);
    try std.testing.expectEqual(@as(u32, 6), tiny_k.stream_k_ctas);
    try expectStreamKPartitionExact(tiny_k);
}

test "planStreamKGemm deadlock-safety guard blocks barrier under SET_CU_MASK and low residency" {
    // Restricted SET_CU_MASK: 18/36, 24/72, 48/96.
    const masks = [_]struct { caps: ArchCaps, active: u32, n: u32 }{
        .{ .caps = CAPS_GFX1011, .active = 18, .n = 19 },
        .{ .caps = CAPS_GFX1030, .active = 24, .n = 25 },
        .{ .caps = CAPS_GFX1100, .active = 48, .n = 49 },
    };
    for (masks) |m| {
        const p = planStreamKGemm(m.caps, 1, m.n, 64, m.active, m.active, true);
        try std.testing.expect(p.cu_mask_restricted);
        try std.testing.expect(!p.barrier_safe);
        try std.testing.expect(p.deadlock_guard_triggered);
        try std.testing.expectEqual(StreamKEpilogueMode.split_k_atomic, p.mode);
        try std.testing.expectEqual(m.active, p.stream_k_ctas);
        try expectStreamKPartitionExact(p);
    }

    // Full CUs, but max_concurrent_wgs < stream_k_ctas -> guard triggers.
    const low_wgs = planStreamKGemm(CAPS_GFX1100, 1, 97, 64, null, 48, true);
    try std.testing.expect(!low_wgs.cu_mask_restricted);
    try std.testing.expect(!low_wgs.barrier_safe);
    try std.testing.expect(low_wgs.deadlock_guard_triggered);
    try std.testing.expectEqual(StreamKEpilogueMode.split_k_atomic, low_wgs.mode);
    try expectStreamKPartitionExact(low_wgs);

    // Zero-WG budget -> safe data_parallel fallback.
    const zero_wgs = planStreamKGemm(CAPS_GFX1030, 1, 73, 64, null, 0, true);
    try std.testing.expectEqual(StreamKEpilogueMode.data_parallel, zero_wgs.mode);
    try std.testing.expect(zero_wgs.deadlock_guard_triggered);
    try std.testing.expectEqual(@as(u32, 0), zero_wgs.stream_k_ctas);
}

test "planStreamKGemm handles zero tiles, k_tiles=1, and zero active CUs cleanly" {
    for ([_][3]u32{ .{ 0, 4, 8 }, .{ 4, 0, 8 }, .{ 4, 4, 0 } }) |dims| {
        const z = planStreamKGemm(CAPS_GFX1030, dims[0], dims[1], dims[2], null, null, true);
        try std.testing.expectEqual(StreamKEpilogueMode.data_parallel, z.mode);
        try std.testing.expectEqual(@as(u32, 0), z.total_ctas);
        try expectStreamKPartitionExact(z);
    }

    const zero_cus = planStreamKGemm(CAPS_GFX1030, 4, 4, 64, 0, null, true);
    try std.testing.expectEqual(StreamKEpilogueMode.data_parallel, zero_cus.mode);
    try std.testing.expectEqual(@as(u32, 0), zero_cus.total_ctas);
    try std.testing.expect(zero_cus.cu_mask_restricted);

    const k1 = planStreamKGemm(CAPS_GFX1030, 1, 73, 1, null, null, true);
    try std.testing.expectEqual(StreamKEpilogueMode.data_parallel, k1.mode);
    try std.testing.expectEqual(@as(u32, 0), k1.stream_k_ctas);
    try std.testing.expectEqual(@as(u32, 73), k1.data_parallel_ctas);
    try expectStreamKPartitionExact(k1);
}

test "canUseInterCtaBarrier rejects restricted CU masks" {
    try std.testing.expect(canUseInterCtaBarrier(false));
    try std.testing.expect(!canUseInterCtaBarrier(true));
    const restricted = planStreamKGemm(CAPS_GFX1030, 1, 73, 64, 36, null, true);
    try std.testing.expect(restricted.cu_mask_restricted);
    try std.testing.expect(!restricted.barrier_safe);
    try std.testing.expectEqual(canUseInterCtaBarrier(restricted.cu_mask_restricted), restricted.barrier_safe);
}
