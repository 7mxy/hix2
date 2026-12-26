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
