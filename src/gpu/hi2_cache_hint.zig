const std = @import("std");
const arch_spec = @import("arch_spec.zig");

pub const HI2V6_CACHE_HINT_SLC: u32 = 1;
pub const HI2V6_CACHE_HINT_NO_CID18: u32 = 2;
pub const HI2V6_CACHE_HINT_KIR_PREFETCH: u32 = 4;
pub const HI2V6_CACHE_HINT_DLC_BYPASS_MALL: u32 = 8;

pub const DlcBypassMode = enum {
    auto,
    on,
    off,
};

pub fn parseDlcBypassMode(raw: ?[]const u8) DlcBypassMode {
    const s = std.mem.trim(u8, raw orelse return .auto, " \t\r\n");
    if (s.len == 0 or std.ascii.eqlIgnoreCase(s, "auto")) return .auto;
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true")) return .on;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false")) return .off;
    return .auto;
}

/// Maps streaming policy + optional `HIX2_KIR_DLC_BYPASS=auto|1|0` override to
/// `Hix2V5GemvA8Args.use_slc` cache-hint bits (`0`, `1=SLC`, `8=DLC-only`), never
/// clobbering caller bit 1 (`NO_CID18`) or bit 2 (`HIX2_V5_KIR_PREFETCH_BIT`).
/// Defaults to automatic L3-aware selection.
pub fn hi2V6CacheHintBitsWithMode(spec: arch_spec.ArchSpec, m_tokens: u32, should_stream: bool, mode: DlcBypassMode) u32 {
    if (!should_stream) return 0;
    const use_dlc = spec.l3_infinity_cache_mb > 0 and switch (mode) {
        .auto => m_tokens <= 1,
        .on => true,
        .off => false,
    };
    return if (use_dlc) HI2V6_CACHE_HINT_DLC_BYPASS_MALL else HI2V6_CACHE_HINT_SLC;
}

pub fn hi2V6CacheHintBits(spec: arch_spec.ArchSpec, m_tokens: u32, should_stream: bool) u32 {
    return hi2V6CacheHintBitsWithMode(spec, m_tokens, should_stream, .auto);
}

test "hi2V6CacheHintBits selects DLC-only bit 3 without clobbering bits 1 or 2" {
    const g1 = arch_spec.specFor(.gfx1011);
    const v620 = arch_spec.specFor(.gfx1030);
    const xtx = arch_spec.specFor(.gfx1100);

    try std.testing.expectEqual(@as(u32, 0), hi2V6CacheHintBits(v620, 1, false));
    try std.testing.expectEqual(HI2V6_CACHE_HINT_DLC_BYPASS_MALL, hi2V6CacheHintBits(v620, 1, true));
    try std.testing.expectEqual(HI2V6_CACHE_HINT_DLC_BYPASS_MALL, hi2V6CacheHintBits(xtx, 1, true));
    try std.testing.expectEqual(HI2V6_CACHE_HINT_SLC, hi2V6CacheHintBits(g1, 1, true));
    try std.testing.expectEqual(HI2V6_CACHE_HINT_SLC, hi2V6CacheHintBits(v620, 4, true));
    try std.testing.expectEqual(HI2V6_CACHE_HINT_SLC, hi2V6CacheHintBits(xtx, 2, true));
    try std.testing.expectEqual(
        HI2V6_CACHE_HINT_DLC_BYPASS_MALL | HI2V6_CACHE_HINT_NO_CID18 | HI2V6_CACHE_HINT_KIR_PREFETCH,
        hi2V6CacheHintBits(v620, 1, true) | HI2V6_CACHE_HINT_NO_CID18 | HI2V6_CACHE_HINT_KIR_PREFETCH,
    );
    try std.testing.expectEqual(@as(u32, 0), HI2V6_CACHE_HINT_DLC_BYPASS_MALL & HI2V6_CACHE_HINT_KIR_PREFETCH);
    try std.testing.expectEqual(DlcBypassMode.auto, parseDlcBypassMode(null));
    try std.testing.expectEqual(DlcBypassMode.auto, parseDlcBypassMode("auto"));
    try std.testing.expectEqual(DlcBypassMode.on, parseDlcBypassMode("1"));
    try std.testing.expectEqual(DlcBypassMode.off, parseDlcBypassMode("0"));
    try std.testing.expectEqual(HI2V6_CACHE_HINT_SLC, hi2V6CacheHintBitsWithMode(v620, 1, true, .off));
    try std.testing.expectEqual(HI2V6_CACHE_HINT_DLC_BYPASS_MALL, hi2V6CacheHintBitsWithMode(v620, 4, true, .on));
    try std.testing.expectEqual(HI2V6_CACHE_HINT_SLC, hi2V6CacheHintBitsWithMode(g1, 1, true, .on));
}
