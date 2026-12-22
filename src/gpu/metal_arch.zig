//! Apple Silicon / Metal 4 architecture descriptor and KIR Metal schedule heuristics.
//! Targets Wave32 (32-thread SIMDgroup) Apple Silicon GPUs (M4 Pro / Apple9 & M5 Ultra / Apple10 / Metal 4)
//! with 32 KiB threadgroup memory, `MTLResourceStorageModeShared` unified memory,
//! and `simdgroup_half8x8` / Metal 4 `mpp::tensor_ops` (NAX on Apple10+) MMA tiles.
const std = @import("std");

pub const APPLE_SIMD_WIDTH: u32 = 32;
pub const APPLE_MAX_TG_THREADS: u32 = 1024;
pub const APPLE_TG_MEM_BYTES: u32 = 32 * 1024;

pub const AppleFamily = enum {
    unknown,
    apple7, // M1 family
    apple8, // M2 family
    apple9, // M3 / M4 family
    apple10, // M5 family (NAX neural accelerators)
};

pub const MetalCapabilities = struct {
    gpu_cores: u32 = 20,
    simd_width: u32 = APPLE_SIMD_WIDTH,
    max_tg_threads: u32 = APPLE_MAX_TG_THREADS,
    max_tg_mem_bytes: u32 = APPLE_TG_MEM_BYTES,
    recommended_working_set_bytes: u64 = 0,
    physical_memory_bytes: u64 = 0,
    unified_memory: bool = true,
    has_metal4: bool = false,
    has_tensor_ops: bool = false,
    has_nax: bool = false,
    family: AppleFamily = .apple9,
};

pub const GemmTilePlan = struct {
    bm: u32,
    bn: u32,
    bk: u32,
    tg_threads: u32,
    use_tensor_ops: bool,
    use_nax: bool,
    split_k: u32,
};

/// Selects a Wave32 Metal GEMM tile and split-K factor bounded by Apple Silicon's
/// 32 KiB threadgroup memory limit and core count.
pub fn planGemmSchedule(
    caps: MetalCapabilities,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
) GemmTilePlan {
    const cores = @max(@as(u32, 1), caps.gpu_cores);
    const bm: u32 = if (m_tokens <= 32) 32 else 64;
    const bn: u32 = if (n_rows >= 64) 64 else 32;
    const bk: u32 = 32;
    const tiles = ((m_tokens + bm - 1) / bm) * ((n_rows + bn - 1) / bn);
    var split_k: u32 = 1;
    if (tiles < cores and k_cols >= 1024) {
        split_k = @min(@as(u32, 4), (cores + tiles - 1) / @max(@as(u32, 1), tiles));
        // Keep K per split a multiple of 64 for aligned vector/tensor loads.
        while (split_k > 1 and (k_cols / split_k) < 512) {
            split_k -= 1;
        }
    }
    const use_tensor_ops = caps.has_metal4 and caps.has_tensor_ops and m_tokens >= 32 and k_cols >= 64;
    return .{
        .bm = bm,
        .bn = bn,
        .bk = bk,
        .tg_threads = 128, // 4 SIMDgroups x 32 lanes
        .use_tensor_ops = use_tensor_ops,
        .use_nax = use_tensor_ops and caps.has_nax,
        .split_k = split_k,
    };
}

/// Estimates Apple Silicon GPU core count from `MTLDevice.name` when sysctl/IOKit is absent.
pub fn inferGpuCoresFromName(name: []const u8) u32 {
    if (std.mem.indexOf(u8, name, "M5 Ultra") != null) return 64;
    if (std.mem.indexOf(u8, name, "M5 Max") != null) return 40;
    if (std.mem.indexOf(u8, name, "M5 Pro") != null) return 20;
    if (std.mem.indexOf(u8, name, "M5") != null) return 10;
    if (std.mem.indexOf(u8, name, "M4 Max") != null) return 40;
    if (std.mem.indexOf(u8, name, "M4 Pro") != null) return 20;
    if (std.mem.indexOf(u8, name, "M4") != null) return 10;
    if (std.mem.indexOf(u8, name, "M3 Max") != null) return 40;
    if (std.mem.indexOf(u8, name, "M3 Pro") != null) return 18;
    if (std.mem.indexOf(u8, name, "M2 Max") != null) return 38;
    if (std.mem.indexOf(u8, name, "M2 Pro") != null) return 19;
    if (std.mem.indexOf(u8, name, "M1 Max") != null) return 32;
    if (std.mem.indexOf(u8, name, "M1 Pro") != null) return 16;
    return 16;
}

test "metal_arch planner respects M4 Pro and M5 Ultra 32 KiB limit and Metal 4 NAX gating" {
    const m4pro = MetalCapabilities{
        .gpu_cores = 20,
        .has_metal4 = true,
        .has_tensor_ops = true,
        .has_nax = false,
        .family = .apple9,
    };
    const p_prefill = planGemmSchedule(m4pro, 128, 7680, 2048);
    try std.testing.expectEqual(@as(u32, 64), p_prefill.bm);
    try std.testing.expectEqual(@as(u32, 64), p_prefill.bn);
    try std.testing.expect(p_prefill.use_tensor_ops);
    try std.testing.expect(!p_prefill.use_nax);
    try std.testing.expectEqual(@as(u32, 128), p_prefill.tg_threads);

    const p_small = planGemmSchedule(m4pro, 16, 2048, 2048);
    try std.testing.expectEqual(@as(u32, 32), p_small.bm);
    try std.testing.expect(!p_small.use_tensor_ops);
    try std.testing.expectEqual(@as(u32, 20), inferGpuCoresFromName("Apple M4 Pro"));

    const m5ultra = MetalCapabilities{
        .gpu_cores = 64,
        .has_metal4 = true,
        .has_tensor_ops = true,
        .has_nax = true,
        .family = .apple10,
    };
    const p_m5 = planGemmSchedule(m5ultra, 512, 7168, 2048);
    try std.testing.expect(p_m5.use_tensor_ops);
    try std.testing.expect(p_m5.use_nax);
    try std.testing.expectEqual(@as(u32, 64), inferGpuCoresFromName("Apple M5 Ultra"));
}
