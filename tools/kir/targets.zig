//! Canonical RDNA1 / RDNA2 / RDNA3 / RDNA4 hardware target specs for HIX2-KIR.
//! Single source of truth for `kir emit` and `tools/kir/planner.zig`.

const std = @import("std");

pub const ArchId = enum(usize) {
    gfx1010 = 0,
    gfx1011 = 1,
    gfx1012 = 2,
    gfx1030 = 3,
    gfx1031 = 4,
    gfx1100 = 5,
    gfx1101 = 6,
    gfx1102 = 7,
    gfx1103 = 8,
    gfx1150 = 9,
    gfx1151 = 10,
    gfx1200 = 11,
    gfx1201 = 12,
    gfx1036 = 13,

    pub fn name(self: ArchId) []const u8 {
        return @tagName(self);
    }
};

pub const ArchFamily = enum {
    rdna1,
    rdna2,
    rdna3,
    rdna4,

    pub fn name(self: ArchFamily) []const u8 {
        return @tagName(self);
    }
};

pub const WmmaMnk = struct {
    m: u16,
    n: u16,
    k: u16,
};

pub const VcnSpec = struct {
    vcn_major: u8,
    vcn_minor: u8,
    vcn_instances: u8,
    jpeg_rings: u8,
    unified_queue: bool,
    has_hw_jpeg: bool,
    direct_packetj_0x4000: bool,
    y_pitch_align_bytes: u32,
    height_align_px: u32,
    max_surface_dim: u32,
};

pub const TargetSpec = struct {
    id: ArchId,
    family: ArchFamily,
    default_cus: u32,
    wave_size: u32,
    simds_per_cu: u32,
    vgprs_per_simd: u32,
    vgpr_granule: u32,
    max_waves_per_simd: u32,
    lds_per_cu_bytes: u32,
    lds_alloc_granule: u32,
    lds_banks: u32,
    l0_kb: u32,
    l1_kb: u32,
    l2_mb: u32,
    l3_infinity_cache_mb: u32,
    cache_line_bytes: u32,
    has_dot4_i8: bool,
    has_dot8_i4: bool,
    has_dot2_f16: bool,
    has_wmma_f16: bool,
    has_wmma_bf16: bool,
    has_wmma_i8: bool,
    has_wmma_i4: bool,
    wmma_mnk: WmmaMnk,
    vcn: VcnSpec,

    pub fn name(self: TargetSpec) []const u8 {
        return self.id.name();
    }

    pub fn maxVgprsPerWave(self: TargetSpec) u32 {
        return @min(@as(u32, 256), self.vgprs_per_simd / self.simds_per_cu);
    }

    pub fn vgprBudgetForWaves(self: TargetSpec, min_waves: u32) u32 {
        if (min_waves == 0 or min_waves > self.max_waves_per_simd) return 0;
        const gran = @max(@as(u32, 1), self.vgpr_granule);
        const raw = ((self.vgprs_per_simd / min_waves) / gran) * gran;
        const hw_max = (@as(u32, 256) / gran) * gran;
        return @min(raw, hw_max);
    }

    pub fn defaultMaxVgprs(self: TargetSpec) u32 {
        return self.vgprBudgetForWaves(8);
    }

    pub fn hasMall(self: TargetSpec) bool {
        return self.l3_infinity_cache_mb > 0;
    }

    pub fn supportsPortableSdot4(self: TargetSpec) bool {
        return self.wave_size == 32 and self.has_dot4_i8;
    }

    pub fn supportsPortableFdot2(self: TargetSpec) bool {
        return self.wave_size == 32 and self.has_dot2_f16;
    }

    pub fn l1Bytes(self: TargetSpec) u64 {
        return @as(u64, self.l1_kb) * 1024;
    }

    pub fn l2Bytes(self: TargetSpec) u64 {
        return @as(u64, self.l2_mb) * 1024 * 1024;
    }

    pub fn l3Bytes(self: TargetSpec) u64 {
        return @as(u64, self.l3_infinity_cache_mb) * 1024 * 1024;
    }

    pub fn l3StripeBytes(self: TargetSpec) u64 {
        return self.l3Bytes();
    }

    pub fn llcThresholdBytes(self: TargetSpec) u64 {
        const l3_b = self.l3Bytes();
        const eff_llc: u64 = if (l3_b > 0) l3_b else self.l2Bytes() * 2;
        return (eff_llc * 3) / 4;
    }

    pub fn packedMatrixBytes(rows: u32, cols: u32, bpw_x16: u32) u64 {
        const bits = @as(u64, rows) * @as(u64, cols) * @as(u64, @max(@as(u32, 1), bpw_x16));
        return (bits + 127) / 128;
    }
};

pub const ArchPeakSpec = struct {
    peak_hbm_gbs: f64,
    peak_l3_gbs: f64,
    peak_fp16_tflops: f64,
};

pub const ALL_TARGETS = [_]TargetSpec{
    .{
        .id = .gfx1010,
        .family = .rdna1,
        .default_cus = 40,
        .wave_size = 32,
        .simds_per_cu = 2,
        .vgprs_per_simd = 1024,
        .vgpr_granule = 16,
        .max_waves_per_simd = 20,
        .lds_per_cu_bytes = 65536,
        .lds_alloc_granule = 512,
        .lds_banks = 32,
        .l0_kb = 16,
        .l1_kb = 128,
        .l2_mb = 4,
        .l3_infinity_cache_mb = 0,
        .cache_line_bytes = 128,
        .has_dot4_i8 = false,
        .has_dot8_i4 = false,
        .has_dot2_f16 = false,
        .has_wmma_f16 = false,
        .has_wmma_bf16 = false,
        .has_wmma_i8 = false,
        .has_wmma_i4 = false,
        .wmma_mnk = .{ .m = 0, .n = 0, .k = 0 },
        .vcn = .{
            .vcn_major = 2,
            .vcn_minor = 0,
            .vcn_instances = 1,
            .jpeg_rings = 1,
            .unified_queue = false,
            .has_hw_jpeg = true,
            .direct_packetj_0x4000 = true,
            .y_pitch_align_bytes = 256,
            .height_align_px = 16,
            .max_surface_dim = 16384,
        },
    },
    .{
        .id = .gfx1011,
        .family = .rdna1,
        .default_cus = 36,
        .wave_size = 32,
        .simds_per_cu = 2,
        .vgprs_per_simd = 1024,
        .vgpr_granule = 16,
        .max_waves_per_simd = 20,
        .lds_per_cu_bytes = 65536,
        .lds_alloc_granule = 512,
        .lds_banks = 32,
        .l0_kb = 16,
        .l1_kb = 128,
        .l2_mb = 4,
        .l3_infinity_cache_mb = 0,
        .cache_line_bytes = 128,
        .has_dot4_i8 = true,
        .has_dot8_i4 = false,
        .has_dot2_f16 = true,
        .has_wmma_f16 = false,
        .has_wmma_bf16 = false,
        .has_wmma_i8 = false,
        .has_wmma_i4 = false,
        .wmma_mnk = .{ .m = 0, .n = 0, .k = 0 },
        .vcn = .{
            .vcn_major = 2,
            .vcn_minor = 0,
            .vcn_instances = 1,
            .jpeg_rings = 1,
            .unified_queue = false,
            .has_hw_jpeg = true,
            .direct_packetj_0x4000 = true,
            .y_pitch_align_bytes = 256,
            .height_align_px = 16,
            .max_surface_dim = 16384,
        },
    },
    .{
        .id = .gfx1012,
        .family = .rdna1,
        .default_cus = 22,
        .wave_size = 32,
        .simds_per_cu = 2,
        .vgprs_per_simd = 1024,
        .vgpr_granule = 16,
        .max_waves_per_simd = 20,
        .lds_per_cu_bytes = 65536,
        .lds_alloc_granule = 512,
        .lds_banks = 32,
        .l0_kb = 16,
        .l1_kb = 128,
        .l2_mb = 4,
        .l3_infinity_cache_mb = 0,
        .cache_line_bytes = 128,
        .has_dot4_i8 = true,
        .has_dot8_i4 = false,
        .has_dot2_f16 = true,
        .has_wmma_f16 = false,
        .has_wmma_bf16 = false,
        .has_wmma_i8 = false,
        .has_wmma_i4 = false,
        .wmma_mnk = .{ .m = 0, .n = 0, .k = 0 },
        .vcn = .{
            .vcn_major = 2,
            .vcn_minor = 0,
            .vcn_instances = 1,
            .jpeg_rings = 1,
            .unified_queue = false,
            .has_hw_jpeg = true,
            .direct_packetj_0x4000 = true,
            .y_pitch_align_bytes = 256,
            .height_align_px = 16,
            .max_surface_dim = 16384,
        },
    },
    .{
        .id = .gfx1030,
        .family = .rdna2,
        .default_cus = 72,
        .wave_size = 32,
        .simds_per_cu = 2,
        .vgprs_per_simd = 1024,
        .vgpr_granule = 16,
        .max_waves_per_simd = 16,
        .lds_per_cu_bytes = 65536,
        .lds_alloc_granule = 1024,
        .lds_banks = 32,
        .l0_kb = 16,
        .l1_kb = 128,
        .l2_mb = 4,
        .l3_infinity_cache_mb = 128,
        .cache_line_bytes = 128,
        .has_dot4_i8 = true,
        .has_dot8_i4 = true,
        .has_dot2_f16 = true,
        .has_wmma_f16 = false,
        .has_wmma_bf16 = false,
        .has_wmma_i8 = false,
        .has_wmma_i4 = false,
        .wmma_mnk = .{ .m = 0, .n = 0, .k = 0 },
        .vcn = .{
            .vcn_major = 3,
            .vcn_minor = 0,
            .vcn_instances = 2,
            .jpeg_rings = 2,
            .unified_queue = false,
            .has_hw_jpeg = true,
            .direct_packetj_0x4000 = true,
            .y_pitch_align_bytes = 256,
            .height_align_px = 16,
            .max_surface_dim = 16384,
        },
    },
    .{
        .id = .gfx1031,
        .family = .rdna2,
        .default_cus = 40,
        .wave_size = 32,
        .simds_per_cu = 2,
        .vgprs_per_simd = 1024,
        .vgpr_granule = 16,
        .max_waves_per_simd = 16,
        .lds_per_cu_bytes = 65536,
        .lds_alloc_granule = 1024,
        .lds_banks = 32,
        .l0_kb = 16,
        .l1_kb = 128,
        .l2_mb = 3,
        .l3_infinity_cache_mb = 96,
        .cache_line_bytes = 128,
        .has_dot4_i8 = true,
        .has_dot8_i4 = true,
        .has_dot2_f16 = true,
        .has_wmma_f16 = false,
        .has_wmma_bf16 = false,
        .has_wmma_i8 = false,
        .has_wmma_i4 = false,
        .wmma_mnk = .{ .m = 0, .n = 0, .k = 0 },
        .vcn = .{
            .vcn_major = 3,
            .vcn_minor = 0,
            .vcn_instances = 1,
            .jpeg_rings = 1,
            .unified_queue = false,
            .has_hw_jpeg = true,
            .direct_packetj_0x4000 = true,
            .y_pitch_align_bytes = 256,
            .height_align_px = 16,
            .max_surface_dim = 16384,
        },
    },
    .{
        .id = .gfx1100,
        .family = .rdna3,
        .default_cus = 96,
        .wave_size = 32,
        .simds_per_cu = 2,
        .vgprs_per_simd = 1536,
        .vgpr_granule = 24,
        .max_waves_per_simd = 16,
        .lds_per_cu_bytes = 65536,
        .lds_alloc_granule = 1024,
        .lds_banks = 32,
        .l0_kb = 32,
        .l1_kb = 256,
        .l2_mb = 6,
        .l3_infinity_cache_mb = 96,
        .cache_line_bytes = 128,
        .has_dot4_i8 = true,
        .has_dot8_i4 = false,
        .has_dot2_f16 = true,
        .has_wmma_f16 = true,
        .has_wmma_bf16 = true,
        .has_wmma_i8 = true,
        .has_wmma_i4 = true,
        .wmma_mnk = .{ .m = 16, .n = 16, .k = 16 },
        .vcn = .{
            .vcn_major = 4,
            .vcn_minor = 0,
            .vcn_instances = 2,
            .jpeg_rings = 2,
            .unified_queue = true,
            .has_hw_jpeg = true,
            .direct_packetj_0x4000 = true,
            .y_pitch_align_bytes = 256,
            .height_align_px = 16,
            .max_surface_dim = 16384,
        },
    },
    .{
        .id = .gfx1101,
        .family = .rdna3,
        .default_cus = 60,
        .wave_size = 32,
        .simds_per_cu = 2,
        .vgprs_per_simd = 1536,
        .vgpr_granule = 24,
        .max_waves_per_simd = 16,
        .lds_per_cu_bytes = 65536,
        .lds_alloc_granule = 1024,
        .lds_banks = 32,
        .l0_kb = 32,
        .l1_kb = 256,
        .l2_mb = 4,
        .l3_infinity_cache_mb = 64,
        .cache_line_bytes = 128,
        .has_dot4_i8 = true,
        .has_dot8_i4 = false,
        .has_dot2_f16 = true,
        .has_wmma_f16 = true,
        .has_wmma_bf16 = true,
        .has_wmma_i8 = true,
        .has_wmma_i4 = true,
        .wmma_mnk = .{ .m = 16, .n = 16, .k = 16 },
        .vcn = .{
            .vcn_major = 4,
            .vcn_minor = 0,
            .vcn_instances = 1,
            .jpeg_rings = 1,
            .unified_queue = true,
            .has_hw_jpeg = true,
            .direct_packetj_0x4000 = true,
            .y_pitch_align_bytes = 256,
            .height_align_px = 16,
            .max_surface_dim = 16384,
        },
    },
    .{
        .id = .gfx1102,
        .family = .rdna3,
        .default_cus = 32,
        .wave_size = 32,
        .simds_per_cu = 2,
        .vgprs_per_simd = 1024,
        .vgpr_granule = 16,
        .max_waves_per_simd = 16,
        .lds_per_cu_bytes = 65536,
        .lds_alloc_granule = 1024,
        .lds_banks = 32,
        .l0_kb = 32,
        .l1_kb = 256,
        .l2_mb = 4,
        .l3_infinity_cache_mb = 32,
        .cache_line_bytes = 128,
        .has_dot4_i8 = true,
        .has_dot8_i4 = false,
        .has_dot2_f16 = true,
        .has_wmma_f16 = true,
        .has_wmma_bf16 = true,
        .has_wmma_i8 = true,
        .has_wmma_i4 = true,
        .wmma_mnk = .{ .m = 16, .n = 16, .k = 16 },
        .vcn = .{
            .vcn_major = 4,
            .vcn_minor = 0,
            .vcn_instances = 1,
            .jpeg_rings = 1,
            .unified_queue = true,
            .has_hw_jpeg = true,
            .direct_packetj_0x4000 = true,
            .y_pitch_align_bytes = 256,
            .height_align_px = 16,
            .max_surface_dim = 16384,
        },
    },
    .{
        .id = .gfx1103,
        .family = .rdna3,
        .default_cus = 12,
        .wave_size = 32,
        .simds_per_cu = 2,
        .vgprs_per_simd = 1024,
        .vgpr_granule = 16,
        .max_waves_per_simd = 16,
        .lds_per_cu_bytes = 65536,
        .lds_alloc_granule = 1024,
        .lds_banks = 32,
        .l0_kb = 32,
        .l1_kb = 256,
        .l2_mb = 2,
        .l3_infinity_cache_mb = 0,
        .cache_line_bytes = 128,
        .has_dot4_i8 = true,
        .has_dot8_i4 = false,
        .has_dot2_f16 = true,
        .has_wmma_f16 = true,
        .has_wmma_bf16 = true,
        .has_wmma_i8 = true,
        .has_wmma_i4 = true,
        .wmma_mnk = .{ .m = 16, .n = 16, .k = 16 },
        .vcn = .{
            .vcn_major = 4,
            .vcn_minor = 0,
            .vcn_instances = 1,
            .jpeg_rings = 1,
            .unified_queue = true,
            .has_hw_jpeg = true,
            .direct_packetj_0x4000 = true,
            .y_pitch_align_bytes = 256,
            .height_align_px = 16,
            .max_surface_dim = 16384,
        },
    },
    .{
        .id = .gfx1150,
        .family = .rdna3,
        .default_cus = 16,
        .wave_size = 32,
        .simds_per_cu = 2,
        .vgprs_per_simd = 1024,
        .vgpr_granule = 16,
        .max_waves_per_simd = 16,
        .lds_per_cu_bytes = 65536,
        .lds_alloc_granule = 1024,
        .lds_banks = 32,
        .l0_kb = 32,
        .l1_kb = 256,
        .l2_mb = 2,
        .l3_infinity_cache_mb = 0,
        .cache_line_bytes = 128,
        .has_dot4_i8 = true,
        .has_dot8_i4 = false,
        .has_dot2_f16 = true,
        .has_wmma_f16 = true,
        .has_wmma_bf16 = true,
        .has_wmma_i8 = true,
        .has_wmma_i4 = true,
        .wmma_mnk = .{ .m = 16, .n = 16, .k = 16 },
        .vcn = .{
            .vcn_major = 4,
            .vcn_minor = 0,
            .vcn_instances = 1,
            .jpeg_rings = 1,
            .unified_queue = true,
            .has_hw_jpeg = true,
            .direct_packetj_0x4000 = true,
            .y_pitch_align_bytes = 256,
            .height_align_px = 16,
            .max_surface_dim = 16384,
        },
    },
    .{
        .id = .gfx1151,
        .family = .rdna3,
        .default_cus = 40,
        .wave_size = 32,
        .simds_per_cu = 2,
        .vgprs_per_simd = 1536,
        .vgpr_granule = 24,
        .max_waves_per_simd = 16,
        .lds_per_cu_bytes = 65536,
        .lds_alloc_granule = 1024,
        .lds_banks = 32,
        .l0_kb = 32,
        .l1_kb = 256,
        .l2_mb = 4,
        .l3_infinity_cache_mb = 32,
        .cache_line_bytes = 128,
        .has_dot4_i8 = true,
        .has_dot8_i4 = false,
        .has_dot2_f16 = true,
        .has_wmma_f16 = true,
        .has_wmma_bf16 = true,
        .has_wmma_i8 = true,
        .has_wmma_i4 = true,
        .wmma_mnk = .{ .m = 16, .n = 16, .k = 16 },
        .vcn = .{
            .vcn_major = 4,
            .vcn_minor = 0,
            .vcn_instances = 2,
            .jpeg_rings = 2,
            .unified_queue = true,
            .has_hw_jpeg = true,
            .direct_packetj_0x4000 = true,
            .y_pitch_align_bytes = 256,
            .height_align_px = 16,
            .max_surface_dim = 16384,
        },
    },
    .{
        .id = .gfx1200,
        .family = .rdna4,
        .default_cus = 32,
        .wave_size = 32,
        .simds_per_cu = 2,
        .vgprs_per_simd = 1536,
        .vgpr_granule = 24,
        .max_waves_per_simd = 16,
        .lds_per_cu_bytes = 65536,
        .lds_alloc_granule = 1024,
        .lds_banks = 32,
        .l0_kb = 32,
        .l1_kb = 256,
        .l2_mb = 4,
        .l3_infinity_cache_mb = 32,
        .cache_line_bytes = 128,
        .has_dot4_i8 = true,
        .has_dot8_i4 = false,
        .has_dot2_f16 = true,
        .has_wmma_f16 = true,
        .has_wmma_bf16 = true,
        .has_wmma_i8 = true,
        .has_wmma_i4 = true,
        .wmma_mnk = .{ .m = 16, .n = 16, .k = 16 },
        .vcn = .{
            .vcn_major = 5,
            .vcn_minor = 0,
            .vcn_instances = 1,
            .jpeg_rings = 1,
            .unified_queue = true,
            .has_hw_jpeg = true,
            .direct_packetj_0x4000 = false,
            .y_pitch_align_bytes = 256,
            .height_align_px = 16,
            .max_surface_dim = 16384,
        },
    },
    .{
        .id = .gfx1201,
        .family = .rdna4,
        .default_cus = 64,
        .wave_size = 32,
        .simds_per_cu = 2,
        .vgprs_per_simd = 1536,
        .vgpr_granule = 24,
        .max_waves_per_simd = 16,
        .lds_per_cu_bytes = 65536,
        .lds_alloc_granule = 1024,
        .lds_banks = 32,
        .l0_kb = 32,
        .l1_kb = 256,
        .l2_mb = 8,
        .l3_infinity_cache_mb = 64,
        .cache_line_bytes = 128,
        .has_dot4_i8 = true,
        .has_dot8_i4 = false,
        .has_dot2_f16 = true,
        .has_wmma_f16 = true,
        .has_wmma_bf16 = true,
        .has_wmma_i8 = true,
        .has_wmma_i4 = true,
        .wmma_mnk = .{ .m = 16, .n = 16, .k = 16 },
        .vcn = .{
            .vcn_major = 5,
            .vcn_minor = 0,
            .vcn_instances = 1,
            .jpeg_rings = 1,
            .unified_queue = true,
            .has_hw_jpeg = true,
            .direct_packetj_0x4000 = false,
            .y_pitch_align_bytes = 256,
            .height_align_px = 16,
            .max_surface_dim = 16384,
        },
    },
    .{
        .id = .gfx1036,
        .family = .rdna2,
        .default_cus = 2,
        .wave_size = 32,
        .simds_per_cu = 2,
        .vgprs_per_simd = 1024,
        .vgpr_granule = 16,
        .max_waves_per_simd = 16,
        .lds_per_cu_bytes = 65536,
        .lds_alloc_granule = 1024,
        .lds_banks = 32,
        .l0_kb = 16,
        .l1_kb = 128,
        .l2_mb = 1,
        .l3_infinity_cache_mb = 0,
        .cache_line_bytes = 128,
        .has_dot4_i8 = true,
        .has_dot8_i4 = true,
        .has_dot2_f16 = true,
        .has_wmma_f16 = false,
        .has_wmma_bf16 = false,
        .has_wmma_i8 = false,
        .has_wmma_i4 = false,
        .wmma_mnk = .{ .m = 0, .n = 0, .k = 0 },
        .vcn = .{
            .vcn_major = 3,
            .vcn_minor = 1,
            .vcn_instances = 1,
            .jpeg_rings = 1,
            .unified_queue = false,
            .has_hw_jpeg = true,
            .direct_packetj_0x4000 = true,
            .y_pitch_align_bytes = 256,
            .height_align_px = 16,
            .max_surface_dim = 16384,
        },
    },
};

pub fn specFor(id: ArchId) TargetSpec {
    return ALL_TARGETS[@backingInt(id)];
}

pub fn peakSpecFor(id: ArchId) ArchPeakSpec {
    return switch (id) {
        .gfx1010 => .{ .peak_hbm_gbs = 448.0, .peak_l3_gbs = 448.0, .peak_fp16_tflops = 19.5 },
        .gfx1011 => .{ .peak_hbm_gbs = 512.0, .peak_l3_gbs = 512.0, .peak_fp16_tflops = 14.8 },
        .gfx1012 => .{ .peak_hbm_gbs = 224.0, .peak_l3_gbs = 224.0, .peak_fp16_tflops = 10.6 },
        .gfx1030 => .{ .peak_hbm_gbs = 512.0, .peak_l3_gbs = 1800.0, .peak_fp16_tflops = 20.0 },
        .gfx1031 => .{ .peak_hbm_gbs = 384.0, .peak_l3_gbs = 1200.0, .peak_fp16_tflops = 13.2 },
        .gfx1100 => .{ .peak_hbm_gbs = 960.0, .peak_l3_gbs = 3500.0, .peak_fp16_tflops = 122.0 },
        .gfx1101 => .{ .peak_hbm_gbs = 624.0, .peak_l3_gbs = 2200.0, .peak_fp16_tflops = 74.0 },
        .gfx1102 => .{ .peak_hbm_gbs = 288.0, .peak_l3_gbs = 1200.0, .peak_fp16_tflops = 43.5 },
        .gfx1103 => .{ .peak_hbm_gbs = 89.6, .peak_l3_gbs = 89.6, .peak_fp16_tflops = 16.5 },
        .gfx1150 => .{ .peak_hbm_gbs = 128.0, .peak_l3_gbs = 128.0, .peak_fp16_tflops = 30.0 },
        .gfx1151 => .{ .peak_hbm_gbs = 256.0, .peak_l3_gbs = 1000.0, .peak_fp16_tflops = 60.0 },
        .gfx1200 => .{ .peak_hbm_gbs = 640.0, .peak_l3_gbs = 2200.0, .peak_fp16_tflops = 72.0 },
        .gfx1201 => .{ .peak_hbm_gbs = 640.0, .peak_l3_gbs = 2400.0, .peak_fp16_tflops = 97.0 },
        .gfx1036 => .{ .peak_hbm_gbs = 83.2, .peak_l3_gbs = 83.2, .peak_fp16_tflops = 1.1 },
    };
}

/// Strip optional target feature suffixes (e.g. "gfx1030:xnack-") and lowercase.
pub fn normalizeArchBase(mcpu: []const u8, buf: *[64]u8) []const u8 {
    const colon = std.mem.indexOfScalar(u8, mcpu, ':') orelse mcpu.len;
    const trimmed = std.mem.trim(u8, mcpu[0..colon], " \t\r\n");
    const n = @min(trimmed.len, buf.len);
    for (0..n) |i| {
        buf[i] = std.ascii.toLower(trimmed[i]);
    }
    return buf[0..n];
}

pub fn parseArchName(raw_name: []const u8) ?ArchId {
    var buf: [64]u8 = undefined;
    const name = normalizeArchBase(raw_name, &buf);
    for (ALL_TARGETS) |t| {
        if (std.mem.eql(u8, name, t.id.name())) return t.id;
    }
    if (std.mem.startsWith(u8, name, "gfx101")) return .gfx1011;
    if (std.mem.startsWith(u8, name, "gfx103")) return .gfx1030;
    if (std.mem.startsWith(u8, name, "gfx110")) return .gfx1101;
    return null;
}

/// Return (vgprs_per_simd, wave32_occupancy_granularity) matching `check_isa.py`
/// across both canonical targets and Navi33/Phoenix2 (`gfx1102`/`gfx1103`).
pub fn vgprFileSpec(mcpu: []const u8) struct { vgprs_per_simd: u32, granule: u32 } {
    if (parseArchName(mcpu)) |id| {
        const s = specFor(id);
        return .{ .vgprs_per_simd = s.vgprs_per_simd, .granule = s.vgpr_granule };
    }
    return .{ .vgprs_per_simd = 1024, .granule = 16 };
}

pub fn ldsCuSpec(mcpu: []const u8) struct { lds_per_cu_bytes: u32, lds_alloc_granule: u32, simds_per_cu: u32, max_waves_per_simd: u32 } {
    if (parseArchName(mcpu)) |id| {
        const s = specFor(id);
        return .{
            .lds_per_cu_bytes = s.lds_per_cu_bytes,
            .lds_alloc_granule = s.lds_alloc_granule,
            .simds_per_cu = s.simds_per_cu,
            .max_waves_per_simd = s.max_waves_per_simd,
        };
    }
    return .{ .lds_per_cu_bytes = 65536, .lds_alloc_granule = 1024, .simds_per_cu = 2, .max_waves_per_simd = 16 };
}
