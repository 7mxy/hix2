//! HIX2-KIR-METAL target capabilities.
//! Deliberately separate from RDNA: threadgroup memory, SIMD-group width,
//! and Metal 4 NAX are not RDNA concepts. Shared schema lives in kir_common.

const std = @import("std");

pub const Family = enum { apple };

pub const KernelKind = enum {
    fwht128,
    viterbi_u24,
    hessian_gemm,
    gptq_update,
    gemm,
    moe_gemm,
    attention_mla,
    attention_gqa,
};

pub const TargetSpec = struct {
    id: []const u8,
    /// Metal GPU architecture identifier (e.g. `MTLDevice.architecture.name`).
    arch_name: []const u8 = "",
    family: Family,
    gpu_cores: u32,
    simd_width: u32,
    max_threads_per_threadgroup: u32,
    threadgroup_memory_bytes: u32,
    max_threadgroups_per_core: u32,
    has_metal4: bool,
    has_nax: bool,
    has_simdgroup_matrix: bool,

    pub fn supportsMetal4Nax(self: TargetSpec) bool {
        return self.has_metal4 and self.has_nax and self.simd_width == 32 and
            self.max_threads_per_threadgroup >= 128;
    }

    pub fn supportsSimdgroupMatrix(self: TargetSpec) bool {
        return self.has_simdgroup_matrix and self.simd_width == 32 and
            self.max_threads_per_threadgroup >= 128;
    }
};

pub const apple_m5 = TargetSpec{
    .id = "apple-m5",
    .arch_name = "AGXMetalG17X",
    .family = .apple,
    .gpu_cores = 0, // resolved from MTLDevice at runtime
    .simd_width = 32,
    .max_threads_per_threadgroup = 1024,
    .threadgroup_memory_bytes = 32 * 1024,
    .max_threadgroups_per_core = 0,
    .has_metal4 = true,
    .has_nax = true,
    .has_simdgroup_matrix = true,
};

pub const apple_m4 = TargetSpec{
    .id = "apple-m4",
    .arch_name = "AGXMetalG16X",
    .family = .apple,
    .gpu_cores = 0,
    .simd_width = 32,
    .max_threads_per_threadgroup = 1024,
    .threadgroup_memory_bytes = 32 * 1024,
    .max_threadgroups_per_core = 0,
    .has_metal4 = false,
    .has_nax = false,
    .has_simdgroup_matrix = true,
};

pub const apple_m3 = TargetSpec{
    .id = "apple-m3",
    .arch_name = "AGXMetalG15X",
    .family = .apple,
    .gpu_cores = 0,
    .simd_width = 32,
    .max_threads_per_threadgroup = 1024,
    .threadgroup_memory_bytes = 32 * 1024,
    .max_threadgroups_per_core = 0,
    .has_metal4 = false,
    .has_nax = false,
    .has_simdgroup_matrix = true,
};

pub const ALL_TARGETS = [_]TargetSpec{ apple_m5, apple_m4, apple_m3 };

pub fn forId(id: []const u8) ?TargetSpec {
    for (ALL_TARGETS) |t| if (std.mem.eql(u8, t.id, id)) return t;
    return null;
}

pub fn forArchName(arch_name: []const u8) ?TargetSpec {
    for (ALL_TARGETS) |t| {
        if (t.arch_name.len > 0 and std.mem.eql(u8, t.arch_name, arch_name)) return t;
    }
    return null;
}

test "apple target advertises metal4 and nax" {
    try std.testing.expect(apple_m5.has_metal4);
    try std.testing.expect(apple_m5.has_nax);
    try std.testing.expect(apple_m5.supportsMetal4Nax());
    try std.testing.expectEqual(@as(u32, 32), apple_m5.simd_width);
    try std.testing.expectEqualStrings("AGXMetalG17X", apple_m5.arch_name);
    try std.testing.expectEqual(@as(u32, 32 * 1024), apple_m5.threadgroup_memory_bytes);
}

test "apple m4/m3 fall back explicitly to metal 3.2 simdgroup_matrix" {
    try std.testing.expect(!apple_m4.supportsMetal4Nax());
    try std.testing.expect(apple_m4.supportsSimdgroupMatrix());
    try std.testing.expect(!apple_m3.supportsMetal4Nax());
    try std.testing.expect(apple_m3.supportsSimdgroupMatrix());
    try std.testing.expectEqualStrings("apple-m5", forArchName("AGXMetalG17X").?.id);
    try std.testing.expectEqualStrings("apple-m4", forArchName("AGXMetalG16X").?.id);
    try std.testing.expectEqualStrings("apple-m3", forArchName("AGXMetalG15X").?.id);
    try std.testing.expect(forArchName("AGXMetalUnknown") == null);
    try std.testing.expectEqualStrings("apple-m5", forId("apple-m5").?.id);
    try std.testing.expect(forId("gfx1030") == null);
}
