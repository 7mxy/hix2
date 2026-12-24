//! HIX2-KIR-METAL NAX GEMM / MoE / Attention / Hessian tile planner.
//!
//! Pure and deterministic: selectors allocate nothing, read no globals,
//! clock, or randomness, and return the same plan for the same problem and
//! capability inputs.
//!
//! - Hessian planner (`selectPlan` / `selectM5Plan`) keeps the exact legacy
//!   64x32x16 NAX / 16x16x16 scalar contract shared with
//!   `kernels/metal/quant/hessian_gemm.metal` and `tools/kir-metal/metal_hessian.m`.
//! - Inference planner (`selectInferencePlan` / `selectM5InferencePlan`) plans
//!   GEMM, MoE, and Attention QK/PV tiles for Apple M5 Metal 4 NAX
//!   (`BM ∈ {8,16,32,64}`, `BN ∈ {32,64,128}`, `BK ∈ {32,64,128}`), verifies
//!   the 32 KiB threadgroup memory budget, selects SIMDgroup count, and falls
//!   back explicitly to Metal 3.2 `simdgroup_matrix` (or scalar if even
//!   `simdgroup_matrix` is unavailable).

const std = @import("std");
const targets = @import("targets.zig");

/// Kernel flags shared with kernels/metal/quant/hessian_gemm.metal.
pub const kernel_flag_accumulate: u32 = 1;
pub const kernel_flag_transpose_left: u32 = 2;

/// Matrix product problem for the Hessian/GEMM kernel.
///
/// C = (transpose_left ? A^T : A) * B, optionally C = C + product.
/// - NN (transpose_left=false): A row-major [m, k], B row-major [k, n].
/// - TN (transpose_left=true):  A row-major [k, m], B row-major [k, n].
/// Hessian H = X^T X uses TN with A = B = X stored row-major [samples, k]:
/// m = n = k_features, k = samples.
pub const TileProblem = struct {
    m: u32,
    n: u32,
    k: u32,
    transpose_left: bool = false,
    accumulate: bool = false,
};

/// Capability assumptions used to admit Metal 4 NAX or Metal 3.2 simdgroup_matrix.
pub const M5Capabilities = struct {
    simd_width: u32,
    max_threads_per_threadgroup: u32,
    threadgroup_memory_bytes: u32,
    has_metal4: bool,
    has_nax: bool,
    has_simdgroup_matrix: bool,
};

pub const m5_capabilities = capabilitiesFromTarget(targets.apple_m5);
pub const m4_capabilities = capabilitiesFromTarget(targets.apple_m4);
pub const m3_capabilities = capabilitiesFromTarget(targets.apple_m3);

pub fn capabilitiesFromTarget(spec: targets.TargetSpec) M5Capabilities {
    return .{
        .simd_width = spec.simd_width,
        .max_threads_per_threadgroup = spec.max_threads_per_threadgroup,
        .threadgroup_memory_bytes = spec.threadgroup_memory_bytes,
        .has_metal4 = spec.has_metal4,
        .has_nax = spec.has_nax,
        .has_simdgroup_matrix = spec.has_simdgroup_matrix,
    };
}

// Tile/launch contract shared with kernels/metal/quant/hessian_gemm.metal.
pub const nax_tile_m: u32 = 64;
pub const nax_tile_n: u32 = 32;
pub const nax_tile_k: u32 = 16;
pub const nax_simdgroups: u32 = 4;
pub const fallback_tile_m: u32 = 16;
pub const fallback_tile_n: u32 = 16;
pub const fallback_tile_k: u32 = 16;
pub const fallback_threads: u32 = 256;
pub const fallback_shared_bytes: u32 =
    (fallback_tile_m * fallback_tile_k + fallback_tile_k * fallback_tile_n) * @sizeOf(f32);

pub const nax_kernel_name = "kir_metal_hessian_gemm_nax";
pub const fallback_kernel_name = "kir_metal_hessian_gemm_fallback";

pub const Path = enum { nax_tensor, fallback_scalar };

pub const FallbackReason = enum {
    none,
    metal4_unavailable,
    nax_unavailable,
    simd_width_unsupported,
    threadgroup_unsupported,
    threadgroup_memory_exceeded,
};

pub const Plan = struct {
    path: Path,
    uses_nax: bool,
    fallback_reason: FallbackReason,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    /// Reduction-dimension chunk consumed per inner kernel step.
    k_block: u32,
    threads_per_threadgroup: u32,
    simdgroups: u32,
    /// Threadgroups along M; both kernels read this from tgid.y.
    grid_m: u32,
    /// Threadgroups along N; both kernels read this from tgid.x.
    grid_n: u32,
    k_blocks: u32,
    kernel_flags: u32,
    kernel_name: []const u8,
};

pub const PlanError = error{
    InvalidProblem,
    UnsupportedCapability,
    ThreadgroupMemoryExceeded,
};

fn ceilDiv(n: u32, d: u32) PlanError!u32 {
    if (d == 0) return error.InvalidProblem;
    const q = (@as(u64, n) + @as(u64, d) - 1) / @as(u64, d);
    if (q > std.math.maxInt(u32)) return error.InvalidProblem;
    return @intCast(q);
}

/// True only when Metal 4 tensor ops and NAX are both advertised for the
/// launch geometry assumed by the NAX kernel (four 32-wide SIMD groups).
pub fn supportsNax(caps: M5Capabilities) bool {
    return caps.has_metal4 and caps.has_nax and caps.simd_width == 32 and
        caps.max_threads_per_threadgroup >= nax_simdgroups * caps.simd_width;
}

/// True when Metal 3.2 `simdgroup_matrix` can run with 32-wide SIMDgroups.
pub fn supportsSimdgroupMatrix(caps: M5Capabilities) bool {
    return caps.has_simdgroup_matrix and caps.simd_width == 32 and
        caps.max_threads_per_threadgroup >= 128;
}

fn fallbackReason(caps: M5Capabilities) FallbackReason {
    if (!caps.has_metal4) return .metal4_unavailable;
    if (!caps.has_nax) return .nax_unavailable;
    if (caps.simd_width != 32) return .simd_width_unsupported;
    return .threadgroup_unsupported;
}

/// Pure deterministic Hessian/GEMM selector: same (problem, caps) always yields the same plan.
/// Missing Metal 4 or NAX capability always selects the explicit scalar fallback.
pub fn selectPlan(problem: TileProblem, caps: M5Capabilities) PlanError!Plan {
    if (problem.m == 0 or problem.n == 0 or problem.k == 0) return error.InvalidProblem;

    const flags: u32 = (if (problem.accumulate) kernel_flag_accumulate else 0) |
        (if (problem.transpose_left) kernel_flag_transpose_left else 0);

    var path: Path = .nax_tensor;
    var reason: FallbackReason = .none;
    var tile_m: u32 = nax_tile_m;
    var tile_n: u32 = nax_tile_n;
    var tile_k: u32 = nax_tile_k;
    var k_block: u32 = nax_tile_k;
    var threads: u32 = nax_simdgroups * 32;
    var simdgroups: u32 = nax_simdgroups;
    var kernel_name: []const u8 = nax_kernel_name;

    if (!supportsNax(caps)) {
        path = .fallback_scalar;
        reason = fallbackReason(caps);
        if (caps.max_threads_per_threadgroup < fallback_threads or
            caps.threadgroup_memory_bytes < fallback_shared_bytes)
        {
            return error.UnsupportedCapability;
        }
        tile_m = fallback_tile_m;
        tile_n = fallback_tile_n;
        tile_k = fallback_tile_k;
        k_block = fallback_tile_k;
        threads = fallback_threads;
        simdgroups = if (caps.simd_width == 0) 0 else threads / caps.simd_width;
        kernel_name = fallback_kernel_name;
    }

    return .{
        .path = path,
        .uses_nax = path == .nax_tensor,
        .fallback_reason = reason,
        .tile_m = tile_m,
        .tile_n = tile_n,
        .tile_k = tile_k,
        .k_block = k_block,
        .threads_per_threadgroup = threads,
        .simdgroups = simdgroups,
        .grid_m = try ceilDiv(problem.m, tile_m),
        .grid_n = try ceilDiv(problem.n, tile_n),
        .k_blocks = try ceilDiv(problem.k, k_block),
        .kernel_flags = flags,
        .kernel_name = kernel_name,
    };
}

/// Convenience selector for the assumed Apple M5 target.
pub fn selectM5Plan(problem: TileProblem) PlanError!Plan {
    return selectPlan(problem, m5_capabilities);
}

// ---------------------------------------------------------------------------
// Generalized Inference Planner: GEMM / MoE / Attention (Metal 4 NAX + 3.2 simdgroup_matrix)
// ---------------------------------------------------------------------------

pub const inference_tile_m_set = [_]u32{ 8, 16, 32, 64 };
pub const inference_tile_n_set = [_]u32{ 32, 64, 128 };
pub const inference_tile_k_set = [_]u32{ 32, 64, 128 };

pub const WorkloadKind = enum {
    hessian_gemm,
    gemm,
    moe_gemm,
    attention_qk,
    attention_pv,
};

pub const TileDType = enum {
    f32,
    f16,
    bf16,
    i8,
    u8,
    i32,

    pub fn byteSize(self: TileDType) u32 {
        return switch (self) {
            .i8, .u8 => 1,
            .f16, .bf16 => 2,
            .f32, .i32 => 4,
        };
    }

    pub fn isSimdgroupMatrixOperand(self: TileDType) bool {
        return self == .f16 or self == .f32 or self == .bf16;
    }
};

pub const ExecutionPath = enum {
    nax_tensor,
    simdgroup_matrix,
    fallback_scalar,
};

pub const InferenceTileProblem = struct {
    workload: WorkloadKind = .gemm,
    /// Rows of output tile domain (tokens for GEMM/MoE, query rows/heads for Attention).
    m: u32,
    /// Cols of output tile domain (out_features for GEMM/MoE, kv_tile for QK, value_dim for PV).
    n: u32,
    /// Reduction dim (in_features for GEMM/MoE, head_dim for QK, kv_tile for PV).
    k: u32,
    /// Optional batch / head / expert group multiplier for launch accounting.
    batch_or_heads: u32 = 1,
    a_dtype: TileDType = .f16,
    b_dtype: TileDType = .f16,
    c_dtype: TileDType = .f32,
    transpose_left: bool = false,
    transpose_right: bool = true,
    accumulate: bool = true,
    /// Pipeline staging depth in threadgroup memory (1 = single-buffered, 2 = double-buffered).
    stages: u32 = 1,
    /// Extra per-row padding bytes in threadgroup tiles (bank-conflict avoidance).
    pad_bytes: u32 = 0,
    /// Stage operands A, B, and/or C in threadgroup memory.
    stage_a: bool = true,
    stage_b: bool = true,
    stage_c: bool = false,
    relaxed_precision: bool = false,
};

pub const ThreadgroupBreakdown = struct {
    a_bytes: u32,
    b_bytes: u32,
    c_bytes: u32,
    total_bytes: u32,
};

pub const InferencePlan = struct {
    workload: WorkloadKind,
    path: ExecutionPath,
    uses_nax: bool,
    uses_simdgroup_matrix: bool,
    fallback_reason: FallbackReason,
    metal_std_hint: []const u8,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    stages: u32,
    simdgroups: u32,
    threads_per_threadgroup: u32,
    a_tg_bytes: u32,
    b_tg_bytes: u32,
    c_tg_bytes: u32,
    threadgroup_bytes: u32,
    fits_threadgroup_memory: bool,
    grid_m: u32,
    grid_n: u32,
    grid_z: u32,
    k_blocks: u32,
    relaxed_precision: bool,
};

fn isAllowedDim(comptime allowed: []const u32, v: u32) bool {
    for (allowed) |x| {
        if (x == v) return true;
    }
    return false;
}

/// Computes exact overflow-safe threadgroup byte footprint for staged A/B/C tiles.
/// A is laid out as `BM` rows x (`BK * sizeof(A) + pad_bytes`),
/// B is laid out as `BN` rows x (`BK * sizeof(B) + pad_bytes`) when `transpose_right`
/// or `BK` rows x (`BN * sizeof(B) + pad_bytes`) when `!transpose_right`,
/// C is laid out as `BM` rows x (`BN * sizeof(C) + pad_bytes`).
/// Only A and B are multiplied by `stages` (C accumulator stays resident per CTA).
pub fn computeThreadgroupBytes(
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    a_dtype: TileDType,
    b_dtype: TileDType,
    c_dtype: TileDType,
    transpose_left: bool,
    transpose_right: bool,
    stages: u32,
    pad_bytes: u32,
    stage_a: bool,
    stage_b: bool,
    stage_c: bool,
) PlanError!ThreadgroupBreakdown {
    if (tile_m == 0 or tile_n == 0 or tile_k == 0 or stages == 0) {
        return error.InvalidProblem;
    }

    const a_rows: u64 = if (transpose_left) tile_k else tile_m;
    const a_cols: u64 = if (transpose_left) tile_m else tile_k;
    const b_rows: u64 = if (transpose_right) tile_n else tile_k;
    const b_cols: u64 = if (transpose_right) tile_k else tile_n;

    const a_row_bytes: u64 = a_cols * a_dtype.byteSize() + pad_bytes;
    const b_row_bytes: u64 = b_cols * b_dtype.byteSize() + pad_bytes;
    const c_row_bytes: u64 = @as(u64, tile_n) * c_dtype.byteSize() + pad_bytes;

    const a_bytes: u64 = if (stage_a) a_rows * a_row_bytes * stages else 0;
    const b_bytes: u64 = if (stage_b) b_rows * b_row_bytes * stages else 0;
    const c_bytes: u64 = if (stage_c) @as(u64, tile_m) * c_row_bytes else 0;
    const total: u64 = a_bytes + b_bytes + c_bytes;

    if (total > std.math.maxInt(u32)) return error.ThreadgroupMemoryExceeded;
    return .{
        .a_bytes = @intCast(a_bytes),
        .b_bytes = @intCast(b_bytes),
        .c_bytes = @intCast(c_bytes),
        .total_bytes = @intCast(total),
    };
}

/// Validates an explicit candidate tile against the discrete NAX set and hardware limits.
pub fn verifyCandidateTile(
    problem: InferenceTileProblem,
    caps: M5Capabilities,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    simdgroups: u32,
) PlanError!ThreadgroupBreakdown {
    if (problem.m == 0 or problem.n == 0 or problem.k == 0 or problem.batch_or_heads == 0) {
        return error.InvalidProblem;
    }
    if (problem.stages == 0 or problem.stages > 2) return error.InvalidProblem;
    if (!isAllowedDim(&inference_tile_m_set, tile_m) or
        !isAllowedDim(&inference_tile_n_set, tile_n) or
        !isAllowedDim(&inference_tile_k_set, tile_k))
    {
        return error.InvalidProblem;
    }
    if (simdgroups != 1 and simdgroups != 2 and simdgroups != 4 and simdgroups != 8) {
        return error.InvalidProblem;
    }
    if (caps.simd_width == 0 or simdgroups * caps.simd_width > caps.max_threads_per_threadgroup) {
        return error.UnsupportedCapability;
    }
    const tg = try computeThreadgroupBytes(
        tile_m,
        tile_n,
        tile_k,
        problem.a_dtype,
        problem.b_dtype,
        problem.c_dtype,
        problem.transpose_left,
        problem.transpose_right,
        problem.stages,
        problem.pad_bytes,
        problem.stage_a,
        problem.stage_b,
        problem.stage_c,
    );
    if (tg.total_bytes > caps.threadgroup_memory_bytes) {
        return error.ThreadgroupMemoryExceeded;
    }
    return tg;
}

fn selectPreferredSimdgroups(workload: WorkloadKind, tile_m: u32, tile_n: u32, caps: M5Capabilities) u32 {
    const desired: u32 = switch (workload) {
        .attention_qk, .attention_pv => if (tile_m >= 32 or tile_n >= 64) 8 else 4,
        .moe_gemm => if (tile_m <= 16 and tile_n <= 64) 4 else 8,
        .gemm, .hessian_gemm => if (tile_m >= 32 and tile_n >= 64) 8 else 4,
    };
    const max_sg = if (caps.simd_width == 0) 0 else caps.max_threads_per_threadgroup / caps.simd_width;
    if (desired <= max_sg) return desired;
    if (max_sg >= 4) return 4;
    if (max_sg >= 2) return 2;
    return 1;
}

fn selectTargetTileM(workload: WorkloadKind, m: u32) u32 {
    return switch (workload) {
        .attention_qk, .attention_pv => if (m <= 16) 16 else if (m <= 32) 32 else 64,
        .gemm, .moe_gemm, .hessian_gemm => if (m <= 8) 8 else if (m <= 16) 16 else if (m <= 32) 32 else 64,
    };
}

fn supportsInferenceDtypesForSimd8(problem: InferenceTileProblem) bool {
    return problem.a_dtype.isSimdgroupMatrixOperand() and
        problem.b_dtype.isSimdgroupMatrixOperand() and
        (problem.c_dtype == .f16 or problem.c_dtype == .f32);
}

/// Deterministic generalized planner for GEMM, MoE, Attention QK/PV, and Hessian.
/// Selects `BM ∈ {8,16,32,64}`, `BN ∈ {32,64,128}`, `BK ∈ {32,64,128}` inside
/// `caps.threadgroup_memory_bytes` (32 KiB on M5/M4/M3). Falls back explicitly
/// to Metal 3.2 `simdgroup_matrix` when NAX/Metal 4 is absent (or to scalar
/// when `simdgroup_matrix` or its operand dtypes are unavailable).
pub fn selectInferencePlan(problem: InferenceTileProblem, caps: M5Capabilities) PlanError!InferencePlan {
    if (problem.m == 0 or problem.n == 0 or problem.k == 0 or problem.batch_or_heads == 0) {
        return error.InvalidProblem;
    }
    if (problem.stages == 0 or problem.stages > 2) return error.InvalidProblem;
    if (problem.stages == 0 or problem.stages > 2) return error.InvalidProblem;

    var path: ExecutionPath = .nax_tensor;
    var reason: FallbackReason = .none;
    var metal_std_hint: []const u8 = "metal4.0";

    if (!supportsNax(caps)) {
        reason = fallbackReason(caps);
        if (supportsSimdgroupMatrix(caps) and supportsInferenceDtypesForSimd8(problem)) {
            path = .simdgroup_matrix;
            metal_std_hint = "metal3.2";
        } else {
            path = .fallback_scalar;
            metal_std_hint = "metal3.2";
        }
    }

    const pref_m = selectTargetTileM(problem.workload, problem.m);
    const m_order_8 = [_]u32{ 8, 16, 32, 64 };
    const m_order_16 = [_]u32{ 16, 8, 32, 64 };
    const m_order_32 = [_]u32{ 32, 16, 8, 64 };
    const m_order_64 = [_]u32{ 64, 32, 16, 8 };
    const m_candidates: []const u32 = switch (pref_m) {
        8 => &m_order_8,
        16 => &m_order_16,
        32 => &m_order_32,
        else => &m_order_64,
    };

    const n_order_nax_wide = [_]u32{ 128, 64, 32 };
    const n_order_nax_mid = [_]u32{ 64, 32, 128 };
    const n_order_nax_narrow = [_]u32{ 32, 64, 128 };
    const n_candidates: []const u32 = switch (path) {
        .nax_tensor => switch (problem.workload) {
            .attention_qk, .attention_pv => if (problem.n >= 64) &n_order_nax_mid else &n_order_nax_narrow,
            .moe_gemm => if (problem.m >= 32 and problem.n >= 128) &n_order_nax_wide else &n_order_nax_mid,
            .gemm, .hessian_gemm => if (problem.m >= 32 and problem.n >= 128) &n_order_nax_wide else if (problem.n >= 64) &n_order_nax_mid else &n_order_nax_narrow,
        },
        .simdgroup_matrix => &n_order_nax_mid,
        .fallback_scalar => &n_order_nax_narrow,
    };

    const k_order_128 = [_]u32{ 128, 64, 32 };
    const k_order_64 = [_]u32{ 64, 32, 128 };
    const k_order_32 = [_]u32{32};
    const k_candidates: []const u32 = switch (path) {
        .nax_tensor => if (problem.k >= 128 and problem.a_dtype.byteSize() == 1 and problem.b_dtype.byteSize() == 1)
            &k_order_128
        else if (problem.k >= 64)
            &k_order_64
        else
            &k_order_32,
        .simdgroup_matrix, .fallback_scalar => &k_order_32,
    };

    for (m_candidates) |bm| {
        for (n_candidates) |bn| {
            for (k_candidates) |bk| {
                const sg = selectPreferredSimdgroups(problem.workload, bm, bn, caps);
                if (sg == 0 or sg * caps.simd_width > caps.max_threads_per_threadgroup) continue;
                const tg = computeThreadgroupBytes(
                    bm,
                    bn,
                    bk,
                    problem.a_dtype,
                    problem.b_dtype,
                    problem.c_dtype,
                    problem.transpose_left,
                    problem.transpose_right,
                    problem.stages,
                    problem.pad_bytes,
                    problem.stage_a,
                    problem.stage_b,
                    problem.stage_c,
                ) catch continue;
                if (tg.total_bytes > caps.threadgroup_memory_bytes) continue;

                return .{
                    .workload = problem.workload,
                    .path = path,
                    .uses_nax = path == .nax_tensor,
                    .uses_simdgroup_matrix = path == .simdgroup_matrix,
                    .fallback_reason = reason,
                    .metal_std_hint = metal_std_hint,
                    .tile_m = bm,
                    .tile_n = bn,
                    .tile_k = bk,
                    .stages = problem.stages,
                    .simdgroups = sg,
                    .threads_per_threadgroup = sg * caps.simd_width,
                    .a_tg_bytes = tg.a_bytes,
                    .b_tg_bytes = tg.b_bytes,
                    .c_tg_bytes = tg.c_bytes,
                    .threadgroup_bytes = tg.total_bytes,
                    .fits_threadgroup_memory = true,
                    .grid_m = try ceilDiv(problem.m, bm),
                    .grid_n = try ceilDiv(problem.n, bn),
                    .grid_z = problem.batch_or_heads,
                    .k_blocks = try ceilDiv(problem.k, bk),
                    .relaxed_precision = problem.relaxed_precision,
                };
            }
        }
    }
    return error.ThreadgroupMemoryExceeded;
}

pub fn selectM5InferencePlan(problem: InferenceTileProblem) PlanError!InferencePlan {
    return selectInferencePlan(problem, m5_capabilities);
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "M5 plan uses deterministic NAX tile and threadgroup geometry" {
    const problem = TileProblem{ .m = 4096, .n = 4096, .k = 4096, .transpose_left = true, .accumulate = true };
    const a = try selectPlan(problem, m5_capabilities);
    const b = try selectPlan(problem, m5_capabilities);

    try std.testing.expect(a.path == b.path);
    try std.testing.expect(a.fallback_reason == b.fallback_reason);
    try std.testing.expect(a.uses_nax == b.uses_nax);
    try std.testing.expectEqual(a.tile_m, b.tile_m);
    try std.testing.expectEqual(a.tile_n, b.tile_n);
    try std.testing.expectEqual(a.tile_k, b.tile_k);
    try std.testing.expectEqual(a.k_block, b.k_block);
    try std.testing.expectEqual(a.threads_per_threadgroup, b.threads_per_threadgroup);
    try std.testing.expectEqual(a.simdgroups, b.simdgroups);
    try std.testing.expectEqual(a.grid_m, b.grid_m);
    try std.testing.expectEqual(a.grid_n, b.grid_n);
    try std.testing.expectEqual(a.k_blocks, b.k_blocks);
    try std.testing.expectEqual(a.kernel_flags, b.kernel_flags);
    try std.testing.expectEqualStrings(a.kernel_name, b.kernel_name);

    try std.testing.expect(a.uses_nax);
    try std.testing.expect(a.path == .nax_tensor);
    try std.testing.expect(a.fallback_reason == .none);
    try std.testing.expectEqual(@as(u32, 64), a.tile_m);
    try std.testing.expectEqual(@as(u32, 32), a.tile_n);
    try std.testing.expectEqual(@as(u32, 16), a.tile_k);
    try std.testing.expectEqual(@as(u32, 16), a.k_block);
    try std.testing.expectEqual(@as(u32, 128), a.threads_per_threadgroup);
    try std.testing.expectEqual(@as(u32, 4), a.simdgroups);
    try std.testing.expectEqual(@as(u32, 64), a.grid_m);
    try std.testing.expectEqual(@as(u32, 128), a.grid_n);
    try std.testing.expectEqual(@as(u32, 256), a.k_blocks);
    try std.testing.expectEqual(kernel_flag_accumulate | kernel_flag_transpose_left, a.kernel_flags);
    try std.testing.expectEqualStrings(nax_kernel_name, a.kernel_name);
}

test "non-NAX capabilities never select NAX" {
    var no_nax = m5_capabilities;
    no_nax.has_nax = false;
    const fallback = try selectPlan(.{ .m = 64, .n = 64, .k = 64 }, no_nax);

    try std.testing.expect(!fallback.uses_nax);
    try std.testing.expect(fallback.path == .fallback_scalar);
    try std.testing.expect(fallback.fallback_reason == .nax_unavailable);
    try std.testing.expectEqualStrings(fallback_kernel_name, fallback.kernel_name);
    try std.testing.expectEqual(@as(u32, 16), fallback.tile_m);
    try std.testing.expectEqual(@as(u32, 16), fallback.tile_n);
    try std.testing.expectEqual(@as(u32, 16), fallback.tile_k);
    try std.testing.expectEqual(@as(u32, 256), fallback.threads_per_threadgroup);
    try std.testing.expectEqual(@as(u32, 4), fallback.grid_m);
    try std.testing.expectEqual(@as(u32, 4), fallback.grid_n);
    try std.testing.expectEqual(@as(u32, 4), fallback.k_blocks);

    var no_metal4 = m5_capabilities;
    no_metal4.has_metal4 = false;
    const metal4_fallback = try selectPlan(.{ .m = 64, .n = 64, .k = 64 }, no_metal4);
    try std.testing.expect(!metal4_fallback.uses_nax);
    try std.testing.expect(metal4_fallback.path == .fallback_scalar);
    try std.testing.expect(metal4_fallback.fallback_reason == .metal4_unavailable);
    try std.testing.expectEqualStrings(fallback_kernel_name, metal4_fallback.kernel_name);
}

test "inference planner selects GEMM, MoE, and Attention tiles within 32 KiB" {
    // Prefill FP16 GEMM (m=256, n=4096, k=4096) on M5 NAX.
    const pf = try selectM5InferencePlan(.{
        .workload = .gemm,
        .m = 256,
        .n = 4096,
        .k = 4096,
        .a_dtype = .f16,
        .b_dtype = .f16,
        .c_dtype = .f32,
        .stages = 1,
    });
    try std.testing.expect(pf.uses_nax);
    try std.testing.expect(!pf.uses_simdgroup_matrix);
    try std.testing.expectEqualStrings("metal4.0", pf.metal_std_hint);
    try std.testing.expectEqual(@as(u32, 64), pf.tile_m);
    try std.testing.expectEqual(@as(u32, 128), pf.tile_n);
    try std.testing.expectEqual(@as(u32, 64), pf.tile_k);
    try std.testing.expectEqual(@as(u32, 8), pf.simdgroups);
    try std.testing.expectEqual(@as(u32, 24576), pf.threadgroup_bytes);
    try std.testing.expect(pf.threadgroup_bytes <= 32 * 1024);

    // Decode INT8 MoE (m=8, n=2048, k=4096, 8 experts) picks BM=8 and BK=128 (or 64).
    const moe_dec = try selectM5InferencePlan(.{
        .workload = .moe_gemm,
        .m = 8,
        .n = 2048,
        .k = 4096,
        .batch_or_heads = 8,
        .a_dtype = .i8,
        .b_dtype = .i8,
        .c_dtype = .i32,
        .stages = 2,
    });
    try std.testing.expect(moe_dec.uses_nax);
    try std.testing.expectEqual(@as(u32, 8), moe_dec.tile_m);
    try std.testing.expectEqual(@as(u32, 64), moe_dec.tile_n);
    try std.testing.expectEqual(@as(u32, 128), moe_dec.tile_k);
    try std.testing.expectEqual(@as(u32, 4), moe_dec.simdgroups);
    try std.testing.expectEqual(@as(u32, 8), moe_dec.grid_z);
    try std.testing.expectEqual(@as(u32, 18432), moe_dec.threadgroup_bytes);
    try std.testing.expect(moe_dec.fits_threadgroup_memory);

    // Double-buffered FP16 GEMM (stages=2) shrinks BN/BK cleanly so TG <= 32 KiB.
    const pf_db = try selectM5InferencePlan(.{
        .workload = .gemm,
        .m = 64,
        .n = 4096,
        .k = 4096,
        .a_dtype = .f16,
        .b_dtype = .f16,
        .c_dtype = .f32,
        .stages = 2,
    });
    try std.testing.expect(pf_db.uses_nax);
    try std.testing.expect(pf_db.threadgroup_bytes <= 32 * 1024);

    // Attention QK (16 query heads, 32 KV rows, head_dim=128) & PV (V dim=128).
    const qk = try selectM5InferencePlan(.{
        .workload = .attention_qk,
        .m = 16,
        .n = 32,
        .k = 128,
        .batch_or_heads = 4,
        .a_dtype = .f16,
        .b_dtype = .f16,
        .c_dtype = .f32,
        .transpose_right = true,
    });
    try std.testing.expect(qk.uses_nax);
    try std.testing.expectEqual(@as(u32, 16), qk.tile_m);
    try std.testing.expectEqual(@as(u32, 32), qk.tile_n);
    try std.testing.expectEqual(@as(u32, 64), qk.tile_k);
    try std.testing.expect(qk.threadgroup_bytes <= 32 * 1024);

    const pv = try selectM5InferencePlan(.{
        .workload = .attention_pv,
        .m = 32,
        .n = 128,
        .k = 32,
        .a_dtype = .f16,
        .b_dtype = .f16,
        .c_dtype = .f32,
        .transpose_right = false,
        .stage_c = true,
    });
    try std.testing.expect(pv.uses_nax);
    try std.testing.expect(pv.threadgroup_bytes <= 32 * 1024);
}

test "inference planner enforces 32 KiB TG limit and Metal 3.2 simdgroup_matrix fallback" {
    // Explicit 64x128x128 FP16 double-buffered tile must fail 32 KiB verification.
    try std.testing.expectError(
        error.ThreadgroupMemoryExceeded,
        verifyCandidateTile(.{
            .workload = .gemm,
            .m = 64,
            .n = 128,
            .k = 128,
            .a_dtype = .f16,
            .b_dtype = .f16,
            .c_dtype = .f32,
            .stages = 2,
        }, m5_capabilities, 64, 128, 128, 8),
    );

    // Exact 32 KiB boundary (64*64*2 + 64*64*2 + 64*64*4 = 32768) passes.
    const exact = try verifyCandidateTile(.{
        .workload = .gemm,
        .m = 64,
        .n = 64,
        .k = 64,
        .a_dtype = .f16,
        .b_dtype = .f16,
        .c_dtype = .f32,
        .stages = 1,
        .stage_c = true,
    }, m5_capabilities, 64, 64, 64, 4);
    try std.testing.expectEqual(@as(u32, 32 * 1024), exact.total_bytes);

    // Apple M4 (Metal 3.2, no NAX) selects explicit simdgroup_matrix fallback.
    const m4_f16 = try selectInferencePlan(.{
        .workload = .gemm,
        .m = 32,
        .n = 128,
        .k = 128,
        .a_dtype = .f16,
        .b_dtype = .f16,
        .c_dtype = .f32,
    }, m4_capabilities);
    try std.testing.expectEqual(ExecutionPath.simdgroup_matrix, m4_f16.path);
    try std.testing.expect(!m4_f16.uses_nax);
    try std.testing.expect(m4_f16.uses_simdgroup_matrix);
    try std.testing.expectEqual(FallbackReason.metal4_unavailable, m4_f16.fallback_reason);
    try std.testing.expectEqualStrings("metal3.2", m4_f16.metal_std_hint);
    try std.testing.expectEqual(@as(u32, 32), m4_f16.tile_k);
    try std.testing.expect(m4_f16.threadgroup_bytes <= 32 * 1024);

    // M4 with INT8 operands falls back to scalar (simdgroup_matrix does not support i8).
    const m4_i8 = try selectInferencePlan(.{
        .workload = .moe_gemm,
        .m = 16,
        .n = 128,
        .k = 128,
        .a_dtype = .i8,
        .b_dtype = .i8,
        .c_dtype = .i32,
    }, m4_capabilities);
    try std.testing.expectEqual(ExecutionPath.fallback_scalar, m4_i8.path);
    try std.testing.expect(!m4_i8.uses_nax);
    try std.testing.expect(!m4_i8.uses_simdgroup_matrix);

    // Invalid dims and stages rejected cleanly.
    try std.testing.expectError(error.InvalidProblem, verifyCandidateTile(.{ .m = 64, .n = 64, .k = 64 }, m5_capabilities, 12, 64, 64, 4));
    try std.testing.expectError(error.InvalidProblem, verifyCandidateTile(.{ .m = 8, .n = 32, .k = 32, .stages = 3 }, m5_capabilities, 8, 32, 32, 4));
    try std.testing.expectError(error.InvalidProblem, verifyCandidateTile(.{ .m = 8, .n = 32, .k = 32, .stages = 0 }, m5_capabilities, 8, 32, 32, 4));
    try std.testing.expectError(error.InvalidProblem, selectM5InferencePlan(.{ .m = 64, .n = 64, .k = 64, .stages = 3 }));
    try std.testing.expectError(error.InvalidProblem, selectM5InferencePlan(.{ .m = 0, .n = 64, .k = 64 }));
}
