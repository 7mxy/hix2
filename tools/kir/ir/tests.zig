//! Unit tests for `tools/kir/ir/`:
//!   - AST validation (positive & negative cases)
//!   - Deterministic Wave32 HIP & Metal 4 MSL lowering
//!   - Zero raw arch `#ifdef`s, zero `flat_load_`/`flat_store_`, zero `v_movrel`
//!   - Full primitive coverage (`WaveMax`, `LaneShuffleXor`, `LoadLds`, `StoreLds`, `Barrier`, etc.)
//!   - Exact single-source emission helper for external Metal/HIP compile & parity tests.

const std = @import("std");
const ast = @import("ast.zig");
const emit_hip = @import("emit_hip.zig");
const emit_metal = @import("emit_metal.zig");
const emit_spirv = @import("emit_spirv.zig");
const ops = @import("ops.zig");
const tier1_ops = @import("tier1_ops.zig");
const model_blocks = @import("model_blocks.zig");
const vulkan_bundle = @import("vulkan_bundle.zig");

fn containsAny(haystack: []const u8, needles: []const []const u8) ?[]const u8 {
    for (needles) |n| {
        if (std.mem.indexOf(u8, haystack, n) != null) return n;
    }
    return null;
}

test "shared ops validate cleanly" {
    const allocator = std.testing.allocator;
    var kernels = try ops.buildAllSharedOps(allocator);
    defer for (&kernels) |*k| k.deinit(allocator);

    for (&kernels) |*k| {
        try k.validate();
        try std.testing.expectEqual(@as(u32, 256), k.block_threads);
    }
    try std.testing.expectEqual(@as(u32, 32), kernels[0].ldsBytes());
    try std.testing.expectEqual(@as(u32, 0), kernels[1].ldsBytes());
    try std.testing.expectEqual(@as(u32, 0), kernels[2].ldsBytes());
    try std.testing.expectEqual(@as(u32, 0), kernels[3].ldsBytes());
    try std.testing.expectEqual(@as(u32, 0), kernels[4].ldsBytes());
}

test "HIP lowering is deterministic and free of forbidden constructs" {
    const allocator = std.testing.allocator;
    var kernels = try ops.buildAllSharedOps(allocator);
    defer for (&kernels) |*k| k.deinit(allocator);

    const hip_a = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(hip_a);
    const hip_b = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(hip_b);

    try std.testing.expectEqualStrings(hip_a, hip_b);

    // Must include all four canonical KIR headers + kTargetArch.
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "#include \"hix2_kir_math.h\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "#include \"hix2_kir_reduce.h\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "#include \"hix2_kir_norm.h\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "#include \"hix2_kir_sched.h\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "hix2_kir::kTargetArch") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "hix2_kir::wave_sum_f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "hix2_kir::silu_f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "hix2_kir::sigmoid_f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "tanhf(") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "fmaf(") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "gated_residual_inject_f16(") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "softcapped_swiglu_f16(") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "hix2_kir::store_nt_u16") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "kir_ir_load_global_nt") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "G_CPTR(") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_a, "G_PTR(") != null);

    // Must contain zero raw arch #ifdefs, flat loads/stores, or v_movrel.
    const forbidden = [_][]const u8{
        "#ifdef",
        "#ifndef",
        "#if defined(",
        "__gfx",
        "HIX2_RDNA",
        "flat_load_",
        "flat_store_",
        "v_movrel",
    };
    if (containsAny(hip_a, &forbidden)) |bad| {
        std.debug.print("Forbidden token in emitted HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }
}

test "Metal 4 MSL lowering is deterministic and uses SIMD32 primitives" {
    const allocator = std.testing.allocator;
    var kernels = try ops.buildAllSharedOps(allocator);
    defer for (&kernels) |*k| k.deinit(allocator);

    const msl_a = try emit_metal.emitModule(&kernels, allocator);
    defer allocator.free(msl_a);
    const msl_b = try emit_metal.emitModule(&kernels, allocator);
    defer allocator.free(msl_b);

    try std.testing.expectEqualStrings(msl_a, msl_b);
    try std.testing.expect(std.mem.indexOf(u8, msl_a, "simd_sum(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl_a, "threadgroup_barrier(mem_flags::mem_threadgroup)") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl_a, "kir_silu_f32(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl_a, "kir_sigmoid_f32(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl_a, "tanh(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl_a, "fma(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl_a, "half(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl_a, "float(") != null);
    // Safe LDS bounds guard emitted for dynamic index access.
    try std.testing.expect(std.mem.indexOf(u8, msl_a, "< 8u") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl_a, "rms_norm_f16(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl_a, "silu_mul_f16(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl_a, "rope_f16(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl_a, "gated_residual_inject_f16(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl_a, "softcapped_swiglu_f16(") != null);
}

test "gated residual injection and softcapped SwiGLU emit clean Wave32 HIP and Metal 4 MSL" {
    const allocator = std.testing.allocator;

    var k_gri = try ops.buildGatedResidualInjectF16(allocator);
    defer k_gri.deinit(allocator);
    try k_gri.validate();

    var k_sc = try ops.buildSoftcappedSwigluF16(allocator);
    defer k_sc.deinit(allocator);
    try k_sc.validate();

    const hip = try emit_hip.emitModule(&.{ k_gri, k_sc }, allocator);
    defer allocator.free(hip);
    const hip_repeat = try emit_hip.emitModule(&.{ k_gri, k_sc }, allocator);
    defer allocator.free(hip_repeat);
    try std.testing.expectEqualStrings(hip, hip_repeat);

    const msl = try emit_metal.emitModule(&.{ k_gri, k_sc }, allocator);
    defer allocator.free(msl);
    const msl_repeat = try emit_metal.emitModule(&.{ k_gri, k_sc }, allocator);
    defer allocator.free(msl_repeat);
    try std.testing.expectEqualStrings(msl, msl_repeat);

    // Structural hygiene: zero raw arch #ifdef, zero flat loads/stores, zero v_movrel.
    const forbidden = [_][]const u8{
        "#ifdef",
        "#ifndef",
        "#if defined(",
        "__gfx",
        "HIX2_RDNA",
        "flat_load_",
        "flat_store_",
        "v_movrel",
    };
    if (containsAny(hip, &forbidden)) |bad| {
        std.debug.print("Forbidden token in emitted HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }

    // Exact gated residual injection FMA lowering on both targets.
    try std.testing.expect(std.mem.indexOf(u8, hip, "fmaf(gv, iv, xv)") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "fma(gv, iv, xv)") != null);

    // Exact softcapped SwiGLU lowering matching `hix2_softcapped_swiglu_f16`:
    //   g_eff = (gate_cap > 0) ? tanh(g / gate_cap) * gate_cap : g
    //   u_eff = (up_cap > 0)   ? tanh(u / up_cap) * up_cap     : u
    //   out   = (g_eff * sigmoid(g)) * u_eff
    try std.testing.expect(std.mem.indexOf(u8, hip, "if (gate_cap > 0.0f)") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip, "g_eff = (tanhf((g / gate_cap)) * gate_cap);") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip, "if (up_cap > 0.0f)") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip, "u_eff = (tanhf((u / up_cap)) * up_cap);") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip, "const float sig = hix2_kir::sigmoid_f32(g);") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip, "((g_eff * sig) * u_eff)") != null);

    try std.testing.expect(std.mem.indexOf(u8, msl, "static inline float kir_sigmoid_f32(float x)") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "kir_silu_f32") == null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "g_eff = (tanh((g / gate_cap)) * gate_cap);") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "u_eff = (tanh((u / up_cap)) * up_cap);") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "const float sig = kir_sigmoid_f32(g);") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "((g_eff * sig) * u_eff)") != null);

    // Negative type validation for new tanh/sigmoid primitives.
    {
        var b = ast.Builder.init(allocator, "bad_tanh_type", 32);
        defer b.deinit();
        const v = try b.declVar("bad", .f32, false, try b.tanh(try b.constU32(1)));
        var k = try b.finish(&.{v.stmt_id});
        defer k.deinit(allocator);
        try std.testing.expectError(error.TypeMismatch, k.validate());
    }
    {
        var b = ast.Builder.init(allocator, "bad_sigmoid_type", 32);
        defer b.deinit();
        const v = try b.declVar("bad", .f32, false, try b.sigmoid(try b.constI32(1)));
        var k = try b.finish(&.{v.stmt_id});
        defer k.deinit(allocator);
        try std.testing.expectError(error.TypeMismatch, k.validate());
    }
}

test "WaveMax, LaneShuffleXor and DLC load lower on both targets" {
    const allocator = std.testing.allocator;
    var b = ast.Builder.init(allocator, "wave_reduce_probe", 32);
    defer b.deinit();

    const p_in = try b.addParam("in_buf", .ptr_const, .f32);
    const p_out = try b.addParam("out_buf", .ptr_mut, .f32);
    const lane = try b.laneId();
    const x_d = try b.declVar("x", .f32, false, try b.loadGlobal(p_in, lane, .dlc));
    const peer_d = try b.declVar("peer", .f32, false, try b.laneShuffleXor(try b.varRef(x_d.var_id), 16));
    const m_d = try b.declVar("m", .f32, false, try b.waveMax(try b.bin(.add, try b.varRef(x_d.var_id), try b.varRef(peer_d.var_id))));
    const st = try b.storeGlobal(p_out, lane, try b.varRef(m_d.var_id), .cached);
    var k = try b.finish(&.{ x_d.stmt_id, peer_d.stmt_id, m_d.stmt_id, st });
    defer k.deinit(allocator);

    try k.validate();
    const hip = try emit_hip.emitModule(&.{k}, allocator);
    defer allocator.free(hip);
    const msl = try emit_metal.emitModule(&.{k}, allocator);
    defer allocator.free(msl);

    try std.testing.expect(std.mem.indexOf(u8, hip, "kir_ir_load_global_dlc") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip, "hix2_kir::shfl_xor_f32<16>") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip, "hix2_kir::wave_max_f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "simd_shuffle_xor(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "ushort(16u)") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "simd_max(") != null);
}

test "validator rejects invalid block sizes, shuffle masks, read-only stores and type mismatches" {
    const allocator = std.testing.allocator;

    // 1) Block threads not a multiple of Wave32.
    {
        var b = ast.Builder.init(allocator, "bad_threads", 48);
        defer b.deinit();
        var k = try b.finish(&.{});
        defer k.deinit(allocator);
        try std.testing.expectError(error.InvalidBlockThreads, k.validate());
    }

    // 2) Invalid shuffle xor mask (non-pow2).
    {
        var b = ast.Builder.init(allocator, "bad_mask", 32);
        defer b.deinit();
        const p_out = try b.addParam("out", .ptr_mut, .f32);
        const s = try b.storeGlobal(p_out, try b.laneId(), try b.laneShuffleXor(try b.constF32(1.0), 3), .cached);
        var k = try b.finish(&.{s});
        defer k.deinit(allocator);
        try std.testing.expectError(error.InvalidShuffleMask, k.validate());
    }

    // 3) Store to read-only pointer param.
    {
        var b = ast.Builder.init(allocator, "bad_ro_store", 32);
        defer b.deinit();
        const p_in = try b.addParam("in_ro", .ptr_const, .f16);
        const s = try b.storeGlobal(p_in, try b.tid(.x), try b.constF32(0.0), .cached);
        var k = try b.finish(&.{s});
        defer k.deinit(allocator);
        try std.testing.expectError(error.StoreToReadOnlyParam, k.validate());
    }

    // 4) Non-finite constant.
    {
        var b = ast.Builder.init(allocator, "bad_nan", 32);
        defer b.deinit();
        const p_out = try b.addParam("out", .ptr_mut, .f32);
        const s = try b.storeGlobal(p_out, try b.tid(.x), try b.constF32(std.math.nan(f32)), .cached);
        var k = try b.finish(&.{s});
        defer k.deinit(allocator);
        try std.testing.expectError(error.NonFiniteConstant, k.validate());
    }

    // 5) Assigning to immutable variable.
    {
        var b = ast.Builder.init(allocator, "bad_assign", 32);
        defer b.deinit();
        const v = try b.declVar("x", .f32, false, try b.constF32(1.0));
        const a = try b.assign(v.var_id, try b.constF32(2.0));
        var k = try b.finish(&.{ v.stmt_id, a });
        defer k.deinit(allocator);
        try std.testing.expectError(error.AssignToImmutable, k.validate());
    }

    // 6) Type mismatch in binary op.
    {
        var b = ast.Builder.init(allocator, "bad_bin", 32);
        defer b.deinit();
        const p_out = try b.addParam("out", .ptr_mut, .f32);
        const s = try b.storeGlobal(p_out, try b.tid(.x), try b.bin(.add, try b.constF32(1.0), try b.constU32(1)), .cached);
        var k = try b.finish(&.{s});
        defer k.deinit(allocator);
        try std.testing.expectError(error.TypeMismatch, k.validate());
    }
}

test "validator rejects non-progressing and non-constant loop steps" {
    const allocator = std.testing.allocator;

    // 1) step == 0 (u32) with start < stop.
    {
        var b = ast.Builder.init(allocator, "bad_loop_zero", 32);
        defer b.deinit();
        const iv = try b.addLoopIterVar("i", .u32);
        const lp = try b.loop(iv, try b.constU32(0), try b.constU32(32), try b.constU32(0), &.{});
        var k = try b.finish(&.{lp});
        defer k.deinit(allocator);
        try std.testing.expectError(error.InvalidLoopStep, k.validate());
    }

    // 2) step < 0 (i32) with start < stop.
    {
        var b = ast.Builder.init(allocator, "bad_loop_neg", 32);
        defer b.deinit();
        const iv = try b.addLoopIterVar("i", .i32);
        const lp = try b.loop(iv, try b.constI32(0), try b.constI32(32), try b.constI32(-1), &.{});
        var k = try b.finish(&.{lp});
        defer k.deinit(allocator);
        try std.testing.expectError(error.InvalidLoopStep, k.validate());
    }

    // 3) constant-folded negative step (neg(1)) with start < stop.
    {
        var b = ast.Builder.init(allocator, "bad_loop_neg_expr", 32);
        defer b.deinit();
        const iv = try b.addLoopIterVar("i", .i32);
        const lp = try b.loop(iv, try b.constI32(0), try b.constI32(32), try b.neg(try b.constI32(1)), &.{});
        var k = try b.finish(&.{lp});
        defer k.deinit(allocator);
        try std.testing.expectError(error.InvalidLoopStep, k.validate());
    }

    // 4) non-constant dynamic step.
    {
        var b = ast.Builder.init(allocator, "bad_loop_dyn", 32);
        defer b.deinit();
        const p_step = try b.addParam("step", .scalar, .u32);
        const iv = try b.addLoopIterVar("i", .u32);
        const lp = try b.loop(iv, try b.constU32(0), try b.constU32(32), try b.param(p_step), &.{});
        var k = try b.finish(&.{lp});
        defer k.deinit(allocator);
        try std.testing.expectError(error.InvalidLoopStep, k.validate());
    }

    // 5) u32 wrapping step (0xffffffffu + 1u == 0u).
    {
        var b = ast.Builder.init(allocator, "bad_loop_u32_wrap", 32);
        defer b.deinit();
        const iv = try b.addLoopIterVar("i", .u32);
        const step = try b.bin(.add, try b.constU32(0xffff_ffff), try b.constU32(1));
        const lp = try b.loop(iv, try b.constU32(0), try b.constU32(32), step, &.{});
        var k = try b.finish(&.{lp});
        defer k.deinit(allocator);
        try std.testing.expectError(error.InvalidLoopStep, k.validate());
    }

    // 6) i32 overflowing step (INT32_MAX + 1).
    {
        var b = ast.Builder.init(allocator, "bad_loop_i32_overflow", 32);
        defer b.deinit();
        const iv = try b.addLoopIterVar("i", .i32);
        const step = try b.bin(.add, try b.constI32(std.math.maxInt(i32)), try b.constI32(1));
        const lp = try b.loop(iv, try b.constI32(0), try b.constI32(32), step, &.{});
        var k = try b.finish(&.{lp});
        defer k.deinit(allocator);
        try std.testing.expectError(error.InvalidLoopStep, k.validate());
    }

    // 7) u32 shift wrapping to 0 (0x80000000u << 1u == 0u).
    {
        var b = ast.Builder.init(allocator, "bad_loop_u32_shl_wrap", 32);
        defer b.deinit();
        const iv = try b.addLoopIterVar("i", .u32);
        const step = try b.bin(.shl, try b.constU32(0x8000_0000), try b.constU32(1));
        const lp = try b.loop(iv, try b.constU32(0), try b.constU32(32), step, &.{});
        var k = try b.finish(&.{lp});
        defer k.deinit(allocator);
        try std.testing.expectError(error.InvalidLoopStep, k.validate());
    }
}

test "HIP lane_id and wave_id flatten multidimensional block thread IDs" {
    const allocator = std.testing.allocator;
    var b = ast.Builder.init(allocator, "flat_tid_probe", 256);
    defer b.deinit();

    const p_out = try b.addParam("out", .ptr_mut, .u32);
    const lane = try b.laneId();
    const wave = try b.waveId();
    const s0 = try b.storeGlobal(p_out, lane, wave, .cached);
    var k = try b.finish(&.{s0});
    defer k.deinit(allocator);

    const hip = try emit_hip.emitModule(&.{k}, allocator);
    defer allocator.free(hip);

    try std.testing.expect(std.mem.indexOf(u8, hip, "kir_ir_linear_tid()") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip, "static_cast<uint32_t>(blockDim.x)") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip, "static_cast<uint32_t>(blockDim.y)") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip, "(hix2_kir_ir::kir_ir_linear_tid() & 31u)") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip, "(hix2_kir_ir::kir_ir_linear_tid() >> 5)") != null);
}

test "HIP and Metal emitters guard loop increments against overflow and UB" {
    const allocator = std.testing.allocator;

    // u32 loop near UINT32_MAX: 0..0xfffffff0 step 0x10000000.
    {
        var b = ast.Builder.init(allocator, "loop_u32_near_max", 32);
        defer b.deinit();
        const iv = try b.addLoopIterVar("i", .u32);
        const lp = try b.loop(iv, try b.constU32(0), try b.constU32(0xffff_fff0), try b.constU32(0x1000_0000), &.{});
        var k = try b.finish(&.{lp});
        defer k.deinit(allocator);

        const hip = try emit_hip.emitModule(&.{k}, allocator);
        defer allocator.free(hip);
        const msl = try emit_metal.emitModule(&.{k}, allocator);
        defer allocator.free(msl);

        try std.testing.expect(std.mem.indexOf(u8, hip, "if ((static_cast<uint32_t>(kir_stop_") != null);
        try std.testing.expect(std.mem.indexOf(u8, hip, "static_cast<uint32_t>(i)) <= static_cast<uint32_t>(kir_step_") != null);
        try std.testing.expect(std.mem.indexOf(u8, hip, "{ break; }") != null);
        try std.testing.expect(std.mem.indexOf(u8, msl, "if ((uint(kir_stop_") != null);
        try std.testing.expect(std.mem.indexOf(u8, msl, "uint(i)) <= uint(kir_step_") != null);
        try std.testing.expect(std.mem.indexOf(u8, msl, "{ break; }") != null);
    }

    // i32 loop near INT32_MAX: (INT32_MAX - 10)..INT32_MAX step 16.
    {
        var b = ast.Builder.init(allocator, "loop_i32_near_max", 32);
        defer b.deinit();
        const iv = try b.addLoopIterVar("j", .i32);
        const lp = try b.loop(iv, try b.constI32(std.math.maxInt(i32) - 10), try b.constI32(std.math.maxInt(i32)), try b.constI32(16), &.{});
        var k = try b.finish(&.{lp});
        defer k.deinit(allocator);

        const hip = try emit_hip.emitModule(&.{k}, allocator);
        defer allocator.free(hip);
        const msl = try emit_metal.emitModule(&.{k}, allocator);
        defer allocator.free(msl);

        try std.testing.expect(std.mem.indexOf(u8, hip, "for (int32_t j = (2147483637); j < kir_stop_") != null);
        try std.testing.expect(std.mem.indexOf(u8, hip, "if ((static_cast<uint32_t>(kir_stop_") != null);
        try std.testing.expect(std.mem.indexOf(u8, msl, "for (int j = (2147483637); j < kir_stop_") != null);
        try std.testing.expect(std.mem.indexOf(u8, msl, "if ((uint(kir_stop_") != null);
    }
}

test "HIP and Metal emitters bounds-guard dynamic and signed LDS accesses" {
    const allocator = std.testing.allocator;
    var b = ast.Builder.init(allocator, "lds_bounds_probe", 32);
    defer b.deinit();

    const p_idx = try b.addParam("idx", .scalar, .i32);
    const p_out = try b.addParam("out", .ptr_mut, .f32);
    const s_buf = try b.addLds("s_buf", .f32, 8);
    const st_dyn = try b.storeLds(s_buf, try b.param(p_idx), try b.constF32(1.0));
    const bar = try b.barrier();
    const ld_dyn = try b.declVar("v", .f32, false, try b.loadLds(s_buf, try b.param(p_idx)));
    const st_out = try b.storeGlobal(p_out, try b.laneId(), try b.varRef(ld_dyn.var_id), .cached);
    var k = try b.finish(&.{ st_dyn, bar, ld_dyn.stmt_id, st_out });
    defer k.deinit(allocator);

    try k.validate();
    const hip = try emit_hip.emitModule(&.{k}, allocator);
    defer allocator.free(hip);
    const msl = try emit_metal.emitModule(&.{k}, allocator);
    defer allocator.free(msl);

    // HIP: unsigned-cast < count bounds guard on both store and load (catches negative i32 too).
    try std.testing.expect(std.mem.indexOf(u8, hip, "const uint32_t kir_lds_idx_") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip, "static_cast<uint32_t>(idx)") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip, "< 8u) { s_buf[") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip, "hix2_kir_ir::kir_ir_load_lds(s_buf, static_cast<uint32_t>(idx), 0.0f)") != null);

    // Metal: unsigned uint(idx) < count bounds guard catches negative i32 too.
    try std.testing.expect(std.mem.indexOf(u8, msl, "if (uint(idx) < 8u) { s_buf[uint(idx)] = 1.0f; }") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "((uint(idx) < 8u) ? s_buf[uint(idx)] : 0.0f)") != null);
}

test "validator rejects barriers in divergent control flow and accepts uniform barriers" {
    const allocator = std.testing.allocator;

    // 1) Negative: barrier inside If(tid.x < n).
    {
        var b = ast.Builder.init(allocator, "bad_bar_if_tid", 32);
        defer b.deinit();
        const p_n = try b.addParam("n", .scalar, .u32);
        const bar = try b.barrier();
        const ifs = try b.ifStmt(try b.bin(.lt, try b.tid(.x), try b.param(p_n)), &.{bar}, &.{});
        var k = try b.finish(&.{ifs});
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentBarrier, k.validate());
    }

    // 2) Negative: barrier inside Loop with non-uniform start (tid.x).
    {
        var b = ast.Builder.init(allocator, "bad_bar_loop_tid", 32);
        defer b.deinit();
        const p_n = try b.addParam("n", .scalar, .u32);
        const iv = try b.addLoopIterVar("i", .u32);
        const bar = try b.barrier();
        const lp = try b.loop(iv, try b.tid(.x), try b.param(p_n), try b.constU32(32), &.{bar});
        var k = try b.finish(&.{lp});
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentBarrier, k.validate());
    }

    // 3) Negative: barrier guarded by local tainted inside a divergent branch.
    {
        var b = ast.Builder.init(allocator, "bad_bar_tainted_flag", 32);
        defer b.deinit();
        const p_n = try b.addParam("n", .scalar, .u32);
        const flag = try b.declVar("flag", .bool, true, try b.constBool(true));
        const clr = try b.assign(flag.var_id, try b.constBool(false));
        const taint_if = try b.ifStmt(try b.bin(.lt, try b.tid(.x), try b.param(p_n)), &.{clr}, &.{});
        const bar = try b.barrier();
        const use_if = try b.ifStmt(try b.varRef(flag.var_id), &.{bar}, &.{});
        var k = try b.finish(&.{ flag.stmt_id, taint_if, use_if });
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentBarrier, k.validate());
    }

    // 4) Negative: loop-carried divergence taints barrier on subsequent iterations.
    {
        var b = ast.Builder.init(allocator, "bad_bar_loop_carried", 32);
        defer b.deinit();
        const p_n = try b.addParam("n", .scalar, .u32);
        const flag = try b.declVar("flag", .bool, true, try b.constBool(true));
        const iv = try b.addLoopIterVar("i", .u32);
        const bar = try b.barrier();
        const bar_if = try b.ifStmt(try b.varRef(flag.var_id), &.{bar}, &.{});
        const clr = try b.assign(flag.var_id, try b.constBool(false));
        const taint_if = try b.ifStmt(try b.bin(.lt, try b.tid(.x), try b.constU32(1)), &.{clr}, &.{});
        const lp = try b.loop(iv, try b.constU32(0), try b.param(p_n), try b.constU32(1), &.{ bar_if, taint_if });
        var k = try b.finish(&.{ flag.stmt_id, lp });
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentBarrier, k.validate());
    }

    // 5) Positive: barrier inside uniform If(n > 0u) and uniform Loop.
    {
        var b = ast.Builder.init(allocator, "ok_bar_uniform", 32);
        defer b.deinit();
        const p_n = try b.addParam("n", .scalar, .u32);
        const bar1 = try b.barrier();
        const iv = try b.addLoopIterVar("i", .u32);
        const bar2 = try b.barrier();
        const lp = try b.loop(iv, try b.constU32(0), try b.param(p_n), try b.constU32(1), &.{bar2});
        const ifs = try b.ifStmt(try b.bin(.gt, try b.param(p_n), try b.constU32(0)), &.{ bar1, lp }, &.{});
        var k = try b.finish(&.{ifs});
        defer k.deinit(allocator);
        try k.validate();
    }
}

test "validator rejects wave collectives in lane-divergent control flow and accepts wave-uniform ones" {
    const allocator = std.testing.allocator;

    // 1) Negative: WaveSum inside If(lane_id < 16u).
    {
        var b = ast.Builder.init(allocator, "bad_wsum_lane", 32);
        defer b.deinit();
        const p_out = try b.addParam("out", .ptr_mut, .f32);
        const st = try b.storeGlobal(p_out, try b.laneId(), try b.waveSum(try b.constF32(1.0)), .cached);
        const ifs = try b.ifStmt(try b.bin(.lt, try b.laneId(), try b.constU32(16)), &.{st}, &.{});
        var k = try b.finish(&.{ifs});
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentWaveCollective, k.validate());
    }

    // 2) Negative: WaveMax inside If(tid.x < n).
    {
        var b = ast.Builder.init(allocator, "bad_wmax_tid", 32);
        defer b.deinit();
        const p_n = try b.addParam("n", .scalar, .u32);
        const p_out = try b.addParam("out", .ptr_mut, .f32);
        const st = try b.storeGlobal(p_out, try b.laneId(), try b.waveMax(try b.constF32(1.0)), .cached);
        const ifs = try b.ifStmt(try b.bin(.lt, try b.tid(.x), try b.param(p_n)), &.{st}, &.{});
        var k = try b.finish(&.{ifs});
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentWaveCollective, k.validate());
    }

    // 3) Negative: LaneShuffleXor inside If(lane_id < 16u).
    {
        var b = ast.Builder.init(allocator, "bad_shfl_lane", 32);
        defer b.deinit();
        const p_out = try b.addParam("out", .ptr_mut, .f32);
        const sh = try b.laneShuffleXor(try b.constF32(1.0), 1);
        const st = try b.storeGlobal(p_out, try b.laneId(), sh, .cached);
        const ifs = try b.ifStmt(try b.bin(.lt, try b.laneId(), try b.constU32(16)), &.{st}, &.{});
        var k = try b.finish(&.{ifs});
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentWaveCollective, k.validate());
    }

    // 4) Negative: WaveSum inside Loop with divergent bound (tid.x).
    {
        var b = ast.Builder.init(allocator, "bad_wsum_loop_tid", 32);
        defer b.deinit();
        const p_n = try b.addParam("n", .scalar, .u32);
        const p_out = try b.addParam("out", .ptr_mut, .f32);
        const iv = try b.addLoopIterVar("i", .u32);
        const st = try b.storeGlobal(p_out, try b.laneId(), try b.waveSum(try b.constF32(1.0)), .cached);
        const lp = try b.loop(iv, try b.tid(.x), try b.param(p_n), try b.constU32(32), &.{st});
        var k = try b.finish(&.{lp});
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentWaveCollective, k.validate());
    }

    // 5) Negative: WaveSum hidden inside short-circuiting && rhs.
    {
        var b = ast.Builder.init(allocator, "bad_wsum_short_circuit", 32);
        defer b.deinit();
        const cond = try b.bin(
            .logical_and,
            try b.bin(.lt, try b.laneId(), try b.constU32(16)),
            try b.bin(.gt, try b.waveSum(try b.constF32(1.0)), try b.constF32(0.0)),
        );
        const ifs = try b.ifStmt(cond, &.{}, &.{});
        var k = try b.finish(&.{ifs});
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentWaveCollective, k.validate());
    }

    // 6) Positive: WaveSum inside If(wave_id == 0u) and inside uniform If(n > 0u),
    //    and WaveMax guarded by a WaveSum result (wave-uniform broadcast).
    {
        var b = ast.Builder.init(allocator, "ok_wave_uniform_collectives", 64);
        defer b.deinit();
        const p_n = try b.addParam("n", .scalar, .u32);
        const p_out = try b.addParam("out", .ptr_mut, .f32);
        const s_d = try b.declVar("s", .f32, false, try b.waveSum(try b.constF32(1.0)));
        const m_st = try b.storeGlobal(p_out, try b.laneId(), try b.waveMax(try b.constF32(2.0)), .cached);
        const if_s = try b.ifStmt(try b.bin(.gt, try b.varRef(s_d.var_id), try b.constF32(0.0)), &.{m_st}, &.{});
        const if_w = try b.ifStmt(try b.bin(.eq, try b.waveId(), try b.constU32(0)), &.{ s_d.stmt_id, if_s }, &.{});
        const if_u = try b.ifStmt(try b.bin(.gt, try b.param(p_n), try b.constU32(0)), &.{if_w}, &.{});
        var k = try b.finish(&.{if_u});
        defer k.deinit(allocator);
        try k.validate();
    }

    // 7) Negative: LaneShuffleXor result is NOT wave-uniform, and WaveSum result is NOT CTA-uniform.
    {
        var b = ast.Builder.init(allocator, "bad_shfl_cond", 32);
        defer b.deinit();
        const p_out = try b.addParam("out", .ptr_mut, .f32);
        const sh_d = try b.declVar("sh", .f32, false, try b.laneShuffleXor(try b.constF32(1.0), 1));
        const st = try b.storeGlobal(p_out, try b.laneId(), try b.waveSum(try b.constF32(1.0)), .cached);
        const ifs = try b.ifStmt(try b.bin(.gt, try b.varRef(sh_d.var_id), try b.constF32(0.0)), &.{st}, &.{});
        var k = try b.finish(&.{ sh_d.stmt_id, ifs });
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentWaveCollective, k.validate());
    }
    {
        var b = ast.Builder.init(allocator, "bad_bar_after_wsum", 64);
        defer b.deinit();
        const s_d = try b.declVar("s", .f32, false, try b.waveSum(try b.constF32(1.0)));
        const bar = try b.barrier();
        const ifs = try b.ifStmt(try b.bin(.gt, try b.varRef(s_d.var_id), try b.constF32(0.0)), &.{bar}, &.{});
        var k = try b.finish(&.{ s_d.stmt_id, ifs });
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentBarrier, k.validate());
    }
}

test "SPIR-V 1.6 lowering of all 5 shared ops is deterministic and structurally valid" {
    const allocator = std.testing.allocator;
    var kernels = try ops.buildAllSharedOps(allocator);
    defer for (&kernels) |*k| k.deinit(allocator);

    // Combined multi-entry-point module determinism + validation.
    const mod_a = try emit_spirv.emitModule(&kernels, allocator);
    defer allocator.free(mod_a);
    const mod_b = try emit_spirv.emitModule(&kernels, allocator);
    defer allocator.free(mod_b);
    try std.testing.expectEqualSlices(u8, mod_a, mod_b);

    const mod_info = try emit_spirv.validateSpirv(mod_a);
    try std.testing.expectEqual(@as(u32, 5), mod_info.entry_points);
    try std.testing.expect(mod_info.has_local_size);
    try std.testing.expect(mod_info.has_float16_cap);
    try std.testing.expect(mod_info.has_f16_type);
    try std.testing.expect(mod_info.has_group_non_uniform_cap);
    try std.testing.expect(mod_info.has_group_non_uniform_arithmetic_cap);
    try std.testing.expect(!mod_info.has_group_non_uniform_shuffle_cap);
    try std.testing.expect(mod_info.has_physical_storage_buffer_ext);
    try std.testing.expect(mod_info.has_16bit_storage_ext);
    try std.testing.expect(mod_info.has_storage_buffer_16bit_access);
    try std.testing.expect(mod_info.has_nontemporal);
    try std.testing.expect(mod_info.has_group_non_uniform_fadd);
    try std.testing.expect(mod_info.has_control_barrier);

    // Per-kernel standalone SPIR-V modules: determinism + structural validation.
    for (&kernels, 0..) |*k, idx| {
        const spv_a = try emit_spirv.emitKernel(k, allocator);
        defer allocator.free(spv_a);
        const spv_b = try emit_spirv.emitKernel(k, allocator);
        defer allocator.free(spv_b);
        try std.testing.expectEqualSlices(u8, spv_a, spv_b);

        const info = try emit_spirv.validateSpirv(spv_a);
        try std.testing.expectEqual(@as(u32, 1), info.entry_points);
        try std.testing.expect(info.has_local_size);
        try std.testing.expect(info.has_physical_storage_buffer_ext);
        try std.testing.expect(info.has_16bit_storage_ext);
        try std.testing.expect(info.has_storage_buffer_16bit_access);

        if (idx == 0) {
            // rms_norm_f16 uses WaveSum + Workgroup Barrier (no shuffle).
            try std.testing.expect(info.has_group_non_uniform_cap);
            try std.testing.expect(info.has_group_non_uniform_arithmetic_cap);
            try std.testing.expect(!info.has_group_non_uniform_shuffle_cap);
            try std.testing.expect(info.has_group_non_uniform_fadd);
            try std.testing.expect(info.has_control_barrier);
        } else {
            // Pure elementwise ops (silu_mul, rope, gated_residual_inject, softcapped_swiglu) emit zero subgroup caps.
            try std.testing.expect(!info.has_group_non_uniform_cap);
            try std.testing.expect(!info.has_group_non_uniform_arithmetic_cap);
            try std.testing.expect(!info.has_group_non_uniform_shuffle_cap);
            if (idx == 1 or idx == 3 or idx == 4) {
                try std.testing.expect(info.has_nontemporal);
            }
        }
    }
}

fn buildSpvFullProbe(allocator: std.mem.Allocator) !ast.Kernel {
    var b = ast.Builder.init(allocator, "spv_full_probe", 64);
    errdefer b.deinit();

    const p_in = try b.addParam("in_buf", .ptr_const, .f32);
    const p_out = try b.addParam("out_buf", .ptr_mut, .f32);
    const p_flag = try b.addParam("flag", .scalar, .bool);
    const p_idx = try b.addParam("dyn_idx", .scalar, .i32);
    const s_buf = try b.addLds("s_buf", .f16, 8);

    const lane = try b.laneId();
    const wave = try b.waveId();
    const x_d = try b.declVar("x", .f32, false, try b.loadGlobal(p_in, lane, .dlc));
    const peer_d = try b.declVar("peer", .f32, false, try b.laneShuffleXor(try b.varRef(x_d.var_id), 16));
    const mx_d = try b.declVar("mx", .f32, false, try b.waveMax(try b.bin(.add, try b.varRef(x_d.var_id), try b.varRef(peer_d.var_id))));

    const st_lds = try b.storeLds(s_buf, try b.param(p_idx), try b.varRef(mx_d.var_id));
    const bar = try b.barrier();
    const ld_lds = try b.declVar("lv", .f32, true, try b.loadLds(s_buf, try b.param(p_idx)));
    const neg_upd = try b.assign(ld_lds.var_id, try b.neg(try b.cast(.f16, try b.varRef(ld_lds.var_id))));
    const pos_upd = try b.assign(ld_lds.var_id, try b.bin(.add, try b.varRef(ld_lds.var_id), try b.cast(.f32, wave)));
    const ifs = try b.ifStmt(try b.param(p_flag), &.{pos_upd}, &.{neg_upd});
    const st_out = try b.storeGlobal(p_out, lane, try b.varRef(ld_lds.var_id), .nontemporal);

    return try b.finish(&.{ x_d.stmt_id, peer_d.stmt_id, mx_d.stmt_id, st_lds, bar, ld_lds.stmt_id, ifs, st_out });
}

fn buildSpvLoopBoundsProbe(allocator: std.mem.Allocator) !ast.Kernel {
    var b = ast.Builder.init(allocator, "spv_loop_bounds", 32);
    errdefer b.deinit();
    const iv_u = try b.addLoopIterVar("i", .u32);
    const lp_u = try b.loop(iv_u, try b.constU32(0), try b.constU32(0xffff_fff0), try b.constU32(0x1000_0000), &.{});
    const iv_i = try b.addLoopIterVar("j", .i32);
    const lp_i = try b.loop(iv_i, try b.constI32(std.math.maxInt(i32) - 10), try b.constI32(std.math.maxInt(i32)), try b.constI32(16), &.{});
    return try b.finish(&.{ lp_u, lp_i });
}

fn buildSpvBoolEqProbe(allocator: std.mem.Allocator) !ast.Kernel {
    var b = ast.Builder.init(allocator, "spv_bool_eq_probe", 32);
    errdefer b.deinit();
    const p_a = try b.addParam("a", .scalar, .bool);
    const p_b = try b.addParam("b", .scalar, .bool);
    const p_out = try b.addParam("out", .ptr_mut, .f32);
    const idx = try b.tid(.x);
    const eq_v = try b.bin(.eq, try b.param(p_a), try b.param(p_b));
    const ne_v = try b.bin(.ne, try b.param(p_a), try b.param(p_b));
    const st_eq = try b.storeGlobal(p_out, idx, try b.cast(.f32, eq_v), .cached);
    const st_ne = try b.storeGlobal(p_out, try b.bin(.add, idx, try b.constU32(32)), try b.cast(.f32, ne_v), .cached);
    return try b.finish(&.{ st_eq, st_ne });
}

fn buildSpvShortCircuitAndFneProbe(allocator: std.mem.Allocator) !ast.Kernel {
    var b = ast.Builder.init(allocator, "spv_short_circuit_fne", 32);
    errdefer b.deinit();
    const p_in = try b.addParam("in_buf", .ptr_const, .f32);
    const p_out = try b.addParam("out_buf", .ptr_mut, .f32);
    const p_n = try b.addParam("n", .scalar, .u32);
    const p_t = try b.addParam("t", .scalar, .f32);
    const p_flag = try b.addParam("flag", .scalar, .bool);

    const idx = try b.laneId();
    // Guarded global load behind && (must not evaluate when idx >= n) nested inside ||.
    const in_bounds = try b.bin(.lt, idx, try b.param(p_n));
    const ne_t = try b.bin(.ne, try b.loadGlobal(p_in, idx, .cached), try b.param(p_t));
    const and_cond = try b.bin(.logical_and, in_bounds, ne_t);
    const cond = try b.bin(.logical_or, and_cond, try b.param(p_flag));
    const st = try b.storeGlobal(p_out, idx, try b.constF32(1.0), .cached);
    const ifs = try b.ifStmt(cond, &.{st}, &.{});
    return try b.finish(&.{ifs});
}

test "SPIR-V 1.6 covers WaveMax, LaneShuffleXor, DLC, LDS bounds, casts, if/else, and near-max loops" {
    const allocator = std.testing.allocator;

    // 1) WaveMax + LaneShuffleXor + DLC load + i32/u32/bool casts + if/else.
    {
        var k = try buildSpvFullProbe(allocator);
        defer k.deinit(allocator);

        const spv = try emit_spirv.emitKernel(&k, allocator);
        defer allocator.free(spv);
        const info = try emit_spirv.validateSpirv(spv);
        try std.testing.expect(info.has_nontemporal);
        try std.testing.expect(info.has_group_non_uniform_cap);
        try std.testing.expect(info.has_group_non_uniform_arithmetic_cap);
        try std.testing.expect(info.has_group_non_uniform_shuffle_cap);
        try std.testing.expect(info.has_group_non_uniform_fmax);
        try std.testing.expect(info.has_group_non_uniform_shuffle_xor);
        try std.testing.expect(info.has_control_barrier);
    }

    // 2) Zero-param kernel with u32 and i32 loops near max bounds (no f16 cap/type or 16-bit storage).
    {
        var k = try buildSpvLoopBoundsProbe(allocator);
        defer k.deinit(allocator);

        const spv = try emit_spirv.emitKernel(&k, allocator);
        defer allocator.free(spv);
        const info = try emit_spirv.validateSpirv(spv);
        try std.testing.expectEqual(@as(u32, 1), info.entry_points);
        try std.testing.expect(info.has_local_size);
        try std.testing.expect(!info.has_float16_cap);
        try std.testing.expect(!info.has_f16_type);
        try std.testing.expect(!info.has_group_non_uniform_cap);
        try std.testing.expect(!info.has_group_non_uniform_arithmetic_cap);
        try std.testing.expect(!info.has_group_non_uniform_shuffle_cap);
        try std.testing.expect(!info.has_16bit_storage_ext);
        try std.testing.expect(!info.has_storage_buffer_16bit_access);
    }

    // 3) Scalar f16 push-constant param emits StoragePushConstant16 + SPV_KHR_16bit_storage.
    {
        var b = ast.Builder.init(allocator, "spv_f16_scalar_pc", 32);
        defer b.deinit();
        const p_scale = try b.addParam("scale", .scalar, .f16);
        const p_out = try b.addParam("out", .ptr_mut, .f32);
        const st = try b.storeGlobal(p_out, try b.laneId(), try b.param(p_scale), .cached);
        var k = try b.finish(&.{st});
        defer k.deinit(allocator);

        const spv = try emit_spirv.emitKernel(&k, allocator);
        defer allocator.free(spv);
        const info = try emit_spirv.validateSpirv(spv);
        try std.testing.expect(info.has_16bit_storage_ext);
        try std.testing.expect(info.has_storage_push_constant_16);
        try std.testing.expect(!info.has_storage_buffer_16bit_access);
    }

    // 4) Short-circuit && / || (nested with guarded load) + IEEE float != (OpFUnordNotEqual).
    {
        var k = try buildSpvShortCircuitAndFneProbe(allocator);
        defer k.deinit(allocator);

        const spv = try emit_spirv.emitKernel(&k, allocator);
        defer allocator.free(spv);
        _ = try emit_spirv.validateSpirv(spv);

        var phi_count: u32 = 0;
        var sel_merge_count: u32 = 0;
        var funord_ne_count: u32 = 0;
        var ford_ne_count: u32 = 0;
        var logical_eager_count: u32 = 0;
        var pos: usize = 20;
        while (pos + 4 <= spv.len) {
            const head = std.mem.readInt(u32, spv[pos..][0..4], .little);
            const wc: usize = @intCast(head >> 16);
            const op: u16 = @intCast(head & 0xFFFF);
            if (op == 245) phi_count += 1; // OpPhi
            if (op == 247) sel_merge_count += 1; // OpSelectionMerge
            if (op == 183) funord_ne_count += 1; // OpFUnordNotEqual
            if (op == 182) ford_ne_count += 1; // OpFOrdNotEqual
            if (op == 166 or op == 167) logical_eager_count += 1; // OpLogicalOr / OpLogicalAnd
            pos += wc * 4;
        }
        // Nested (idx < n && in[idx] != t) || flag -> 2 OpPhi, 3 OpSelectionMerge (2 short-circuit + 1 if),
        // 1 OpFUnordNotEqual, 0 OpFOrdNotEqual, 0 eager OpLogicalAnd/Or.
        try std.testing.expectEqual(@as(u32, 2), phi_count);
        try std.testing.expect(sel_merge_count >= 3);
        try std.testing.expectEqual(@as(u32, 1), funord_ne_count);
        try std.testing.expectEqual(@as(u32, 0), ford_ne_count);
        try std.testing.expectEqual(@as(u32, 0), logical_eager_count);
    }

    // 5) FP32-only kernel with lane_id emits GroupNonUniform only (no arith/shuffle/f16).
    {
        var b = ast.Builder.init(allocator, "spv_f32_only", 32);
        defer b.deinit();
        const p_in = try b.addParam("in_buf", .ptr_const, .f32);
        const p_out = try b.addParam("out_buf", .ptr_mut, .f32);
        const idx = try b.laneId();
        const v = try b.loadGlobal(p_in, idx, .cached);
        const st = try b.storeGlobal(p_out, idx, try b.bin(.add, v, try b.constF32(1.0)), .cached);
        var k = try b.finish(&.{st});
        defer k.deinit(allocator);

        const spv = try emit_spirv.emitKernel(&k, allocator);
        defer allocator.free(spv);
        const info = try emit_spirv.validateSpirv(spv);
        try std.testing.expect(!info.has_float16_cap);
        try std.testing.expect(!info.has_f16_type);
        try std.testing.expect(!info.has_16bit_storage_ext);
        try std.testing.expect(info.has_group_non_uniform_cap);
        try std.testing.expect(!info.has_group_non_uniform_arithmetic_cap);
        try std.testing.expect(!info.has_group_non_uniform_shuffle_cap);
    }

    // 6) Shuffle-only kernel emits GroupNonUniform + GroupNonUniformShuffle (no arithmetic).
    {
        var b = ast.Builder.init(allocator, "spv_shuffle_only", 32);
        defer b.deinit();
        const p_in = try b.addParam("in_buf", .ptr_const, .f32);
        const p_out = try b.addParam("out_buf", .ptr_mut, .f32);
        const idx = try b.tid(.x);
        const v = try b.loadGlobal(p_in, idx, .cached);
        const sh = try b.laneShuffleXor(v, 1);
        const st = try b.storeGlobal(p_out, idx, sh, .cached);
        var k = try b.finish(&.{st});
        defer k.deinit(allocator);

        const spv = try emit_spirv.emitKernel(&k, allocator);
        defer allocator.free(spv);
        const info = try emit_spirv.validateSpirv(spv);
        try std.testing.expect(info.has_group_non_uniform_cap);
        try std.testing.expect(!info.has_group_non_uniform_arithmetic_cap);
        try std.testing.expect(info.has_group_non_uniform_shuffle_cap);
        try std.testing.expect(info.has_group_non_uniform_shuffle_xor);
    }

    // 7) Bool == and != lower to OpLogicalEqual (164) / OpLogicalNotEqual (165).
    {
        var k = try buildSpvBoolEqProbe(allocator);
        defer k.deinit(allocator);

        const spv = try emit_spirv.emitKernel(&k, allocator);
        defer allocator.free(spv);
        _ = try emit_spirv.validateSpirv(spv);

        var leq: u32 = 0;
        var lne: u32 = 0;
        var pos: usize = 20;
        while (pos + 4 <= spv.len) {
            const head = std.mem.readInt(u32, spv[pos..][0..4], .little);
            const wc: usize = @intCast(head >> 16);
            const op: u16 = @intCast(head & 0xFFFF);
            if (op == 164) leq += 1;
            if (op == 165) lne += 1;
            pos += wc * 4;
        }
        try std.testing.expectEqual(@as(u32, 1), leq);
        try std.testing.expectEqual(@as(u32, 1), lne);
    }

    // 8) Unreachable dead expressions in Kernel.exprs must not trigger Float16 or GroupNonUniform* caps.
    {
        var b = ast.Builder.init(allocator, "spv_dead_exprs_probe", 32);
        defer b.deinit();
        const p_out = try b.addParam("out", .ptr_mut, .f32);
        // Dead expressions (never referenced by kernel.body):
        _ = try b.cast(.f16, try b.constF32(1.0));
        _ = try b.waveSum(try b.constF32(1.0));
        _ = try b.waveMax(try b.constF32(1.0));
        _ = try b.laneShuffleXor(try b.constF32(1.0), 1);
        _ = try b.laneId();
        _ = try b.waveId();
        // Live body uses only tid.x and f32:
        const st = try b.storeGlobal(p_out, try b.tid(.x), try b.constF32(2.0), .cached);
        var k = try b.finish(&.{st});
        defer k.deinit(allocator);

        const spv = try emit_spirv.emitKernel(&k, allocator);
        defer allocator.free(spv);
        const info = try emit_spirv.validateSpirv(spv);
        try std.testing.expect(!info.has_float16_cap);
        try std.testing.expect(!info.has_f16_type);
        try std.testing.expect(!info.has_16bit_storage_ext);
        try std.testing.expect(!info.has_group_non_uniform_cap);
        try std.testing.expect(!info.has_group_non_uniform_arithmetic_cap);
        try std.testing.expect(!info.has_group_non_uniform_shuffle_cap);
    }
}

test "built-in SPIR-V validator rejects corrupted headers and truncated modules" {
    const allocator = std.testing.allocator;
    var k = try ops.buildSiluMulF16(allocator);
    defer k.deinit(allocator);

    const valid = try emit_spirv.emitKernel(&k, allocator);
    defer allocator.free(valid);
    _ = try emit_spirv.validateSpirv(valid);

    // Bad magic.
    const bad_magic = try allocator.dupe(u8, valid);
    defer allocator.free(bad_magic);
    std.mem.writeInt(u32, bad_magic[0..4], 0xDEADBEEF, .little);
    try std.testing.expectError(error.InvalidMagic, emit_spirv.validateSpirv(bad_magic));

    // Bad version (1.5 instead of 1.6).
    const bad_ver = try allocator.dupe(u8, valid);
    defer allocator.free(bad_ver);
    std.mem.writeInt(u32, bad_ver[4..8], 0x00010500, .little);
    try std.testing.expectError(error.InvalidVersion, emit_spirv.validateSpirv(bad_ver));

    // Truncated bytes (not word-aligned).
    try std.testing.expectError(error.InvalidLength, emit_spirv.validateSpirv(valid[0 .. valid.len - 2]));

    // Bad bound (0).
    const bad_bound = try allocator.dupe(u8, valid);
    defer allocator.free(bad_bound);
    std.mem.writeInt(u32, bad_bound[12..16], 0, .little);
    try std.testing.expectError(error.InvalidBound, emit_spirv.validateSpirv(bad_bound));

    // Missing StorageBuffer16BitAccess on an f16 buffer kernel.
    const no_sb16 = try allocator.dupe(u8, valid);
    defer allocator.free(no_sb16);
    var pos: usize = 20;
    var patched = false;
    while (pos + 8 <= no_sb16.len) {
        const head = std.mem.readInt(u32, no_sb16[pos..][0..4], .little);
        const wc: usize = @intCast(head >> 16);
        const op: u16 = @intCast(head & 0xFFFF);
        if (op == 17 and wc == 2 and std.mem.readInt(u32, no_sb16[pos + 4 ..][0..4], .little) == 4433) {
            std.mem.writeInt(u32, no_sb16[pos + 4 ..][0..4], 11, .little); // replace with Int64
            patched = true;
            break;
        }
        pos += wc * 4;
    }
    try std.testing.expect(patched);
    try std.testing.expectError(error.MissingRequiredCapability, emit_spirv.validateSpirv(no_sb16));

    // OpLoad immediately after OpLoopMerge must be rejected with InvalidLoopMergePlacement.
    var k_loop = try ops.buildRmsNormF16(allocator);
    defer k_loop.deinit(allocator);
    const loop_valid = try emit_spirv.emitKernel(&k_loop, allocator);
    defer allocator.free(loop_valid);
    _ = try emit_spirv.validateSpirv(loop_valid);

    const loop_bad = try allocator.alloc(u8, loop_valid.len);
    defer allocator.free(loop_bad);
    @memcpy(loop_bad, loop_valid);
    // Locate exact OpLoad (61) -> OpULessThan (176) -> OpLoopMerge (246) sequence and place OpLoopMerge before OpLoad.
    var lpos: usize = 20;
    var p2_pos: usize = 0;
    var p2_op: u16 = 0;
    var p1_pos: usize = 0;
    var p1_op: u16 = 0;
    var swapped = false;
    while (lpos + 4 <= loop_valid.len) {
        const head = std.mem.readInt(u32, loop_valid[lpos..][0..4], .little);
        const wc: usize = @intCast(head >> 16);
        const op: u16 = @intCast(head & 0xFFFF);
        const byte_len = wc * 4;
        if (op == 246 and p1_op == 176 and p2_op == 61) {
            const end_pos = lpos + byte_len;
            @memcpy(loop_bad[p2_pos .. p2_pos + byte_len], loop_valid[lpos..end_pos]);
            @memcpy(loop_bad[p2_pos + byte_len .. end_pos], loop_valid[p2_pos..lpos]);
            swapped = true;
            break;
        }
        p2_pos = p1_pos;
        p2_op = p1_op;
        p1_pos = lpos;
        p1_op = op;
        lpos += byte_len;
    }
    try std.testing.expect(swapped);
    try std.testing.expectError(error.InvalidLoopMergePlacement, emit_spirv.validateSpirv(loop_bad));
}

test "standalone HIP export is self-contained, deterministic, and matches default kernel bodies" {
    const allocator = std.testing.allocator;
    var kernels = try ops.buildAllSharedOps(allocator);
    defer for (&kernels) |*k| k.deinit(allocator);

    const def_a = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(def_a);
    const def_b = try emit_hip.emitModuleWithOptions(&kernels, .{ .standalone = false }, allocator);
    defer allocator.free(def_b);
    try std.testing.expectEqualStrings(def_a, def_b);

    const sa_a = try emit_hip.emitStandaloneModule(&kernels, allocator);
    defer allocator.free(sa_a);
    const sa_b = try emit_hip.emitModuleWithOptions(&kernels, .{ .standalone = true }, allocator);
    defer allocator.free(sa_b);
    try std.testing.expectEqualStrings(sa_a, sa_b);

    // Zero external hix2_kir_*.h includes and zero forbidden constructs.
    const forbidden = [_][]const u8{
        "#include \"hix2_kir_",
        "#ifdef",
        "#ifndef",
        "#if defined(",
        "__gfx",
        "HIX2_RDNA",
        "flat_load_",
        "flat_store_",
        "v_movrel",
    };
    if (containsAny(sa_a, &forbidden)) |bad| {
        std.debug.print("Forbidden token in standalone HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }

    // Required standalone Wave32 helpers present.
    try std.testing.expect(std.mem.indexOf(u8, sa_a, "#include <hip/hip_runtime.h>") != null);
    try std.testing.expect(std.mem.indexOf(u8, sa_a, "namespace hix2_kir") != null);
    try std.testing.expect(std.mem.indexOf(u8, sa_a, "wave_sum_f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, sa_a, "wave_max_f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, sa_a, "shfl_xor_f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, sa_a, "f16_bits_to_f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, sa_a, "f32_to_f16_bits_rn") != null);
    try std.testing.expect(std.mem.indexOf(u8, sa_a, "store_nt_u16") != null);
    try std.testing.expect(std.mem.indexOf(u8, sa_a, "store_nt_f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, sa_a, "G_CPTR(") != null);
    try std.testing.expect(std.mem.indexOf(u8, sa_a, "G_PTR(") != null);

    // Every emitted kernel body in standalone mode matches default emitModule byte-for-byte.
    const marker_def = "} // namespace hix2_kir_ir\n\n";
    const def_idx = std.mem.indexOf(u8, def_a, marker_def) orelse return error.TestUnexpectedResult;
    const sa_idx = std.mem.indexOf(u8, sa_a, marker_def) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings(def_a[def_idx..], sa_a[sa_idx..]);

    // Default target_arch is gfx1030 (128 MB MALL); zero-MALL targets (e.g. gfx1150, gfx1011)
    // emit 0u so has_mall() evaluates to false and loads use the ordinary-load fallback.
    try std.testing.expect(std.mem.indexOf(u8, sa_a, "inline constexpr TargetArch kTargetArch{32u, 65536u, 128u, true, true, false};") != null);

    const sa_1150 = try emit_hip.emitModuleWithOptions(&kernels, .{ .standalone = true, .target_arch = .gfx1150 }, allocator);
    defer allocator.free(sa_1150);
    try std.testing.expect(!emit_hip.TargetArch.gfx1150.hasMall());
    try std.testing.expect(std.mem.indexOf(u8, sa_1150, "target=gfx1150") != null);
    try std.testing.expect(std.mem.indexOf(u8, sa_1150, "inline constexpr TargetArch kTargetArch{32u, 65536u, 0u, true, true, true};") != null);
    if (containsAny(sa_1150, &forbidden)) |bad| {
        std.debug.print("Forbidden token in standalone gfx1150 HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }

    const sa_1011 = try emit_hip.emitModuleWithOptions(&kernels, .{ .standalone = true, .target_arch = .gfx1011 }, allocator);
    defer allocator.free(sa_1011);
    try std.testing.expect(!emit_hip.TargetArch.gfx1011.hasMall());
    try std.testing.expect(std.mem.indexOf(u8, sa_1011, "target=gfx1011") != null);
    try std.testing.expect(std.mem.indexOf(u8, sa_1011, "inline constexpr TargetArch kTargetArch{32u, 65536u, 0u, true, true, false};") != null);

    const sa_1100 = try emit_hip.emitModuleWithOptions(&kernels, .{ .standalone = true, .target_arch = .gfx1100 }, allocator);
    defer allocator.free(sa_1100);
    try std.testing.expect(emit_hip.TargetArch.gfx1100.hasMall());
    try std.testing.expect(std.mem.indexOf(u8, sa_1100, "inline constexpr TargetArch kTargetArch{32u, 65536u, 96u, true, true, true};") != null);
}

test "emission works cleanly as CLI-free library (optional dump via KIR_IR_DUMP_DIR)" {
    const allocator = std.testing.allocator;
    const dump_dir = std.c.getenv("KIR_IR_DUMP_DIR") orelse return;
    const dir_path = std.mem.span(dump_dir);

    var kernels = try ops.buildAllSharedOps(allocator);
    defer for (&kernels) |*k| k.deinit(allocator);

    const hip = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(hip);
    const hip_sa = try emit_hip.emitStandaloneModule(&kernels, allocator);
    defer allocator.free(hip_sa);
    const msl = try emit_metal.emitModule(&kernels, allocator);
    defer allocator.free(msl);
    const spv = try emit_spirv.emitModule(&kernels, allocator);
    defer allocator.free(spv);

    var io = std.Io.Threaded.init(allocator, .{});
    defer io.deinit();
    const dir = try std.Io.Dir.openDirAbsolute(io.io(), dir_path, .{});
    defer dir.close(io.io());

    try dir.writeFile(io.io(), .{ .sub_path = "shared_ops.hip.h", .data = hip });
    try dir.writeFile(io.io(), .{ .sub_path = "shared_ops.standalone.hip.h", .data = hip_sa });
    try dir.writeFile(io.io(), .{ .sub_path = "shared_ops.metal", .data = msl });
    try dir.writeFile(io.io(), .{ .sub_path = "shared_ops.spv", .data = spv });

    for (&kernels) |*k| {
        const k_spv = try emit_spirv.emitKernel(k, allocator);
        defer allocator.free(k_spv);
        const fname = try std.fmt.allocPrint(allocator, "{s}.spv", .{k.name});
        defer allocator.free(fname);
        try dir.writeFile(io.io(), .{ .sub_path = fname, .data = k_spv });
    }

    var full_probe = try buildSpvFullProbe(allocator);
    defer full_probe.deinit(allocator);
    const full_spv = try emit_spirv.emitKernel(&full_probe, allocator);
    defer allocator.free(full_spv);
    try dir.writeFile(io.io(), .{ .sub_path = "spv_full_probe.spv", .data = full_spv });

    var loop_probe = try buildSpvLoopBoundsProbe(allocator);
    defer loop_probe.deinit(allocator);
    const loop_spv = try emit_spirv.emitKernel(&loop_probe, allocator);
    defer allocator.free(loop_spv);
    try dir.writeFile(io.io(), .{ .sub_path = "spv_loop_bounds.spv", .data = loop_spv });

    var sc_probe = try buildSpvShortCircuitAndFneProbe(allocator);
    defer sc_probe.deinit(allocator);
    const sc_spv = try emit_spirv.emitKernel(&sc_probe, allocator);
    defer allocator.free(sc_spv);
    try dir.writeFile(io.io(), .{ .sub_path = "spv_short_circuit_fne.spv", .data = sc_spv });

    var bool_eq_probe = try buildSpvBoolEqProbe(allocator);
    defer bool_eq_probe.deinit(allocator);
    const bool_eq_spv = try emit_spirv.emitKernel(&bool_eq_probe, allocator);
    defer allocator.free(bool_eq_spv);
    try dir.writeFile(io.io(), .{ .sub_path = "spv_bool_eq_probe.spv", .data = bool_eq_spv });

    var k1_probe = try buildWaveK1ComputeProbe(allocator);
    defer k1_probe.deinit(allocator);
    const k1_spv = try emit_spirv.emitKernel(&k1_probe, allocator);
    defer allocator.free(k1_spv);
    try dir.writeFile(io.io(), .{ .sub_path = "wave_k1_compute.spv", .data = k1_spv });
    const k1_msl = try emit_metal.emitModule(&.{k1_probe}, allocator);
    defer allocator.free(k1_msl);
    try dir.writeFile(io.io(), .{ .sub_path = "wave_k1_compute.metal", .data = k1_msl });
    const k1_hip = try emit_hip.emitStandaloneModule(&.{k1_probe}, allocator);
    defer allocator.free(k1_hip);
    try dir.writeFile(io.io(), .{ .sub_path = "wave_k1_compute.standalone.hip.h", .data = k1_hip });

    var k1_wmma_probe = try buildWaveK1WmmaProbe(allocator);
    defer k1_wmma_probe.deinit(allocator);
    const k1_wmma_spv = try emit_spirv.emitKernel(&k1_wmma_probe, allocator);
    defer allocator.free(k1_wmma_spv);
    try dir.writeFile(io.io(), .{ .sub_path = "wave_k1_wmma.spv", .data = k1_wmma_spv });
    const k1_wmma_msl = try emit_metal.emitModule(&.{k1_wmma_probe}, allocator);
    defer allocator.free(k1_wmma_msl);
    try dir.writeFile(io.io(), .{ .sub_path = "wave_k1_wmma.metal", .data = k1_wmma_msl });
}

fn buildWaveK1ComputeProbe(allocator: std.mem.Allocator) !ast.Kernel {
    var b = ast.Builder.init(allocator, "wave_k1_compute_probe", 32);
    errdefer b.deinit();

    const p_in_u = try b.addParam("in_u", .ptr_const, .u32);
    const p_out_u = try b.addParam("out_u", .ptr_mut, .u32);
    const p_in_f = try b.addParam("in_f", .ptr_const, .f32);
    const p_out_f = try b.addParam("out_f", .ptr_mut, .f32);
    const p_out_i = try b.addParam("out_i", .ptr_mut, .i32);
    const p_n = try b.addParam("n", .scalar, .u32);

    const s_u = try b.addLdsAligned("s_u", .u32, 32, 16);
    const s_i = try b.addLdsAligned("s_i", .i32, 32, 16);
    const s_f = try b.addLdsAligned("s_f", .f32, 128, 16);

    const tid = try b.tid(.x);
    const lane = try b.laneId();
    const v4u = try b.declVar("v4u", .vec4_u32, false, try b.loadGlobalVec4(p_in_u, tid, .dlc));
    const eu0 = try b.vec4Extract(try b.varRef(v4u.var_id), 0);
    const eu1 = try b.vec4Extract(try b.varRef(v4u.var_id), 1);
    const eu2 = try b.vec4Extract(try b.varRef(v4u.var_id), 2);
    const eu3 = try b.vec4Extract(try b.varRef(v4u.var_id), 3);
    const d4 = try b.declVar("d4", .i32, false, try b.dot4I8(eu0, eu1, try b.constI32(0)));
    const bfe_u = try b.declVar("bu", .u32, false, try b.bfeU32(eu2, try b.constU32(4), try b.constU32(8)));
    const bfe_i = try b.declVar("bi", .i32, false, try b.bfeI32(try b.varRef(d4.var_id), try b.constU32(0), try b.constU32(16)));
    const bp = try b.declVar("bp", .u32, false, try b.bytePerm(eu0, eu1, eu3));

    const packed_u = try b.vec4Pack(try b.varRef(bfe_u.var_id), try b.varRef(bp.var_id), eu2, eu3);
    const st_v4u = try b.storeGlobalVec4(p_out_u, tid, packed_u, .nontemporal);

    const v4f = try b.declVar("v4f", .vec4_f32, false, try b.loadGlobalVec4(p_in_f, tid, .cached));
    const d2 = try b.declVar("d2", .f32, false, try b.dot2F16(eu0, eu1, try b.vec4Extract(try b.varRef(v4f.var_id), 0)));
    const packed_f = try b.vec4Pack(
        try b.varRef(d2.var_id),
        try b.vec4Extract(try b.varRef(v4f.var_id), 1),
        try b.vec4Extract(try b.varRef(v4f.var_id), 2),
        try b.vec4Extract(try b.varRef(v4f.var_id), 3),
    );
    const st_v4f = try b.storeGlobalVec4(p_out_f, tid, packed_f, .cached);

    const ag_u = try b.declVar("ag_u", .u32, false, try b.atomicGlobal(.add, p_out_u, try b.constU32(0), try b.varRef(bfe_u.var_id)));
    const ag_umin = try b.declVar("ag_umin", .u32, false, try b.atomicGlobal(.min, p_out_u, try b.constU32(1), try b.varRef(ag_u.var_id)));
    const ag_umax = try b.declVar("ag_umax", .u32, false, try b.atomicGlobal(.max, p_out_u, try b.constU32(2), try b.varRef(ag_umin.var_id)));
    const ag_i = try b.declVar("ag_i", .i32, false, try b.atomicGlobal(.add, p_out_i, try b.constU32(0), try b.varRef(bfe_i.var_id)));
    const ag_imin = try b.declVar("ag_imin", .i32, false, try b.atomicGlobal(.min, p_out_i, try b.constU32(1), try b.varRef(ag_i.var_id)));
    const ag_imax = try b.declVar("ag_imax", .i32, false, try b.atomicGlobal(.max, p_out_i, try b.constU32(2), try b.varRef(ag_imin.var_id)));

    // Both constant-index and dynamic-index LDS atomics.
    const al_c = try b.declVar("al_c", .u32, false, try b.atomicLds(.add, s_u, try b.constU32(0), try b.varRef(ag_umax.var_id)));
    const al_d = try b.declVar("al_d", .i32, false, try b.atomicLds(.max, s_i, lane, try b.varRef(ag_imax.var_id)));
    const st_al_u = try b.storeGlobal(p_out_u, try b.constU32(3), try b.varRef(al_c.var_id), .cached);
    const st_al_i = try b.storeGlobal(p_out_i, try b.constU32(3), try b.varRef(al_d.var_id), .cached);

    const st_fw = try b.storeLds(s_f, tid, try b.varRef(d2.var_id));
    const bar = try b.barrier();
    const fw = try b.fwht128(s_f, try b.constU32(0));
    const ld_fw = try b.storeGlobal(p_out_f, tid, try b.loadLds(s_f, tid), .cached);

    const guard = try b.ifStmt(try b.bin(.lt, tid, try b.param(p_n)), &.{
        v4u.stmt_id,
        d4.stmt_id,
        bfe_u.stmt_id,
        bfe_i.stmt_id,
        bp.stmt_id,
        st_v4u,
        v4f.stmt_id,
        d2.stmt_id,
        st_v4f,
        ag_u.stmt_id,
        ag_umin.stmt_id,
        ag_umax.stmt_id,
        ag_i.stmt_id,
        ag_imin.stmt_id,
        ag_imax.stmt_id,
        al_c.stmt_id,
        al_d.stmt_id,
        st_al_u,
        st_al_i,
        st_fw,
    }, &.{});

    return try b.finish(&.{ guard, bar, fw, ld_fw });
}

fn buildWaveK1WmmaProbe(allocator: std.mem.Allocator) !ast.Kernel {
    var b = ast.Builder.init(allocator, "wave_k1_wmma_probe", 32);
    errdefer b.deinit();

    const p_out = try b.addParam("out", .ptr_mut, .f32);
    const s_a = try b.addLdsAligned("s_a", .f16, 256, 16);
    const s_b = try b.addLdsAligned("s_b", .f16, 256, 16);
    const s_c = try b.addLdsAligned("s_c", .f32, 256, 16);
    const s_d = try b.addLdsAligned("s_d", .f32, 256, 16);

    const tid = try b.tid(.x);
    const st_a = try b.storeLds(s_a, tid, try b.constF32(1.0));
    const st_b = try b.storeLds(s_b, tid, try b.constF32(1.0));
    const st_c = try b.storeLds(s_c, tid, try b.constF32(0.0));
    const bar = try b.barrier();
    const wm = try b.wmma16x16F16(
        s_a,
        try b.constU32(0),
        try b.constU32(16),
        s_b,
        try b.constU32(0),
        try b.constU32(16),
        s_c,
        try b.constU32(0),
        try b.constU32(16),
        s_d,
        try b.constU32(0),
        try b.constU32(16),
    );
    const st_out = try b.storeGlobal(p_out, tid, try b.loadLds(s_d, tid), .cached);

    return try b.finish(&.{ st_a, st_b, st_c, bar, wm, st_out });
}

test "Wave K1 extensions lower cleanly to HIP, standalone HIP, Metal 4, and SPIR-V 1.6" {
    const allocator = std.testing.allocator;

    var k_cmp = try buildWaveK1ComputeProbe(allocator);
    defer k_cmp.deinit(allocator);
    try k_cmp.validate();

    const hip_def = try emit_hip.emitModule(&.{k_cmp}, allocator);
    defer allocator.free(hip_def);
    const hip_sa = try emit_hip.emitModuleWithOptions(&.{k_cmp}, .{ .standalone = true, .target_arch = .gfx1030 }, allocator);
    defer allocator.free(hip_sa);
    const hip_1010 = try emit_hip.emitModuleWithOptions(&.{k_cmp}, .{ .standalone = true, .target_arch = .gfx1010 }, allocator);
    defer allocator.free(hip_1010);
    const hip_1100 = try emit_hip.emitModuleWithOptions(&.{k_cmp}, .{ .standalone = true, .target_arch = .gfx1100 }, allocator);
    defer allocator.free(hip_1100);

    // Lossless standalone HIP parity on kernel body.
    const body_marker = "extern \"C\" __global__";
    const def_idx = std.mem.indexOf(u8, hip_def, body_marker).?;
    const sa_idx = std.mem.indexOf(u8, hip_sa, body_marker).?;
    try std.testing.expectEqualStrings(hip_def[def_idx..], hip_sa[sa_idx..]);
    try std.testing.expect(std.mem.indexOf(u8, hip_1010, "false, false, false") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_1100, "true, true, true") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_def, "#include \"hix2_kir_mma.h\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_def, "hix2_kir::kir_dot4_i8(") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_def, "__builtin_amdgcn_sdot4") == null);
    try std.testing.expect(std.mem.indexOf(u8, hip_def, "kir_ir_load_vec4_dlc") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_def, "kir_ir_fwht_128") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_def, "32u - offset") != null);
    try std.testing.expect(std.mem.indexOf(u8, hip_def, "__align__(16) __shared__") != null);

    const msl = try emit_metal.emitModule(&.{k_cmp}, allocator);
    defer allocator.free(msl);
    const msl_b = try emit_metal.emitModule(&.{k_cmp}, allocator);
    defer allocator.free(msl_b);
    try std.testing.expectEqualStrings(msl, msl_b);
    try std.testing.expect(std.mem.indexOf(u8, msl, "kir_dot4_i8(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "kir_dot2_f16(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "kir_bfe_u32(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "32u - offset") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "kir_byte_perm(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "kir_fwht_128(") != null);

    const spv_a = try emit_spirv.emitKernel(&k_cmp, allocator);
    defer allocator.free(spv_a);
    const spv_b = try emit_spirv.emitKernel(&k_cmp, allocator);
    defer allocator.free(spv_b);
    try std.testing.expectEqualSlices(u8, spv_a, spv_b);
    const info = try emit_spirv.validateSpirv(spv_a);
    try std.testing.expect(info.has_dot_product_cap);
    try std.testing.expect(info.has_int_dot_ext);
    try std.testing.expect(info.has_sdot);
    try std.testing.expect(info.has_atomic_op);
    try std.testing.expect(info.has_bitfield_extract);
    try std.testing.expect(info.has_group_non_uniform_shuffle_xor);

    // Cooperative matrix / WMMA kernel probe across all 3 backends.
    var k_wm = try buildWaveK1WmmaProbe(allocator);
    defer k_wm.deinit(allocator);
    try k_wm.validate();

    const wm_hip = try emit_hip.emitModule(&.{k_wm}, allocator);
    defer allocator.free(wm_hip);
    try std.testing.expect(std.mem.indexOf(u8, wm_hip, "kir_ir_wmma_16x16_f16(") != null);

    const wm_msl = try emit_metal.emitModule(&.{k_wm}, allocator);
    defer allocator.free(wm_msl);
    try std.testing.expect(std.mem.indexOf(u8, wm_msl, "simdgroup_multiply_accumulate(") != null);

    const wm_spv = try emit_spirv.emitKernel(&k_wm, allocator);
    defer allocator.free(wm_spv);
    const wm_info = try emit_spirv.validateSpirv(wm_spv);
    try std.testing.expect(wm_info.has_coop_matrix_cap);
    try std.testing.expect(wm_info.has_coop_matrix_ext);
    try std.testing.expect(wm_info.has_coop_matrix_mul_add);
}

test "Wave K1 validator rejects invalid vec4 lane, LDS alignment, read-only atomics, and divergent collectives" {
    const allocator = std.testing.allocator;

    // 1. Invalid vec4_extract lane >= 4.
    {
        var b = ast.Builder.init(allocator, "bad_vec4_lane", 32);
        defer b.deinit();
        const p_in = try b.addParam("in_u", .ptr_const, .u32);
        const v4 = try b.loadGlobalVec4(p_in, try b.constU32(0), .cached);
        const bad = try b.declVar("bad", .u32, false, try b.vec4Extract(v4, 4));
        var k = try b.finish(&.{bad.stmt_id});
        defer k.deinit(allocator);
        try std.testing.expectError(error.InvalidVec4Lane, k.validate());
    }

    // 2. Non-pow2 LDS alignment.
    {
        var b = ast.Builder.init(allocator, "bad_lds_align", 32);
        defer b.deinit();
        _ = try b.addLdsAligned("s", .f32, 32, 12);
        var k = try b.finish(&.{});
        defer k.deinit(allocator);
        try std.testing.expectError(error.InvalidLdsAlignment, k.validate());
    }

    // 3. Atomic on read-only ptr_const param.
    {
        var b = ast.Builder.init(allocator, "bad_atomic_ro", 32);
        defer b.deinit();
        const p_ro = try b.addParam("ro", .ptr_const, .u32);
        const d = try b.declVar("old", .u32, false, try b.atomicGlobal(.add, p_ro, try b.constU32(0), try b.constU32(1)));
        var k = try b.finish(&.{d.stmt_id});
        defer k.deinit(allocator);
        try std.testing.expectError(error.StoreToReadOnlyParam, k.validate());
    }

    // 4. FWHT128 on LDS smaller than 128 elements.
    {
        var b = ast.Builder.init(allocator, "bad_fwht_sz", 32);
        defer b.deinit();
        const s = try b.addLds("s", .f32, 64);
        const fw = try b.fwht128(s, try b.constU32(0));
        var k = try b.finish(&.{fw});
        defer k.deinit(allocator);
        try std.testing.expectError(error.InvalidLdsCount, k.validate());
    }

    // 5. Divergent FWHT128 rejected.
    {
        var b = ast.Builder.init(allocator, "bad_fwht_div", 32);
        defer b.deinit();
        const s = try b.addLds("s", .f32, 128);
        const fw = try b.fwht128(s, try b.constU32(0));
        const ifs = try b.ifStmt(try b.bin(.eq, try b.laneId(), try b.constU32(0)), &.{fw}, &.{});
        var k = try b.finish(&.{ifs});
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentWaveCollective, k.validate());
    }

    // 6. Divergent WMMA rejected.
    {
        var b = ast.Builder.init(allocator, "bad_wmma_div", 32);
        defer b.deinit();
        const s_a = try b.addLds("s_a", .f16, 256);
        const s_b = try b.addLds("s_b", .f16, 256);
        const s_c = try b.addLds("s_c", .f32, 256);
        const s_d = try b.addLds("s_d", .f32, 256);
        const wm = try b.wmma16x16F16(s_a, try b.constU32(0), try b.constU32(16), s_b, try b.constU32(0), try b.constU32(16), s_c, try b.constU32(0), try b.constU32(16), s_d, try b.constU32(0), try b.constU32(16));
        const ifs = try b.ifStmt(try b.bin(.eq, try b.laneId(), try b.constU32(0)), &.{wm}, &.{});
        var k = try b.finish(&.{ifs});
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentWaveCollective, k.validate());
    }

    // 7. Multi-wave FWHT128 rejected (would race on the same 128 LDS entries).
    {
        var b = ast.Builder.init(allocator, "bad_fwht_multiwave", 64);
        defer b.deinit();
        const s = try b.addLds("s", .f32, 128);
        const fw = try b.fwht128(s, try b.constU32(0));
        var k = try b.finish(&.{fw});
        defer k.deinit(allocator);
        try std.testing.expectError(error.InvalidBlockThreads, k.validate());
    }

    // 8. Multi-wave WMMA rejected; lane-varying WMMA offset rejected; single-wave wave_id offset accepted.
    {
        var b = ast.Builder.init(allocator, "bad_wmma_multiwave", 64);
        defer b.deinit();
        const s_a = try b.addLds("s_a", .f16, 256);
        const s_b = try b.addLds("s_b", .f16, 256);
        const s_c = try b.addLds("s_c", .f32, 256);
        const s_d = try b.addLds("s_d", .f32, 256);
        const wm = try b.wmma16x16F16(s_a, try b.constU32(0), try b.constU32(16), s_b, try b.constU32(0), try b.constU32(16), s_c, try b.constU32(0), try b.constU32(16), s_d, try b.constU32(0), try b.constU32(16));
        var k = try b.finish(&.{wm});
        defer k.deinit(allocator);
        try std.testing.expectError(error.InvalidBlockThreads, k.validate());
    }
    {
        var b = ast.Builder.init(allocator, "bad_wmma_lane_off", 32);
        defer b.deinit();
        const s_a = try b.addLds("s_a", .f16, 256);
        const s_b = try b.addLds("s_b", .f16, 256);
        const s_c = try b.addLds("s_c", .f32, 256);
        const s_d = try b.addLds("s_d", .f32, 256);
        const wm = try b.wmma16x16F16(s_a, try b.laneId(), try b.constU32(16), s_b, try b.constU32(0), try b.constU32(16), s_c, try b.constU32(0), try b.constU32(16), s_d, try b.constU32(0), try b.constU32(16));
        var k = try b.finish(&.{wm});
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentWaveCollective, k.validate());
    }
    {
        var b = ast.Builder.init(allocator, "ok_wmma_wave_off", 32);
        defer b.deinit();
        const s_a = try b.addLds("s_a", .f16, 512);
        const s_b = try b.addLds("s_b", .f16, 256);
        const s_c = try b.addLds("s_c", .f32, 256);
        const s_d = try b.addLds("s_d", .f32, 256);
        const w_off = try b.bin(.mul, try b.waveId(), try b.constU32(256));
        const wm = try b.wmma16x16F16(s_a, w_off, try b.constU32(16), s_b, try b.constU32(0), try b.constU32(16), s_c, try b.constU32(0), try b.constU32(16), s_d, try b.constU32(0), try b.constU32(16));
        var k = try b.finish(&.{wm});
        defer k.deinit(allocator);
        try k.validate();
    }

    // 9. Lane-varying FWHT128 offset rejected.
    {
        var b = ast.Builder.init(allocator, "bad_fwht_lane_off", 32);
        defer b.deinit();
        const s = try b.addLds("s", .f32, 128);
        const fw = try b.fwht128(s, try b.laneId());
        var k = try b.finish(&.{fw});
        defer k.deinit(allocator);
        try std.testing.expectError(error.DivergentWaveCollective, k.validate());
    }

    // 10. Out-of-bounds param ID in load_global_vec4 fails cleanly before SPIR-V usage scan.
    {
        var b = ast.Builder.init(allocator, "bad_vec4_pid", 32);
        defer b.deinit();
        const p_out = try b.addParam("out", .ptr_mut, .u32);
        const bad_load = try b.addExpr(.{ .load_global_vec4 = .{ .param = 99, .index = try b.constU32(0), .cache_policy = .cached } });
        const dv = try b.declVar("v", .vec4_u32, false, bad_load);
        const st = try b.storeGlobalVec4(p_out, try b.constU32(0), try b.varRef(dv.var_id), .cached);
        var k = try b.finish(&.{ dv.stmt_id, st });
        defer k.deinit(allocator);
        try std.testing.expectError(error.ParamOutOfBounds, emit_spirv.emitKernel(&k, allocator));
    }

    // 11. Out-of-bounds constant FWHT128 window rejected.
    {
        var b = ast.Builder.init(allocator, "bad_fwht_oob", 32);
        defer b.deinit();
        const s = try b.addLds("s", .f32, 128);
        const fw = try b.fwht128(s, try b.constU32(4));
        var k = try b.finish(&.{fw});
        defer k.deinit(allocator);
        try std.testing.expectError(error.LdsOutOfBounds, k.validate());
    }

    // 12. Out-of-bounds WMMA constant tile offset/stride rejected.
    {
        var b = ast.Builder.init(allocator, "bad_wmma_oob", 32);
        defer b.deinit();
        const s_a = try b.addLds("s_a", .f16, 256);
        const s_b = try b.addLds("s_b", .f16, 256);
        const s_c = try b.addLds("s_c", .f32, 256);
        const s_d = try b.addLds("s_d", .f32, 256);
        const wm = try b.wmma16x16F16(s_a, try b.constU32(8), try b.constU32(16), s_b, try b.constU32(0), try b.constU32(16), s_c, try b.constU32(0), try b.constU32(16), s_d, try b.constU32(0), try b.constU32(16));
        var k = try b.finish(&.{wm});
        defer k.deinit(allocator);
        try std.testing.expectError(error.LdsOutOfBounds, k.validate());
    }
    {
        var b = ast.Builder.init(allocator, "bad_wmma_stride", 32);
        defer b.deinit();
        const s_a = try b.addLds("s_a", .f16, 256);
        const s_b = try b.addLds("s_b", .f16, 256);
        const s_c = try b.addLds("s_c", .f32, 256);
        const s_d = try b.addLds("s_d", .f32, 256);
        const wm = try b.wmma16x16F16(s_a, try b.constU32(0), try b.constU32(8), s_b, try b.constU32(0), try b.constU32(16), s_c, try b.constU32(0), try b.constU32(16), s_d, try b.constU32(0), try b.constU32(16));
        var k = try b.finish(&.{wm});
        defer k.deinit(allocator);
        try std.testing.expectError(error.LdsOutOfBounds, k.validate());
    }

    // 13. Out-of-bounds atomic param/LDS IDs fail cleanly before Metal preamble scan.
    {
        var b = ast.Builder.init(allocator, "bad_atomic_pid", 32);
        defer b.deinit();
        const bad_atom = try b.addExpr(.{ .atomic_global = .{
            .op = .add,
            .param = 99,
            .index = try b.constU32(0),
            .value = try b.constU32(1),
        } });
        const dv = try b.declVar("old", .u32, false, bad_atom);
        var k = try b.finish(&.{dv.stmt_id});
        defer k.deinit(allocator);
        try std.testing.expectError(error.ParamOutOfBounds, emit_metal.emitModule(&.{k}, allocator));
    }
    {
        var b = ast.Builder.init(allocator, "bad_atomic_lid", 32);
        defer b.deinit();
        const bad_atom = try b.addExpr(.{ .atomic_lds = .{
            .op = .add,
            .lds = 99,
            .index = try b.constU32(0),
            .value = try b.constU32(1),
        } });
        const dv = try b.declVar("old", .u32, false, bad_atom);
        var k = try b.finish(&.{dv.stmt_id});
        defer k.deinit(allocator);
        try std.testing.expectError(error.LdsOutOfBounds, emit_metal.emitModule(&.{k}, allocator));
    }

    // 14. Orphan (unreachable) out-of-bounds atomic_lds fails cleanly in SPIR-V & Metal emitters.
    {
        var b = ast.Builder.init(allocator, "bad_orphan_atomic_lid", 32);
        defer b.deinit();
        _ = try b.addExpr(.{ .atomic_lds = .{
            .op = .add,
            .lds = 99,
            .index = try b.constU32(0),
            .value = try b.constU32(1),
        } });
        var k = try b.finish(&.{});
        defer k.deinit(allocator);
        try std.testing.expectError(error.LdsOutOfBounds, emit_spirv.emitKernel(&k, allocator));
        try std.testing.expectError(error.LdsOutOfBounds, emit_metal.emitModule(&.{k}, allocator));
    }
}

test "SPIR-V emits VulkanMemoryModelDeviceScope when WMMA module uses device atomics" {
    const allocator = std.testing.allocator;
    var b = ast.Builder.init(allocator, "wmma_plus_atomic", 32);
    defer b.deinit();
    const p_out = try b.addParam("out", .ptr_mut, .u32);
    const s_a = try b.addLds("s_a", .f16, 256);
    const s_b = try b.addLds("s_b", .f16, 256);
    const s_c = try b.addLds("s_c", .f32, 256);
    const s_d = try b.addLds("s_d", .f32, 256);
    const wm = try b.wmma16x16F16(
        s_a,
        try b.constU32(0),
        try b.constU32(16),
        s_b,
        try b.constU32(0),
        try b.constU32(16),
        s_c,
        try b.constU32(0),
        try b.constU32(16),
        s_d,
        try b.constU32(0),
        try b.constU32(16),
    );
    const old = try b.declVar("old", .u32, false, try b.atomicGlobal(.add, p_out, try b.constU32(0), try b.constU32(1)));
    var k = try b.finish(&.{ wm, old.stmt_id });
    defer k.deinit(allocator);

    const spv = try emit_spirv.emitModule(&.{k}, allocator);
    defer allocator.free(spv);

    // Search for OpCapability (opcode 17, word count 2 -> 0x00020011) with operand 5346 (VulkanMemoryModelDeviceScope).
    var found_cap = false;
    var i: usize = 20;
    while (i + 8 <= spv.len) : (i += 4) {
        const w0 = std.mem.readInt(u32, spv[i..][0..4], .little);
        const w1 = std.mem.readInt(u32, spv[i + 4 ..][0..4], .little);
        if (w0 == 0x0002_0011 and w1 == 5346) {
            found_cap = true;
            break;
        }
    }
    try std.testing.expect(found_cap);
}

test "HIP WMMA fallback stages accumulators before writing out_lds" {
    const allocator = std.testing.allocator;
    var b = ast.Builder.init(allocator, "wmma_alias_safe", 32);
    defer b.deinit();
    const s_a = try b.addLds("s_a", .f16, 256);
    const s_b = try b.addLds("s_b", .f16, 256);
    const s_c = try b.addLds("s_c", .f32, 256);
    const wm = try b.wmma16x16F16(
        s_a,
        try b.constU32(0),
        try b.constU32(16),
        s_b,
        try b.constU32(0),
        try b.constU32(16),
        s_c,
        try b.constU32(0),
        try b.constU32(16),
        s_c,
        try b.constU32(0),
        try b.constU32(16),
    );
    var k = try b.finish(&.{wm});
    defer k.deinit(allocator);

    const hip = try emit_hip.emitStandaloneModule(&.{k}, allocator);
    defer allocator.free(hip);

    const idx_acc = std.mem.indexOf(u8, hip, "float acc[8];") orelse return error.TestUnexpectedResult;
    const idx_sync = std.mem.indexOf(u8, hip, "__syncthreads();") orelse return error.TestUnexpectedResult;
    const idx_store = std.mem.indexOf(u8, hip, "out_lds[out_off + m * out_stride + n] = acc[e];") orelse return error.TestUnexpectedResult;
    try std.testing.expect(idx_acc < idx_sync);
    try std.testing.expect(idx_sync < idx_store);
}

test "Wave K3a Tier 1 ops validate and lower deterministically to HIP, standalone HIP, Metal 4, and SPIR-V" {
    const allocator = std.testing.allocator;
    var kernels = try tier1_ops.buildAllTier1Ops(allocator);
    defer for (&kernels) |*k| k.deinit(allocator);

    for (&kernels) |*k| {
        try k.validate();
        const spv_a = try emit_spirv.emitKernel(k, allocator);
        defer allocator.free(spv_a);
        const spv_b = try emit_spirv.emitKernel(k, allocator);
        defer allocator.free(spv_b);
        try std.testing.expectEqualSlices(u8, spv_a, spv_b);
        try std.testing.expect(spv_a.len >= 20);
        try std.testing.expectEqual(@as(u32, 0x0723_0203), std.mem.readInt(u32, spv_a[0..4], .little));
    }

    const hip = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(hip);
    const hip_repeat = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(hip_repeat);
    try std.testing.expectEqualStrings(hip, hip_repeat);

    const hip_sa = try emit_hip.emitStandaloneModule(&kernels, allocator);
    defer allocator.free(hip_sa);
    const hip_sa_repeat = try emit_hip.emitStandaloneModule(&kernels, allocator);
    defer allocator.free(hip_sa_repeat);
    try std.testing.expectEqualStrings(hip_sa, hip_sa_repeat);

    const msl = try emit_metal.emitModule(&kernels, allocator);
    defer allocator.free(msl);
    const msl_repeat = try emit_metal.emitModule(&kernels, allocator);
    defer allocator.free(msl_repeat);
    try std.testing.expectEqualStrings(msl, msl_repeat);

    const forbidden = [_][]const u8{
        "#ifdef",
        "#ifndef",
        "#if defined(",
        "__gfx",
        "HIX2_RDNA",
        "flat_load_",
        "flat_store_",
        "v_movrel",
    };
    if (containsAny(hip, &forbidden)) |bad| {
        std.debug.print("Forbidden token in emitted Tier 1 HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }
    if (containsAny(hip_sa, &forbidden)) |bad| {
        std.debug.print("Forbidden token in emitted Tier 1 standalone HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }
    try std.testing.expect(std.mem.indexOf(u8, hip_sa, "#include \"hix2_kir_") == null);

    const expected_hip = [_][]const u8{
        "void copy_bytes_u32(",
        "void grammar_mask_f32(",
        "void grammar_mask_f16(",
        "void fwht128_sign_f16(",
        "void moe_router_topk_softmax(",
        "void moe_combine_f16(",
        "void hi2_v7_dot4_gemv_f16(",
        "hix2_kir_ir::kir_ir_fwht_128(",
        "hix2_kir::kir_dot4_i8(",
        "hix2_kir::shfl_xor_u32<",
        "hix2_kir::wave_max_f32(",
        "hix2_kir::wave_sum_f32(",
        "2654435761u",
        "4286578688u", // 0xFF800000u
        "0.088388",
    };
    for (expected_hip) |tok| {
        if (std.mem.indexOf(u8, hip, tok) == null) {
            std.debug.print("Missing token in Tier 1 HIP: {s}\n", .{tok});
            return error.TestUnexpectedResult;
        }
    }

    const expected_msl = [_][]const u8{
        "kernel void copy_bytes_u32(",
        "kernel void grammar_mask_f32(",
        "kernel void grammar_mask_f16(",
        "kernel void fwht128_sign_f16(",
        "kernel void moe_router_topk_softmax(",
        "kernel void moe_combine_f16(",
        "kernel void hi2_v7_dot4_gemv_f16(",
        "kir_fwht_128(",
        "kir_dot4_i8(",
        "simd_shuffle_xor(",
        "simd_max(",
        "simd_sum(",
    };
    for (expected_msl) |tok| {
        if (std.mem.indexOf(u8, msl, tok) == null) {
            std.debug.print("Missing token in Tier 1 Metal: {s}\n", .{tok});
            return error.TestUnexpectedResult;
        }
    }
}

test "Wave K3b Tier 1 ops validate and lower deterministically to HIP, standalone HIP, Metal 4, and SPIR-V" {
    const allocator = std.testing.allocator;
    var kernels = try tier1_ops.buildAllTier1K3bOps(allocator);
    defer for (&kernels) |*k| k.deinit(allocator);

    for (&kernels) |*k| {
        try k.validate();
        const spv_a = try emit_spirv.emitKernel(k, allocator);
        defer allocator.free(spv_a);
        const spv_b = try emit_spirv.emitKernel(k, allocator);
        defer allocator.free(spv_b);
        try std.testing.expectEqualSlices(u8, spv_a, spv_b);
        try std.testing.expect(spv_a.len >= 20);
        try std.testing.expectEqual(@as(u32, 0x0723_0203), std.mem.readInt(u32, spv_a[0..4], .little));
    }

    const hip = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(hip);
    const hip_repeat = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(hip_repeat);
    try std.testing.expectEqualStrings(hip, hip_repeat);

    const hip_sa = try emit_hip.emitStandaloneModule(&kernels, allocator);
    defer allocator.free(hip_sa);
    const hip_sa_repeat = try emit_hip.emitStandaloneModule(&kernels, allocator);
    defer allocator.free(hip_sa_repeat);
    try std.testing.expectEqualStrings(hip_sa, hip_sa_repeat);

    const msl = try emit_metal.emitModule(&kernels, allocator);
    defer allocator.free(msl);
    const msl_repeat = try emit_metal.emitModule(&kernels, allocator);
    defer allocator.free(msl_repeat);
    try std.testing.expectEqualStrings(msl, msl_repeat);

    const forbidden = [_][]const u8{
        "#ifdef",
        "#ifndef",
        "#if defined(",
        "__gfx",
        "HIX2_RDNA",
        "flat_load_",
        "flat_store_",
        "v_movrel",
    };
    if (containsAny(hip, &forbidden)) |bad| {
        std.debug.print("Forbidden token in emitted Wave K3b HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }
    if (containsAny(hip_sa, &forbidden)) |bad| {
        std.debug.print("Forbidden token in emitted Wave K3b standalone HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }
    try std.testing.expect(std.mem.indexOf(u8, hip_sa, "#include \"hix2_kir_") == null);

    const expected_hip = [_][]const u8{
        "void rms_norm_residual_add_f16(",
        "void preprocess_absmax_i8_quant_row_f16(",
        "void moe_sort_histogram_u32(",
        "void moe_sort_prefix_sum_u32(",
        "void moe_sort_scatter_u32(",
        "void fitq2_dot4_gemv_f16(",
        "void kv_o1_write_f16(",
        "void attn_scale_softmax_row_f16(",
        "hix2_kir::kir_dot4_i8(",
        "hix2_kir::wave_max_f32(",
        "hix2_kir::wave_sum_f32(",
        "atomicAdd(",
        "2155905152u", // 0x80808080u
    };
    for (expected_hip) |tok| {
        if (std.mem.indexOf(u8, hip, tok) == null) {
            std.debug.print("Missing token in Wave K3b HIP: {s}\n", .{tok});
            return error.TestUnexpectedResult;
        }
    }

    const expected_msl = [_][]const u8{
        "kernel void rms_norm_residual_add_f16(",
        "kernel void preprocess_absmax_i8_quant_row_f16(",
        "kernel void moe_sort_histogram_u32(",
        "kernel void moe_sort_prefix_sum_u32(",
        "kernel void moe_sort_scatter_u32(",
        "kernel void fitq2_dot4_gemv_f16(",
        "kernel void kv_o1_write_f16(",
        "kernel void attn_scale_softmax_row_f16(",
        "kir_dot4_i8(",
        "simd_max(",
        "simd_sum(",
        "atomic_fetch_add_explicit(",
        "2155905152u", // 0x80808080u
    };
    for (expected_msl) |tok| {
        if (std.mem.indexOf(u8, msl, tok) == null) {
            std.debug.print("Missing token in Wave K3b Metal: {s}\n", .{tok});
            return error.TestUnexpectedResult;
        }
    }

    // Also validate combined module emission in SPIR-V 1.6.
    const spv_mod = try emit_spirv.emitModule(&kernels, allocator);
    defer allocator.free(spv_mod);
    try std.testing.expect(spv_mod.len >= 20);
    try std.testing.expectEqual(@as(u32, 0x0723_0203), std.mem.readInt(u32, spv_mod[0..4], .little));
}

test "Wave K3c Tier 1 ops validate and lower deterministically to HIP, standalone HIP, Metal 4, and SPIR-V" {
    const allocator = std.testing.allocator;
    var kernels = try tier1_ops.buildAllTier1K3cOps(allocator);
    defer for (&kernels) |*k| k.deinit(allocator);

    for (&kernels) |*k| {
        try k.validate();
        const spv_a = try emit_spirv.emitKernel(k, allocator);
        defer allocator.free(spv_a);
        const spv_b = try emit_spirv.emitKernel(k, allocator);
        defer allocator.free(spv_b);
        try std.testing.expectEqualSlices(u8, spv_a, spv_b);
        try std.testing.expect(spv_a.len >= 20);
        try std.testing.expectEqual(@as(u32, 0x0723_0203), std.mem.readInt(u32, spv_a[0..4], .little));
    }

    const hip = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(hip);
    const hip_repeat = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(hip_repeat);
    try std.testing.expectEqualStrings(hip, hip_repeat);

    const hip_sa = try emit_hip.emitStandaloneModule(&kernels, allocator);
    defer allocator.free(hip_sa);
    const hip_sa_repeat = try emit_hip.emitStandaloneModule(&kernels, allocator);
    defer allocator.free(hip_sa_repeat);
    try std.testing.expectEqualStrings(hip_sa, hip_sa_repeat);

    const msl = try emit_metal.emitModule(&kernels, allocator);
    defer allocator.free(msl);
    const msl_repeat = try emit_metal.emitModule(&kernels, allocator);
    defer allocator.free(msl_repeat);
    try std.testing.expectEqualStrings(msl, msl_repeat);

    const forbidden = [_][]const u8{
        "#ifdef",
        "#ifndef",
        "#if defined(",
        "__gfx",
        "HIX2_RDNA",
        "flat_load_",
        "flat_store_",
        "v_movrel",
    };
    if (containsAny(hip, &forbidden)) |bad| {
        std.debug.print("Forbidden token in emitted Wave K3c HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }
    if (containsAny(hip_sa, &forbidden)) |bad| {
        std.debug.print("Forbidden token in emitted Wave K3c standalone HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }
    try std.testing.expect(std.mem.indexOf(u8, hip_sa, "#include \"hix2_kir_") == null);

    const expected_hip = [_][]const u8{
        "void dense_gemm_wmma_16x16_f16(",
        "void dense_gemm_dot4_i8_f16(",
        "void hi2_v7_dot4_gemm_f16(",
        "void fitq2_dot4_gemm_f16(",
        "void kv_o1_decode_attn_row_f16(",
        "void gelu_mul_f16(",
        "void add_bias_f16(",
        "hix2_kir::kir_dot4_i8(",
        "kir_ir_wmma_16x16_f16(",
        "tanhf(",
        "2155905152u", // 0x80808080u
    };
    for (expected_hip) |tok| {
        if (std.mem.indexOf(u8, hip, tok) == null) {
            std.debug.print("Missing token in Wave K3c HIP: {s}\n", .{tok});
            return error.TestUnexpectedResult;
        }
    }

    const expected_msl = [_][]const u8{
        "kernel void dense_gemm_wmma_16x16_f16(",
        "kernel void dense_gemm_dot4_i8_f16(",
        "kernel void hi2_v7_dot4_gemm_f16(",
        "kernel void fitq2_dot4_gemm_f16(",
        "kernel void kv_o1_decode_attn_row_f16(",
        "kernel void gelu_mul_f16(",
        "kernel void add_bias_f16(",
        "kir_dot4_i8(",
        "kir_wmma_16x16_f16(",
        "tanh(",
        "2155905152u", // 0x80808080u
    };
    for (expected_msl) |tok| {
        if (std.mem.indexOf(u8, msl, tok) == null) {
            std.debug.print("Missing token in Wave K3c Metal: {s}\n", .{tok});
            return error.TestUnexpectedResult;
        }
    }

    const spv_mod = try emit_spirv.emitModule(&kernels, allocator);
    defer allocator.free(spv_mod);
    try std.testing.expect(spv_mod.len >= 20);
    try std.testing.expectEqual(@as(u32, 0x0723_0203), std.mem.readInt(u32, spv_mod[0..4], .little));
}

test "Wave K4a Qwen4 Tier 1 model blocks validate and lower deterministically to HIP, standalone HIP, Metal 4, and SPIR-V" {
    const allocator = std.testing.allocator;
    var kernels = try model_blocks.buildAllQwen4Tier1Blocks(allocator);
    defer for (&kernels) |*k| k.deinit(allocator);

    for (&kernels) |*k| {
        try k.validate();
        const spv_a = try emit_spirv.emitKernel(k, allocator);
        defer allocator.free(spv_a);
        const spv_b = try emit_spirv.emitKernel(k, allocator);
        defer allocator.free(spv_b);
        try std.testing.expectEqualSlices(u8, spv_a, spv_b);
        try std.testing.expect(spv_a.len >= 20);
        try std.testing.expectEqual(@as(u32, 0x0723_0203), std.mem.readInt(u32, spv_a[0..4], .little));
    }

    const hip = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(hip);
    const hip_repeat = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(hip_repeat);
    try std.testing.expectEqualStrings(hip, hip_repeat);

    const hip_sa = try emit_hip.emitStandaloneModule(&kernels, allocator);
    defer allocator.free(hip_sa);
    const hip_sa_repeat = try emit_hip.emitStandaloneModule(&kernels, allocator);
    defer allocator.free(hip_sa_repeat);
    try std.testing.expectEqualStrings(hip_sa, hip_sa_repeat);

    const msl = try emit_metal.emitModule(&kernels, allocator);
    defer allocator.free(msl);
    const msl_repeat = try emit_metal.emitModule(&kernels, allocator);
    defer allocator.free(msl_repeat);
    try std.testing.expectEqualStrings(msl, msl_repeat);

    const forbidden = [_][]const u8{
        "#ifdef",
        "#ifndef",
        "#if defined(",
        "__gfx",
        "HIX2_RDNA",
        "flat_load_",
        "flat_store_",
        "v_movrel",
    };
    if (containsAny(hip, &forbidden)) |bad| {
        std.debug.print("Forbidden token in emitted Wave K4a HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }
    if (containsAny(hip_sa, &forbidden)) |bad| {
        std.debug.print("Forbidden token in emitted Wave K4a standalone HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }
    try std.testing.expect(std.mem.indexOf(u8, hip_sa, "#include \"hix2_kir_") == null);

    const expected_hip = [_][]const u8{
        "void qwen4_hc_combine_f16(",
        "void qwen4_hc_norm_mix_f16(",
        "void qwen4_gdn_conv1d_silu_f16(",
        "void qwen4_gdn_delta_rule_step_f16(",
        "void qwen4_qsa_qk_norm_rope_f16(",
        "void qwen4_ple_lookup_gate_f16(",
        "hix2_kir::sigmoid_f32(",
        "hix2_kir::silu_f32(",
        "hix2_kir::wave_sum_f32(",
    };
    for (expected_hip) |tok| {
        if (std.mem.indexOf(u8, hip, tok) == null) {
            std.debug.print("Missing token in Wave K4a HIP: {s}\n", .{tok});
            return error.TestUnexpectedResult;
        }
    }

    const expected_msl = [_][]const u8{
        "kernel void qwen4_hc_combine_f16(",
        "kernel void qwen4_hc_norm_mix_f16(",
        "kernel void qwen4_gdn_conv1d_silu_f16(",
        "kernel void qwen4_gdn_delta_rule_step_f16(",
        "kernel void qwen4_qsa_qk_norm_rope_f16(",
        "kernel void qwen4_ple_lookup_gate_f16(",
        "kir_sigmoid_f32(",
        "kir_silu_f32(",
        "simd_sum(",
    };
    for (expected_msl) |tok| {
        if (std.mem.indexOf(u8, msl, tok) == null) {
            std.debug.print("Missing token in Wave K4a Metal: {s}\n", .{tok});
            return error.TestUnexpectedResult;
        }
    }

    const spv_mod = try emit_spirv.emitModule(&kernels, allocator);
    defer allocator.free(spv_mod);
    try std.testing.expect(spv_mod.len >= 20);
    try std.testing.expectEqual(@as(u32, 0x0723_0203), std.mem.readInt(u32, spv_mod[0..4], .little));
}

test "Wave K4b DeepSeek-V4.1 and Mistral-5 Tier 1 model blocks validate and lower deterministically" {
    const allocator = std.testing.allocator;
    var kernels = try model_blocks.buildAllDsv41Mistral5Tier1Blocks(allocator);
    defer for (&kernels) |*k| k.deinit(allocator);

    for (&kernels) |*k| {
        try k.validate();
        const spv_a = try emit_spirv.emitKernel(k, allocator);
        defer allocator.free(spv_a);
        const spv_b = try emit_spirv.emitKernel(k, allocator);
        defer allocator.free(spv_b);
        try std.testing.expectEqualSlices(u8, spv_a, spv_b);
        try std.testing.expect(spv_a.len >= 20);
        try std.testing.expectEqual(@as(u32, 0x0723_0203), std.mem.readInt(u32, spv_a[0..4], .little));
    }

    const hip = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(hip);
    const hip_repeat = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(hip_repeat);
    try std.testing.expectEqualStrings(hip, hip_repeat);

    const hip_sa = try emit_hip.emitStandaloneModule(&kernels, allocator);
    defer allocator.free(hip_sa);
    const hip_sa_repeat = try emit_hip.emitStandaloneModule(&kernels, allocator);
    defer allocator.free(hip_sa_repeat);
    try std.testing.expectEqualStrings(hip_sa, hip_sa_repeat);

    const msl = try emit_metal.emitModule(&kernels, allocator);
    defer allocator.free(msl);
    const msl_repeat = try emit_metal.emitModule(&kernels, allocator);
    defer allocator.free(msl_repeat);
    try std.testing.expectEqualStrings(msl, msl_repeat);

    const forbidden = [_][]const u8{
        "#ifdef",
        "#ifndef",
        "#if defined(",
        "__gfx",
        "HIX2_RDNA",
        "flat_load_",
        "flat_store_",
        "v_movrel",
    };
    if (containsAny(hip, &forbidden)) |bad| {
        std.debug.print("Forbidden token in emitted Wave K4b HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }
    if (containsAny(hip_sa, &forbidden)) |bad| {
        std.debug.print("Forbidden token in emitted Wave K4b standalone HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }
    try std.testing.expect(std.mem.indexOf(u8, hip_sa, "#include \"hix2_kir_") == null);

    const expected_hip = [_][]const u8{
        "void dsv41_mhc_pre_mix_f16(",
        "void dsv41_mla_rope_absorb_f16(",
        "void dsv41_engram_gate_add_f16(",
        "void mistral5_dsa_index_score_f16(",
        "void mistral5_gdp_rmsnorm_gated_f16(",
        "void mistral5_clamped_relu2_f16(",
        "hix2_kir::sigmoid_f32(",
        "hix2_kir::silu_f32(",
        "hix2_kir::wave_sum_f32(",
        "tanhf(",
    };
    for (expected_hip) |tok| {
        if (std.mem.indexOf(u8, hip, tok) == null) {
            std.debug.print("Missing token in Wave K4b HIP: {s}\n", .{tok});
            return error.TestUnexpectedResult;
        }
    }

    const expected_msl = [_][]const u8{
        "kernel void dsv41_mhc_pre_mix_f16(",
        "kernel void dsv41_mla_rope_absorb_f16(",
        "kernel void dsv41_engram_gate_add_f16(",
        "kernel void mistral5_dsa_index_score_f16(",
        "kernel void mistral5_gdp_rmsnorm_gated_f16(",
        "kernel void mistral5_clamped_relu2_f16(",
        "kir_sigmoid_f32(",
        "kir_silu_f32(",
        "simd_sum(",
        "tanh(",
    };
    for (expected_msl) |tok| {
        if (std.mem.indexOf(u8, msl, tok) == null) {
            std.debug.print("Missing token in Wave K4b Metal: {s}\n", .{tok});
            return error.TestUnexpectedResult;
        }
    }

    const spv_mod = try emit_spirv.emitModule(&kernels, allocator);
    defer allocator.free(spv_mod);
    try std.testing.expect(spv_mod.len >= 20);
    try std.testing.expectEqual(@as(u32, 0x0723_0203), std.mem.readInt(u32, spv_mod[0..4], .little));
}

test "Wave K4c remaining Tier 1 blocks and full 43-kernel Vulkan bundle validate deterministically" {
    const allocator = std.testing.allocator;

    var rem = try model_blocks.buildAllRemainingTier1Blocks(allocator);
    defer for (&rem) |*k| k.deinit(allocator);
    for (&rem) |*k| try k.validate();

    const hip = try emit_hip.emitModule(&rem, allocator);
    defer allocator.free(hip);
    const hip_sa = try emit_hip.emitStandaloneModule(&rem, allocator);
    defer allocator.free(hip_sa);
    const msl = try emit_metal.emitModule(&rem, allocator);
    defer allocator.free(msl);

    const forbidden = [_][]const u8{
        "#ifdef",
        "#ifndef",
        "#if defined(",
        "__gfx",
        "HIX2_RDNA",
        "flat_load_",
        "flat_store_",
        "v_movrel",
    };
    if (containsAny(hip, &forbidden)) |bad| {
        std.debug.print("Forbidden token in emitted Wave K4c HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }
    if (containsAny(hip_sa, &forbidden)) |bad| {
        std.debug.print("Forbidden token in emitted Wave K4c standalone HIP: {s}\n", .{bad});
        return error.TestUnexpectedResult;
    }
    try std.testing.expect(std.mem.indexOf(u8, hip_sa, "#include \"hix2_kir_") == null);

    const expected_names = [_][]const u8{
        "lfm3_gated_conv_step_f16",
        "glimmer_swa_qk_norm_f16",
        "inkling2_norm_rope_f16",
        "hy41_mla_scale_norm_f16",
    };
    for (expected_names) |name| {
        try std.testing.expect(std.mem.indexOf(u8, hip, name) != null);
        try std.testing.expect(std.mem.indexOf(u8, msl, name) != null);
    }

    // Full 43-kernel registry, unique names, manifest JSON, and combined SPIR-V 1.6 bundle.
    var all = try vulkan_bundle.buildAllTier1Kernels(allocator);
    defer vulkan_bundle.deinitAllTier1Kernels(&all, allocator);
    const manifest = vulkan_bundle.buildManifest(&all);
    try std.testing.expectEqual(vulkan_bundle.total_tier1_kernels, manifest.len);
    for (manifest, 0..) |e, i| {
        try std.testing.expect(e.block_threads % ast.wave_size == 0);
        try std.testing.expectEqual(e.num_params, e.num_bda_ptr_params + e.num_scalar_params);
        try std.testing.expect(e.push_const_bytes >= e.num_bda_ptr_params * 8 + e.num_scalar_params * 2);
        try std.testing.expect(e.push_const_range_bytes == std.mem.alignForward(u32, e.push_const_bytes, 4));
        for (manifest[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, e.name, other.name));
        }
    }
    // Verify exact `emit_spirv.zig` BDA PushConstant alignment rules:
    //   ptr@0 (+8) -> f16@8 (+2) -> align8 ptr@16 (+8) -> f32@24 (+4) => 28B.
    {
        var pb = ast.Builder.init(allocator, "pc_layout_probe", 32);
        defer pb.deinit();
        _ = try pb.addParam("p0", .ptr_const, .f16);
        _ = try pb.addParam("s_h", .scalar, .f16);
        _ = try pb.addParam("p1", .ptr_mut, .f16);
        _ = try pb.addParam("s_f", .scalar, .f32);
        var pk = try pb.finish(&.{});
        defer pk.deinit(allocator);
        try std.testing.expectEqual(@as(u32, 2), vulkan_bundle.kernelBdaPtrCount(&pk));
        try std.testing.expectEqual(@as(u32, 28), vulkan_bundle.kernelPushConstBytes(&pk));
    }
    // Verify `rms_norm_f16`: (ptr x, ptr w, ptr out, u32 hidden, f32 eps) => 3*8 + 2*4 = 32B.
    const rms_entry = vulkan_bundle.findManifestEntry(&manifest, "rms_norm_f16") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 3), rms_entry.num_bda_ptr_params);
    try std.testing.expectEqual(@as(u32, 2), rms_entry.num_scalar_params);
    try std.testing.expectEqual(@as(u32, 32), rms_entry.push_const_bytes);
    try std.testing.expect(vulkan_bundle.findManifestEntry(&manifest, "fitq2_dot4_gemm_f16") != null);
    try std.testing.expect(vulkan_bundle.findManifestEntry(&manifest, "hy41_mla_scale_norm_f16") != null);
    try std.testing.expect(vulkan_bundle.findManifestEntry(&manifest, "nonexistent_kernel") == null);

    const json_a = try vulkan_bundle.emitManifestJson(&manifest, allocator);
    defer allocator.free(json_a);
    const json_b = try vulkan_bundle.emitManifestJson(&manifest, allocator);
    defer allocator.free(json_b);
    try std.testing.expectEqualStrings(json_a, json_b);
    try std.testing.expect(std.mem.indexOf(u8, json_a, "\"kernel_count\":43") != null);
    try std.testing.expect(std.mem.indexOf(u8, json_a, "\"bda_pointer_params\":") != null);
    try std.testing.expect(std.mem.indexOf(u8, json_a, "\"buffer_bindings\"") == null);

    const spv_bundle_a = try vulkan_bundle.emitCombinedSpirvBundle(allocator);
    defer allocator.free(spv_bundle_a);
    const spv_bundle_b = try vulkan_bundle.emitCombinedSpirvBundle(allocator);
    defer allocator.free(spv_bundle_b);
    try std.testing.expectEqualSlices(u8, spv_bundle_a, spv_bundle_b);
    try std.testing.expect(spv_bundle_a.len >= 20);
    try std.testing.expectEqual(@as(u32, 0x0723_0203), std.mem.readInt(u32, spv_bundle_a[0..4], .little));
}
