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
const ops = @import("ops.zig");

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

test "emission works cleanly as CLI-free library (optional dump via KIR_IR_DUMP_DIR)" {
    const allocator = std.testing.allocator;
    const dump_dir = std.c.getenv("KIR_IR_DUMP_DIR") orelse return;
    const dir_path = std.mem.span(dump_dir);

    var kernels = try ops.buildAllSharedOps(allocator);
    defer for (&kernels) |*k| k.deinit(allocator);

    const hip = try emit_hip.emitModule(&kernels, allocator);
    defer allocator.free(hip);
    const msl = try emit_metal.emitModule(&kernels, allocator);
    defer allocator.free(msl);

    var io = std.Io.Threaded.init(allocator, .{});
    defer io.deinit();
    const dir = try std.Io.Dir.openDirAbsolute(io.io(), dir_path, .{});
    defer dir.close(io.io());

    try dir.writeFile(io.io(), .{ .sub_path = "shared_ops.hip.h", .data = hip });
    try dir.writeFile(io.io(), .{ .sub_path = "shared_ops.metal", .data = msl });
}
