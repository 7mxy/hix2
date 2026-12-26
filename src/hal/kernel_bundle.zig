//! Zero-overhead comptime kernel bundle binder for `hal.DeviceHAL`.
//!
//! Replaces repetitive `device.getKernel(mod, "symbol")` blocks with typed
//! struct-driven bindings validated at compile time:
//!   - target type must be a non-tuple struct
//!   - symbol map must be a non-tuple struct whose fields all exist on target
//!   - field types must match exactly (`hal.KernelDesc` for required, `?hal.KernelDesc` for optional)
//!   - symbol names must be non-empty, whitespace/NUL-free sentinel strings with no duplicates
//!   - `loadRequired` / `loadOptional` enforce exhaustive coverage of the target struct
//!
//! All loops are `inline for`, so optimized code lowers directly to the same
//! sequence of `device.getKernel` calls with zero runtime tables or allocations.

const std = @import("std");
const hal = @import("hal.zig");

/// Policy controlling how `error.KernelNotFound` is handled by optional loaders.
pub const OptionalPolicy = enum {
    /// Treat `error.KernelNotFound` as `null` on every backend; propagate all other errors.
    allow_missing,
    /// Treat `error.KernelNotFound` as `null` only on Metal or headless/mock HALs
    /// (`gpuInfo == null`); fail loudly on ROCm/HIP GPUs.
    require_on_rocm,
};

const BindMode = enum {
    required,
    optional,
};

fn validateSymbolName(comptime sym: anytype, comptime field_name: []const u8) [:0]const u8 {
    const z: [:0]const u8 = sym;
    if (z.len == 0) {
        @compileError("kernel_bundle: empty symbol name for field '" ++ field_name ++ "'");
    }
    for (z) |ch| {
        if (ch == 0 or ch == ' ' or ch == '\t' or ch == '\n' or ch == '\r') {
            @compileError("kernel_bundle: invalid character in symbol '" ++ z ++ "' for field '" ++ field_name ++ "'");
        }
    }
    return z;
}

fn validateMapping(
    comptime T: type,
    comptime Symbols: type,
    comptime symbols: Symbols,
    comptime mode: BindMode,
    comptime exhaustive: bool,
) void {
    const t_info = @typeInfo(T);
    if (t_info != .@"struct" or t_info.@"struct".is_tuple) {
        @compileError("kernel_bundle: target type must be a non-tuple struct");
    }
    const s_info = @typeInfo(Symbols);
    if (s_info != .@"struct" or s_info.@"struct".is_tuple) {
        @compileError("kernel_bundle: symbol map must be a non-tuple struct");
    }

    const expected_type = switch (mode) {
        .required => hal.KernelDesc,
        .optional => ?hal.KernelDesc,
    };
    const sym_names = s_info.@"struct".field_names;
    if (sym_names.len == 0) {
        @compileError("kernel_bundle: symbol map must declare at least one kernel");
    }
    @setEvalBranchQuota(sym_names.len * sym_names.len * 64 + 4096);

    // Validate every mapped field exists on T, has the exact expected type, and has a valid unique symbol.
    inline for (sym_names, 0..) |fname, i| {
        if (!@hasField(T, fname)) {
            @compileError("kernel_bundle: target struct has no field '" ++ fname ++ "'");
        }
        const ActualFieldType = @FieldType(T, fname);
        if (ActualFieldType != expected_type) {
            @compileError("kernel_bundle: field '" ++ fname ++ "' must have type " ++ @typeName(expected_type) ++ ", got " ++ @typeName(ActualFieldType));
        }
        const sym_a = validateSymbolName(@field(symbols, fname), fname);
        inline for (sym_names[i + 1 ..]) |other_name| {
            const sym_b: [:0]const u8 = @field(symbols, other_name);
            if (std.mem.eql(u8, sym_a, sym_b)) {
                @compileError("kernel_bundle: duplicate symbol '" ++ sym_a ++ "' mapped to fields '" ++ fname ++ "' and '" ++ other_name ++ "'");
            }
        }
    }

    if (exhaustive) {
        inline for (t_info.@"struct".field_names) |tname| {
            if (!@hasField(Symbols, tname)) {
                @compileError("kernel_bundle: missing symbol mapping for field '" ++ tname ++ "'");
            }
        }
    }
}

inline fn allowsMissing(device: hal.DeviceHAL, policy: OptionalPolicy) bool {
    return switch (policy) {
        .allow_missing => true,
        .require_on_rocm => device.vtable.gpuInfo == null or device.gfxTarget(0) == hal.METAL_GFX_TARGET,
    };
}

inline fn fetchOptional(
    device: hal.DeviceHAL,
    mod: hal.ModuleHandle,
    comptime symbol: [:0]const u8,
    policy: OptionalPolicy,
) hal.Error!?hal.KernelDesc {
    return device.getKernel(mod, symbol) catch |err| {
        if (err == error.KernelNotFound and allowsMissing(device, policy)) return null;
        return err;
    };
}

fn TargetType(comptime OutPtr: type) type {
    const info = @typeInfo(OutPtr);
    if (info != .pointer or info.pointer.size != .one or info.pointer.attrs.@"const") {
        @compileError("kernel_bundle: out parameter must be a mutable single-item pointer");
    }
    return info.pointer.child;
}

/// Bind every `hal.KernelDesc` field of `T` from `mod`, returning the populated struct.
pub inline fn loadRequired(
    comptime T: type,
    device: hal.DeviceHAL,
    mod: hal.ModuleHandle,
    comptime symbols: anytype,
) hal.Error!T {
    comptime validateMapping(T, @TypeOf(symbols), symbols, .required, true);
    var out: T = undefined;
    inline for (@typeInfo(@TypeOf(symbols)).@"struct".field_names) |fname| {
        const sym: [:0]const u8 = @field(symbols, fname);
        @field(out, fname) = try device.getKernel(mod, sym);
    }
    return out;
}

/// Bind a subset of `hal.KernelDesc` fields on `out.*` from `mod`, leaving all other fields untouched.
pub inline fn loadRequiredInto(
    out: anytype,
    device: hal.DeviceHAL,
    mod: hal.ModuleHandle,
    comptime symbols: anytype,
) hal.Error!void {
    const T = TargetType(@TypeOf(out));
    comptime validateMapping(T, @TypeOf(symbols), symbols, .required, false);
    inline for (@typeInfo(@TypeOf(symbols)).@"struct".field_names) |fname| {
        const sym: [:0]const u8 = @field(symbols, fname);
        @field(out.*, fname) = try device.getKernel(mod, sym);
    }
}

/// Bind every `?hal.KernelDesc` field of `T` from `mod` (setting all fields to `null` if `mod == null`).
pub inline fn loadOptional(
    comptime T: type,
    device: hal.DeviceHAL,
    mod: ?hal.ModuleHandle,
    comptime symbols: anytype,
    policy: OptionalPolicy,
) hal.Error!T {
    comptime validateMapping(T, @TypeOf(symbols), symbols, .optional, true);
    var out: T = undefined;
    if (mod) |m| {
        inline for (@typeInfo(@TypeOf(symbols)).@"struct".field_names) |fname| {
            const sym: [:0]const u8 = @field(symbols, fname);
            @field(out, fname) = try fetchOptional(device, m, sym, policy);
        }
    } else {
        inline for (@typeInfo(@TypeOf(symbols)).@"struct".field_names) |fname| {
            @field(out, fname) = null;
        }
    }
    return out;
}

/// Bind a subset of `?hal.KernelDesc` fields on `out.*` from `mod` (clearing them to `null` if `mod == null`).
pub inline fn loadOptionalInto(
    out: anytype,
    device: hal.DeviceHAL,
    mod: ?hal.ModuleHandle,
    comptime symbols: anytype,
    policy: OptionalPolicy,
) hal.Error!void {
    const T = TargetType(@TypeOf(out));
    comptime validateMapping(T, @TypeOf(symbols), symbols, .optional, false);
    if (mod) |m| {
        inline for (@typeInfo(@TypeOf(symbols)).@"struct".field_names) |fname| {
            const sym: [:0]const u8 = @field(symbols, fname);
            @field(out.*, fname) = try fetchOptional(device, m, sym, policy);
        }
    } else {
        inline for (@typeInfo(@TypeOf(symbols)).@"struct".field_names) |fname| {
            @field(out.*, fname) = null;
        }
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

const MockHal = struct {
    gfx_target: u32 = 103000,
    present: []const []const u8 = &.{},
    fail_sym: ?[]const u8 = null,
    fail_err: hal.Error = error.HipError,
    calls: usize = 0,
    last_sym: []const u8 = "",

    fn makeDesc(mod_idx: usize, sym_ptr: u64) hal.KernelDesc {
        return .{
            .module_idx = mod_idx,
            .symbol_ptr = sym_ptr,
            .kernarg_size = 0,
            .group_segment_size = 0,
            .private_segment_size = 0,
            .hidden_offset = null,
        };
    }

    fn getKernel(ctx: *anyopaque, mod: hal.ModuleHandle, symbol: [:0]const u8) hal.Error!hal.KernelDesc {
        const self: *MockHal = @ptrCast(@alignCast(ctx));
        self.calls += 1;
        self.last_sym = symbol;
        if (self.fail_sym) |fs| {
            if (std.mem.eql(u8, fs, symbol)) return self.fail_err;
        }
        for (self.present, 0..) |name, idx| {
            if (std.mem.eql(u8, name, symbol)) {
                return makeDesc(mod.idx, idx + 1);
            }
        }
        return error.KernelNotFound;
    }

    fn gfxTarget(ctx: *anyopaque, _: u32) u32 {
        const self: *MockHal = @ptrCast(@alignCast(ctx));
        return self.gfx_target;
    }

    fn gpuInfo(ctx: *anyopaque, dev: u32) hal.GpuInfo {
        const self: *MockHal = @ptrCast(@alignCast(ctx));
        return .{
            .dev_idx = dev,
            .gpu_id = 0,
            .drm_render_minor = 0,
            .simd_count = 144,
            .gfx_target = self.gfx_target,
        };
    }

    fn device(self: *MockHal, vt: *hal.DeviceHAL.VTable, with_gpu_info: bool) hal.DeviceHAL {
        vt.* = .{
            .initDevices = undefined,
            .deinit = undefined,
            .gpuInfo = if (with_gpu_info) gpuInfo else null,
            .allocMem = undefined,
            .importDmabuf = undefined,
            .freeMem = undefined,
            .enablePeerAccess = undefined,
            .loadHsaco = undefined,
            .getKernel = getKernel,
            .createQueue = undefined,
            .destroyQueue = undefined,
            .submitKernel = undefined,
            .submitKernelEx = undefined,
            .flushQueue = undefined,
            .submitBarrier = undefined,
            .waitSignal = undefined,
            .pollSignal = undefined,
            .submitCopyAsync = undefined,
            .submitCopyBatchAsync = undefined,
            .copyH2D = undefined,
            .copyD2H = undefined,
            .allocSignal = undefined,
            .freeSignal = undefined,
            .simdCount = undefined,
            .gfxTarget = gfxTarget,
            .beginGraphCapture = undefined,
            .endGraphCapture = undefined,
            .replayGraph = undefined,
        };
        return .{ .ctx = self, .vtable = vt };
    }
};

test "loadRequired populates exhaustive bundle in order" {
    const Bundle = struct {
        a: hal.KernelDesc,
        b: hal.KernelDesc,
        c: hal.KernelDesc,
    };
    var mock: MockHal = .{ .present = &.{ "sym_a", "sym_b", "sym_c" } };
    var vt: hal.DeviceHAL.VTable = undefined;
    const dev = mock.device(&vt, true);
    const mod: hal.ModuleHandle = .{ .dev_idx = 0, .idx = 7 };

    const k = try loadRequired(Bundle, dev, mod, .{
        .a = "sym_a",
        .b = "sym_b",
        .c = "sym_c",
    });
    try std.testing.expectEqual(@as(usize, 3), mock.calls);
    try std.testing.expectEqual(@as(usize, 7), k.a.module_idx);
    try std.testing.expectEqual(@as(u64, 1), k.a.symbol_ptr);
    try std.testing.expectEqual(@as(u64, 2), k.b.symbol_ptr);
    try std.testing.expectEqual(@as(u64, 3), k.c.symbol_ptr);
    try std.testing.expectEqualStrings("sym_c", mock.last_sym);
}

test "loadRequired propagates missing kernel" {
    const Bundle = struct {
        a: hal.KernelDesc,
        b: hal.KernelDesc,
    };
    var mock: MockHal = .{ .present = &.{"sym_a"} };
    var vt: hal.DeviceHAL.VTable = undefined;
    const dev = mock.device(&vt, true);
    const mod: hal.ModuleHandle = .{ .dev_idx = 0, .idx = 1 };
    try std.testing.expectError(error.KernelNotFound, loadRequired(Bundle, dev, mod, .{
        .a = "sym_a",
        .b = "sym_missing",
    }));
    try std.testing.expectEqual(@as(usize, 2), mock.calls);
}

test "loadRequiredInto updates subset and preserves unrelated fields" {
    const State = struct {
        tag: u32,
        k0: hal.KernelDesc,
        k1: hal.KernelDesc,
        opt: ?hal.KernelDesc,
    };
    var state: State = .{
        .tag = 42,
        .k0 = undefined,
        .k1 = undefined,
        .opt = MockHal.makeDesc(3, 99),
    };
    var mock: MockHal = .{ .present = &.{ "k_zero", "k_one" } };
    var vt: hal.DeviceHAL.VTable = undefined;
    const dev = mock.device(&vt, true);
    const mod: hal.ModuleHandle = .{ .dev_idx = 0, .idx = 1 };

    try loadRequiredInto(&state, dev, mod, .{
        .k0 = "k_zero",
        .k1 = "k_one",
    });
    try std.testing.expectEqual(@as(u32, 42), state.tag);
    try std.testing.expectEqual(@as(u64, 1), state.k0.symbol_ptr);
    try std.testing.expectEqual(@as(u64, 2), state.k1.symbol_ptr);
    try std.testing.expectEqual(@as(u64, 99), state.opt.?.symbol_ptr);
}

test "loadOptional respects allow_missing, require_on_rocm, and non-KernelNotFound errors" {
    const OptBundle = struct {
        present: ?hal.KernelDesc,
        missing: ?hal.KernelDesc,
    };
    const syms = .{
        .present = "k_present",
        .missing = "k_missing",
    };
    const mod: hal.ModuleHandle = .{ .dev_idx = 0, .idx = 1 };
    var vt: hal.DeviceHAL.VTable = undefined;

    // allow_missing on ROCm -> null for missing
    var mock_allow: MockHal = .{ .gfx_target = 103000, .present = &.{"k_present"} };
    const k_allow = try loadOptional(OptBundle, mock_allow.device(&vt, true), mod, syms, .allow_missing);
    try std.testing.expectEqual(@as(u64, 1), k_allow.present.?.symbol_ptr);
    try std.testing.expect(k_allow.missing == null);

    // require_on_rocm on ROCm -> KernelNotFound
    var mock_rocm: MockHal = .{ .gfx_target = 103000, .present = &.{"k_present"} };
    try std.testing.expectError(error.KernelNotFound, loadOptional(OptBundle, mock_rocm.device(&vt, true), mod, syms, .require_on_rocm));

    // require_on_rocm on Metal -> null for missing
    var mock_metal: MockHal = .{ .gfx_target = hal.METAL_GFX_TARGET, .present = &.{"k_present"} };
    const k_metal = try loadOptional(OptBundle, mock_metal.device(&vt, true), mod, syms, .require_on_rocm);
    try std.testing.expectEqual(@as(u64, 1), k_metal.present.?.symbol_ptr);
    try std.testing.expect(k_metal.missing == null);

    // require_on_rocm on headless/mock (gpuInfo == null) -> null for missing
    var mock_cpu: MockHal = .{ .gfx_target = hal.CPU_GFX_TARGET, .present = &.{"k_present"} };
    const k_cpu = try loadOptional(OptBundle, mock_cpu.device(&vt, false), mod, syms, .require_on_rocm);
    try std.testing.expectEqual(@as(u64, 1), k_cpu.present.?.symbol_ptr);
    try std.testing.expect(k_cpu.missing == null);

    // Non-KernelNotFound errors always propagate
    var mock_err: MockHal = .{ .gfx_target = hal.METAL_GFX_TARGET, .present = &.{"k_present"}, .fail_sym = "k_missing", .fail_err = error.HipError };
    try std.testing.expectError(error.HipError, loadOptional(OptBundle, mock_err.device(&vt, true), mod, syms, .allow_missing));
}

test "loadOptional and loadOptionalInto clear fields when module is null" {
    const OptBundle = struct {
        a: ?hal.KernelDesc,
        b: ?hal.KernelDesc,
    };
    const syms = .{ .a = "sym_a", .b = "sym_b" };
    var mock: MockHal = .{ .present = &.{ "sym_a", "sym_b" } };
    var vt: hal.DeviceHAL.VTable = undefined;
    const dev = mock.device(&vt, true);

    const empty = try loadOptional(OptBundle, dev, null, syms, .require_on_rocm);
    try std.testing.expect(empty.a == null);
    try std.testing.expect(empty.b == null);
    try std.testing.expectEqual(@as(usize, 0), mock.calls);

    var existing: OptBundle = .{
        .a = MockHal.makeDesc(0, 1),
        .b = MockHal.makeDesc(0, 2),
    };
    try loadOptionalInto(&existing, dev, null, syms, .require_on_rocm);
    try std.testing.expect(existing.a == null);
    try std.testing.expect(existing.b == null);
    try std.testing.expectEqual(@as(usize, 0), mock.calls);
}
