//! Deterministic pure-Zig SPIR-V 1.6 binary emitter and structural validator
//! for `tools/kir/ir/`.
//!
//! Zero runtime dependencies: lowers Wave32 / SIMD32 IR kernels directly to
//! SPIR-V 1.6 (`0x00010600`) binary modules using:
//!   - `PhysicalStorageBuffer64` 64-bit GPU pointers in a `PushConstant` `Block`
//!   - `OpExecutionMode ... LocalSize <block_threads> 1 1`
//!     (Wave32 subgroup size is selected at pipeline creation via Vulkan 1.3
//!      `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo.requiredSubgroupSize = 32`;
//!      `OpExecutionMode SubgroupSize` requires OpenCL `SubgroupDispatch`/`Kernel`.)
//!   - `OpGroupNonUniformFAdd` / `OpGroupNonUniformFMax` / `OpGroupNonUniformShuffleXor`
//!   - `Aligned` + optional `Nontemporal` memory operands on global accesses
//!   - Bounds-guarded `Workgroup` (LDS) loads/stores and `OpControlBarrier`
//!   - `GLSL.std.450` extended math (`Fma`, `InverseSqrt`, `Exp`, `Tanh`, `Cos`, `Sin`)
//!   - Structured CFG (`OpLoopMerge` with overflow-safe step guard, `OpSelectionMerge`)
//!
//! Includes `validateSpirv` for built-in structural validation without external tools.

const std = @import("std");
const ast = @import("ast.zig");

pub const spirv_magic: u32 = 0x07230203;
pub const spirv_version_1_6: u32 = 0x00010600;
pub const spv_ext_psb = "SPV_KHR_physical_storage_buffer";
pub const spv_ext_16bit_storage = "SPV_KHR_16bit_storage";

// Core SPIR-V opcodes (verified against unified1 spirv.core.grammar.json).
const Op = struct {
    const ext_inst_import: u16 = 11;
    const ext_inst: u16 = 12;
    const memory_model: u16 = 14;
    const entry_point: u16 = 15;
    const execution_mode: u16 = 16;
    const capability: u16 = 17;
    const extension: u16 = 10;
    const name: u16 = 5;
    const member_name: u16 = 6;
    const decorate: u16 = 71;
    const member_decorate: u16 = 72;

    const type_void: u16 = 19;
    const type_bool: u16 = 20;
    const type_int: u16 = 21;
    const type_float: u16 = 22;
    const type_vector: u16 = 23;
    const type_array: u16 = 28;
    const type_struct: u16 = 30;
    const type_pointer: u16 = 32;
    const type_function: u16 = 33;

    const constant_true: u16 = 41;
    const constant_false: u16 = 42;
    const constant: u16 = 43;

    const function: u16 = 54;
    const function_end: u16 = 56;
    const variable: u16 = 59;
    const load: u16 = 61;
    const store: u16 = 62;
    const access_chain: u16 = 65;
    const composite_extract: u16 = 81;

    const convert_f_to_u: u16 = 109;
    const convert_f_to_s: u16 = 110;
    const convert_s_to_f: u16 = 111;
    const convert_u_to_f: u16 = 112;
    const u_convert: u16 = 113;
    const f_convert: u16 = 115;
    const convert_u_to_ptr: u16 = 120;
    const bitcast: u16 = 124;

    const s_negate: u16 = 126;
    const f_negate: u16 = 127;
    const i_add: u16 = 128;
    const f_add: u16 = 129;
    const i_sub: u16 = 130;
    const f_sub: u16 = 131;
    const i_mul: u16 = 132;
    const f_mul: u16 = 133;
    const u_div: u16 = 134;
    const s_div: u16 = 135;
    const f_div: u16 = 136;
    const u_mod: u16 = 137;
    const s_rem: u16 = 138;

    const logical_equal: u16 = 164;
    const logical_not_equal: u16 = 165;
    const select: u16 = 169;

    const i_equal: u16 = 170;
    const i_not_equal: u16 = 171;
    const u_greater_than: u16 = 172;
    const s_greater_than: u16 = 173;
    const u_greater_than_equal: u16 = 174;
    const s_greater_than_equal: u16 = 175;
    const u_less_than: u16 = 176;
    const s_less_than: u16 = 177;
    const u_less_than_equal: u16 = 178;
    const s_less_than_equal: u16 = 179;

    const f_ord_equal: u16 = 180;
    const f_unord_not_equal: u16 = 183;
    const f_ord_less_than: u16 = 184;
    const f_ord_greater_than: u16 = 186;
    const f_ord_less_than_equal: u16 = 188;
    const f_ord_greater_than_equal: u16 = 190;

    const shift_right_logical: u16 = 194;
    const shift_right_arithmetic: u16 = 195;
    const shift_left_logical: u16 = 196;
    const bitwise_or: u16 = 197;
    const bitwise_xor: u16 = 198;
    const bitwise_and: u16 = 199;

    const control_barrier: u16 = 224;
    const phi: u16 = 245;
    const loop_merge: u16 = 246;
    const selection_merge: u16 = 247;
    const label: u16 = 248;
    const branch: u16 = 249;
    const branch_conditional: u16 = 250;
    const switch_op: u16 = 251;
    const kill: u16 = 252;
    const ret: u16 = 253;
    const ret_value: u16 = 254;
    const unreachable_op: u16 = 255;
    const terminate_invocation: u16 = 4416;

    const group_non_uniform_shuffle_xor: u16 = 346;
    const group_non_uniform_f_add: u16 = 350;
    const group_non_uniform_f_max: u16 = 358;
};

const Cap = struct {
    const shader: u32 = 1;
    const float16: u32 = 9;
    const int64: u32 = 11;
    const group_non_uniform: u32 = 61;
    const group_non_uniform_arithmetic: u32 = 63;
    const group_non_uniform_shuffle: u32 = 65;
    const storage_buffer_16bit_access: u32 = 4433;
    const storage_push_constant_16: u32 = 4435;
    const physical_storage_buffer_addresses: u32 = 5347;
};

const AddrModel = struct {
    const physical_storage_buffer_64: u32 = 5348;
};

const MemModel = struct {
    const glsl450: u32 = 1;
};

const ExecModel = struct {
    const gl_compute: u32 = 5;
};

const ExecMode = struct {
    const local_size: u32 = 17;
};

const Storage = struct {
    const input: u32 = 1;
    const workgroup: u32 = 4;
    const function: u32 = 7;
    const push_constant: u32 = 9;
    const physical_storage_buffer: u32 = 5349;
};

const Dec = struct {
    const block: u32 = 2;
    const built_in: u32 = 11;
    const offset: u32 = 35;
};

const BuiltIn = struct {
    const workgroup_id: u32 = 26;
    const local_invocation_id: u32 = 27;
    const subgroup_id: u32 = 40;
    const subgroup_local_invocation_id: u32 = 41;
};

const Scope = struct {
    const workgroup: u32 = 2;
    const subgroup: u32 = 3;
};

const MemSem = struct {
    const acquire_release_workgroup: u32 = 0x0008 | 0x0100;
};

const MemAccess = struct {
    const aligned: u32 = 0x0002;
    const nontemporal: u32 = 0x0004;
};

const GroupOp = struct {
    const reduce: u32 = 0;
};

const Glsl = struct {
    const sin: u32 = 13;
    const cos: u32 = 14;
    const tanh: u32 = 21;
    const exp: u32 = 27;
    const inverse_sqrt: u32 = 32;
    const fma: u32 = 50;
};

const SpvVal = struct {
    id: u32,
    dtype: ast.DType,
};

fn emitWord(list: *std.ArrayList(u32), allocator: std.mem.Allocator, w: u32) !void {
    try list.append(allocator, w);
}

fn emitInst(list: *std.ArrayList(u32), allocator: std.mem.Allocator, opcode: u16, operands: []const u32) !void {
    const wc: u32 = @intCast(1 + operands.len);
    std.debug.assert(wc <= 0xFFFF);
    try list.append(allocator, (wc << 16) | opcode);
    try list.appendSlice(allocator, operands);
}

fn emitStrWords(list: *std.ArrayList(u32), allocator: std.mem.Allocator, s: []const u8) !void {
    const total_bytes = s.len + 1;
    const wc = (total_bytes + 3) / 4;
    var wi: usize = 0;
    while (wi < wc) : (wi += 1) {
        var word: u32 = 0;
        var bi: usize = 0;
        while (bi < 4) : (bi += 1) {
            const idx = wi * 4 + bi;
            if (idx < s.len) {
                word |= @as(u32, s[idx]) << @intCast(bi * 8);
            }
        }
        try list.append(allocator, word);
    }
}

fn emitInstWithStr(list: *std.ArrayList(u32), allocator: std.mem.Allocator, opcode: u16, prefix: []const u32, s: []const u8, suffix: []const u32) !void {
    const str_words = (s.len + 1 + 3) / 4;
    const wc: u32 = @intCast(1 + prefix.len + str_words + suffix.len);
    std.debug.assert(wc <= 0xFFFF);
    try list.append(allocator, (wc << 16) | opcode);
    try list.appendSlice(allocator, prefix);
    try emitStrWords(list, allocator, s);
    try list.appendSlice(allocator, suffix);
}

const PtrKey = struct {
    storage: u32,
    pointee: u32,
};

const ArrKey = struct {
    elem_ty: u32,
    len_const_id: u32,
};

const ConstEntry = struct {
    bits: u64,
    id: u32,
};

const LdsBinding = struct {
    var_id: u32,
    elem_ty: u32,
    elem_ptr_ty: u32,
    dtype: ast.DType,
    count: u32,
};

const ParamBinding = struct {
    member_index: u32,
    storage_ty: u32,
    psb_ptr_ty: u32, // 0 for scalars
    elem_bytes: u32,
    kind: ast.ParamKind,
    dtype: ast.DType,
};

const ReachableUsage = struct {
    tid: bool = false,
    block_id: bool = false,
    lane_id: bool = false,
    wave_id: bool = false,
    need_f16: bool = false,
    need_sb16: bool = false,
    need_pc16: bool = false,
    need_gnu: bool = false,
    need_gnu_arith: bool = false,
    need_gnu_shuffle: bool = false,

    fn scanExpr(self: *ReachableUsage, k: *const ast.Kernel, id: ast.ExprId, visited: []bool) void {
        if (id >= k.exprs.len or visited[id]) return;
        visited[id] = true;
        switch (k.exprs[id]) {
            .tid => self.tid = true,
            .block_id => self.block_id = true,
            .lane_id => {
                self.lane_id = true;
                self.need_gnu = true;
            },
            .wave_id => {
                self.wave_id = true;
                self.need_gnu = true;
            },
            .wave_sum => |inner| {
                self.need_gnu = true;
                self.need_gnu_arith = true;
                self.scanExpr(k, inner, visited);
            },
            .wave_max => |inner| {
                self.need_gnu = true;
                self.need_gnu_arith = true;
                self.scanExpr(k, inner, visited);
            },
            .lane_shuffle_xor => |sh| {
                self.need_gnu = true;
                self.need_gnu_shuffle = true;
                self.scanExpr(k, sh.value, visited);
            },
            .load_global => |lg| self.scanExpr(k, lg.index, visited),
            .load_lds => |ll| self.scanExpr(k, ll.index, visited),
            .fma => |f| {
                self.scanExpr(k, f.a, visited);
                self.scanExpr(k, f.b, visited);
                self.scanExpr(k, f.c, visited);
            },
            .rsqrt, .exp, .silu, .sigmoid, .tanh, .cos, .sin, .neg => |inner| self.scanExpr(k, inner, visited),
            .cast => |c| {
                if (c.dtype == .f16) self.need_f16 = true;
                self.scanExpr(k, c.value, visited);
            },
            .bin => |b| {
                self.scanExpr(k, b.lhs, visited);
                self.scanExpr(k, b.rhs, visited);
            },
            .param, .const_f32, .const_u32, .const_i32, .const_bool, .var_ref => {},
        }
    }

    fn scanStmts(self: *ReachableUsage, k: *const ast.Kernel, stmts: []const ast.StmtId, visited: []bool) void {
        for (stmts) |sid| {
            if (sid >= k.stmts.len) continue;
            switch (k.stmts[sid]) {
                .decl_var => |dv| self.scanExpr(k, dv.init, visited),
                .assign => |asg| self.scanExpr(k, asg.value, visited),
                .store_global => |sg| {
                    self.scanExpr(k, sg.index, visited);
                    self.scanExpr(k, sg.value, visited);
                },
                .store_lds => |sl| {
                    self.scanExpr(k, sl.index, visited);
                    self.scanExpr(k, sl.value, visited);
                },
                .barrier => {},
                .loop => |lp| {
                    self.scanExpr(k, lp.start, visited);
                    self.scanExpr(k, lp.stop, visited);
                    self.scanExpr(k, lp.step, visited);
                    self.scanStmts(k, lp.body, visited);
                },
                .if_stmt => |ifs| {
                    self.scanExpr(k, ifs.cond, visited);
                    self.scanStmts(k, ifs.then_body, visited);
                    self.scanStmts(k, ifs.else_body, visited);
                },
            }
        }
    }

    fn collectKernel(self: *ReachableUsage, k: *const ast.Kernel, allocator: std.mem.Allocator) !void {
        // Parameters and LDS arrays are always emitted in PushConstant / Workgroup declarations.
        for (k.params) |p| {
            if (p.dtype == .f16) {
                self.need_f16 = true;
                if (p.kind == .scalar) {
                    self.need_pc16 = true;
                } else {
                    self.need_sb16 = true;
                }
            }
        }
        for (k.lds) |d| {
            if (d.dtype == .f16) self.need_f16 = true;
        }
        for (k.vars) |v| {
            if (v.dtype == .f16) self.need_f16 = true;
        }
        const visited = try allocator.alloc(bool, k.exprs.len);
        defer allocator.free(visited);
        @memset(visited, false);
        self.scanStmts(k, k.body, visited);
    }
};

const ModuleBuilder = struct {
    allocator: std.mem.Allocator,
    next_id: u32 = 1,

    caps: std.ArrayList(u32) = .empty,
    exts: std.ArrayList(u32) = .empty,
    ext_imports: std.ArrayList(u32) = .empty,
    mem_model: std.ArrayList(u32) = .empty,
    entry_points: std.ArrayList(u32) = .empty,
    exec_modes: std.ArrayList(u32) = .empty,
    debug_names: std.ArrayList(u32) = .empty,
    annotations: std.ArrayList(u32) = .empty,
    types_globals: std.ArrayList(u32) = .empty,
    funcs: std.ArrayList(u32) = .empty,

    // Cached core IDs.
    glsl_id: u32 = 0,
    ty_void: u32 = 0,
    ty_bool: u32 = 0,
    ty_u32: u32 = 0,
    ty_i32: u32 = 0,
    ty_u64: u32 = 0,
    ty_f16: u32 = 0,
    ty_f32: u32 = 0,
    ty_v3u32: u32 = 0,
    ty_fn_void: u32 = 0,

    // Cached shared Input built-in variables.
    bi_workgroup_id: u32 = 0,
    bi_local_inv_id: u32 = 0,
    bi_subgroup_id: u32 = 0,
    bi_subgroup_local_id: u32 = 0,

    // Deduplicated lookup tables (linear scan for full determinism).
    ptr_tys: std.ArrayList(struct { key: PtrKey, id: u32 }) = .empty,
    arr_tys: std.ArrayList(struct { key: ArrKey, id: u32 }) = .empty,
    c_u32: std.ArrayList(ConstEntry) = .empty,
    c_i32: std.ArrayList(ConstEntry) = .empty,
    c_u64: std.ArrayList(ConstEntry) = .empty,
    c_f32: std.ArrayList(ConstEntry) = .empty,
    c_bool_true: u32 = 0,
    c_bool_false: u32 = 0,

    fn init(allocator: std.mem.Allocator, kernels: []const ast.Kernel) !ModuleBuilder {
        var mb = ModuleBuilder{ .allocator = allocator };
        errdefer mb.deinit();

        var mod_usage = ReachableUsage{};
        for (kernels) |*k| {
            try mod_usage.collectKernel(k, allocator);
        }

        const required_caps = [_]u32{
            Cap.shader,
            Cap.int64,
            Cap.physical_storage_buffer_addresses,
        };
        for (required_caps) |c| {
            try emitInst(&mb.caps, allocator, Op.capability, &.{c});
        }
        if (mod_usage.need_gnu) {
            try emitInst(&mb.caps, allocator, Op.capability, &.{Cap.group_non_uniform});
        }
        if (mod_usage.need_gnu_arith) {
            try emitInst(&mb.caps, allocator, Op.capability, &.{Cap.group_non_uniform_arithmetic});
        }
        if (mod_usage.need_gnu_shuffle) {
            try emitInst(&mb.caps, allocator, Op.capability, &.{Cap.group_non_uniform_shuffle});
        }
        if (mod_usage.need_f16) {
            try emitInst(&mb.caps, allocator, Op.capability, &.{Cap.float16});
        }
        if (mod_usage.need_sb16) {
            try emitInst(&mb.caps, allocator, Op.capability, &.{Cap.storage_buffer_16bit_access});
        }
        if (mod_usage.need_pc16) {
            try emitInst(&mb.caps, allocator, Op.capability, &.{Cap.storage_push_constant_16});
        }
        try emitInstWithStr(&mb.exts, allocator, Op.extension, &.{}, spv_ext_psb, &.{});
        if (mod_usage.need_sb16 or mod_usage.need_pc16) {
            try emitInstWithStr(&mb.exts, allocator, Op.extension, &.{}, spv_ext_16bit_storage, &.{});
        }

        mb.glsl_id = mb.allocId();
        try emitInstWithStr(&mb.ext_imports, allocator, Op.ext_inst_import, &.{mb.glsl_id}, "GLSL.std.450", &.{});

        try emitInst(&mb.mem_model, allocator, Op.memory_model, &.{
            AddrModel.physical_storage_buffer_64,
            MemModel.glsl450,
        });

        mb.ty_void = mb.allocId();
        try emitInst(&mb.types_globals, allocator, Op.type_void, &.{mb.ty_void});
        mb.ty_bool = mb.allocId();
        try emitInst(&mb.types_globals, allocator, Op.type_bool, &.{mb.ty_bool});
        mb.ty_u32 = mb.allocId();
        try emitInst(&mb.types_globals, allocator, Op.type_int, &.{ mb.ty_u32, 32, 0 });
        mb.ty_i32 = mb.allocId();
        try emitInst(&mb.types_globals, allocator, Op.type_int, &.{ mb.ty_i32, 32, 1 });
        mb.ty_u64 = mb.allocId();
        try emitInst(&mb.types_globals, allocator, Op.type_int, &.{ mb.ty_u64, 64, 0 });
        if (mod_usage.need_f16) {
            mb.ty_f16 = mb.allocId();
            try emitInst(&mb.types_globals, allocator, Op.type_float, &.{ mb.ty_f16, 16 });
        }
        mb.ty_f32 = mb.allocId();
        try emitInst(&mb.types_globals, allocator, Op.type_float, &.{ mb.ty_f32, 32 });
        mb.ty_v3u32 = mb.allocId();
        try emitInst(&mb.types_globals, allocator, Op.type_vector, &.{ mb.ty_v3u32, mb.ty_u32, 3 });
        mb.ty_fn_void = mb.allocId();
        try emitInst(&mb.types_globals, allocator, Op.type_function, &.{ mb.ty_fn_void, mb.ty_void });

        return mb;
    }

    fn deinit(self: *ModuleBuilder) void {
        self.c_f32.deinit(self.allocator);
        self.c_u64.deinit(self.allocator);
        self.c_i32.deinit(self.allocator);
        self.c_u32.deinit(self.allocator);
        self.arr_tys.deinit(self.allocator);
        self.ptr_tys.deinit(self.allocator);
        self.funcs.deinit(self.allocator);
        self.types_globals.deinit(self.allocator);
        self.annotations.deinit(self.allocator);
        self.debug_names.deinit(self.allocator);
        self.exec_modes.deinit(self.allocator);
        self.entry_points.deinit(self.allocator);
        self.mem_model.deinit(self.allocator);
        self.ext_imports.deinit(self.allocator);
        self.exts.deinit(self.allocator);
        self.caps.deinit(self.allocator);
    }

    fn allocId(self: *ModuleBuilder) u32 {
        const id = self.next_id;
        self.next_id += 1;
        return id;
    }

    fn typeForCompute(self: *const ModuleBuilder, dtype: ast.DType) u32 {
        return switch (dtype.computeType()) {
            .f32 => self.ty_f32,
            .u32 => self.ty_u32,
            .i32 => self.ty_i32,
            .bool => self.ty_bool,
            .f16 => unreachable,
        };
    }

    fn typeForStorage(self: *const ModuleBuilder, dtype: ast.DType) u32 {
        return switch (dtype) {
            .f16 => self.ty_f16,
            .f32 => self.ty_f32,
            .u32 => self.ty_u32,
            .i32 => self.ty_i32,
            .bool => self.ty_bool,
        };
    }

    fn ptrType(self: *ModuleBuilder, storage: u32, pointee: u32) !u32 {
        for (self.ptr_tys.items) |entry| {
            if (entry.key.storage == storage and entry.key.pointee == pointee) return entry.id;
        }
        const id = self.allocId();
        try emitInst(&self.types_globals, self.allocator, Op.type_pointer, &.{ id, storage, pointee });
        try self.ptr_tys.append(self.allocator, .{ .key = .{ .storage = storage, .pointee = pointee }, .id = id });
        return id;
    }

    fn arrayType(self: *ModuleBuilder, elem_ty: u32, count: u32) !u32 {
        const len_id = try self.constU32(count);
        for (self.arr_tys.items) |entry| {
            if (entry.key.elem_ty == elem_ty and entry.key.len_const_id == len_id) return entry.id;
        }
        const id = self.allocId();
        try emitInst(&self.types_globals, self.allocator, Op.type_array, &.{ id, elem_ty, len_id });
        try self.arr_tys.append(self.allocator, .{ .key = .{ .elem_ty = elem_ty, .len_const_id = len_id }, .id = id });
        return id;
    }

    fn constBool(self: *ModuleBuilder, v: bool) !u32 {
        if (v) {
            if (self.c_bool_true == 0) {
                self.c_bool_true = self.allocId();
                try emitInst(&self.types_globals, self.allocator, Op.constant_true, &.{ self.ty_bool, self.c_bool_true });
            }
            return self.c_bool_true;
        }
        if (self.c_bool_false == 0) {
            self.c_bool_false = self.allocId();
            try emitInst(&self.types_globals, self.allocator, Op.constant_false, &.{ self.ty_bool, self.c_bool_false });
        }
        return self.c_bool_false;
    }

    fn constU32(self: *ModuleBuilder, v: u32) !u32 {
        for (self.c_u32.items) |e| {
            if (e.bits == v) return e.id;
        }
        const id = self.allocId();
        try emitInst(&self.types_globals, self.allocator, Op.constant, &.{ self.ty_u32, id, v });
        try self.c_u32.append(self.allocator, .{ .bits = v, .id = id });
        return id;
    }

    fn constI32(self: *ModuleBuilder, v: i32) !u32 {
        const bits: u32 = @bitCast(v);
        for (self.c_i32.items) |e| {
            if (e.bits == bits) return e.id;
        }
        const id = self.allocId();
        try emitInst(&self.types_globals, self.allocator, Op.constant, &.{ self.ty_i32, id, bits });
        try self.c_i32.append(self.allocator, .{ .bits = bits, .id = id });
        return id;
    }

    fn constU64(self: *ModuleBuilder, v: u64) !u32 {
        for (self.c_u64.items) |e| {
            if (e.bits == v) return e.id;
        }
        const id = self.allocId();
        const lo: u32 = @truncate(v);
        const hi: u32 = @truncate(v >> 32);
        try emitInst(&self.types_globals, self.allocator, Op.constant, &.{ self.ty_u64, id, lo, hi });
        try self.c_u64.append(self.allocator, .{ .bits = v, .id = id });
        return id;
    }

    fn constF32(self: *ModuleBuilder, v: f32) !u32 {
        const bits: u32 = @bitCast(v);
        for (self.c_f32.items) |e| {
            if (e.bits == bits) return e.id;
        }
        const id = self.allocId();
        try emitInst(&self.types_globals, self.allocator, Op.constant, &.{ self.ty_f32, id, bits });
        try self.c_f32.append(self.allocator, .{ .bits = bits, .id = id });
        return id;
    }

    fn ensureBuiltIn(self: *ModuleBuilder, slot: *u32, ty: u32, bi: u32, debug_name: []const u8) !u32 {
        if (slot.* != 0) return slot.*;
        const ptr_ty = try self.ptrType(Storage.input, ty);
        const id = self.allocId();
        try emitInst(&self.types_globals, self.allocator, Op.variable, &.{ ptr_ty, id, Storage.input });
        try emitInst(&self.annotations, self.allocator, Op.decorate, &.{ id, Dec.built_in, bi });
        try emitInstWithStr(&self.debug_names, self.allocator, Op.name, &.{id}, debug_name, &.{});
        slot.* = id;
        return id;
    }

    fn emitKernelFunc(self: *ModuleBuilder, k: *const ast.Kernel) !void {
        try k.validate();
        var usage = ReachableUsage{};
        try usage.collectKernel(k, self.allocator);
        const fn_id = self.allocId();
        try emitInstWithStr(&self.debug_names, self.allocator, Op.name, &.{fn_id}, k.name, &.{});

        var interface_ids: std.ArrayList(u32) = .empty;
        defer interface_ids.deinit(self.allocator);

        if (usage.block_id) {
            const id = try self.ensureBuiltIn(&self.bi_workgroup_id, self.ty_v3u32, BuiltIn.workgroup_id, "gl_WorkGroupID");
            try interface_ids.append(self.allocator, id);
        }
        if (usage.tid) {
            const id = try self.ensureBuiltIn(&self.bi_local_inv_id, self.ty_v3u32, BuiltIn.local_invocation_id, "gl_LocalInvocationID");
            try interface_ids.append(self.allocator, id);
        }
        if (usage.wave_id) {
            const id = try self.ensureBuiltIn(&self.bi_subgroup_id, self.ty_u32, BuiltIn.subgroup_id, "gl_SubgroupID");
            try interface_ids.append(self.allocator, id);
        }
        if (usage.lane_id) {
            const id = try self.ensureBuiltIn(&self.bi_subgroup_local_id, self.ty_u32, BuiltIn.subgroup_local_invocation_id, "gl_SubgroupInvocationID");
            try interface_ids.append(self.allocator, id);
        }

        // PushConstant Block struct with explicit Offset decorations (u64 device VAs for pointers).
        var pc_var_id: u32 = 0;
        const param_bindings = try self.allocator.alloc(ParamBinding, k.params.len);
        defer self.allocator.free(param_bindings);

        if (k.params.len > 0) {
            const member_tys = try self.allocator.alloc(u32, k.params.len);
            defer self.allocator.free(member_tys);
            var offset: u32 = 0;
            const offsets = try self.allocator.alloc(u32, k.params.len);
            defer self.allocator.free(offsets);

            for (k.params, 0..) |p, idx| {
                const elem_bytes: u32 = switch (p.dtype) {
                    .f16 => 2,
                    .f32, .u32, .i32, .bool => 4,
                };
                if (p.kind == .scalar) {
                    const storage_ty: u32 = switch (p.dtype) {
                        .f16 => self.ty_f16,
                        .f32 => self.ty_f32,
                        .u32, .bool => self.ty_u32,
                        .i32 => self.ty_i32,
                    };
                    const alignment: u32 = if (p.dtype == .f16) 2 else 4;
                    offset = std.mem.alignForward(u32, offset, alignment);
                    offsets[idx] = offset;
                    offset += alignment;
                    member_tys[idx] = storage_ty;
                    param_bindings[idx] = .{
                        .member_index = @intCast(idx),
                        .storage_ty = storage_ty,
                        .psb_ptr_ty = 0,
                        .elem_bytes = elem_bytes,
                        .kind = p.kind,
                        .dtype = p.dtype,
                    };
                } else {
                    offset = std.mem.alignForward(u32, offset, 8);
                    offsets[idx] = offset;
                    offset += 8;
                    member_tys[idx] = self.ty_u64;
                    const psb_ptr_ty = try self.ptrType(Storage.physical_storage_buffer, self.typeForStorage(p.dtype));
                    param_bindings[idx] = .{
                        .member_index = @intCast(idx),
                        .storage_ty = self.ty_u64,
                        .psb_ptr_ty = psb_ptr_ty,
                        .elem_bytes = elem_bytes,
                        .kind = p.kind,
                        .dtype = p.dtype,
                    };
                }
            }

            const pc_struct_ty = self.allocId();
            var struct_ops: std.ArrayList(u32) = .empty;
            defer struct_ops.deinit(self.allocator);
            try struct_ops.append(self.allocator, pc_struct_ty);
            try struct_ops.appendSlice(self.allocator, member_tys);
            try emitInst(&self.types_globals, self.allocator, Op.type_struct, struct_ops.items);
            try emitInst(&self.annotations, self.allocator, Op.decorate, &.{ pc_struct_ty, Dec.block });

            const pc_name = try std.fmt.allocPrint(self.allocator, "{s}_params", .{k.name});
            defer self.allocator.free(pc_name);
            try emitInstWithStr(&self.debug_names, self.allocator, Op.name, &.{pc_struct_ty}, pc_name, &.{});

            for (k.params, 0..) |p, idx| {
                try emitInst(&self.annotations, self.allocator, Op.member_decorate, &.{
                    pc_struct_ty,
                    @intCast(idx),
                    Dec.offset,
                    offsets[idx],
                });
                try emitInstWithStr(&self.debug_names, self.allocator, Op.member_name, &.{ pc_struct_ty, @intCast(idx) }, p.name, &.{});
            }

            const pc_ptr_ty = try self.ptrType(Storage.push_constant, pc_struct_ty);
            pc_var_id = self.allocId();
            try emitInst(&self.types_globals, self.allocator, Op.variable, &.{ pc_ptr_ty, pc_var_id, Storage.push_constant });
            try interface_ids.append(self.allocator, pc_var_id);
        }

        // Workgroup (LDS) arrays.
        const lds_bindings = try self.allocator.alloc(LdsBinding, k.lds.len);
        defer self.allocator.free(lds_bindings);
        for (k.lds, 0..) |d, idx| {
            const elem_ty = self.typeForStorage(d.dtype);
            const arr_ty = try self.arrayType(elem_ty, d.count);
            const arr_ptr_ty = try self.ptrType(Storage.workgroup, arr_ty);
            const elem_ptr_ty = try self.ptrType(Storage.workgroup, elem_ty);
            const var_id = self.allocId();
            try emitInst(&self.types_globals, self.allocator, Op.variable, &.{ arr_ptr_ty, var_id, Storage.workgroup });
            try emitInstWithStr(&self.debug_names, self.allocator, Op.name, &.{var_id}, d.name, &.{});
            try interface_ids.append(self.allocator, var_id);
            lds_bindings[idx] = .{
                .var_id = var_id,
                .elem_ty = elem_ty,
                .elem_ptr_ty = elem_ptr_ty,
                .dtype = d.dtype,
                .count = d.count,
            };
        }

        // EntryPoint and ExecutionMode declarations.
        var ep_prefix: std.ArrayList(u32) = .empty;
        defer ep_prefix.deinit(self.allocator);
        try ep_prefix.append(self.allocator, ExecModel.gl_compute);
        try ep_prefix.append(self.allocator, fn_id);
        try emitInstWithStr(&self.entry_points, self.allocator, Op.entry_point, ep_prefix.items, k.name, interface_ids.items);
        try emitInst(&self.exec_modes, self.allocator, Op.execution_mode, &.{
            fn_id,
            ExecMode.local_size,
            k.block_threads,
            1,
            1,
        });

        // Function definition: all Function-storage OpVariables live strictly in entry block.
        var fn_emitter = FuncEmitter{
            .mb = self,
            .k = k,
            .pc_var_id = pc_var_id,
            .param_bindings = param_bindings,
            .lds_bindings = lds_bindings,
            .var_ptrs = try self.allocator.alloc(u32, k.vars.len),
        };
        defer self.allocator.free(fn_emitter.var_ptrs);

        try emitInst(&self.funcs, self.allocator, Op.function, &.{ self.ty_void, fn_id, 0, self.ty_fn_void });
        const entry_label = self.allocId();
        try emitInst(&self.funcs, self.allocator, Op.label, &.{entry_label});
        fn_emitter.current_block = entry_label;

        for (k.vars, 0..) |v, idx| {
            const val_ty = self.typeForCompute(v.dtype);
            const ptr_ty = try self.ptrType(Storage.function, val_ty);
            const var_id = self.allocId();
            try emitInst(&self.funcs, self.allocator, Op.variable, &.{ ptr_ty, var_id, Storage.function });
            try emitInstWithStr(&self.debug_names, self.allocator, Op.name, &.{var_id}, v.name, &.{});
            fn_emitter.var_ptrs[idx] = var_id;
        }

        try fn_emitter.emitStmts(k.body);
        try emitInst(&self.funcs, self.allocator, Op.ret, &.{});
        try emitInst(&self.funcs, self.allocator, Op.function_end, &.{});
    }

    fn finish(self: *ModuleBuilder) ![]u8 {
        var words: std.ArrayList(u32) = .empty;
        defer words.deinit(self.allocator);

        // 5-word SPIR-V 1.6 header.
        try emitWord(&words, self.allocator, spirv_magic);
        try emitWord(&words, self.allocator, spirv_version_1_6);
        try emitWord(&words, self.allocator, 0x00000000); // generator magic
        try emitWord(&words, self.allocator, self.next_id); // bound
        try emitWord(&words, self.allocator, 0x00000000); // schema

        // Logical layout section ordering (SPIR-V §2.4).
        try words.appendSlice(self.allocator, self.caps.items);
        try words.appendSlice(self.allocator, self.exts.items);
        try words.appendSlice(self.allocator, self.ext_imports.items);
        try words.appendSlice(self.allocator, self.mem_model.items);
        try words.appendSlice(self.allocator, self.entry_points.items);
        try words.appendSlice(self.allocator, self.exec_modes.items);
        try words.appendSlice(self.allocator, self.debug_names.items);
        try words.appendSlice(self.allocator, self.annotations.items);
        try words.appendSlice(self.allocator, self.types_globals.items);
        try words.appendSlice(self.allocator, self.funcs.items);

        const out = try self.allocator.alloc(u8, words.items.len * 4);
        for (words.items, 0..) |w, i| {
            std.mem.writeInt(u32, out[i * 4 ..][0..4], w, .little);
        }
        return out;
    }
};

const FuncEmitter = struct {
    mb: *ModuleBuilder,
    k: *const ast.Kernel,
    pc_var_id: u32,
    param_bindings: []const ParamBinding,
    lds_bindings: []const LdsBinding,
    var_ptrs: []u32,
    current_block: u32 = 0,

    fn emitInstFn(self: *FuncEmitter, opcode: u16, operands: []const u32) !void {
        try emitInst(&self.mb.funcs, self.mb.allocator, opcode, operands);
    }

    fn emitLabel(self: *FuncEmitter, label_id: u32) !void {
        try self.emitInstFn(Op.label, &.{label_id});
        self.current_block = label_id;
    }

    fn loadPushConst(self: *FuncEmitter, pid: ast.ParamId) !u32 {
        const pb = self.param_bindings[pid];
        const idx_c = try self.mb.constU32(pb.member_index);
        const pc_ptr_ty = try self.mb.ptrType(Storage.push_constant, pb.storage_ty);
        const member_ptr = self.mb.allocId();
        try self.emitInstFn(Op.access_chain, &.{ pc_ptr_ty, member_ptr, self.pc_var_id, idx_c });
        const loaded = self.mb.allocId();
        try self.emitInstFn(Op.load, &.{ pb.storage_ty, loaded, member_ptr });
        return loaded;
    }

    fn globalElemPtr(self: *FuncEmitter, pid: ast.ParamId, index: ast.ExprId) !u32 {
        const pb = self.param_bindings[pid];
        const base_u64 = try self.loadPushConst(pid);
        const idx_v = try self.emitExpr(index);
        const idx_u32 = if (idx_v.dtype == .u32) idx_v.id else blk: {
            const c = self.mb.allocId();
            try self.emitInstFn(Op.bitcast, &.{ self.mb.ty_u32, c, idx_v.id });
            break :blk c;
        };
        const idx_u64 = self.mb.allocId();
        try self.emitInstFn(Op.u_convert, &.{ self.mb.ty_u64, idx_u64, idx_u32 });
        const stride = try self.mb.constU64(pb.elem_bytes);
        const byte_off = self.mb.allocId();
        try self.emitInstFn(Op.i_mul, &.{ self.mb.ty_u64, byte_off, idx_u64, stride });
        const addr = self.mb.allocId();
        try self.emitInstFn(Op.i_add, &.{ self.mb.ty_u64, addr, base_u64, byte_off });
        const ptr = self.mb.allocId();
        try self.emitInstFn(Op.convert_u_to_ptr, &.{ pb.psb_ptr_ty, ptr, addr });
        return ptr;
    }

    fn emitToU32Index(self: *FuncEmitter, index: ast.ExprId) !u32 {
        const idx_v = try self.emitExpr(index);
        if (idx_v.dtype == .u32) return idx_v.id;
        const c = self.mb.allocId();
        try self.emitInstFn(Op.bitcast, &.{ self.mb.ty_u32, c, idx_v.id });
        return c;
    }

    fn emitIsConstInBounds(self: *const FuncEmitter, idx: ast.ExprId, count: u32) bool {
        return switch (self.k.exprs[idx]) {
            .const_u32 => |v| v < count,
            .const_i32 => |v| v >= 0 and @as(u32, @intCast(v)) < count,
            else => false,
        };
    }

    fn emitExp(self: *FuncEmitter, x_id: u32) !u32 {
        const res = self.mb.allocId();
        try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_f32, res, self.mb.glsl_id, Glsl.exp, x_id });
        return res;
    }

    fn emitSigmoid(self: *FuncEmitter, x_id: u32) !u32 {
        const neg_x = self.mb.allocId();
        try self.emitInstFn(Op.f_negate, &.{ self.mb.ty_f32, neg_x, x_id });
        const e = try self.emitExp(neg_x);
        const one = try self.mb.constF32(1.0);
        const denom = self.mb.allocId();
        try self.emitInstFn(Op.f_add, &.{ self.mb.ty_f32, denom, one, e });
        const res = self.mb.allocId();
        try self.emitInstFn(Op.f_div, &.{ self.mb.ty_f32, res, one, denom });
        return res;
    }

    fn emitZero(self: *FuncEmitter, dtype: ast.DType) !u32 {
        return switch (dtype.computeType()) {
            .f32 => try self.mb.constF32(0.0),
            .u32 => try self.mb.constU32(0),
            .i32 => try self.mb.constI32(0),
            .bool => try self.mb.constBool(false),
            .f16 => unreachable,
        };
    }

    fn emitCast(self: *FuncEmitter, src: SpvVal, dst_dtype: ast.DType) !SpvVal {
        if (dst_dtype == .f16) {
            const as_f32 = if (src.dtype == .f32) src.id else (try self.emitCast(src, .f32)).id;
            const narrow = self.mb.allocId();
            try self.emitInstFn(Op.f_convert, &.{ self.mb.ty_f16, narrow, as_f32 });
            const wide = self.mb.allocId();
            try self.emitInstFn(Op.f_convert, &.{ self.mb.ty_f32, wide, narrow });
            return .{ .id = wide, .dtype = .f32 };
        }
        const dst = dst_dtype.computeType();
        if (src.dtype == dst) return src;
        const res = self.mb.allocId();
        switch (dst) {
            .f32 => switch (src.dtype) {
                .i32 => try self.emitInstFn(Op.convert_s_to_f, &.{ self.mb.ty_f32, res, src.id }),
                .u32 => try self.emitInstFn(Op.convert_u_to_f, &.{ self.mb.ty_f32, res, src.id }),
                .bool => {
                    const one = try self.mb.constF32(1.0);
                    const zero = try self.mb.constF32(0.0);
                    try self.emitInstFn(Op.select, &.{ self.mb.ty_f32, res, src.id, one, zero });
                },
                else => return error.TypeMismatch,
            },
            .u32 => switch (src.dtype) {
                .f32 => try self.emitInstFn(Op.convert_f_to_u, &.{ self.mb.ty_u32, res, src.id }),
                .i32 => try self.emitInstFn(Op.bitcast, &.{ self.mb.ty_u32, res, src.id }),
                .bool => {
                    const one = try self.mb.constU32(1);
                    const zero = try self.mb.constU32(0);
                    try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, res, src.id, one, zero });
                },
                else => return error.TypeMismatch,
            },
            .i32 => switch (src.dtype) {
                .f32 => try self.emitInstFn(Op.convert_f_to_s, &.{ self.mb.ty_i32, res, src.id }),
                .u32 => try self.emitInstFn(Op.bitcast, &.{ self.mb.ty_i32, res, src.id }),
                .bool => {
                    const one = try self.mb.constI32(1);
                    const zero = try self.mb.constI32(0);
                    try self.emitInstFn(Op.select, &.{ self.mb.ty_i32, res, src.id, one, zero });
                },
                else => return error.TypeMismatch,
            },
            .bool => switch (src.dtype) {
                .f32 => try self.emitInstFn(Op.f_unord_not_equal, &.{ self.mb.ty_bool, res, src.id, try self.mb.constF32(0.0) }),
                .u32 => try self.emitInstFn(Op.i_not_equal, &.{ self.mb.ty_bool, res, src.id, try self.mb.constU32(0) }),
                .i32 => try self.emitInstFn(Op.i_not_equal, &.{ self.mb.ty_bool, res, src.id, try self.mb.constI32(0) }),
                else => return error.TypeMismatch,
            },
            .f16 => unreachable,
        }
        return .{ .id = res, .dtype = dst };
    }

    fn emitExpr(self: *FuncEmitter, id: ast.ExprId) ast.ValidationError!SpvVal {
        const e = self.k.exprs[id];
        return switch (e) {
            .param => |pid| blk: {
                const p = self.k.params[pid];
                const raw = try self.loadPushConst(pid);
                if (p.dtype == .f16) {
                    const wide = self.mb.allocId();
                    try self.emitInstFn(Op.f_convert, &.{ self.mb.ty_f32, wide, raw });
                    break :blk .{ .id = wide, .dtype = .f32 };
                }
                if (p.dtype == .bool) {
                    const b = self.mb.allocId();
                    try self.emitInstFn(Op.i_not_equal, &.{ self.mb.ty_bool, b, raw, try self.mb.constU32(0) });
                    break :blk .{ .id = b, .dtype = .bool };
                }
                break :blk .{ .id = raw, .dtype = p.dtype.computeType() };
            },
            .const_f32 => |v| .{ .id = try self.mb.constF32(v), .dtype = .f32 },
            .const_u32 => |v| .{ .id = try self.mb.constU32(v), .dtype = .u32 },
            .const_i32 => |v| .{ .id = try self.mb.constI32(v), .dtype = .i32 },
            .const_bool => |v| .{ .id = try self.mb.constBool(v), .dtype = .bool },
            .var_ref => |vid| blk: {
                const v = self.k.vars[vid];
                const ty = self.mb.typeForCompute(v.dtype);
                const res = self.mb.allocId();
                try self.emitInstFn(Op.load, &.{ ty, res, self.var_ptrs[vid] });
                break :blk .{ .id = res, .dtype = v.dtype };
            },
            .tid => |d| blk: {
                const vec = self.mb.allocId();
                try self.emitInstFn(Op.load, &.{ self.mb.ty_v3u32, vec, self.mb.bi_local_inv_id });
                const comp: u32 = switch (d) {
                    .x => 0,
                    .y => 1,
                    .z => 2,
                };
                const res = self.mb.allocId();
                try self.emitInstFn(Op.composite_extract, &.{ self.mb.ty_u32, res, vec, comp });
                break :blk .{ .id = res, .dtype = .u32 };
            },
            .block_id => |d| blk: {
                const vec = self.mb.allocId();
                try self.emitInstFn(Op.load, &.{ self.mb.ty_v3u32, vec, self.mb.bi_workgroup_id });
                const comp: u32 = switch (d) {
                    .x => 0,
                    .y => 1,
                    .z => 2,
                };
                const res = self.mb.allocId();
                try self.emitInstFn(Op.composite_extract, &.{ self.mb.ty_u32, res, vec, comp });
                break :blk .{ .id = res, .dtype = .u32 };
            },
            .lane_id => blk: {
                const res = self.mb.allocId();
                try self.emitInstFn(Op.load, &.{ self.mb.ty_u32, res, self.mb.bi_subgroup_local_id });
                break :blk .{ .id = res, .dtype = .u32 };
            },
            .wave_id => blk: {
                const res = self.mb.allocId();
                try self.emitInstFn(Op.load, &.{ self.mb.ty_u32, res, self.mb.bi_subgroup_id });
                break :blk .{ .id = res, .dtype = .u32 };
            },
            .load_global => |lg| blk: {
                const pb = self.param_bindings[lg.param];
                const ptr = try self.globalElemPtr(lg.param, lg.index);
                const mem_mask: u32 = MemAccess.aligned | switch (lg.cache_policy) {
                    .cached => @as(u32, 0),
                    .nontemporal, .dlc => MemAccess.nontemporal,
                };
                const elem_ty = self.mb.typeForStorage(pb.dtype);
                const raw = self.mb.allocId();
                try self.emitInstFn(Op.load, &.{ elem_ty, raw, ptr, mem_mask, pb.elem_bytes });
                if (pb.dtype == .f16) {
                    const wide = self.mb.allocId();
                    try self.emitInstFn(Op.f_convert, &.{ self.mb.ty_f32, wide, raw });
                    break :blk .{ .id = wide, .dtype = .f32 };
                }
                break :blk .{ .id = raw, .dtype = pb.dtype.computeType() };
            },
            .load_lds => |ll| blk: {
                const lb = self.lds_bindings[ll.lds];
                const out_dtype = lb.dtype.computeType();
                const out_ty = self.mb.typeForCompute(out_dtype);
                const idx_u32 = try self.emitToU32Index(ll.index);
                if (self.emitIsConstInBounds(ll.index, lb.count)) {
                    const ptr = self.mb.allocId();
                    try self.emitInstFn(Op.access_chain, &.{ lb.elem_ptr_ty, ptr, lb.var_id, idx_u32 });
                    const raw = self.mb.allocId();
                    try self.emitInstFn(Op.load, &.{ lb.elem_ty, raw, ptr });
                    if (lb.dtype == .f16) {
                        const wide = self.mb.allocId();
                        try self.emitInstFn(Op.f_convert, &.{ self.mb.ty_f32, wide, raw });
                        break :blk .{ .id = wide, .dtype = .f32 };
                    }
                    break :blk .{ .id = raw, .dtype = out_dtype };
                }
                // Bounds-safe LDS load: use a Function temp + SelectionMerge block.
                // Zero-init fallback avoids OpPhi predecessor fragility when nested inside other CF.
                const tmp_ptr = self.mb.allocId();
                const tmp_ptr_ty = try self.mb.ptrType(Storage.function, out_ty);
                // Insert tmp variable in entry block? Wait: emit into funcs at the start of entry!
                // Even cleaner: hoist via a helper that keeps an OpVariable array? Let's splice in place
                // safely by adding the Function temp to a tracked list? Wait — we already emitted
                // OpVariable at entry; so use `OpSelectionMerge`? NO: SPIR-V strictly requires
                // ALL OpVariable (Function) in the entry block. So pre-allocate LDS load temps OR
                // use `OpSelect` with clamped index `min(idx, count - 1)` + mask `in_bounds ? loaded : 0`!
                _ = tmp_ptr;
                _ = tmp_ptr_ty;
                const count_c = try self.mb.constU32(lb.count);
                const max_idx_c = try self.mb.constU32(lb.count - 1);
                const in_bounds = self.mb.allocId();
                try self.emitInstFn(Op.u_less_than, &.{ self.mb.ty_bool, in_bounds, idx_u32, count_c });
                const safe_idx = self.mb.allocId();
                try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, safe_idx, in_bounds, idx_u32, max_idx_c });
                const ptr = self.mb.allocId();
                try self.emitInstFn(Op.access_chain, &.{ lb.elem_ptr_ty, ptr, lb.var_id, safe_idx });
                const raw = self.mb.allocId();
                try self.emitInstFn(Op.load, &.{ lb.elem_ty, raw, ptr });
                const val = if (lb.dtype == .f16) w: {
                    const wide = self.mb.allocId();
                    try self.emitInstFn(Op.f_convert, &.{ self.mb.ty_f32, wide, raw });
                    break :w wide;
                } else raw;
                const zero = try self.emitZero(out_dtype);
                const guarded = self.mb.allocId();
                try self.emitInstFn(Op.select, &.{ out_ty, guarded, in_bounds, val, zero });
                break :blk .{ .id = guarded, .dtype = out_dtype };
            },
            .wave_sum => |inner| blk: {
                const v = try self.emitExpr(inner);
                const scope_c = try self.mb.constU32(Scope.subgroup);
                const res = self.mb.allocId();
                try self.emitInstFn(Op.group_non_uniform_f_add, &.{
                    self.mb.ty_f32,
                    res,
                    scope_c,
                    GroupOp.reduce,
                    v.id,
                });
                break :blk .{ .id = res, .dtype = .f32 };
            },
            .wave_max => |inner| blk: {
                const v = try self.emitExpr(inner);
                const scope_c = try self.mb.constU32(Scope.subgroup);
                const res = self.mb.allocId();
                try self.emitInstFn(Op.group_non_uniform_f_max, &.{
                    self.mb.ty_f32,
                    res,
                    scope_c,
                    GroupOp.reduce,
                    v.id,
                });
                break :blk .{ .id = res, .dtype = .f32 };
            },
            .lane_shuffle_xor => |sh| blk: {
                const v = try self.emitExpr(sh.value);
                const ty = self.mb.typeForCompute(v.dtype);
                const scope_c = try self.mb.constU32(Scope.subgroup);
                const mask_c = try self.mb.constU32(sh.mask);
                const res = self.mb.allocId();
                try self.emitInstFn(Op.group_non_uniform_shuffle_xor, &.{
                    ty,
                    res,
                    scope_c,
                    v.id,
                    mask_c,
                });
                break :blk .{ .id = res, .dtype = v.dtype };
            },
            .fma => |f| blk: {
                const a = try self.emitExpr(f.a);
                const b = try self.emitExpr(f.b);
                const c = try self.emitExpr(f.c);
                const res = self.mb.allocId();
                try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_f32, res, self.mb.glsl_id, Glsl.fma, a.id, b.id, c.id });
                break :blk .{ .id = res, .dtype = .f32 };
            },
            .rsqrt => |inner| blk: {
                const v = try self.emitExpr(inner);
                const res = self.mb.allocId();
                try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_f32, res, self.mb.glsl_id, Glsl.inverse_sqrt, v.id });
                break :blk .{ .id = res, .dtype = .f32 };
            },
            .exp => |inner| blk: {
                const v = try self.emitExpr(inner);
                break :blk .{ .id = try self.emitExp(v.id), .dtype = .f32 };
            },
            .sigmoid => |inner| blk: {
                const v = try self.emitExpr(inner);
                break :blk .{ .id = try self.emitSigmoid(v.id), .dtype = .f32 };
            },
            .silu => |inner| blk: {
                const v = try self.emitExpr(inner);
                const s = try self.emitSigmoid(v.id);
                const res = self.mb.allocId();
                try self.emitInstFn(Op.f_mul, &.{ self.mb.ty_f32, res, v.id, s });
                break :blk .{ .id = res, .dtype = .f32 };
            },
            .tanh => |inner| blk: {
                const v = try self.emitExpr(inner);
                const res = self.mb.allocId();
                try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_f32, res, self.mb.glsl_id, Glsl.tanh, v.id });
                break :blk .{ .id = res, .dtype = .f32 };
            },
            .cos => |inner| blk: {
                const v = try self.emitExpr(inner);
                const res = self.mb.allocId();
                try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_f32, res, self.mb.glsl_id, Glsl.cos, v.id });
                break :blk .{ .id = res, .dtype = .f32 };
            },
            .sin => |inner| blk: {
                const v = try self.emitExpr(inner);
                const res = self.mb.allocId();
                try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_f32, res, self.mb.glsl_id, Glsl.sin, v.id });
                break :blk .{ .id = res, .dtype = .f32 };
            },
            .neg => |inner| blk: {
                const v = try self.emitExpr(inner);
                const res = self.mb.allocId();
                switch (v.dtype) {
                    .f32 => try self.emitInstFn(Op.f_negate, &.{ self.mb.ty_f32, res, v.id }),
                    .i32 => try self.emitInstFn(Op.s_negate, &.{ self.mb.ty_i32, res, v.id }),
                    else => return error.TypeMismatch,
                }
                break :blk .{ .id = res, .dtype = v.dtype };
            },
            .cast => |c| try self.emitCast(try self.emitExpr(c.value), c.dtype),
            .bin => |b| blk: {
                // Short-circuit && and || via structured selection + OpPhi so RHS
                // (e.g., guarded global/LDS loads) executes only when needed.
                if (b.op == .logical_and or b.op == .logical_or) {
                    const l = try self.emitExpr(b.lhs);
                    const lhs_end_blk = self.current_block;
                    const rhs_lbl = self.mb.allocId();
                    const merge_lbl = self.mb.allocId();
                    try self.emitInstFn(Op.selection_merge, &.{ merge_lbl, 0 });
                    if (b.op == .logical_and) {
                        try self.emitInstFn(Op.branch_conditional, &.{ l.id, rhs_lbl, merge_lbl });
                    } else {
                        try self.emitInstFn(Op.branch_conditional, &.{ l.id, merge_lbl, rhs_lbl });
                    }
                    try self.emitLabel(rhs_lbl);
                    const r = try self.emitExpr(b.rhs);
                    const rhs_end_blk = self.current_block;
                    try self.emitInstFn(Op.branch, &.{merge_lbl});
                    try self.emitLabel(merge_lbl);
                    const short_val = try self.mb.constBool(b.op == .logical_or);
                    const res = self.mb.allocId();
                    try self.emitInstFn(Op.phi, &.{ self.mb.ty_bool, res, short_val, lhs_end_blk, r.id, rhs_end_blk });
                    break :blk .{ .id = res, .dtype = .bool };
                }

                const l = try self.emitExpr(b.lhs);
                const r = try self.emitExpr(b.rhs);
                const res_dtype: ast.DType = switch (b.op) {
                    .eq, .ne, .lt, .le, .gt, .ge => .bool,
                    else => l.dtype,
                };
                const res_ty = self.mb.typeForCompute(res_dtype);
                const op: u16 = switch (b.op) {
                    .add => if (l.dtype == .f32) Op.f_add else Op.i_add,
                    .sub => if (l.dtype == .f32) Op.f_sub else Op.i_sub,
                    .mul => if (l.dtype == .f32) Op.f_mul else Op.i_mul,
                    .div => switch (l.dtype) {
                        .f32 => Op.f_div,
                        .u32 => Op.u_div,
                        .i32 => Op.s_div,
                        else => return error.TypeMismatch,
                    },
                    .mod => switch (l.dtype) {
                        .u32 => Op.u_mod,
                        .i32 => Op.s_rem,
                        else => return error.TypeMismatch,
                    },
                    .bit_and => Op.bitwise_and,
                    .bit_or => Op.bitwise_or,
                    .bit_xor => Op.bitwise_xor,
                    .shl => Op.shift_left_logical,
                    .shr => if (l.dtype == .u32) Op.shift_right_logical else Op.shift_right_arithmetic,
                    .eq => switch (l.dtype) {
                        .f32 => Op.f_ord_equal,
                        .bool => Op.logical_equal,
                        .u32, .i32 => Op.i_equal,
                        .f16 => return error.TypeMismatch,
                    },
                    // IEEE 754: NaN != x must evaluate to true (matches HIP/Metal).
                    .ne => switch (l.dtype) {
                        .f32 => Op.f_unord_not_equal,
                        .bool => Op.logical_not_equal,
                        .u32, .i32 => Op.i_not_equal,
                        .f16 => return error.TypeMismatch,
                    },
                    .lt => switch (l.dtype) {
                        .f32 => Op.f_ord_less_than,
                        .u32 => Op.u_less_than,
                        .i32 => Op.s_less_than,
                        else => return error.TypeMismatch,
                    },
                    .le => switch (l.dtype) {
                        .f32 => Op.f_ord_less_than_equal,
                        .u32 => Op.u_less_than_equal,
                        .i32 => Op.s_less_than_equal,
                        else => return error.TypeMismatch,
                    },
                    .gt => switch (l.dtype) {
                        .f32 => Op.f_ord_greater_than,
                        .u32 => Op.u_greater_than,
                        .i32 => Op.s_greater_than,
                        else => return error.TypeMismatch,
                    },
                    .ge => switch (l.dtype) {
                        .f32 => Op.f_ord_greater_than_equal,
                        .u32 => Op.u_greater_than_equal,
                        .i32 => Op.s_greater_than_equal,
                        else => return error.TypeMismatch,
                    },
                    .logical_and, .logical_or => unreachable,
                };
                const res = self.mb.allocId();
                try self.emitInstFn(op, &.{ res_ty, res, l.id, r.id });
                break :blk .{ .id = res, .dtype = res_dtype };
            },
        };
    }

    fn emitStmts(self: *FuncEmitter, stmts: []const ast.StmtId) ast.ValidationError!void {
        for (stmts) |sid| {
            switch (self.k.stmts[sid]) {
                .decl_var => |dv| {
                    const v = try self.emitExpr(dv.init);
                    try self.emitInstFn(Op.store, &.{ self.var_ptrs[dv.var_id], v.id });
                },
                .assign => |asg| {
                    const v = try self.emitExpr(asg.value);
                    try self.emitInstFn(Op.store, &.{ self.var_ptrs[asg.var_id], v.id });
                },
                .store_global => |sg| {
                    const pb = self.param_bindings[sg.param];
                    const ptr = try self.globalElemPtr(sg.param, sg.index);
                    const val = try self.emitExpr(sg.value);
                    const store_val = if (pb.dtype == .f16) narrow: {
                        const n = self.mb.allocId();
                        try self.emitInstFn(Op.f_convert, &.{ self.mb.ty_f16, n, val.id });
                        break :narrow n;
                    } else val.id;
                    const mem_mask: u32 = MemAccess.aligned | switch (sg.cache_policy) {
                        .cached => @as(u32, 0),
                        .nontemporal, .dlc => MemAccess.nontemporal,
                    };
                    try self.emitInstFn(Op.store, &.{ ptr, store_val, mem_mask, pb.elem_bytes });
                },
                .store_lds => |sl| {
                    const lb = self.lds_bindings[sl.lds];
                    const idx_u32 = try self.emitToU32Index(sl.index);
                    const val = try self.emitExpr(sl.value);
                    const store_val = if (lb.dtype == .f16) narrow: {
                        const n = self.mb.allocId();
                        try self.emitInstFn(Op.f_convert, &.{ self.mb.ty_f16, n, val.id });
                        break :narrow n;
                    } else val.id;

                    if (self.emitIsConstInBounds(sl.index, lb.count)) {
                        const ptr = self.mb.allocId();
                        try self.emitInstFn(Op.access_chain, &.{ lb.elem_ptr_ty, ptr, lb.var_id, idx_u32 });
                        try self.emitInstFn(Op.store, &.{ ptr, store_val });
                    } else {
                        const count_c = try self.mb.constU32(lb.count);
                        const in_bounds = self.mb.allocId();
                        try self.emitInstFn(Op.u_less_than, &.{ self.mb.ty_bool, in_bounds, idx_u32, count_c });
                        const then_lbl = self.mb.allocId();
                        const merge_lbl = self.mb.allocId();
                        try self.emitInstFn(Op.selection_merge, &.{ merge_lbl, 0 });
                        try self.emitInstFn(Op.branch_conditional, &.{ in_bounds, then_lbl, merge_lbl });
                        try self.emitLabel(then_lbl);
                        const ptr = self.mb.allocId();
                        try self.emitInstFn(Op.access_chain, &.{ lb.elem_ptr_ty, ptr, lb.var_id, idx_u32 });
                        try self.emitInstFn(Op.store, &.{ ptr, store_val });
                        try self.emitInstFn(Op.branch, &.{merge_lbl});
                        try self.emitLabel(merge_lbl);
                    }
                },
                .barrier => {
                    const wg_scope = try self.mb.constU32(Scope.workgroup);
                    const sem = try self.mb.constU32(MemSem.acquire_release_workgroup);
                    try self.emitInstFn(Op.control_barrier, &.{ wg_scope, wg_scope, sem });
                },
                .loop => |lp| {
                    const iv_decl = self.k.vars[lp.iter_var];
                    const iv_ptr = self.var_ptrs[lp.iter_var];
                    const iv_ty = self.mb.typeForCompute(iv_decl.dtype);
                    const lt_op: u16 = if (iv_decl.dtype == .u32) Op.u_less_than else Op.s_less_than;

                    const start_v = try self.emitExpr(lp.start);
                    const stop_v = try self.emitExpr(lp.stop);
                    const step_v = try self.emitExpr(lp.step);
                    try self.emitInstFn(Op.store, &.{ iv_ptr, start_v.id });

                    const stop_u32 = if (iv_decl.dtype == .u32) stop_v.id else cast_s: {
                        const c = self.mb.allocId();
                        try self.emitInstFn(Op.bitcast, &.{ self.mb.ty_u32, c, stop_v.id });
                        break :cast_s c;
                    };
                    const step_u32 = if (iv_decl.dtype == .u32) step_v.id else cast_st: {
                        const c = self.mb.allocId();
                        try self.emitInstFn(Op.bitcast, &.{ self.mb.ty_u32, c, step_v.id });
                        break :cast_st c;
                    };

                    const header_lbl = self.mb.allocId();
                    const body_lbl = self.mb.allocId();
                    const cont_lbl = self.mb.allocId();
                    const merge_lbl = self.mb.allocId();

                    try self.emitInstFn(Op.branch, &.{header_lbl});
                    try self.emitLabel(header_lbl);
                    const cur_h = self.mb.allocId();
                    try self.emitInstFn(Op.load, &.{ iv_ty, cur_h, iv_ptr });
                    const cond = self.mb.allocId();
                    try self.emitInstFn(lt_op, &.{ self.mb.ty_bool, cond, cur_h, stop_v.id });
                    // SPIR-V requires OpLoopMerge immediately before OpBranch/OpBranchConditional.
                    try self.emitInstFn(Op.loop_merge, &.{ merge_lbl, cont_lbl, 0 });
                    try self.emitInstFn(Op.branch_conditional, &.{ cond, body_lbl, merge_lbl });

                    try self.emitLabel(body_lbl);
                    try self.emitStmts(lp.body);
                    // Overflow-safe exit check matching emit_hip / emit_metal:
                    // if ((uint32_t)stop - (uint32_t)i <= (uint32_t)step) break;
                    const cur_b = self.mb.allocId();
                    try self.emitInstFn(Op.load, &.{ iv_ty, cur_b, iv_ptr });
                    const cur_u32 = if (iv_decl.dtype == .u32) cur_b else cast_c: {
                        const c = self.mb.allocId();
                        try self.emitInstFn(Op.bitcast, &.{ self.mb.ty_u32, c, cur_b });
                        break :cast_c c;
                    };
                    const rem = self.mb.allocId();
                    try self.emitInstFn(Op.i_sub, &.{ self.mb.ty_u32, rem, stop_u32, cur_u32 });
                    const done = self.mb.allocId();
                    try self.emitInstFn(Op.u_less_than_equal, &.{ self.mb.ty_bool, done, rem, step_u32 });
                    try self.emitInstFn(Op.branch_conditional, &.{ done, merge_lbl, cont_lbl });

                    try self.emitLabel(cont_lbl);
                    const cur_c = self.mb.allocId();
                    try self.emitInstFn(Op.load, &.{ iv_ty, cur_c, iv_ptr });
                    const next_i = self.mb.allocId();
                    try self.emitInstFn(Op.i_add, &.{ iv_ty, next_i, cur_c, step_v.id });
                    try self.emitInstFn(Op.store, &.{ iv_ptr, next_i });
                    try self.emitInstFn(Op.branch, &.{header_lbl});

                    try self.emitLabel(merge_lbl);
                },
                .if_stmt => |ifs| {
                    const cond = try self.emitExpr(ifs.cond);
                    const then_lbl = self.mb.allocId();
                    const merge_lbl = self.mb.allocId();
                    if (ifs.else_body.len == 0) {
                        try self.emitInstFn(Op.selection_merge, &.{ merge_lbl, 0 });
                        try self.emitInstFn(Op.branch_conditional, &.{ cond.id, then_lbl, merge_lbl });
                        try self.emitLabel(then_lbl);
                        try self.emitStmts(ifs.then_body);
                        try self.emitInstFn(Op.branch, &.{merge_lbl});
                    } else {
                        const else_lbl = self.mb.allocId();
                        try self.emitInstFn(Op.selection_merge, &.{ merge_lbl, 0 });
                        try self.emitInstFn(Op.branch_conditional, &.{ cond.id, then_lbl, else_lbl });
                        try self.emitLabel(then_lbl);
                        try self.emitStmts(ifs.then_body);
                        try self.emitInstFn(Op.branch, &.{merge_lbl});
                        try self.emitLabel(else_lbl);
                        try self.emitStmts(ifs.else_body);
                        try self.emitInstFn(Op.branch, &.{merge_lbl});
                    }
                    try self.emitLabel(merge_lbl);
                },
            }
        }
    }
};

/// Emit a standalone, deterministic SPIR-V 1.6 binary module for a single kernel.
pub fn emitKernel(k: *const ast.Kernel, allocator: std.mem.Allocator) ![]u8 {
    var mb = try ModuleBuilder.init(allocator, k[0..1]);
    defer mb.deinit();
    try mb.emitKernelFunc(k);
    return try mb.finish();
}

/// Emit a deterministic multi-entry-point SPIR-V 1.6 binary module for all kernels.
pub fn emitModule(kernels: []const ast.Kernel, allocator: std.mem.Allocator) ![]u8 {
    var mb = try ModuleBuilder.init(allocator, kernels);
    defer mb.deinit();
    for (kernels) |*k| {
        try mb.emitKernelFunc(k);
    }
    return try mb.finish();
}

pub const SpirvValidationError = error{
    InvalidLength,
    InvalidMagic,
    InvalidVersion,
    InvalidBound,
    InvalidInstructionLength,
    IdOutOfBounds,
    InvalidSectionOrder,
    MissingRequiredCapability,
    MissingRequiredExtension,
    InvalidMemoryModel,
    MissingEntryPoint,
    MissingLocalSize,
    InvalidLoopMergePlacement,
    UnbalancedFunction,
    UnbalancedBlock,
    InvalidTerminator,
    CodeOutsideFunction,
    CodeOutsideBlock,
};

pub const ValidationInfo = struct {
    word_count: usize,
    bound: u32,
    entry_points: u32,
    capabilities: u32,
    has_local_size: bool,
    has_float16_cap: bool,
    has_f16_type: bool,
    has_group_non_uniform_cap: bool,
    has_group_non_uniform_arithmetic_cap: bool,
    has_group_non_uniform_shuffle_cap: bool,
    has_physical_storage_buffer_ext: bool,
    has_16bit_storage_ext: bool,
    has_storage_buffer_16bit_access: bool,
    has_storage_push_constant_16: bool,
    has_nontemporal: bool,
    has_group_non_uniform_fadd: bool,
    has_group_non_uniform_fmax: bool,
    has_group_non_uniform_shuffle_xor: bool,
    has_control_barrier: bool,
};

fn readStr(words: []const u32, buf: []u8) []const u8 {
    var len: usize = 0;
    for (words) |w| {
        var bi: usize = 0;
        while (bi < 4) : (bi += 1) {
            const b: u8 = @truncate(w >> @intCast(bi * 8));
            if (b == 0) return buf[0..len];
            if (len < buf.len) {
                buf[len] = b;
                len += 1;
            }
        }
    }
    return buf[0..len];
}

fn sectionOf(opcode: u16) ?u8 {
    return switch (opcode) {
        Op.capability => 1,
        Op.extension => 2,
        Op.ext_inst_import => 3,
        Op.memory_model => 4,
        Op.entry_point => 5,
        Op.execution_mode => 6,
        Op.name, Op.member_name => 7,
        Op.decorate, Op.member_decorate => 8,
        Op.type_void,
        Op.type_bool,
        Op.type_int,
        Op.type_float,
        Op.type_vector,
        Op.type_array,
        Op.type_struct,
        Op.type_pointer,
        Op.type_function,
        Op.constant_true,
        Op.constant_false,
        Op.constant,
        => 9,
        Op.variable => null, // Global (section 9) or Function (section 10).
        Op.function, Op.function_end => 10,
        else => 10,
    };
}

fn isTerminator(opcode: u16) bool {
    return switch (opcode) {
        Op.branch,
        Op.branch_conditional,
        Op.switch_op,
        Op.kill,
        Op.ret,
        Op.ret_value,
        Op.unreachable_op,
        Op.terminate_invocation,
        => true,
        else => false,
    };
}

fn checkId(id: u32, bound: u32) SpirvValidationError!void {
    if (id == 0 or id >= bound) return error.IdOutOfBounds;
}

/// Built-in structural SPIR-V 1.6 validator (zero external dependencies).
pub fn validateSpirv(bytes: []const u8) SpirvValidationError!ValidationInfo {
    if (bytes.len < 20 or (bytes.len % 4) != 0) return error.InvalidLength;
    const total_words = bytes.len / 4;
    const magic = std.mem.readInt(u32, bytes[0..4], .little);
    const version = std.mem.readInt(u32, bytes[4..8], .little);
    const bound = std.mem.readInt(u32, bytes[12..16], .little);

    if (magic != spirv_magic) return error.InvalidMagic;
    if (version != spirv_version_1_6) return error.InvalidVersion;
    if (bound <= 1) return error.InvalidBound;

    var info = ValidationInfo{
        .word_count = total_words,
        .bound = bound,
        .entry_points = 0,
        .capabilities = 0,
        .has_local_size = false,
        .has_float16_cap = false,
        .has_f16_type = false,
        .has_group_non_uniform_cap = false,
        .has_group_non_uniform_arithmetic_cap = false,
        .has_group_non_uniform_shuffle_cap = false,
        .has_physical_storage_buffer_ext = false,
        .has_16bit_storage_ext = false,
        .has_storage_buffer_16bit_access = false,
        .has_storage_push_constant_16 = false,
        .has_nontemporal = false,
        .has_group_non_uniform_fadd = false,
        .has_group_non_uniform_fmax = false,
        .has_group_non_uniform_shuffle_xor = false,
        .has_control_barrier = false,
    };

    var has_shader = false;
    var has_f16 = false;
    var has_i64 = false;
    var has_psb_addr = false;
    var has_gnu = false;
    var has_gnu_arith = false;
    var has_gnu_shuffle = false;
    var needs_gnu = false;
    var needs_gnu_arith = false;
    var needs_gnu_shuffle = false;
    var has_psb64_mem_model = false;
    var f16_ty_id: u32 = 0;
    var needs_sb16 = false;
    var needs_pc16 = false;
    var f16_structs: [64]u32 = undefined;
    var f16_structs_len: usize = 0;
    var local_size_modes: u32 = 0;

    var section: u8 = 0;
    var in_func = false;
    var in_block = false;
    var prev_was_loop_merge = false;
    var str_buf: [128]u8 = undefined;

    var pos: usize = 5;
    while (pos < total_words) {
        const head = std.mem.readInt(u32, bytes[pos * 4 ..][0..4], .little);
        const wc: usize = @intCast(head >> 16);
        const opcode: u16 = @intCast(head & 0xFFFF);
        if (wc == 0 or pos + wc > total_words) return error.InvalidInstructionLength;

        // Read operands as slices of little-endian words (up to wc - 1).
        const ops_len = wc - 1;
        const op0: u32 = if (ops_len >= 1) std.mem.readInt(u32, bytes[(pos + 1) * 4 ..][0..4], .little) else 0;
        const op1: u32 = if (ops_len >= 2) std.mem.readInt(u32, bytes[(pos + 2) * 4 ..][0..4], .little) else 0;
        const op2: u32 = if (ops_len >= 3) std.mem.readInt(u32, bytes[(pos + 3) * 4 ..][0..4], .little) else 0;
        const op3: u32 = if (ops_len >= 4) std.mem.readInt(u32, bytes[(pos + 4) * 4 ..][0..4], .little) else 0;
        const op4: u32 = if (ops_len >= 5) std.mem.readInt(u32, bytes[(pos + 5) * 4 ..][0..4], .little) else 0;

        // Section ordering check.
        const inst_sec: u8 = sectionOf(opcode) orelse if (in_func) 10 else 9;
        if (inst_sec < section) return error.InvalidSectionOrder;
        section = inst_sec;

        // OpLoopMerge must immediately precede OpBranch or OpBranchConditional.
        if (prev_was_loop_merge) {
            if (opcode != Op.branch and opcode != Op.branch_conditional) {
                return error.InvalidLoopMergePlacement;
            }
            prev_was_loop_merge = false;
        }

        switch (opcode) {
            Op.capability => {
                if (ops_len != 1) return error.InvalidInstructionLength;
                info.capabilities += 1;
                switch (op0) {
                    Cap.shader => has_shader = true,
                    Cap.float16 => {
                        has_f16 = true;
                        info.has_float16_cap = true;
                    },
                    Cap.int64 => has_i64 = true,
                    Cap.physical_storage_buffer_addresses => has_psb_addr = true,
                    Cap.group_non_uniform => {
                        has_gnu = true;
                        info.has_group_non_uniform_cap = true;
                    },
                    Cap.group_non_uniform_arithmetic => {
                        has_gnu_arith = true;
                        info.has_group_non_uniform_arithmetic_cap = true;
                    },
                    Cap.group_non_uniform_shuffle => {
                        has_gnu_shuffle = true;
                        info.has_group_non_uniform_shuffle_cap = true;
                    },
                    Cap.storage_buffer_16bit_access => info.has_storage_buffer_16bit_access = true,
                    Cap.storage_push_constant_16 => info.has_storage_push_constant_16 = true,
                    else => {},
                }
            },
            Op.extension => {
                var tmp_words: [32]u32 = undefined;
                const copy_n = @min(ops_len, tmp_words.len);
                var wi: usize = 0;
                while (wi < copy_n) : (wi += 1) {
                    tmp_words[wi] = std.mem.readInt(u32, bytes[(pos + 1 + wi) * 4 ..][0..4], .little);
                }
                const ext_name = readStr(tmp_words[0..copy_n], &str_buf);
                if (std.mem.eql(u8, ext_name, spv_ext_psb)) {
                    info.has_physical_storage_buffer_ext = true;
                } else if (std.mem.eql(u8, ext_name, spv_ext_16bit_storage)) {
                    info.has_16bit_storage_ext = true;
                }
            },
            Op.ext_inst_import => {
                if (ops_len < 2) return error.InvalidInstructionLength;
                try checkId(op0, bound);
            },
            Op.memory_model => {
                if (ops_len != 2) return error.InvalidInstructionLength;
                if (op0 == AddrModel.physical_storage_buffer_64) {
                    has_psb64_mem_model = true;
                }
            },
            Op.entry_point => {
                if (ops_len < 3) return error.InvalidInstructionLength;
                try checkId(op1, bound);
                if (op0 == ExecModel.gl_compute) {
                    info.entry_points += 1;
                }
            },
            Op.execution_mode => {
                if (ops_len < 2) return error.InvalidInstructionLength;
                try checkId(op0, bound);
                if (op1 == ExecMode.local_size and ops_len == 5) {
                    local_size_modes += 1;
                    info.has_local_size = true;
                }
            },
            Op.decorate => {
                if (ops_len >= 2) {
                    try checkId(op0, bound);
                    if (op1 == Dec.built_in and ops_len >= 3 and (op2 == BuiltIn.subgroup_id or op2 == BuiltIn.subgroup_local_invocation_id)) {
                        needs_gnu = true;
                    }
                }
            },
            Op.type_float => {
                if (ops_len >= 2) {
                    try checkId(op0, bound);
                    if (op1 == 16) {
                        f16_ty_id = op0;
                        info.has_f16_type = true;
                    }
                }
            },
            Op.type_struct => {
                if (ops_len >= 1) {
                    try checkId(op0, bound);
                    if (f16_ty_id != 0 and f16_structs_len < f16_structs.len) {
                        var mi: usize = 1;
                        while (mi < ops_len) : (mi += 1) {
                            const mid = std.mem.readInt(u32, bytes[(pos + 1 + mi) * 4 ..][0..4], .little);
                            if (mid == f16_ty_id) {
                                f16_structs[f16_structs_len] = op0;
                                f16_structs_len += 1;
                                break;
                            }
                        }
                    }
                }
            },
            Op.type_pointer => {
                if (ops_len == 3) {
                    try checkId(op0, bound);
                    try checkId(op2, bound);
                    if (f16_ty_id != 0 and op1 == Storage.physical_storage_buffer and op2 == f16_ty_id) {
                        needs_sb16 = true;
                    } else if (op1 == Storage.push_constant) {
                        if (op2 == f16_ty_id and f16_ty_id != 0) {
                            needs_pc16 = true;
                        } else {
                            for (f16_structs[0..f16_structs_len]) |sid| {
                                if (op2 == sid) {
                                    needs_pc16 = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            },
            Op.function => {
                if (in_func or in_block) return error.UnbalancedFunction;
                if (ops_len != 4) return error.InvalidInstructionLength;
                try checkId(op0, bound);
                try checkId(op1, bound);
                try checkId(op3, bound);
                in_func = true;
                in_block = false;
            },
            Op.function_end => {
                if (!in_func or in_block) return error.UnbalancedFunction;
                if (ops_len != 0) return error.InvalidInstructionLength;
                in_func = false;
            },
            Op.label => {
                if (!in_func) return error.CodeOutsideFunction;
                if (in_block) return error.UnbalancedBlock;
                if (ops_len != 1) return error.InvalidInstructionLength;
                try checkId(op0, bound);
                in_block = true;
            },
            Op.load => {
                if (!in_func or !in_block) return error.CodeOutsideBlock;
                if (ops_len < 3) return error.InvalidInstructionLength;
                try checkId(op0, bound);
                try checkId(op1, bound);
                try checkId(op2, bound);
                if (ops_len >= 4 and (op3 & MemAccess.nontemporal) != 0) {
                    info.has_nontemporal = true;
                }
            },
            Op.store => {
                if (!in_func or !in_block) return error.CodeOutsideBlock;
                if (ops_len < 2) return error.InvalidInstructionLength;
                try checkId(op0, bound);
                try checkId(op1, bound);
                if (ops_len >= 3 and (op2 & MemAccess.nontemporal) != 0) {
                    info.has_nontemporal = true;
                }
            },
            Op.group_non_uniform_f_add => {
                if (!in_func or !in_block) return error.CodeOutsideBlock;
                if (ops_len < 5) return error.InvalidInstructionLength;
                try checkId(op0, bound);
                try checkId(op1, bound);
                try checkId(op2, bound);
                try checkId(op4, bound);
                needs_gnu = true;
                needs_gnu_arith = true;
                info.has_group_non_uniform_fadd = true;
            },
            Op.group_non_uniform_f_max => {
                if (!in_func or !in_block) return error.CodeOutsideBlock;
                if (ops_len < 5) return error.InvalidInstructionLength;
                try checkId(op0, bound);
                try checkId(op1, bound);
                try checkId(op2, bound);
                try checkId(op4, bound);
                needs_gnu = true;
                needs_gnu_arith = true;
                info.has_group_non_uniform_fmax = true;
            },
            Op.group_non_uniform_shuffle_xor => {
                if (!in_func or !in_block) return error.CodeOutsideBlock;
                if (ops_len != 5) return error.InvalidInstructionLength;
                try checkId(op0, bound);
                try checkId(op1, bound);
                try checkId(op2, bound);
                try checkId(op3, bound);
                try checkId(op4, bound);
                needs_gnu = true;
                needs_gnu_shuffle = true;
                info.has_group_non_uniform_shuffle_xor = true;
            },
            Op.control_barrier => {
                if (!in_func or !in_block) return error.CodeOutsideBlock;
                if (ops_len != 3) return error.InvalidInstructionLength;
                try checkId(op0, bound);
                try checkId(op1, bound);
                try checkId(op2, bound);
                info.has_control_barrier = true;
            },
            else => {
                if (inst_sec == 10 and opcode != Op.variable) {
                    if (!in_func) return error.CodeOutsideFunction;
                    if (!in_block) return error.CodeOutsideBlock;
                }
                if (opcode == Op.loop_merge) {
                    if (ops_len < 3) return error.InvalidInstructionLength;
                    try checkId(op0, bound);
                    try checkId(op1, bound);
                    prev_was_loop_merge = true;
                } else if (isTerminator(opcode)) {
                    if (!in_block) return error.InvalidTerminator;
                    if (opcode == Op.branch) {
                        if (ops_len != 1) return error.InvalidInstructionLength;
                        try checkId(op0, bound);
                    } else if (opcode == Op.branch_conditional) {
                        if (ops_len < 3) return error.InvalidInstructionLength;
                        try checkId(op0, bound);
                        try checkId(op1, bound);
                        try checkId(op2, bound);
                    }
                    in_block = false;
                }
            },
        }
        pos += wc;
    }

    if (in_func or in_block) return error.UnbalancedFunction;
    if (!has_shader or !has_i64 or !has_psb_addr) {
        return error.MissingRequiredCapability;
    }
    if (needs_gnu and !has_gnu) return error.MissingRequiredCapability;
    if (needs_gnu_arith and !has_gnu_arith) return error.MissingRequiredCapability;
    if (needs_gnu_shuffle and !has_gnu_shuffle) return error.MissingRequiredCapability;
    if (f16_ty_id != 0 and !has_f16) return error.MissingRequiredCapability;
    if (!info.has_physical_storage_buffer_ext) return error.MissingRequiredExtension;
    if (needs_sb16) {
        if (!info.has_storage_buffer_16bit_access) return error.MissingRequiredCapability;
        if (!info.has_16bit_storage_ext) return error.MissingRequiredExtension;
    }
    if (needs_pc16) {
        if (!info.has_storage_push_constant_16) return error.MissingRequiredCapability;
        if (!info.has_16bit_storage_ext) return error.MissingRequiredExtension;
    }
    if (!has_psb64_mem_model) return error.InvalidMemoryModel;
    if (info.entry_points == 0) return error.MissingEntryPoint;
    if (local_size_modes < info.entry_points) return error.MissingLocalSize;

    return info;
}
