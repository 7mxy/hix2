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
pub const spv_ext_int_dot = "SPV_KHR_integer_dot_product";
pub const spv_ext_coop_mat = "SPV_KHR_cooperative_matrix";
pub const spv_ext_vulkan_mm = "SPV_KHR_vulkan_memory_model";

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
    const composite_construct: u16 = 80;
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
    const logical_and: u16 = 167;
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
    const bit_field_s_extract: u16 = 202;
    const bit_field_u_extract: u16 = 203;

    const control_barrier: u16 = 224;
    const atomic_i_add: u16 = 234;
    const atomic_s_min: u16 = 236;
    const atomic_u_min: u16 = 237;
    const atomic_s_max: u16 = 238;
    const atomic_u_max: u16 = 239;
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
    const s_dot: u16 = 4450;
    const type_coop_matrix_khr: u16 = 4456;
    const coop_matrix_load_khr: u16 = 4457;
    const coop_matrix_store_khr: u16 = 4458;
    const coop_matrix_mul_add_khr: u16 = 4459;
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
    const vulkan_memory_model: u32 = 5345;
    const vulkan_memory_model_device_scope: u32 = 5346;
    const physical_storage_buffer_addresses: u32 = 5347;
    const dot_product_input_4x8_bit_packed: u32 = 6018;
    const dot_product: u32 = 6019;
    const cooperative_matrix_khr: u32 = 6022;
};

const CoopMatUse = struct {
    const matrix_a: u32 = 0;
    const matrix_b: u32 = 1;
    const accumulator: u32 = 2;
};

const CoopMatLayout = struct {
    const row_major: u32 = 0;
};

const AddrModel = struct {
    const physical_storage_buffer_64: u32 = 5348;
};

const MemModel = struct {
    const glsl450: u32 = 1;
    const vulkan: u32 = 3;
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
    const device: u32 = 1;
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
    const u_min: u32 = 38;
    const fma: u32 = 50;
    const unpack_half_2x16: u32 = 62;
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
    need_vec4_u32: bool = false,
    need_vec4_f32: bool = false,
    need_dot4_i8: bool = false,
    need_dot2_f16: bool = false,
    need_coop_mat: bool = false,
    need_atomic_device: bool = false,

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
            .load_global_vec4 => |lg| {
                if (lg.param < k.params.len) {
                    if (k.params[lg.param].dtype == .f32) self.need_vec4_f32 = true else self.need_vec4_u32 = true;
                }
                self.scanExpr(k, lg.index, visited);
            },
            .vec4_extract => |ve| self.scanExpr(k, ve.value, visited),
            .vec4_pack => |vp| {
                const ty = k.exprType(vp.x) catch .u32;
                if (ty == .f32) self.need_vec4_f32 = true else self.need_vec4_u32 = true;
                self.scanExpr(k, vp.x, visited);
                self.scanExpr(k, vp.y, visited);
                self.scanExpr(k, vp.z, visited);
                self.scanExpr(k, vp.w, visited);
            },
            .load_lds => |ll| self.scanExpr(k, ll.index, visited),
            .atomic_global => |ag| {
                self.need_atomic_device = true;
                self.scanExpr(k, ag.index, visited);
                self.scanExpr(k, ag.value, visited);
            },
            .atomic_lds => |al| {
                self.scanExpr(k, al.index, visited);
                self.scanExpr(k, al.value, visited);
            },
            .dot4_i8 => |d4| {
                self.need_dot4_i8 = true;
                self.scanExpr(k, d4.a, visited);
                self.scanExpr(k, d4.b, visited);
                self.scanExpr(k, d4.acc, visited);
            },
            .dot2_f16 => |d2| {
                self.need_dot2_f16 = true;
                self.scanExpr(k, d2.a, visited);
                self.scanExpr(k, d2.b, visited);
                self.scanExpr(k, d2.acc, visited);
            },
            .bfe_u32 => |b| {
                self.scanExpr(k, b.value, visited);
                self.scanExpr(k, b.offset, visited);
                self.scanExpr(k, b.bits, visited);
            },
            .bfe_i32 => |b| {
                self.scanExpr(k, b.value, visited);
                self.scanExpr(k, b.offset, visited);
                self.scanExpr(k, b.bits, visited);
            },
            .byte_perm => |bp| {
                self.scanExpr(k, bp.a, visited);
                self.scanExpr(k, bp.b, visited);
                self.scanExpr(k, bp.sel, visited);
            },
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
                .store_global_vec4 => |sg| {
                    if (sg.param < k.params.len) {
                        if (k.params[sg.param].dtype == .f32) self.need_vec4_f32 = true else self.need_vec4_u32 = true;
                    }
                    self.scanExpr(k, sg.index, visited);
                    self.scanExpr(k, sg.value, visited);
                },
                .store_lds => |sl| {
                    self.scanExpr(k, sl.index, visited);
                    self.scanExpr(k, sl.value, visited);
                },
                .wmma_16x16_f16 => |wm| {
                    self.need_coop_mat = true;
                    self.need_f16 = true;
                    self.scanExpr(k, wm.a_off, visited);
                    self.scanExpr(k, wm.a_stride, visited);
                    self.scanExpr(k, wm.b_off, visited);
                    self.scanExpr(k, wm.b_stride, visited);
                    self.scanExpr(k, wm.c_off, visited);
                    self.scanExpr(k, wm.c_stride, visited);
                    self.scanExpr(k, wm.out_off, visited);
                    self.scanExpr(k, wm.out_stride, visited);
                },
                .fwht_128 => |fw| {
                    self.lane_id = true;
                    self.need_gnu = true;
                    self.need_gnu_shuffle = true;
                    self.scanExpr(k, fw.offset, visited);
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
            if (v.dtype == .vec4_u32) self.need_vec4_u32 = true;
            if (v.dtype == .vec4_f32) self.need_vec4_f32 = true;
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
    ty_v2f32: u32 = 0,
    ty_v3u32: u32 = 0,
    ty_v4u32: u32 = 0,
    ty_v4f32: u32 = 0,
    ty_coop_a_16x16_f16: u32 = 0,
    ty_coop_b_16x16_f16: u32 = 0,
    ty_coop_c_16x16_f32: u32 = 0,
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
        if (mod_usage.need_dot4_i8) {
            try emitInst(&mb.caps, allocator, Op.capability, &.{Cap.dot_product});
            try emitInst(&mb.caps, allocator, Op.capability, &.{Cap.dot_product_input_4x8_bit_packed});
        }
        if (mod_usage.need_coop_mat) {
            try emitInst(&mb.caps, allocator, Op.capability, &.{Cap.vulkan_memory_model});
            if (mod_usage.need_atomic_device) {
                try emitInst(&mb.caps, allocator, Op.capability, &.{Cap.vulkan_memory_model_device_scope});
            }
            try emitInst(&mb.caps, allocator, Op.capability, &.{Cap.cooperative_matrix_khr});
        }
        try emitInstWithStr(&mb.exts, allocator, Op.extension, &.{}, spv_ext_psb, &.{});
        if (mod_usage.need_sb16 or mod_usage.need_pc16) {
            try emitInstWithStr(&mb.exts, allocator, Op.extension, &.{}, spv_ext_16bit_storage, &.{});
        }
        if (mod_usage.need_dot4_i8) {
            try emitInstWithStr(&mb.exts, allocator, Op.extension, &.{}, spv_ext_int_dot, &.{});
        }
        if (mod_usage.need_coop_mat) {
            try emitInstWithStr(&mb.exts, allocator, Op.extension, &.{}, spv_ext_vulkan_mm, &.{});
            try emitInstWithStr(&mb.exts, allocator, Op.extension, &.{}, spv_ext_coop_mat, &.{});
        }

        mb.glsl_id = mb.allocId();
        try emitInstWithStr(&mb.ext_imports, allocator, Op.ext_inst_import, &.{mb.glsl_id}, "GLSL.std.450", &.{});

        try emitInst(&mb.mem_model, allocator, Op.memory_model, &.{
            AddrModel.physical_storage_buffer_64,
            if (mod_usage.need_coop_mat) MemModel.vulkan else MemModel.glsl450,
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
        if (mod_usage.need_dot2_f16) {
            mb.ty_v2f32 = mb.allocId();
            try emitInst(&mb.types_globals, allocator, Op.type_vector, &.{ mb.ty_v2f32, mb.ty_f32, 2 });
        }
        mb.ty_v3u32 = mb.allocId();
        try emitInst(&mb.types_globals, allocator, Op.type_vector, &.{ mb.ty_v3u32, mb.ty_u32, 3 });
        if (mod_usage.need_vec4_u32) {
            mb.ty_v4u32 = mb.allocId();
            try emitInst(&mb.types_globals, allocator, Op.type_vector, &.{ mb.ty_v4u32, mb.ty_u32, 4 });
        }
        if (mod_usage.need_vec4_f32) {
            mb.ty_v4f32 = mb.allocId();
            try emitInst(&mb.types_globals, allocator, Op.type_vector, &.{ mb.ty_v4f32, mb.ty_f32, 4 });
        }
        if (mod_usage.need_coop_mat) {
            const c_scope_sg = try mb.constU32(Scope.subgroup);
            const c_16 = try mb.constU32(16);
            const c_use_a = try mb.constU32(CoopMatUse.matrix_a);
            const c_use_b = try mb.constU32(CoopMatUse.matrix_b);
            const c_use_c = try mb.constU32(CoopMatUse.accumulator);
            mb.ty_coop_a_16x16_f16 = mb.allocId();
            try emitInst(&mb.types_globals, allocator, Op.type_coop_matrix_khr, &.{ mb.ty_coop_a_16x16_f16, mb.ty_f16, c_scope_sg, c_16, c_16, c_use_a });
            mb.ty_coop_b_16x16_f16 = mb.allocId();
            try emitInst(&mb.types_globals, allocator, Op.type_coop_matrix_khr, &.{ mb.ty_coop_b_16x16_f16, mb.ty_f16, c_scope_sg, c_16, c_16, c_use_b });
            mb.ty_coop_c_16x16_f32 = mb.allocId();
            try emitInst(&mb.types_globals, allocator, Op.type_coop_matrix_khr, &.{ mb.ty_coop_c_16x16_f32, mb.ty_f32, c_scope_sg, c_16, c_16, c_use_c });
        }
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
            .vec4_u32 => self.ty_v4u32,
            .vec4_f32 => self.ty_v4f32,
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
            .vec4_u32 => self.ty_v4u32,
            .vec4_f32 => self.ty_v4f32,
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
                    .vec4_u32, .vec4_f32 => 16,
                };
                if (p.kind == .scalar) {
                    const storage_ty: u32 = switch (p.dtype) {
                        .f16 => self.ty_f16,
                        .f32 => self.ty_f32,
                        .u32, .bool => self.ty_u32,
                        .i32 => self.ty_i32,
                        .vec4_u32, .vec4_f32 => return error.InvalidParamType,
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
        const atomic_lds_tmps = try self.allocator.alloc(u32, k.exprs.len);
        defer self.allocator.free(atomic_lds_tmps);
        @memset(atomic_lds_tmps, 0);

        var fn_emitter = FuncEmitter{
            .mb = self,
            .k = k,
            .pc_var_id = pc_var_id,
            .param_bindings = param_bindings,
            .lds_bindings = lds_bindings,
            .var_ptrs = try self.allocator.alloc(u32, k.vars.len),
            .atomic_lds_tmps = atomic_lds_tmps,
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
        for (k.exprs, 0..) |e, idx| {
            switch (e) {
                .atomic_lds => |al| {
                    if (al.lds >= k.lds.len) return error.LdsOutOfBounds;
                    const val_ty = self.typeForCompute(k.lds[al.lds].dtype);
                    const ptr_ty = try self.ptrType(Storage.function, val_ty);
                    const tmp_id = self.allocId();
                    try emitInst(&self.funcs, self.allocator, Op.variable, &.{ ptr_ty, tmp_id, Storage.function });
                    atomic_lds_tmps[idx] = tmp_id;
                },
                else => {},
            }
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
    atomic_lds_tmps: []const u32,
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

    fn globalVec4Ptr(self: *FuncEmitter, pid: ast.ParamId, index: ast.ExprId, vec_ty: u32) !u32 {
        const base_u64 = try self.loadPushConst(pid);
        const idx_u32 = try self.emitToU32Index(index);
        const idx_u64 = self.mb.allocId();
        try self.emitInstFn(Op.u_convert, &.{ self.mb.ty_u64, idx_u64, idx_u32 });
        const stride = try self.mb.constU64(16);
        const byte_off = self.mb.allocId();
        try self.emitInstFn(Op.i_mul, &.{ self.mb.ty_u64, byte_off, idx_u64, stride });
        const addr = self.mb.allocId();
        try self.emitInstFn(Op.i_add, &.{ self.mb.ty_u64, addr, base_u64, byte_off });
        const vptr_ty = try self.mb.ptrType(Storage.physical_storage_buffer, vec_ty);
        const ptr = self.mb.allocId();
        try self.emitInstFn(Op.convert_u_to_ptr, &.{ vptr_ty, ptr, addr });
        return ptr;
    }

    fn emitAtomicOp(self: *FuncEmitter, op: ast.AtomicOp, dtype: ast.DType, ptr: u32, scope: u32, val_id: u32) !u32 {
        const res_ty = self.mb.typeForCompute(dtype);
        const scope_c = try self.mb.constU32(scope);
        const sem_c = try self.mb.constU32(0); // Relaxed
        const opcode: u16 = switch (op) {
            .add => Op.atomic_i_add,
            .min => if (dtype == .i32) Op.atomic_s_min else Op.atomic_u_min,
            .max => if (dtype == .i32) Op.atomic_s_max else Op.atomic_u_max,
        };
        const res = self.mb.allocId();
        try self.emitInstFn(opcode, &.{ res_ty, res, ptr, scope_c, sem_c, val_id });
        return res;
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
            .f16, .vec4_u32, .vec4_f32 => unreachable,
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
            .f16, .vec4_u32, .vec4_f32 => unreachable,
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
            .load_global_vec4 => |lg| blk: {
                const pb = self.param_bindings[lg.param];
                const vdtype: ast.DType = if (pb.dtype == .f32) .vec4_f32 else .vec4_u32;
                const vec_ty = self.mb.typeForCompute(vdtype);
                const ptr = try self.globalVec4Ptr(lg.param, lg.index, vec_ty);
                const mem_mask: u32 = MemAccess.aligned | switch (lg.cache_policy) {
                    .cached => @as(u32, 0),
                    .nontemporal, .dlc => MemAccess.nontemporal,
                };
                const raw = self.mb.allocId();
                try self.emitInstFn(Op.load, &.{ vec_ty, raw, ptr, mem_mask, 16 });
                break :blk .{ .id = raw, .dtype = vdtype };
            },
            .vec4_extract => |ve| blk: {
                const v = try self.emitExpr(ve.value);
                const elem_dtype = v.dtype.scalarElemType();
                const elem_ty = self.mb.typeForCompute(elem_dtype);
                const res = self.mb.allocId();
                try self.emitInstFn(Op.composite_extract, &.{ elem_ty, res, v.id, ve.lane });
                break :blk .{ .id = res, .dtype = elem_dtype };
            },
            .vec4_pack => |vp| blk: {
                const vx = try self.emitExpr(vp.x);
                const vy = try self.emitExpr(vp.y);
                const vz = try self.emitExpr(vp.z);
                const vw = try self.emitExpr(vp.w);
                const vdtype = vx.dtype.vec4Type() orelse return error.TypeMismatch;
                const vec_ty = self.mb.typeForCompute(vdtype);
                const res = self.mb.allocId();
                try self.emitInstFn(Op.composite_construct, &.{ vec_ty, res, vx.id, vy.id, vz.id, vw.id });
                break :blk .{ .id = res, .dtype = vdtype };
            },
            .atomic_global => |ag| blk: {
                const pb = self.param_bindings[ag.param];
                const ptr = try self.globalElemPtr(ag.param, ag.index);
                const v = try self.emitExpr(ag.value);
                const res = try self.emitAtomicOp(ag.op, pb.dtype, ptr, Scope.device, v.id);
                break :blk .{ .id = res, .dtype = pb.dtype };
            },
            .atomic_lds => |al| blk: {
                const lb = self.lds_bindings[al.lds];
                const idx_u32 = try self.emitToU32Index(al.index);
                const v = try self.emitExpr(al.value);
                if (self.emitIsConstInBounds(al.index, lb.count)) {
                    const ptr = self.mb.allocId();
                    try self.emitInstFn(Op.access_chain, &.{ lb.elem_ptr_ty, ptr, lb.var_id, idx_u32 });
                    const res = try self.emitAtomicOp(al.op, lb.dtype, ptr, Scope.workgroup, v.id);
                    break :blk .{ .id = res, .dtype = lb.dtype };
                }
                const tmp_ptr = self.atomic_lds_tmps[id];
                const zero = try self.emitZero(lb.dtype);
                try self.emitInstFn(Op.store, &.{ tmp_ptr, zero });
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
                const old_v = try self.emitAtomicOp(al.op, lb.dtype, ptr, Scope.workgroup, v.id);
                try self.emitInstFn(Op.store, &.{ tmp_ptr, old_v });
                try self.emitInstFn(Op.branch, &.{merge_lbl});
                try self.emitLabel(merge_lbl);
                const res = self.mb.allocId();
                try self.emitInstFn(Op.load, &.{ lb.elem_ty, res, tmp_ptr });
                break :blk .{ .id = res, .dtype = lb.dtype };
            },
            .dot4_i8 => |d4| blk: {
                const a = try self.emitExpr(d4.a);
                const b = try self.emitExpr(d4.b);
                const acc = try self.emitExpr(d4.acc);
                const dot = self.mb.allocId();
                // PackedVectorFormat4x8Bit = literal 0
                try self.emitInstFn(Op.s_dot, &.{ self.mb.ty_i32, dot, a.id, b.id, 0 });
                const res = self.mb.allocId();
                try self.emitInstFn(Op.i_add, &.{ self.mb.ty_i32, res, acc.id, dot });
                break :blk .{ .id = res, .dtype = .i32 };
            },
            .dot2_f16 => |d2| blk: {
                const a = try self.emitExpr(d2.a);
                const b = try self.emitExpr(d2.b);
                const acc = try self.emitExpr(d2.acc);
                const av = self.mb.allocId();
                try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_v2f32, av, self.mb.glsl_id, Glsl.unpack_half_2x16, a.id });
                const bv = self.mb.allocId();
                try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_v2f32, bv, self.mb.glsl_id, Glsl.unpack_half_2x16, b.id });
                const a0 = self.mb.allocId();
                try self.emitInstFn(Op.composite_extract, &.{ self.mb.ty_f32, a0, av, 0 });
                const a1 = self.mb.allocId();
                try self.emitInstFn(Op.composite_extract, &.{ self.mb.ty_f32, a1, av, 1 });
                const b0 = self.mb.allocId();
                try self.emitInstFn(Op.composite_extract, &.{ self.mb.ty_f32, b0, bv, 0 });
                const b1 = self.mb.allocId();
                try self.emitInstFn(Op.composite_extract, &.{ self.mb.ty_f32, b1, bv, 1 });
                const t0 = self.mb.allocId();
                try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_f32, t0, self.mb.glsl_id, Glsl.fma, a0, b0, acc.id });
                const res = self.mb.allocId();
                try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_f32, res, self.mb.glsl_id, Glsl.fma, a1, b1, t0 });
                break :blk .{ .id = res, .dtype = .f32 };
            },
            .bfe_u32 => |b| blk: {
                const val = try self.emitExpr(b.value);
                const off = try self.emitExpr(b.offset);
                const bits = try self.emitExpr(b.bits);
                const c0 = try self.mb.constU32(0);
                const c31 = try self.mb.constU32(31);
                const c32 = try self.mb.constU32(32);
                const off_ge = self.mb.allocId();
                try self.emitInstFn(Op.u_greater_than_equal, &.{ self.mb.ty_bool, off_ge, off.id, c32 });
                const bits_z = self.mb.allocId();
                try self.emitInstFn(Op.i_equal, &.{ self.mb.ty_bool, bits_z, bits.id, c0 });
                const out_z = self.mb.allocId();
                try self.emitInstFn(Op.select, &.{ self.mb.ty_bool, out_z, off_ge, try self.mb.constBool(true), bits_z });
                const safe_off = self.mb.allocId();
                try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_u32, safe_off, self.mb.glsl_id, Glsl.u_min, off.id, c31 });
                const rem = self.mb.allocId();
                try self.emitInstFn(Op.i_sub, &.{ self.mb.ty_u32, rem, c32, safe_off });
                const safe_bits = self.mb.allocId();
                try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_u32, safe_bits, self.mb.glsl_id, Glsl.u_min, bits.id, rem });
                const raw = self.mb.allocId();
                try self.emitInstFn(Op.bit_field_u_extract, &.{ self.mb.ty_u32, raw, val.id, safe_off, safe_bits });
                const res = self.mb.allocId();
                try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, res, out_z, c0, raw });
                break :blk .{ .id = res, .dtype = .u32 };
            },
            .bfe_i32 => |b| blk: {
                const val = try self.emitExpr(b.value);
                const off = try self.emitExpr(b.offset);
                const bits = try self.emitExpr(b.bits);
                const c0u = try self.mb.constU32(0);
                const c0i = try self.mb.constI32(0);
                const c31 = try self.mb.constU32(31);
                const c32 = try self.mb.constU32(32);
                const off_ge = self.mb.allocId();
                try self.emitInstFn(Op.u_greater_than_equal, &.{ self.mb.ty_bool, off_ge, off.id, c32 });
                const bits_z = self.mb.allocId();
                try self.emitInstFn(Op.i_equal, &.{ self.mb.ty_bool, bits_z, bits.id, c0u });
                const out_z = self.mb.allocId();
                try self.emitInstFn(Op.select, &.{ self.mb.ty_bool, out_z, off_ge, try self.mb.constBool(true), bits_z });
                const safe_off = self.mb.allocId();
                try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_u32, safe_off, self.mb.glsl_id, Glsl.u_min, off.id, c31 });
                const rem = self.mb.allocId();
                try self.emitInstFn(Op.i_sub, &.{ self.mb.ty_u32, rem, c32, safe_off });
                const safe_bits = self.mb.allocId();
                try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_u32, safe_bits, self.mb.glsl_id, Glsl.u_min, bits.id, rem });
                const raw = self.mb.allocId();
                try self.emitInstFn(Op.bit_field_s_extract, &.{ self.mb.ty_i32, raw, val.id, safe_off, safe_bits });
                const res = self.mb.allocId();
                try self.emitInstFn(Op.select, &.{ self.mb.ty_i32, res, out_z, c0i, raw });
                break :blk .{ .id = res, .dtype = .i32 };
            },
            .byte_perm => |bp| blk: {
                const a = try self.emitExpr(bp.a);
                const b = try self.emitExpr(bp.b);
                const sel = try self.emitExpr(bp.sel);
                const c0 = try self.mb.constU32(0);
                const c3 = try self.mb.constU32(3);
                const c4 = try self.mb.constU32(4);
                const c8 = try self.mb.constU32(8);
                const c9 = try self.mb.constU32(9);
                const c10 = try self.mb.constU32(10);
                const c11 = try self.mb.constU32(11);
                const c12 = try self.mb.constU32(12);
                const c15_bit = try self.mb.constU32(0x0000_8000);
                const c31_bit = try self.mb.constU32(0x8000_0000);
                const c255 = try self.mb.constU32(0xFF);
                var acc: u32 = c0;
                var bi: u32 = 0;
                while (bi < 4) : (bi += 1) {
                    const sel_sh = try self.mb.constU32(bi * 8);
                    const s_shifted = self.mb.allocId();
                    try self.emitInstFn(Op.shift_right_logical, &.{ self.mb.ty_u32, s_shifted, sel.id, sel_sh });
                    const s = self.mb.allocId();
                    try self.emitInstFn(Op.bitwise_and, &.{ self.mb.ty_u32, s, s_shifted, c255 });

                    // Base extraction for selectors 0..7 (0..3 from b, 4..7 from a).
                    const from_b = self.mb.allocId();
                    try self.emitInstFn(Op.u_less_than, &.{ self.mb.ty_bool, from_b, s, c4 });
                    const src = self.mb.allocId();
                    try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, src, from_b, b.id, a.id });
                    const lane = self.mb.allocId();
                    try self.emitInstFn(Op.bitwise_and, &.{ self.mb.ty_u32, lane, s, c3 });
                    const bit_sh = self.mb.allocId();
                    try self.emitInstFn(Op.i_mul, &.{ self.mb.ty_u32, bit_sh, lane, c8 });
                    const w_sh = self.mb.allocId();
                    try self.emitInstFn(Op.shift_right_logical, &.{ self.mb.ty_u32, w_sh, src, bit_sh });
                    const reg_byte = self.mb.allocId();
                    try self.emitInstFn(Op.bitwise_and, &.{ self.mb.ty_u32, reg_byte, w_sh, c255 });

                    // Sign-extend selectors 8..11 (b[1], b[3], a[1], a[3]), 12 -> 0x00, >=13 -> 0xFF.
                    const b1_m = self.mb.allocId();
                    try self.emitInstFn(Op.bitwise_and, &.{ self.mb.ty_u32, b1_m, b.id, c15_bit });
                    const b1_n = self.mb.allocId();
                    try self.emitInstFn(Op.i_not_equal, &.{ self.mb.ty_bool, b1_n, b1_m, c0 });
                    const b1_sx = self.mb.allocId();
                    try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, b1_sx, b1_n, c255, c0 });

                    const b3_m = self.mb.allocId();
                    try self.emitInstFn(Op.bitwise_and, &.{ self.mb.ty_u32, b3_m, b.id, c31_bit });
                    const b3_n = self.mb.allocId();
                    try self.emitInstFn(Op.i_not_equal, &.{ self.mb.ty_bool, b3_n, b3_m, c0 });
                    const b3_sx = self.mb.allocId();
                    try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, b3_sx, b3_n, c255, c0 });

                    const a1_m = self.mb.allocId();
                    try self.emitInstFn(Op.bitwise_and, &.{ self.mb.ty_u32, a1_m, a.id, c15_bit });
                    const a1_n = self.mb.allocId();
                    try self.emitInstFn(Op.i_not_equal, &.{ self.mb.ty_bool, a1_n, a1_m, c0 });
                    const a1_sx = self.mb.allocId();
                    try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, a1_sx, a1_n, c255, c0 });

                    const a3_m = self.mb.allocId();
                    try self.emitInstFn(Op.bitwise_and, &.{ self.mb.ty_u32, a3_m, a.id, c31_bit });
                    const a3_n = self.mb.allocId();
                    try self.emitInstFn(Op.i_not_equal, &.{ self.mb.ty_bool, a3_n, a3_m, c0 });
                    const a3_sx = self.mb.allocId();
                    try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, a3_sx, a3_n, c255, c0 });

                    var byte_v = c255; // >= 13 -> 0xFF
                    const is_12 = self.mb.allocId();
                    try self.emitInstFn(Op.i_equal, &.{ self.mb.ty_bool, is_12, s, c12 });
                    const v12 = self.mb.allocId();
                    try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, v12, is_12, c0, byte_v });
                    byte_v = v12;

                    const is_11 = self.mb.allocId();
                    try self.emitInstFn(Op.i_equal, &.{ self.mb.ty_bool, is_11, s, c11 });
                    const v11 = self.mb.allocId();
                    try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, v11, is_11, a3_sx, byte_v });
                    byte_v = v11;

                    const is_10 = self.mb.allocId();
                    try self.emitInstFn(Op.i_equal, &.{ self.mb.ty_bool, is_10, s, c10 });
                    const v10 = self.mb.allocId();
                    try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, v10, is_10, a1_sx, byte_v });
                    byte_v = v10;

                    const is_9 = self.mb.allocId();
                    try self.emitInstFn(Op.i_equal, &.{ self.mb.ty_bool, is_9, s, c9 });
                    const v9 = self.mb.allocId();
                    try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, v9, is_9, b3_sx, byte_v });
                    byte_v = v9;

                    const is_8 = self.mb.allocId();
                    try self.emitInstFn(Op.i_equal, &.{ self.mb.ty_bool, is_8, s, c8 });
                    const v8 = self.mb.allocId();
                    try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, v8, is_8, b1_sx, byte_v });
                    byte_v = v8;

                    const is_reg = self.mb.allocId();
                    try self.emitInstFn(Op.u_less_than, &.{ self.mb.ty_bool, is_reg, s, c8 });
                    const final_byte = self.mb.allocId();
                    try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, final_byte, is_reg, reg_byte, byte_v });

                    const placed = if (bi == 0) final_byte else shl_b: {
                        const p = self.mb.allocId();
                        try self.emitInstFn(Op.shift_left_logical, &.{ self.mb.ty_u32, p, final_byte, sel_sh });
                        break :shl_b p;
                    };
                    if (bi == 0) {
                        acc = placed;
                    } else {
                        const nxt = self.mb.allocId();
                        try self.emitInstFn(Op.bitwise_or, &.{ self.mb.ty_u32, nxt, acc, placed });
                        acc = nxt;
                    }
                }
                break :blk .{ .id = acc, .dtype = .u32 };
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
                        .f16, .vec4_u32, .vec4_f32 => return error.TypeMismatch,
                    },
                    // IEEE 754: NaN != x must evaluate to true (matches HIP/Metal).
                    .ne => switch (l.dtype) {
                        .f32 => Op.f_unord_not_equal,
                        .bool => Op.logical_not_equal,
                        .u32, .i32 => Op.i_not_equal,
                        .f16, .vec4_u32, .vec4_f32 => return error.TypeMismatch,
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
                .store_global_vec4 => |sg| {
                    const pb = self.param_bindings[sg.param];
                    const vdtype: ast.DType = if (pb.dtype == .f32) .vec4_f32 else .vec4_u32;
                    const vec_ty = self.mb.typeForCompute(vdtype);
                    const ptr = try self.globalVec4Ptr(sg.param, sg.index, vec_ty);
                    const val = try self.emitExpr(sg.value);
                    const mem_mask: u32 = MemAccess.aligned | switch (sg.cache_policy) {
                        .cached => @as(u32, 0),
                        .nontemporal, .dlc => MemAccess.nontemporal,
                    };
                    try self.emitInstFn(Op.store, &.{ ptr, val.id, mem_mask, 16 });
                },
                .wmma_16x16_f16 => |wm| {
                    const a_lb = self.lds_bindings[wm.a_lds];
                    const b_lb = self.lds_bindings[wm.b_lds];
                    const c_lb = self.lds_bindings[wm.c_lds];
                    const o_lb = self.lds_bindings[wm.out_lds];
                    const a_off = try self.emitToU32Index(wm.a_off);
                    const a_str = try self.emitToU32Index(wm.a_stride);
                    const b_off = try self.emitToU32Index(wm.b_off);
                    const b_str = try self.emitToU32Index(wm.b_stride);
                    const c_off = try self.emitToU32Index(wm.c_off);
                    const c_str = try self.emitToU32Index(wm.c_stride);
                    const o_off = try self.emitToU32Index(wm.out_off);
                    const o_str = try self.emitToU32Index(wm.out_stride);
                    const c15 = try self.mb.constU32(15);
                    const c16 = try self.mb.constU32(16);

                    const chk = [_]struct { count: u32, off: u32, str: u32 }{
                        .{ .count = a_lb.count, .off = a_off, .str = a_str },
                        .{ .count = b_lb.count, .off = b_off, .str = b_str },
                        .{ .count = c_lb.count, .off = c_off, .str = c_str },
                        .{ .count = o_lb.count, .off = o_off, .str = o_str },
                    };
                    var all_ok: u32 = 0;
                    for (chk, 0..) |t, ti| {
                        const max_off_c = try self.mb.constU32(t.count - 16);
                        const str_ok = self.mb.allocId();
                        try self.emitInstFn(Op.u_greater_than_equal, &.{ self.mb.ty_bool, str_ok, t.str, c16 });
                        const off_ok = self.mb.allocId();
                        try self.emitInstFn(Op.u_less_than_equal, &.{ self.mb.ty_bool, off_ok, t.off, max_off_c });
                        const rem = self.mb.allocId();
                        try self.emitInstFn(Op.i_sub, &.{ self.mb.ty_u32, rem, max_off_c, t.off });
                        const safe_str = self.mb.allocId();
                        try self.emitInstFn(Op.select, &.{ self.mb.ty_u32, safe_str, str_ok, t.str, c16 });
                        const rows = self.mb.allocId();
                        try self.emitInstFn(Op.u_div, &.{ self.mb.ty_u32, rows, rem, safe_str });
                        const rows_ok = self.mb.allocId();
                        try self.emitInstFn(Op.u_greater_than_equal, &.{ self.mb.ty_bool, rows_ok, rows, c15 });
                        const so_ok = self.mb.allocId();
                        try self.emitInstFn(Op.logical_and, &.{ self.mb.ty_bool, so_ok, str_ok, off_ok });
                        const t_ok = self.mb.allocId();
                        try self.emitInstFn(Op.logical_and, &.{ self.mb.ty_bool, t_ok, so_ok, rows_ok });
                        if (ti == 0) {
                            all_ok = t_ok;
                        } else {
                            const comb = self.mb.allocId();
                            try self.emitInstFn(Op.logical_and, &.{ self.mb.ty_bool, comb, all_ok, t_ok });
                            all_ok = comb;
                        }
                    }

                    const wm_then = self.mb.allocId();
                    const wm_merge = self.mb.allocId();
                    try self.emitInstFn(Op.selection_merge, &.{ wm_merge, 0 });
                    try self.emitInstFn(Op.branch_conditional, &.{ all_ok, wm_then, wm_merge });
                    try self.emitLabel(wm_then);

                    const layout_c = try self.mb.constU32(CoopMatLayout.row_major);
                    const a_ptr = self.mb.allocId();
                    try self.emitInstFn(Op.access_chain, &.{ a_lb.elem_ptr_ty, a_ptr, a_lb.var_id, a_off });
                    const b_ptr = self.mb.allocId();
                    try self.emitInstFn(Op.access_chain, &.{ b_lb.elem_ptr_ty, b_ptr, b_lb.var_id, b_off });
                    const c_ptr = self.mb.allocId();
                    try self.emitInstFn(Op.access_chain, &.{ c_lb.elem_ptr_ty, c_ptr, c_lb.var_id, c_off });
                    const o_ptr = self.mb.allocId();
                    try self.emitInstFn(Op.access_chain, &.{ o_lb.elem_ptr_ty, o_ptr, o_lb.var_id, o_off });

                    const mat_a = self.mb.allocId();
                    try self.emitInstFn(Op.coop_matrix_load_khr, &.{ self.mb.ty_coop_a_16x16_f16, mat_a, a_ptr, layout_c, a_str });
                    const mat_b = self.mb.allocId();
                    try self.emitInstFn(Op.coop_matrix_load_khr, &.{ self.mb.ty_coop_b_16x16_f16, mat_b, b_ptr, layout_c, b_str });
                    const mat_c = self.mb.allocId();
                    try self.emitInstFn(Op.coop_matrix_load_khr, &.{ self.mb.ty_coop_c_16x16_f32, mat_c, c_ptr, layout_c, c_str });
                    const mat_d = self.mb.allocId();
                    try self.emitInstFn(Op.coop_matrix_mul_add_khr, &.{ self.mb.ty_coop_c_16x16_f32, mat_d, mat_a, mat_b, mat_c });
                    try self.emitInstFn(Op.coop_matrix_store_khr, &.{ o_ptr, mat_d, layout_c, o_str });

                    try self.emitInstFn(Op.branch, &.{wm_merge});
                    try self.emitLabel(wm_merge);
                },
                .fwht_128 => |fw| {
                    const lb = self.lds_bindings[fw.lds];
                    const off_u32 = try self.emitToU32Index(fw.offset);
                    const max_fw_off = try self.mb.constU32(lb.count - 128);
                    const fw_ok = self.mb.allocId();
                    try self.emitInstFn(Op.u_less_than_equal, &.{ self.mb.ty_bool, fw_ok, off_u32, max_fw_off });
                    const fw_then = self.mb.allocId();
                    const fw_merge = self.mb.allocId();
                    try self.emitInstFn(Op.selection_merge, &.{ fw_merge, 0 });
                    try self.emitInstFn(Op.branch_conditional, &.{ fw_ok, fw_then, fw_merge });
                    try self.emitLabel(fw_then);

                    const lane = self.mb.allocId();
                    try self.emitInstFn(Op.load, &.{ self.mb.ty_u32, lane, self.mb.bi_subgroup_local_id });
                    const c4 = try self.mb.constU32(4);
                    const lane4 = self.mb.allocId();
                    try self.emitInstFn(Op.i_mul, &.{ self.mb.ty_u32, lane4, lane, c4 });
                    const base = self.mb.allocId();
                    try self.emitInstFn(Op.i_add, &.{ self.mb.ty_u32, base, off_u32, lane4 });

                    var ptrs: [4]u32 = undefined;
                    var xs: [4]u32 = undefined;
                    var ei: u32 = 0;
                    while (ei < 4) : (ei += 1) {
                        const idx_e = if (ei == 0) base else add_e: {
                            const id_e = self.mb.allocId();
                            try self.emitInstFn(Op.i_add, &.{ self.mb.ty_u32, id_e, base, try self.mb.constU32(ei) });
                            break :add_e id_e;
                        };
                        ptrs[ei] = self.mb.allocId();
                        try self.emitInstFn(Op.access_chain, &.{ lb.elem_ptr_ty, ptrs[ei], lb.var_id, idx_e });
                        xs[ei] = self.mb.allocId();
                        try self.emitInstFn(Op.load, &.{ self.mb.ty_f32, xs[ei], ptrs[ei] });
                    }
                    // Intra-lane 4-point butterfly.
                    const a0 = self.mb.allocId();
                    try self.emitInstFn(Op.f_add, &.{ self.mb.ty_f32, a0, xs[0], xs[1] });
                    const a1 = self.mb.allocId();
                    try self.emitInstFn(Op.f_sub, &.{ self.mb.ty_f32, a1, xs[0], xs[1] });
                    const a2 = self.mb.allocId();
                    try self.emitInstFn(Op.f_add, &.{ self.mb.ty_f32, a2, xs[2], xs[3] });
                    const a3 = self.mb.allocId();
                    try self.emitInstFn(Op.f_sub, &.{ self.mb.ty_f32, a3, xs[2], xs[3] });
                    const b0 = self.mb.allocId();
                    try self.emitInstFn(Op.f_add, &.{ self.mb.ty_f32, b0, a0, a2 });
                    const b1 = self.mb.allocId();
                    try self.emitInstFn(Op.f_add, &.{ self.mb.ty_f32, b1, a1, a3 });
                    const b2 = self.mb.allocId();
                    try self.emitInstFn(Op.f_sub, &.{ self.mb.ty_f32, b2, a0, a2 });
                    const b3 = self.mb.allocId();
                    try self.emitInstFn(Op.f_sub, &.{ self.mb.ty_f32, b3, a1, a3 });
                    xs = .{ b0, b1, b2, b3 };

                    // 5 cross-lane butterfly stages across Wave32.
                    const scope_sg = try self.mb.constU32(Scope.subgroup);
                    const c1u = try self.mb.constU32(1);
                    const c0u = try self.mb.constU32(0);
                    const c_pos = try self.mb.constF32(1.0);
                    const c_neg = try self.mb.constF32(-1.0);
                    var s: u5 = 0;
                    while (s < 5) : (s += 1) {
                        const sh_c = try self.mb.constU32(s);
                        const mask_c = try self.mb.constU32(@as(u32, 1) << s);
                        const l_sh = self.mb.allocId();
                        try self.emitInstFn(Op.shift_right_logical, &.{ self.mb.ty_u32, l_sh, lane, sh_c });
                        const bit = self.mb.allocId();
                        try self.emitInstFn(Op.bitwise_and, &.{ self.mb.ty_u32, bit, l_sh, c1u });
                        const is_neg = self.mb.allocId();
                        try self.emitInstFn(Op.i_not_equal, &.{ self.mb.ty_bool, is_neg, bit, c0u });
                        const sign = self.mb.allocId();
                        try self.emitInstFn(Op.select, &.{ self.mb.ty_f32, sign, is_neg, c_neg, c_pos });
                        for (&xs) |*xv| {
                            const peer = self.mb.allocId();
                            try self.emitInstFn(Op.group_non_uniform_shuffle_xor, &.{ self.mb.ty_f32, peer, scope_sg, xv.*, mask_c });
                            const nxt = self.mb.allocId();
                            try self.emitInstFn(Op.ext_inst, &.{ self.mb.ty_f32, nxt, self.mb.glsl_id, Glsl.fma, sign, xv.*, peer });
                            xv.* = nxt;
                        }
                    }
                    for (ptrs, xs) |p, xv| {
                        try self.emitInstFn(Op.store, &.{ p, xv });
                    }
                    try self.emitInstFn(Op.branch, &.{fw_merge});
                    try self.emitLabel(fw_merge);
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
    try k.validate();
    var mb = try ModuleBuilder.init(allocator, k[0..1]);
    defer mb.deinit();
    try mb.emitKernelFunc(k);
    return try mb.finish();
}

/// Emit a deterministic multi-entry-point SPIR-V 1.6 binary module for all kernels.
pub fn emitModule(kernels: []const ast.Kernel, allocator: std.mem.Allocator) ![]u8 {
    for (kernels) |*k| try k.validate();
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
    has_dot_product_cap: bool,
    has_sdot: bool,
    has_coop_matrix_cap: bool,
    has_coop_matrix_mul_add: bool,
    has_atomic_op: bool,
    has_bitfield_extract: bool,
    has_int_dot_ext: bool,
    has_coop_matrix_ext: bool,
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
        Op.type_coop_matrix_khr,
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
        .has_dot_product_cap = false,
        .has_sdot = false,
        .has_coop_matrix_cap = false,
        .has_coop_matrix_mul_add = false,
        .has_atomic_op = false,
        .has_bitfield_extract = false,
        .has_int_dot_ext = false,
        .has_coop_matrix_ext = false,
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
                    Cap.dot_product => info.has_dot_product_cap = true,
                    Cap.cooperative_matrix_khr => info.has_coop_matrix_cap = true,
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
                } else if (std.mem.eql(u8, ext_name, spv_ext_int_dot)) {
                    info.has_int_dot_ext = true;
                } else if (std.mem.eql(u8, ext_name, spv_ext_coop_mat)) {
                    info.has_coop_matrix_ext = true;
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
            Op.s_dot => {
                if (!in_func or !in_block) return error.CodeOutsideBlock;
                if (ops_len < 4) return error.InvalidInstructionLength;
                try checkId(op0, bound);
                try checkId(op1, bound);
                try checkId(op2, bound);
                try checkId(op3, bound);
                info.has_sdot = true;
            },
            Op.coop_matrix_mul_add_khr => {
                if (!in_func or !in_block) return error.CodeOutsideBlock;
                if (ops_len < 5) return error.InvalidInstructionLength;
                try checkId(op0, bound);
                try checkId(op1, bound);
                try checkId(op2, bound);
                try checkId(op3, bound);
                try checkId(op4, bound);
                info.has_coop_matrix_mul_add = true;
            },
            Op.atomic_i_add, Op.atomic_s_min, Op.atomic_u_min, Op.atomic_s_max, Op.atomic_u_max => {
                if (!in_func or !in_block) return error.CodeOutsideBlock;
                if (ops_len != 6) return error.InvalidInstructionLength;
                try checkId(op0, bound);
                try checkId(op1, bound);
                try checkId(op2, bound);
                try checkId(op3, bound);
                try checkId(op4, bound);
                info.has_atomic_op = true;
            },
            Op.bit_field_s_extract, Op.bit_field_u_extract => {
                if (!in_func or !in_block) return error.CodeOutsideBlock;
                if (ops_len != 5) return error.InvalidInstructionLength;
                try checkId(op0, bound);
                try checkId(op1, bound);
                try checkId(op2, bound);
                try checkId(op3, bound);
                try checkId(op4, bound);
                info.has_bitfield_extract = true;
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
    if (info.has_sdot) {
        if (!info.has_dot_product_cap) return error.MissingRequiredCapability;
        if (!info.has_int_dot_ext) return error.MissingRequiredExtension;
    }
    if (info.has_coop_matrix_mul_add) {
        if (!info.has_coop_matrix_cap) return error.MissingRequiredCapability;
        if (!info.has_coop_matrix_ext) return error.MissingRequiredExtension;
    }
    if (!has_psb64_mem_model) return error.InvalidMemoryModel;
    if (info.entry_points == 0) return error.MissingEntryPoint;
    if (local_size_modes < info.entry_points) return error.MissingLocalSize;

    return info;
}
