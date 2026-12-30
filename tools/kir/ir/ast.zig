//! Compact typed Wave32 / SIMD32 Micro-Kernel IR AST and validator.
//!
//! Zero runtime dependencies: this module is build/test-time only and lowers a
//! single kernel definition deterministically to both AMD Wave32 HIP C++
//! (`emit_hip.zig`) and Apple Metal 4 SIMD32 MSL (`emit_metal.zig`).

const std = @import("std");

pub const wave_size: u32 = 32;

pub const DType = enum {
    f16,
    f32,
    i32,
    u32,
    bool,
    vec4_u32,
    vec4_f32,

    /// Compute dtype produced when loading from storage of this dtype.
    /// FP16 buffers widen to FP32 on load and round-to-nearest-even on store.
    pub fn computeType(self: DType) DType {
        return switch (self) {
            .f16 => .f32,
            else => self,
        };
    }

    pub fn isInt(self: DType) bool {
        return self == .i32 or self == .u32;
    }

    pub fn isNumeric(self: DType) bool {
        return self == .f32 or self == .i32 or self == .u32;
    }

    pub fn isVec4(self: DType) bool {
        return self == .vec4_u32 or self == .vec4_f32;
    }

    pub fn vec4Type(self: DType) ?DType {
        return switch (self) {
            .u32 => .vec4_u32,
            .f32 => .vec4_f32,
            else => null,
        };
    }

    pub fn scalarElemType(self: DType) DType {
        return switch (self) {
            .vec4_u32 => .u32,
            .vec4_f32 => .f32,
            else => self,
        };
    }
};

pub const AtomicOp = enum {
    add,
    min,
    max,
};

pub const CachePolicy = enum {
    cached,
    nontemporal,
    dlc,
};

pub const ParamKind = enum {
    scalar,
    ptr_const,
    ptr_mut,
};

pub const Dim = enum {
    x,
    y,
    z,

    pub fn suffix(self: Dim) []const u8 {
        return switch (self) {
            .x => "x",
            .y => "y",
            .z => "z",
        };
    }
};

pub const BinOp = enum {
    add,
    sub,
    mul,
    div,
    mod,
    bit_and,
    bit_or,
    bit_xor,
    shl,
    shr,
    eq,
    ne,
    lt,
    le,
    gt,
    ge,
    logical_and,
    logical_or,

    pub fn symbol(self: BinOp) []const u8 {
        return switch (self) {
            .add => "+",
            .sub => "-",
            .mul => "*",
            .div => "/",
            .mod => "%",
            .bit_and => "&",
            .bit_or => "|",
            .bit_xor => "^",
            .shl => "<<",
            .shr => ">>",
            .eq => "==",
            .ne => "!=",
            .lt => "<",
            .le => "<=",
            .gt => ">",
            .ge => ">=",
            .logical_and => "&&",
            .logical_or => "||",
        };
    }
};

pub const ExprId = u32;
pub const StmtId = u32;
pub const VarId = u32;
pub const ParamId = u32;
pub const LdsId = u32;

pub const Param = struct {
    name: []const u8,
    kind: ParamKind,
    dtype: DType,
};

pub const LdsDecl = struct {
    name: []const u8,
    dtype: DType,
    count: u32,
    /// Optional explicit alignment in bytes (0 = default; else pow2 in [4, 128]).
    align_bytes: u32 = 0,
};

pub const VarDecl = struct {
    name: []const u8,
    dtype: DType,
    is_mut: bool,
    is_loop_iter: bool = false,
};

pub const Expr = union(enum) {
    param: ParamId,
    const_f32: f32,
    const_u32: u32,
    const_i32: i32,
    const_bool: bool,
    var_ref: VarId,
    tid: Dim,
    lane_id: void,
    wave_id: void,
    block_id: Dim,
    load_global: struct {
        param: ParamId,
        index: ExprId,
        cache_policy: CachePolicy,
    },
    load_global_vec4: struct {
        param: ParamId,
        index: ExprId,
        cache_policy: CachePolicy,
    },
    vec4_extract: struct {
        value: ExprId,
        lane: u8,
    },
    vec4_pack: struct {
        x: ExprId,
        y: ExprId,
        z: ExprId,
        w: ExprId,
    },
    load_lds: struct {
        lds: LdsId,
        index: ExprId,
    },
    atomic_global: struct {
        op: AtomicOp,
        param: ParamId,
        index: ExprId,
        value: ExprId,
    },
    atomic_lds: struct {
        op: AtomicOp,
        lds: LdsId,
        index: ExprId,
        value: ExprId,
    },
    dot4_i8: struct {
        a: ExprId,
        b: ExprId,
        acc: ExprId,
    },
    dot2_f16: struct {
        a: ExprId,
        b: ExprId,
        acc: ExprId,
    },
    bfe_u32: struct {
        value: ExprId,
        offset: ExprId,
        bits: ExprId,
    },
    bfe_i32: struct {
        value: ExprId,
        offset: ExprId,
        bits: ExprId,
    },
    byte_perm: struct {
        a: ExprId,
        b: ExprId,
        sel: ExprId,
    },
    wave_sum: ExprId,
    wave_max: ExprId,
    lane_shuffle_xor: struct {
        value: ExprId,
        mask: u32,
    },
    fma: struct {
        a: ExprId,
        b: ExprId,
        c: ExprId,
    },
    rsqrt: ExprId,
    exp: ExprId,
    silu: ExprId,
    sigmoid: ExprId,
    tanh: ExprId,
    cos: ExprId,
    sin: ExprId,
    neg: ExprId,
    cast: struct {
        dtype: DType,
        value: ExprId,
    },
    bin: struct {
        op: BinOp,
        lhs: ExprId,
        rhs: ExprId,
    },
};

pub const Stmt = union(enum) {
    decl_var: struct {
        var_id: VarId,
        init: ExprId,
    },
    assign: struct {
        var_id: VarId,
        value: ExprId,
    },
    store_global: struct {
        param: ParamId,
        index: ExprId,
        value: ExprId,
        cache_policy: CachePolicy,
    },
    store_global_vec4: struct {
        param: ParamId,
        index: ExprId,
        value: ExprId,
        cache_policy: CachePolicy,
    },
    store_lds: struct {
        lds: LdsId,
        index: ExprId,
        value: ExprId,
    },
    wmma_16x16_f16: struct {
        a_lds: LdsId,
        a_off: ExprId,
        a_stride: ExprId,
        b_lds: LdsId,
        b_off: ExprId,
        b_stride: ExprId,
        c_lds: LdsId,
        c_off: ExprId,
        c_stride: ExprId,
        out_lds: LdsId,
        out_off: ExprId,
        out_stride: ExprId,
    },
    fwht_128: struct {
        lds: LdsId,
        offset: ExprId,
    },
    barrier: void,
    loop: struct {
        iter_var: VarId,
        start: ExprId,
        stop: ExprId,
        step: ExprId,
        body: []const StmtId,
    },
    if_stmt: struct {
        cond: ExprId,
        then_body: []const StmtId,
        else_body: []const StmtId,
    },
};

pub const Usage = struct {
    tid: bool = false,
    block_id: bool = false,
    lane_id: bool = false,
    wave_id: bool = false,
    silu: bool = false,
    sigmoid: bool = false,
    tanh: bool = false,
    exp: bool = false,
    rsqrt: bool = false,
    cos_sin: bool = false,
    wave_sum: bool = false,
    wave_max: bool = false,
    lane_shuffle_xor: bool = false,
    barrier: bool = false,
    lds: bool = false,
    nontemporal_load: bool = false,
    dlc_load: bool = false,
    vec4: bool = false,
    dot4_i8: bool = false,
    dot2_f16: bool = false,
    bfe: bool = false,
    byte_perm: bool = false,
    atomic_global: bool = false,
    atomic_lds: bool = false,
    wmma_16x16_f16: bool = false,
    fwht_128: bool = false,
};

pub const Kernel = struct {
    name: []const u8,
    block_threads: u32,
    params: []const Param,
    lds: []const LdsDecl,
    vars: []const VarDecl,
    exprs: []const Expr,
    stmts: []const Stmt,
    body: []const StmtId,

    pub fn deinit(self: *Kernel, allocator: std.mem.Allocator) void {
        for (self.stmts) |st| {
            switch (st) {
                .loop => |lp| allocator.free(lp.body),
                .if_stmt => |ifs| {
                    allocator.free(ifs.then_body);
                    allocator.free(ifs.else_body);
                },
                else => {},
            }
        }
        allocator.free(self.body);
        allocator.free(self.stmts);
        allocator.free(self.exprs);
        allocator.free(self.vars);
        allocator.free(self.lds);
        allocator.free(self.params);
        self.* = undefined;
    }

    pub fn ldsBytes(self: *const Kernel) u32 {
        var total: u32 = 0;
        for (self.lds) |d| {
            const elem_bytes: u32 = switch (d.dtype) {
                .f16 => 2,
                .f32, .i32, .u32 => 4,
                .vec4_u32, .vec4_f32 => 16,
                .bool => 1,
            };
            if (d.align_bytes > 0) {
                total = std.mem.alignForward(u32, total, d.align_bytes);
            }
            total += elem_bytes * d.count;
        }
        return total;
    }

    pub fn computeUsage(self: *const Kernel) Usage {
        var u = Usage{};
        for (self.exprs) |e| {
            switch (e) {
                .tid => u.tid = true,
                .block_id => u.block_id = true,
                .lane_id => u.lane_id = true,
                .wave_id => u.wave_id = true,
                .silu => u.silu = true,
                .sigmoid => u.sigmoid = true,
                .tanh => u.tanh = true,
                .exp => u.exp = true,
                .rsqrt => u.rsqrt = true,
                .cos, .sin => u.cos_sin = true,
                .wave_sum => u.wave_sum = true,
                .wave_max => u.wave_max = true,
                .lane_shuffle_xor => u.lane_shuffle_xor = true,
                .load_lds => u.lds = true,
                .load_global => |lg| switch (lg.cache_policy) {
                    .nontemporal => u.nontemporal_load = true,
                    .dlc => u.dlc_load = true,
                    .cached => {},
                },
                .load_global_vec4 => |lg| {
                    u.vec4 = true;
                    switch (lg.cache_policy) {
                        .nontemporal => u.nontemporal_load = true,
                        .dlc => u.dlc_load = true,
                        .cached => {},
                    }
                },
                .vec4_extract, .vec4_pack => u.vec4 = true,
                .atomic_global => u.atomic_global = true,
                .atomic_lds => {
                    u.atomic_lds = true;
                    u.lds = true;
                },
                .dot4_i8 => u.dot4_i8 = true,
                .dot2_f16 => u.dot2_f16 = true,
                .bfe_u32, .bfe_i32 => u.bfe = true,
                .byte_perm => u.byte_perm = true,
                else => {},
            }
        }
        for (self.stmts) |st| {
            switch (st) {
                .barrier => u.barrier = true,
                .store_lds => u.lds = true,
                .store_global_vec4 => u.vec4 = true,
                .wmma_16x16_f16 => {
                    u.wmma_16x16_f16 = true;
                    u.lds = true;
                },
                .fwht_128 => {
                    u.fwht_128 = true;
                    u.lds = true;
                },
                else => {},
            }
        }
        return u;
    }

    pub fn isParamUsed(self: *const Kernel, param_id: ParamId) bool {
        for (self.exprs) |e| {
            switch (e) {
                .param => |pid| if (pid == param_id) return true,
                .load_global => |lg| if (lg.param == param_id) return true,
                .load_global_vec4 => |lg| if (lg.param == param_id) return true,
                .atomic_global => |ag| if (ag.param == param_id) return true,
                else => {},
            }
        }
        for (self.stmts) |st| {
            switch (st) {
                .store_global => |sg| if (sg.param == param_id) return true,
                .store_global_vec4 => |sg| if (sg.param == param_id) return true,
                else => {},
            }
        }
        return false;
    }

    pub fn isValidIdentifier(name: []const u8) bool {
        if (name.len == 0) return false;
        const c0 = name[0];
        if (!((c0 >= 'a' and c0 <= 'z') or (c0 >= 'A' and c0 <= 'Z') or c0 == '_')) return false;
        for (name[1..]) |c| {
            if (!((c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_')) {
                return false;
            }
        }
        return true;
    }

    pub fn validate(self: *const Kernel) ValidationError!void {
        if (!isValidIdentifier(self.name)) return error.InvalidIdentifier;
        if (self.block_threads < wave_size or self.block_threads > 1024 or (self.block_threads % wave_size) != 0) {
            return error.InvalidBlockThreads;
        }
        for (self.params) |p| {
            if (!isValidIdentifier(p.name)) return error.InvalidIdentifier;
            if (p.kind != .scalar and p.dtype == .bool) return error.InvalidParamType;
            if (p.dtype.isVec4()) return error.InvalidParamType;
        }
        for (self.lds) |d| {
            if (!isValidIdentifier(d.name)) return error.InvalidIdentifier;
            if (d.count == 0) return error.InvalidLdsCount;
            if (d.dtype == .bool or d.dtype.isVec4()) return error.InvalidLdsType;
            if (d.align_bytes != 0 and (d.align_bytes < 4 or d.align_bytes > 128 or (d.align_bytes & (d.align_bytes - 1)) != 0)) {
                return error.InvalidLdsAlignment;
            }
        }
        for (self.vars) |v| {
            if (!isValidIdentifier(v.name)) return error.InvalidIdentifier;
            if (v.dtype == .f16) return error.InvalidVarType;
        }
        // Validate non-finite float constants early.
        for (self.exprs) |e| {
            switch (e) {
                .const_f32 => |v| if (!std.math.isFinite(v)) return error.NonFiniteConstant,
                .lane_shuffle_xor => |sh| {
                    if (!isValidXorMask(sh.mask)) return error.InvalidShuffleMask;
                },
                else => {},
            }
        }
        // Scope-aware statement, expression type, and conservative CTA/wave uniformity check.
        var defined = try std.DynamicBitSet.initEmpty(std.heap.page_allocator, self.vars.len);
        defer defined.deinit();
        var uniform_vars = try std.DynamicBitSet.initEmpty(std.heap.page_allocator, self.vars.len);
        defer uniform_vars.deinit();
        var wave_uniform_vars = try std.DynamicBitSet.initEmpty(std.heap.page_allocator, self.vars.len);
        defer wave_uniform_vars.deinit();
        try self.validateStmts(self.body, &defined, &uniform_vars, &wave_uniform_vars, true, true);
    }

    pub fn exprType(self: *const Kernel, id: ExprId) ValidationError!DType {
        if (id >= self.exprs.len) return error.ExprOutOfBounds;
        return switch (self.exprs[id]) {
            .param => |pid| blk: {
                if (pid >= self.params.len) return error.ParamOutOfBounds;
                if (self.params[pid].kind != .scalar) return error.ExpectedScalarParam;
                break :blk self.params[pid].dtype.computeType();
            },
            .const_f32 => .f32,
            .const_u32 => .u32,
            .const_i32 => .i32,
            .const_bool => .bool,
            .var_ref => |vid| blk: {
                if (vid >= self.vars.len) return error.VarOutOfBounds;
                break :blk self.vars[vid].dtype;
            },
            .tid, .lane_id, .wave_id, .block_id => .u32,
            .load_global => |lg| blk: {
                if (lg.param >= self.params.len) return error.ParamOutOfBounds;
                if (self.params[lg.param].kind == .scalar) return error.ExpectedPointerParam;
                break :blk self.params[lg.param].dtype.computeType();
            },
            .load_global_vec4 => |lg| blk: {
                if (lg.param >= self.params.len) return error.ParamOutOfBounds;
                const p = self.params[lg.param];
                if (p.kind == .scalar) return error.ExpectedPointerParam;
                break :blk p.dtype.vec4Type() orelse return error.TypeMismatch;
            },
            .vec4_extract => |ve| blk: {
                if (ve.lane >= 4) return error.InvalidVec4Lane;
                const ty = try self.exprType(ve.value);
                if (!ty.isVec4()) return error.TypeMismatch;
                break :blk ty.scalarElemType();
            },
            .vec4_pack => |vp| blk: {
                const ty = try self.exprType(vp.x);
                break :blk ty.vec4Type() orelse return error.TypeMismatch;
            },
            .load_lds => |ll| blk: {
                if (ll.lds >= self.lds.len) return error.LdsOutOfBounds;
                break :blk self.lds[ll.lds].dtype.computeType();
            },
            .atomic_global => |ag| blk: {
                if (ag.param >= self.params.len) return error.ParamOutOfBounds;
                if (self.params[ag.param].kind != .ptr_mut) return error.StoreToReadOnlyParam;
                break :blk self.params[ag.param].dtype;
            },
            .atomic_lds => |al| blk: {
                if (al.lds >= self.lds.len) return error.LdsOutOfBounds;
                break :blk self.lds[al.lds].dtype;
            },
            .dot4_i8 => .i32,
            .dot2_f16 => .f32,
            .bfe_u32, .byte_perm => .u32,
            .bfe_i32 => .i32,
            .wave_sum, .wave_max, .fma, .rsqrt, .exp, .silu, .sigmoid, .tanh, .cos, .sin => .f32,
            .lane_shuffle_xor => |sh| try self.exprType(sh.value),
            .neg => |inner| try self.exprType(inner),
            .cast => |c| c.dtype.computeType(),
            .bin => |b| switch (b.op) {
                .eq, .ne, .lt, .le, .gt, .ge, .logical_and, .logical_or => .bool,
                else => try self.exprType(b.lhs),
            },
        };
    }

    fn validateExpr(
        self: *const Kernel,
        id: ExprId,
        defined: *const std.DynamicBitSet,
        wave_uniform_vars: *const std.DynamicBitSet,
        cf_wave_uniform: bool,
    ) ValidationError!DType {
        if (id >= self.exprs.len) return error.ExprOutOfBounds;
        const e = self.exprs[id];
        return switch (e) {
            .param => |pid| blk: {
                if (pid >= self.params.len) return error.ParamOutOfBounds;
                if (self.params[pid].kind != .scalar) return error.ExpectedScalarParam;
                break :blk self.params[pid].dtype.computeType();
            },
            .const_f32 => |v| blk: {
                if (!std.math.isFinite(v)) return error.NonFiniteConstant;
                break :blk .f32;
            },
            .const_u32 => .u32,
            .const_i32 => .i32,
            .const_bool => .bool,
            .var_ref => |vid| blk: {
                if (vid >= self.vars.len) return error.VarOutOfBounds;
                if (!defined.isSet(vid)) return error.UseBeforeDef;
                break :blk self.vars[vid].dtype;
            },
            .tid, .lane_id, .wave_id, .block_id => .u32,
            .load_global => |lg| blk: {
                if (lg.param >= self.params.len) return error.ParamOutOfBounds;
                if (self.params[lg.param].kind == .scalar) return error.ExpectedPointerParam;
                const idx_ty = try self.validateExpr(lg.index, defined, wave_uniform_vars, cf_wave_uniform);
                if (!idx_ty.isInt()) return error.ExpectedIntIndex;
                break :blk self.params[lg.param].dtype.computeType();
            },
            .load_global_vec4 => |lg| blk: {
                if (lg.param >= self.params.len) return error.ParamOutOfBounds;
                const p = self.params[lg.param];
                if (p.kind == .scalar) return error.ExpectedPointerParam;
                const vty = p.dtype.vec4Type() orelse return error.TypeMismatch;
                const idx_ty = try self.validateExpr(lg.index, defined, wave_uniform_vars, cf_wave_uniform);
                if (!idx_ty.isInt()) return error.ExpectedIntIndex;
                break :blk vty;
            },
            .vec4_extract => |ve| blk: {
                if (ve.lane >= 4) return error.InvalidVec4Lane;
                const ty = try self.validateExpr(ve.value, defined, wave_uniform_vars, cf_wave_uniform);
                if (!ty.isVec4()) return error.TypeMismatch;
                break :blk ty.scalarElemType();
            },
            .vec4_pack => |vp| blk: {
                const tx = try self.validateExpr(vp.x, defined, wave_uniform_vars, cf_wave_uniform);
                const vty = tx.vec4Type() orelse return error.TypeMismatch;
                if ((try self.validateExpr(vp.y, defined, wave_uniform_vars, cf_wave_uniform)) != tx) return error.TypeMismatch;
                if ((try self.validateExpr(vp.z, defined, wave_uniform_vars, cf_wave_uniform)) != tx) return error.TypeMismatch;
                if ((try self.validateExpr(vp.w, defined, wave_uniform_vars, cf_wave_uniform)) != tx) return error.TypeMismatch;
                break :blk vty;
            },
            .load_lds => |ll| blk: {
                if (ll.lds >= self.lds.len) return error.LdsOutOfBounds;
                const idx_ty = try self.validateExpr(ll.index, defined, wave_uniform_vars, cf_wave_uniform);
                if (!idx_ty.isInt()) return error.ExpectedIntIndex;
                break :blk self.lds[ll.lds].dtype.computeType();
            },
            .atomic_global => |ag| blk: {
                if (ag.param >= self.params.len) return error.ParamOutOfBounds;
                const p = self.params[ag.param];
                if (p.kind != .ptr_mut) return error.StoreToReadOnlyParam;
                if (!p.dtype.isInt()) return error.TypeMismatch;
                const idx_ty = try self.validateExpr(ag.index, defined, wave_uniform_vars, cf_wave_uniform);
                if (!idx_ty.isInt()) return error.ExpectedIntIndex;
                const val_ty = try self.validateExpr(ag.value, defined, wave_uniform_vars, cf_wave_uniform);
                if (val_ty != p.dtype) return error.TypeMismatch;
                break :blk p.dtype;
            },
            .atomic_lds => |al| blk: {
                if (al.lds >= self.lds.len) return error.LdsOutOfBounds;
                const d = self.lds[al.lds];
                if (!d.dtype.isInt()) return error.TypeMismatch;
                const idx_ty = try self.validateExpr(al.index, defined, wave_uniform_vars, cf_wave_uniform);
                if (!idx_ty.isInt()) return error.ExpectedIntIndex;
                const val_ty = try self.validateExpr(al.value, defined, wave_uniform_vars, cf_wave_uniform);
                if (val_ty != d.dtype) return error.TypeMismatch;
                break :blk d.dtype;
            },
            .dot4_i8 => |d4| blk: {
                if ((try self.validateExpr(d4.a, defined, wave_uniform_vars, cf_wave_uniform)) != .u32) return error.TypeMismatch;
                if ((try self.validateExpr(d4.b, defined, wave_uniform_vars, cf_wave_uniform)) != .u32) return error.TypeMismatch;
                if ((try self.validateExpr(d4.acc, defined, wave_uniform_vars, cf_wave_uniform)) != .i32) return error.TypeMismatch;
                break :blk .i32;
            },
            .dot2_f16 => |d2| blk: {
                if ((try self.validateExpr(d2.a, defined, wave_uniform_vars, cf_wave_uniform)) != .u32) return error.TypeMismatch;
                if ((try self.validateExpr(d2.b, defined, wave_uniform_vars, cf_wave_uniform)) != .u32) return error.TypeMismatch;
                if ((try self.validateExpr(d2.acc, defined, wave_uniform_vars, cf_wave_uniform)) != .f32) return error.TypeMismatch;
                break :blk .f32;
            },
            .bfe_u32 => |b| blk: {
                if ((try self.validateExpr(b.value, defined, wave_uniform_vars, cf_wave_uniform)) != .u32) return error.TypeMismatch;
                if ((try self.validateExpr(b.offset, defined, wave_uniform_vars, cf_wave_uniform)) != .u32) return error.TypeMismatch;
                if ((try self.validateExpr(b.bits, defined, wave_uniform_vars, cf_wave_uniform)) != .u32) return error.TypeMismatch;
                break :blk .u32;
            },
            .bfe_i32 => |b| blk: {
                if ((try self.validateExpr(b.value, defined, wave_uniform_vars, cf_wave_uniform)) != .i32) return error.TypeMismatch;
                if ((try self.validateExpr(b.offset, defined, wave_uniform_vars, cf_wave_uniform)) != .u32) return error.TypeMismatch;
                if ((try self.validateExpr(b.bits, defined, wave_uniform_vars, cf_wave_uniform)) != .u32) return error.TypeMismatch;
                break :blk .i32;
            },
            .byte_perm => |bp| blk: {
                if ((try self.validateExpr(bp.a, defined, wave_uniform_vars, cf_wave_uniform)) != .u32) return error.TypeMismatch;
                if ((try self.validateExpr(bp.b, defined, wave_uniform_vars, cf_wave_uniform)) != .u32) return error.TypeMismatch;
                if ((try self.validateExpr(bp.sel, defined, wave_uniform_vars, cf_wave_uniform)) != .u32) return error.TypeMismatch;
                break :blk .u32;
            },
            .wave_sum => |inner| blk: {
                if (!cf_wave_uniform) return error.DivergentWaveCollective;
                if ((try self.validateExpr(inner, defined, wave_uniform_vars, cf_wave_uniform)) != .f32) return error.TypeMismatch;
                break :blk .f32;
            },
            .wave_max => |inner| blk: {
                if (!cf_wave_uniform) return error.DivergentWaveCollective;
                if ((try self.validateExpr(inner, defined, wave_uniform_vars, cf_wave_uniform)) != .f32) return error.TypeMismatch;
                break :blk .f32;
            },
            .lane_shuffle_xor => |sh| blk: {
                if (!cf_wave_uniform) return error.DivergentWaveCollective;
                if (!isValidXorMask(sh.mask)) return error.InvalidShuffleMask;
                const ty = try self.validateExpr(sh.value, defined, wave_uniform_vars, cf_wave_uniform);
                if (!ty.isNumeric()) return error.TypeMismatch;
                break :blk ty;
            },
            .fma => |f| blk: {
                if ((try self.validateExpr(f.a, defined, wave_uniform_vars, cf_wave_uniform)) != .f32) return error.TypeMismatch;
                if ((try self.validateExpr(f.b, defined, wave_uniform_vars, cf_wave_uniform)) != .f32) return error.TypeMismatch;
                if ((try self.validateExpr(f.c, defined, wave_uniform_vars, cf_wave_uniform)) != .f32) return error.TypeMismatch;
                break :blk .f32;
            },
            .rsqrt, .exp, .silu, .sigmoid, .tanh, .cos, .sin => |inner| blk: {
                if ((try self.validateExpr(inner, defined, wave_uniform_vars, cf_wave_uniform)) != .f32) return error.TypeMismatch;
                break :blk .f32;
            },
            .neg => |inner| blk: {
                const ty = try self.validateExpr(inner, defined, wave_uniform_vars, cf_wave_uniform);
                if (ty != .f32 and ty != .i32) return error.TypeMismatch;
                break :blk ty;
            },
            .cast => |c| blk: {
                _ = try self.validateExpr(c.value, defined, wave_uniform_vars, cf_wave_uniform);
                break :blk c.dtype.computeType();
            },
            .bin => |b| blk: {
                const lt = try self.validateExpr(b.lhs, defined, wave_uniform_vars, cf_wave_uniform);
                // Short-circuiting && / || execute rhs conditionally on lanes where lhs holds.
                const rhs_wave_u = switch (b.op) {
                    .logical_and, .logical_or => cf_wave_uniform and self.isExprWaveUniform(b.lhs, wave_uniform_vars),
                    else => cf_wave_uniform,
                };
                const rt = try self.validateExpr(b.rhs, defined, wave_uniform_vars, rhs_wave_u);
                if (lt != rt) return error.TypeMismatch;
                switch (b.op) {
                    .add, .sub, .mul, .div => {
                        if (!lt.isNumeric()) return error.TypeMismatch;
                        break :blk lt;
                    },
                    .mod, .bit_and, .bit_or, .bit_xor, .shl, .shr => {
                        if (!lt.isInt()) return error.TypeMismatch;
                        break :blk lt;
                    },
                    .eq, .ne => break :blk .bool,
                    .lt, .le, .gt, .ge => {
                        if (!lt.isNumeric()) return error.TypeMismatch;
                        break :blk .bool;
                    },
                    .logical_and, .logical_or => {
                        if (lt != .bool) return error.TypeMismatch;
                        break :blk .bool;
                    },
                }
            },
        };
    }

    fn isExprUniform(self: *const Kernel, id: ExprId, uniform_vars: *const std.DynamicBitSet) bool {
        if (id >= self.exprs.len) return false;
        return switch (self.exprs[id]) {
            .param, .const_f32, .const_u32, .const_i32, .const_bool, .block_id => true,
            .var_ref => |vid| vid < self.vars.len and uniform_vars.isSet(vid),
            // Conservative: thread-varying built-ins, memory loads, and wave-only collectives
            // are not guaranteed CTA-uniform across all waves in the workgroup.
            .tid, .lane_id, .wave_id, .load_global, .load_global_vec4, .load_lds, .atomic_global, .atomic_lds, .wave_sum, .wave_max, .lane_shuffle_xor => false,
            .vec4_extract => |ve| self.isExprUniform(ve.value, uniform_vars),
            .vec4_pack => |vp| self.isExprUniform(vp.x, uniform_vars) and self.isExprUniform(vp.y, uniform_vars) and self.isExprUniform(vp.z, uniform_vars) and self.isExprUniform(vp.w, uniform_vars),
            .dot4_i8 => |d4| self.isExprUniform(d4.a, uniform_vars) and self.isExprUniform(d4.b, uniform_vars) and self.isExprUniform(d4.acc, uniform_vars),
            .dot2_f16 => |d2| self.isExprUniform(d2.a, uniform_vars) and self.isExprUniform(d2.b, uniform_vars) and self.isExprUniform(d2.acc, uniform_vars),
            .bfe_u32 => |b| self.isExprUniform(b.value, uniform_vars) and self.isExprUniform(b.offset, uniform_vars) and self.isExprUniform(b.bits, uniform_vars),
            .bfe_i32 => |b| self.isExprUniform(b.value, uniform_vars) and self.isExprUniform(b.offset, uniform_vars) and self.isExprUniform(b.bits, uniform_vars),
            .byte_perm => |bp| self.isExprUniform(bp.a, uniform_vars) and self.isExprUniform(bp.b, uniform_vars) and self.isExprUniform(bp.sel, uniform_vars),
            .fma => |f| self.isExprUniform(f.a, uniform_vars) and self.isExprUniform(f.b, uniform_vars) and self.isExprUniform(f.c, uniform_vars),
            .rsqrt, .exp, .silu, .sigmoid, .tanh, .cos, .sin, .neg => |inner| self.isExprUniform(inner, uniform_vars),
            .cast => |c| self.isExprUniform(c.value, uniform_vars),
            .bin => |b| self.isExprUniform(b.lhs, uniform_vars) and self.isExprUniform(b.rhs, uniform_vars),
        };
    }

    fn isExprWaveUniform(self: *const Kernel, id: ExprId, wave_uniform_vars: *const std.DynamicBitSet) bool {
        if (id >= self.exprs.len) return false;
        return switch (self.exprs[id]) {
            // Full-wave reductions broadcast one value to all 32 lanes; wave_id is constant per wave.
            .param, .const_f32, .const_u32, .const_i32, .const_bool, .block_id, .wave_id, .wave_sum, .wave_max => true,
            .var_ref => |vid| vid < self.vars.len and wave_uniform_vars.isSet(vid),
            // Lane-varying built-ins, memory loads, and lane_shuffle_xor can differ across lanes.
            .tid, .lane_id, .load_global, .load_global_vec4, .load_lds, .atomic_global, .atomic_lds, .lane_shuffle_xor => false,
            .vec4_extract => |ve| self.isExprWaveUniform(ve.value, wave_uniform_vars),
            .vec4_pack => |vp| self.isExprWaveUniform(vp.x, wave_uniform_vars) and self.isExprWaveUniform(vp.y, wave_uniform_vars) and self.isExprWaveUniform(vp.z, wave_uniform_vars) and self.isExprWaveUniform(vp.w, wave_uniform_vars),
            .dot4_i8 => |d4| self.isExprWaveUniform(d4.a, wave_uniform_vars) and self.isExprWaveUniform(d4.b, wave_uniform_vars) and self.isExprWaveUniform(d4.acc, wave_uniform_vars),
            .dot2_f16 => |d2| self.isExprWaveUniform(d2.a, wave_uniform_vars) and self.isExprWaveUniform(d2.b, wave_uniform_vars) and self.isExprWaveUniform(d2.acc, wave_uniform_vars),
            .bfe_u32 => |b| self.isExprWaveUniform(b.value, wave_uniform_vars) and self.isExprWaveUniform(b.offset, wave_uniform_vars) and self.isExprWaveUniform(b.bits, wave_uniform_vars),
            .bfe_i32 => |b| self.isExprWaveUniform(b.value, wave_uniform_vars) and self.isExprWaveUniform(b.offset, wave_uniform_vars) and self.isExprWaveUniform(b.bits, wave_uniform_vars),
            .byte_perm => |bp| self.isExprWaveUniform(bp.a, wave_uniform_vars) and self.isExprWaveUniform(bp.b, wave_uniform_vars) and self.isExprWaveUniform(bp.sel, wave_uniform_vars),
            .fma => |f| self.isExprWaveUniform(f.a, wave_uniform_vars) and self.isExprWaveUniform(f.b, wave_uniform_vars) and self.isExprWaveUniform(f.c, wave_uniform_vars),
            .rsqrt, .exp, .silu, .sigmoid, .tanh, .cos, .sin, .neg => |inner| self.isExprWaveUniform(inner, wave_uniform_vars),
            .cast => |c| self.isExprWaveUniform(c.value, wave_uniform_vars),
            .bin => |b| self.isExprWaveUniform(b.lhs, wave_uniform_vars) and self.isExprWaveUniform(b.rhs, wave_uniform_vars),
        };
    }

    fn taintLoopUniformity(
        self: *const Kernel,
        stmts: []const StmtId,
        defined: *const std.DynamicBitSet,
        uniform_vars: *std.DynamicBitSet,
        wave_uniform_vars: *std.DynamicBitSet,
        cf_uniform: bool,
        cf_wave_uniform: bool,
        seed_locals: bool,
    ) bool {
        var changed = false;
        for (stmts) |sid| {
            if (sid >= self.stmts.len) continue;
            switch (self.stmts[sid]) {
                .decl_var => |dv| {
                    if (dv.var_id >= self.vars.len) continue;
                    const is_u = cf_uniform and self.isExprUniform(dv.init, uniform_vars);
                    if (seed_locals and is_u and !defined.isSet(dv.var_id)) {
                        if (!uniform_vars.isSet(dv.var_id)) uniform_vars.set(dv.var_id);
                    } else if (!is_u and uniform_vars.isSet(dv.var_id)) {
                        uniform_vars.unset(dv.var_id);
                        changed = true;
                    }
                    const is_wu = cf_wave_uniform and self.isExprWaveUniform(dv.init, wave_uniform_vars);
                    if (seed_locals and is_wu and !defined.isSet(dv.var_id)) {
                        if (!wave_uniform_vars.isSet(dv.var_id)) wave_uniform_vars.set(dv.var_id);
                    } else if (!is_wu and wave_uniform_vars.isSet(dv.var_id)) {
                        wave_uniform_vars.unset(dv.var_id);
                        changed = true;
                    }
                },
                .assign => |asg| {
                    if (asg.var_id >= self.vars.len) continue;
                    if (!(cf_uniform and self.isExprUniform(asg.value, uniform_vars))) {
                        if (uniform_vars.isSet(asg.var_id)) {
                            uniform_vars.unset(asg.var_id);
                            changed = true;
                        }
                    }
                    if (!(cf_wave_uniform and self.isExprWaveUniform(asg.value, wave_uniform_vars))) {
                        if (wave_uniform_vars.isSet(asg.var_id)) {
                            wave_uniform_vars.unset(asg.var_id);
                            changed = true;
                        }
                    }
                },
                .loop => |lp| {
                    if (lp.iter_var >= self.vars.len) continue;
                    const inner_u = cf_uniform and
                        self.isExprUniform(lp.start, uniform_vars) and
                        self.isExprUniform(lp.stop, uniform_vars) and
                        self.isExprUniform(lp.step, uniform_vars);
                    const inner_wu = cf_wave_uniform and
                        self.isExprWaveUniform(lp.start, wave_uniform_vars) and
                        self.isExprWaveUniform(lp.stop, wave_uniform_vars) and
                        self.isExprWaveUniform(lp.step, wave_uniform_vars);
                    if (!inner_u and uniform_vars.isSet(lp.iter_var)) {
                        uniform_vars.unset(lp.iter_var);
                        changed = true;
                    }
                    if (!inner_wu and wave_uniform_vars.isSet(lp.iter_var)) {
                        wave_uniform_vars.unset(lp.iter_var);
                        changed = true;
                    }
                    if (self.taintLoopUniformity(lp.body, defined, uniform_vars, wave_uniform_vars, inner_u, inner_wu, seed_locals)) changed = true;
                },
                .if_stmt => |ifs| {
                    const inner_u = cf_uniform and self.isExprUniform(ifs.cond, uniform_vars);
                    const inner_wu = cf_wave_uniform and self.isExprWaveUniform(ifs.cond, wave_uniform_vars);
                    if (self.taintLoopUniformity(ifs.then_body, defined, uniform_vars, wave_uniform_vars, inner_u, inner_wu, seed_locals)) changed = true;
                    if (self.taintLoopUniformity(ifs.else_body, defined, uniform_vars, wave_uniform_vars, inner_u, inner_wu, seed_locals)) changed = true;
                },
                .store_global, .store_global_vec4, .store_lds, .wmma_16x16_f16, .fwht_128, .barrier => {},
            }
        }
        return changed;
    }

    fn validateStmts(
        self: *const Kernel,
        stmts: []const StmtId,
        defined: *std.DynamicBitSet,
        uniform_vars: *std.DynamicBitSet,
        wave_uniform_vars: *std.DynamicBitSet,
        cf_uniform: bool,
        cf_wave_uniform: bool,
    ) ValidationError!void {
        var added: [64]VarId = undefined;
        var added_len: usize = 0;
        var added_overflow: std.ArrayList(VarId) = .empty;
        defer added_overflow.deinit(std.heap.page_allocator);
        defer {
            for (added[0..added_len]) |vid| {
                defined.unset(vid);
                uniform_vars.unset(vid);
                wave_uniform_vars.unset(vid);
            }
            for (added_overflow.items) |vid| {
                defined.unset(vid);
                uniform_vars.unset(vid);
                wave_uniform_vars.unset(vid);
            }
        }

        for (stmts) |sid| {
            if (sid >= self.stmts.len) return error.StmtOutOfBounds;
            switch (self.stmts[sid]) {
                .decl_var => |dv| {
                    if (dv.var_id >= self.vars.len) return error.VarOutOfBounds;
                    if (self.vars[dv.var_id].is_loop_iter) return error.InvalidLoopIter;
                    const init_ty = try self.validateExpr(dv.init, defined, wave_uniform_vars, cf_wave_uniform);
                    if (init_ty != self.vars[dv.var_id].dtype) return error.TypeMismatch;
                    const init_u = cf_uniform and self.isExprUniform(dv.init, uniform_vars);
                    const init_wu = cf_wave_uniform and self.isExprWaveUniform(dv.init, wave_uniform_vars);
                    if (!defined.isSet(dv.var_id)) {
                        defined.set(dv.var_id);
                        if (init_u) uniform_vars.set(dv.var_id) else uniform_vars.unset(dv.var_id);
                        if (init_wu) wave_uniform_vars.set(dv.var_id) else wave_uniform_vars.unset(dv.var_id);
                        if (added_len < added.len) {
                            added[added_len] = dv.var_id;
                            added_len += 1;
                        } else {
                            try added_overflow.append(std.heap.page_allocator, dv.var_id);
                        }
                    } else {
                        if (!init_u) uniform_vars.unset(dv.var_id);
                        if (!init_wu) wave_uniform_vars.unset(dv.var_id);
                    }
                },
                .assign => |asg| {
                    if (asg.var_id >= self.vars.len) return error.VarOutOfBounds;
                    if (!defined.isSet(asg.var_id)) return error.UseBeforeDef;
                    if (!self.vars[asg.var_id].is_mut) return error.AssignToImmutable;
                    const val_ty = try self.validateExpr(asg.value, defined, wave_uniform_vars, cf_wave_uniform);
                    if (val_ty != self.vars[asg.var_id].dtype) return error.TypeMismatch;
                    // Never restore uniformity inside a divergent branch or from a divergent value.
                    if (!(cf_uniform and self.isExprUniform(asg.value, uniform_vars))) {
                        uniform_vars.unset(asg.var_id);
                    }
                    if (!(cf_wave_uniform and self.isExprWaveUniform(asg.value, wave_uniform_vars))) {
                        wave_uniform_vars.unset(asg.var_id);
                    }
                },
                .store_global => |sg| {
                    if (sg.param >= self.params.len) return error.ParamOutOfBounds;
                    const p = self.params[sg.param];
                    if (p.kind != .ptr_mut) return error.StoreToReadOnlyParam;
                    const idx_ty = try self.validateExpr(sg.index, defined, wave_uniform_vars, cf_wave_uniform);
                    if (!idx_ty.isInt()) return error.ExpectedIntIndex;
                    const val_ty = try self.validateExpr(sg.value, defined, wave_uniform_vars, cf_wave_uniform);
                    if (val_ty != p.dtype.computeType()) return error.TypeMismatch;
                },
                .store_global_vec4 => |sg| {
                    if (sg.param >= self.params.len) return error.ParamOutOfBounds;
                    const p = self.params[sg.param];
                    if (p.kind != .ptr_mut) return error.StoreToReadOnlyParam;
                    const vty = p.dtype.vec4Type() orelse return error.TypeMismatch;
                    const idx_ty = try self.validateExpr(sg.index, defined, wave_uniform_vars, cf_wave_uniform);
                    if (!idx_ty.isInt()) return error.ExpectedIntIndex;
                    const val_ty = try self.validateExpr(sg.value, defined, wave_uniform_vars, cf_wave_uniform);
                    if (val_ty != vty) return error.TypeMismatch;
                },
                .wmma_16x16_f16 => |wm| {
                    if (self.block_threads != 32) return error.InvalidBlockThreads;
                    if (!cf_wave_uniform) return error.DivergentWaveCollective;
                    if (wm.a_lds >= self.lds.len or wm.b_lds >= self.lds.len or wm.c_lds >= self.lds.len or wm.out_lds >= self.lds.len) {
                        return error.LdsOutOfBounds;
                    }
                    if (self.lds[wm.a_lds].dtype != .f16 or self.lds[wm.b_lds].dtype != .f16) return error.TypeMismatch;
                    if (self.lds[wm.c_lds].dtype != .f32 or self.lds[wm.out_lds].dtype != .f32) return error.TypeMismatch;
                    if (!(try self.validateExpr(wm.a_off, defined, wave_uniform_vars, cf_wave_uniform)).isInt()) return error.ExpectedIntIndex;
                    if (!(try self.validateExpr(wm.a_stride, defined, wave_uniform_vars, cf_wave_uniform)).isInt()) return error.ExpectedIntIndex;
                    if (!(try self.validateExpr(wm.b_off, defined, wave_uniform_vars, cf_wave_uniform)).isInt()) return error.ExpectedIntIndex;
                    if (!(try self.validateExpr(wm.b_stride, defined, wave_uniform_vars, cf_wave_uniform)).isInt()) return error.ExpectedIntIndex;
                    if (!(try self.validateExpr(wm.c_off, defined, wave_uniform_vars, cf_wave_uniform)).isInt()) return error.ExpectedIntIndex;
                    if (!(try self.validateExpr(wm.c_stride, defined, wave_uniform_vars, cf_wave_uniform)).isInt()) return error.ExpectedIntIndex;
                    if (!(try self.validateExpr(wm.out_off, defined, wave_uniform_vars, cf_wave_uniform)).isInt()) return error.ExpectedIntIndex;
                    if (!(try self.validateExpr(wm.out_stride, defined, wave_uniform_vars, cf_wave_uniform)).isInt()) return error.ExpectedIntIndex;
                    if (!self.isExprWaveUniform(wm.a_off, wave_uniform_vars) or
                        !self.isExprWaveUniform(wm.a_stride, wave_uniform_vars) or
                        !self.isExprWaveUniform(wm.b_off, wave_uniform_vars) or
                        !self.isExprWaveUniform(wm.b_stride, wave_uniform_vars) or
                        !self.isExprWaveUniform(wm.c_off, wave_uniform_vars) or
                        !self.isExprWaveUniform(wm.c_stride, wave_uniform_vars) or
                        !self.isExprWaveUniform(wm.out_off, wave_uniform_vars) or
                        !self.isExprWaveUniform(wm.out_stride, wave_uniform_vars))
                    {
                        return error.DivergentWaveCollective;
                    }
                    const wmma_tiles = [_]struct { lds_id: LdsId, off: ExprId, stride: ExprId }{
                        .{ .lds_id = wm.a_lds, .off = wm.a_off, .stride = wm.a_stride },
                        .{ .lds_id = wm.b_lds, .off = wm.b_off, .stride = wm.b_stride },
                        .{ .lds_id = wm.c_lds, .off = wm.c_off, .stride = wm.c_stride },
                        .{ .lds_id = wm.out_lds, .off = wm.out_off, .stride = wm.out_stride },
                    };
                    for (wmma_tiles) |tile| {
                        const cnt = self.lds[tile.lds_id].count;
                        if (cnt < 256) return error.InvalidLdsCount;
                        const off_c = self.evalConstInt(tile.off, 0);
                        const str_c = self.evalConstInt(tile.stride, 0);
                        if (str_c) |sv| {
                            const s_u: u64 = switch (sv) {
                                .u32 => |v| v,
                                .i32 => |v| if (v < 0) return error.LdsOutOfBounds else @intCast(v),
                            };
                            if (s_u < 16) return error.LdsOutOfBounds;
                            if (off_c) |ov| {
                                const o_u: u64 = switch (ov) {
                                    .u32 => |v| v,
                                    .i32 => |v| if (v < 0) return error.LdsOutOfBounds else @intCast(v),
                                };
                                const end_idx = o_u + 15 * s_u + 16;
                                if (end_idx > cnt) return error.LdsOutOfBounds;
                            }
                        } else if (off_c) |ov| {
                            const o_u: u64 = switch (ov) {
                                .u32 => |v| v,
                                .i32 => |v| if (v < 0) return error.LdsOutOfBounds else @intCast(v),
                            };
                            if (o_u > cnt - 256) return error.LdsOutOfBounds;
                        }
                    }
                },
                .fwht_128 => |fw| {
                    if (self.block_threads != 32) return error.InvalidBlockThreads;
                    if (!cf_wave_uniform) return error.DivergentWaveCollective;
                    if (fw.lds >= self.lds.len) return error.LdsOutOfBounds;
                    if (self.lds[fw.lds].dtype != .f32) return error.TypeMismatch;
                    if (self.lds[fw.lds].count < 128) return error.InvalidLdsCount;
                    if (!(try self.validateExpr(fw.offset, defined, wave_uniform_vars, cf_wave_uniform)).isInt()) return error.ExpectedIntIndex;
                    if (!self.isExprWaveUniform(fw.offset, wave_uniform_vars)) return error.DivergentWaveCollective;
                    if (self.evalConstInt(fw.offset, 0)) |cv| {
                        const off_u: u32 = switch (cv) {
                            .u32 => |v| v,
                            .i32 => |v| if (v < 0) return error.LdsOutOfBounds else @intCast(v),
                        };
                        if (off_u > self.lds[fw.lds].count - 128) return error.LdsOutOfBounds;
                    }
                },
                .store_lds => |sl| {
                    if (sl.lds >= self.lds.len) return error.LdsOutOfBounds;
                    const idx_ty = try self.validateExpr(sl.index, defined, wave_uniform_vars, cf_wave_uniform);
                    if (!idx_ty.isInt()) return error.ExpectedIntIndex;
                    const val_ty = try self.validateExpr(sl.value, defined, wave_uniform_vars, cf_wave_uniform);
                    if (val_ty != self.lds[sl.lds].dtype.computeType()) return error.TypeMismatch;
                },
                .barrier => {
                    if (!cf_uniform) return error.DivergentBarrier;
                },
                .loop => |lp| {
                    if (lp.iter_var >= self.vars.len) return error.VarOutOfBounds;
                    const iv = self.vars[lp.iter_var];
                    if (!iv.is_loop_iter or iv.is_mut or !iv.dtype.isInt()) return error.InvalidLoopIter;
                    if ((try self.validateExpr(lp.start, defined, wave_uniform_vars, cf_wave_uniform)) != iv.dtype) return error.TypeMismatch;
                    if ((try self.validateExpr(lp.stop, defined, wave_uniform_vars, cf_wave_uniform)) != iv.dtype) return error.TypeMismatch;
                    if ((try self.validateExpr(lp.step, defined, wave_uniform_vars, cf_wave_uniform)) != iv.dtype) return error.TypeMismatch;
                    const step_val = self.evalConstInt(lp.step, 0) orelse return error.InvalidLoopStep;
                    switch (step_val) {
                        .u32 => |v| if (iv.dtype != .u32 or v == 0) return error.InvalidLoopStep,
                        .i32 => |v| if (iv.dtype != .i32 or v <= 0) return error.InvalidLoopStep,
                    }
                    const was_set = defined.isSet(lp.iter_var);
                    const prev_u = uniform_vars.isSet(lp.iter_var);
                    const prev_wu = wave_uniform_vars.isSet(lp.iter_var);
                    defined.set(lp.iter_var);
                    defer if (!was_set) {
                        defined.unset(lp.iter_var);
                        uniform_vars.unset(lp.iter_var);
                        wave_uniform_vars.unset(lp.iter_var);
                    } else {
                        if (prev_u) uniform_vars.set(lp.iter_var) else uniform_vars.unset(lp.iter_var);
                        if (prev_wu) wave_uniform_vars.set(lp.iter_var) else wave_uniform_vars.unset(lp.iter_var);
                    };
                    // Fixed-point taint pass catches loop-carried CTA and wave divergence.
                    var loop_uniform = cf_uniform and
                        self.isExprUniform(lp.start, uniform_vars) and
                        self.isExprUniform(lp.stop, uniform_vars) and
                        self.isExprUniform(lp.step, uniform_vars);
                    var loop_wave_uniform = cf_wave_uniform and
                        self.isExprWaveUniform(lp.start, wave_uniform_vars) and
                        self.isExprWaveUniform(lp.stop, wave_uniform_vars) and
                        self.isExprWaveUniform(lp.step, wave_uniform_vars);
                    if (loop_uniform) uniform_vars.set(lp.iter_var) else uniform_vars.unset(lp.iter_var);
                    if (loop_wave_uniform) wave_uniform_vars.set(lp.iter_var) else wave_uniform_vars.unset(lp.iter_var);
                    var seed_locals = true;
                    while (self.taintLoopUniformity(lp.body, defined, uniform_vars, wave_uniform_vars, loop_uniform, loop_wave_uniform, seed_locals)) {
                        seed_locals = false;
                        loop_uniform = cf_uniform and
                            self.isExprUniform(lp.start, uniform_vars) and
                            self.isExprUniform(lp.stop, uniform_vars) and
                            self.isExprUniform(lp.step, uniform_vars);
                        loop_wave_uniform = cf_wave_uniform and
                            self.isExprWaveUniform(lp.start, wave_uniform_vars) and
                            self.isExprWaveUniform(lp.stop, wave_uniform_vars) and
                            self.isExprWaveUniform(lp.step, wave_uniform_vars);
                        if (loop_uniform) uniform_vars.set(lp.iter_var) else uniform_vars.unset(lp.iter_var);
                        if (loop_wave_uniform) wave_uniform_vars.set(lp.iter_var) else wave_uniform_vars.unset(lp.iter_var);
                    }
                    try self.validateStmts(lp.body, defined, uniform_vars, wave_uniform_vars, loop_uniform, loop_wave_uniform);
                },
                .if_stmt => |ifs| {
                    if ((try self.validateExpr(ifs.cond, defined, wave_uniform_vars, cf_wave_uniform)) != .bool) return error.ExpectedBoolCondition;
                    const inner_u = cf_uniform and self.isExprUniform(ifs.cond, uniform_vars);
                    const inner_wu = cf_wave_uniform and self.isExprWaveUniform(ifs.cond, wave_uniform_vars);
                    try self.validateStmts(ifs.then_body, defined, uniform_vars, wave_uniform_vars, inner_u, inner_wu);
                    try self.validateStmts(ifs.else_body, defined, uniform_vars, wave_uniform_vars, inner_u, inner_wu);
                },
            }
        }
    }
    const ConstInt = union(enum) {
        u32: u32,
        i32: i32,
    };

    fn evalConstInt(self: *const Kernel, id: ExprId, depth: u8) ?ConstInt {
        if (depth > 16 or id >= self.exprs.len) return null;
        return switch (self.exprs[id]) {
            .const_u32 => |v| .{ .u32 = v },
            .const_i32 => |v| .{ .i32 = v },
            .neg => |inner| blk: {
                const v = self.evalConstInt(inner, depth + 1) orelse return null;
                break :blk switch (v) {
                    .i32 => |iv| .{ .i32 = std.math.negate(iv) catch return null },
                    .u32 => null,
                };
            },
            .cast => |c| blk: {
                const v = self.evalConstInt(c.value, depth + 1) orelse return null;
                break :blk switch (c.dtype) {
                    .i32 => .{ .i32 = switch (v) {
                        .i32 => |iv| iv,
                        .u32 => |uv| @bitCast(uv),
                    } },
                    .u32 => .{ .u32 = switch (v) {
                        .u32 => |uv| uv,
                        .i32 => |iv| @bitCast(iv),
                    } },
                    else => null,
                };
            },
            .bin => |b| blk: {
                const l = self.evalConstInt(b.lhs, depth + 1) orelse return null;
                const r = self.evalConstInt(b.rhs, depth + 1) orelse return null;
                switch (l) {
                    .u32 => |lv| {
                        const rv = switch (r) {
                            .u32 => |x| x,
                            .i32 => return null,
                        };
                        const res: u32 = switch (b.op) {
                            .add => lv +% rv,
                            .sub => lv -% rv,
                            .mul => lv *% rv,
                            .div => if (rv == 0) return null else lv / rv,
                            .mod => if (rv == 0) return null else lv % rv,
                            .bit_and => lv & rv,
                            .bit_or => lv | rv,
                            .bit_xor => lv ^ rv,
                            .shl => if (rv >= 32) return null else lv << @intCast(rv),
                            .shr => if (rv >= 32) return null else lv >> @intCast(rv),
                            else => return null,
                        };
                        break :blk .{ .u32 = res };
                    },
                    .i32 => |lv| {
                        const rv = switch (r) {
                            .i32 => |x| x,
                            .u32 => return null,
                        };
                        const res: i32 = switch (b.op) {
                            .add => std.math.add(i32, lv, rv) catch return null,
                            .sub => std.math.sub(i32, lv, rv) catch return null,
                            .mul => std.math.mul(i32, lv, rv) catch return null,
                            .div => if (rv == 0) return null else std.math.divTrunc(i32, lv, rv) catch return null,
                            .mod => if (rv == 0 or (lv == std.math.minInt(i32) and rv == -1)) return null else std.math.rem(i32, lv, rv) catch return null,
                            .bit_and => lv & rv,
                            .bit_or => lv | rv,
                            .bit_xor => lv ^ rv,
                            .shl => if (lv < 0 or rv < 0 or rv >= 32) return null else std.math.shlExact(i32, lv, @intCast(rv)) catch return null,
                            .shr => if (lv < 0 or rv < 0 or rv >= 32) return null else lv >> @intCast(rv),
                            else => return null,
                        };
                        break :blk .{ .i32 = res };
                    },
                }
            },
            else => null,
        };
    }
};

pub fn isValidXorMask(mask: u32) bool {
    return mask >= 1 and mask < wave_size and (mask & (mask - 1)) == 0;
}

pub const ValidationError = error{
    InvalidIdentifier,
    InvalidBlockThreads,
    InvalidParamType,
    InvalidLdsCount,
    InvalidLdsType,
    InvalidLdsAlignment,
    InvalidVarType,
    InvalidVec4Lane,
    InvalidShuffleMask,
    InvalidLoopIter,
    InvalidLoopStep,
    DivergentBarrier,
    DivergentWaveCollective,
    NonFiniteConstant,
    ExprOutOfBounds,
    StmtOutOfBounds,
    ParamOutOfBounds,
    LdsOutOfBounds,
    VarOutOfBounds,
    ExpectedScalarParam,
    ExpectedPointerParam,
    ExpectedIntIndex,
    ExpectedBoolCondition,
    StoreToReadOnlyParam,
    AssignToImmutable,
    UseBeforeDef,
    TypeMismatch,
    OutOfMemory,
};

/// Ergonomic builder for constructing compact IR `Kernel`s in Zig.
pub const Builder = struct {
    allocator: std.mem.Allocator,
    name: []const u8,
    block_threads: u32,
    params: std.ArrayList(Param) = .empty,
    lds: std.ArrayList(LdsDecl) = .empty,
    vars: std.ArrayList(VarDecl) = .empty,
    exprs: std.ArrayList(Expr) = .empty,
    stmts: std.ArrayList(Stmt) = .empty,

    pub fn init(allocator: std.mem.Allocator, name: []const u8, block_threads: u32) Builder {
        return .{
            .allocator = allocator,
            .name = name,
            .block_threads = block_threads,
        };
    }

    pub fn deinit(self: *Builder) void {
        for (self.stmts.items) |st| {
            switch (st) {
                .loop => |lp| self.allocator.free(lp.body),
                .if_stmt => |ifs| {
                    self.allocator.free(ifs.then_body);
                    self.allocator.free(ifs.else_body);
                },
                else => {},
            }
        }
        self.stmts.deinit(self.allocator);
        self.exprs.deinit(self.allocator);
        self.vars.deinit(self.allocator);
        self.lds.deinit(self.allocator);
        self.params.deinit(self.allocator);
    }

    pub fn addParam(self: *Builder, name: []const u8, kind: ParamKind, dtype: DType) !ParamId {
        const id: ParamId = @intCast(self.params.items.len);
        try self.params.append(self.allocator, .{ .name = name, .kind = kind, .dtype = dtype });
        return id;
    }

    pub fn addLds(self: *Builder, name: []const u8, dtype: DType, count: u32) !LdsId {
        return self.addLdsAligned(name, dtype, count, 0);
    }

    pub fn addLdsAligned(self: *Builder, name: []const u8, dtype: DType, count: u32, align_bytes: u32) !LdsId {
        const id: LdsId = @intCast(self.lds.items.len);
        try self.lds.append(self.allocator, .{ .name = name, .dtype = dtype, .count = count, .align_bytes = align_bytes });
        return id;
    }

    pub fn addExpr(self: *Builder, e: Expr) !ExprId {
        const id: ExprId = @intCast(self.exprs.items.len);
        try self.exprs.append(self.allocator, e);
        return id;
    }

    pub fn addStmt(self: *Builder, s: Stmt) !StmtId {
        const id: StmtId = @intCast(self.stmts.items.len);
        try self.stmts.append(self.allocator, s);
        return id;
    }

    pub fn param(self: *Builder, pid: ParamId) !ExprId {
        return self.addExpr(.{ .param = pid });
    }
    pub fn constF32(self: *Builder, v: f32) !ExprId {
        return self.addExpr(.{ .const_f32 = v });
    }
    pub fn constU32(self: *Builder, v: u32) !ExprId {
        return self.addExpr(.{ .const_u32 = v });
    }
    pub fn constI32(self: *Builder, v: i32) !ExprId {
        return self.addExpr(.{ .const_i32 = v });
    }
    pub fn constBool(self: *Builder, v: bool) !ExprId {
        return self.addExpr(.{ .const_bool = v });
    }
    pub fn varRef(self: *Builder, vid: VarId) !ExprId {
        return self.addExpr(.{ .var_ref = vid });
    }
    pub fn tid(self: *Builder, dim: Dim) !ExprId {
        return self.addExpr(.{ .tid = dim });
    }
    pub fn laneId(self: *Builder) !ExprId {
        return self.addExpr(.{ .lane_id = {} });
    }
    pub fn waveId(self: *Builder) !ExprId {
        return self.addExpr(.{ .wave_id = {} });
    }
    pub fn blockId(self: *Builder, dim: Dim) !ExprId {
        return self.addExpr(.{ .block_id = dim });
    }
    pub fn loadGlobal(self: *Builder, pid: ParamId, index: ExprId, cache_policy: CachePolicy) !ExprId {
        return self.addExpr(.{ .load_global = .{ .param = pid, .index = index, .cache_policy = cache_policy } });
    }
    pub fn loadGlobalVec4(self: *Builder, pid: ParamId, index: ExprId, cache_policy: CachePolicy) !ExprId {
        return self.addExpr(.{ .load_global_vec4 = .{ .param = pid, .index = index, .cache_policy = cache_policy } });
    }
    pub fn vec4Extract(self: *Builder, value: ExprId, lane: u8) !ExprId {
        return self.addExpr(.{ .vec4_extract = .{ .value = value, .lane = lane } });
    }
    pub fn vec4Pack(self: *Builder, x: ExprId, y: ExprId, z: ExprId, w: ExprId) !ExprId {
        return self.addExpr(.{ .vec4_pack = .{ .x = x, .y = y, .z = z, .w = w } });
    }
    pub fn loadLds(self: *Builder, lds_id: LdsId, index: ExprId) !ExprId {
        return self.addExpr(.{ .load_lds = .{ .lds = lds_id, .index = index } });
    }
    pub fn atomicGlobal(self: *Builder, op: AtomicOp, pid: ParamId, index: ExprId, value: ExprId) !ExprId {
        return self.addExpr(.{ .atomic_global = .{ .op = op, .param = pid, .index = index, .value = value } });
    }
    pub fn atomicLds(self: *Builder, op: AtomicOp, lds_id: LdsId, index: ExprId, value: ExprId) !ExprId {
        return self.addExpr(.{ .atomic_lds = .{ .op = op, .lds = lds_id, .index = index, .value = value } });
    }
    pub fn dot4I8(self: *Builder, a: ExprId, b: ExprId, acc: ExprId) !ExprId {
        return self.addExpr(.{ .dot4_i8 = .{ .a = a, .b = b, .acc = acc } });
    }
    pub fn dot2F16(self: *Builder, a: ExprId, b: ExprId, acc: ExprId) !ExprId {
        return self.addExpr(.{ .dot2_f16 = .{ .a = a, .b = b, .acc = acc } });
    }
    pub fn bfeU32(self: *Builder, value: ExprId, offset: ExprId, bits: ExprId) !ExprId {
        return self.addExpr(.{ .bfe_u32 = .{ .value = value, .offset = offset, .bits = bits } });
    }
    pub fn bfeI32(self: *Builder, value: ExprId, offset: ExprId, bits: ExprId) !ExprId {
        return self.addExpr(.{ .bfe_i32 = .{ .value = value, .offset = offset, .bits = bits } });
    }
    pub fn bytePerm(self: *Builder, a: ExprId, b: ExprId, sel: ExprId) !ExprId {
        return self.addExpr(.{ .byte_perm = .{ .a = a, .b = b, .sel = sel } });
    }
    pub fn waveSum(self: *Builder, value: ExprId) !ExprId {
        return self.addExpr(.{ .wave_sum = value });
    }
    pub fn waveMax(self: *Builder, value: ExprId) !ExprId {
        return self.addExpr(.{ .wave_max = value });
    }
    pub fn laneShuffleXor(self: *Builder, value: ExprId, mask: u32) !ExprId {
        return self.addExpr(.{ .lane_shuffle_xor = .{ .value = value, .mask = mask } });
    }
    pub fn fma(self: *Builder, a: ExprId, b: ExprId, c: ExprId) !ExprId {
        return self.addExpr(.{ .fma = .{ .a = a, .b = b, .c = c } });
    }
    pub fn rsqrt(self: *Builder, value: ExprId) !ExprId {
        return self.addExpr(.{ .rsqrt = value });
    }
    pub fn exp(self: *Builder, value: ExprId) !ExprId {
        return self.addExpr(.{ .exp = value });
    }
    pub fn silu(self: *Builder, value: ExprId) !ExprId {
        return self.addExpr(.{ .silu = value });
    }
    pub fn sigmoid(self: *Builder, value: ExprId) !ExprId {
        return self.addExpr(.{ .sigmoid = value });
    }
    pub fn tanh(self: *Builder, value: ExprId) !ExprId {
        return self.addExpr(.{ .tanh = value });
    }
    pub fn cos(self: *Builder, value: ExprId) !ExprId {
        return self.addExpr(.{ .cos = value });
    }
    pub fn sin(self: *Builder, value: ExprId) !ExprId {
        return self.addExpr(.{ .sin = value });
    }
    pub fn neg(self: *Builder, value: ExprId) !ExprId {
        return self.addExpr(.{ .neg = value });
    }
    pub fn cast(self: *Builder, dtype: DType, value: ExprId) !ExprId {
        return self.addExpr(.{ .cast = .{ .dtype = dtype, .value = value } });
    }
    pub fn bin(self: *Builder, op: BinOp, lhs: ExprId, rhs: ExprId) !ExprId {
        return self.addExpr(.{ .bin = .{ .op = op, .lhs = lhs, .rhs = rhs } });
    }

    pub fn declVar(self: *Builder, name: []const u8, dtype: DType, is_mut: bool, init_expr: ExprId) !struct { var_id: VarId, stmt_id: StmtId } {
        const vid: VarId = @intCast(self.vars.items.len);
        try self.vars.append(self.allocator, .{ .name = name, .dtype = dtype, .is_mut = is_mut });
        const sid = try self.addStmt(.{ .decl_var = .{ .var_id = vid, .init = init_expr } });
        return .{ .var_id = vid, .stmt_id = sid };
    }

    pub fn addLoopIterVar(self: *Builder, name: []const u8, dtype: DType) !VarId {
        const vid: VarId = @intCast(self.vars.items.len);
        try self.vars.append(self.allocator, .{ .name = name, .dtype = dtype, .is_mut = false, .is_loop_iter = true });
        return vid;
    }

    pub fn assign(self: *Builder, vid: VarId, value: ExprId) !StmtId {
        return self.addStmt(.{ .assign = .{ .var_id = vid, .value = value } });
    }

    pub fn storeGlobal(self: *Builder, pid: ParamId, index: ExprId, value: ExprId, cache_policy: CachePolicy) !StmtId {
        return self.addStmt(.{ .store_global = .{ .param = pid, .index = index, .value = value, .cache_policy = cache_policy } });
    }

    pub fn storeGlobalVec4(self: *Builder, pid: ParamId, index: ExprId, value: ExprId, cache_policy: CachePolicy) !StmtId {
        return self.addStmt(.{ .store_global_vec4 = .{ .param = pid, .index = index, .value = value, .cache_policy = cache_policy } });
    }

    pub fn wmma16x16F16(
        self: *Builder,
        a_lds: LdsId,
        a_off: ExprId,
        a_stride: ExprId,
        b_lds: LdsId,
        b_off: ExprId,
        b_stride: ExprId,
        c_lds: LdsId,
        c_off: ExprId,
        c_stride: ExprId,
        out_lds: LdsId,
        out_off: ExprId,
        out_stride: ExprId,
    ) !StmtId {
        return self.addStmt(.{ .wmma_16x16_f16 = .{
            .a_lds = a_lds,
            .a_off = a_off,
            .a_stride = a_stride,
            .b_lds = b_lds,
            .b_off = b_off,
            .b_stride = b_stride,
            .c_lds = c_lds,
            .c_off = c_off,
            .c_stride = c_stride,
            .out_lds = out_lds,
            .out_off = out_off,
            .out_stride = out_stride,
        } });
    }

    pub fn fwht128(self: *Builder, lds_id: LdsId, offset: ExprId) !StmtId {
        return self.addStmt(.{ .fwht_128 = .{ .lds = lds_id, .offset = offset } });
    }

    pub fn storeLds(self: *Builder, lds_id: LdsId, index: ExprId, value: ExprId) !StmtId {
        return self.addStmt(.{ .store_lds = .{ .lds = lds_id, .index = index, .value = value } });
    }

    pub fn barrier(self: *Builder) !StmtId {
        return self.addStmt(.{ .barrier = {} });
    }

    pub fn loop(self: *Builder, iter_var: VarId, start: ExprId, stop: ExprId, step: ExprId, body: []const StmtId) !StmtId {
        const dup = try self.allocator.dupe(StmtId, body);
        return self.addStmt(.{ .loop = .{ .iter_var = iter_var, .start = start, .stop = stop, .step = step, .body = dup } });
    }

    pub fn ifStmt(self: *Builder, cond: ExprId, then_body: []const StmtId, else_body: []const StmtId) !StmtId {
        const t = try self.allocator.dupe(StmtId, then_body);
        errdefer self.allocator.free(t);
        const e = try self.allocator.dupe(StmtId, else_body);
        return self.addStmt(.{ .if_stmt = .{ .cond = cond, .then_body = t, .else_body = e } });
    }

    pub fn finish(self: *Builder, body: []const StmtId) !Kernel {
        const body_dup = try self.allocator.dupe(StmtId, body);
        errdefer self.allocator.free(body_dup);
        const k = Kernel{
            .name = self.name,
            .block_threads = self.block_threads,
            .params = try self.params.toOwnedSlice(self.allocator),
            .lds = try self.lds.toOwnedSlice(self.allocator),
            .vars = try self.vars.toOwnedSlice(self.allocator),
            .exprs = try self.exprs.toOwnedSlice(self.allocator),
            .stmts = try self.stmts.toOwnedSlice(self.allocator),
            .body = body_dup,
        };
        return k;
    }
};
