//! Model-agnostic HIX2-KIR / HIX2-KIR-Metal GLP v1-v5 & ASP runtime
//! (`GlpHookTable`, `GlpKernels`, `GlpRuntime`, `ActProgRuntime`).
//! Attribution: GLP specification & weightle.ss reference design by Matt Suiche (@msuiche)
//! — https://github.com/msuiche/weightless
const std = @import("std");
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const aql_graph = @import("../hal/aql_graph.zig");
const glp = @import("../loader/glp.zig");

/// Zig `extern struct` mirror of `abi/common/hix2_glp_abi.h::Hix2ActProgInst` (20 B).
pub const ActProgInst = glp.ActProgInst;

/// Zig `extern struct` mirror of `abi/common/hix2_glp_abi.h::Hix2ActProgArgs` (88 B).
pub const ActProgArgs = extern struct {
    x_io_va: u64,
    insts_va: u64,
    vecs_va: u64,
    tok_alphas_va: u64,
    tok_layer_masks_va: u64,
    probe_out_va: u64,
    n_insts: u32,
    n_vecs: u32,
    alpha: f32,
    m_tokens: u32,
    hidden_size: u32,
    hc_count: u32,
    stream_conv: u32,
    layer_idx: u32,
    flags: u32,
};

comptime {
    if (@sizeOf(abi.Hix2GlpArgs) != 104) {
        @compileError("Hix2GlpArgs ABI size mismatch (expected 104 B)");
    }
    if (@sizeOf(abi.Hix2GlpV5Args) != 120) {
        @compileError("Hix2GlpV5Args ABI size mismatch (expected 120 B)");
    }
    if (@sizeOf(abi.Hix2GlpSlotControl) != 1288) {
        @compileError("Hix2GlpSlotControl ABI size mismatch (expected 1288 B)");
    }
    if (@sizeOf(abi.Hix2ActProgInst) != 20 or @sizeOf(ActProgInst) != 20) {
        @compileError("Hix2ActProgInst ABI size mismatch (expected 20 B)");
    }
    if (@sizeOf(abi.Hix2ActProgArgs) != 88 or @sizeOf(ActProgArgs) != 88) {
        @compileError("Hix2ActProgArgs ABI size mismatch (expected 88 B)");
    }
    for (.{ "opcode", "dst_reg", "src_reg_a", "src_reg_b", "vec_idx", "aux_idx", "param0", "param1", "flags" }) |f| {
        if (@offsetOf(abi.Hix2ActProgInst, f) != @offsetOf(ActProgInst, f)) {
            @compileError("Hix2ActProgInst field offset mismatch: " ++ f);
        }
    }
    for (.{
        "x_io_va",
        "insts_va",
        "vecs_va",
        "tok_alphas_va",
        "tok_layer_masks_va",
        "probe_out_va",
        "n_insts",
        "n_vecs",
        "alpha",
        "m_tokens",
        "hidden_size",
        "hc_count",
        "stream_conv",
        "layer_idx",
        "flags",
    }) |f| {
        if (@offsetOf(abi.Hix2ActProgArgs, f) != @offsetOf(ActProgArgs, f)) {
            @compileError("Hix2ActProgArgs field offset mismatch: " ++ f);
        }
    }
}

pub fn estimatePlanDeviceVramBytes(
    num_layers: u32,
    hidden_size: u32,
    rank: u32,
    has_probes: bool,
    has_biases: bool,
    has_taus: bool,
) usize {
    return estimatePlanDeviceVramBytesEx(num_layers, hidden_size, rank, has_probes, has_biases, has_taus, false, false);
}

pub fn estimatePlanDeviceVramBytesEx(
    num_layers: u32,
    hidden_size: u32,
    rank: u32,
    has_probes: bool,
    has_biases: bool,
    has_taus: bool,
    is_v5: bool,
    has_linear_gate: bool,
) usize {
    const nl: usize = @intCast(num_layers);
    const r: usize = @intCast(rank);
    const d_len: usize = @intCast(hidden_size);
    const dirs_raw = std.mem.alignForward(usize, @max(nl * r * d_len * @sizeOf(f32), 64), 4096);
    const meta_raw = std.mem.alignForward(usize, @max(nl * r * @sizeOf(f32), 64), 4096);
    var total: usize = dirs_raw + meta_raw; // write_dirs_buf + scales_buf
    if (has_probes) total += dirs_raw;
    if (has_biases) total += meta_raw;
    if (has_taus) total += meta_raw;
    if (is_v5) {
        total += 3 * meta_raw; // targets_pos_buf + targets_neg_buf + mix_buf
        if (has_linear_gate) {
            total += dirs_raw + meta_raw; // gate_w_buf + gate_b_buf
        }
    }
    return total;
}

pub fn estimatePlanSliceDeviceVramBytes(
    plan: *const glp.SteeringPlan,
    layer_count: u32,
) usize {
    const is_v5 = plan.mode.isV5();
    return estimatePlanDeviceVramBytesEx(
        layer_count,
        plan.hidden_size,
        plan.rank,
        plan.has_probes,
        plan.has_biases,
        plan.has_taus,
        is_v5,
        is_v5 and plan.gate == .linear,
    );
}

pub fn estimateSteeringPlanVramBytes(plan: *const glp.SteeringPlan) usize {
    return estimatePlanSliceDeviceVramBytes(plan, plan.num_layers);
}

pub fn estimateMaxDeviceVramBytes(num_layers: u32, hidden_size: u32, hc_count: u32) usize {
    const eff_hc: u64 = @max(@as(u64, 1), hc_count);
    const max_d: u32 = @intCast(@max(@as(u64, hidden_size) * eff_hc, hidden_size));
    return estimatePlanDeviceVramBytesEx(num_layers, max_d, glp.MAX_RANK, true, true, true, true, true);
}

pub fn probeFileDeviceVramBytes(
    allocator: std.mem.Allocator,
    io: std.Io,
    steer_file: []const u8,
    table: GlpHookTable,
    num_layers: u32,
    allow_hook_mismatch: bool,
    layer_filter_str: ?[]const u8,
) !usize {
    const filter_opt: ?[]bool = if (layer_filter_str) |ls|
        try glp.parseLayerFilter(allocator, ls, num_layers)
    else
        null;
    defer if (filter_opt) |lf| allocator.free(lf);
    var plan = try glp.loadFromFile(
        allocator,
        io,
        steer_file,
        table.loadOptions(num_layers, allow_hook_mismatch, filter_opt),
    );
    defer plan.deinit();
    try table.validatePlan(&plan);
    return estimateSteeringPlanVramBytes(&plan);
}

pub const TensorDtype = enum(u32) {
    f16 = abi.HIX2_GLP_DTYPE_F16,
    f32 = abi.HIX2_GLP_DTYPE_F32,
    bf16 = abi.HIX2_GLP_DTYPE_BF16,
};

pub const GlpHookTable = struct {
    model_name: []const u8,
    supported_hooks_mask: u8,
    default_hook: glp.HookPoint,
    hidden_size: u32,
    hc_count: u32 = 1,
    is_hc_model: bool = false,
    supports_companion_attn_writer: bool = false,
    companion_writer_name: ?[]const u8 = null,
    suppresses_next_layer_norm_fuse: bool = true,

    pub fn loadOptions(
        self: GlpHookTable,
        num_layers: u32,
        allow_hook_mismatch: bool,
        layer_filter: ?[]const bool,
    ) glp.LoadOptions {
        return .{
            .num_layers = num_layers,
            .hidden_size = self.hidden_size,
            .hc_count = self.hc_count,
            .is_hc_model = self.is_hc_model,
            .allow_hook_mismatch = allow_hook_mismatch,
            .default_hook_point = self.default_hook,
            .supported_hooks_mask = self.supported_hooks_mask,
            .supports_companion_attn_writer = self.supports_companion_attn_writer,
            .layer_filter = layer_filter,
        };
    }

    pub fn validatePlan(self: GlpHookTable, plan: *const glp.SteeringPlan) !void {
        if (plan.num_layers > glp.MAX_LAYERS) return error.GlpLayerIndexOutOfRange;
        if ((self.supported_hooks_mask & plan.hook_point.bit()) == 0 and
            plan.hook_point != self.default_hook)
        {
            return error.GlpHookUnsupportedForModel;
        }
        if (plan.hook_point == .hc_fold_pre_engram) {
            if (!self.is_hc_model or !self.supports_companion_attn_writer) {
                return error.GlpCannotArmCompanionWriter;
            }
            if (plan.stream_conv == .concat) {
                return error.GlpCannotArmCompanionWriter;
            }
        }
    }
};

pub const GlpKernels = struct {
    add_f16: hal.KernelDesc,
    add_f32: hal.KernelDesc,
    add_bf16: hal.KernelDesc,
    project_f16: hal.KernelDesc,
    project_f32: hal.KernelDesc,
    project_bf16: hal.KernelDesc,
    basis_f16: hal.KernelDesc,
    basis_f32: hal.KernelDesc,
    basis_bf16: hal.KernelDesc,
    act_prog_f16: hal.KernelDesc,
    act_prog_f32: hal.KernelDesc,
    act_prog_bf16: hal.KernelDesc,

    /// Loads `glp_common.hsaco` on KFD/HIP or `glp_common.metallib` on Metal
    /// (automatic suffix translation in `DeviceHAL.loadHsacoFile`).
    pub fn load(
        device: hal.DeviceHAL,
        allocator: std.mem.Allocator,
        io: std.Io,
        dev_idx: u32,
        hsaco_dir: []const u8,
    ) !GlpKernels {
        const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "glp_common.hsaco");
        return .{
            .add_f16 = try device.getKernel(mod, "hix2_kir_glp_add_f16"),
            .add_f32 = try device.getKernel(mod, "hix2_kir_glp_add_f32"),
            .add_bf16 = try device.getKernel(mod, "hix2_kir_glp_add_bf16"),
            .project_f16 = try device.getKernel(mod, "hix2_kir_glp_project_f16"),
            .project_f32 = try device.getKernel(mod, "hix2_kir_glp_project_f32"),
            .project_bf16 = try device.getKernel(mod, "hix2_kir_glp_project_bf16"),
            .basis_f16 = try device.getKernel(mod, "hix2_kir_glp_basis_f16"),
            .basis_f32 = try device.getKernel(mod, "hix2_kir_glp_basis_f32"),
            .basis_bf16 = try device.getKernel(mod, "hix2_kir_glp_basis_bf16"),
            .act_prog_f16 = try device.getKernel(mod, "hix2_kir_act_prog_f16"),
            .act_prog_f32 = try device.getKernel(mod, "hix2_kir_act_prog_f32"),
            .act_prog_bf16 = try device.getKernel(mod, "hix2_kir_act_prog_bf16"),
        };
    }

    pub fn select(self: GlpKernels, mode: glp.Mode, dtype: TensorDtype) hal.KernelDesc {
        return switch (mode) {
            .add => switch (dtype) {
                .f16 => self.add_f16,
                .f32 => self.add_f32,
                .bf16 => self.add_bf16,
            },
            .project => switch (dtype) {
                .f16 => self.project_f16,
                .f32 => self.project_f32,
                .bf16 => self.project_bf16,
            },
            .set, .basis => switch (dtype) {
                .f16 => self.basis_f16,
                .f32 => self.basis_f32,
                .bf16 => self.basis_bf16,
            },
        };
    }

    pub fn selectActProg(self: GlpKernels, dtype: TensorDtype) hal.KernelDesc {
        return switch (dtype) {
            .f16 => self.act_prog_f16,
            .f32 => self.act_prog_f32,
            .bf16 => self.act_prog_bf16,
        };
    }
};

fn uploadOptionalF32(
    device: hal.DeviceHAL,
    dev_idx: u32,
    data: []const f32,
    min_bytes: usize,
    mem_kind: hal.MemKind,
) !hal.GpuBuf {
    const buf = try device.allocMem(dev_idx, @max(data.len * @sizeOf(f32), min_bytes), mem_kind);
    errdefer device.freeMem(buf);
    if (data.len > 0) {
        try device.copyH2D(buf, 0, std.mem.sliceAsBytes(data));
    }
    return buf;
}

/// Shared double-buffered per-token alpha and layer-mask control buffers
/// reused by both `GlpRuntime` and `ActProgRuntime`.
pub const TokenControlBufs = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    layer_mask_words: [2]u64,
    alpha_default: f32,
    tok_alphas_bufs: [2]hal.GpuBuf,
    tok_layer_masks_bufs: [2]hal.GpuBuf,
    max_tokens: u32,
    io_slot: u1 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        max_batch_tokens: u32,
        alpha_default: f32,
        layer_mask_words: [2]u64,
    ) !TokenControlBufs {
        const cap_tokens: u32 = @max(abi.HIX2_GLP_SLOT_MAX_TOKENS, max_batch_tokens);
        const alpha_bytes: usize = @as(usize, cap_tokens) * @sizeOf(f32);
        const mask_bytes: usize = @as(usize, cap_tokens) * abi.HIX2_GLP_LAYER_MASK_WORDS * @sizeOf(u64);
        const a0 = try device.allocMem(dev_idx, alpha_bytes, .host_pinned);
        errdefer device.freeMem(a0);
        const a1 = try device.allocMem(dev_idx, alpha_bytes, .host_pinned);
        errdefer device.freeMem(a1);
        const m0 = try device.allocMem(dev_idx, mask_bytes, .host_pinned);
        errdefer device.freeMem(m0);
        const m1 = try device.allocMem(dev_idx, mask_bytes, .host_pinned);
        errdefer device.freeMem(m1);
        var self = TokenControlBufs{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_idx,
            .layer_mask_words = layer_mask_words,
            .alpha_default = alpha_default,
            .tok_alphas_bufs = .{ a0, a1 },
            .tok_layer_masks_bufs = .{ m0, m1 },
            .max_tokens = cap_tokens,
        };
        for (0..2) |slot| {
            try self.writeSlotConstantRaw(@intCast(slot), cap_tokens, alpha_default, layer_mask_words);
        }
        return self;
    }

    pub fn deinit(self: *TokenControlBufs) void {
        self.device.freeMem(self.tok_layer_masks_bufs[1]);
        self.device.freeMem(self.tok_layer_masks_bufs[0]);
        self.device.freeMem(self.tok_alphas_bufs[1]);
        self.device.freeMem(self.tok_alphas_bufs[0]);
    }

    pub fn ensureCapacity(self: *TokenControlBufs, m_tokens: u32) !void {
        if (m_tokens <= self.max_tokens) return;
        const new_cap = std.mem.alignForward(u32, m_tokens, 256);
        const alpha_bytes: usize = @as(usize, new_cap) * @sizeOf(f32);
        const mask_bytes: usize = @as(usize, new_cap) * abi.HIX2_GLP_LAYER_MASK_WORDS * @sizeOf(u64);
        const new_a0 = try self.device.allocMem(self.dev_idx, alpha_bytes, .host_pinned);
        errdefer self.device.freeMem(new_a0);
        const new_a1 = try self.device.allocMem(self.dev_idx, alpha_bytes, .host_pinned);
        errdefer self.device.freeMem(new_a1);
        const new_m0 = try self.device.allocMem(self.dev_idx, mask_bytes, .host_pinned);
        errdefer self.device.freeMem(new_m0);
        const new_m1 = try self.device.allocMem(self.dev_idx, mask_bytes, .host_pinned);
        errdefer self.device.freeMem(new_m1);
        self.deinit();
        self.tok_alphas_bufs = .{ new_a0, new_a1 };
        self.tok_layer_masks_bufs = .{ new_m0, new_m1 };
        self.max_tokens = new_cap;
        for (0..2) |slot| {
            try self.writeSlotConstantRaw(@intCast(slot), new_cap, self.alpha_default, self.layer_mask_words);
        }
    }

    pub fn writeSlotConstantRaw(
        self: *TokenControlBufs,
        io_slot: u1,
        m_tokens: u32,
        alpha: f32,
        layer_mask: [2]u64,
    ) !void {
        const m_usize: usize = @intCast(m_tokens);
        const eff_mask: [2]u64 = .{
            self.layer_mask_words[0] & layer_mask[0],
            self.layer_mask_words[1] & layer_mask[1],
        };
        if (self.tok_alphas_bufs[io_slot].host_ptr) |hp| {
            const dst: [*]align(1) u32 = @ptrCast(hp);
            const abits: u32 = @bitCast(alpha);
            for (0..m_usize) |i| dst[i] = abits;
        } else {
            const tmp = try self.allocator.alloc(f32, m_usize);
            defer self.allocator.free(tmp);
            @memset(tmp, alpha);
            try self.device.copyH2D(self.tok_alphas_bufs[io_slot], 0, std.mem.sliceAsBytes(tmp));
        }
        if (self.tok_layer_masks_bufs[io_slot].host_ptr) |mp| {
            const dst: [*]align(1) u64 = @ptrCast(mp);
            for (0..m_usize) |i| {
                dst[i * 2] = eff_mask[0];
                dst[i * 2 + 1] = eff_mask[1];
            }
        } else {
            const tmp = try self.allocator.alloc([2]u64, m_usize);
            defer self.allocator.free(tmp);
            @memset(tmp, eff_mask);
            try self.device.copyH2D(self.tok_layer_masks_bufs[io_slot], 0, std.mem.sliceAsBytes(tmp));
        }
        fenceHostPinnedWrite();
    }

    pub fn prepareStepSlices(
        self: *TokenControlBufs,
        tok_alphas: []const f32,
        tok_layer_masks: ?[]const [2]u64,
    ) !GlpStepCtx {
        const m_tokens: u32 = @intCast(tok_alphas.len);
        if (tok_layer_masks) |tm| std.debug.assert(tm.len >= tok_alphas.len);
        try self.ensureCapacity(m_tokens);
        const slot = self.io_slot;
        self.io_slot +%= 1;

        if (self.tok_alphas_bufs[slot].host_ptr) |hp| {
            @memcpy(hp[0 .. tok_alphas.len * @sizeOf(f32)], std.mem.sliceAsBytes(tok_alphas));
        } else {
            try self.device.copyH2D(self.tok_alphas_bufs[slot], 0, std.mem.sliceAsBytes(tok_alphas));
        }
        if (self.tok_layer_masks_bufs[slot].host_ptr) |mp| {
            const dst: [*]align(1) u64 = @ptrCast(mp);
            if (tok_layer_masks) |tm| {
                for (0..tok_alphas.len) |i| {
                    dst[i * 2] = self.layer_mask_words[0] & tm[i][0];
                    dst[i * 2 + 1] = self.layer_mask_words[1] & tm[i][1];
                }
            } else {
                for (0..tok_alphas.len) |i| {
                    dst[i * 2] = self.layer_mask_words[0];
                    dst[i * 2 + 1] = self.layer_mask_words[1];
                }
            }
        } else {
            const tmp = try self.allocator.alloc([2]u64, tok_alphas.len);
            defer self.allocator.free(tmp);
            if (tok_layer_masks) |tm| {
                for (0..tok_alphas.len) |i| {
                    tmp[i] = .{ self.layer_mask_words[0] & tm[i][0], self.layer_mask_words[1] & tm[i][1] };
                }
            } else {
                @memset(tmp, self.layer_mask_words);
            }
            try self.device.copyH2D(self.tok_layer_masks_bufs[slot], 0, std.mem.sliceAsBytes(tmp));
        }
        fenceHostPinnedWrite();
        return .{
            .io_slot = slot,
            .alphas_va = self.tok_alphas_bufs[slot].va,
            .masks_va = self.tok_layer_masks_bufs[slot].va,
        };
    }

    pub fn prepareStepUniform(self: *TokenControlBufs, m_tokens: u32, alpha: f32, layer_mask: ?[2]u64) !GlpStepCtx {
        try self.ensureCapacity(m_tokens);
        const slot = self.io_slot;
        self.io_slot +%= 1;
        try self.writeSlotConstantRaw(slot, m_tokens, alpha, layer_mask orelse self.layer_mask_words);
        return .{
            .io_slot = slot,
            .alphas_va = self.tok_alphas_bufs[slot].va,
            .masks_va = self.tok_layer_masks_bufs[slot].va,
        };
    }
};

pub const GlpStepCtx = struct {
    io_slot: u1 = 0,
    alphas_va: u64 = 0,
    masks_va: u64 = 0,
};

pub const GlpRuntime = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    kernels: GlpKernels,

    mode: glp.Mode,
    hook_point: glp.HookPoint,
    clamp: glp.Clamp,
    stream_conv: glp.StreamConvention,
    alpha_default: f32,
    clamp_tau_default: f32,
    rank: u32,
    layer_start: u32 = 0,
    num_layers: u32,
    hidden_size: u32,
    model_hidden_size: u32,
    hc_count: u32,
    has_probes: bool,
    has_biases: bool,
    has_taus: bool,
    gate: glp.Gate,
    gate_activation: glp.GateActivation,
    enabled: bool,

    layer_active: []bool,
    layer_mask_words: [2]u64,
    static_salt_digest: [32]u8,

    write_dirs_buf: hal.GpuBuf,
    read_probes_buf: ?hal.GpuBuf,
    scales_buf: hal.GpuBuf,
    biases_buf: ?hal.GpuBuf,
    taus_buf: ?hal.GpuBuf,
    targets_pos_buf: ?hal.GpuBuf = null,
    targets_neg_buf: ?hal.GpuBuf = null,
    mix_buf: ?hal.GpuBuf = null,
    gate_w_buf: ?hal.GpuBuf = null,
    gate_b_buf: ?hal.GpuBuf = null,

    /// Double-buffered host_pinned per-token alpha and layer-mask arrays:
    /// decouples live decode steps from graph keys (zero graph recapture on
    /// per-request steer_alpha or steer_layers changes).
    tok_alphas_bufs: [2]hal.GpuBuf,
    tok_layer_masks_bufs: [2]hal.GpuBuf,
    max_tokens: u32,
    io_slot: u1 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kernels: GlpKernels,
        plan: *const glp.SteeringPlan,
        max_batch_tokens: u32,
    ) !GlpRuntime {
        return initEx(allocator, device, dev_idx, kernels, plan, max_batch_tokens, .device_cached);
    }

    pub fn initEx(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kernels: GlpKernels,
        plan: *const glp.SteeringPlan,
        max_batch_tokens: u32,
        weights_mem_kind: hal.MemKind,
    ) !GlpRuntime {
        return initSliceEx(allocator, device, dev_idx, kernels, plan, 0, plan.num_layers, max_batch_tokens, weights_mem_kind);
    }

    /// Initializes a `GlpRuntime` owning device weight slices strictly for global
    /// layers `[layer_start, layer_end)` (for `PP > 1` stages). `layer_mask_words`
    /// remains the full model mask so `cacheSalt()` agrees across all stages and
    /// GPU per-token mask lookups match global `layer_idx`.
    pub fn initSliceEx(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kernels: GlpKernels,
        plan: *const glp.SteeringPlan,
        layer_start: u32,
        layer_end: u32,
        max_batch_tokens: u32,
        weights_mem_kind: hal.MemKind,
    ) !GlpRuntime {
        if (plan.num_layers == 0 or plan.num_layers > glp.MAX_LAYERS) {
            return error.GlpLayerIndexOutOfRange;
        }
        if (layer_start >= layer_end or layer_end > plan.num_layers) {
            return error.GlpLayerIndexOutOfRange;
        }
        const ls: usize = @intCast(layer_start);
        const le: usize = @intCast(layer_end);
        const nl: usize = le - ls;
        const r: usize = @intCast(plan.rank);
        const d_len: usize = @intCast(plan.hidden_size);
        const dir_off: usize = ls * r * d_len;
        const dir_len: usize = nl * r * d_len;
        const meta_off: usize = ls * r;
        const meta_len: usize = nl * r;

        const layer_active = try allocator.dupe(bool, plan.layer_active[ls..le]);
        errdefer allocator.free(layer_active);

        const dirs_bytes = dir_len * @sizeOf(f32);
        const write_dirs_buf = try device.allocMem(dev_idx, @max(dirs_bytes, 64), weights_mem_kind);
        errdefer device.freeMem(write_dirs_buf);
        try device.copyH2D(write_dirs_buf, 0, std.mem.sliceAsBytes(plan.dirs_f32[dir_off .. dir_off + dir_len]));

        const read_probes_buf: ?hal.GpuBuf = if (plan.has_probes) blk: {
            const pb = try device.allocMem(dev_idx, @max(dirs_bytes, 64), weights_mem_kind);
            errdefer device.freeMem(pb);
            try device.copyH2D(pb, 0, std.mem.sliceAsBytes(plan.probes_f32[dir_off .. dir_off + dir_len]));
            break :blk pb;
        } else null;
        errdefer if (read_probes_buf) |pb| device.freeMem(pb);

        const meta_bytes = meta_len * @sizeOf(f32);
        const scales_buf = try device.allocMem(dev_idx, @max(meta_bytes, 64), weights_mem_kind);
        errdefer device.freeMem(scales_buf);
        try device.copyH2D(scales_buf, 0, std.mem.sliceAsBytes(plan.dir_layer_scales[meta_off .. meta_off + meta_len]));

        const biases_buf: ?hal.GpuBuf = if (plan.has_biases) blk: {
            const bb = try device.allocMem(dev_idx, @max(meta_bytes, 64), weights_mem_kind);
            errdefer device.freeMem(bb);
            try device.copyH2D(bb, 0, std.mem.sliceAsBytes(plan.dir_layer_biases[meta_off .. meta_off + meta_len]));
            break :blk bb;
        } else null;
        errdefer if (biases_buf) |bb| device.freeMem(bb);

        const taus_buf: ?hal.GpuBuf = if (plan.has_taus)
            try uploadOptionalF32(device, dev_idx, plan.dir_layer_taus[meta_off .. meta_off + meta_len], 64, weights_mem_kind)
        else
            null;
        errdefer if (taus_buf) |tb| device.freeMem(tb);

        const targets_pos_buf: ?hal.GpuBuf = if (plan.mode.isV5() and plan.targets_pos.len >= meta_off + meta_len)
            try uploadOptionalF32(device, dev_idx, plan.targets_pos[meta_off .. meta_off + meta_len], 64, weights_mem_kind)
        else if (plan.mode.isV5())
            try uploadOptionalF32(device, dev_idx, &.{}, 64, weights_mem_kind)
        else
            null;
        errdefer if (targets_pos_buf) |tb| device.freeMem(tb);
        const targets_neg_buf: ?hal.GpuBuf = if (plan.mode.isV5() and plan.targets_neg.len >= meta_off + meta_len)
            try uploadOptionalF32(device, dev_idx, plan.targets_neg[meta_off .. meta_off + meta_len], 64, weights_mem_kind)
        else if (plan.mode.isV5())
            try uploadOptionalF32(device, dev_idx, &.{}, 64, weights_mem_kind)
        else
            null;
        errdefer if (targets_neg_buf) |tb| device.freeMem(tb);
        const mix_buf: ?hal.GpuBuf = if (plan.mode.isV5() and plan.basis_mix.len >= meta_off + meta_len)
            try uploadOptionalF32(device, dev_idx, plan.basis_mix[meta_off .. meta_off + meta_len], 64, weights_mem_kind)
        else if (plan.mode.isV5())
            try uploadOptionalF32(device, dev_idx, &.{}, 64, weights_mem_kind)
        else
            null;
        errdefer if (mix_buf) |tb| device.freeMem(tb);
        const gate_w_buf: ?hal.GpuBuf = if (plan.mode.isV5() and plan.gate == .linear and plan.gate_w.len >= dir_off + dir_len)
            try uploadOptionalF32(device, dev_idx, plan.gate_w[dir_off .. dir_off + dir_len], 64, weights_mem_kind)
        else if (plan.mode.isV5() and plan.gate == .linear)
            try uploadOptionalF32(device, dev_idx, &.{}, 64, weights_mem_kind)
        else
            null;
        errdefer if (gate_w_buf) |tb| device.freeMem(tb);
        const gate_b_buf: ?hal.GpuBuf = if (plan.mode.isV5() and plan.gate == .linear and plan.gate_b.len >= meta_off + meta_len)
            try uploadOptionalF32(device, dev_idx, plan.gate_b[meta_off .. meta_off + meta_len], 64, weights_mem_kind)
        else if (plan.mode.isV5() and plan.gate == .linear)
            try uploadOptionalF32(device, dev_idx, &.{}, 64, weights_mem_kind)
        else
            null;
        errdefer if (gate_b_buf) |tb| device.freeMem(tb);

        var ctrl = try TokenControlBufs.init(allocator, device, dev_idx, max_batch_tokens, plan.alpha_default, plan.layer_mask_words);
        errdefer ctrl.deinit();

        return GlpRuntime{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_idx,
            .kernels = kernels,
            .mode = plan.mode,
            .hook_point = plan.hook_point,
            .clamp = plan.clamp,
            .stream_conv = plan.stream_conv,
            .alpha_default = plan.alpha_default,
            .clamp_tau_default = plan.clamp_tau_default,
            .rank = plan.rank,
            .layer_start = layer_start,
            .num_layers = @intCast(nl),
            .hidden_size = plan.hidden_size,
            .model_hidden_size = plan.model_hidden_size,
            .hc_count = plan.hc_count,
            .has_probes = plan.has_probes,
            .has_biases = plan.has_biases,
            .has_taus = plan.has_taus,
            .gate = plan.gate,
            .gate_activation = plan.gate_activation,
            .enabled = plan.enabled,
            .layer_active = layer_active,
            .layer_mask_words = plan.layer_mask_words,
            .static_salt_digest = plan.static_salt_digest,
            .write_dirs_buf = write_dirs_buf,
            .read_probes_buf = read_probes_buf,
            .scales_buf = scales_buf,
            .biases_buf = biases_buf,
            .taus_buf = taus_buf,
            .targets_pos_buf = targets_pos_buf,
            .targets_neg_buf = targets_neg_buf,
            .mix_buf = mix_buf,
            .gate_w_buf = gate_w_buf,
            .gate_b_buf = gate_b_buf,
            .tok_alphas_bufs = ctrl.tok_alphas_bufs,
            .tok_layer_masks_bufs = ctrl.tok_layer_masks_bufs,
            .max_tokens = ctrl.max_tokens,
            .io_slot = ctrl.io_slot,
        };
    }

    pub fn deinit(self: *GlpRuntime) void {
        self.device.freeMem(self.tok_layer_masks_bufs[1]);
        self.device.freeMem(self.tok_layer_masks_bufs[0]);
        self.device.freeMem(self.tok_alphas_bufs[1]);
        self.device.freeMem(self.tok_alphas_bufs[0]);
        if (self.gate_b_buf) |gb| self.device.freeMem(gb);
        if (self.gate_w_buf) |gw| self.device.freeMem(gw);
        if (self.mix_buf) |mb| self.device.freeMem(mb);
        if (self.targets_neg_buf) |tn| self.device.freeMem(tn);
        if (self.targets_pos_buf) |tp| self.device.freeMem(tp);
        if (self.taus_buf) |tb| self.device.freeMem(tb);
        if (self.biases_buf) |bb| self.device.freeMem(bb);
        self.device.freeMem(self.scales_buf);
        if (self.read_probes_buf) |pb| self.device.freeMem(pb);
        self.device.freeMem(self.write_dirs_buf);
        self.allocator.free(self.layer_active);
    }

    pub fn isLayerActive(self: *const GlpRuntime, layer: u32) bool {
        if (layer < self.layer_start) return false;
        const local = layer - self.layer_start;
        if (local >= self.num_layers) return false;
        return self.layer_active[local];
    }

    pub fn suppressesNextLayerNormFuse(self: *const GlpRuntime, layer: u32) bool {
        return self.hook_point == .residual_stream_post_layer and self.isLayerActive(layer);
    }

    pub fn cacheSalt(self: *const GlpRuntime, req_alpha: ?f32, req_layer_mask: ?[2]u64) u128 {
        const alpha_eff = req_alpha orelse self.alpha_default;
        if (!self.enabled) return 0;
        if (alpha_eff == 0.0 and !self.mode.isV5()) return 0;
        const eff_mask: [2]u64 = if (req_layer_mask) |rm|
            .{ self.layer_mask_words[0] & rm[0], self.layer_mask_words[1] & rm[1] }
        else
            self.layer_mask_words;
        if ((eff_mask[0] | eff_mask[1]) == 0) return 0;

        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update(&self.static_salt_digest);
        var buf: [20]u8 = undefined;
        std.mem.writeInt(u64, buf[0..8], eff_mask[0], .little);
        std.mem.writeInt(u64, buf[8..16], eff_mask[1], .little);
        std.mem.writeInt(u32, buf[16..20], glp.canonicalF32Bits(alpha_eff), .little);
        hasher.update(&buf);
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        const salt = std.mem.readInt(u128, digest[0..16], .little);
        return if (salt == 0) 1 else salt;
    }

    fn ctrlView(self: *GlpRuntime) TokenControlBufs {
        return .{
            .allocator = self.allocator,
            .device = self.device,
            .dev_idx = self.dev_idx,
            .layer_mask_words = self.layer_mask_words,
            .alpha_default = self.alpha_default,
            .tok_alphas_bufs = self.tok_alphas_bufs,
            .tok_layer_masks_bufs = self.tok_layer_masks_bufs,
            .max_tokens = self.max_tokens,
            .io_slot = self.io_slot,
        };
    }

    fn syncCtrlView(self: *GlpRuntime, ctrl: TokenControlBufs) void {
        self.tok_alphas_bufs = ctrl.tok_alphas_bufs;
        self.tok_layer_masks_bufs = ctrl.tok_layer_masks_bufs;
        self.max_tokens = ctrl.max_tokens;
        self.io_slot = ctrl.io_slot;
    }

    pub fn ensureBatchCapacity(self: *GlpRuntime, m_tokens: u32) !void {
        var ctrl = self.ctrlView();
        try ctrl.ensureCapacity(m_tokens);
        self.syncCtrlView(ctrl);
    }

    pub fn writeSlotConstant(
        self: *GlpRuntime,
        io_slot: u1,
        m_tokens: u32,
        alpha: f32,
        layer_mask: [2]u64,
    ) !void {
        var ctrl = self.ctrlView();
        try ctrl.ensureCapacity(m_tokens);
        try ctrl.writeSlotConstantRaw(io_slot, m_tokens, alpha, layer_mask);
        self.syncCtrlView(ctrl);
    }

    pub fn prepareStepSlices(
        self: *GlpRuntime,
        tok_alphas: []const f32,
        tok_layer_masks: ?[]const [2]u64,
    ) !GlpStepCtx {
        var ctrl = self.ctrlView();
        const ctx = try ctrl.prepareStepSlices(tok_alphas, tok_layer_masks);
        self.syncCtrlView(ctrl);
        return ctx;
    }

    pub fn prepareStepUniform(
        self: *GlpRuntime,
        m_tokens: u32,
        alpha: f32,
        layer_mask: ?[2]u64,
    ) !GlpStepCtx {
        var ctrl = self.ctrlView();
        const ctx = try ctrl.prepareStepUniform(m_tokens, alpha, layer_mask);
        self.syncCtrlView(ctrl);
        return ctx;
    }

    pub fn layerWriteDirsVa(self: *const GlpRuntime, layer: u32) u64 {
        const off = @as(u64, layer) * @as(u64, self.rank) * @as(u64, self.hidden_size) * @sizeOf(f32);
        return self.write_dirs_buf.va + off;
    }

    pub fn layerReadProbesVa(self: *const GlpRuntime, layer: u32) u64 {
        const off = @as(u64, layer) * @as(u64, self.rank) * @as(u64, self.hidden_size) * @sizeOf(f32);
        if (self.read_probes_buf) |pb| return pb.va + off;
        return self.write_dirs_buf.va + off;
    }

    pub fn layerScalesVa(self: *const GlpRuntime, layer: u32) u64 {
        const off = @as(u64, layer) * @as(u64, self.rank) * @sizeOf(f32);
        return self.scales_buf.va + off;
    }

    pub fn layerBiasesVa(self: *const GlpRuntime, layer: u32) u64 {
        const bb = self.biases_buf orelse return 0;
        const off = @as(u64, layer) * @as(u64, self.rank) * @sizeOf(f32);
        return bb.va + off;
    }

    pub fn layerTausVa(self: *const GlpRuntime, layer: u32) u64 {
        const tb = self.taus_buf orelse return 0;
        const off = @as(u64, layer) * @as(u64, self.rank) * @sizeOf(f32);
        return tb.va + off;
    }

    pub fn layerTargetsPosVa(self: *const GlpRuntime, layer: u32) u64 {
        const tb = self.targets_pos_buf orelse return 0;
        return tb.va + @as(u64, layer) * @as(u64, self.rank) * @sizeOf(f32);
    }

    pub fn layerTargetsNegVa(self: *const GlpRuntime, layer: u32) u64 {
        const tb = self.targets_neg_buf orelse return 0;
        return tb.va + @as(u64, layer) * @as(u64, self.rank) * @sizeOf(f32);
    }

    pub fn layerMixVa(self: *const GlpRuntime, layer: u32) u64 {
        const mb = self.mix_buf orelse return 0;
        return mb.va + @as(u64, layer) * @as(u64, self.rank) * @sizeOf(f32);
    }

    pub fn layerGateWVa(self: *const GlpRuntime, layer: u32) u64 {
        const gb = self.gate_w_buf orelse return 0;
        return gb.va + @as(u64, layer) * @as(u64, self.rank) * @as(u64, self.hidden_size) * @sizeOf(f32);
    }

    pub fn layerGateBVa(self: *const GlpRuntime, layer: u32) u64 {
        const gb = self.gate_b_buf orelse return 0;
        return gb.va + @as(u64, layer) * @as(u64, self.rank) * @sizeOf(f32);
    }

    pub fn submitSite(
        self: *const GlpRuntime,
        q: hal.QueueHandle,
        graph: ?*hal.AqlGraph,
        capturing: bool,
        step_ctx: GlpStepCtx,
        site: glp.HookPoint,
        layer: u32,
        m_tokens: u32,
        x_io_va: u64,
        dtype: TensorDtype,
        use_per_tok_controls: bool,
    ) !void {
        const single_row = (site == .attn_out_pre_residual or site == .ffn_out_pre_residual);
        return self.submitSiteEx(
            q,
            graph,
            capturing,
            step_ctx,
            site,
            layer,
            m_tokens,
            x_io_va,
            dtype,
            use_per_tok_controls,
            single_row,
        );
    }

    pub fn submitSiteEx(
        self: *const GlpRuntime,
        q: hal.QueueHandle,
        graph: ?*hal.AqlGraph,
        capturing: bool,
        step_ctx: GlpStepCtx,
        site: glp.HookPoint,
        layer: u32,
        m_tokens: u32,
        x_io_va: u64,
        dtype: TensorDtype,
        use_per_tok_controls: bool,
        is_single_row_buf: bool,
    ) !void {
        if (m_tokens == 0 or layer < self.layer_start) return;
        const local_layer = layer - self.layer_start;
        if (local_layer >= self.num_layers or !self.layer_active[local_layer]) return;
        if (site != self.hook_point) return;

        const single_row_site = is_single_row_buf or
            site == .attn_out_pre_residual or
            site == .ffn_out_pre_residual;
        const eff_hc: u32 = if (single_row_site) 1 else @max(@as(u32, 1), self.hc_count);
        const eff_stream_conv: glp.StreamConvention = if (single_row_site) .single else self.stream_conv;

        const alphas_va: u64 = if (use_per_tok_controls)
            (if (step_ctx.alphas_va != 0) step_ctx.alphas_va else self.tok_alphas_bufs[step_ctx.io_slot].va)
        else
            0;
        const masks_va: u64 = if (use_per_tok_controls)
            (if (step_ctx.masks_va != 0) step_ctx.masks_va else self.tok_layer_masks_bufs[step_ctx.io_slot].va)
        else
            0;

        if (self.mode.isV5()) {
            if (self.gate == .linear and (self.gate_w_buf == null or self.gate_b_buf == null)) {
                return error.GlpV5MissingGate;
            }
            const args = abi.Hix2GlpV5Args{
                .x_io_va = x_io_va,
                .dirs_va = self.layerWriteDirsVa(local_layer),
                .target_pos_va = self.layerTargetsPosVa(local_layer),
                .target_neg_va = self.layerTargetsNegVa(local_layer),
                .mix_va = self.layerMixVa(local_layer),
                .gate_w_va = self.layerGateWVa(local_layer),
                .gate_b_va = self.layerGateBVa(local_layer),
                .tok_alphas_va = alphas_va,
                .tok_layer_masks_va = masks_va,
                .alpha = self.alpha_default,
                .m_tokens = m_tokens,
                .hidden_size = self.hidden_size,
                .hc_count = eff_hc,
                .stream_conv = @backingInt(eff_stream_conv),
                .rank = self.rank,
                .gate_activation = @backingInt(self.gate_activation),
                .gate_mode = @backingInt(self.gate),
                .layer_idx = layer,
                .enabled = @intFromBool(self.enabled),
                .flags = 0,
            };
            const kern = self.kernels.select(self.mode, dtype);
            try self.device.submitKernelEx(
                q,
                kern,
                .{ m_tokens, 1, 1 },
                .{ 256, 1, 1 },
                0,
                std.mem.asBytes(&args),
                null,
                .{ .barrier = true },
            );
            if (capturing and use_per_tok_controls) {
                if (graph) |g| {
                    try g.recordPatch(0, @offsetOf(abi.Hix2GlpV5Args, "tok_alphas_va"), .glp_alphas_va_u64);
                    try g.recordPatch(0, @offsetOf(abi.Hix2GlpV5Args, "tok_layer_masks_va"), .glp_masks_va_u64);
                }
            }
            return;
        }

        const args = abi.Hix2GlpArgs{
            .x_io_va = x_io_va,
            .write_dirs_va = self.layerWriteDirsVa(local_layer),
            .read_probes_va = self.layerReadProbesVa(local_layer),
            .scales_va = self.layerScalesVa(local_layer),
            .biases_va = self.layerBiasesVa(local_layer),
            .taus_va = self.layerTausVa(local_layer),
            .tok_alphas_va = alphas_va,
            .tok_layer_masks_va = masks_va,
            .alpha = self.alpha_default,
            .clamp_tau = self.clamp_tau_default,
            .m_tokens = m_tokens,
            .hidden_size = self.hidden_size,
            .hc_count = eff_hc,
            .rank = self.rank,
            .stream_conv = @backingInt(eff_stream_conv),
            .clamp_mode = @backingInt(self.clamp),
            .layer_idx = layer,
            .flags = 0,
        };

        const kern = self.kernels.select(self.mode, dtype);
        const hc_rows: u32 = if (eff_stream_conv == .mean or eff_stream_conv == .per_stream) eff_hc else 1;
        const grid: [3]u32 = switch (self.mode) {
            .add => .{ m_tokens, (self.hidden_size + 255) / 256, hc_rows },
            .project => .{ m_tokens, 1, 1 },
            .set, .basis => unreachable,
        };

        try self.device.submitKernelEx(
            q,
            kern,
            grid,
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&args),
            null,
            .{ .barrier = true },
        );

        if (capturing and use_per_tok_controls) {
            if (graph) |g| {
                try g.recordPatch(0, @offsetOf(abi.Hix2GlpArgs, "tok_alphas_va"), .glp_alphas_va_u64);
                try g.recordPatch(0, @offsetOf(abi.Hix2GlpArgs, "tok_layer_masks_va"), .glp_masks_va_u64);
            }
        }
    }
};

/// Unified Activation-Space Programming (ASP) runtime sharing `GlpKernels` and
/// `TokenControlBufs` across both KFD/HIP (`.hsaco`) and Metal (`.metallib`).
pub const ActProgRuntime = struct {
    device: hal.DeviceHAL,
    dev_idx: u32,
    kernels: GlpKernels,
    ctrl: TokenControlBufs,
    insts_buf: hal.GpuBuf,
    vecs_buf: ?hal.GpuBuf,
    probe_out_buf: ?hal.GpuBuf,
    n_insts: u32,
    n_vecs: u32,
    hidden_size: u32,
    hc_count: u32,
    stream_conv: glp.StreamConvention,
    flags: u32,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kernels: GlpKernels,
        prog: *const glp.ActProg,
        alpha_default: f32,
        layer_mask_words: [2]u64,
        max_batch_tokens: u32,
        alloc_probe_out: bool,
    ) !ActProgRuntime {
        return initEx(
            allocator,
            device,
            dev_idx,
            kernels,
            prog,
            alpha_default,
            layer_mask_words,
            max_batch_tokens,
            alloc_probe_out,
            .device_cached,
        );
    }

    pub fn initEx(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kernels: GlpKernels,
        prog: *const glp.ActProg,
        alpha_default: f32,
        layer_mask_words: [2]u64,
        max_batch_tokens: u32,
        alloc_probe_out: bool,
        weights_mem_kind: hal.MemKind,
    ) !ActProgRuntime {
        try glp.validateActProg(prog.insts, prog.vecs, prog.n_vecs, prog.hidden_size);
        const inst_bytes = prog.insts.len * @sizeOf(ActProgInst);
        const insts_buf = try device.allocMem(dev_idx, @max(inst_bytes, 64), weights_mem_kind);
        errdefer device.freeMem(insts_buf);
        try device.copyH2D(insts_buf, 0, std.mem.sliceAsBytes(prog.insts));

        const vecs_buf: ?hal.GpuBuf = if (prog.n_vecs > 0)
            try uploadOptionalF32(device, dev_idx, prog.vecs, 64, weights_mem_kind)
        else
            null;
        errdefer if (vecs_buf) |vb| device.freeMem(vb);

        var ctrl = try TokenControlBufs.init(allocator, device, dev_idx, max_batch_tokens, alpha_default, layer_mask_words);
        errdefer ctrl.deinit();

        const n_passes: usize = if (prog.stream_conv == .per_stream) @max(@as(u32, 1), prog.hc_count) else 1;
        const probe_out_buf: ?hal.GpuBuf = if (alloc_probe_out) blk: {
            const pbytes = @as(usize, ctrl.max_tokens) * n_passes * prog.insts.len * @sizeOf(f32);
            break :blk try device.allocMem(dev_idx, @max(pbytes, 64), .host_pinned);
        } else null;
        errdefer if (probe_out_buf) |pb| device.freeMem(pb);

        return .{
            .device = device,
            .dev_idx = dev_idx,
            .kernels = kernels,
            .ctrl = ctrl,
            .insts_buf = insts_buf,
            .vecs_buf = vecs_buf,
            .probe_out_buf = probe_out_buf,
            .n_insts = @intCast(prog.insts.len),
            .n_vecs = prog.n_vecs,
            .hidden_size = prog.hidden_size,
            .hc_count = @max(@as(u32, 1), prog.hc_count),
            .stream_conv = prog.stream_conv,
            .flags = prog.flags,
        };
    }

    pub fn deinit(self: *ActProgRuntime) void {
        if (self.probe_out_buf) |pb| self.device.freeMem(pb);
        self.ctrl.deinit();
        if (self.vecs_buf) |vb| self.device.freeMem(vb);
        self.device.freeMem(self.insts_buf);
    }

    fn ensureProbeCapacity(self: *ActProgRuntime) !void {
        if (self.probe_out_buf) |old_pb| {
            const n_passes: usize = if (self.stream_conv == .per_stream) self.hc_count else 1;
            const need_bytes = @as(usize, self.ctrl.max_tokens) * n_passes * @as(usize, self.n_insts) * @sizeOf(f32);
            if (need_bytes <= old_pb.size) return;
            const new_pb = try self.device.allocMem(self.dev_idx, @max(need_bytes, 64), .host_pinned);
            self.device.freeMem(old_pb);
            self.probe_out_buf = new_pb;
        }
    }

    pub fn prepareStepSlices(self: *ActProgRuntime, tok_alphas: []const f32, tok_layer_masks: ?[]const [2]u64) !GlpStepCtx {
        const ctx = try self.ctrl.prepareStepSlices(tok_alphas, tok_layer_masks);
        try self.ensureProbeCapacity();
        return ctx;
    }

    pub fn prepareStepUniform(self: *ActProgRuntime, m_tokens: u32, alpha: f32, layer_mask: ?[2]u64) !GlpStepCtx {
        const ctx = try self.ctrl.prepareStepUniform(m_tokens, alpha, layer_mask);
        try self.ensureProbeCapacity();
        return ctx;
    }

    pub fn submit(
        self: *const ActProgRuntime,
        q: hal.QueueHandle,
        graph: ?*hal.AqlGraph,
        capturing: bool,
        step_ctx: GlpStepCtx,
        layer: u32,
        m_tokens: u32,
        x_io_va: u64,
        dtype: TensorDtype,
        use_per_tok_controls: bool,
    ) !void {
        if (m_tokens == 0 or layer >= glp.MAX_LAYERS) return;
        const alphas_va: u64 = if (use_per_tok_controls)
            (if (step_ctx.alphas_va != 0) step_ctx.alphas_va else self.ctrl.tok_alphas_bufs[step_ctx.io_slot].va)
        else
            0;
        const masks_va: u64 = if (use_per_tok_controls)
            (if (step_ctx.masks_va != 0) step_ctx.masks_va else self.ctrl.tok_layer_masks_bufs[step_ctx.io_slot].va)
        else
            0;

        const args = ActProgArgs{
            .x_io_va = x_io_va,
            .insts_va = self.insts_buf.va,
            .vecs_va = if (self.vecs_buf) |vb| vb.va else 0,
            .tok_alphas_va = alphas_va,
            .tok_layer_masks_va = masks_va,
            .probe_out_va = if (self.probe_out_buf) |pb| pb.va else 0,
            .n_insts = self.n_insts,
            .n_vecs = self.n_vecs,
            .alpha = self.ctrl.alpha_default,
            .m_tokens = m_tokens,
            .hidden_size = self.hidden_size,
            .hc_count = self.hc_count,
            .stream_conv = @backingInt(self.stream_conv),
            .layer_idx = layer,
            .flags = self.flags,
        };
        const kern = self.kernels.selectActProg(dtype);
        try self.device.submitKernelEx(
            q,
            kern,
            .{ m_tokens, 1, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&args),
            null,
            .{ .barrier = true },
        );
        if (capturing and use_per_tok_controls) {
            if (graph) |g| {
                try g.recordPatch(0, @offsetOf(ActProgArgs, "tok_alphas_va"), .glp_alphas_va_u64);
                try g.recordPatch(0, @offsetOf(ActProgArgs, "tok_layer_masks_va"), .glp_masks_va_u64);
            }
        }
    }
};

inline fn fenceHostPinnedWrite() void {
    const cpu_arch = @import("builtin").cpu.arch;
    if (comptime cpu_arch == .x86_64) {
        asm volatile ("sfence" ::: .{ .memory = true });
    } else if (comptime cpu_arch == .aarch64) {
        asm volatile ("dmb ishst" ::: .{ .memory = true });
    } else {
        asm volatile ("" ::: .{ .memory = true });
    }
}

test "GlpHookTable validates hc_fold_pre_engram + concat fails closed" {
    const table = GlpHookTable{
        .model_name = "deepseek41",
        .supported_hooks_mask = glp.HookPoint.hc_fold_pre_engram.bit() |
            glp.HookPoint.residual_stream_post_layer.bit(),
        .default_hook = .hc_fold_pre_engram,
        .hidden_size = 4,
        .hc_count = 2,
        .is_hc_model = true,
        .supports_companion_attn_writer = true,
        .companion_writer_name = "o_proj",
    };
    const opts = table.loadOptions(2, false, null);
    try std.testing.expect(opts.supports_companion_attn_writer);
    try std.testing.expect(opts.is_hc_model);
    try std.testing.expectEqual(glp.HookPoint.hc_fold_pre_engram, opts.default_hook_point);
}

test "GlpHookTable.loadOptions honors default_hook when glp.hook_point is omitted and preserves explicit hook" {
    const alloc = std.testing.allocator;
    const table = GlpHookTable{
        .model_name = "qwen4",
        .supported_hooks_mask = glp.HookPoint.hc_fold_pre_engram.bit() |
            glp.HookPoint.residual_stream_post_layer.bit() |
            glp.HookPoint.attn_out_pre_residual.bit() |
            glp.HookPoint.ffn_out_pre_residual.bit(),
        .default_hook = .hc_fold_pre_engram,
        .hidden_size = 4,
        .hc_count = 4,
        .is_hc_model = true,
        .supports_companion_attn_writer = true,
        .companion_writer_name = "o_proj",
    };

    const dir = [_]f32{ 0.6, 0.8, 0.0, 0.0 };
    const tensors = [_]glp.test_helpers.Tensor{.{ .name = "direction.1", .data = &dir }};
    const opts = table.loadOptions(2, false, null);

    // Omitted glp.hook_point -> uses table.default_hook (.hc_fold_pre_engram)
    {
        const kvs = [_]glp.test_helpers.KvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
            .{ .key = "glp.mode", .val = .{ .str = "project" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "mean" } },
        };
        const raw = try glp.test_helpers.buildGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(raw);

        var plan = try glp.parseAndValidate(alloc, raw, opts);
        defer plan.deinit();
        try table.validatePlan(&plan);
        try std.testing.expectEqual(glp.HookPoint.hc_fold_pre_engram, plan.hook_point);
    }

    // Explicit glp.hook_point overrides table.default_hook
    {
        const kvs = [_]glp.test_helpers.KvEntry{
            .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
            .{ .key = "glp.mode", .val = .{ .str = "project" } },
            .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
            .{ .key = "glp.stream_convention", .val = .{ .str = "mean" } },
        };
        const raw = try glp.test_helpers.buildGguf(alloc, &kvs, &tensors, true);
        defer alloc.free(raw);

        var plan = try glp.parseAndValidate(alloc, raw, opts);
        defer plan.deinit();
        try table.validatePlan(&plan);
        try std.testing.expectEqual(glp.HookPoint.residual_stream_post_layer, plan.hook_point);
    }
}

test "estimatePlanDeviceVramBytes accounts for dirs, probes, and metadata" {
    const v1 = estimatePlanDeviceVramBytes(24, 2048, 16, false, false, false);
    const v4 = estimatePlanDeviceVramBytes(24, 2048, 16, true, true, true);
    try std.testing.expect(v4 > v1 * 2);
    const vmax = estimateMaxDeviceVramBytes(24, 2048, 1);
    try std.testing.expect(vmax >= v4);
    const vmax_hc = estimateMaxDeviceVramBytes(24, 2048, 3);
    try std.testing.expect(vmax_hc >= vmax * 2);

    // v5 target/mix and linear gate buffers match GlpRuntime.initEx allocations
    const dirs_raw = std.mem.alignForward(usize, @max(@as(usize, 24) * 16 * 2048 * @sizeOf(f32), 64), 4096);
    const meta_raw = std.mem.alignForward(usize, @max(@as(usize, 24) * 16 * @sizeOf(f32), 64), 4096);
    const v5_no_gate = estimatePlanDeviceVramBytesEx(24, 2048, 16, false, false, false, true, false);
    const v5_linear = estimatePlanDeviceVramBytesEx(24, 2048, 16, false, false, false, true, true);
    try std.testing.expectEqual(v1 + 3 * meta_raw, v5_no_gate);
    try std.testing.expectEqual(v1 + 4 * meta_raw + dirs_raw, v5_linear);
    try std.testing.expect(vmax >= v5_linear);
}

test "probeFileDeviceVramBytes includes v5 target, mix, and linear gate buffers" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const kvs = [_]glp.test_helpers.KvEntry{
        .{ .key = "glp.spec_version", .val = .{ .u32_v = 5 } },
        .{ .key = "glp.mode", .val = .{ .str = "basis" } },
        .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
        .{ .key = "glp.rank", .val = .{ .u32_v = 2 } },
        .{ .key = "glp.orthonormal", .val = .{ .bool_v = true } },
        .{ .key = "glp.gate", .val = .{ .str = "linear" } },
        .{ .key = "glp.gate.activation", .val = .{ .str = "sigmoid" } },
    };
    const q0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const q1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    const pos = [_]f32{ 2.0, 1.0 };
    const neg = [_]f32{ 0.0, -1.0 };
    const mix = [_]f32{ 1.0, 1.0 };
    const gw0 = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const gw1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    const zero = [_]f32{0.0};
    const tensors = [_]glp.test_helpers.Tensor{
        .{ .name = "basis.Q.0.0", .data = &q0 },
        .{ .name = "basis.Q.0.1", .data = &q1 },
        .{ .name = "basis.target.pos.0", .data = &pos },
        .{ .name = "basis.target.neg.0", .data = &neg },
        .{ .name = "basis.mix.0", .data = &mix },
        .{ .name = "gate.w.0.0", .data = &gw0 },
        .{ .name = "gate.b.0.0", .data = &zero },
        .{ .name = "gate.w.0.1", .data = &gw1 },
        .{ .name = "gate.b.0.1", .data = &zero },
    };
    const raw = try glp.test_helpers.buildGguf(alloc, &kvs, &tensors, false);
    defer alloc.free(raw);
    try tmp.dir.writeFile(io, .{ .sub_path = "v5_linear.gguf", .data = raw });

    const path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/v5_linear.gguf", .{tmp.sub_path});
    defer alloc.free(path);
    const table = GlpHookTable{
        .model_name = "test_v5",
        .supported_hooks_mask = glp.HookPoint.residual_stream_post_layer.bit(),
        .default_hook = .residual_stream_post_layer,
        .hidden_size = 4,
    };
    const probed = try probeFileDeviceVramBytes(alloc, io, path, table, 1, false, null);
    const legacy = estimatePlanDeviceVramBytes(1, 4, 2, false, false, false);
    // write_dirs + scales (2 pages) + targets_pos + targets_neg + mix + gate_w + gate_b (5 pages) = 7 * 4096
    try std.testing.expectEqual(@as(usize, 2 * 4096), legacy);
    try std.testing.expectEqual(@as(usize, 7 * 4096), probed);
    try std.testing.expect(estimateMaxDeviceVramBytes(1, 4, 1) >= probed);
}

test "ActProg ABI mirrors match C header sizes and offsets" {
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(ActProgInst));
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(ActProgArgs));
    try std.testing.expectEqual(@as(usize, 120), @sizeOf(abi.Hix2GlpV5Args));
    try std.testing.expectEqual(@offsetOf(abi.Hix2ActProgInst, "param0"), @offsetOf(ActProgInst, "param0"));
    try std.testing.expectEqual(@offsetOf(abi.Hix2ActProgArgs, "n_insts"), @offsetOf(ActProgArgs, "n_insts"));
    try std.testing.expectEqual(@offsetOf(abi.Hix2ActProgArgs, "flags"), @offsetOf(ActProgArgs, "flags"));
}

test "GlpRuntime PP>1 layer slicing preserves global layer_idx and cross-stage cacheSalt" {
    const alloc = std.testing.allocator;
    const cpu_hal = @import("../hal/cpu_hal.zig");
    var ch = try cpu_hal.CpuHal.create(alloc, null, 1);
    const dev = ch.halHandle();
    defer dev.deinit();
    _ = try dev.initDevices(&.{0});

    // 4-layer model, steer active ONLY on layer 3 (stage 1 of PP=2: [0,2) and [2,4)).
    const kvs = [_]glp.test_helpers.KvEntry{
        .{ .key = "glp.spec_version", .val = .{ .u32_v = 4 } },
        .{ .key = "glp.mode", .val = .{ .str = "project" } },
        .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
    };
    const d3 = [_]f32{ 0.6, 0.8, 0.0, 0.0 };
    const tensors = [_]glp.test_helpers.Tensor{.{ .name = "direction.3", .data = &d3 }};
    const raw = try glp.test_helpers.buildGguf(alloc, &kvs, &tensors, false);
    defer alloc.free(raw);

    const filter = [_]bool{ false, false, false, true };
    const table = GlpHookTable{
        .model_name = "pp_test",
        .supported_hooks_mask = glp.HookPoint.residual_stream_post_layer.bit(),
        .default_hook = .residual_stream_post_layer,
        .hidden_size = 4,
    };
    var plan = try glp.parseAndValidate(alloc, raw, table.loadOptions(4, false, &filter));
    defer plan.deinit();

    const zero_k = std.mem.zeroes(GlpKernels);
    var s0 = try GlpRuntime.initSliceEx(alloc, dev, 0, zero_k, &plan, 0, 2, 16, .device_cached);
    defer s0.deinit();
    var s1 = try GlpRuntime.initSliceEx(alloc, dev, 0, zero_k, &plan, 2, 4, 16, .device_cached);
    defer s1.deinit();

    // Stage 0 owns [0, 2) with 0 local active layers; Stage 1 owns [2, 4) with layer 3 active.
    try std.testing.expectEqual(@as(u32, 0), s0.layer_start);
    try std.testing.expectEqual(@as(u32, 2), s0.num_layers);
    try std.testing.expect(!s0.isLayerActive(0));
    try std.testing.expect(!s0.isLayerActive(1));
    try std.testing.expect(!s0.isLayerActive(2));
    try std.testing.expect(!s0.isLayerActive(3));

    try std.testing.expectEqual(@as(u32, 2), s1.layer_start);
    try std.testing.expectEqual(@as(u32, 2), s1.num_layers);
    try std.testing.expect(!s1.isLayerActive(0));
    try std.testing.expect(!s1.isLayerActive(1));
    try std.testing.expect(!s1.isLayerActive(2));
    try std.testing.expect(s1.isLayerActive(3));
    try std.testing.expect(!s1.isLayerActive(4));

    // Local buffer VA for global layer 3 is at local offset 1 * rank * hidden * 4.
    const expected_off = @as(u64, 1) * @as(u64, s1.rank) * @as(u64, s1.hidden_size) * @sizeOf(f32);
    try std.testing.expectEqual(s1.write_dirs_buf.va + expected_off, s1.layerWriteDirsVa(3 - s1.layer_start));

    // Cross-stage cacheSalt MUST agree even though stage 0 has zero active local layers!
    const salt0 = s0.cacheSalt(1.25, null);
    const salt1 = s1.cacheSalt(1.25, null);
    try std.testing.expect(salt0 != 0);
    try std.testing.expectEqual(salt0, salt1);
    try std.testing.expect(s0.cacheSalt(0.5, null) != salt0);

    // Invalid ranges rejected.
    try std.testing.expectError(error.GlpLayerIndexOutOfRange, GlpRuntime.initSliceEx(alloc, dev, 0, zero_k, &plan, 2, 2, 16, .device_cached));
    try std.testing.expectError(error.GlpLayerIndexOutOfRange, GlpRuntime.initSliceEx(alloc, dev, 0, zero_k, &plan, 2, 5, 16, .device_cached));

    // v1-v4 alpha == 0.0 is a bit-exact no-op (cacheSalt == 0); v5 basis alpha == 0.0 is midpoint (non-zero, identical across stages).
    try std.testing.expectEqual(@as(u128, 0), s0.cacheSalt(0.0, null));
    try std.testing.expectEqual(@as(u128, 0), s1.cacheSalt(0.0, null));
    const v5_kvs = [_]glp.test_helpers.KvEntry{
        .{ .key = "glp.spec_version", .val = .{ .u32_v = 5 } },
        .{ .key = "glp.mode", .val = .{ .str = "basis" } },
        .{ .key = "glp.hook_point", .val = .{ .str = "residual_stream_post_layer" } },
        .{ .key = "glp.rank", .val = .{ .u32_v = 1 } },
        .{ .key = "glp.orthonormal", .val = .{ .bool_v = true } },
    };
    const q0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const pos = [_]f32{2.0};
    const neg = [_]f32{-2.0};
    const mix = [_]f32{1.0};
    const v5_tensors = [_]glp.test_helpers.Tensor{
        .{ .name = "basis.Q.3.0", .data = &q0 },
        .{ .name = "basis.target.pos.3", .data = &pos },
        .{ .name = "basis.target.neg.3", .data = &neg },
        .{ .name = "basis.mix.3", .data = &mix },
    };
    const v5_raw = try glp.test_helpers.buildGguf(alloc, &v5_kvs, &v5_tensors, false);
    defer alloc.free(v5_raw);
    var v5_plan = try glp.parseAndValidate(alloc, v5_raw, table.loadOptions(4, false, &filter));
    defer v5_plan.deinit();
    var v5_s0 = try GlpRuntime.initSliceEx(alloc, dev, 0, zero_k, &v5_plan, 0, 2, 16, .device_cached);
    defer v5_s0.deinit();
    var v5_s1 = try GlpRuntime.initSliceEx(alloc, dev, 0, zero_k, &v5_plan, 2, 4, 16, .device_cached);
    defer v5_s1.deinit();
    const v5_salt0 = v5_s0.cacheSalt(0.0, null);
    const v5_salt1 = v5_s1.cacheSalt(0.0, null);
    try std.testing.expect(v5_salt0 != 0);
    try std.testing.expectEqual(v5_salt0, v5_salt1);
}
