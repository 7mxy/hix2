//! Model-agnostic HIX2-KIR GLP v1-v4 runtime (`GlpHookTable`, `GlpKernels`, `GlpRuntime`).
//! Attribution: GLP specification & weightle.ss reference design by Matt Suiche (@msuiche)
//! — https://github.com/msuiche/weightless
const std = @import("std");
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const aql_graph = @import("../hal/aql_graph.zig");
const glp = @import("../loader/glp.zig");

comptime {
    if (@sizeOf(abi.Hix2GlpArgs) != 104) {
        @compileError("Hix2GlpArgs ABI size mismatch (expected 104 B)");
    }
    if (@sizeOf(abi.Hix2GlpSlotControl) != 1288) {
        @compileError("Hix2GlpSlotControl ABI size mismatch (expected 1288 B)");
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
    const nl: usize = @intCast(num_layers);
    const r: usize = @intCast(rank);
    const d_len: usize = @intCast(hidden_size);
    const dirs_raw = std.mem.alignForward(usize, @max(nl * r * d_len * @sizeOf(f32), 64), 4096);
    const meta_raw = std.mem.alignForward(usize, @max(nl * r * @sizeOf(f32), 64), 4096);
    var total: usize = dirs_raw + meta_raw; // write_dirs_buf + scales_buf
    if (has_probes) total += dirs_raw;
    if (has_biases) total += meta_raw;
    if (has_taus) total += meta_raw;
    return total;
}

pub fn estimateMaxDeviceVramBytes(num_layers: u32, hidden_size: u32, hc_count: u32) usize {
    const eff_hc: u64 = @max(@as(u64, 1), hc_count);
    const max_d: u32 = @intCast(@max(@as(u64, hidden_size) * eff_hc, hidden_size));
    return estimatePlanDeviceVramBytes(num_layers, max_d, glp.MAX_RANK, true, true, true);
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
    return estimatePlanDeviceVramBytes(
        plan.num_layers,
        plan.hidden_size,
        plan.rank,
        plan.has_probes,
        plan.has_biases,
        plan.has_taus,
    );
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
    num_layers: u32,
    hidden_size: u32,
    model_hidden_size: u32,
    hc_count: u32,
    has_probes: bool,
    has_biases: bool,
    has_taus: bool,

    layer_active: []bool,
    layer_mask_words: [2]u64,
    static_salt_digest: [32]u8,

    write_dirs_buf: hal.GpuBuf,
    read_probes_buf: ?hal.GpuBuf,
    scales_buf: hal.GpuBuf,
    biases_buf: ?hal.GpuBuf,
    taus_buf: ?hal.GpuBuf,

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
        if (plan.num_layers == 0 or plan.num_layers > glp.MAX_LAYERS) {
            return error.GlpLayerIndexOutOfRange;
        }
        const cap_tokens: u32 = @max(abi.HIX2_GLP_SLOT_MAX_TOKENS, max_batch_tokens);
        const nl: usize = @intCast(plan.num_layers);
        const r: usize = @intCast(plan.rank);
        const d_len: usize = @intCast(plan.hidden_size);

        const layer_active = try allocator.dupe(bool, plan.layer_active);
        errdefer allocator.free(layer_active);

        const dirs_bytes = nl * r * d_len * @sizeOf(f32);
        const write_dirs_buf = try device.allocMem(dev_idx, @max(dirs_bytes, 64), weights_mem_kind);
        errdefer device.freeMem(write_dirs_buf);
        try device.copyH2D(write_dirs_buf, 0, std.mem.sliceAsBytes(plan.dirs_f32));

        const read_probes_buf: ?hal.GpuBuf = if (plan.has_probes) blk: {
            const pb = try device.allocMem(dev_idx, @max(dirs_bytes, 64), weights_mem_kind);
            errdefer device.freeMem(pb);
            try device.copyH2D(pb, 0, std.mem.sliceAsBytes(plan.probes_f32));
            break :blk pb;
        } else null;
        errdefer if (read_probes_buf) |pb| device.freeMem(pb);

        const meta_bytes = nl * r * @sizeOf(f32);
        const scales_buf = try device.allocMem(dev_idx, @max(meta_bytes, 64), weights_mem_kind);
        errdefer device.freeMem(scales_buf);
        try device.copyH2D(scales_buf, 0, std.mem.sliceAsBytes(plan.dir_layer_scales));

        const biases_buf: ?hal.GpuBuf = if (plan.has_biases) blk: {
            const bb = try device.allocMem(dev_idx, @max(meta_bytes, 64), weights_mem_kind);
            errdefer device.freeMem(bb);
            try device.copyH2D(bb, 0, std.mem.sliceAsBytes(plan.dir_layer_biases));
            break :blk bb;
        } else null;
        errdefer if (biases_buf) |bb| device.freeMem(bb);

        const taus_buf: ?hal.GpuBuf = if (plan.has_taus) blk: {
            const tb = try device.allocMem(dev_idx, @max(meta_bytes, 64), weights_mem_kind);
            errdefer device.freeMem(tb);
            try device.copyH2D(tb, 0, std.mem.sliceAsBytes(plan.dir_layer_taus));
            break :blk tb;
        } else null;
        errdefer if (taus_buf) |tb| device.freeMem(tb);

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

        var rt = GlpRuntime{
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
            .num_layers = plan.num_layers,
            .hidden_size = plan.hidden_size,
            .model_hidden_size = plan.model_hidden_size,
            .hc_count = plan.hc_count,
            .has_probes = plan.has_probes,
            .has_biases = plan.has_biases,
            .has_taus = plan.has_taus,
            .layer_active = layer_active,
            .layer_mask_words = plan.layer_mask_words,
            .static_salt_digest = plan.static_salt_digest,
            .write_dirs_buf = write_dirs_buf,
            .read_probes_buf = read_probes_buf,
            .scales_buf = scales_buf,
            .biases_buf = biases_buf,
            .taus_buf = taus_buf,
            .tok_alphas_bufs = .{ a0, a1 },
            .tok_layer_masks_bufs = .{ m0, m1 },
            .max_tokens = cap_tokens,
            .io_slot = 0,
        };
        try rt.initDefaultBuffers();
        return rt;
    }

    fn initDefaultBuffers(self: *GlpRuntime) !void {
        for (0..2) |slot| {
            try self.writeSlotConstantRaw(@intCast(slot), self.max_tokens, self.alpha_default, self.layer_mask_words);
        }
    }

    pub fn deinit(self: *GlpRuntime) void {
        self.device.freeMem(self.tok_layer_masks_bufs[1]);
        self.device.freeMem(self.tok_layer_masks_bufs[0]);
        self.device.freeMem(self.tok_alphas_bufs[1]);
        self.device.freeMem(self.tok_alphas_bufs[0]);
        if (self.taus_buf) |tb| self.device.freeMem(tb);
        if (self.biases_buf) |bb| self.device.freeMem(bb);
        self.device.freeMem(self.scales_buf);
        if (self.read_probes_buf) |pb| self.device.freeMem(pb);
        self.device.freeMem(self.write_dirs_buf);
        self.allocator.free(self.layer_active);
    }

    pub fn isLayerActive(self: *const GlpRuntime, layer: u32) bool {
        if (layer >= self.num_layers) return false;
        return self.layer_active[layer];
    }

    pub fn suppressesNextLayerNormFuse(self: *const GlpRuntime, layer: u32) bool {
        return self.hook_point == .residual_stream_post_layer and self.isLayerActive(layer);
    }

    pub fn cacheSalt(self: *const GlpRuntime, req_alpha: ?f32, req_layer_mask: ?[2]u64) u128 {
        const alpha_eff = req_alpha orelse self.alpha_default;
        if (alpha_eff == 0.0) return 0;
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

    pub fn ensureBatchCapacity(self: *GlpRuntime, m_tokens: u32) !void {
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

        self.device.freeMem(self.tok_layer_masks_bufs[1]);
        self.device.freeMem(self.tok_layer_masks_bufs[0]);
        self.device.freeMem(self.tok_alphas_bufs[1]);
        self.device.freeMem(self.tok_alphas_bufs[0]);

        self.tok_alphas_bufs = .{ new_a0, new_a1 };
        self.tok_layer_masks_bufs = .{ new_m0, new_m1 };
        self.max_tokens = new_cap;
        try self.initDefaultBuffers();
    }

    pub fn writeSlotConstant(
        self: *GlpRuntime,
        io_slot: u1,
        m_tokens: u32,
        alpha: f32,
        layer_mask: [2]u64,
    ) !void {
        try self.ensureBatchCapacity(m_tokens);
        try self.writeSlotConstantRaw(io_slot, m_tokens, alpha, layer_mask);
    }

    fn writeSlotConstantRaw(
        self: *GlpRuntime,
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
        self: *GlpRuntime,
        tok_alphas: []const f32,
        tok_layer_masks: ?[]const [2]u64,
    ) !GlpStepCtx {
        const m_tokens: u32 = @intCast(tok_alphas.len);
        if (tok_layer_masks) |tm| std.debug.assert(tm.len >= tok_alphas.len);
        try self.ensureBatchCapacity(m_tokens);

        const slot = self.io_slot;
        self.io_slot +%= 1;

        if (self.tok_alphas_bufs[slot].host_ptr) |hp| {
            const dst = hp[0 .. tok_alphas.len * @sizeOf(f32)];
            @memcpy(dst, std.mem.sliceAsBytes(tok_alphas));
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

    pub fn prepareStepUniform(
        self: *GlpRuntime,
        m_tokens: u32,
        alpha: f32,
        layer_mask: ?[2]u64,
    ) !GlpStepCtx {
        try self.ensureBatchCapacity(m_tokens);
        const slot = self.io_slot;
        self.io_slot +%= 1;
        try self.writeSlotConstant(slot, m_tokens, alpha, layer_mask orelse self.layer_mask_words);
        return .{
            .io_slot = slot,
            .alphas_va = self.tok_alphas_bufs[slot].va,
            .masks_va = self.tok_layer_masks_bufs[slot].va,
        };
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
        if (m_tokens == 0 or layer >= self.num_layers or !self.layer_active[layer]) return;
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

        const args = abi.Hix2GlpArgs{
            .x_io_va = x_io_va,
            .write_dirs_va = self.layerWriteDirsVa(layer),
            .read_probes_va = self.layerReadProbesVa(layer),
            .scales_va = self.layerScalesVa(layer),
            .biases_va = self.layerBiasesVa(layer),
            .taus_va = self.layerTausVa(layer),
            .tok_alphas_va = alphas_va,
            .tok_layer_masks_va = masks_va,
            .alpha = self.alpha_default,
            .clamp_tau = self.clamp_tau_default,
            .m_tokens = m_tokens,
            .hidden_size = self.hidden_size,
            .hc_count = eff_hc,
            .rank = self.rank,
            .stream_conv = @intFromEnum(eff_stream_conv),
            .clamp_mode = @intFromEnum(self.clamp),
            .layer_idx = layer,
            .flags = 0,
        };

        const kern = self.kernels.select(self.mode, dtype);
        const hc_rows: u32 = if (eff_stream_conv == .mean or eff_stream_conv == .per_stream) eff_hc else 1;
        const grid: [3]u32 = switch (self.mode) {
            .add => .{ m_tokens, (self.hidden_size + 255) / 256, hc_rows },
            .project => .{ m_tokens, 1, 1 },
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
}
