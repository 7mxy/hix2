//! GLP v1-v5 & ASP (weightle.ss) steering runtime for Hy4.1.
//! Zero overhead when `steer_file == null` (`GlpKernels` loaded lazily on attach).
const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");
const hy_cfg = @import("config.zig");

pub fn glpHookTable(cfg: *const hy_cfg.Hy41Config) glp_runtime.GlpHookTable {
    const is_hc = (cfg.hc_mult > 1);
    return .{
        .model_name = "hy41",
        .supported_hooks_mask = glp.HookPoint.residual_stream_post_layer.bit() |
            glp.HookPoint.attn_out_pre_residual.bit() |
            glp.HookPoint.ffn_out_pre_residual.bit() |
            (if (is_hc) glp.HookPoint.hc_fold_pre_engram.bit() else 0),
        .default_hook = if (is_hc) .hc_fold_pre_engram else .residual_stream_post_layer,
        .hidden_size = cfg.hidden_size,
        .hc_count = cfg.hc_mult,
        .is_hc_model = is_hc,
        .supports_companion_attn_writer = true,
        .companion_writer_name = "o_proj",
        .suppresses_next_layer_norm_fuse = true,
    };
}

pub const Hy41SteerRuntime = struct {
    allocator: std.mem.Allocator,
    plan: glp.SteeringPlan,
    default_alpha: f32,
    host_tok_alphas: []f32,
    ranks: [abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpRuntime = undefined,
    act_prog_ranks: [abi.HIX2_TP_MAX_WORLD]?glp_runtime.ActProgRuntime = @splat(null),
    allocated_ranks: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false),
    tp_world: u32,
    act_prog_hook: ?glp.HookPoint = null,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        cfg: *const hy_cfg.Hy41Config,
        steer_file: []const u8,
        steer_alpha: ?f32,
        steer_layers: ?[]const u8,
        steer_allow_hook_mismatch: bool,
        dev_indices: []const u32,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        max_batch_tokens: u32,
    ) !Hy41SteerRuntime {
        const tp_world: u32 = @intCast(dev_indices.len);
        const filter_opt: ?[]bool = if (steer_layers) |ls|
            try glp.parseLayerFilter(allocator, ls, cfg.num_hidden_layers)
        else
            null;
        defer if (filter_opt) |lf| allocator.free(lf);

        const table = glpHookTable(cfg);
        var owned_by_rt = false;
        var plan = try glp.loadFromFile(allocator, io, steer_file, table.loadOptions(
            cfg.num_hidden_layers,
            steer_allow_hook_mismatch,
            filter_opt,
        ));
        errdefer if (!owned_by_rt) plan.deinit();
        try table.validatePlan(&plan);

        const default_alpha: f32 = steer_alpha orelse plan.alpha_default;
        plan.alpha_default = default_alpha;
        const max_m: usize = @max(@as(usize, max_batch_tokens), 64);
        const host_tok_alphas = try allocator.alloc(f32, max_m);
        errdefer if (!owned_by_rt) allocator.free(host_tok_alphas);
        @memset(host_tok_alphas, default_alpha);

        var rt = Hy41SteerRuntime{
            .allocator = allocator,
            .plan = plan,
            .default_alpha = default_alpha,
            .host_tok_alphas = host_tok_alphas,
            .tp_world = tp_world,
        };
        owned_by_rt = true;
        errdefer rt.deinit();

        for (0..tp_world) |r| {
            const glp_k = try glp_runtime.GlpKernels.load(device, allocator, io, dev_indices[r], hsaco_dir);
            rt.ranks[r] = try glp_runtime.GlpRuntime.initEx(
                allocator,
                device,
                dev_indices[r],
                glp_k,
                &rt.plan,
                @intCast(max_m),
                mem_kind,
            );
            rt.allocated_ranks[r] = true;
        }
        return rt;
    }

    pub fn validateActProgForModel(
        cfg: *const hy_cfg.Hy41Config,
        prog: *const glp.ActProg,
        hook_point: glp.HookPoint,
    ) !void {
        const table = glpHookTable(cfg);
        if ((table.supported_hooks_mask & hook_point.bit()) == 0 and hook_point != table.default_hook) {
            return error.GlpHookUnsupportedForModel;
        }
        const eff_hc: u32 = @max(@as(u32, 1), cfg.hc_mult);
        const is_single_row_hook = (hook_point == .attn_out_pre_residual or hook_point == .ffn_out_pre_residual);
        if (prog.stream_conv == .concat and (hook_point == .hc_fold_pre_engram or is_single_row_hook)) {
            return error.GlpCannotArmCompanionWriter;
        }
        const expected_d: u32 = if (prog.stream_conv == .concat) cfg.hidden_size * eff_hc else cfg.hidden_size;
        if (prog.hidden_size != expected_d) return error.ActProgInvalidHiddenSize;
        if (!is_single_row_hook and @max(@as(u32, 1), prog.hc_count) != eff_hc) {
            return error.ActProgInvalidHiddenSize;
        }
        try glp.validateActProg(prog.insts, prog.vecs, prog.n_vecs, prog.hidden_size);
    }

    /// Attaches an optional ASP (`ActProg`) program across all TP ranks reusing loaded `GlpKernels`.
    pub fn attachActProg(
        self: *Hy41SteerRuntime,
        cfg: *const hy_cfg.Hy41Config,
        prog: *const glp.ActProg,
        hook_point: glp.HookPoint,
        alloc_probe_out: bool,
        mem_kind: hal.MemKind,
    ) !void {
        try validateActProgForModel(cfg, prog, hook_point);
        for (0..self.tp_world) |r| {
            if (self.act_prog_ranks[r]) |*old| old.deinit();
            self.act_prog_ranks[r] = null;
        }
        errdefer {
            for (0..self.tp_world) |r| {
                if (self.act_prog_ranks[r]) |*old| old.deinit();
                self.act_prog_ranks[r] = null;
            }
            self.act_prog_hook = null;
        }
        for (0..self.tp_world) |r| {
            self.act_prog_ranks[r] = try glp_runtime.ActProgRuntime.initEx(
                self.allocator,
                self.ranks[r].device,
                self.ranks[r].dev_idx,
                self.ranks[r].kernels,
                prog,
                self.default_alpha,
                self.plan.layer_mask_words,
                @intCast(self.host_tok_alphas.len),
                alloc_probe_out,
                mem_kind,
            );
        }
        self.act_prog_hook = hook_point;
    }

    pub fn deinit(self: *Hy41SteerRuntime) void {
        for (0..self.tp_world) |r| {
            if (self.act_prog_ranks[r]) |*ap| {
                ap.deinit();
                self.act_prog_ranks[r] = null;
            }
            if (self.allocated_ranks[r]) {
                self.ranks[r].deinit();
                self.allocated_ranks[r] = false;
            }
        }
        self.allocator.free(self.host_tok_alphas);
        self.plan.deinit();
    }

    pub fn cacheSalt(self: *const Hy41SteerRuntime, req_alpha: ?f32, req_layer_mask: ?[2]u64) u128 {
        return self.ranks[0].cacheSalt(req_alpha, req_layer_mask);
    }

    pub fn isLayerActive(self: *const Hy41SteerRuntime, layer_idx: u32) bool {
        return self.ranks[0].isLayerActive(layer_idx);
    }

    pub fn prepareStepUniform(
        self: *Hy41SteerRuntime,
        m_tokens: u32,
        req_alpha: ?f32,
        out_ctxs: *[abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx,
        out_ap_ctxs: *[abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx,
    ) !void {
        const eff_alpha = req_alpha orelse self.default_alpha;
        for (0..self.tp_world) |r| {
            out_ctxs[r] = try self.ranks[r].prepareStepUniform(m_tokens, eff_alpha, null);
            if (self.act_prog_ranks[r]) |*ap| {
                out_ap_ctxs[r] = try ap.prepareStepUniform(m_tokens, eff_alpha, null);
            } else {
                out_ap_ctxs[r] = .{};
            }
        }
    }
};

test "Hy4.1 glpHookTable exposes iHC multi-stream and companion o_proj hook policy" {
    const cfg = hy_cfg.Hy41Config.initDefault();
    const tbl = glpHookTable(&cfg);
    try std.testing.expectEqualStrings("hy41", tbl.model_name);
    try std.testing.expectEqual(cfg.hidden_size, tbl.hidden_size);
    try std.testing.expectEqual(cfg.hc_mult, tbl.hc_count);
    try std.testing.expect(tbl.is_hc_model);
    try std.testing.expect(tbl.supports_companion_attn_writer);
    try std.testing.expectEqualStrings("o_proj", tbl.companion_writer_name.?);
    try std.testing.expect(tbl.suppresses_next_layer_norm_fuse);
    try std.testing.expectEqual(glp.HookPoint.hc_fold_pre_engram, tbl.default_hook);
    try std.testing.expect((tbl.supported_hooks_mask & glp.HookPoint.residual_stream_post_layer.bit()) != 0);
    try std.testing.expect((tbl.supported_hooks_mask & glp.HookPoint.attn_out_pre_residual.bit()) != 0);
    try std.testing.expect((tbl.supported_hooks_mask & glp.HookPoint.ffn_out_pre_residual.bit()) != 0);
    try std.testing.expect((tbl.supported_hooks_mask & glp.HookPoint.hc_fold_pre_engram.bit()) != 0);
}
