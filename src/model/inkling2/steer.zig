//! GLP v1-v5 & ASP (weightle.ss) steering runtime for Inkling-2 (48 visits).
//! Zero overhead when `steer_file == null` (`GlpKernels` loaded lazily on attach).
const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");
const cfg_mod = @import("config.zig");

const C = cfg_mod.Inkling2Config;

pub fn glpHookTable() glp_runtime.GlpHookTable {
    return .{
        .model_name = "inkling2",
        .supported_hooks_mask = glp.HookPoint.residual_stream_post_layer.bit() |
            glp.HookPoint.attn_out_pre_residual.bit() |
            glp.HookPoint.ffn_out_pre_residual.bit(),
        .default_hook = .residual_stream_post_layer,
        .hidden_size = C.hidden_size,
        .hc_count = 1,
        .is_hc_model = false,
        .supports_companion_attn_writer = false,
        .suppresses_next_layer_norm_fuse = true,
    };
}

pub const Inkling2SteerRuntime = struct {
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
        steer_file: []const u8,
        steer_alpha: ?f32,
        steer_layers: ?[]const u8,
        steer_allow_hook_mismatch: bool,
        dev_indices: []const u32,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        max_batch_tokens: u32,
    ) !Inkling2SteerRuntime {
        const tp_world: u32 = @intCast(dev_indices.len);
        const filter_opt: ?[]bool = if (steer_layers) |ls|
            try glp.parseLayerFilter(allocator, ls, C.total_visits)
        else
            null;
        defer if (filter_opt) |lf| allocator.free(lf);

        const table = glpHookTable();
        var owned_by_rt = false;
        var plan = try glp.loadFromFile(allocator, io, steer_file, table.loadOptions(
            C.total_visits,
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

        var rt = Inkling2SteerRuntime{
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
        prog: *const glp.ActProg,
        hook_point: glp.HookPoint,
    ) !void {
        const table = glpHookTable();
        if ((table.supported_hooks_mask & hook_point.bit()) == 0 and hook_point != table.default_hook) {
            return error.GlpHookUnsupportedForModel;
        }
        if (prog.stream_conv == .concat) return error.GlpCannotArmCompanionWriter;
        if (prog.hidden_size != C.hidden_size) return error.ActProgInvalidHiddenSize;
        if (@max(@as(u32, 1), prog.hc_count) != 1) return error.ActProgInvalidHiddenSize;
        try glp.validateActProg(prog.insts, prog.vecs, prog.n_vecs, prog.hidden_size);
    }

    /// Attaches an optional ASP (`ActProg`) program across all TP ranks reusing loaded `GlpKernels`.
    pub fn attachActProg(
        self: *Inkling2SteerRuntime,
        prog: *const glp.ActProg,
        hook_point: glp.HookPoint,
        alloc_probe_out: bool,
        mem_kind: hal.MemKind,
    ) !void {
        try validateActProgForModel(prog, hook_point);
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

    pub fn deinit(self: *Inkling2SteerRuntime) void {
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

    pub fn cacheSalt(self: *const Inkling2SteerRuntime, req_alpha: ?f32, req_layer_mask: ?[2]u64) u128 {
        return self.ranks[0].cacheSalt(req_alpha, req_layer_mask);
    }

    pub fn isLayerActive(self: *const Inkling2SteerRuntime, visit_idx: u32) bool {
        return self.ranks[0].isLayerActive(visit_idx);
    }

    pub fn prepareStepUniform(
        self: *Inkling2SteerRuntime,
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

    pub fn prepareStepSlices(
        self: *Inkling2SteerRuntime,
        tok_alphas: []const f32,
        tok_layer_masks: ?[]const [2]u64,
        out_ctxs: *[abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx,
        out_ap_ctxs: *[abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx,
    ) !void {
        for (0..self.tp_world) |r| {
            out_ctxs[r] = try self.ranks[r].prepareStepSlices(tok_alphas, tok_layer_masks);
            if (self.act_prog_ranks[r]) |*ap| {
                out_ap_ctxs[r] = try ap.prepareStepSlices(tok_alphas, tok_layer_masks);
            } else {
                out_ap_ctxs[r] = .{};
            }
        }
    }
};

/// Lightweight per-step dispatch bundle passed into `prefill.zig` and `batched_decode.zig`.
pub const SteerStepBundle = struct {
    rt: *const Inkling2SteerRuntime,
    ctxs: []const glp_runtime.GlpStepCtx,
    ap_ctxs: []const glp_runtime.GlpStepCtx,
    rank: usize = 0,

    pub fn submitVisitSite(
        self: SteerStepBundle,
        q: hal.QueueHandle,
        graph: ?*hal.AqlGraph,
        capturing: bool,
        rank: usize,
        site: glp.HookPoint,
        visit_idx: usize,
        m_tokens: u32,
        x_io_va: u64,
        dtype: glp_runtime.TensorDtype,
    ) !void {
        const v_u32: u32 = @intCast(visit_idx);
        try self.rt.ranks[rank].submitSiteEx(
            q,
            graph,
            capturing,
            self.ctxs[rank],
            site,
            v_u32,
            m_tokens,
            x_io_va,
            dtype,
            true,
            true,
        );
        if (self.rt.act_prog_hook == site) {
            if (self.rt.act_prog_ranks[rank]) |*ap| {
                try ap.submit(
                    q,
                    graph,
                    capturing,
                    self.ap_ctxs[rank],
                    v_u32,
                    m_tokens,
                    x_io_va,
                    dtype,
                    true,
                );
            }
        }
    }

    pub fn isFfnPreResidualActive(self: SteerStepBundle, visit_idx: usize) bool {
        return (self.rt.plan.hook_point == .ffn_out_pre_residual and self.rt.isLayerActive(@intCast(visit_idx))) or
            (self.rt.act_prog_hook == .ffn_out_pre_residual and self.rt.act_prog_ranks[0] != null);
    }
};

test "Inkling-2 glpHookTable exposes 48-visit single-residual hook policy" {
    const tbl = glpHookTable();
    try std.testing.expectEqualStrings("inkling2", tbl.model_name);
    try std.testing.expectEqual(C.hidden_size, tbl.hidden_size);
    try std.testing.expectEqual(@as(u32, 1), tbl.hc_count);
    try std.testing.expect(!tbl.is_hc_model);
    try std.testing.expect(!tbl.supports_companion_attn_writer);
    try std.testing.expect(tbl.suppresses_next_layer_norm_fuse);
    try std.testing.expectEqual(glp.HookPoint.residual_stream_post_layer, tbl.default_hook);
    try std.testing.expect((tbl.supported_hooks_mask & glp.HookPoint.residual_stream_post_layer.bit()) != 0);
    try std.testing.expect((tbl.supported_hooks_mask & glp.HookPoint.attn_out_pre_residual.bit()) != 0);
    try std.testing.expect((tbl.supported_hooks_mask & glp.HookPoint.ffn_out_pre_residual.bit()) != 0);
    try std.testing.expect((tbl.supported_hooks_mask & glp.HookPoint.hc_fold_pre_engram.bit()) == 0);
    try std.testing.expectEqual(@as(u32, 48), C.total_visits);
}
