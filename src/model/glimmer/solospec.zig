//! One-Pass SoloSpec speculative decoding runtime for Muse-Glimmer-1.5 (30B).
//! Executes a single packed forward pass `[V verify (causal, LoRA OFF) | D draft (bidir, LoRA ON)]`
//! reading base model weights ONCE per step using `Hix2GlimmerAttnMaskedArgs` and
//! `hix2_solospec_lora_{down,up_add}_f16` (`row_start = V`, `row_end = V + D`).
//!
//! Algorithm & adapter format specification credited to NVIDIA Research (NVlabs/SoloSpec).

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const arena_mod = @import("../../mem/arena.zig");
const model_config = @import("../../loader/model_config.zig");
const adapter_mod = @import("../../loader/solospec_adapter.zig");
const api = @import("../../server/openai_anthropic.zig");
const spec = @import("../../spec/spec.zig");
const core = spec.solospec_core;
const types = @import("types.zig");
const runner_mod = @import("runner.zig");

const Arena = arena_mod.VramArena;

comptime {
    if (@sizeOf(abi.Hix2GlimmerQkPrepOnePassArgs) != 144) @compileError("Hix2GlimmerQkPrepOnePassArgs size mismatch");
    if (@sizeOf(abi.Hix2GlimmerAttnMaskedArgs) != 120) @compileError("Hix2GlimmerAttnMaskedArgs size mismatch");
    if (@sizeOf(abi.Hix2SoloSpecLoraDownArgs) != 48) @compileError("Hix2SoloSpecLoraDownArgs size mismatch");
    if (@sizeOf(abi.Hix2SoloSpecLoraUpAddArgs) != 56) @compileError("Hix2SoloSpecLoraUpAddArgs size mismatch");
    if (@sizeOf(abi.Hix2SoloSpecSoftEmbedArgs) != 64) @compileError("Hix2SoloSpecSoftEmbedArgs size mismatch");
    if (@sizeOf(abi.Hix2SoloSpecCarryPartArgs) != 48) @compileError("Hix2SoloSpecCarryPartArgs size mismatch");
    if (@sizeOf(abi.Hix2SoloSpecCarryFinalArgs) != 56) @compileError("Hix2SoloSpecCarryFinalArgs size mismatch");
}

pub const LoraSliceDevice = struct {
    a_va: u64 = 0,
    b_va: u64 = 0,
    r: u32 = 0,
    in_dim: u32 = 0,
    out_dim: u32 = 0,
    scaling: f32 = 1.0,
    active: bool = false,
};

pub const LayerLora = struct {
    projs: [4]LoraSliceDevice = @splat(.{}), // q=0, k=1, v=2, o=3
    has_qkv: bool = false,
    has_o: bool = false,
};

fn projSlotIndex(proj: adapter_mod.ProjectionKind) ?usize {
    return switch (proj) {
        .q_proj => 0,
        .k_proj => 1,
        .v_proj => 2,
        .o_proj => 3,
        else => null,
    };
}

/// Conservative VRAM budget for Glimmer One-Pass SoloSpec weights + packed scratch arena.
pub fn estimateVramBytes(
    allocator: std.mem.Allocator,
    io: std.Io,
    mc: *const model_config.ModelConfig,
    adapter_dir: []const u8,
) u64 {
    const H: usize = mc.hidden_size;
    const Q: usize = @as(usize, mc.num_attention_heads) * mc.head_dim;
    const KV: usize = @as(usize, mc.num_key_value_heads) * mc.head_dim;
    const V: usize = mc.vocab_size;

    var r_est: usize = 64;
    var lora_bytes: usize = 0;
    if (adapter_mod.loadAdapterMetaSummary(allocator, io, adapter_dir)) |meta_val| {
        var meta = meta_val;
        defer meta.deinit();
        r_est = meta.cfg.r;
        for (meta.pairs) |p| {
            if (p.layer_idx >= mc.num_hidden_layers) continue;
            if (projSlotIndex(p.proj) == null) continue;
            lora_bytes += std.mem.alignForward(usize, @as(usize, p.r) * p.in_features * 2, 256) + 256;
            lora_bytes += std.mem.alignForward(usize, @as(usize, p.out_features) * p.r * 2, 256) + 256;
        }
    } else |_| {
        // Conservative default for r=64 q/k/v/o across all layers when metadata cannot be read ahead.
        const per_layer =
            (r_est * H + Q * r_est) * 2 +
            2 * (r_est * H + KV * r_est) * 2 +
            (r_est * Q + H * r_est) * 2 +
            4096;
        lora_bytes = @as(usize, mc.num_hidden_layers) * per_layer;
    }

    const m: usize = core.MAX_ONEPASS_BATCH;
    const scratch_bytes =
        3 * (m * r_est * 2 + 256) + // lora_mid[0..2] (disjoint q/k/v for overlapped LoRA)
        m * 8 + 256 + // intra_mask_dev
        m * 4 + 256 + // rope_pos_dev
        m * mc.num_attention_heads * types.max_attn_splits * (mc.head_dim + 2) * 4 + 256 + // attn_partial
        m * V * 4 + 256 + // logits
        m * 64 * 4 * 2 + 512 + // argmax partials
        m * 4 * 2 + 512 + // argmax val + out_tok
        m * core.CARRY_PARTS * 4 * 2 + 512 + // carry_part top1 vals + ids
        m * core.CARRY_TOPK * 4 * 2 + 512 + // carry_out ids + wts
        m * 4 + 256 + // draft_ids_dev
        64 * 1024;
    return @intCast(std.mem.alignForward(usize, lora_bytes + scratch_bytes, 4096));
}

pub const GlimmerSoloSpecRuntime = struct {
    allocator: std.mem.Allocator,
    cfg: adapter_mod.AdapterConfig,
    mask_token_id: u32,
    verify_width: usize,
    draft_len: usize,
    arena: Arena,
    layers: []LayerLora,
    slots: []core.SoloSpecSlotState,
    stats: core.SoloSpecStats = .{},

    lora_mid: [3]arena_mod.VramSlice,
    intra_mask_dev: arena_mod.VramSlice,
    last_mask_v: usize = 0,
    last_mask_d: usize = 0,
    rope_pos_dev: arena_mod.VramSlice,
    attn_partial: arena_mod.VramSlice,
    logits: arena_mod.VramSlice,
    argmax_part_val: arena_mod.VramSlice,
    argmax_part_idx: arena_mod.VramSlice,
    argmax_out_val: arena_mod.VramSlice,
    out_tok: arena_mod.VramSlice,
    carry_part_vals: arena_mod.VramSlice,
    carry_part_ids: arena_mod.VramSlice,
    carry_out_ids: arena_mod.VramSlice,
    carry_out_wts: arena_mod.VramSlice,
    draft_ids_dev: arena_mod.VramSlice,

    verify_scratch: spec.VerifyScratch = .{},
    prev_draft_logits_host: [][]f32 = &.{},
    cur_logits_host: []f32 = &.{},

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        rn: *runner_mod.Runner,
        adapter_dir: []const u8,
        cli_mask_token_id: ?u32,
        block_mode: spec.SoloSpecBlockMode,
        max_active_seqs: usize,
        mem_kind: hal.MemKind,
    ) !GlimmerSoloSpecRuntime {
        const mc = &rn.w.mc;
        if (!rn.k.solospec.loaded) {
            rn.k.solospec = try types.SoloSpecKernels.load(allocator, io, rn.device, rn.dev_idx, rn.hsaco_dir);
        }
        if (rn.k.qk_prep_onepass == null) {
            return error.MissingGlimmerOnePassQkPrepKernel;
        }
        if (rn.k.attn_split_masked_f16 == null or rn.k.attn_split_masked_i8 == null) {
            return error.MissingGlimmerMaskedAttnKernel;
        }

        var bundle = try adapter_mod.loadAdapterDir(allocator, io, adapter_dir);
        defer bundle.deinit();
        try validateOnePassAdapterConfig(&bundle.cfg);

        const trained_width: u32 = bundle.cfg.trained_width orelse bundle.cfg.block_size;
        const max_packed: u32 = @intCast(@min(core.MAX_ONEPASS_BATCH, @max(@as(usize, 16), rn.max_chunk)));
        const widths = core.resolveOnePassWidths(
            block_mode,
            trained_width,
            bundle.cfg.recommended_width,
            bundle.cfg.recommended_draft_width,
            max_packed,
        );
        const verify_width: usize = @intCast(widths.verify_width);
        const draft_len: usize = @intCast(widths.draft_width);
        const mask_tok_id: u32 = bundle.cfg.mask_token_id orelse cli_mask_token_id orelse blk: {
            if (mc.vocab_size > core.DEFAULT_GLIMMER_MASK_TOKEN_ID) break :blk core.DEFAULT_GLIMMER_MASK_TOKEN_ID;
            return error.MissingSoloSpecMaskTokenId;
        };
        if (mask_tok_id >= mc.vocab_size) return error.InvalidSoloSpecMaskTokenId;
        bundle.cfg.mask_token_id = mask_tok_id;

        const Q_dim: u32 = mc.num_attention_heads * mc.head_dim;
        const KV_dim: u32 = mc.num_key_value_heads * mc.head_dim;
        const H: u32 = mc.hidden_size;

        var lora_bytes: usize = 0;
        for (bundle.pairs) |p| {
            if (p.layer_idx >= mc.num_hidden_layers) continue;
            if (projSlotIndex(p.proj) == null) continue;
            try validatePairShape(p, H, Q_dim, KV_dim);
            lora_bytes += std.mem.alignForward(usize, p.a_f16.len * 2, 256) + 256;
            lora_bytes += std.mem.alignForward(usize, p.b_f16.len * 2, 256) + 256;
        }

        const m: usize = core.MAX_ONEPASS_BATCH;
        const r_u: usize = @intCast(bundle.cfg.r);
        const V: usize = @intCast(mc.vocab_size);
        const sz_mid = m * r_u * 2 + 256;
        const sz_mask = m * 8 + 256;
        const sz_ap = m * mc.num_attention_heads * types.max_attn_splits * (mc.head_dim + 2) * 4 + 256;
        const sz_logits = m * V * 4 + 256;
        const sz_arg_p = m * 64 * 4 + 256;
        const sz_tok = m * 4 + 256;
        const sz_cpart = m * core.CARRY_PARTS * 4 + 256;
        const sz_cvec = m * core.CARRY_TOPK * 4 + 256;

        const total_arena_bytes = std.mem.alignForward(
            usize,
            lora_bytes + 3 * sz_mid + sz_mask + sz_ap + sz_logits + 2 * sz_arg_p + 4 * sz_tok + 2 * sz_cpart + 2 * sz_cvec + 64 * 1024,
            4096,
        );
        var arena = try Arena.init(rn.device, rn.dev_idx, total_arena_bytes, mem_kind);
        errdefer arena.deinit(rn.device);

        const layers = try allocator.alloc(LayerLora, mc.num_hidden_layers);
        errdefer allocator.free(layers);
        for (layers) |*ll| ll.* = .{};

        var loaded_pairs: usize = 0;
        for (bundle.pairs) |p| {
            if (p.layer_idx >= mc.num_hidden_layers) continue;
            const slot_i = projSlotIndex(p.proj) orelse continue;
            const a_sl = try arena.alloc(@max(p.a_f16.len * 2, 64), 256);
            try arena.copyIn(rn.device, a_sl, std.mem.sliceAsBytes(p.a_f16));
            const b_sl = try arena.alloc(@max(p.b_f16.len * 2, 64), 256);
            try arena.copyIn(rn.device, b_sl, std.mem.sliceAsBytes(p.b_f16));
            layers[p.layer_idx].projs[slot_i] = .{
                .a_va = a_sl.va,
                .b_va = b_sl.va,
                .r = p.r,
                .in_dim = p.in_features,
                .out_dim = p.out_features,
                .scaling = bundle.cfg.scaling,
                .active = true,
            };
            if (slot_i < 3) {
                layers[p.layer_idx].has_qkv = true;
            } else {
                layers[p.layer_idx].has_o = true;
            }
            loaded_pairs += 1;
        }
        if (loaded_pairs == 0) return error.EmptySoloSpecAdapter;

        const lora_mid: [3]arena_mod.VramSlice = .{
            try arena.alloc(sz_mid, 256),
            try arena.alloc(sz_mid, 256),
            try arena.alloc(sz_mid, 256),
        };
        const intra_mask_dev = try arena.alloc(sz_mask, 256);
        const rope_pos_dev = try arena.alloc(sz_tok, 256);
        const attn_partial = try arena.alloc(sz_ap, 256);
        const logits = try arena.alloc(sz_logits, 256);
        const argmax_part_val = try arena.alloc(sz_arg_p, 256);
        const argmax_part_idx = try arena.alloc(sz_arg_p, 256);
        const argmax_out_val = try arena.alloc(sz_tok, 256);
        const out_tok = try arena.alloc(sz_tok, 256);
        const carry_part_vals = try arena.alloc(sz_cpart, 256);
        const carry_part_ids = try arena.alloc(sz_cpart, 256);
        const carry_out_ids = try arena.alloc(sz_cvec, 256);
        const carry_out_wts = try arena.alloc(sz_cvec, 256);
        const draft_ids_dev = try arena.alloc(sz_tok, 256);

        const n_slots = @max(@as(usize, 1), max_active_seqs);
        const slots = try allocator.alloc(core.SoloSpecSlotState, n_slots);
        errdefer allocator.free(slots);
        for (slots) |*sl| sl.* = .{};

        std.debug.print(
            "[glimmer-solospec] mode={s} r={d} scale={d:.3} verify_w={d} draft_w={d} packed={d} (block_mode={s}, trained_width={d}, pairs={d}, mask_id={d})\n",
            .{
                @tagName(bundle.cfg.mode),
                bundle.cfg.r,
                bundle.cfg.scaling,
                verify_width,
                draft_len,
                verify_width + draft_len,
                spec.soloSpecBlockModeName(block_mode),
                trained_width,
                loaded_pairs,
                mask_tok_id,
            },
        );

        return .{
            .allocator = allocator,
            .cfg = bundle.cfg,
            .mask_token_id = mask_tok_id,
            .verify_width = verify_width,
            .draft_len = draft_len,
            .arena = arena,
            .layers = layers,
            .slots = slots,
            .lora_mid = lora_mid,
            .intra_mask_dev = intra_mask_dev,
            .rope_pos_dev = rope_pos_dev,
            .attn_partial = attn_partial,
            .logits = logits,
            .argmax_part_val = argmax_part_val,
            .argmax_part_idx = argmax_part_idx,
            .argmax_out_val = argmax_out_val,
            .out_tok = out_tok,
            .carry_part_vals = carry_part_vals,
            .carry_part_ids = carry_part_ids,
            .carry_out_ids = carry_out_ids,
            .carry_out_wts = carry_out_wts,
            .draft_ids_dev = draft_ids_dev,
        };
    }

    pub fn deinit(self: *GlimmerSoloSpecRuntime, device: hal.DeviceHAL) void {
        if (self.prev_draft_logits_host.len > 0) {
            for (self.prev_draft_logits_host) |sl| {
                if (sl.len > 0) self.allocator.free(sl);
            }
            self.allocator.free(self.prev_draft_logits_host);
        }
        if (self.cur_logits_host.len > 0) self.allocator.free(self.cur_logits_host);
        self.verify_scratch.deinit(self.allocator);
        self.allocator.free(self.slots);
        self.allocator.free(self.layers);
        self.arena.deinit(device);
    }

    pub fn resetSlot(self: *GlimmerSoloSpecRuntime, slot_idx: usize) void {
        if (slot_idx < self.slots.len) self.slots[slot_idx].reset();
    }

    pub fn layerHasQkvLora(self: *const GlimmerSoloSpecRuntime, layer_idx: usize) bool {
        return layer_idx < self.layers.len and self.layers[layer_idx].has_qkv;
    }

    pub fn layerHasOLora(self: *const GlimmerSoloSpecRuntime, layer_idx: usize) bool {
        return layer_idx < self.layers.len and self.layers[layer_idx].has_o;
    }

    pub fn submitQkvLora(
        self: *const GlimmerSoloSpecRuntime,
        rn: *runner_mod.Runner,
        layer_idx: usize,
        x_va: u64,
        x_stride: u32,
        q_va: u64,
        q_stride: u32,
        k_va: u64,
        v_va: u64,
        kv_stride: u32,
        m_tokens: u32,
        row_start: u32,
        row_end: u32,
    ) !void {
        if (layer_idx >= self.layers.len or m_tokens == 0 or row_end <= row_start) return;
        const ll = &self.layers[layer_idx];
        const y_vas = [3]u64{ q_va, k_va, v_va };
        const y_strides = [3]u32{ q_stride, kv_stride, kv_stride };

        const arch = arch_spec.specForGfxTarget(rn.device.gfxTarget(rn.dev_idx));
        const use_wmma_tile = (arch.id == .gfx1100 or arch.id == .gfx1101) and arch.has_wmma_f16;
        const tile_m: u32 = if (use_wmma_tile) @intCast(arch.wmma_mnk.m) else 8;
        const n_per_cta: u32 = if (use_wmma_tile) @as(u32, @intCast(arch.wmma_mnk.n)) * 4 else 4;
        const grid_y: u32 = (m_tokens + tile_m - 1) / tile_m;

        // Overlap all active Q/K/V LoRA-down launches into disjoint lora_mid[0..2] (1 barrier total).
        var emitted_down = false;
        for (0..3) |si| {
            const sl = ll.projs[si];
            if (!sl.active) continue;
            const down_args = abi.Hix2SoloSpecLoraDownArgs{
                .x_va = x_va,
                .lora_a_va = sl.a_va,
                .out_mid_va = self.lora_mid[si].va,
                .m_tokens = m_tokens,
                .row_start = row_start,
                .in_dim = sl.in_dim,
                .rank = sl.r,
                .x_stride = x_stride,
                .row_end = row_end,
            };
            try rn.device.submitKernelEx(
                rn.q,
                rn.k.solospec.lora_down,
                .{ (sl.r + n_per_cta - 1) / n_per_cta, grid_y, 1 },
                .{ 128, 1, 1 },
                0,
                std.mem.asBytes(&down_args),
                null,
                .{ .barrier = !emitted_down },
            );
            emitted_down = true;
        }
        if (!emitted_down) return;

        // Overlap all active Q/K/V LoRA-up-add launches into disjoint q/k/v_buf (1 barrier total).
        var emitted_up = false;
        for (0..3) |si| {
            const sl = ll.projs[si];
            if (!sl.active) continue;
            const up_args = abi.Hix2SoloSpecLoraUpAddArgs{
                .mid_va = self.lora_mid[si].va,
                .lora_b_va = sl.b_va,
                .y_va = y_vas[si],
                .m_tokens = m_tokens,
                .row_start = row_start,
                .out_dim = sl.out_dim,
                .rank = sl.r,
                .y_stride = y_strides[si],
                .y_row_off = 0,
                .scale = sl.scaling,
                .row_end = row_end,
            };
            try rn.device.submitKernelEx(
                rn.q,
                rn.k.solospec.lora_up_add,
                .{ (sl.out_dim + n_per_cta - 1) / n_per_cta, grid_y, 1 },
                .{ 128, 1, 1 },
                0,
                std.mem.asBytes(&up_args),
                null,
                .{ .barrier = !emitted_up },
            );
            emitted_up = true;
        }
    }

    pub fn submitLoraForProj(
        self: *const GlimmerSoloSpecRuntime,
        rn: *runner_mod.Runner,
        layer_idx: usize,
        proj: adapter_mod.ProjectionKind,
        x_va: u64,
        x_stride: u32,
        y_va: u64,
        y_stride: u32,
        m_tokens: u32,
        row_start: u32,
        row_end: u32,
    ) !bool {
        if (layer_idx >= self.layers.len) return false;
        const slot_i = projSlotIndex(proj) orelse return false;
        const sl = self.layers[layer_idx].projs[slot_i];
        if (!sl.active or m_tokens == 0 or row_end <= row_start) return false;
        const mid_idx: usize = if (slot_i < 3) slot_i else 0;

        const arch = arch_spec.specForGfxTarget(rn.device.gfxTarget(rn.dev_idx));
        const use_wmma_tile = (arch.id == .gfx1100 or arch.id == .gfx1101) and arch.has_wmma_f16;
        const tile_m: u32 = if (use_wmma_tile) @intCast(arch.wmma_mnk.m) else 8;
        const n_per_cta: u32 = if (use_wmma_tile) @as(u32, @intCast(arch.wmma_mnk.n)) * 4 else 4;
        const grid_y: u32 = (m_tokens + tile_m - 1) / tile_m;

        const down_args = abi.Hix2SoloSpecLoraDownArgs{
            .x_va = x_va,
            .lora_a_va = sl.a_va,
            .out_mid_va = self.lora_mid[mid_idx].va,
            .m_tokens = m_tokens,
            .row_start = row_start,
            .in_dim = sl.in_dim,
            .rank = sl.r,
            .x_stride = x_stride,
            .row_end = row_end,
        };
        try rn.device.submitKernelEx(
            rn.q,
            rn.k.solospec.lora_down,
            .{ (sl.r + n_per_cta - 1) / n_per_cta, grid_y, 1 },
            .{ 128, 1, 1 },
            0,
            std.mem.asBytes(&down_args),
            null,
            .{ .barrier = true },
        );

        const up_args = abi.Hix2SoloSpecLoraUpAddArgs{
            .mid_va = self.lora_mid[mid_idx].va,
            .lora_b_va = sl.b_va,
            .y_va = y_va,
            .m_tokens = m_tokens,
            .row_start = row_start,
            .out_dim = sl.out_dim,
            .rank = sl.r,
            .y_stride = y_stride,
            .y_row_off = 0,
            .scale = sl.scaling,
            .row_end = row_end,
        };
        try rn.device.submitKernelEx(
            rn.q,
            rn.k.solospec.lora_up_add,
            .{ (sl.out_dim + n_per_cta - 1) / n_per_cta, grid_y, 1 },
            .{ 128, 1, 1 },
            0,
            std.mem.asBytes(&up_args),
            null,
            .{ .barrier = true },
        );
        return true;
    }

    fn ensureStochasticBuffers(self: *GlimmerSoloSpecRuntime, vocab_size: usize) !void {
        const cur_need = core.MAX_ONEPASS_BATCH * vocab_size;
        if (self.cur_logits_host.len < cur_need) {
            if (self.cur_logits_host.len > 0) self.allocator.free(self.cur_logits_host);
            self.cur_logits_host = try self.allocator.alloc(f32, cur_need);
        }
        if (self.prev_draft_logits_host.len == 0) {
            self.prev_draft_logits_host = try self.allocator.alloc([]f32, self.slots.len);
            for (self.prev_draft_logits_host) |*p| p.* = &.{};
        }
        const prev_need = @max(self.draft_len, self.verify_width -| 1) * vocab_size;
        for (self.prev_draft_logits_host) |*p| {
            if (p.len < prev_need) {
                if (p.len > 0) self.allocator.free(p.*);
                p.* = try self.allocator.alloc(f32, prev_need);
            }
        }
    }

    /// Executes one packed One-Pass SoloSpec step (`[V verify | D draft]`) against `rn`.
    /// Returns the number of committed tokens written to `out_emitted[0..commit_n]`.
    pub fn runOnePassStep(
        self: *GlimmerSoloSpecRuntime,
        rn: *runner_mod.Runner,
        slot_idx: usize,
        req_id: u64,
        anchor_tok: u32,
        pos_start: u32,
        sampling: api.SamplingParams,
        prng_state: *u64,
        steer_alpha: ?f32,
        max_room: usize,
        out_emitted: *[core.MAX_ONEPASS_BATCH]u32,
    ) !usize {
        const ss = &self.slots[slot_idx];
        if (ss.last_req_id != req_id) {
            ss.reset();
            ss.last_req_id = req_id;
        }
        const is_stoch = (sampling.temperature > 0.0);
        const vocab_size: usize = @intCast(rn.w.mc.vocab_size);
        if (is_stoch) try self.ensureStochasticBuffers(vocab_size);

        const kv_room: usize = @intCast(rn.max_seq_len -| pos_start);
        const max_v_room: usize = @min(@max(@as(usize, 1), max_room), @max(@as(usize, 1), kv_room));
        const ver_len: usize = @min(self.verify_width, max_v_room);
        const rem_for_draft: usize = @min(core.MAX_ONEPASS_BATCH -| ver_len, kv_room -| ver_len);
        const draft_len: usize = @min(self.draft_len, rem_for_draft);

        const layout = try core.OnePassBatchLayout.init(ver_len, draft_len, core.MAX_ONEPASS_BATCH);
        if (self.last_mask_v != layout.verify_len or self.last_mask_d != layout.draft_len) {
            var masks: [core.MAX_ONEPASS_BATCH]u64 = undefined;
            try layout.buildIntraBlockMasks(masks[0..layout.total_m]);
            try self.arena.copyIn(rn.device, self.intra_mask_dev, std.mem.sliceAsBytes(masks[0..layout.total_m]));
            self.last_mask_v = layout.verify_len;
            self.last_mask_d = layout.draft_len;
        }
        var rope_pos: [core.MAX_ONEPASS_BATCH]u32 = undefined;
        try layout.buildPackedPositions(pos_start, rope_pos[0..layout.total_m]);
        try self.arena.copyIn(rn.device, self.rope_pos_dev, std.mem.sliceAsBytes(rope_pos[0..layout.total_m]));

        var packed_toks: [core.MAX_ONEPASS_BATCH]u32 = undefined;
        packed_toks[0] = anchor_tok;
        @memset(packed_toks[1..layout.total_m], self.mask_token_id);
        const live_in: usize = @min(ss.pending_draft_len, ver_len -| 1);
        if (live_in > 0) {
            @memcpy(packed_toks[1 .. 1 + live_in], ss.pending_drafts[0..live_in]);
        }

        try rn.forwardOnePassSoloSpec(
            slot_idx,
            packed_toks[0..layout.total_m],
            pos_start,
            steer_alpha,
            self,
            .{
                .verify_len = @intCast(layout.verify_len),
                .draft_len = @intCast(layout.draft_len),
                .total_m = @intCast(layout.total_m),
                .intra_mask_va = self.intra_mask_dev.va,
                .rope_pos_va = self.rope_pos_dev.va,
                .attn_partial_va = self.attn_partial.va,
                .logits_va = self.logits.va,
                .argmax_part_val_va = self.argmax_part_val.va,
                .argmax_part_idx_va = self.argmax_part_idx.va,
                .argmax_out_val_va = self.argmax_out_val.va,
                .out_tok_va = self.out_tok.va,
                .carry_part_vals_va = self.carry_part_vals.va,
                .carry_part_ids_va = self.carry_part_ids.va,
                .carry_out_ids_va = self.carry_out_ids.va,
                .carry_out_wts_va = self.carry_out_wts.va,
                .draft_ids_va = self.draft_ids_dev.va,
                .mask_token_id = self.mask_token_id,
                .want_draft_argmax = (!is_stoch and layout.draft_len > 0),
            },
        );

        var k_live: usize = 0;
        while (1 + k_live < ver_len and packed_toks[1 + k_live] != self.mask_token_id) : (k_live += 1) {}

        var n_acc: usize = 0;
        var bonus_or_fix: u32 = 0;
        var kept: usize = 1;
        if (!is_stoch) {
            var ver_preds: [core.MAX_ONEPASS_BATCH]u32 = undefined;
            try self.arena.copyOut(rn.device, std.mem.sliceAsBytes(ver_preds[0..ver_len]), .{
                .va = self.out_tok.va,
                .offset = self.out_tok.offset,
                .size = ver_len * 4,
            });
            const outcome = core.verifyOnePassChainGreedy(packed_toks[0..ver_len], ver_preds[0..ver_len], self.mask_token_id);
            kept = outcome.kept;
            n_acc = kept - 1;
            bonus_or_fix = outcome.bonus;
        } else {
            try self.arena.copyOut(rn.device, std.mem.sliceAsBytes(self.cur_logits_host[0 .. layout.total_m * vocab_size]), .{
                .va = self.logits.va,
                .offset = self.logits.offset,
                .size = layout.total_m * vocab_size * 4,
            });
            if (k_live == 0) {
                bonus_or_fix = try core.sampleDraftRowExcludingMask(
                    rn.allocator,
                    &self.verify_scratch,
                    self.cur_logits_host[0..vocab_size],
                    0.0, // softcap already applied by kernel
                    @floatCast(sampling.temperature),
                    sampling.top_k,
                    @floatCast(sampling.top_p),
                    self.mask_token_id,
                    prng_state,
                );
                kept = 1;
                n_acc = 0;
            } else {
                const vres = try core.verifyStochasticRows(
                    rn.allocator,
                    &self.verify_scratch,
                    packed_toks[1 .. 1 + k_live],
                    self.prev_draft_logits_host[slot_idx][0 .. k_live * vocab_size],
                    self.cur_logits_host[0 .. (k_live + 1) * vocab_size],
                    vocab_size,
                    0.0,
                    @floatCast(sampling.temperature),
                    sampling.top_k,
                    @floatCast(sampling.top_p),
                    self.mask_token_id,
                    prng_state,
                );
                n_acc = vres.n_accepted;
                kept = n_acc + 1;
                bonus_or_fix = vres.bonus_or_fix_tok;
            }
        }

        for (0..n_acc) |i| out_emitted[i] = packed_toks[1 + i];
        out_emitted[n_acc] = bonus_or_fix;
        const full_accept = (k_live > 0 and n_acc == k_live);
        self.stats.recordStep(k_live, n_acc, full_accept);

        if (layout.draft_len > 0) {
            if (!is_stoch) {
                var draft_ids: [core.MAX_ONEPASS_BATCH]u32 = undefined;
                try self.arena.copyOut(rn.device, std.mem.sliceAsBytes(draft_ids[0..layout.draft_len]), .{
                    .va = self.draft_ids_dev.va,
                    .offset = self.draft_ids_dev.offset,
                    .size = layout.draft_len * 4,
                });
                var next_chain: [core.MAX_ONEPASS_BATCH]u32 = undefined;
                const live_tail = core.buildNextChainFromDropped(
                    draft_ids[0..layout.draft_len],
                    kept,
                    bonus_or_fix,
                    self.mask_token_id,
                    self.verify_width,
                    next_chain[0..self.verify_width],
                );
                if (self.verify_width > 1) {
                    @memcpy(ss.pending_drafts[0 .. self.verify_width - 1], next_chain[1..self.verify_width]);
                }
                ss.pending_draft_len = live_tail;
                if (live_tail > 0) self.stats.onepass_draft_hits += 1;
            } else {
                const d_base = self.cur_logits_host[layout.verify_len * vocab_size .. layout.total_m * vocab_size];
                var live_tail: usize = 0;
                for (1..self.verify_width) |mi| {
                    const idx = kept + mi - 1;
                    if (idx < layout.draft_len) {
                        const src_row = d_base[idx * vocab_size ..][0..vocab_size];
                        @memcpy(self.prev_draft_logits_host[slot_idx][(mi - 1) * vocab_size ..][0..vocab_size], src_row);
                        ss.pending_drafts[mi - 1] = try core.sampleDraftRowExcludingMask(
                            rn.allocator,
                            &self.verify_scratch,
                            src_row,
                            0.0,
                            @floatCast(sampling.temperature),
                            sampling.top_k,
                            @floatCast(sampling.top_p),
                            self.mask_token_id,
                            prng_state,
                        );
                        live_tail += 1;
                    } else {
                        ss.pending_drafts[mi - 1] = self.mask_token_id;
                    }
                }
                ss.pending_draft_len = live_tail;
                if (live_tail > 0) self.stats.onepass_draft_hits += 1;
            }
        } else {
            ss.pending_draft_len = 0;
        }
        return kept;
    }
};

pub fn draftLoraRowStartForConfig(cfg: *const adapter_mod.AdapterConfig) u32 {
    return if (cfg.lora_off_at_seed) 1 else 0;
}

/// Rejects adapter configs incompatible with the packed `[V verify | D draft]` kernel layout.
/// Requires `mode == .onepass` and `drop_p_prime == true` (no extra `P'` row between verify and draft).
pub fn validateOnePassAdapterConfig(cfg: *const adapter_mod.AdapterConfig) !void {
    if (cfg.mode != .onepass) return error.UnsupportedSoloSpecMode;
    if (!cfg.drop_p_prime) return error.UnsupportedDropPPrimeFalse;
}

fn validatePairShape(p: adapter_mod.LoraMatrixPairHost, H: u32, Q_dim: u32, KV_dim: u32) !void {
    switch (p.proj) {
        .q_proj => if (p.in_features != H or p.out_features != Q_dim) return error.ShapeMismatch,
        .k_proj, .v_proj => if (p.in_features != H or p.out_features != KV_dim) return error.ShapeMismatch,
        .o_proj => if (p.in_features != Q_dim or p.out_features != H) return error.ShapeMismatch,
        else => {},
    }
}
