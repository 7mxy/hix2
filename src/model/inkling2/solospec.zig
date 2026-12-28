//! SoloSpec speculative decoding adapter wiring for Inkling-2-Mini (§10A).
//! Reuses shared `spec.solospec_core`, `spec.driver`, and `loader/solospec_adapter.zig`
//! with `MAX_SOLOSPEC_BLOCK = 32` and overflow-checked scratch sizing.

const std = @import("std");
const abi = @import("abi");
const adapter_mod = @import("../../loader/solospec_adapter.zig");
const model_config = @import("../../loader/model_config.zig");
const spec = @import("../../spec/spec.zig");
const core = spec.solospec_core;
const cfgm = @import("config.zig");

pub const MAX_SOLOSPEC_BLOCK: u32 = adapter_mod.MAX_SOLOSPEC_BLOCK;
pub const CARRY_TOPK: usize = core.CARRY_TOPK;

comptime {
    if (MAX_SOLOSPEC_BLOCK != abi.HIX2_SOLOSPEC_MAX_BLOCK) {
        @compileError("inkling2 MAX_SOLOSPEC_BLOCK must match abi.HIX2_SOLOSPEC_MAX_BLOCK");
    }
}

pub fn validateAdapterConfig(cfg: *const adapter_mod.AdapterConfig, mc: *const model_config.ModelConfig) !void {
    try adapter_mod.validateAdapterForArch(
        cfg,
        @max(@as(u32, 1), mc.num_hidden_layers),
        @max(@as(u32, 1), mc.vocab_size),
        @max(@as(u32, 1), mc.n_routed_experts),
    );
}

pub fn isSupportedProjection(proj: adapter_mod.ProjectionKind) bool {
    return switch (proj) {
        .q_proj, .k_proj, .v_proj, .o_proj => true,
        else => false,
    };
}

fn checkedAlignForward256(n: usize) !usize {
    const bumped = std.math.add(usize, n, 255) catch return error.ArithmeticOverflow;
    return bumped & ~@as(usize, 255);
}

fn checkedLoraTensorBytes(rows: u32, cols: u32) !usize {
    const elems = std.math.mul(usize, @as(usize, rows), @as(usize, cols)) catch return error.ArithmeticOverflow;
    const raw = std.math.mul(usize, elems, 2) catch return error.ArithmeticOverflow;
    const aligned = try checkedAlignForward256(raw);
    return std.math.add(usize, aligned, 256) catch return error.ArithmeticOverflow;
}

pub const VramEstimate = struct {
    bytes: u64,
    metadata_loaded: bool,
};

/// Overflow-safe per-rank scratch + LoRA VRAM estimate for Inkling-2 SoloSpec.
pub fn estimateVramBytes(
    allocator: std.mem.Allocator,
    io: std.Io,
    mc: *const model_config.ModelConfig,
    adapter_dir: []const u8,
    tp_world: u32,
    block_mode: spec.SoloSpecBlockMode,
) !VramEstimate {
    const w: usize = @max(@as(usize, 1), tp_world);
    const v_loc: usize = std.math.divCeil(usize, @max(@as(usize, 1), mc.vocab_size), w) catch 1;
    var r_est: u32 = 64;
    var eff_block: u32 = block_mode.explicitSize() orelse MAX_SOLOSPEC_BLOCK;
    var lora_bytes: usize = 0;
    var metadata_loaded = false;

    if (adapter_mod.loadAdapterMetaSummary(allocator, io, adapter_dir)) |meta_val| {
        metadata_loaded = true;
        var meta = meta_val;
        defer meta.deinit();
        try validateAdapterConfig(&meta.cfg, mc);
        r_est = meta.cfg.r;
        eff_block = spec.litetree.resolveEffectiveBlockSize(
            block_mode,
            meta.cfg.block_size,
            false,
            1,
            MAX_SOLOSPEC_BLOCK,
        );
        for (meta.pairs) |p| {
            if (p.layer_idx >= mc.num_hidden_layers or !isSupportedProjection(p.proj)) continue;
            const a_sz = try checkedLoraTensorBytes(p.r, p.in_features);
            const b_sz = try checkedLoraTensorBytes(p.out_features, p.r);
            const pair_sz = std.math.add(usize, a_sz, b_sz) catch return error.ArithmeticOverflow;
            lora_bytes = std.math.add(usize, lora_bytes, pair_sz) catch return error.ArithmeticOverflow;
        }
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }

    const scratch_bytes = try adapter_mod.checkedSoloSpecRuntimeScratchBytesForBlock(
        eff_block,
        r_est,
        mc.hidden_size,
        v_loc,
        @as(usize, mc.hidden_size) * 2,
        1,
    );
    const total = std.math.add(usize, lora_bytes, scratch_bytes) catch return error.ArithmeticOverflow;
    const bumped = std.math.add(usize, total, 4095) catch return error.ArithmeticOverflow;
    return .{
        .bytes = @intCast(bumped & ~@as(usize, 4095)),
        .metadata_loaded = metadata_loaded,
    };
}

/// Host-side SoloSpec driver state wired through shared `SpeculatorDriver` primitives.
pub const Inkling2SoloSpecDriver = struct {
    cfg: adapter_mod.AdapterConfig,
    block_mode: spec.SoloSpecBlockMode = .auto,
    effective_block: u32,
    slot: core.SoloSpecSlotState = .{},
    stats: core.SoloSpecStats = .{},
    bank_sync: spec.driver.BankSyncState = .{},

    pub fn init(
        cfg: adapter_mod.AdapterConfig,
        mc: *const model_config.ModelConfig,
        block_mode: spec.SoloSpecBlockMode,
    ) !Inkling2SoloSpecDriver {
        try validateAdapterConfig(&cfg, mc);
        const eff = spec.litetree.resolveEffectiveBlockSize(
            block_mode,
            cfg.block_size,
            false,
            1,
            MAX_SOLOSPEC_BLOCK,
        );
        return .{
            .cfg = cfg,
            .block_mode = block_mode,
            .effective_block = eff,
        };
    }

    pub fn resetSlot(self: *Inkling2SoloSpecDriver, slot_idx: usize) void {
        self.slot.reset();
        self.bank_sync.clearSlot(slot_idx);
    }

    pub fn verifyGreedyAndRecord(
        self: *Inkling2SoloSpecDriver,
        draft_tokens: []const u32,
        ver_preds: []const u32,
    ) spec.VerifyResult {
        const res = spec.driver.verifyGreedyPreds(draft_tokens, ver_preds);
        self.stats.recordStep(draft_tokens.len, res.n_accepted, res.n_accepted == draft_tokens.len);
        return res;
    }
};

test "inkling2 solospec supports MAX_SOLOSPEC_BLOCK=32, validation, and SpeculatorDriver verify" {
    try std.testing.expectEqual(@as(u32, 32), MAX_SOLOSPEC_BLOCK);
    try std.testing.expect(isSupportedProjection(.q_proj));
    try std.testing.expect(isSupportedProjection(.o_proj));
    try std.testing.expect(!isSupportedProjection(.in_proj_qkv));

    const mc = model_config.ModelConfig{
        .hidden_size = cfgm.Inkling2Config.hidden_size,
        .num_hidden_layers = cfgm.Inkling2Config.num_hidden_layers,
        .vocab_size = cfgm.Inkling2Config.vocab_size,
        .n_routed_experts = cfgm.Inkling2Config.n_routed_experts,
    };
    const cfg = adapter_mod.AdapterConfig{
        .r = 64,
        .lora_alpha = 128.0,
        .scaling = 2.0,
        .block_size = 32,
        .mask_token_id = 200050,
        .moe_top_k = cfgm.Inkling2Config.num_experts_per_tok,
        .carry_topk = 8,
    };
    var drv = try Inkling2SoloSpecDriver.init(cfg, &mc, .b32);
    try std.testing.expectEqual(@as(u32, 32), drv.effective_block);
    const vres = drv.verifyGreedyAndRecord(&[_]u32{ 1, 2, 3 }, &[_]u32{ 1, 2, 3, 4 });
    try std.testing.expectEqual(@as(usize, 3), vres.n_accepted);
    try std.testing.expectEqual(@as(u32, 4), vres.bonus_or_fix_tok);
    try std.testing.expectEqual(@as(u64, 1), drv.stats.full_accepts);

    const est = try estimateVramBytes(std.testing.allocator, std.testing.io, &mc, "/nonexistent-solospec-dir", 1, .b32);
    try std.testing.expect(est.bytes > 64 * 1024);
    try std.testing.expect(!est.metadata_loaded);
    try std.testing.expectError(error.ArithmeticOverflow, checkedLoraTensorBytes(std.math.maxInt(u32), std.math.maxInt(u32)));
}
