// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Attribution:
//   Shared Qwen4 FITQ v1.x / v2.0 checkpoint loader core (`Morrowmake/fitq`,
//   https://github.com/Morrowmake/fitq — FORMAT.md CC-BY-4.0; reference decoders
//   Apache-2.0).

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const model_config = @import("../../loader/model_config.zig");
const fitq = @import("../../loader/fitq.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const types = @import("types.zig");
const ngram = @import("ngram.zig");
const util = @import("util").common;
const weights = @import("weights.zig");
const mtp_core = @import("../../spec/mtp_core.zig");
const pp_plan = @import("../../sched/pp_plan.zig");

pub const TILE_HW: u32 = fitq_loader_common.TILE_HW;
pub const QuantBlobShard = fitq_loader_common.QuantBlobShard;
pub const ModelNames = fitq_loader_common.ModelNames;
pub const MatrixKind = fitq_loader_common.MatrixKind;
pub const DirectU8View = fitq_loader_common.DirectU8View;
pub const DiskU8Loc = fitq_loader_common.DiskU8Loc;
pub const RecordMeta = fitq_loader_common.RecordMeta;
pub const CodecOptions = fitq_loader_common.CodecOptions;
pub const sliceSignBits = fitq_loader_common.sliceSignBits;
pub const sliceSignBitsBytes = fitq_loader_common.sliceSignBitsBytes;
pub const quantizeRowI8WithF16Scale = fitq_loader_common.quantizeRowI8WithF16Scale;
pub const ResolvedMatrixPlan = fitq_loader_common.ResolvedMatrixPlan;
const fillU8AndF16ScaleFromDirect = fitq_loader_common.fillU8AndF16ScaleFromDirect;

pub fn v5MirrorFromFitqDesc(df: abi.Hix2FitqDesc) abi.Hix2Hi2V5Desc {
    var d5 = std.mem.zeroes(abi.Hix2Hi2V5Desc);
    d5.row_scale_va = df.eff_scale_va;
    d5.r_total = df.r_total;
    d5.k_cols = df.k_cols;
    d5.rot_in = @intCast(df.rot_in);
    d5.rot_out = @intCast(df.rot_out);
    return d5;
}

pub fn fitqMoeShardsForLayer(
    mc: *const model_config.ModelConfig,
    sh: types.Qwen4ShardingPlan,
    layer_idx: usize,
) struct { w13: QuantBlobShard, w2: QuantBlobShard } {
    const moe_sh = sh.moeShardForLayer(mc, layer_idx);
    const w13_shard: QuantBlobShard = if (sh.moe_ep)
        .{ .expert_shard = .{ .ep_world = sh.moe_ep_world, .ep_rank = sh.moe_ep_rank } }
    else
        .{ .split_half_row_shard = .{ .half_rows = mc.intermediate_size, .part_off = moe_sh.off, .part_len = moe_sh.len } };
    const w2_shard: QuantBlobShard = if (sh.moe_ep)
        .{ .expert_shard = .{ .ep_world = sh.moe_ep_world, .ep_rank = sh.moe_ep_rank } }
    else
        .{ .k_shard = .{ .k_lo = moe_sh.off, .k_slice = moe_sh.len } };
    return .{ .w13 = w13_shard, .w2 = w2_shard };
}

pub fn freePleWeights(allocator: std.mem.Allocator, p: *types.LayerPleWeights) void {
    allocator.free(p.layer_multipliers);
    allocator.free(p.ngram_offsets);
    allocator.free(p.ngram_vocab_sizes);
    switch (p.ngram_backing) {
        .ram => |rm| {
            for (rm.i8_allocs) |b| allocator.free(b);
            for (rm.scale_allocs) |b| allocator.free(b);
            allocator.free(rm.i8_allocs);
            allocator.free(rm.scale_allocs);
            allocator.free(rm.views);
        },
        .disk => |d| allocator.free(d),
    }
}

pub fn buildFitqMoeOffloadConfig(
    dev_idx: u32,
    mem_kind: hal.MemKind,
    cfg: types.Qwen4EngineConfig,
    min_slots_per_layer: usize,
) expert_pager.MoeOffloadConfig {
    return .{
        .dev_idx = dev_idx,
        .vram_kind = mem_kind,
        .vram_budget_mb = cfg.moe_offload_vram_mb,
        .ram_budget_mb = cfg.moe_offload_ram_mb,
        .vram_slots_per_layer = cfg.moe_offload_vram_slots_per_layer,
        .ram_slots_per_layer = cfg.moe_offload_ram_slots_per_layer,
        .disk_path = cfg.moe_offload_disk_path,
        .ssd_cache_dir = cfg.moe_ssd_cache_dir,
        .ssd_offload = cfg.moe_ssd_offload,
        .min_slots_per_layer = min_slots_per_layer,
        .lookahead_stage_disk = false,
    };
}

pub fn isRoutedExpertRecord(names: *const ModelNames, rec: RecordMeta) bool {
    if (rec.is_expert_role) return true;
    if (std.mem.startsWith(u8, rec.name, names.layers)) {
        const rest = rec.name[names.layers.len..];
        if (std.mem.indexOfScalar(u8, rest, '.')) |dot1| {
            const after_l = rest[dot1 + 1 ..];
            if (std.mem.startsWith(u8, after_l, names.experts)) {
                const after_exp = after_l[names.experts.len..];
                if (after_exp.len > 0 and after_exp[0] == '.' and
                    (std.mem.endsWith(u8, after_exp, ".gate_up") or std.mem.endsWith(u8, after_exp, ".down")))
                {
                    return true;
                }
            }
        }
    }
    return false;
}

pub fn freeSlabBytesPerLayer(allocator: std.mem.Allocator, slabs: [][]usize) void {
    for (slabs) |row| allocator.free(row);
    allocator.free(slabs);
}

pub fn measureOffloadLayoutSizes(
    comptime SourceT: type,
    allocator: std.mem.Allocator,
    src: *const SourceT,
    mc: *const model_config.ModelConfig,
    sh: types.Qwen4ShardingPlan,
    opts: CodecOptions,
    collect_slabs: bool,
) !struct { pb_per_layer: []usize, slabs_per_layer: ?[][]usize } {
    const nm = try src.names();
    const num_layers: usize = @intCast(mc.num_hidden_layers);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const pb_per_layer = try allocator.alloc(usize, num_layers);
    errdefer allocator.free(pb_per_layer);
    const slabs_per_layer: ?[][]usize = if (collect_slabs) try allocator.alloc([]usize, num_layers) else null;
    var alloc_rows: usize = 0;
    errdefer if (slabs_per_layer) |sl| {
        for (sl[0..alloc_rows]) |row| allocator.free(row);
        allocator.free(sl);
    };
    const layouts = try allocator.alloc(expert_pager.FitqExpertLayout, n_exp);
    defer allocator.free(layouts);

    var nbuf: [256]u8 = undefined;
    for (0..num_layers) |l| {
        const slabs_row: ?[]usize = if (slabs_per_layer) |sl| blk: {
            sl[l] = try allocator.alloc(usize, n_exp);
            alloc_rows = l + 1;
            break :blk sl[l];
        } else null;
        const shards = fitqMoeShardsForLayer(mc, sh, l);
        var max_slab: usize = 256;
        for (0..n_exp) |e| {
            const name13 = try std.fmt.bufPrint(&nbuf, "{s}{d}.{s}.{d}.gate_up", .{ nm.layers, l, nm.experts, e });
            const meta13 = try src.lookupMeta(name13);
            const plan13 = try ResolvedMatrixPlan.resolve(meta13, shards.w13, opts);

            const name2 = try std.fmt.bufPrint(&nbuf, "{s}{d}.{s}.{d}.down", .{ nm.layers, l, nm.experts, e });
            const meta2 = try src.lookupMeta(name2);
            const plan2 = try ResolvedMatrixPlan.resolve(meta2, shards.w2, opts);

            const os_va_hint: u64 = if (plan2.rot_out > 1) 1 else 0;
            const ex_layout = expert_pager.FitqExpertLayout{
                .w13 = plan13.toPagerLayout(0, 0, true),
                .w2 = plan2.toPagerLayout(0, os_va_hint, false),
            };
            layouts[e] = ex_layout;
            const sb = try expert_pager.computeFitqExpertSlabBytes(ex_layout);
            if (slabs_row) |sr| sr[e] = sb;
            max_slab = @max(max_slab, sb);
        }
        pb_per_layer[l] = max_slab;
    }
    return .{ .pb_per_layer = pb_per_layer, .slabs_per_layer = slabs_per_layer };
}

pub fn measurePageBytesPerLayer(
    comptime SourceT: type,
    allocator: std.mem.Allocator,
    src: *const SourceT,
    mc: *const model_config.ModelConfig,
    sh: types.Qwen4ShardingPlan,
    opts: CodecOptions,
) ![]usize {
    const res = try measureOffloadLayoutSizes(SourceT, allocator, src, mc, sh, opts, false);
    return res.pb_per_layer;
}

pub fn readPageBytesPerLayerForTp(
    comptime SourceT: type,
    allocator: std.mem.Allocator,
    src: *const SourceT,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
    opts: CodecOptions,
) ![]usize {
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh_off = try types.Qwen4ShardingPlan.initWithOptions(mc, w, tp_rank, .{
        .allow_hc_shard = true,
        .allow_moe_ep = false,
    });
    return try measurePageBytesPerLayer(SourceT, allocator, src, mc, sh_off, opts);
}

pub fn xorshift32(state: *u32) u32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.* = x;
    return x;
}

pub fn hasMtpRecords(comptime SourceT: type, src: *const SourceT) bool {
    return src.hasRecord("mtp.fc_embedding.weight") or src.hasRecord("mtp.fc_embedding");
}

fn isPleHostOnlyRecord(name: []const u8) bool {
    if (std.mem.indexOf(u8, name, ".ple.ple_embedding.ngram_embedding.shard_") != null) return true;
    if (std.mem.indexOf(u8, name, ".ple.ngram.") != null) return true;
    return std.mem.endsWith(u8, name, ".ple.ple_embedding.layer_multipliers") or
        std.mem.endsWith(u8, name, ".ple.ple_embedding.ngram_heads_offsets") or
        std.mem.endsWith(u8, name, ".ple.ple_embedding.ngram_heads_vocab_sizes");
}

fn isShardedArenaRecord(nm: *const ModelNames, name: []const u8, sh: types.Qwen4ShardingPlan, is_exp: bool) bool {
    if (is_exp) return true;
    if (std.mem.eql(u8, name, nm.head)) return true;
    if (std.mem.indexOf(u8, name, "self_attn.q_proj.") != null or
        std.mem.indexOf(u8, name, "self_attn.o_proj.") != null)
    {
        return true;
    }
    if (sh.shard_qsa_kv and
        (std.mem.indexOf(u8, name, "self_attn.k_proj.") != null or
            std.mem.indexOf(u8, name, "self_attn.v_proj.") != null))
    {
        return true;
    }
    if (std.mem.indexOf(u8, name, "linear_attn.in_proj_qkv.") != null or
        std.mem.indexOf(u8, name, "linear_attn.in_proj_z.") != null or
        std.mem.indexOf(u8, name, "linear_attn.out_proj.") != null or
        std.mem.indexOf(u8, name, "linear_attn.in_proj_a.") != null or
        std.mem.indexOf(u8, name, "linear_attn.in_proj_b.") != null or
        std.mem.indexOf(u8, name, "linear_attn.conv1d.") != null or
        std.mem.endsWith(u8, name, "linear_attn.A_log") or
        std.mem.endsWith(u8, name, "linear_attn.dt_bias"))
    {
        return true;
    }
    if (std.mem.indexOf(u8, name, "mlp.shared_expert.gate_proj.") != null or
        std.mem.indexOf(u8, name, "mlp.shared_expert.up_proj.") != null or
        std.mem.indexOf(u8, name, "mlp.shared_expert.down_proj.") != null)
    {
        return true;
    }
    if (sh.hc_sharded and
        (std.mem.indexOf(u8, name, ".input_mix_weight_down.") != null or
            std.mem.indexOf(u8, name, ".input_mix_weight_up.") != null))
    {
        return true;
    }
    return false;
}

fn isUploadedAsF16InArena(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".input_mix_weight_down") != null or
        std.mem.indexOf(u8, name, ".input_mix_weight_up") != null or
        std.mem.indexOf(u8, name, ".block_inject_weight") != null or
        std.mem.indexOf(u8, name, ".hc_norm") != null or
        std.mem.eql(u8, name, "final_hc.down") or
        std.mem.eql(u8, name, "final_hc.up") or
        std.mem.eql(u8, name, "final_hc.norm") or
        std.mem.indexOf(u8, name, ".ple.key_proj") != null or
        std.mem.indexOf(u8, name, ".ple.value_proj") != null or
        std.mem.indexOf(u8, name, ".ple.norm_") != null or
        std.mem.indexOf(u8, name, ".ple.conv1d") != null or
        std.mem.indexOf(u8, name, "linear_attn.in_proj_a") != null or
        std.mem.indexOf(u8, name, "linear_attn.in_proj_b") != null or
        std.mem.indexOf(u8, name, "linear_attn.conv1d") != null or
        std.mem.indexOf(u8, name, "linear_attn.dt_bias") != null or
        std.mem.indexOf(u8, name, "linear_attn.norm") != null or
        std.mem.indexOf(u8, name, "self_attn.q_norm") != null or
        std.mem.indexOf(u8, name, "self_attn.k_norm") != null or
        std.mem.indexOf(u8, name, "indexer.index_qk_proj") != null or
        std.mem.indexOf(u8, name, "indexer.q_layernorm") != null or
        std.mem.indexOf(u8, name, "indexer.k_layernorm") != null or
        std.mem.indexOf(u8, name, "mlp.gate.weight") != null or
        std.mem.indexOf(u8, name, "mlp.shared_expert_gate") != null;
}

fn parseLayerIdx(nm: *const ModelNames, name: []const u8) ?usize {
    if (!std.mem.startsWith(u8, name, nm.layers)) return null;
    const rest = name[nm.layers.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    return std.fmt.parseInt(usize, rest[0..dot], 10) catch null;
}

pub fn recordBelongsToStage(nm: *const ModelNames, name: []const u8, stage: pp_plan.StageSlice) bool {
    if (std.mem.eql(u8, name, nm.embedding) or
        std.mem.eql(u8, name, "embed.row_i8") or
        std.mem.eql(u8, name, "embed.row_scale"))
    {
        return stage.has_embed;
    }
    if (std.mem.eql(u8, name, nm.head) or
        std.mem.startsWith(u8, name, "model.language_model.hyper_connection_mixer.") or
        std.mem.eql(u8, name, "model.language_model.norm.weight") or
        std.mem.eql(u8, name, "model.norm.weight") or
        std.mem.startsWith(u8, name, "final_hc."))
    {
        return stage.has_head;
    }
    if (parseLayerIdx(nm, name)) |l| {
        return stage.containsLayer(@intCast(l));
    }
    return true;
}

fn gdnQkvRowRanges(sh: types.Qwen4ShardingPlan) [3]QuantBlobShard.RowRange {
    return .{
        .{ .row_start = sh.gdn_q_row_off, .row_count = sh.k_dim_local },
        .{ .row_start = sh.gdn_k_row_off, .row_count = sh.k_dim_local },
        .{ .row_start = sh.gdn_v_row_off, .row_count = sh.v_dim_local },
    };
}

fn shardForArenaRecord(
    nm: *const ModelNames,
    rec: RecordMeta,
    mc: *const model_config.ModelConfig,
    sh: types.Qwen4ShardingPlan,
    is_exp: bool,
    qkv_buf: *[3]QuantBlobShard.RowRange,
) QuantBlobShard {
    if (sh.tp_world <= 1 or !isShardedArenaRecord(nm, rec.name, sh, is_exp)) return .full;
    if (is_exp) {
        const l = parseLayerIdx(nm, rec.name) orelse 0;
        const shards = fitqMoeShardsForLayer(mc, sh, l);
        return if (std.mem.endsWith(u8, rec.name, ".down")) shards.w2 else shards.w13;
    }
    if (std.mem.eql(u8, rec.name, nm.head)) {
        return .{ .row_shard = .{ .row_lo = sh.lm_block_lo * 64, .row_count = sh.vocab_local } };
    }
    if (std.mem.indexOf(u8, rec.name, "self_attn.q_proj.") != null) {
        return .{ .row_shard = .{ .row_lo = sh.qsa_q_row_off, .row_count = sh.qsa_q_rows_local } };
    }
    if (std.mem.indexOf(u8, rec.name, "self_attn.k_proj.") != null or
        std.mem.indexOf(u8, rec.name, "self_attn.v_proj.") != null)
    {
        return if (sh.shard_qsa_kv)
            .{ .row_shard = .{ .row_lo = sh.qsa_kv_row_off, .row_count = sh.qsa_kv_rows_local } }
        else
            .full;
    }
    if (std.mem.indexOf(u8, rec.name, "self_attn.o_proj.") != null) {
        return .{ .k_shard = .{ .k_lo = sh.qsa_o_k_lo, .k_slice = sh.qsa_o_k_slice } };
    }
    if (std.mem.indexOf(u8, rec.name, "linear_attn.in_proj_qkv.") != null) {
        qkv_buf.* = gdnQkvRowRanges(sh);
        return .{ .row_ranges = qkv_buf };
    }
    if (std.mem.indexOf(u8, rec.name, "linear_attn.in_proj_z.") != null) {
        return .{ .row_shard = .{ .row_lo = sh.gdn_z_row_off, .row_count = sh.v_dim_local } };
    }
    if (std.mem.indexOf(u8, rec.name, "linear_attn.out_proj.") != null) {
        return .{ .k_shard = .{ .k_lo = sh.gdn_out_k_lo, .k_slice = sh.v_dim_local } };
    }
    if (std.mem.indexOf(u8, rec.name, "mlp.shared_expert.gate_proj.") != null or
        std.mem.indexOf(u8, rec.name, "mlp.shared_expert.up_proj.") != null)
    {
        const l = parseLayerIdx(nm, rec.name) orelse 0;
        const s_sh = sh.shShardForLayer(mc, l);
        return .{ .row_shard = .{ .row_lo = s_sh.off, .row_count = s_sh.len } };
    }
    if (std.mem.indexOf(u8, rec.name, "mlp.shared_expert.down_proj.") != null) {
        const l = parseLayerIdx(nm, rec.name) orelse 0;
        const s_sh = sh.shShardForLayer(mc, l);
        return .{ .k_shard = .{ .k_lo = s_sh.off, .k_slice = s_sh.len } };
    }
    return .full;
}

pub fn estimateArenaBytes(
    comptime SourceT: type,
    src: *const SourceT,
    mc: *const model_config.ModelConfig,
    sh: types.Qwen4ShardingPlan,
    tp_world: u32,
    offload_moe: bool,
    load_mtp: bool,
    opts: CodecOptions,
) !u64 {
    return estimateArenaBytesStage(SourceT, src, mc, sh, tp_world, offload_moe, load_mtp, opts, null);
}

pub fn estimateArenaBytesStage(
    comptime SourceT: type,
    src: *const SourceT,
    mc: *const model_config.ModelConfig,
    sh: types.Qwen4ShardingPlan,
    tp_world: u32,
    offload_moe: bool,
    load_mtp: bool,
    opts: CodecOptions,
    stage_opt: ?pp_plan.StageSlice,
) !u64 {
    const nm = try src.names();
    const w: u64 = @max(@as(u64, 1), tp_world);
    const h_kv: u64 = @max(@as(u64, 1), mc.num_key_value_heads);
    const h_kv_loc: u64 = @min(h_kv, @max(@as(u64, 1), sh.h_kv_local));
    const stage_layers: u64 = if (stage_opt) |st| @intCast(st.layerCount()) else @as(u64, mc.num_hidden_layers);
    var sharded_sum: u64 = 0;
    var sharded_qsa_kv_sum: u64 = 0;
    var reencoded_local_sum: u64 = 0;
    var replicated_sum: u64 = 0;
    var sharded_mats: u64 = 0;
    var replicated_mats: u64 = 0;
    var sign_bytes: u64 = @as(u64, mc.hidden_size) / 4 * 256;

    const count = src.recordCount();
    for (0..count) |ri| {
        const rec = src.recordMetaAt(ri);
        if (rec.skip_in_arena or rec.is_vision_or_table or isPleHostOnlyRecord(rec.name)) continue;
        const is_emb = std.mem.eql(u8, rec.name, nm.embedding);
        if (stage_opt) |st| {
            if (!recordBelongsToStage(&nm, rec.name, st) and !(load_mtp and is_emb)) continue;
        }
        const is_exp = isRoutedExpertRecord(&nm, rec);
        if (offload_moe and is_exp) continue;

        if (std.mem.eql(u8, rec.name, nm.embedding)) {
            const rows: u64 = rec.shape[0];
            const cols: u64 = rec.shape[1];
            replicated_sum += rows * cols + rows * 4 + 512;
            continue;
        }
        if (rec.kind == .signs) {
            sign_bytes += std.mem.alignForward(u64, @max(rec.payload_bytes, 64), 64);
            continue;
        }

        const is_sharded = (w > 1) and isShardedArenaRecord(&nm, rec.name, sh, is_exp);
        var qkv_buf: [3]QuantBlobShard.RowRange = undefined;
        const shard = shardForArenaRecord(&nm, rec, mc, sh, is_exp, &qkv_buf);

        var rec_bytes: u64 = rec.payload_bytes;
        if (isUploadedAsF16InArena(rec.name)) {
            var elems: u64 = 1;
            for (0..rec.rank) |di| elems *= @as(u64, rec.shape[di]);
            const f16_sz = elems * 2 + if (rec.rank == 2) @as(u64, rec.shape[0]) * 4 else 0;
            rec_bytes = @max(rec_bytes, f16_sz);
        } else if (rec.kind == .@"packed" and rec.rank == 2) {
            const plan_opt = ResolvedMatrixPlan.resolve(rec, shard, opts) catch null;
            const needs_reencode = if (plan_opt) |p|
                p.needs_reencode_plain8
            else
                (rec.rot_in > opts.max_rot_in or rec.rot_out > opts.max_rot_out);
            if (needs_reencode) {
                if (plan_opt) |p| {
                    const p_bytes: u64 = @as(u64, p.qdataLen()) + @as(u64, p.effScaleLen());
                    if (is_sharded and shard != .full and shard != .expert_shard) {
                        reencoded_local_sum += p_bytes;
                        sharded_mats += 1;
                        continue;
                    }
                    rec_bytes = p_bytes;
                } else {
                    rec_bytes = @as(u64, rec.shape[0]) * @as(u64, rec.shape[1]) + @as(u64, rec.shape[0]) * 4;
                }
            } else {
                if (!opts.scale_is_f32) rec_bytes += @as(u64, rec.shape[0]) * 4;
                if (rec.rot_out > 1) rec_bytes += std.mem.alignForward(u64, ((@as(u64, rec.shape[0]) + 31) / 32) * 4, 64);
            }
        } else if (rec.kind == .plain8) {
            if (!opts.scale_is_f32 and rec.rank == 2) rec_bytes += @as(u64, rec.shape[0]) * 4;
            if (rec.rot_out > 1 and rec.rank == 2) rec_bytes += std.mem.alignForward(u64, ((@as(u64, rec.shape[0]) + 31) / 32) * 4, 64);
        } else if (rec.kind == .exact and rec.rank == 2) {
            rec_bytes = @max(rec_bytes, @as(u64, rec.shape[0]) * @as(u64, rec.shape[1]) * 2) + @as(u64, rec.shape[0]) * 4;
        }

        const is_mat = (rec.rank == 2) and (rec.kind == .@"packed" or rec.kind == .plain8 or rec.kind == .exact);
        if (is_sharded) {
            const is_qsa_kv = sh.shard_qsa_kv and
                (std.mem.indexOf(u8, rec.name, "self_attn.k_proj.") != null or
                    std.mem.indexOf(u8, rec.name, "self_attn.v_proj.") != null);
            if (is_qsa_kv) {
                sharded_qsa_kv_sum += rec_bytes;
            } else {
                sharded_sum += rec_bytes;
            }
            if (is_mat) sharded_mats += 1;
        } else {
            replicated_sum += rec_bytes;
            if (is_mat) replicated_mats += 1;
        }
    }

    const qsa_kv_sharded: u64 = (sharded_qsa_kv_sum * h_kv_loc + h_kv - 1) / h_kv;
    const tp_sharded: u64 = (sharded_sum + w - 1) / w + qsa_kv_sharded + reencoded_local_sum;
    const shard_slack: u64 = if (w > 1) sharded_mats * 4096 + tp_sharded / 64 else sharded_mats * 512;
    const align_slack: u64 = (sharded_mats + replicated_mats) * 512;
    const hc_i8_bytes: u64 = stage_layers * 2 *
        (@as(u64, sh.hc_r_local) * @as(u64, mc.hc_count) * @as(u64, mc.hidden_size) +
            @as(u64, mc.hc_count) * @as(u64, sh.hc_h_local) * @as(u64, mc.hc_lowrank) + 512);
    const desc_bytes: u64 = (sharded_mats + replicated_mats + stage_layers * @as(u64, mc.n_routed_experts) * 2 + 64) * 128;
    const out_signs_stride: u64 = std.mem.alignForward(u64, ((@as(u64, mc.hidden_size) + 31) / 32) * 4, 64);
    const w2_out_signs_bytes: u64 = if (offload_moe)
        stage_layers * (@as(u64, mc.n_routed_experts) * out_signs_stride + 256)
    else
        0;
    const mtp_bytes: u64 = if (load_mtp)
        types.Qwen4MtpWeights.computeWeightVramBytes(mc, @max(@as(u32, 1), tp_world)) + 128 * 1024
    else
        0;
    return replicated_sum + tp_sharded + shard_slack + align_slack + hc_i8_bytes + sign_bytes + desc_bytes + w2_out_signs_bytes + mtp_bytes + 8 * 1024 * 1024;
}

pub fn estimateStageWeightsVramBytesExFromSource(
    comptime SourceT: type,
    src: *const SourceT,
    mc: *const model_config.ModelConfig,
    stage: pp_plan.StageSlice,
    tp_world: u32,
    host_embed: bool,
    allow_hc_shard: bool,
    load_mtp: bool,
    opts: CodecOptions,
) !u64 {
    try weights.validateQwen4LoadInvariants(mc);
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh = try types.Qwen4ShardingPlan.initWithOptions(mc, w, 0, .{
        .allow_hc_shard = allow_hc_shard,
        .allow_moe_ep = false,
    });
    const eff_mtp = load_mtp and stage.has_head;
    const need_embed = stage.has_embed or eff_mtp;
    const emb_fitq_bytes: u64 = if (need_embed and host_embed)
        @as(u64, mc.vocab_size) * @as(u64, mc.hidden_size) + @as(u64, mc.vocab_size) * 4
    else
        0;
    const raw = try estimateArenaBytesStage(SourceT, src, mc, sh, w, false, eff_mtp, opts, stage);
    return raw -| emb_fitq_bytes;
}

pub fn estimateStageWeightsVramBytesFromSource(
    comptime SourceT: type,
    src: *const SourceT,
    mc: *const model_config.ModelConfig,
    stage: pp_plan.StageSlice,
    tp_world: u32,
    host_embed: bool,
    allow_hc_shard: bool,
    opts: CodecOptions,
) !u64 {
    return estimateStageWeightsVramBytesExFromSource(SourceT, src, mc, stage, tp_world, host_embed, allow_hc_shard, false, opts);
}

pub fn readVramInfoFromSource(
    comptime SourceT: type,
    allocator: std.mem.Allocator,
    src: *const SourceT,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    opts: CodecOptions,
) !weights.PackVramInfo {
    try weights.validateQwen4LoadInvariants(mc);
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh_full = try types.Qwen4ShardingPlan.initWithOptions(mc, w, 0, .{
        .allow_hc_shard = false,
        .allow_moe_ep = types.Qwen4ShardingPlan.resolveAllowMoeEp(mc, w),
    });
    const sh_off = try types.Qwen4ShardingPlan.initWithOptions(mc, w, 0, .{
        .allow_hc_shard = true,
        .allow_moe_ep = false,
    });
    const full_bytes = try estimateArenaBytes(SourceT, src, mc, sh_full, w, false, false, opts);
    const off_bytes = @min(full_bytes, try estimateArenaBytes(SourceT, src, mc, sh_off, w, true, false, opts));
    const min_moe_pool_per_slot_bytes: u64 = if (mc.n_routed_experts > 0) blk_min: {
        const pb_per_layer = measurePageBytesPerLayer(SourceT, allocator, src, mc, sh_off, opts) catch break :blk_min 0;
        defer allocator.free(pb_per_layer);
        var max_pb: u64 = 0;
        for (pb_per_layer) |pb| max_pb = @max(max_pb, pb);
        break :blk_min @as(u64, pb_per_layer.len) * max_pb;
    } else 0;
    const min_moe_top_k: u64 = @max(@as(u64, 1), @min(@as(u64, @intCast(@max(mc.n_routed_experts, 1))), @as(u64, @intCast(mc.allocMoeTopk()))));
    const emb_est_bytes: u64 = @as(u64, mc.vocab_size) * @as(u64, mc.hidden_size) + @as(u64, mc.vocab_size) * 4;
    return .{
        .mc = mc.*,
        .full_weights_bytes = full_bytes,
        .offloaded_weights_bytes = off_bytes,
        .embed_bytes = emb_est_bytes,
        .min_moe_pool_bytes = min_moe_pool_per_slot_bytes * min_moe_top_k,
        .min_moe_pool_per_slot_bytes = min_moe_pool_per_slot_bytes,
        .has_mtp = hasMtpRecords(SourceT, src),
    };
}

pub fn computeColdRamNoSpillBytesFromSource(
    comptime SourceT: type,
    allocator: std.mem.Allocator,
    src: *const SourceT,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    moe_offload_vram_mb: usize,
    min_slots_per_layer: usize,
    non_inclusive: bool,
    opts: CodecOptions,
) !u64 {
    const w: u32 = @max(@as(u32, 1), tp_world);
    var max_cold_bytes: ?u64 = null;
    for (0..w) |r| {
        const sh_off = try types.Qwen4ShardingPlan.initWithOptions(mc, w, @intCast(r), .{
            .allow_hc_shard = true,
            .allow_moe_ep = false,
        });
        const sizes = try measureOffloadLayoutSizes(SourceT, allocator, src, mc, sh_off, opts, true);
        defer allocator.free(sizes.pb_per_layer);
        defer if (sizes.slabs_per_layer) |sl| freeSlabBytesPerLayer(allocator, sl);
        const rank_cold = try expert_pager.MoeExpertPager.computeColdRamNoSpillBytes(
            allocator,
            sizes.pb_per_layer.len,
            @intCast(mc.n_routed_experts),
            sizes.pb_per_layer,
            .{
                .vram_budget_mb = moe_offload_vram_mb,
                .min_slots_per_layer = @max(@as(usize, 1), min_slots_per_layer),
                .non_inclusive = non_inclusive,
                .expert_bytes_per_layer = sizes.slabs_per_layer,
            },
        );
        max_cold_bytes = if (max_cold_bytes) |cur| @max(cur, rank_cold) else rank_cold;
    }
    return max_cold_bytes.?;
}

pub fn estimateServingVramFromSourceTp(
    comptime SourceT: type,
    src: *const SourceT,
    mc: *const model_config.ModelConfig,
    max_seq: u32,
    max_chunk: u32,
    moe_offload_vram_mb: usize,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
    opts: CodecOptions,
) !types.Qwen4VramEstimate {
    try weights.validateQwen4LoadInvariants(mc);
    const w: u32 = @max(@as(u32, 1), tp_world);
    const offload_moe = (moe_offload_vram_mb > 0);
    const sh = try types.Qwen4ShardingPlan.initWithOptions(mc, w, 0, .{
        .allow_hc_shard = offload_moe,
        .allow_moe_ep = (!offload_moe) and types.Qwen4ShardingPlan.resolveAllowMoeEp(mc, w),
    });
    const w_bytes = (try estimateArenaBytes(SourceT, src, mc, sh, w, offload_moe, false, opts)) +
        (if (offload_moe) @as(u64, moe_offload_vram_mb) * 1024 * 1024 else 0);
    return try weights.estimateServingVramFromConfig(mc, w_bytes, max_seq, max_chunk, kv_mode, w, false);
}

const PleDiskState = struct {
    allocator: std.mem.Allocator,
    fd_map: std.AutoHashMap(usize, util.Fd),
    cache_fd: ?util.Fd = null,
    cache_off: u64 = 0,

    fn init(allocator: std.mem.Allocator) PleDiskState {
        return .{
            .allocator = allocator,
            .fd_map = std.AutoHashMap(usize, util.Fd).init(allocator),
        };
    }

    fn deinitCloseOnErr(self: *PleDiskState) void {
        var it = self.fd_map.valueIterator();
        while (it.next()) |fd| util.closeFd(fd.*);
        self.fd_map.deinit();
        if (self.cache_fd) |cfd| util.closeFd(cfd);
    }

    fn getOrOpenShardFd(self: *PleDiskState, comptime SourceT: type, src: *const SourceT, shard_idx: usize) !util.Fd {
        if (self.fd_map.get(shard_idx)) |fd| return fd;
        const fd = try src.openPleShardFd(self.allocator, shard_idx);
        errdefer util.closeFd(fd);
        try self.fd_map.put(shard_idx, fd);
        return fd;
    }

    fn ensureCacheFd(self: *PleDiskState, dir_hint: []const u8) !util.Fd {
        if (self.cache_fd) |cfd| return cfd;
        var tbuf: [512]u8 = undefined;
        var pbuf: [512]u8 = undefined;
        const t_now: u64 = @truncate(@as(u128, @bitCast(util.nowNs())));
        const use_hint = dir_hint.len > 0 and dir_hint.len + 48 < pbuf.len and
            !(@import("builtin").os.tag == .windows and (std.mem.eql(u8, dir_hint, "/tmp") or std.mem.eql(u8, dir_hint, "\\tmp")));
        const base = if (use_hint) dir_hint else util.tempDir(&tbuf);
        const sep = if (@import("builtin").os.tag == .windows) "\\" else "/";
        const path = try std.fmt.bufPrint(&pbuf, "{s}{s}.hix2_fitq_ple_{d}.cache", .{ base, sep, t_now });
        util.ensureParentDirs(path);
        var zbuf: [512]u8 = undefined;
        if (path.len >= zbuf.len) return error.NameTooLong;
        @memcpy(zbuf[0..path.len], path);
        zbuf[path.len] = 0;
        const path_z: [*:0]const u8 = @ptrCast(&zbuf);
        const fd = try util.openFd(path_z, .rdwr_creat_trunc, 0o600);
        util.unlinkZ(path_z);
        self.cache_fd = fd;
        return fd;
    }

    fn appendFallbackRowCache(self: *PleDiskState, dir_hint: []const u8, i8_bytes: []const u8, sc_bytes: []const u8) !struct { fd: util.Fd, i8_off: u64, sc_off: u64 } {
        const fd = try self.ensureCacheFd(dir_hint);
        const i8_off = self.cache_off;
        try util.writeAllFd(fd, i8_bytes);
        const sc_off = i8_off + i8_bytes.len;
        try util.writeAllFd(fd, sc_bytes);
        self.cache_off = sc_off + sc_bytes.len;
        return .{ .fd = fd, .i8_off = i8_off, .sc_off = sc_off };
    }

    fn takeOwnedFds(self: *PleDiskState) ![]util.Fd {
        const n = self.fd_map.count() + @intFromBool(self.cache_fd != null);
        if (n == 0) {
            self.fd_map.deinit();
            return &.{};
        }
        const out = try self.allocator.alloc(util.Fd, n);
        var idx: usize = 0;
        var it = self.fd_map.valueIterator();
        while (it.next()) |fd| {
            out[idx] = fd.*;
            idx += 1;
        }
        if (self.cache_fd) |cfd| {
            out[idx] = cfd;
            self.cache_fd = null;
        }
        self.fd_map.deinit();
        return out;
    }
};

fn quantizeF32RowsSliceToMtpW8Buffers(
    vals: []const f32,
    total_cols: usize,
    row_off: usize,
    row_cnt: usize,
    col_off: usize,
    col_cnt: usize,
    dst_u8: []u8,
    dst_sc: []f32,
) void {
    for (0..row_cnt) |r_i| {
        const row = vals[(row_off + r_i) * total_cols + col_off ..][0..col_cnt];
        var amax: f32 = 0.0;
        for (row) |v| amax = @max(amax, @abs(v));
        const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
        const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
        dst_sc[r_i] = sc;
        const dst_row = dst_u8[r_i * col_cnt ..][0..col_cnt];
        for (row, 0..) |v, c_i| {
            const qi: i32 = @intFromFloat(std.math.clamp(@round(v * inv), -127.0, 127.0));
            dst_row[c_i] = @intCast(qi + 128);
        }
    }
}

fn quantizeExactPleShard(
    dtype: fitq.ExactDType,
    data: []const u8,
    rows: usize,
    head_dim: usize,
    i8_dst: []u8,
    sc_u16_dst: []u16,
) bool {
    const bsz = dtype.byteSize();
    if (data.len < rows * head_dim * bsz) return false;
    switch (dtype) {
        .BF16, .F16, .F32 => {},
        else => return false,
    }
    var row_f32: [512]f32 = undefined;
    if (head_dim > row_f32.len) return false;
    const row_buf = row_f32[0..head_dim];
    for (0..rows) |r| {
        const off = r * head_dim * bsz;
        switch (dtype) {
            .BF16 => for (0..head_dim) |c| {
                row_buf[c] = fitq.bf16ToF32(std.mem.readInt(u16, data[off + c * 2 ..][0..2], .little));
            },
            .F16 => for (0..head_dim) |c| {
                row_buf[c] = fitq.f16ToF32(std.mem.readInt(u16, data[off + c * 2 ..][0..2], .little));
            },
            .F32 => for (0..head_dim) |c| {
                row_buf[c] = @bitCast(std.mem.readInt(u32, data[off + c * 4 ..][0..4], .little));
            },
            else => unreachable,
        }
        sc_u16_dst[r] = quantizeRowI8WithF16Scale(row_buf, i8_dst[r * head_dim ..][0..head_dim]);
    }
    return true;
}

fn pleWorkerCount(n_parts: usize) usize {
    const cpu_n = std.Thread.getCpuCount() catch 4;
    return @min(n_parts, @min(@max(cpu_n, 1), 16));
}

pub fn loadQwen4WeightsFromSource(
    comptime SourceT: type,
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    src: *const SourceT,
    mc_in: model_config.ModelConfig,
    cfg: types.Qwen4EngineConfig,
    tp_world: u32,
    tp_rank: u32,
    t_open0: i128,
    opts: CodecOptions,
) !weights.Qwen4Weights {
    return loadQwen4WeightsFromSourceWithSharedEmbed(
        SourceT,
        allocator,
        device,
        dev_idx,
        mem_kind,
        src,
        mc_in,
        cfg,
        tp_world,
        tp_rank,
        t_open0,
        opts,
        null,
    );
}

pub fn loadQwen4WeightsFromSourceWithSharedEmbed(
    comptime SourceT: type,
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    src: *const SourceT,
    mc_in: model_config.ModelConfig,
    cfg: types.Qwen4EngineConfig,
    tp_world: u32,
    tp_rank: u32,
    t_open0: i128,
    opts: CodecOptions,
    shared_embed: ?weights.SharedEmbedView,
) !weights.Qwen4Weights {
    const t_total0 = util.nowNs();
    var mc = mc_in;
    try weights.validateQwen4LoadInvariants(&mc);
    mc.moe_topk_override = cfg.moe_topk_override;
    mc.moe_token_alpha = cfg.moe_token_alpha;
    try mc.validateMoeTopkOverride();

    const offload_moe = cfg.moeOffloadEnabled();
    const num_layers: usize = @intCast(mc.num_hidden_layers);
    const stage = cfg.stage orelse pp_plan.StageSlice.fullModel(@intCast(num_layers));
    try stage.validate(@intCast(num_layers));
    const is_full_model = stage.isFullModel(@intCast(num_layers));
    if (offload_moe and !is_full_model) return error.Unsupported;
    const has_mtp_in_src = hasMtpRecords(SourceT, src);
    if (stage.has_head and cfg.speculator_mode == .mtp and cfg.mtp_model_path == null and !has_mtp_in_src) return error.MissingMtpWeights;
    const load_mtp = stage.has_head and ((is_full_model and cfg.speculator_mode == .auto) or cfg.speculator_mode == .mtp) and (cfg.mtp_model_path != null or has_mtp_in_src);
    const allow_moe_ep = (!offload_moe) and types.Qwen4ShardingPlan.resolveAllowMoeEp(&mc, tp_world);
    const allow_hc_shard = if (std.c.getenv("HIX2_QWEN4_HC_SHARD")) |raw|
        !std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")
    else if (cfg.hc_sharded_opt) |hs|
        hs
    else
        offload_moe;
    const sh = try types.Qwen4ShardingPlan.initWithOptions(&mc, tp_world, tp_rank, .{
        .allow_hc_shard = allow_hc_shard,
        .allow_moe_ep = allow_moe_ep,
    });
    if (tp_rank == 0 and tp_world > 1) {
        std.log.info(
            "qwen4 {s} tp sharding: world={d} moe_ep={} ep_experts={d}/{d} inter_local={d} hc_sharded={}",
            .{ opts.tag, tp_world, sh.moe_ep, sh.n_routed_experts_local, mc.n_routed_experts, sh.inter_local, sh.hc_sharded },
        );
    }

    const nm = try src.names();
    const offload_sizes = if (offload_moe)
        try measureOffloadLayoutSizes(SourceT, allocator, src, &mc, sh, opts, true)
    else
        null;
    defer if (offload_sizes) |os| {
        allocator.free(os.pb_per_layer);
        if (os.slabs_per_layer) |sl| freeSlabBytesPerLayer(allocator, sl);
    };

    var pager_cfg_plan = buildFitqMoeOffloadConfig(
        dev_idx,
        mem_kind,
        cfg,
        @max(@as(usize, 1), @as(usize, @intCast(mc.allocMoeTopk()))),
    );
    if (offload_sizes) |os| {
        pager_cfg_plan.expert_bytes_per_layer = os.slabs_per_layer;
    }
    const moe_planned_ram_bytes: u64 = if (offload_sizes) |os|
        try expert_pager.MoeExpertPager.computePlannedRamBytes(
            allocator,
            num_layers,
            @intCast(mc.n_routed_experts),
            os.pb_per_layer,
            pager_cfg_plan,
        )
    else
        0;

    var ple_total_bytes_est: u64 = 0;
    if (tp_rank == 0) {
        const rec_n = src.recordCount();
        for (0..rec_n) |ri| {
            const rec = src.recordMetaAt(ri);
            if (!recordBelongsToStage(&nm, rec.name, stage)) continue;
            if (std.mem.indexOf(u8, rec.name, ".ple.ple_embedding.ngram_embedding.shard_") != null) {
                if (rec.direct_u8) |du| {
                    ple_total_bytes_est += du.u8_bytes.len + du.scale_bytes.len;
                } else if (rec.rank == 2) {
                    ple_total_bytes_est += @as(u64, rec.shape[0]) * (@as(u64, rec.shape[1]) + 2);
                }
            }
        }
    }
    const ple_reserved_ram_bytes: u64 =
        moe_planned_ram_bytes +
        @as(u64, cfg.kv_offload_ram_mb) * 1024 * 1024 +
        (if (offload_moe and cfg.moe_offload_disk_path != null) @as(u64, 4) * 1024 * 1024 * 1024 else 0);
    const ple_mode_est = ngram.resolvePleStorageModeEx(cfg.ple_storage, ple_total_bytes_est, ple_reserved_ram_bytes);

    const need_embed = stage.has_embed or load_mtp;
    const emb_fitq_bytes: u64 = if (need_embed and cfg.host_embed)
        @as(u64, mc.vocab_size) * @as(u64, mc.hidden_size) + @as(u64, mc.vocab_size) * 4
    else
        0;
    const vram_bytes = (try estimateArenaBytesStage(SourceT, src, &mc, sh, tp_world, offload_moe, load_mtp, opts, stage)) -| emb_fitq_bytes;
    var weights_arena = try arena_mod.VramArena.init(device, dev_idx, vram_bytes, mem_kind);
    errdefer weights_arena.deinit(device);

    var q_copy: ?hal.QueueHandle = null;
    var ep_opt: ?expert_pager.MoeExpertPager = null;
    errdefer {
        if (ep_opt) |*ep| ep.deinit();
        if (q_copy) |qc| device.destroyQueue(qc);
    }
    if (offload_sizes) |os| {
        const qc = try device.createQueue(dev_idx, .normal);
        q_copy = qc;
        ep_opt = try expert_pager.MoeExpertPager.initStaged(
            allocator,
            device,
            qc,
            num_layers,
            @intCast(mc.n_routed_experts),
            os.pb_per_layer,
            pager_cfg_plan,
        );
    }

    const layer_layouts: []expert_pager.FitqExpertLayout = if (offload_moe)
        try allocator.alloc(expert_pager.FitqExpertLayout, @intCast(mc.n_routed_experts))
    else
        &.{};
    defer if (layer_layouts.len > 0) allocator.free(layer_layouts);

    const layers = try allocator.alloc(types.LayerWeights, num_layers);
    errdefer allocator.free(layers);

    const Ctx = struct {
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        sh: types.Qwen4ShardingPlan,
        mc: model_config.ModelConfig,
        src: *const SourceT,
        nm: ModelNames,
        opts: CodecOptions,
        arena: *arena_mod.VramArena,
        sign_cache: fitq_loader_common.SignCache,
        mtp_src_opt: ?*st_dir.MtpTensorSource = null,
        upload_ns: u64 = 0,
        host_embed: bool = false,
        host_embed_buf: ?hal.GpuBuf = null,

        fn uploadSlice(self: *@This(), bytes: []const u8, alignment: usize) !arena_mod.VramSlice {
            const t0 = util.nowNs();
            const sl = try self.arena.allocUpload(self.device, bytes, alignment);
            self.upload_ns += @intCast(@max(@as(i128, 0), util.nowNs() - t0));
            return sl;
        }

        fn requireFirstRecord(self: *const @This(), candidates: []const []const u8) ![]const u8 {
            for (candidates) |cand| {
                if (self.src.hasRecord(cand)) return cand;
            }
            return error.MissingFitqRecord;
        }

        fn layerName(self: *const @This(), buf: []u8, layer_idx: usize, suffix: []const u8) ![]const u8 {
            return std.fmt.bufPrint(buf, "{s}{d}.{s}", .{ self.nm.layers, layer_idx, suffix });
        }

        fn decodeToF16Alloc(self: *const @This(), name: []const u8) ![]u16 {
            const vals = try self.src.decodeToF32AllocFast(self.allocator, name);
            defer self.allocator.free(vals);
            const out = try self.allocator.alloc(u16, vals.len);
            for (vals, 0..) |v, i| out[i] = @bitCast(@as(f16, @floatCast(v)));
            return out;
        }

        fn decodeVectorToF16Slice(self: *@This(), name: []const u8, elem_off: usize, elem_count: usize) !arena_mod.VramSlice {
            const f16_vals = try self.decodeToF16Alloc(name);
            defer self.allocator.free(f16_vals);
            if (elem_off + elem_count > f16_vals.len) return error.ShapeMismatch;
            return try self.uploadSlice(std.mem.sliceAsBytes(f16_vals[elem_off..][0..elem_count]), 128);
        }

        fn uploadExactOrConvertedF16(self: *@This(), name: []const u8) !arena_mod.VramSlice {
            const meta = try self.src.lookupMeta(name);
            if (meta.kind != .exact and meta.kind != .@"packed" and meta.kind != .plain8) {
                return error.UnsupportedFitqTensorKind;
            }
            const f16_vals = try self.decodeToF16Alloc(name);
            defer self.allocator.free(f16_vals);
            return try self.uploadSlice(std.mem.sliceAsBytes(f16_vals), 128);
        }

        fn uploadExactF32Range(self: *@This(), name: []const u8, elem_off: usize, elem_count: usize) !arena_mod.VramSlice {
            const vals = try self.src.decodeToF32Alloc(self.allocator, name);
            defer self.allocator.free(vals);
            if (elem_off + elem_count > vals.len) return error.ShapeMismatch;
            return try self.uploadSlice(std.mem.sliceAsBytes(vals[elem_off..][0..elem_count]), 128);
        }

        fn uploadSignIn(self: *@This(), sign_name: ?[]const u8, k_lo: u32, k_slice: u32, rot_in: u32) !u64 {
            return self.sign_cache.uploadSignIn(SourceT, self.allocator, self.device, self.arena, self.src, sign_name, k_lo, k_slice, rot_in, &self.upload_ns);
        }

        fn copySignInInto(self: *const @This(), plan: *const ResolvedMatrixPlan, sign_in_dst: []u8) !void {
            if (plan.rot_in <= 1 or sign_in_dst.len == 0) return;
            const sname = plan.sign_in_name orelse return error.MissingFitqSignIn;
            const smeta = try self.src.lookupMeta(sname);
            if (smeta.kind != .signs) return error.InvalidFitqSignIn;
            const sliced = try sliceSignBitsBytes(self.allocator, smeta.signs_bits_bytes, &.{.{ .row_start = plan.k_lo, .row_count = plan.k_out }});
            defer self.allocator.free(sliced);
            const bytes = std.mem.sliceAsBytes(sliced);
            if (bytes.len != sign_in_dst.len) return error.InvalidFitqSigns;
            @memcpy(sign_in_dst, bytes);
        }

        fn uploadHcProjectionWithI8(
            self: *@This(),
            kind: enum { down, up },
            name: []const u8,
            want_i8: bool,
        ) !struct { f16_slice: arena_mod.VramSlice, i8_slice: arena_mod.VramSlice, sc_slice: arena_mod.VramSlice } {
            const HC: usize = @intCast(self.mc.hc_count);
            const H_dim: usize = @intCast(self.mc.hidden_size);
            const R_hc: usize = @intCast(self.mc.hc_lowrank);
            const HCH: usize = HC * H_dim;
            const full_f16 = try self.decodeToF16Alloc(name);
            defer self.allocator.free(full_f16);
            const raw = std.mem.sliceAsBytes(full_f16);

            var owned: ?[]u8 = null;
            defer if (owned) |b| self.allocator.free(b);
            var f16_bytes: []const u8 = undefined;
            var n_rows: usize = undefined;
            var k_cols: usize = undefined;
            switch (kind) {
                .down => {
                    const R_loc: usize = if (self.sh.hc_sharded) @intCast(self.sh.hc_r_local) else R_hc;
                    const row_bytes: usize = HCH * 2;
                    const byte_off: usize = if (self.sh.hc_sharded) @as(usize, self.sh.hc_r_off) * row_bytes else 0;
                    const byte_len: usize = R_loc * row_bytes;
                    if (byte_off + byte_len > raw.len) return error.ShapeMismatch;
                    f16_bytes = raw[byte_off..][0..byte_len];
                    n_rows = R_loc;
                    k_cols = HCH;
                },
                .up => {
                    if (raw.len != HC * H_dim * R_hc * 2) return error.ShapeMismatch;
                    if (!self.sh.hc_sharded) {
                        f16_bytes = raw;
                        n_rows = HC * H_dim;
                        k_cols = R_hc;
                    } else {
                        const H_loc: usize = @intCast(self.sh.hc_h_local);
                        const chunk_bytes: usize = H_loc * R_hc * 2;
                        const src_chan_bytes: usize = H_dim * R_hc * 2;
                        const off_bytes: usize = @as(usize, self.sh.hc_h_off) * R_hc * 2;
                        const dst = try self.allocator.alloc(u8, HC * chunk_bytes);
                        owned = dst;
                        for (0..HC) |c| {
                            @memcpy(dst[c * chunk_bytes ..][0..chunk_bytes], raw[c * src_chan_bytes + off_bytes ..][0..chunk_bytes]);
                        }
                        f16_bytes = dst;
                        n_rows = HC * H_loc;
                        k_cols = R_hc;
                    }
                },
            }
            const empty = arena_mod.VramSlice{ .va = 0, .offset = 0, .size = 0 };
            const f16_sl = try self.uploadSlice(f16_bytes, 128);
            if (!want_i8) return .{ .f16_slice = f16_sl, .i8_slice = empty, .sc_slice = empty };

            const i8_buf = try self.allocator.alloc(u8, n_rows * k_cols);
            defer self.allocator.free(i8_buf);
            const sc_buf = try self.allocator.alloc(f32, n_rows);
            defer self.allocator.free(sc_buf);
            const f16_u16 = @as([*]const u16, @ptrCast(@alignCast(f16_bytes.ptr)))[0 .. f16_bytes.len / 2];
            for (0..n_rows) |r| {
                var amax: f32 = 0.0;
                const row = f16_u16[r * k_cols ..][0..k_cols];
                for (row) |h| amax = @max(amax, @abs(fitq.f16ToF32(h)));
                const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                sc_buf[r] = sc;
                for (row, 0..) |h, col| {
                    const q_i = @as(i32, @intFromFloat(@round(fitq.f16ToF32(h) * inv)));
                    const clamped: i8 = @intCast(std.math.clamp(q_i, -127, 127));
                    i8_buf[r * k_cols + col] = @bitCast(clamped);
                }
            }
            return .{
                .f16_slice = f16_sl,
                .i8_slice = try self.uploadSlice(i8_buf, 128),
                .sc_slice = try self.uploadSlice(std.mem.sliceAsBytes(sc_buf), 128),
            };
        }

        fn uploadGdnConv1dShard(self: *@This(), name: []const u8, kernel_size: u32) !arena_mod.VramSlice {
            const f16_vals = try self.decodeToF16Alloc(name);
            defer self.allocator.free(f16_vals);
            const bytes = std.mem.sliceAsBytes(f16_vals);
            if (self.sh.tp_world == 1) return try self.uploadSlice(bytes, 128);
            const row_bytes: usize = @as(usize, kernel_size) * 2;
            const dst = try self.allocator.alloc(u8, @as(usize, self.sh.c_gdn_local) * row_bytes);
            defer self.allocator.free(dst);
            const q_off = @as(usize, self.sh.gdn_q_row_off) * row_bytes;
            const k_off = @as(usize, self.sh.gdn_k_row_off) * row_bytes;
            const v_off = @as(usize, self.sh.gdn_v_row_off) * row_bytes;
            const q_len = @as(usize, self.sh.k_dim_local) * row_bytes;
            const v_len = @as(usize, self.sh.v_dim_local) * row_bytes;
            if (q_off + q_len > bytes.len or k_off + q_len > bytes.len or v_off + v_len > bytes.len) {
                return error.ShapeMismatch;
            }
            @memcpy(dst[0..q_len], bytes[q_off..][0..q_len]);
            @memcpy(dst[q_len..][0..q_len], bytes[k_off..][0..q_len]);
            @memcpy(dst[2 * q_len ..][0..v_len], bytes[v_off..][0..v_len]);
            return try self.uploadSlice(dst, 128);
        }

        fn buildSingleMatrixDesc(self: *@This(), meta: RecordMeta, shard: QuantBlobShard) !abi.Hix2FitqDesc {
            return fitq_loader_common.buildSingleMatrixDesc(SourceT, self.allocator, self.device, self.arena, self.src, &self.sign_cache, self.opts, meta, shard, &self.upload_ns);
        }

        fn uploadMatrix(
            self: *@This(),
            name: []const u8,
            exp_rows: u32,
            exp_cols: u32,
            exact_rows: bool,
            shard: QuantBlobShard,
        ) !types.V5WeightHandle {
            const meta = try self.src.lookupMeta(name);
            if (meta.rank != 2 or meta.shape[1] != exp_cols) return error.InvalidFitqShape;
            if (exact_rows) {
                if (meta.shape[0] != exp_rows) return error.InvalidFitqShape;
            } else if (meta.shape[0] < exp_rows) {
                return error.InvalidFitqShape;
            }
            const df = try self.buildSingleMatrixDesc(meta, shard);
            const desc_sl = try self.uploadSlice(std.mem.asBytes(&df), 64);
            return .{
                .version = .fitq,
                .blob = .{ .va = df.qdata_va, .offset = 0, .size = 0 },
                .descs = desc_sl,
                .desc0 = v5MirrorFromFitqDesc(df),
                .fitq_desc0 = df,
                .fitq_code_mask = @as(u32, 1) << @intCast(df.code),
                .fitq_has_out_rot = (df.rot_out > 1),
                .fitq_max_rot_in = df.rot_in,
                .fitq_uniform_rot_out = true,
                .num_slices = 1,
                .needs_pair_quant = false,
            };
        }

        fn expertName(self: *const @This(), buf: []u8, layer_idx: usize, eid: usize, is_w13: bool) ![]const u8 {
            const leaf = if (is_w13) "gate_up" else "down";
            return std.fmt.bufPrint(buf, "{s}{d}.{s}.{d}.{s}", .{ self.nm.layers, layer_idx, self.nm.experts, eid, leaf });
        }

        fn initOffloadedExpertsHandle(
            self: *@This(),
            layer_idx: usize,
            is_w13: bool,
            shard: QuantBlobShard,
            layouts: []expert_pager.FitqExpertLayout,
        ) !types.V5WeightHandle {
            const exp_count: usize = @intCast(self.mc.n_routed_experts);
            if (layouts.len != exp_count) return error.InvalidShape;
            const host_descs = try self.allocator.alloc(abi.Hix2FitqDesc, exp_count);
            defer self.allocator.free(host_descs);
            const exp_r: u64 = if (is_w13) 2 * @as(u64, self.mc.intermediate_size) else @as(u64, self.mc.hidden_size);
            const exp_c: u64 = if (is_w13) @as(u64, self.mc.hidden_size) else @as(u64, self.mc.intermediate_size);

            var code_mask: u32 = 0;
            var has_out_rot = false;
            var max_rot_in: u32 = 0;
            var uniform_rot_out = true;
            var shared_w13_sign_in_va: u64 = 0;
            var shared_w13_sign_in_name: ?[]const u8 = null;
            var shared_w13_sign_in_bytes: []const u8 = &.{};
            var shared_w13_k_lo: u32 = 0;
            var shared_w13_k_out: u32 = 0;
            const os_bytes_per_exp: usize = (((@as(usize, @intCast(exp_r)) + 31) / 32) * 4);
            const os_stride: usize = std.mem.alignForward(usize, os_bytes_per_exp, 64);
            const w2_os_host: ?[]u8 = if (!is_w13) try self.allocator.alloc(u8, exp_count * os_stride) else null;
            defer if (w2_os_host) |ob| self.allocator.free(ob);
            if (w2_os_host) |ob| @memset(ob, 0);
            var nbuf: [256]u8 = undefined;
            for (0..exp_count) |i| {
                const ename = try self.expertName(&nbuf, layer_idx, i, is_w13);
                const meta = try self.src.lookupMeta(ename);
                if (meta.rank != 2 or meta.shape[0] != exp_r or meta.shape[1] != exp_c) return error.InvalidFitqShape;
                const plan = try ResolvedMatrixPlan.resolve(meta, shard, self.opts);

                if (is_w13 and i > 0 and plan.rot_in != host_descs[0].rot_in) {
                    return error.UnsupportedFitqRotationBlock;
                }
                const sign_in_va: u64 = if (is_w13) blk_si: {
                    if (plan.rot_in <= 1) break :blk_si 0;
                    const sname = plan.sign_in_name orelse return error.MissingFitqSignIn;
                    const smeta = try self.src.lookupMeta(sname);
                    if (smeta.kind != .signs) return error.InvalidFitqSignIn;
                    if (shared_w13_sign_in_va == 0) {
                        shared_w13_sign_in_va = try self.uploadSignIn(sname, plan.k_lo, plan.k_out, plan.rot_in);
                        shared_w13_sign_in_name = smeta.name;
                        shared_w13_sign_in_bytes = smeta.signs_bits_bytes;
                        shared_w13_k_lo = plan.k_lo;
                        shared_w13_k_out = plan.k_out;
                    } else {
                        const same_slice = (plan.k_lo == shared_w13_k_lo and plan.k_out == shared_w13_k_out);
                        const same_bits = same_slice and (std.mem.eql(u8, smeta.name, shared_w13_sign_in_name.?) or
                            std.mem.eql(u8, smeta.signs_bits_bytes, shared_w13_sign_in_bytes));
                        if (!same_bits) {
                            if (!@import("builtin").is_test) {
                                std.log.err("{s} offloaded layer {d} w13 expert {d} has mismatched sign_in metadata", .{
                                    self.opts.tag, layer_idx, i,
                                });
                            }
                            return error.UnsupportedFitqRotationBlock;
                        }
                    }
                    break :blk_si shared_w13_sign_in_va;
                } else 0;
                if (plan.rot_out > 1) {
                    has_out_rot = true;
                    if (!is_w13) {
                        const ob = w2_os_host.?;
                        try plan.copyOutSignsBytes(self.allocator, ob[i * os_stride ..][0..os_bytes_per_exp]);
                    }
                }
                host_descs[i] = .{
                    .qdata_va = 0,
                    .eff_scale_va = 0,
                    .sign_in_va = sign_in_va,
                    .out_signs_va = 0,
                    .r_total = plan.r_out,
                    .k_cols = plan.k_out,
                    .code = plan.code_id,
                    .rot_in = plan.rot_in,
                    .rot_out = plan.rot_out,
                    .flags = plan.flags,
                    .pad = .{ plan.unit_bits, 0 },
                };
                if (plan.rot_in > max_rot_in) max_rot_in = plan.rot_in;
                if (i > 0 and plan.rot_out != host_descs[0].rot_out) uniform_rot_out = false;
                code_mask |= @as(u32, 1) << @intCast(plan.code_id);
                if (is_w13) {
                    layouts[i].w13 = plan.toPagerLayout(sign_in_va, 0, true);
                } else {
                    layouts[i].w2 = plan.toPagerLayout(0, 0, false);
                }
            }
            if (!is_w13 and has_out_rot) {
                const w2_os_sl = try self.uploadSlice(w2_os_host.?, 64);
                for (0..exp_count) |i| {
                    if (host_descs[i].rot_out > 1) {
                        const os_va = w2_os_sl.va + @as(u64, i) * os_stride;
                        host_descs[i].out_signs_va = os_va;
                        layouts[i].w2.fixed_out_signs_va = os_va;
                        layouts[i].w2.out_signs_len = 0;
                    }
                }
            }
            const descs_sl = try self.uploadSlice(std.mem.sliceAsBytes(host_descs), 64);
            const d0 = host_descs[0];
            return .{
                .version = .fitq,
                .blob = .{ .va = 0, .offset = 0, .size = 0 },
                .descs = descs_sl,
                .desc0 = v5MirrorFromFitqDesc(d0),
                .fitq_desc0 = d0,
                .fitq_code_mask = code_mask,
                .fitq_has_out_rot = has_out_rot,
                .fitq_out_signs_resident = (!is_w13 and has_out_rot),
                .fitq_max_rot_in = max_rot_in,
                .fitq_uniform_rot_out = uniform_rot_out,
                .num_slices = @intCast(exp_count),
                .needs_pair_quant = false,
            };
        }

        fn uploadExperts(self: *@This(), layer_idx: usize, is_w13: bool, shard: QuantBlobShard) !types.V5WeightHandle {
            const total_exp: u32 = self.mc.n_routed_experts;
            var ep_world: u32 = 1;
            var ep_rank: u32 = 0;
            var exp_count: u32 = total_exp;
            if (shard == .expert_shard) {
                const es = shard.expert_shard;
                if (es.ep_world > 1) {
                    if ((total_exp % es.ep_world) != 0) return error.InvalidShape;
                    ep_world = es.ep_world;
                    ep_rank = es.ep_rank;
                    exp_count = total_exp / es.ep_world;
                }
            }
            const host_descs = try self.allocator.alloc(abi.Hix2FitqDesc, exp_count);
            defer self.allocator.free(host_descs);
            const exp_r: u64 = if (is_w13) 2 * @as(u64, self.mc.intermediate_size) else @as(u64, self.mc.hidden_size);
            const exp_c: u64 = if (is_w13) @as(u64, self.mc.hidden_size) else @as(u64, self.mc.intermediate_size);

            var code_mask: u32 = 0;
            var has_out_rot = false;
            var max_rot_in: u32 = 0;
            var uniform_rot_out = true;
            var nbuf: [256]u8 = undefined;
            for (0..exp_count) |i| {
                const eid: u32 = @as(u32, @intCast(i)) * ep_world + ep_rank;
                const ename = try self.expertName(&nbuf, layer_idx, eid, is_w13);
                const meta = try self.src.lookupMeta(ename);
                if (meta.rank != 2 or meta.shape[0] != exp_r or meta.shape[1] != exp_c) return error.InvalidFitqShape;
                const df = try self.buildSingleMatrixDesc(meta, shard);
                if (is_w13 and i > 0 and (df.rot_in != host_descs[0].rot_in or df.sign_in_va != host_descs[0].sign_in_va)) {
                    std.log.err("{s} layer {d} w13 expert {d} has mismatched rot_in/sign_in ({d}/{x} vs {d}/{x})", .{
                        self.opts.tag, layer_idx, eid, df.rot_in, df.sign_in_va, host_descs[0].rot_in, host_descs[0].sign_in_va,
                    });
                    return error.UnsupportedFitqRotationBlock;
                }
                if (df.rot_in > max_rot_in) max_rot_in = df.rot_in;
                if (i > 0 and df.rot_out != host_descs[0].rot_out) uniform_rot_out = false;
                if (df.rot_out > 1) has_out_rot = true;
                host_descs[i] = df;
                code_mask |= @as(u32, 1) << @intCast(df.code);
            }
            const descs_sl = try self.uploadSlice(std.mem.sliceAsBytes(host_descs), 64);
            const d0 = host_descs[0];
            return .{
                .version = .fitq,
                .blob = .{ .va = d0.qdata_va, .offset = 0, .size = 0 },
                .descs = descs_sl,
                .desc0 = v5MirrorFromFitqDesc(d0),
                .fitq_desc0 = d0,
                .fitq_code_mask = code_mask,
                .fitq_has_out_rot = has_out_rot,
                .fitq_out_signs_resident = !is_w13 and has_out_rot,
                .fitq_max_rot_in = max_rot_in,
                .fitq_uniform_rot_out = uniform_rot_out,
                .num_slices = exp_count,
                .needs_pair_quant = false,
            };
        }

        const EmbedSlices = struct { i8_sl: arena_mod.VramSlice, sc_sl: arena_mod.VramSlice };

        fn uploadEmbedBytes(self: *@This(), i8_bytes: []const u8, sc_bytes: []const u8) !EmbedSlices {
            if (!self.host_embed) {
                return .{
                    .i8_sl = try self.uploadSlice(i8_bytes, 128),
                    .sc_sl = try self.uploadSlice(sc_bytes, 128),
                };
            }
            const i8_aligned = std.mem.alignForward(usize, @max(i8_bytes.len, 64), 128);
            const total_host = std.mem.alignForward(usize, i8_aligned + @max(sc_bytes.len, 64), 4096);
            const hbuf = try self.device.allocMem(self.dev_idx, total_host, .host_pinned);
            errdefer self.device.freeMem(hbuf);
            try self.device.copyH2D(hbuf, 0, i8_bytes);
            try self.device.copyH2D(hbuf, i8_aligned, sc_bytes);
            self.host_embed_buf = hbuf;
            return .{
                .i8_sl = .{ .va = hbuf.va, .offset = 0, .size = i8_bytes.len },
                .sc_sl = .{ .va = hbuf.va + i8_aligned, .offset = i8_aligned, .size = sc_bytes.len },
            };
        }

        fn uploadEmbed(self: *@This(), name: []const u8) !EmbedSlices {
            const meta = try self.src.lookupMeta(name);
            if (meta.rank != 2) return error.InvalidFitqShape;
            const rows: usize = meta.shape[0];
            const d: usize = meta.shape[1];
            if (rows < self.mc.vocab_size or d != self.mc.hidden_size) return error.InvalidFitqShape;
            if (meta.direct_u8) |du| {
                const i8_buf = try self.allocator.alloc(u8, rows * d);
                defer self.allocator.free(i8_buf);
                if (!du.scale_is_f32) {
                    for (du.u8_bytes[0 .. rows * d], 0..) |b, idx| i8_buf[idx] = b ^ 0x80;
                    return try self.uploadEmbedBytes(i8_buf, du.scale_bytes);
                }
                const sc_buf = try self.allocator.alloc(u16, rows);
                defer self.allocator.free(sc_buf);
                fillU8AndF16ScaleFromDirect(du, rows, d, i8_buf, sc_buf);
                return try self.uploadEmbedBytes(i8_buf, std.mem.sliceAsBytes(sc_buf));
            }
            const f32_all = try self.src.decodeToF32Alloc(self.allocator, name);
            defer self.allocator.free(f32_all);
            const i8_buf = try self.allocator.alloc(u8, rows * d);
            defer self.allocator.free(i8_buf);
            const sc_buf = try self.allocator.alloc(u16, rows);
            defer self.allocator.free(sc_buf);
            for (0..rows) |r| {
                sc_buf[r] = quantizeRowI8WithF16Scale(f32_all[r * d ..][0..d], i8_buf[r * d ..][0..d]);
            }
            return try self.uploadEmbedBytes(i8_buf, std.mem.sliceAsBytes(sc_buf));
        }

        fn quantizeF16RowsSliceToMtpW8Buffers(
            vals: []const u16,
            total_cols: usize,
            row_off: usize,
            row_cnt: usize,
            col_off: usize,
            col_cnt: usize,
            q_u8: []u8,
            scales: []f32,
        ) void {
            for (0..row_cnt) |r_i| {
                const src_row = vals[(row_off + r_i) * total_cols + col_off ..][0..col_cnt];
                var amax: f32 = 0.0;
                for (src_row) |hb| {
                    const av = @abs(@as(f32, @floatCast(@as(f16, @bitCast(hb)))));
                    if (av > amax) amax = av;
                }
                const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                scales[r_i] = sc;
                const dst_row = q_u8[r_i * col_cnt ..][0..col_cnt];
                for (src_row, 0..) |hb, c_i| {
                    const v: f32 = @floatCast(@as(f16, @bitCast(hb)));
                    const qi: i32 = @intFromFloat(std.math.clamp(@round(v * inv), -127.0, 127.0));
                    dst_row[c_i] = @intCast(qi + 128);
                }
            }
        }

        fn uploadMtpF16(self: *@This(), candidates: []const []const u8, expected_elems: usize) !arena_mod.VramSlice {
            if (self.mtp_src_opt) |ms| {
                const f16_vals = try ms.loadTensorAsF16U16(self.allocator, candidates[0]);
                defer self.allocator.free(f16_vals);
                if (f16_vals.len != expected_elems) return error.ShapeMismatch;
                return try self.uploadSlice(std.mem.sliceAsBytes(f16_vals), 128);
            }
            const name = try self.requireFirstRecord(candidates);
            const f16_vals = try self.decodeToF16Alloc(name);
            defer self.allocator.free(f16_vals);
            if (f16_vals.len != expected_elems) return error.ShapeMismatch;
            return try self.uploadSlice(std.mem.sliceAsBytes(f16_vals), 128);
        }

        fn uploadMtpW8Sliced(
            self: *@This(),
            candidates: []const []const u8,
            total_rows: usize,
            total_cols: usize,
            row_off: usize,
            row_cnt: usize,
            col_off: usize,
            col_cnt: usize,
        ) !types.MtpW8Weight {
            if (row_off + row_cnt > total_rows or col_off + col_cnt > total_cols) return error.ShapeMismatch;
            const q_u8 = try self.allocator.alloc(u8, row_cnt * col_cnt);
            defer self.allocator.free(q_u8);
            const scales = try self.allocator.alloc(f32, row_cnt);
            defer self.allocator.free(scales);
            if (self.mtp_src_opt) |ms| {
                const f16_vals = try ms.loadTensorAsF16U16(self.allocator, candidates[0]);
                defer self.allocator.free(f16_vals);
                if (f16_vals.len != total_rows * total_cols) return error.ShapeMismatch;
                quantizeF16RowsSliceToMtpW8Buffers(f16_vals, total_cols, row_off, row_cnt, col_off, col_cnt, q_u8, scales);
            } else {
                const name = try self.requireFirstRecord(candidates);
                const f32_vals = try self.src.decodeToF32AllocFast(self.allocator, name);
                defer self.allocator.free(f32_vals);
                if (f32_vals.len != total_rows * total_cols) return error.ShapeMismatch;
                quantizeF32RowsSliceToMtpW8Buffers(f32_vals, total_cols, row_off, row_cnt, col_off, col_cnt, q_u8, scales);
            }
            return .{
                .q_u8 = try self.uploadSlice(q_u8, 256),
                .row_scale = try self.uploadSlice(std.mem.sliceAsBytes(scales), 256),
                .rows = @intCast(row_cnt),
                .cols = @intCast(col_cnt),
            };
        }

        fn mtpExpertWorkerCount(n_exp: usize, tp_w: u32) usize {
            const cpu_n = std.Thread.getCpuCount() catch 1;
            const per_rank = @max(@as(usize, 1), cpu_n / @max(@as(usize, 1), tp_w));
            return @min(n_exp, @min(@as(usize, 8), per_rank));
        }

        fn uploadMtpExpertsW13W8(
            self: *@This(),
            n_exp: usize,
            inter: usize,
            H_dim: usize,
            part_off: usize,
            inter_local: usize,
        ) !types.MtpW8Weight {
            const q_u8 = try self.allocator.alloc(u8, n_exp * 2 * inter_local * H_dim);
            defer self.allocator.free(q_u8);
            const scales = try self.allocator.alloc(f32, n_exp * 2 * inter_local);
            defer self.allocator.free(scales);

            var ebuf: [128]u8 = undefined;
            const e0_a = try std.fmt.bufPrint(&ebuf, "mtp.layers.0.mlp.experts.0.gate_up", .{});
            var ebuf2: [128]u8 = undefined;
            const e0_b = try std.fmt.bufPrint(&ebuf2, "mtp.layers.0.mlp.experts.0.gate_up.weight", .{});
            if (self.mtp_src_opt) |ms| {
                const f16_vals = try ms.loadTensorAsF16U16(self.allocator, "mtp.layers.0.mlp.experts.gate_up_proj");
                defer self.allocator.free(f16_vals);
                if (f16_vals.len != n_exp * 2 * inter * H_dim) return error.ShapeMismatch;
                for (0..n_exp) |e| {
                    const src_e = f16_vals[e * 2 * inter * H_dim ..][0 .. 2 * inter * H_dim];
                    const dst_row0 = e * 2 * inter_local;
                    quantizeF16RowsSliceToMtpW8Buffers(src_e, H_dim, part_off, inter_local, 0, H_dim, q_u8[dst_row0 * H_dim ..][0 .. inter_local * H_dim], scales[dst_row0..][0..inter_local]);
                    quantizeF16RowsSliceToMtpW8Buffers(src_e, H_dim, inter + part_off, inter_local, 0, H_dim, q_u8[(dst_row0 + inter_local) * H_dim ..][0 .. inter_local * H_dim], scales[dst_row0 + inter_local ..][0..inter_local]);
                }
            } else if (self.src.hasRecord(e0_a) or self.src.hasRecord(e0_b)) {
                const use_weight_suffix = self.src.hasRecord(e0_b);
                const Worker = struct {
                    src: *const SourceT,
                    use_weight_suffix: bool,
                    n_exp: usize,
                    inter: usize,
                    H_dim: usize,
                    part_off: usize,
                    inter_local: usize,
                    q_u8: []u8,
                    scales: []f32,
                    next_e: std.atomic.Value(usize),
                    failed: std.atomic.Value(bool),
                    err_slot: ?anyerror = null,

                    fn run(w: *@This()) void {
                        const talloc = std.heap.page_allocator;
                        var nb: [128]u8 = undefined;
                        while (!w.failed.load(.acquire)) {
                            const e = w.next_e.fetchAdd(1, .monotonic);
                            if (e >= w.n_exp) break;
                            const ename = if (w.use_weight_suffix)
                                std.fmt.bufPrint(&nb, "mtp.layers.0.mlp.experts.{d}.gate_up.weight", .{e}) catch |err| {
                                    w.fail(err);
                                    return;
                                }
                            else
                                std.fmt.bufPrint(&nb, "mtp.layers.0.mlp.experts.{d}.gate_up", .{e}) catch |err| {
                                    w.fail(err);
                                    return;
                                };
                            const f32_vals = w.src.decodeToF32AllocFast(talloc, ename) catch |err| {
                                w.fail(err);
                                return;
                            };
                            defer talloc.free(f32_vals);
                            if (f32_vals.len != 2 * w.inter * w.H_dim) {
                                w.fail(error.ShapeMismatch);
                                return;
                            }
                            const dst_row0 = e * 2 * w.inter_local;
                            quantizeF32RowsSliceToMtpW8Buffers(f32_vals, w.H_dim, w.part_off, w.inter_local, 0, w.H_dim, w.q_u8[dst_row0 * w.H_dim ..][0 .. w.inter_local * w.H_dim], w.scales[dst_row0..][0..w.inter_local]);
                            quantizeF32RowsSliceToMtpW8Buffers(f32_vals, w.H_dim, w.inter + w.part_off, w.inter_local, 0, w.H_dim, w.q_u8[(dst_row0 + w.inter_local) * w.H_dim ..][0 .. w.inter_local * w.H_dim], w.scales[dst_row0 + w.inter_local ..][0..w.inter_local]);
                        }
                    }
                    fn fail(w: *@This(), err: anyerror) void {
                        if (!w.failed.swap(true, .acq_rel)) w.err_slot = err;
                    }
                };
                var wctx = Worker{
                    .src = self.src,
                    .use_weight_suffix = use_weight_suffix,
                    .n_exp = n_exp,
                    .inter = inter,
                    .H_dim = H_dim,
                    .part_off = part_off,
                    .inter_local = inter_local,
                    .q_u8 = q_u8,
                    .scales = scales,
                    .next_e = std.atomic.Value(usize).init(0),
                    .failed = std.atomic.Value(bool).init(false),
                };
                const nw = mtpExpertWorkerCount(n_exp, self.sh.tp_world);
                if (nw <= 1) {
                    wctx.run();
                } else {
                    var threads: [8]std.Thread = undefined;
                    var spawned: usize = 0;
                    for (0..nw - 1) |ti| {
                        threads[ti] = std.Thread.spawn(.{}, Worker.run, .{&wctx}) catch break;
                        spawned += 1;
                    }
                    wctx.run();
                    for (threads[0..spawned]) |th| th.join();
                }
                if (wctx.err_slot) |err| return err;
            } else {
                const ename = try self.requireFirstRecord(&.{ "mtp.layers.0.mlp.experts.gate_up_proj", "mtp.L0.moe.w13" });
                const f32_vals = try self.src.decodeToF32AllocFast(self.allocator, ename);
                defer self.allocator.free(f32_vals);
                if (f32_vals.len != n_exp * 2 * inter * H_dim) return error.ShapeMismatch;
                for (0..n_exp) |e| {
                    const src_e = f32_vals[e * 2 * inter * H_dim ..][0 .. 2 * inter * H_dim];
                    const dst_row0 = e * 2 * inter_local;
                    quantizeF32RowsSliceToMtpW8Buffers(src_e, H_dim, part_off, inter_local, 0, H_dim, q_u8[dst_row0 * H_dim ..][0 .. inter_local * H_dim], scales[dst_row0..][0..inter_local]);
                    quantizeF32RowsSliceToMtpW8Buffers(src_e, H_dim, inter + part_off, inter_local, 0, H_dim, q_u8[(dst_row0 + inter_local) * H_dim ..][0 .. inter_local * H_dim], scales[dst_row0 + inter_local ..][0..inter_local]);
                }
            }
            return .{
                .q_u8 = try self.uploadSlice(q_u8, 256),
                .row_scale = try self.uploadSlice(std.mem.sliceAsBytes(scales), 256),
                .rows = @intCast(n_exp * 2 * inter_local),
                .cols = @intCast(H_dim),
            };
        }

        fn uploadMtpExpertsW2W8(
            self: *@This(),
            n_exp: usize,
            H_dim: usize,
            inter: usize,
            k_lo: usize,
            inter_local: usize,
        ) !types.MtpW8Weight {
            const q_u8 = try self.allocator.alloc(u8, n_exp * H_dim * inter_local);
            defer self.allocator.free(q_u8);
            const scales = try self.allocator.alloc(f32, n_exp * H_dim);
            defer self.allocator.free(scales);

            var ebuf: [128]u8 = undefined;
            const e0_a = try std.fmt.bufPrint(&ebuf, "mtp.layers.0.mlp.experts.0.down", .{});
            var ebuf2: [128]u8 = undefined;
            const e0_b = try std.fmt.bufPrint(&ebuf2, "mtp.layers.0.mlp.experts.0.down.weight", .{});
            if (self.mtp_src_opt) |ms| {
                const f16_vals = try ms.loadTensorAsF16U16(self.allocator, "mtp.layers.0.mlp.experts.down_proj");
                defer self.allocator.free(f16_vals);
                if (f16_vals.len != n_exp * H_dim * inter) return error.ShapeMismatch;
                for (0..n_exp) |e| {
                    const src_e = f16_vals[e * H_dim * inter ..][0 .. H_dim * inter];
                    const dst_row0 = e * H_dim;
                    quantizeF16RowsSliceToMtpW8Buffers(src_e, inter, 0, H_dim, k_lo, inter_local, q_u8[dst_row0 * inter_local ..][0 .. H_dim * inter_local], scales[dst_row0..][0..H_dim]);
                }
            } else if (self.src.hasRecord(e0_a) or self.src.hasRecord(e0_b)) {
                const use_weight_suffix = self.src.hasRecord(e0_b);
                const Worker = struct {
                    src: *const SourceT,
                    use_weight_suffix: bool,
                    n_exp: usize,
                    H_dim: usize,
                    inter: usize,
                    k_lo: usize,
                    inter_local: usize,
                    q_u8: []u8,
                    scales: []f32,
                    next_e: std.atomic.Value(usize),
                    failed: std.atomic.Value(bool),
                    err_slot: ?anyerror = null,

                    fn run(w: *@This()) void {
                        const talloc = std.heap.page_allocator;
                        var nb: [128]u8 = undefined;
                        while (!w.failed.load(.acquire)) {
                            const e = w.next_e.fetchAdd(1, .monotonic);
                            if (e >= w.n_exp) break;
                            const ename = if (w.use_weight_suffix)
                                std.fmt.bufPrint(&nb, "mtp.layers.0.mlp.experts.{d}.down.weight", .{e}) catch |err| {
                                    w.fail(err);
                                    return;
                                }
                            else
                                std.fmt.bufPrint(&nb, "mtp.layers.0.mlp.experts.{d}.down", .{e}) catch |err| {
                                    w.fail(err);
                                    return;
                                };
                            const f32_vals = w.src.decodeToF32AllocFast(talloc, ename) catch |err| {
                                w.fail(err);
                                return;
                            };
                            defer talloc.free(f32_vals);
                            if (f32_vals.len != w.H_dim * w.inter) {
                                w.fail(error.ShapeMismatch);
                                return;
                            }
                            const dst_row0 = e * w.H_dim;
                            quantizeF32RowsSliceToMtpW8Buffers(f32_vals, w.inter, 0, w.H_dim, w.k_lo, w.inter_local, w.q_u8[dst_row0 * w.inter_local ..][0 .. w.H_dim * w.inter_local], w.scales[dst_row0..][0..w.H_dim]);
                        }
                    }
                    fn fail(w: *@This(), err: anyerror) void {
                        if (!w.failed.swap(true, .acq_rel)) w.err_slot = err;
                    }
                };
                var wctx = Worker{
                    .src = self.src,
                    .use_weight_suffix = use_weight_suffix,
                    .n_exp = n_exp,
                    .H_dim = H_dim,
                    .inter = inter,
                    .k_lo = k_lo,
                    .inter_local = inter_local,
                    .q_u8 = q_u8,
                    .scales = scales,
                    .next_e = std.atomic.Value(usize).init(0),
                    .failed = std.atomic.Value(bool).init(false),
                };
                const nw = mtpExpertWorkerCount(n_exp, self.sh.tp_world);
                if (nw <= 1) {
                    wctx.run();
                } else {
                    var threads: [8]std.Thread = undefined;
                    var spawned: usize = 0;
                    for (0..nw - 1) |ti| {
                        threads[ti] = std.Thread.spawn(.{}, Worker.run, .{&wctx}) catch break;
                        spawned += 1;
                    }
                    wctx.run();
                    for (threads[0..spawned]) |th| th.join();
                }
                if (wctx.err_slot) |err| return err;
            } else {
                const ename = try self.requireFirstRecord(&.{ "mtp.layers.0.mlp.experts.down_proj", "mtp.L0.moe.w2" });
                const f32_vals = try self.src.decodeToF32AllocFast(self.allocator, ename);
                defer self.allocator.free(f32_vals);
                if (f32_vals.len != n_exp * H_dim * inter) return error.ShapeMismatch;
                for (0..n_exp) |e| {
                    const src_e = f32_vals[e * H_dim * inter ..][0 .. H_dim * inter];
                    const dst_row0 = e * H_dim;
                    quantizeF32RowsSliceToMtpW8Buffers(src_e, inter, 0, H_dim, k_lo, inter_local, q_u8[dst_row0 * inter_local ..][0 .. H_dim * inter_local], scales[dst_row0..][0..H_dim]);
                }
            }
            return .{
                .q_u8 = try self.uploadSlice(q_u8, 256),
                .row_scale = try self.uploadSlice(std.mem.sliceAsBytes(scales), 256),
                .rows = @intCast(n_exp * H_dim),
                .cols = @intCast(inter_local),
            };
        }

        fn buildQ4ShadowLmHead(self: *@This()) !?types.MtpQ4Weight {
            const row_start: usize = @as(usize, self.sh.lm_block_lo) * 64;
            var built = (try mtp_core.buildQ4LmHeadFromSource(
                self.allocator,
                self.src,
                self.nm.head,
                row_start,
                self.sh.vocab_local,
                @intCast(self.mc.hidden_size),
                4096,
            )) orelse return null;
            defer built.deinit(self.allocator);
            return .{
                .w_q4 = try self.uploadSlice(built.w_q4, 256),
                .w_scale = try self.uploadSlice(std.mem.sliceAsBytes(built.w_scale), 256),
                .vocab_local = built.spec.vocab_local,
                .hidden_size = built.spec.hidden_size,
                .col_off = built.spec.col_off,
                .rot_in = built.spec.rot_in,
            };
        }

        fn loadMtpWeights(self: *@This()) !types.Qwen4MtpWeights {
            const H_m: usize = @intCast(self.mc.hidden_size);
            const HC_m: usize = @intCast(self.mc.hc_count);
            const HCH_m: usize = HC_m * H_m;
            const R_hc_m: usize = @intCast(self.mc.hc_lowrank);
            const h_q_m: usize = @intCast(self.mc.num_attention_heads);
            const h_kv_m: usize = @intCast(self.mc.num_key_value_heads);
            const D_m: usize = @intCast(self.mc.head_dim);
            const i_h_m: usize = @intCast(self.mc.indexer_n_heads);
            const i_d_m: usize = @intCast(self.mc.indexer_head_dim);
            const n_exp_m: usize = @intCast(self.mc.n_routed_experts);
            const inter_m: usize = @intCast(self.mc.intermediate_size);
            const sh_inter_m: usize = @intCast(self.mc.shared_expert_intermediate_size);

            return .{
                .pre_fc_norm_embedding = try self.uploadMtpF16(&.{ "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_embedding" }, H_m),
                .pre_fc_norm_hidden = try self.uploadMtpF16(&.{ "mtp.pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden" }, HCH_m),
                .fc_embedding = try self.uploadMtpW8Sliced(&.{ "mtp.fc_embedding.weight", "mtp.fc_embedding" }, H_m, H_m, 0, H_m, 0, H_m),
                .fc_hidden = try self.uploadMtpW8Sliced(&.{ "mtp.fc_hidden.weight", "mtp.fc_hidden" }, H_m, H_m, 0, H_m, 0, H_m),
                .final_hc = .{
                    .norm = try self.uploadMtpF16(&.{ "mtp.hyper_connection_mixer.hc_norm.weight", "mtp.final_hc.norm" }, HCH_m),
                    .down = try self.uploadMtpF16(&.{ "mtp.hyper_connection_mixer.input_mix_weight_down.weight", "mtp.final_hc.down" }, R_hc_m * HCH_m),
                    .up = try self.uploadMtpF16(&.{ "mtp.hyper_connection_mixer.input_mix_weight_up.weight", "mtp.final_hc.up" }, HCH_m * R_hc_m),
                    .inj = .{ .va = 0, .offset = 0, .size = 0 },
                },
                .attn_hc = .{
                    .norm = try self.uploadMtpF16(&.{ "mtp.layers.0.attn_hyper_connection.hc_norm.weight", "mtp.L0.attn_hc.norm" }, HCH_m),
                    .down = try self.uploadMtpF16(&.{ "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", "mtp.L0.attn_hc.down" }, R_hc_m * HCH_m),
                    .up = try self.uploadMtpF16(&.{ "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", "mtp.L0.attn_hc.up" }, HCH_m * R_hc_m),
                    .inj = try self.uploadMtpF16(&.{ "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", "mtp.L0.attn_hc.inj" }, HC_m * HCH_m),
                },
                .mlp_hc = .{
                    .norm = try self.uploadMtpF16(&.{ "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", "mtp.L0.mlp_hc.norm" }, HCH_m),
                    .down = try self.uploadMtpF16(&.{ "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", "mtp.L0.mlp_hc.down" }, R_hc_m * HCH_m),
                    .up = try self.uploadMtpF16(&.{ "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", "mtp.L0.mlp_hc.up" }, HCH_m * R_hc_m),
                    .inj = try self.uploadMtpF16(&.{ "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", "mtp.L0.mlp_hc.inj" }, HC_m * HCH_m),
                },
                .q_proj = try self.uploadMtpW8Sliced(&.{ "mtp.layers.0.self_attn.q_proj.weight", "mtp.L0.qsa.q" }, 2 * h_q_m * D_m, H_m, self.sh.qsa_q_row_off, self.sh.qsa_q_rows_local, 0, H_m),
                .k_proj = try self.uploadMtpW8Sliced(&.{ "mtp.layers.0.self_attn.k_proj.weight", "mtp.L0.qsa.k" }, h_kv_m * D_m, H_m, self.sh.qsa_kv_row_off, self.sh.qsa_kv_rows_local, 0, H_m),
                .v_proj = try self.uploadMtpW8Sliced(&.{ "mtp.layers.0.self_attn.v_proj.weight", "mtp.L0.qsa.v" }, h_kv_m * D_m, H_m, self.sh.qsa_kv_row_off, self.sh.qsa_kv_rows_local, 0, H_m),
                .o_proj = try self.uploadMtpW8Sliced(&.{ "mtp.layers.0.self_attn.o_proj.weight", "mtp.L0.qsa.o" }, H_m, h_q_m * D_m, 0, H_m, self.sh.qsa_o_k_lo, self.sh.qsa_o_k_slice),
                .q_norm = try self.uploadMtpF16(&.{ "mtp.layers.0.self_attn.q_norm.weight", "mtp.L0.qsa.q_norm" }, D_m),
                .k_norm = try self.uploadMtpF16(&.{ "mtp.layers.0.self_attn.k_norm.weight", "mtp.L0.qsa.k_norm" }, D_m),
                .idx_qk = try self.uploadMtpW8Sliced(&.{ "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", "mtp.L0.qsa.idx_qk" }, (i_h_m + 1) * i_d_m, H_m, 0, (i_h_m + 1) * i_d_m, 0, H_m),
                .idx_q_ln = try self.uploadMtpF16(&.{ "mtp.layers.0.self_attn.indexer.q_layernorm.weight", "mtp.L0.qsa.idx_q_ln" }, i_d_m),
                .idx_k_ln = try self.uploadMtpF16(&.{ "mtp.layers.0.self_attn.indexer.k_layernorm.weight", "mtp.L0.qsa.idx_k_ln" }, i_d_m),
                .moe_gate = try self.uploadMtpF16(&.{ "mtp.layers.0.mlp.gate.weight", "mtp.L0.moe.gate" }, n_exp_m * H_m),
                .sh_gate_w = try self.uploadMtpF16(&.{ "mtp.layers.0.mlp.shared_expert_gate.weight", "mtp.L0.moe.sh_gate_w" }, H_m),
                .sh_gate = try self.uploadMtpW8Sliced(&.{ "mtp.layers.0.mlp.shared_expert.gate_proj.weight", "mtp.L0.moe.sh_gate" }, sh_inter_m, H_m, self.sh.moe_sh_off, self.sh.sh_inter_local, 0, H_m),
                .sh_up = try self.uploadMtpW8Sliced(&.{ "mtp.layers.0.mlp.shared_expert.up_proj.weight", "mtp.L0.moe.sh_up" }, sh_inter_m, H_m, self.sh.moe_sh_off, self.sh.sh_inter_local, 0, H_m),
                .sh_down = try self.uploadMtpW8Sliced(&.{ "mtp.layers.0.mlp.shared_expert.down_proj.weight", "mtp.L0.moe.sh_down" }, H_m, sh_inter_m, 0, H_m, self.sh.moe_sh_off, self.sh.sh_inter_local),
                .experts_w13 = try self.uploadMtpExpertsW13W8(n_exp_m, inter_m, H_m, self.sh.tp_moe_off, self.sh.tp_inter_local),
                .experts_w2 = try self.uploadMtpExpertsW2W8(n_exp_m, H_m, inter_m, self.sh.tp_moe_off, self.sh.tp_inter_local),
                .lm_head_q4 = try self.buildQ4ShadowLmHead(),
            };
        }
    };

    const LayerCopyCtx = struct {
        ctx: *const Ctx,
        layer_idx: usize,
        w13_shard: QuantBlobShard,
        w2_shard: QuantBlobShard,

        fn copy(
            ctx_ptr: *const anyopaque,
            eid: usize,
            is_w13: bool,
            qdata_dst: []u8,
            eff_scale_dst: []u8,
            sign_in_dst: []u8,
            out_signs_dst: []u8,
        ) anyerror!void {
            const self: *const @This() = @ptrCast(@alignCast(ctx_ptr));
            var nbuf: [256]u8 = undefined;
            const ename = try self.ctx.expertName(&nbuf, self.layer_idx, eid, is_w13);
            const meta = try self.ctx.src.lookupMeta(ename);
            const shard = if (is_w13) self.w13_shard else self.w2_shard;
            const plan = try ResolvedMatrixPlan.resolve(meta, shard, self.ctx.opts);
            if (plan.needs_reencode_plain8) {
                const full_f32 = try self.ctx.src.decodeToF32Alloc(self.ctx.allocator, meta.name);
                defer self.ctx.allocator.free(full_f32);
                plan.encodeF32SliceToPlain8Buffers(full_f32, qdata_dst, eff_scale_dst);
                return;
            }
            try plan.fillEffScaleBytes(eff_scale_dst);
            try self.ctx.copySignInInto(&plan, sign_in_dst);
            try plan.copyOutSignsBytes(self.ctx.allocator, out_signs_dst);
            try plan.copyQdataBytes(qdata_dst);
        }
    };

    var ctx = Ctx{
        .allocator = allocator,
        .device = device,
        .dev_idx = dev_idx,
        .sh = sh,
        .mc = mc,
        .src = src,
        .nm = nm,
        .opts = opts,
        .arena = &weights_arena,
        .sign_cache = fitq_loader_common.SignCache.init(allocator),
        .host_embed = cfg.host_embed,
    };
    defer ctx.sign_cache.deinit();
    errdefer if (ctx.host_embed_buf) |hb| device.freeMem(hb);

    const open_done_ns: u64 = @intCast(@max(@as(i128, 0), t_total0 - t_open0));
    const t_emb0 = util.nowNs();
    const empty_sl = arena_mod.VramSlice{ .va = 0, .offset = 0, .size = 0 };
    const emb: Ctx.EmbedSlices = if (stage.has_embed or load_mtp) blk_emb: {
        if (cfg.host_embed) {
            if (shared_embed) |se| break :blk_emb .{ .i8_sl = se.i8_sl, .sc_sl = se.sc_sl };
        }
        break :blk_emb try ctx.uploadEmbed(nm.embedding);
    } else .{ .i8_sl = empty_sl, .sc_sl = empty_sl };

    var final_hc_norm = empty_sl;
    var final_hc_down = empty_sl;
    var final_hc_up = empty_sl;
    var lm_head = std.mem.zeroes(types.V5WeightHandle);
    if (stage.has_head) {
        const f_norm_name = try ctx.requireFirstRecord(&.{
            "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "model.language_model.norm.weight",
            "model.norm.weight",
            "final_hc.norm",
        });
        const f_down_name = try ctx.requireFirstRecord(&.{
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            "final_hc.down",
        });
        const f_up_name = try ctx.requireFirstRecord(&.{
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
            "final_hc.up",
        });
        final_hc_norm = try ctx.uploadExactOrConvertedF16(f_norm_name);
        final_hc_down = (try ctx.uploadHcProjectionWithI8(.down, f_down_name, false)).f16_slice;
        final_hc_up = (try ctx.uploadHcProjectionWithI8(.up, f_up_name, false)).f16_slice;

        lm_head = try ctx.uploadMatrix(nm.head, mc.vocab_size, mc.hidden_size, false, .{
            .row_shard = .{ .row_lo = sh.lm_block_lo * 64, .row_count = sh.vocab_local },
        });
    }
    const embed_lm_ns: u64 = @intCast(@max(@as(i128, 0), util.nowNs() - t_emb0));
    var ple_ns: u64 = 0;
    var hc_ns: u64 = 0;
    var attn_ns: u64 = 0;
    var moe_ns: u64 = 0;

    var ple_disk = PleDiskState.init(allocator);
    var ple_fds_owned = false;
    errdefer if (!ple_fds_owned) ple_disk.deinitCloseOnErr();

    var num_ple_layers: usize = 0;
    var ple_total_bytes: u64 = 0;
    var num_gdn_layers: usize = 0;
    var num_qsa_layers: usize = 0;
    var loaded_layers: usize = 0;
    errdefer {
        for (layers[0..loaded_layers]) |*lw| {
            if (lw.ple) |*p| freePleWeights(allocator, p);
        }
    }

    const H: usize = @intCast(mc.hidden_size);
    const n_parts: usize = @intCast(mc.split_ngram_parts);
    var nbuf: [256]u8 = undefined;

    for (0..num_layers) |l| {
        if (!stage.containsLayer(@intCast(l))) {
            layers[l] = .{
                .ple = null,
                .ple_idx = 0,
                .attn_hc = std.mem.zeroes(types.LayerHcWeights),
                .mlp_hc = std.mem.zeroes(types.LayerHcWeights),
                .attn = .{ .gdn = std.mem.zeroes(types.LayerGdnWeights) },
                .sub_idx = 0,
                .moe = std.mem.zeroes(types.LayerMoeWeights),
            };
            layers[l].moe.v7_w13 = null;
            layers[l].moe.v7_w2 = null;
            loaded_layers = l + 1;
            continue;
        }
        var lw: types.LayerWeights = undefined;
        lw.ple = null;
        lw.ple_idx = 0;
        var layer_committed = false;
        errdefer if (!layer_committed) {
            if (lw.ple) |*p| freePleWeights(allocator, p);
        };

        if (mc.isPleLayer(@intCast(l))) {
            const t_ple0 = util.nowNs();
            defer ple_ns += @intCast(@max(@as(i128, 0), util.nowNs() - t_ple0));
            var ple_owned = false;
            const mults = try src.decodeExactI64Alloc(allocator, try ctx.layerName(&nbuf, l, "ple.ple_embedding.layer_multipliers"));
            errdefer if (!ple_owned) allocator.free(mults);
            const offs = try src.decodeExactI64Alloc(allocator, try ctx.layerName(&nbuf, l, "ple.ple_embedding.ngram_heads_offsets"));
            errdefer if (!ple_owned) allocator.free(offs);
            const vszs = try src.decodeExactI64Alloc(allocator, try ctx.layerName(&nbuf, l, "ple.ple_embedding.ngram_heads_vocab_sizes"));
            errdefer if (!ple_owned) allocator.free(vszs);

            if (offs.len == 0 or vszs.len != offs.len) return error.InvalidFitqShape;
            for (vszs) |vs| {
                if (vs <= 0) return error.InvalidFitqShape;
            }
            const head_dim: u32 = if (mults.len > 0) mc.ple_embed_dim / @as(u32, @intCast(offs.len)) else 128;
            const spec = ngram.computeTableSpec(vszs, @intCast(n_parts), mc.make_ngram_vocab_size_divisible_by, head_dim);

            var backing: @TypeOf(lw.ple.?.ngram_backing) = undefined;
            if (ple_mode_est == .disk) {
                const descs = try allocator.alloc(ngram.ShardDiskDesc, if (tp_rank > 0) 0 else n_parts);
                errdefer if (!ple_owned) allocator.free(descs);
                if (tp_rank == 0) {
                    for (0..n_parts) |s| {
                        const sname = try std.fmt.bufPrint(&nbuf, "{s}{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ nm.layers, l, s });
                        const smeta = try src.lookupMeta(sname);
                        if (smeta.rank != 2 or smeta.shape[0] == 0 or smeta.shape[1] != head_dim) return error.InvalidFitqShape;
                        const rows: usize = smeta.shape[0];
                        if (smeta.disk_u8) |dl| {
                            const i8_fd = try ple_disk.getOrOpenShardFd(SourceT, src, dl.shard_idx);
                            const sc_fd = try ple_disk.getOrOpenShardFd(SourceT, src, dl.scale_shard_idx);
                            descs[s] = .{
                                .rows = rows,
                                .i8_file_off = dl.u8_file_off,
                                .scale_file_off = dl.scale_file_off,
                                .i8_fd = i8_fd,
                                .scale_fd = sc_fd,
                                .xor_mask = dl.xor_mask,
                                .scale_is_f32 = dl.scale_is_f32,
                            };
                        } else {
                            const i8_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), rows * head_dim);
                            defer allocator.free(i8_buf);
                            const sc_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), rows * 2);
                            defer allocator.free(sc_buf);
                            const sc_u16 = @as([*]u16, @ptrCast(@alignCast(sc_buf.ptr)))[0..rows];
                            if (smeta.direct_u8) |du| {
                                fillU8AndF16ScaleFromDirect(du, rows, head_dim, i8_buf, sc_u16);
                            } else if (smeta.exact_dtype != null and quantizeExactPleShard(smeta.exact_dtype.?, smeta.exact_data, rows, head_dim, i8_buf, sc_u16)) {
                                // Quantized directly without temporary FP32 buffer.
                            } else {
                                const f32_rows = try src.decodeToF32Alloc(allocator, sname);
                                defer allocator.free(f32_rows);
                                for (0..rows) |r| {
                                    sc_u16[r] = quantizeRowI8WithF16Scale(f32_rows[r * head_dim ..][0..head_dim], i8_buf[r * head_dim ..][0..head_dim]);
                                }
                            }
                            const app = try ple_disk.appendFallbackRowCache(src.pleCacheDir(), i8_buf, sc_buf);
                            descs[s] = .{
                                .rows = rows,
                                .i8_file_off = app.i8_off,
                                .scale_file_off = app.sc_off,
                                .i8_fd = app.fd,
                                .scale_fd = app.fd,
                                .xor_mask = 0,
                                .scale_is_f32 = false,
                            };
                        }
                        ple_total_bytes += rows * head_dim + rows * 2;
                    }
                }
                backing = .{ .disk = descs };
            } else {
                var views = try allocator.alloc(ngram.ShardInt8View, if (tp_rank > 0) 0 else n_parts);
                errdefer if (!ple_owned) allocator.free(views);
                var i8_allocs = try allocator.alloc([]align(64) u8, if (tp_rank > 0) 0 else n_parts);
                errdefer if (!ple_owned) allocator.free(i8_allocs);
                var sc_allocs = try allocator.alloc([]align(64) u8, if (tp_rank > 0) 0 else n_parts);
                errdefer if (!ple_owned) allocator.free(sc_allocs);

                var loaded_sh: usize = 0;
                errdefer if (!ple_owned) {
                    for (0..loaded_sh) |si| {
                        allocator.free(i8_allocs[si]);
                        allocator.free(sc_allocs[si]);
                    }
                };
                if (tp_rank == 0) {
                    const metas = try allocator.alloc(RecordMeta, n_parts);
                    defer allocator.free(metas);
                    for (0..n_parts) |s| {
                        const sname = try std.fmt.bufPrint(&nbuf, "{s}{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ nm.layers, l, s });
                        const smeta = try src.lookupMeta(sname);
                        if (smeta.rank != 2 or smeta.shape[0] == 0 or smeta.shape[1] != head_dim) return error.InvalidFitqShape;
                        const rows: usize = smeta.shape[0];
                        const i8_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), rows * head_dim);
                        errdefer allocator.free(i8_buf);
                        const sc_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), rows * 2);
                        errdefer allocator.free(sc_buf);

                        const sc_u16 = @as([*]u16, @ptrCast(@alignCast(sc_buf.ptr)))[0..rows];
                        metas[s] = smeta;
                        i8_allocs[s] = i8_buf;
                        sc_allocs[s] = sc_buf;
                        loaded_sh = s + 1;
                        ple_total_bytes += i8_buf.len + sc_buf.len;
                        views[s] = .{
                            .rows = rows,
                            .row_i8 = @as([*]const i8, @ptrCast(i8_buf.ptr))[0..i8_buf.len],
                            .row_scale_f16 = sc_u16,
                        };
                    }
                    const PleShardJob = struct {
                        src: *const SourceT,
                        layers_prefix: []const u8,
                        layer_idx: usize,
                        head_dim: usize,
                        metas: []const RecordMeta,
                        i8_allocs: []const []align(64) u8,
                        sc_allocs: []const []align(64) u8,
                        next_s: std.atomic.Value(usize) = .init(0),
                        failed: std.atomic.Value(bool) = .init(false),
                        err_slot: ?anyerror = null,

                        fn fail(job: *@This(), err: anyerror) void {
                            if (!job.failed.swap(true, .acq_rel)) job.err_slot = err;
                        }

                        fn run(job: *@This()) void {
                            const talloc = std.heap.page_allocator;
                            var nb: [256]u8 = undefined;
                            while (!job.failed.load(.acquire)) {
                                const s = job.next_s.fetchAdd(1, .monotonic);
                                if (s >= job.metas.len) break;
                                const smeta = job.metas[s];
                                const rows: usize = smeta.shape[0];
                                const i8_buf = job.i8_allocs[s];
                                const sc_u16 = @as([*]u16, @ptrCast(@alignCast(job.sc_allocs[s].ptr)))[0..rows];
                                if (smeta.direct_u8) |du| {
                                    fillU8AndF16ScaleFromDirect(du, rows, job.head_dim, i8_buf, sc_u16);
                                } else if (smeta.exact_dtype != null and quantizeExactPleShard(smeta.exact_dtype.?, smeta.exact_data, rows, job.head_dim, i8_buf, sc_u16)) {
                                    // Direct zero-temp-alloc quantization done.
                                } else {
                                    const sname = std.fmt.bufPrint(&nb, "{s}{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ job.layers_prefix, job.layer_idx, s }) catch |err| {
                                        job.fail(err);
                                        return;
                                    };
                                    const f32_rows = job.src.decodeToF32Alloc(talloc, sname) catch |err| {
                                        job.fail(err);
                                        return;
                                    };
                                    defer talloc.free(f32_rows);
                                    for (0..rows) |r| {
                                        sc_u16[r] = quantizeRowI8WithF16Scale(f32_rows[r * job.head_dim ..][0..job.head_dim], i8_buf[r * job.head_dim ..][0..job.head_dim]);
                                    }
                                }
                            }
                        }
                    };
                    var pjob = PleShardJob{
                        .src = src,
                        .layers_prefix = nm.layers,
                        .layer_idx = l,
                        .head_dim = head_dim,
                        .metas = metas,
                        .i8_allocs = i8_allocs,
                        .sc_allocs = sc_allocs,
                    };
                    const nw = pleWorkerCount(n_parts);
                    if (nw <= 1) {
                        pjob.run();
                    } else {
                        var threads: [16]?std.Thread = @splat(null);
                        for (0..nw - 1) |ti| {
                            threads[ti] = std.Thread.spawn(.{}, PleShardJob.run, .{&pjob}) catch null;
                        }
                        pjob.run();
                        for (threads[0 .. nw - 1]) |t_opt| {
                            if (t_opt) |th| th.join();
                        }
                    }
                    if (pjob.err_slot) |err| return err;
                }
                backing = .{ .ram = .{ .views = views, .i8_allocs = i8_allocs, .scale_allocs = sc_allocs } };
            }

            lw.ple = .{
                .key_proj = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.key_proj.weight")),
                .value_proj = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.value_proj.weight")),
                .norm_key = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.norm_key.weight")),
                .norm_query = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.norm_query.weight")),
                .norm_conv = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.norm_conv.weight")),
                .conv1d = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.conv1d.weight")),
                .layer_multipliers = mults,
                .ngram_offsets = offs,
                .ngram_vocab_sizes = vszs,
                .ngram_spec = spec,
                .ngram_backing = backing,
            };
            ple_owned = true;
            lw.ple_idx = num_ple_layers;
            num_ple_layers += 1;
        }

        const t_hc0 = util.nowNs();
        const attn_hc_down = try ctx.uploadHcProjectionWithI8(.down, try ctx.layerName(&nbuf, l, "attn_hyper_connection.input_mix_weight_down.weight"), true);
        const attn_hc_up = try ctx.uploadHcProjectionWithI8(.up, try ctx.layerName(&nbuf, l, "attn_hyper_connection.input_mix_weight_up.weight"), true);
        lw.attn_hc = .{
            .norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "attn_hyper_connection.hc_norm.weight")),
            .down = attn_hc_down.f16_slice,
            .down_i8 = attn_hc_down.i8_slice,
            .down_sc = attn_hc_down.sc_slice,
            .up = attn_hc_up.f16_slice,
            .up_i8 = attn_hc_up.i8_slice,
            .up_sc = attn_hc_up.sc_slice,
            .inj = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "attn_hyper_connection.block_inject_weight.weight")),
        };

        const mlp_hc_down = try ctx.uploadHcProjectionWithI8(.down, try ctx.layerName(&nbuf, l, "mlp_hyper_connection.input_mix_weight_down.weight"), true);
        const mlp_hc_up = try ctx.uploadHcProjectionWithI8(.up, try ctx.layerName(&nbuf, l, "mlp_hyper_connection.input_mix_weight_up.weight"), true);
        lw.mlp_hc = .{
            .norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "mlp_hyper_connection.hc_norm.weight")),
            .down = mlp_hc_down.f16_slice,
            .down_i8 = mlp_hc_down.i8_slice,
            .down_sc = mlp_hc_down.sc_slice,
            .up = mlp_hc_up.f16_slice,
            .up_i8 = mlp_hc_up.i8_slice,
            .up_sc = mlp_hc_up.sc_slice,
            .inj = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "mlp_hyper_connection.block_inject_weight.weight")),
        };
        const t_attn0 = util.nowNs();
        hc_ns += @intCast(@max(@as(i128, 0), t_attn0 - t_hc0));

        if (!mc.isFullAttnLayer(@intCast(l))) {
            const gdn_k_dim = mc.linear_num_key_heads * mc.linear_key_head_dim;
            const gdn_v_dim = mc.linear_num_value_heads * mc.linear_value_head_dim;
            const qkv_ranges = gdnQkvRowRanges(sh);
            const hv_off: usize = sh.gdn_hv_lo;
            const hv_loc: usize = sh.h_v_local;
            lw.attn = .{ .gdn = .{
                .qkv = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "linear_attn.in_proj_qkv.weight"), 2 * gdn_k_dim + gdn_v_dim, mc.hidden_size, true, .{ .row_ranges = &qkv_ranges }),
                .z = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "linear_attn.in_proj_z.weight"), gdn_v_dim, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh.gdn_z_row_off, .row_count = sh.v_dim_local } }),
                .out = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "linear_attn.out_proj.weight"), mc.hidden_size, gdn_v_dim, true, .{ .k_shard = .{ .k_lo = sh.gdn_out_k_lo, .k_slice = sh.v_dim_local } }),
                .in_proj_a = try ctx.decodeVectorToF16Slice(try ctx.layerName(&nbuf, l, "linear_attn.in_proj_a.weight"), hv_off * H, hv_loc * H),
                .in_proj_b = try ctx.decodeVectorToF16Slice(try ctx.layerName(&nbuf, l, "linear_attn.in_proj_b.weight"), hv_off * H, hv_loc * H),
                .conv1d = try ctx.uploadGdnConv1dShard(try ctx.layerName(&nbuf, l, "linear_attn.conv1d.weight"), mc.linear_conv_kernel_dim),
                .a_log = try ctx.uploadExactF32Range(try ctx.layerName(&nbuf, l, "linear_attn.A_log"), hv_off, hv_loc),
                .dt_bias = try ctx.decodeVectorToF16Slice(try ctx.layerName(&nbuf, l, "linear_attn.dt_bias"), hv_off, hv_loc),
                .norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "linear_attn.norm.weight")),
            } };
            lw.sub_idx = num_gdn_layers;
            num_gdn_layers += 1;
        } else {
            const qsa_q_rows = 2 * mc.num_attention_heads * mc.head_dim;
            const qsa_kv_rows = mc.num_key_value_heads * mc.head_dim;
            const qsa_o_cols = mc.num_attention_heads * mc.head_dim;
            lw.attn = .{ .qsa = .{
                .q = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.q_proj.weight"), qsa_q_rows, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh.qsa_q_row_off, .row_count = sh.qsa_q_rows_local } }),
                .k = if (sh.shard_qsa_kv)
                    try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.k_proj.weight"), qsa_kv_rows, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh.qsa_kv_row_off, .row_count = sh.qsa_kv_rows_local } })
                else
                    try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.k_proj.weight"), qsa_kv_rows, mc.hidden_size, true, .full),
                .v = if (sh.shard_qsa_kv)
                    try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.v_proj.weight"), qsa_kv_rows, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh.qsa_kv_row_off, .row_count = sh.qsa_kv_rows_local } })
                else
                    try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.v_proj.weight"), qsa_kv_rows, mc.hidden_size, true, .full),
                .o = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.o_proj.weight"), mc.hidden_size, qsa_o_cols, true, .{ .k_shard = .{ .k_lo = sh.qsa_o_k_lo, .k_slice = sh.qsa_o_k_slice } }),
                .q_norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.q_norm.weight")),
                .k_norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.k_norm.weight")),
                .idx_qk = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.indexer.index_qk_proj.weight")),
                .idx_q_ln = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.indexer.q_layernorm.weight")),
                .idx_k_ln = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.indexer.k_layernorm.weight")),
            } };
            lw.sub_idx = num_qsa_layers;
            num_qsa_layers += 1;
        }

        const t_moe0 = util.nowNs();
        attn_ns += @intCast(@max(@as(i128, 0), t_moe0 - t_attn0));
        const moe_sh = sh.moeShardForLayer(&mc, l);
        const sh_sh = sh.shShardForLayer(&mc, l);
        const shards = fitqMoeShardsForLayer(&mc, sh, l);
        const w13_handle = if (offload_moe)
            try ctx.initOffloadedExpertsHandle(l, true, shards.w13, layer_layouts)
        else
            try ctx.uploadExperts(l, true, shards.w13);
        const w2_handle = if (offload_moe)
            try ctx.initOffloadedExpertsHandle(l, false, shards.w2, layer_layouts)
        else
            try ctx.uploadExperts(l, false, shards.w2);

        if (ep_opt) |*ep| {
            const copy_ctx = LayerCopyCtx{
                .ctx = &ctx,
                .layer_idx = l,
                .w13_shard = shards.w13,
                .w2_shard = shards.w2,
            };
            try ep.stageLayerFitq(l, .{
                .experts = layer_layouts,
                .copy_ctx = &copy_ctx,
                .copy_fn = LayerCopyCtx.copy,
            });
            ep.attachLayerDescTables(
                l,
                weights_arena.buf,
                w13_handle.descs.offset,
                weights_arena.buf,
                w2_handle.descs.offset,
            );
        }

        lw.moe = .{
            .gate = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "mlp.gate.weight")),
            .sh_gate_w = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "mlp.shared_expert_gate.weight")),
            .w13 = w13_handle,
            .w2 = w2_handle,
            .sh_gate = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "mlp.shared_expert.gate_proj.weight"), mc.shared_expert_intermediate_size, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh_sh.off, .row_count = sh_sh.len } }),
            .sh_up = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "mlp.shared_expert.up_proj.weight"), mc.shared_expert_intermediate_size, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh_sh.off, .row_count = sh_sh.len } }),
            .sh_down = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "mlp.shared_expert.down_proj.weight"), mc.hidden_size, mc.shared_expert_intermediate_size, true, .{ .k_shard = .{ .k_lo = sh_sh.off, .k_slice = sh_sh.len } }),
            .inter_local = moe_sh.len,
            .w13_part_off = moe_sh.off,
            .sh_inter_local = sh_sh.len,
        };

        layers[l] = lw;
        loaded_layers = l + 1;
        layer_committed = true;
        moe_ns += @intCast(@max(@as(i128, 0), util.nowNs() - t_moe0));
    }

    const t_mtp0 = util.nowNs();
    var mtp_src_owned: ?st_dir.MtpTensorSource = if (load_mtp and cfg.mtp_model_path != null)
        try st_dir.MtpTensorSource.open(allocator, cfg.mtp_model_path.?)
    else
        null;
    defer if (mtp_src_owned) |*ms| ms.deinit();
    ctx.mtp_src_opt = if (mtp_src_owned) |*ms| ms else null;
    defer ctx.mtp_src_opt = null;
    const mtp_weights: ?types.Qwen4MtpWeights = if (load_mtp) try ctx.loadMtpWeights() else null;
    const mtp_ns: u64 = @intCast(@max(@as(i128, 0), util.nowNs() - t_mtp0));
    const ple_fds = try ple_disk.takeOwnedFds();
    ple_fds_owned = true;
    const eff_ple_storage: ngram.PleStorageMode = if (num_ple_layers > 0) ple_mode_est else .ram;

    const tot_ns: u64 = @intCast(@max(@as(i128, 0), util.nowNs() - t_total0));
    const open_ns: u64 = @intCast(@max(@as(i128, 0), util.nowNs() - t_open0));
    if (num_layers >= 40 or std.c.getenv("HIX2_LOAD_PROF") != null) {
        const ns_to_ms = 1.0 / 1_000_000.0;
        std.log.info(
            "fitq_load_profile tag={s} rank={d}/{d} ple_mode={s} total={d:.1}ms open_verify={d:.1}ms embed_lm={d:.1}ms ple={d:.1}ms hc={d:.1}ms attn={d:.1}ms moe={d:.1}ms mtp={d:.1}ms upload={d:.1}ms",
            .{
                opts.tag,
                tp_rank,
                tp_world,
                @tagName(eff_ple_storage),
                @as(f64, @floatFromInt(open_ns)) * ns_to_ms,
                @as(f64, @floatFromInt(open_done_ns)) * ns_to_ms,
                @as(f64, @floatFromInt(embed_lm_ns)) * ns_to_ms,
                @as(f64, @floatFromInt(ple_ns)) * ns_to_ms,
                @as(f64, @floatFromInt(hc_ns)) * ns_to_ms,
                @as(f64, @floatFromInt(attn_ns)) * ns_to_ms,
                @as(f64, @floatFromInt(moe_ns)) * ns_to_ms,
                @as(f64, @floatFromInt(mtp_ns)) * ns_to_ms,
                @as(f64, @floatFromInt(ctx.upload_ns)) * ns_to_ms,
            },
        );
    }
    return .{
        .allocator = allocator,
        .device = device,
        .dev_idx = dev_idx,
        .tp_world = tp_world,
        .tp_rank = tp_rank,
        .sh = sh,
        .mc = mc,
        .stream = null,
        .mapped_pack = null,
        .owned_mmap = null,
        .q_copy = q_copy,
        .expert_pager = ep_opt,
        .profile = .{
            .open_mmap_ns = open_ns,
            .upload_ns = ctx.upload_ns,
            .rank_total_ns = tot_ns,
        },
        .ple_storage = eff_ple_storage,
        .ple_total_bytes = ple_total_bytes,
        .ple_fds = ple_fds,
        .weights_arena = weights_arena,
        .is_real_weights = num_layers >= 40,
        .has_vision = false,
        .host_embed = cfg.host_embed,
        .host_embed_buf = ctx.host_embed_buf,
        .mtp = mtp_weights,
        .embed_row_i8 = emb.i8_sl,
        .embed_row_scale = emb.sc_sl,
        .final_hc_norm = final_hc_norm,
        .final_hc_down = final_hc_down,
        .final_hc_up = final_hc_up,
        .lm_head = lm_head,
        .layers = layers,
        .num_ple_layers = num_ple_layers,
        .num_gdn_layers = num_gdn_layers,
        .num_qsa_layers = num_qsa_layers,
    };
}

test "fitq_common.estimateArenaBytes budgets plain8 on TP shard rot_in/rot_out straddle" {
    const MockSource = struct {
        recs: []const RecordMeta,
        pub fn names(_: *const @This()) !ModelNames {
            return .{
                .layers = "model.language_model.layers.",
                .experts = "mlp.experts",
                .embedding = "model.language_model.embed_tokens.weight",
                .head = "lm_head.weight",
            };
        }
        pub fn recordCount(self: *const @This()) usize {
            return self.recs.len;
        }
        pub fn recordMetaAt(self: *const @This(), idx: usize) RecordMeta {
            return self.recs[idx];
        }
        pub fn hasRecord(_: *const @This(), _: []const u8) bool {
            return false;
        }
    };

    var mc = std.mem.zeroes(model_config.ModelConfig);
    mc.hidden_size = 512;
    mc.num_hidden_layers = 4;
    mc.full_attention_interval = 4;
    mc.num_attention_heads = 4;
    mc.num_key_value_heads = 2;
    mc.head_dim = 128;
    mc.linear_num_key_heads = 4;
    mc.linear_num_value_heads = 4;
    mc.linear_key_head_dim = 64;
    mc.linear_value_head_dim = 128;
    mc.linear_conv_kernel_dim = 4;
    mc.intermediate_size = 512;
    mc.shared_expert_intermediate_size = 512;
    mc.n_routed_experts = 4;
    mc.vocab_size = 1024;
    mc.hc_count = 1;
    mc.hc_lowrank = 64;
    mc.hi2_rot_in = 128;
    mc.hi2_blk_k = 128;
    mc.quant_format = .fitq;

    const opts = CodecOptions{
        .plain8_code_id = abi.HIX2_FITQ_CODE_V2_PLAIN8,
        .max_rot_in = 256,
        .max_rot_out = 256,
        .scale_is_f32 = true,
    };

    // o_proj [512, 512] packed 2bpw with rot_in=256 (within max_rot_in=256).
    // At tp_world=2, qsa_o_k_slice=256 aligns; at tp_world=4, qsa_o_k_slice=128 straddles rot_in=256 -> plain8.
    const packed_o = RecordMeta{
        .name = "model.language_model.layers.3.self_attn.o_proj.weight",
        .kind = .@"packed",
        .role = "proj",
        .rank = 2,
        .shape = .{ 512, 512, 0, 0, 0, 0, 0, 0 },
        .w_words = 16,
        .rot_in = 256,
        .rot_out = 1,
        .payload_bytes = (512 / 16) * (512 / 16) * 16 * 4,
    };
    const aligned_o = RecordMeta{
        .name = "model.language_model.layers.3.self_attn.o_proj.weight",
        .kind = .@"packed",
        .role = "proj",
        .rank = 2,
        .shape = .{ 512, 512, 0, 0, 0, 0, 0, 0 },
        .w_words = 16,
        .rot_in = 128,
        .rot_out = 1,
        .payload_bytes = (512 / 16) * (512 / 16) * 16 * 4,
    };

    const src_straddle = MockSource{ .recs = &.{packed_o} };
    const src_aligned = MockSource{ .recs = &.{aligned_o} };
    const sh4 = try types.Qwen4ShardingPlan.initWithOptions(&mc, 4, 0, .{ .allow_hc_shard = false, .allow_moe_ep = false });

    const est_straddle = try estimateArenaBytes(MockSource, &src_straddle, &mc, sh4, 4, false, false, opts);
    const est_aligned = try estimateArenaBytes(MockSource, &src_aligned, &mc, sh4, 4, false, false, opts);
    // Straddled plain8 slice: 512 * 128 + 512*4 = 67584 B vs packed quarter: 65536/4 = 16384 B (+51200 B).
    try std.testing.expect(est_straddle > est_aligned + 48 * 1024);

    // Also verify out_rot_straddle (gdn.z [512, 512] with rot_out=256 sharded into 128 rows at tp_world=4).
    const packed_z = RecordMeta{
        .name = "model.language_model.layers.0.linear_attn.in_proj_z.weight",
        .kind = .@"packed",
        .role = "proj",
        .rank = 2,
        .shape = .{ 512, 512, 0, 0, 0, 0, 0, 0 },
        .w_words = 16,
        .rot_in = 1,
        .rot_out = 256,
        .payload_bytes = (512 / 16) * (512 / 16) * 16 * 4,
    };
    const unrot_z = RecordMeta{
        .name = "model.language_model.layers.0.linear_attn.in_proj_z.weight",
        .kind = .@"packed",
        .role = "proj",
        .rank = 2,
        .shape = .{ 512, 512, 0, 0, 0, 0, 0, 0 },
        .w_words = 16,
        .rot_in = 1,
        .rot_out = 1,
        .payload_bytes = (512 / 16) * (512 / 16) * 16 * 4,
    };
    const src_z_straddle = MockSource{ .recs = &.{packed_z} };
    const src_z_unrot = MockSource{ .recs = &.{unrot_z} };
    const est_z_straddle = try estimateArenaBytes(MockSource, &src_z_straddle, &mc, sh4, 4, false, false, opts);
    const est_z_unrot = try estimateArenaBytes(MockSource, &src_z_unrot, &mc, sh4, 4, false, false, opts);
    // Straddled plain8 slice: 128 * 512 + 128*4 = 66048 B vs packed quarter: 65536/4 = 16384 B (+49664 B).
    try std.testing.expect(est_z_straddle > est_z_unrot + 44 * 1024);
}

test "fitq_common.estimateArenaBytes budgets exact TP-replicated KV head fraction" {
    const MockSource = struct {
        recs: []const RecordMeta,
        pub fn names(_: *const @This()) !ModelNames {
            return .{
                .layers = "model.language_model.layers.",
                .experts = "mlp.experts",
                .embedding = "model.language_model.embed_tokens.weight",
                .head = "lm_head.weight",
            };
        }
        pub fn recordCount(self: *const @This()) usize {
            return self.recs.len;
        }
        pub fn recordMetaAt(self: *const @This(), idx: usize) RecordMeta {
            return self.recs[idx];
        }
        pub fn hasRecord(_: *const @This(), _: []const u8) bool {
            return false;
        }
    };

    var mc = std.mem.zeroes(model_config.ModelConfig);
    mc.hidden_size = 512;
    mc.num_hidden_layers = 4;
    mc.full_attention_interval = 4;
    mc.num_attention_heads = 4;
    mc.num_key_value_heads = 1;
    mc.head_dim = 128;
    mc.linear_num_key_heads = 4;
    mc.linear_num_value_heads = 4;
    mc.linear_key_head_dim = 64;
    mc.linear_value_head_dim = 128;
    mc.linear_conv_kernel_dim = 4;
    mc.intermediate_size = 512;
    mc.shared_expert_intermediate_size = 512;
    mc.n_routed_experts = 4;
    mc.vocab_size = 1024;
    mc.hc_count = 1;
    mc.hc_lowrank = 64;
    mc.hi2_rot_in = 128;
    mc.hi2_blk_k = 128;
    mc.quant_format = .fitq;

    const opts = CodecOptions{
        .plain8_code_id = abi.HIX2_FITQ_CODE_V2_PLAIN8,
        .max_rot_in = 128,
        .max_rot_out = 128,
        .scale_is_f32 = true,
    };

    const kv_sz: u64 = 4 * 1024 * 1024;
    const kv_k = RecordMeta{
        .name = "model.language_model.layers.3.self_attn.k_proj.weight",
        .kind = .plain8,
        .role = "proj",
        .rank = 2,
        .shape = .{ 128, 512, 0, 0, 0, 0, 0, 0 },
        .rot_in = 1,
        .rot_out = 1,
        .payload_bytes = kv_sz,
    };
    const kv_v = RecordMeta{
        .name = "model.language_model.layers.3.self_attn.v_proj.weight",
        .kind = .plain8,
        .role = "proj",
        .rank = 2,
        .shape = .{ 128, 512, 0, 0, 0, 0, 0, 0 },
        .rot_in = 1,
        .rot_out = 1,
        .payload_bytes = kv_sz,
    };

    const src_kv = MockSource{ .recs = &.{ kv_k, kv_v } };
    const src_empty = MockSource{ .recs = &.{} };

    // When num_key_value_heads == 1 and tp_world == 4, every rank replicates the full KV projections (2 * kv_sz).
    const sh4 = try types.Qwen4ShardingPlan.initWithOptions(&mc, 4, 0, .{ .allow_hc_shard = false, .allow_moe_ep = false });
    const est_with_kv = try estimateArenaBytes(MockSource, &src_kv, &mc, sh4, 4, false, false, opts);
    const est_empty = try estimateArenaBytes(MockSource, &src_empty, &mc, sh4, 4, false, false, opts);
    try std.testing.expect(est_with_kv - est_empty >= 2 * kv_sz);
}

test "fitq_common stage slicing partitions embed, layers, and head for PP=2" {
    const MockSource = struct {
        recs: []const RecordMeta,
        pub fn names(_: *const @This()) !ModelNames {
            return .{
                .layers = "model.language_model.layers.",
                .experts = "mlp.experts",
                .embedding = "model.language_model.embed_tokens.weight",
                .head = "lm_head.weight",
            };
        }
        pub fn recordCount(self: *const @This()) usize {
            return self.recs.len;
        }
        pub fn recordMetaAt(self: *const @This(), idx: usize) RecordMeta {
            return self.recs[idx];
        }
        pub fn hasRecord(_: *const @This(), _: []const u8) bool {
            return false;
        }
    };

    const nm = ModelNames{
        .layers = "model.language_model.layers.",
        .experts = "mlp.experts",
        .embedding = "model.language_model.embed_tokens.weight",
        .head = "lm_head.weight",
    };
    const st0 = pp_plan.StageSlice{ .stage_idx = 0, .pp_world = 2, .layer_start = 0, .layer_end = 2, .has_embed = true, .has_head = false };
    const st1 = pp_plan.StageSlice{ .stage_idx = 1, .pp_world = 2, .layer_start = 2, .layer_end = 4, .has_embed = false, .has_head = true };

    try std.testing.expect(recordBelongsToStage(&nm, "model.language_model.embed_tokens.weight", st0));
    try std.testing.expect(!recordBelongsToStage(&nm, "model.language_model.embed_tokens.weight", st1));
    try std.testing.expect(!recordBelongsToStage(&nm, "lm_head.weight", st0));
    try std.testing.expect(recordBelongsToStage(&nm, "lm_head.weight", st1));
    try std.testing.expect(!recordBelongsToStage(&nm, "model.language_model.hyper_connection_mixer.hc_norm.weight", st0));
    try std.testing.expect(recordBelongsToStage(&nm, "model.language_model.hyper_connection_mixer.hc_norm.weight", st1));
    try std.testing.expect(recordBelongsToStage(&nm, "model.language_model.layers.0.mlp.experts.0.gate_up", st0));
    try std.testing.expect(!recordBelongsToStage(&nm, "model.language_model.layers.0.mlp.experts.0.gate_up", st1));
    try std.testing.expect(!recordBelongsToStage(&nm, "model.language_model.layers.3.self_attn.q_proj.weight", st0));
    try std.testing.expect(recordBelongsToStage(&nm, "model.language_model.layers.3.self_attn.q_proj.weight", st1));
    try std.testing.expect(recordBelongsToStage(&nm, "signs.h", st0));
    try std.testing.expect(recordBelongsToStage(&nm, "signs.h", st1));

    var mc = std.mem.zeroes(model_config.ModelConfig);
    mc.arch = .qwen4_moe;
    mc.hidden_size = 512;
    mc.num_hidden_layers = 4;
    mc.full_attention_interval = 4;
    mc.num_attention_heads = 4;
    mc.num_key_value_heads = 2;
    mc.head_dim = 256;
    mc.linear_num_key_heads = 4;
    mc.linear_num_value_heads = 4;
    mc.linear_key_head_dim = 128;
    mc.linear_value_head_dim = 128;
    mc.linear_conv_kernel_dim = 4;
    mc.indexer_head_dim = 128;
    mc.indexer_compress_ratio = 4;
    mc.intermediate_size = 512;
    mc.shared_expert_intermediate_size = 512;
    mc.n_routed_experts = 4;
    mc.num_experts_per_tok = 2;
    mc.vocab_size = 1024;
    mc.hc_count = 4;
    mc.hc_lowrank = 64;
    mc.hi2_rot_in = 128;
    mc.hi2_blk_k = 128;
    mc.quant_format = .fitq;

    const opts = CodecOptions{
        .plain8_code_id = abi.HIX2_FITQ_CODE_V2_PLAIN8,
        .max_rot_in = 128,
        .max_rot_out = 128,
        .scale_is_f32 = true,
    };

    const recs = [_]RecordMeta{
        .{ .name = "model.language_model.embed_tokens.weight", .kind = .plain8, .role = "embedding", .rank = 2, .shape = .{ 1024, 512, 0, 0, 0, 0, 0, 0 }, .payload_bytes = 1024 * 512 },
        .{ .name = "lm_head.weight", .kind = .plain8, .role = "head", .rank = 2, .shape = .{ 1024, 512, 0, 0, 0, 0, 0, 0 }, .payload_bytes = 1024 * 512 },
        .{ .name = "model.language_model.layers.0.mlp.experts.0.gate_up", .kind = .plain8, .role = "experts", .is_expert_role = true, .rank = 2, .shape = .{ 1024, 512, 0, 0, 0, 0, 0, 0 }, .payload_bytes = 4 * 1024 * 1024 },
        .{ .name = "model.language_model.layers.2.mlp.experts.0.gate_up", .kind = .plain8, .role = "experts", .is_expert_role = true, .rank = 2, .shape = .{ 1024, 512, 0, 0, 0, 0, 0, 0 }, .payload_bytes = 8 * 1024 * 1024 },
    };
    const src = MockSource{ .recs = &recs };
    const sh1 = try types.Qwen4ShardingPlan.initWithOptions(&mc, 1, 0, .{ .allow_hc_shard = false, .allow_moe_ep = false });

    const est_full = try estimateArenaBytesStage(MockSource, &src, &mc, sh1, 1, false, false, opts, null);
    const est_st0 = try estimateArenaBytesStage(MockSource, &src, &mc, sh1, 1, false, false, opts, st0);
    const est_st1 = try estimateArenaBytesStage(MockSource, &src, &mc, sh1, 1, false, false, opts, st1);

    try std.testing.expect(est_st0 < est_full);
    try std.testing.expect(est_st1 < est_full);
    // Stage 1 owns the 8 MiB layer-2 tensor while stage 0 owns the 4 MiB layer-0 tensor.
    try std.testing.expect(est_st1 > est_st0 + 3 * 1024 * 1024);

    // host_embed only subtracts embedding VRAM on stage 0 (has_embed = true).
    const st0_dev_emb = try estimateStageWeightsVramBytesFromSource(MockSource, &src, &mc, st0, 1, false, false, opts);
    const st0_host_emb = try estimateStageWeightsVramBytesFromSource(MockSource, &src, &mc, st0, 1, true, false, opts);
    const st1_dev_emb = try estimateStageWeightsVramBytesFromSource(MockSource, &src, &mc, st1, 1, false, false, opts);
    const st1_host_emb = try estimateStageWeightsVramBytesFromSource(MockSource, &src, &mc, st1, 1, true, false, opts);
    try std.testing.expect(st0_host_emb < st0_dev_emb);
    try std.testing.expectEqual(st1_dev_emb, st1_host_emb);

    // load_mtp=true on stage 1 (has_head=true, has_embed=false) adds MTP weights and
    // embedding VRAM when host_embed=false, while host_embed=true subtracts the embedding.
    const st1_mtp_dev_emb = try estimateStageWeightsVramBytesExFromSource(MockSource, &src, &mc, st1, 1, false, false, true, opts);
    const st1_mtp_host_emb = try estimateStageWeightsVramBytesExFromSource(MockSource, &src, &mc, st1, 1, true, false, true, opts);
    try std.testing.expect(st1_mtp_host_emb > st1_host_emb);
    try std.testing.expect(st1_mtp_dev_emb > st1_mtp_host_emb);
}

test "quantizeExactPleShard matches decodeExactDataToF32Alloc bit-for-bit" {
    const a = std.testing.allocator;
    const rows: usize = 5;
    const dim: usize = 128;
    const elems: usize = rows * dim;
    inline for (.{ fitq.ExactDType.BF16, fitq.ExactDType.F16, fitq.ExactDType.F32 }) |dt| {
        const bsz = dt.byteSize();
        const raw = try a.alloc(u8, elems * bsz);
        defer a.free(raw);
        var state: u32 = 0x1357_9BDF;
        for (0..elems) |i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(xorshift32(&state) % 2001)) - 1000)) * 0.003;
            switch (dt) {
                .BF16 => {
                    const bits: u32 = @bitCast(v);
                    std.mem.writeInt(u16, raw[i * 2 ..][0..2], @intCast(bits >> 16), .little);
                },
                .F16 => std.mem.writeInt(u16, raw[i * 2 ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
                .F32 => std.mem.writeInt(u32, raw[i * 4 ..][0..4], @bitCast(v), .little),
                else => unreachable,
            }
        }
        const f32_ref = try fitq.FitqFile.decodeExactDataToF32Alloc(a, dt, raw, elems);
        defer a.free(f32_ref);
        const ref_i8 = try a.alloc(u8, elems);
        defer a.free(ref_i8);
        const ref_sc = try a.alloc(u16, rows);
        defer a.free(ref_sc);
        for (0..rows) |r| {
            ref_sc[r] = quantizeRowI8WithF16Scale(f32_ref[r * dim ..][0..dim], ref_i8[r * dim ..][0..dim]);
        }

        const got_i8 = try a.alloc(u8, elems);
        defer a.free(got_i8);
        const got_sc = try a.alloc(u16, rows);
        defer a.free(got_sc);
        try std.testing.expect(quantizeExactPleShard(dt, raw, rows, dim, got_i8, got_sc));
        try std.testing.expectEqualSlices(u8, ref_i8, got_i8);
        try std.testing.expectEqualSlices(u16, ref_sc, got_sc);
    }
}
