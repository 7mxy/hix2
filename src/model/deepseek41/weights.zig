//! DeepSeek-V4.1 unified weight loader (Metal & RDNA, `HI2 v6.x` & native `MXFP4`/`MXFP8`).
//!
//! Supports both safetensors directories and `.hix2pack` archives, TP (`1/2/4/8` with
//! automatic EP fallback when HI2 `rot_in` prevents intermediate-dim K-sharding),
//! 32x32 tiled -> per-row scale expansion for dense MXFP8, NVMe `F_NOCACHE` LRU expert pool
//! (`MxfpNvmeExpertPool`) on Metal, and 3-tier MoE expert paging (`Ds41MoePager`) on RDNA.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const st_dir_mod = @import("../../loader/safetensors_dir.zig");
const st_write = @import("../../loader/safetensors_write.zig");
const st = @import("../../loader/safetensors.zig");
const util_common = @import("util").common;
const hix2pack = @import("../../loader/hix2pack.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const model_config = @import("../../loader/model_config.zig");
const expert_profile_mod = @import("../../sched/expert_profile.zig");
const ebpf_monitor = @import("../../sched/ebpf_monitor.zig");
const spec = @import("../../spec/spec.zig");
const tokenizer_mod = @import("../../loader/tokenizer.zig");
const ds41_cfg = @import("config.zig");
const engram_mod = @import("engram.zig");
const fitq2_projection = @import("fitq2_projection.zig");
const fitq2_experts = @import("fitq2_experts.zig");
const fitq2_dense = @import("fitq2_dense.zig");
const mtp_mod = @import("mtp.zig");
const ds41_loader = @import("loader.zig");
const trellismx_mod = @import("trellismx.zig");

const SafetensorsDir = st_dir_mod.SafetensorsDir;
const VramArena = arena_mod.VramArena;

pub const EngramLayerWeights = struct {
    pub const Wkv = union(enum) {
        mxfp: mtp_mod.Mxfp8MatrixGpu,
        fitq2: fitq2_projection.Projection,

        pub fn rows(self: Wkv) u32 {
            return switch (self) {
                .mxfp => |matrix| matrix.n_rows,
                .fitq2 => |matrix| matrix.desc.r_total,
            };
        }
    };

    slot: usize,
    embed_head_dim: u32,
    wkv: Wkv,
    qk_weight_va: u64, // float[hc_count, hidden] = f32(q_weight) * f32(k_weight)
    wkv_sharded: bool = false,
    wkv_row_start: u32 = 0,
    wkv_total_rows: u32 = 0,
};

pub const Fitq2EngramLayerPlan = struct {
    slot: usize,
    head_dim: u32,
    q_name: []const u8,
    k_name: []const u8,
    wkv_name: []const u8,
    qk_elements: usize,
    wkv_plan: fitq_loader_common.ResolvedMatrixPlan,

    pub fn resolve(
        src: *const fitq_loader_common.Fitq2Source,
        mc: *const model_config.ModelConfig,
        layout: *const engram_mod.EngramLayout,
        slot: usize,
        tp_world: u32,
        tp_rank: u32,
    ) !Fitq2EngramLayerPlan {
        if (slot >= layout.n_layers or tp_world == 0 or tp_rank >= tp_world) return error.InvalidEngramPlan;
        const layer = layout.layers[slot];
        const hc = @max(mc.hc_count, 4);
        const in_cols = layer.n_hash_cols * layout.head_dim;
        const out_rows = (hc + 1) * mc.hidden_size;

        var name: [64]u8 = undefined;
        const index = src.head.index();
        const q = try index.lookup(try std.fmt.bufPrint(&name, "layers.{d}.engram.q_weight", .{layer.layer_id}), null);
        const k = try index.lookup(try std.fmt.bufPrint(&name, "layers.{d}.engram.k_weight", .{layer.layer_id}), null);
        for ([_]@TypeOf(q){ q, k }) |gate| {
            if (gate.kind != .exact or gate.rank != 2 or gate.shape[0] != hc or gate.shape[1] != mc.hidden_size) {
                return error.InvalidEngramGateShape;
            }
            switch (gate.dtype orelse return error.InvalidEngramGateDtype) {
                .BF16, .F16, .F32 => {},
                else => return error.InvalidEngramGateDtype,
            }
        }
        const wkv = try src.lookupMeta(try std.fmt.bufPrint(&name, "layers.{d}.engram.wkv.weight", .{layer.layer_id}));
        if (wkv.kind != .plain8 or wkv.rank != 2 or wkv.shape[0] != out_rows or wkv.shape[1] != in_cols) {
            return error.InvalidEngramWkvShape;
        }
        if (out_rows % tp_world != 0) return error.InvalidEngramWkvShard;
        const row_count = out_rows / tp_world;
        if (row_count % @max(wkv.rot_out, 1) != 0) return error.InvalidEngramWkvShard;
        const shard: fitq_loader_common.QuantBlobShard = if (tp_world == 1)
            .full
        else
            .{ .row_shard = .{ .row_lo = tp_rank * row_count, .row_count = row_count } };
        const plan = try fitq_loader_common.ResolvedMatrixPlan.resolve(wkv, shard, fitq_loader_common.v2_codec_opts);
        if (plan.needs_reencode_plain8) return error.InvalidEngramWkvShard;
        return .{
            .slot = slot,
            .head_dim = layout.head_dim,
            .q_name = q.name,
            .k_name = k.name,
            .wkv_name = wkv.name,
            .qk_elements = @as(usize, hc) * mc.hidden_size,
            .wkv_plan = plan,
        };
    }

    pub fn arenaBytes(self: *const Fitq2EngramLayerPlan) usize {
        const p = &self.wkv_plan;
        return p.qdataLen() + p.effScaleLen() + p.signInLen() + p.outSignsLen() +
            self.qk_elements * @sizeOf(f32) + @sizeOf(abi.Hix2FitqDesc) + 6 * 256;
    }

    pub fn upload(
        self: *const Fitq2EngramLayerPlan,
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        arena: *VramArena,
        src: *const fitq_loader_common.Fitq2Source,
    ) !EngramLayerWeights {
        const q = try src.decodeToF32Alloc(allocator, self.q_name);
        defer allocator.free(q);
        const k = try src.decodeToF32Alloc(allocator, self.k_name);
        defer allocator.free(k);
        if (q.len != self.qk_elements or k.len != q.len) return error.InvalidEngramGateShape;
        for (q, k) |*qv, kv| qv.* *= kv;
        const qk = try arena.allocUpload(device, std.mem.sliceAsBytes(q), 256);

        var sign_cache = fitq_loader_common.SignCache.init(allocator);
        defer sign_cache.deinit();
        const p = &self.wkv_plan;
        const desc = try fitq_loader_common.uploadMatrixPlan(fitq_loader_common.Fitq2Source, allocator, device, arena, src, &sign_cache, fitq_loader_common.v2_codec_opts, self.wkv_name, p, null);
        const desc_sl = try arena.allocUpload(device, std.mem.asBytes(&desc), 64);
        return .{
            .slot = self.slot,
            .embed_head_dim = self.head_dim,
            .wkv = .{ .fitq2 = .{ .desc = desc, .desc_va = desc_sl.va } },
            .qk_weight_va = qk.va,
            .wkv_sharded = p.r_out != p.n_full,
            .wkv_row_start = p.rowRanges()[0].row_start,
            .wkv_total_rows = p.n_full,
        };
    }
};

pub const LoadOptions = struct {
    allow_no_engram: bool = false,
    tokenizer_path: ?[]const u8 = null,
    speculator_mode: spec.SpeculatorMode = .auto,
    mtp_model_path: ?[]const u8 = null,
    moe_offload_pct: ?u8 = null,
    moe_pool_slots: ?u32 = null,
    kv_reserve_bytes: usize = 16 * 1024 * 1024 * 1024,
    host_embed: bool = false,
    shared_embed_va: u64 = 0,
    shared_embed_is_bf16: bool = false,
    fitq2_stage_prefill: bool = false,
    expert_profile: ?[]const u8 = null,
    expert_profile_save: ?[]const u8 = null,
    fitq2_bank_budget_bytes: usize = 0,
};

fn bf16BytesFitFp16(bytes: []const u8) bool {
    var i: usize = 0;
    while (i + 1 < bytes.len) : (i += 2) {
        const bits = std.mem.readInt(u16, bytes[i..][0..2], .little);
        const mag = bits & 0x7fff;
        // Reject BF16 magnitudes that overflow FP16 (> 65504 / Inf / NaN: mag > 0x477f)
        // or underflow below FP16's smallest nonzero representable subnormal (2^-24: mag < 0x3380).
        if (mag > 0x477f or (mag != 0 and mag < 0x3380)) return false;
    }
    return true;
}

/// Checks whether all BF16 elements fit inside finite FP16 magnitude (<= 65504).
/// Allows tiny < 2^-24 near-zero weights to flush/round safely to FP16 subnormal/zero
/// during RNE conversion (unlocks tiled dense_gemm for compressor/indexer weights).
fn bf16BytesFitFp16Range(bytes: []const u8) bool {
    var i: usize = 0;
    while (i + 1 < bytes.len) : (i += 2) {
        const bits = std.mem.readInt(u16, bytes[i..][0..2], .little);
        const mag = bits & 0x7fff;
        if (mag > 0x477f) return false;
    }
    return true;
}

fn sliceDenseWoAGroup(m: DenseFloatMatrixGpu, g: usize, o_rank: u32, o_grp_in: u32) Ds41Mat {
    const row_bytes: u64 = @as(u64, o_rank) * o_grp_in * 2;
    return .{ .f16_or_bf16 = .{
        .va = m.va + g * row_bytes,
        .rows = o_rank,
        .cols = o_grp_in,
        .is_bf16 = m.is_bf16,
        .fp16_range_safe = m.fp16_range_safe,
    } };
}

pub const QuantMode = enum {
    hi2_v6,
    mxfp4,
    mxfp8,
    mxfp4_mxfp8,
    trellismx,
    /// Native FITQ2 container (packed/plain8 + exact records); see fitq2_dense.zig.
    fitq2,

    pub fn fromModelConfig(mc: *const model_config.ModelConfig) !QuantMode {
        if (mc.quant_format.isHi2V6()) return .hi2_v6;
        return switch (mc.quant_format) {
            .fitq => .fitq2,
            .mxfp4 => .mxfp4,
            .mxfp8 => .mxfp8,
            .mxfp4_mxfp8 => .mxfp4_mxfp8,
            .trellismx => .trellismx,
            else => error.UnsupportedQuantMethod,
        };
    }

    fn legacyExpertFormat(self: QuantMode) ?expert_pager.Ds41ExpertFormat {
        return switch (self) {
            .hi2_v6 => .hi2v6,
            .mxfp4, .mxfp4_mxfp8, .trellismx => .mxfp4,
            .mxfp8 => .mxfp8,
            .fitq2 => null,
        };
    }
};

/// The FITQ2 source of the load running on this thread (set by `loadFromPathEx` for
/// `QuantMode.fitq2`, cleared on return). Lets `loadDs41MatEx` and `measureMatrixFootprint`
/// keep their signatures; every TP rank loads on its own thread.
threadlocal var fitq2_load_src: ?*const fitq_loader_common.Fitq2Source = null;

fn fitq2SliceOf(sl: MatrixSliceSpec) fitq2_dense.Slice {
    return .{ .row_start = sl.row_start, .row_count = sl.row_count, .col_start = sl.col_start, .col_count = sl.col_count };
}

pub const Hi2MatrixGpu = struct {
    desc: abi.Hix2Hi2V6Desc,
    desc_va: u64,
    blob_bytes: usize,
};

pub const MxfpMatrixGpu = struct {
    b_q_va: u64,
    b_sc_va: u64,
    rows: u32,
    cols: u32,
    group_size: u32 = 32,
    scale_mode: u32 = abi.HIX2_MXFP_SCALE_UE8M0_32,

    pub fn toMtpMat(self: MxfpMatrixGpu, is_mxfp4: bool) mtp_mod.Mxfp8MatrixGpu {
        return .{
            .q_va = self.b_q_va,
            .sc_va = self.b_sc_va,
            .n_rows = self.rows,
            .k_cols = self.cols,
            .group_size = self.group_size,
            .is_mxfp4 = is_mxfp4,
            .scale_2d32 = false,
        };
    }
};

pub const DenseFloatMatrixGpu = struct {
    va: u64,
    rows: u32,
    cols: u32,
    is_bf16: bool,
    fp16_range_safe: bool = true,
};

pub const I8BlkMatrixGpu = struct {
    w_i8_va: u64,
    blk_sc_va: u64,
    rows: u32,
    cols: u32,
    blk_k: u32 = 64,
    orig_cols: u32 = 0,
};

pub const Ds41Mat = union(enum) {
    hi2v6: Hi2MatrixGpu,
    mxfp4: MxfpMatrixGpu,
    mxfp8: MxfpMatrixGpu,
    i8_blk: I8BlkMatrixGpu,
    f16_or_bf16: DenseFloatMatrixGpu,
    /// Native FITQ2 packed/plain8 projection (DS4.1 FITQ2 checkpoints; see fitq2_dense.zig).
    fitq2: fitq2_projection.Projection,

    pub fn rows(self: Ds41Mat) u32 {
        return switch (self) {
            .hi2v6 => |m| m.desc.r_total,
            .fitq2 => |m| m.desc.r_total,
            .mxfp4, .mxfp8 => |m| m.rows,
            .i8_blk => |m| m.rows,
            .f16_or_bf16 => |m| m.rows,
        };
    }

    pub fn cols(self: Ds41Mat) u32 {
        return switch (self) {
            .hi2v6 => |m| m.desc.k_cols,
            .fitq2 => |m| m.desc.k_cols,
            .mxfp4, .mxfp8 => |m| m.cols,
            .i8_blk => |m| m.cols,
            .f16_or_bf16 => |m| m.cols,
        };
    }

    pub fn colOff(self: Ds41Mat) u32 {
        return switch (self) {
            .hi2v6 => |m| m.desc.col_off,
            else => 0,
        };
    }
};

pub const Ds41ExpertBank = union(enum) {
    fitq2: fitq2_experts.Bank,
    hi2v6: struct {
        w1_descs_va: u64,
        w3_descs_va: u64,
        w2_descs_va: u64,
        w1_rows_local: u32,
        w1_cols: u32,
        w2_rows: u32,
        w2_cols_local: u32,
        w2_col_off: u32,
        has_blk_scales: bool,
        has_cb3: bool = false,
        has_variable_inter: bool = false,
        n_experts_global: u32,
        n_experts_local: u32,
        is_ep: bool,
        ep_rank: u32,
        ep_world: u32,
        desc0_w1: abi.Hix2Hi2V6Desc,
        desc0_w2: abi.Hix2Hi2V6Desc,
        offloaded: bool,
        moe_all_soa_shfl: bool = false,
        moe_all_w13_coal_ok: bool = false,
        all_soa: bool = false,
        w1_cid_mask: u64 = 0,
        w3_cid_mask: u64 = 0,
        w2_cid_mask: u64 = 0,
    },
    mxfp: struct {
        is_mxfp8: bool,
        w1_q_va: u64,
        w1_sc_va: u64,
        w3_q_va: u64,
        w3_sc_va: u64,
        w2_q_va: u64,
        w2_sc_va: u64,
        w1_rows_local: u32,
        w1_cols: u32,
        w2_rows: u32,
        w2_cols_local: u32,
        w1_q_stride_bytes: u32,
        w1_sc_stride: u32,
        w2_q_stride_bytes: u32,
        w2_sc_stride: u32,
        group_size: u32,
        scale_mode: u32,
        n_experts_global: u32,
        n_experts_local: u32,
        n_vram_slots: u32,
        is_ep: bool,
        ep_rank: u32,
        ep_world: u32,
        offloaded: bool,
        moe_resident: bool = true,
        moe_pool_layer_idx: u32 = 0,
    },
    trellismx: trellismx_mod.TrellisBankGpu,
};

pub const MhcGpu = struct {
    fn_va: u64, // float[24, 4*H]
    base_va: u64, // float[24]
    scale_va: u64, // float[3]
};

pub const CompressorGpu = struct {
    wkv: Ds41Mat,
    wgate: ?Ds41Mat = null,
    norm_va: u64,
    norm_is_bf16: bool,
};

pub const IndexerGpu = struct {
    wq_b: Ds41Mat,
    weights_proj: Ds41Mat,
    wk: ?Ds41Mat = null,
    k_norm_va: u64 = 0,
    k_norm_is_bf16: bool = true,
};

pub const TpShardPlan = struct {
    tp_world: u32,
    tp_rank: u32,
    n_heads_local: u32,
    head_start: u32,
    o_groups_local: u32,
    o_group_start: u32,
    shared_active: bool,
    shared_sharded: bool,
    shared_inter_local: u32,
    shared_inter_start: u32,
    moe_is_ep: bool,
    n_experts_local: u32,
    moe_inter_local: u32,
    moe_inter_start: u32,
    moe_ep_world: u32 = 1,
    moe_ep_rank: u32 = 0,
    moe_tp_world: u32 = 1,
    moe_tp_rank: u32 = 0,
    moe_inter_min: u32 = 0,
    moe_stride_align: u32 = 0,
    moe_inter_total: u32 = 0,
    fitq2_fixed_slice: bool = false,
    head_sharded: bool = false,
    head_vocab_local: u32 = 0,
    head_vocab_offset: u32 = 0,

    // The equal 1152-column halves have no remainder blocks to rotate.
    // Treat them as fixed for bank sizing only. Weight slicing stays unchanged.
    pub fn fitq2PairBankEligible(self: TpShardPlan, pack_loan: bool) bool {
        if (self.tp_world != 4 or self.tp_rank >= 4) return false;
        if (self.moe_tp_world == 2) {
            if (self.fitq2_fixed_slice) return true;
            return pack_loan and self.moe_ep_world == 2 and self.n_experts_local == 192 and
                self.moe_tp_rank == self.tp_rank % 2 and self.moe_ep_rank == self.tp_rank / 2 and
                self.moe_stride_align == 128 and self.moe_inter_total == 2304 and
                self.moe_inter_min == 1152 and self.moe_inter_local == 1152 and
                self.moe_inter_start == self.moe_tp_rank * 1152;
        }
        if (self.moe_tp_world == 4) {
            return self.fitq2_fixed_slice and self.moe_ep_world == 1 and
                self.moe_tp_rank == self.tp_rank and self.n_experts_local == 384 and
                self.moe_inter_total == 2304 and
                self.moe_inter_local == fitq2FixedSlice(self.tp_rank).count and
                self.moe_inter_start == fitq2FixedSlice(self.tp_rank).start;
        }
        return false;
    }
};

pub const MoeExpertSlice = struct {
    start: u32,
    count: u32,
};

/// Generalized rotated `moe_stride_align`-block intermediate slice for hybrid `TPxEP` MoE.
/// Every `ei_loc` partitions `[0..moe_inter_total)` across `moe_tp_world` ranks with zero
/// overlap/gaps, rotating remainder blocks by `(ei_loc * rem_b) % moe_tp_world` so every rank
/// holds balanced total weights and VRAM across experts.
pub fn planMoeExpertSlice(plan: TpShardPlan, ei_loc: u32) MoeExpertSlice {
    if (plan.moe_tp_world <= 1 or plan.fitq2_fixed_slice) {
        return .{ .start = plan.moe_inter_start, .count = plan.moe_inter_local };
    }
    const inter = if (plan.moe_inter_total > 0) plan.moe_inter_total else plan.moe_inter_local * plan.moe_tp_world;
    const align_k = @max(@as(u32, 1), plan.moe_stride_align);
    const n_blocks = inter / align_k;
    const base_b = n_blocks / plan.moe_tp_world;
    const rem_b = n_blocks % plan.moe_tp_world;
    const rot = (ei_loc * rem_b) % plan.moe_tp_world;
    var start_b: u32 = 0;
    var my_b: u32 = base_b;
    for (0..plan.moe_tp_world) |k_u| {
        const k: u32 = @intCast(k_u);
        const b_k = base_b + @as(u32, if (((k + plan.moe_tp_world - rot) % plan.moe_tp_world) < rem_b) 1 else 0);
        if (k < plan.moe_tp_rank) {
            start_b += b_k;
        } else if (k == plan.moe_tp_rank) {
            my_b = b_k;
            break;
        }
    }
    return .{ .start = start_b * align_k, .count = my_b * align_k };
}

pub const Fitq2ExpertPlan = struct {
    gate: fitq_loader_common.ResolvedMatrixPlan,
    up: fitq_loader_common.ResolvedMatrixPlan,
    down: fitq_loader_common.ResolvedMatrixPlan,
};

pub fn fitq2ExpertRecords(src: *const fitq_loader_common.Fitq2Source, mc: *const model_config.ModelConfig, layer: u32, expert: u32) !struct { gate_up: fitq_loader_common.RecordMeta, down: fitq_loader_common.RecordMeta } {
    if (layer >= mc.num_hidden_layers or expert >= mc.n_routed_experts) return error.InvalidFitqExpert;
    var name_buf: [128]u8 = undefined;
    const gate_up = try src.lookupMeta(try std.fmt.bufPrint(&name_buf, "layers.{d}.ffn.experts.{d}.gate_up", .{ layer, expert }));
    const down = try src.lookupMeta(try std.fmt.bufPrint(&name_buf, "layers.{d}.ffn.experts.{d}.down", .{ layer, expert }));
    const inter = mc.intermediate_size;
    const hidden = mc.hidden_size;
    if (inter == 0 or hidden == 0 or gate_up.rank != 2 or down.rank != 2 or
        gate_up.shape[0] != @as(u64, inter) * 2 or gate_up.shape[1] != hidden or
        down.shape[0] != hidden or down.shape[1] != inter)
    {
        return error.InvalidFitqShape;
    }
    return .{ .gate_up = gate_up, .down = down };
}

/// The FITQ2 DS4.1 export stores gate and up as two row ranges in one record.
/// Build native descriptors for the two halves without decoding or requantizing either one.
pub fn planFitq2Expert(src: fitq_loader_common.Fitq2Source, mc: *const model_config.ModelConfig, layer: u32, expert: u32) !Fitq2ExpertPlan {
    const records = try fitq2ExpertRecords(&src, mc, layer, expert);
    const inter = mc.intermediate_size;
    const opts = fitq_loader_common.v2_codec_opts;
    const plan: Fitq2ExpertPlan = .{
        .gate = try fitq_loader_common.ResolvedMatrixPlan.resolve(records.gate_up, .{ .row_shard = .{ .row_lo = 0, .row_count = inter } }, opts),
        .up = try fitq_loader_common.ResolvedMatrixPlan.resolve(records.gate_up, .{ .row_shard = .{ .row_lo = inter, .row_count = inter } }, opts),
        .down = try fitq_loader_common.ResolvedMatrixPlan.resolve(records.down, .full, opts),
    };
    if (plan.gate.needs_reencode_plain8 or plan.up.needs_reencode_plain8 or plan.down.needs_reencode_plain8) {
        return error.UnsupportedFitqExpertRotation;
    }
    return plan;
}

pub const SharedShardMode = enum { exact, padded };

pub fn sharedShardModeFromEnv(m: util.env.Dsv41SharedShardEnv) SharedShardMode {
    return switch (m) {
        .exact => .exact,
        .auto, .padded => .padded,
    };
}

pub fn hi2DescCidMaskBit(d: abi.Hix2Hi2V6Desc) u64 {
    if ((d.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0 or
        (d.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0 or
        d.blk_k != 0 or
        d.uniform_cid >= 63)
    {
        return @as(u64, 1) << 63;
    }
    return @as(u64, 1) << @intCast(d.uniform_cid);
}

pub fn planTpSharding(mc: *const model_config.ModelConfig, tp_world: u32, tp_rank: u32) !TpShardPlan {
    return planTpShardingEx(mc, tp_world, tp_rank, .exact);
}

pub fn planTpShardingEx(
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
    shared_mode: SharedShardMode,
) !TpShardPlan {
    const split = tp_world == 4 and mc.quant_format == .fitq and mc.quant_version == 2 and
        util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_EXPERT_TP4") orelse "0");
    if (split) return planWithTopology(mc, tp_world, tp_rank, shared_mode, false, true);
    if (util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_ASYM_PAIRS") orelse "0"))
        return planWithAsymmetricPairs(mc, tp_world, tp_rank, shared_mode);
    return planWithExpertPairs(mc, tp_world, tp_rank, shared_mode, util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_EXPERT_TP2") orelse "0"));
}

// The outer ranks have dedicated PCIe links. Keep rank zero largest
// for capacity estimation and shard only on whole 128-channel blocks.
pub fn fitq2PairSlice(rank: u32) MoeExpertSlice {
    std.debug.assert(rank < 4);
    const cut: u32 = if (rank < 2) 1280 else 1024;
    return if (rank % 2 == 0)
        .{ .start = 0, .count = cut }
    else
        .{ .start = cut, .count = 2304 - cut };
}

fn planWithAsymmetricPairs(
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
    shared_mode: SharedShardMode,
) !TpShardPlan {
    var plan = try planWithExpertPairs(mc, tp_world, tp_rank, shared_mode, true);
    if (tp_world != 4 or mc.quant_format != .fitq or mc.quant_version != 2) return plan;
    if (mc.intermediate_size != 2304 or mc.n_routed_experts != 384 or
        plan.moe_tp_world != 2 or plan.moe_ep_world != 2 or plan.moe_stride_align != 128)
        return error.UnsupportedTpGeometry;
    const part = fitq2PairSlice(tp_rank);
    plan.fitq2_fixed_slice = true;
    plan.moe_inter_start = part.start;
    plan.moe_inter_local = part.count;
    plan.moe_inter_min = part.count;
    return plan;
}

fn planWithExpertPairs(
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
    shared_mode: SharedShardMode,
    paired: bool,
) !TpShardPlan {
    return planWithTopology(mc, tp_world, tp_rank, shared_mode, paired, false);
}

// Ranks 1 and 2 share host bandwidth on this machine. Keep whole rotation
// blocks on each rank and give the largest slice to rank zero for sizing.
pub fn fitq2FixedSlice(rank: u32) MoeExpertSlice {
    const boundaries = [_]u32{ 0, 640, 1152, 1664, 2304 };
    std.debug.assert(rank < 4);
    return .{ .start = boundaries[rank], .count = boundaries[rank + 1] - boundaries[rank] };
}

fn planWithTopology(
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
    shared_mode: SharedShardMode,
    paired: bool,
    split: bool,
) !TpShardPlan {
    if (tp_world != 1 and tp_world != 2 and tp_world != 4 and tp_world != 8) return error.UnsupportedTpWorld;
    if (tp_rank >= tp_world) return error.InvalidTpRank;
    const o_groups = ds41_cfg.oGroups(mc);
    if ((mc.num_attention_heads % tp_world) != 0 or (o_groups % tp_world) != 0) {
        return error.UnsupportedTpGeometry;
    }

    const n_heads_loc = mc.num_attention_heads / tp_world;
    const o_groups_loc = o_groups / tp_world;
    const quant_align: u32 = if (mc.quant_format.isHi2V6())
        @max(@as(u32, mc.hi2_rot_in), 16)
    else if (mc.quant_format == .fitq and mc.quant_version == 2)
        128 // FITQ2 A8 blocks and the DS4.1 checkpoint's Hadamard rotations.
    else if (mc.quant_format == .trellismx)
        64
    else
        32;

    const sh_quant_align: u32 = if (mc.quant_format == .trellismx) 32 else quant_align;
    const sh_inter: u32 = if (mc.shared_expert_intermediate_size > 0)
        mc.shared_expert_intermediate_size
    else
        mc.intermediate_size;
    const stride_align: u32 = if (mc.hi2_blk_k > 0)
        (sh_quant_align / std.math.gcd(sh_quant_align, mc.hi2_blk_k)) * mc.hi2_blk_k
    else
        sh_quant_align;

    var shared_active = true;
    var shared_sharded = false;
    var shared_inter_loc: u32 = sh_inter;
    var shared_inter_start: u32 = 0;

    if (shared_mode == .padded and tp_world > 1 and (sh_inter % stride_align) == 0) {
        const n_blocks = sh_inter / stride_align;
        if (n_blocks >= tp_world) {
            const base_b = n_blocks / tp_world;
            const rem_b = n_blocks % tp_world;
            const start_b = tp_rank * base_b + @min(tp_rank, rem_b);
            const count_b = base_b + @as(u32, if (tp_rank < rem_b) 1 else 0);
            shared_active = true;
            shared_sharded = true;
            shared_inter_start = start_b * stride_align;
            shared_inter_loc = count_b * stride_align;
        } else {
            const min_chunk = (sh_inter + tp_world - 1) / tp_world;
            const shard_local = std.mem.alignForward(u32, min_chunk, stride_align);
            const active_ranks = (sh_inter + shard_local - 1) / shard_local;
            shared_active = (tp_rank < active_ranks);
            shared_sharded = (active_ranks > 1);
            shared_inter_start = if (shared_active and shared_sharded) tp_rank * shard_local else 0;
            shared_inter_loc = if (shared_active) @min(shard_local, sh_inter - shared_inter_start) else shard_local;
        }
    } else {
        // Pick the largest power-of-two shard count dividing tp_world where shared_inter
        // divides cleanly on quant_align (and hi2_blk_k) boundaries (e.g. 2304 @ tp=8,
        // align=128 -> 2x1152 on ranks 0 & 4 with zero repack).
        var sh_groups: u32 = 1;
        var cand_sh: u32 = tp_world;
        while (cand_sh > 1) : (cand_sh /= 2) {
            if ((tp_world % cand_sh) == 0 and (sh_inter % cand_sh) == 0 and
                ((sh_inter / cand_sh) % sh_quant_align) == 0 and
                (mc.hi2_blk_k == 0 or ((sh_inter / cand_sh) % mc.hi2_blk_k) == 0))
            {
                sh_groups = cand_sh;
                break;
            }
        }
        const sh_stride: u32 = tp_world / sh_groups;
        shared_active = (sh_groups == tp_world) or ((tp_rank % sh_stride) == 0);
        shared_sharded = (sh_groups > 1);
        shared_inter_loc = sh_inter / sh_groups;
        shared_inter_start = if (shared_active and shared_sharded) (tp_rank / sh_stride) * shared_inter_loc else 0;
    }

    const inter = mc.intermediate_size;
    var moe_ep_world: u32 = 1;
    var moe_ep_rank: u32 = 0;
    var moe_tp_world: u32 = 1;
    var moe_tp_rank: u32 = 0;
    var moe_inter_local: u32 = inter;
    var moe_inter_min: u32 = inter;
    var moe_inter_start: u32 = 0;
    var moe_is_ep: bool = false;
    var n_experts_local: u32 = mc.n_routed_experts;

    const fixed = split and tp_world == 4 and mc.quant_format == .fitq and mc.quant_version == 2;
    if (fixed) {
        if (inter != 2304 or stride_align != 128 or mc.n_routed_experts != 384) return error.UnsupportedTpGeometry;
        moe_tp_world = 4;
        moe_ep_world = 1;
    } else if (mc.quant_format == .fitq and tp_world == 4 and mc.quant_version == 2 and
        (paired or ((inter % 256) == 0 and (mc.n_routed_experts % 2) == 0)))
    {
        if (inter == 0 or inter % 256 != 0 or mc.n_routed_experts % 2 != 0) return error.UnsupportedTpGeometry;
        // Paired TP=4 (2x2 hybrid TPxEP): pairs share the same 192 half-width (1152-col)
        // experts across independent PCIe links, halving cold-expert staging bytes and
        // doubling effective PCIe bandwidth during decode.
        moe_tp_world = 2;
        moe_ep_world = 2;
    } else if (mc.quant_format.isHi2V6() and mc.hi2_blk_k == 0 and tp_world >= 4 and (inter % stride_align) == 0) {
        const n_blocks = inter / stride_align;
        var cand_tp: u32 = @min(tp_world, @as(u32, 4));
        while (cand_tp > 1) : (cand_tp /= 2) {
            const cand_ep = tp_world / cand_tp;
            if ((tp_world % cand_tp) == 0 and n_blocks >= cand_tp and (mc.n_routed_experts % cand_ep) == 0) {
                moe_tp_world = cand_tp;
                moe_ep_world = cand_ep;
                break;
            }
        }
    }
    if (moe_tp_world > 1) {
        moe_ep_rank = tp_rank / moe_tp_world;
        moe_tp_rank = tp_rank % moe_tp_world;
        moe_is_ep = (moe_ep_world > 1);
        n_experts_local = mc.n_routed_experts / moe_ep_world;
        const n_blocks = inter / stride_align;
        if (mc.quant_format == .fitq and inter % (2 * stride_align) != 0) return error.UnsupportedTpGeometry;
        const base_b = n_blocks / moe_tp_world;
        const rem_b = n_blocks % moe_tp_world;
        moe_inter_min = base_b * stride_align;
        moe_inter_local = (base_b + @as(u32, if (rem_b > 0) 1 else 0)) * stride_align;
        moe_inter_start = if (rem_b == 0) moe_tp_rank * moe_inter_local else 0;
        if (fixed) {
            const part = fitq2FixedSlice(tp_rank);
            moe_inter_start = part.start;
            moe_inter_local = part.count;
            moe_inter_min = part.count;
        }
    } else {
        const moe_ep_ok = (tp_world > 1) and ((mc.n_routed_experts % tp_world) == 0);
        const moe_tp_ok = (tp_world == 1) or
            (!moe_ep_ok and (inter % tp_world) == 0 and ((inter / tp_world) % quant_align) == 0 and
                (mc.hi2_blk_k == 0 or ((inter / tp_world) % mc.hi2_blk_k) == 0));
        if (!moe_ep_ok and !moe_tp_ok) {
            return error.UnsupportedTpGeometry;
        }
        moe_is_ep = !moe_tp_ok;
        moe_ep_world = if (moe_is_ep) tp_world else 1;
        moe_ep_rank = if (moe_is_ep) tp_rank else 0;
        moe_tp_world = if (moe_tp_ok) tp_world else 1;
        moe_tp_rank = if (moe_tp_ok) tp_rank else 0;
        n_experts_local = if (moe_tp_ok) mc.n_routed_experts else (mc.n_routed_experts / tp_world);
        moe_inter_local = if (moe_tp_ok) (inter / tp_world) else inter;
        moe_inter_min = moe_inter_local;
        moe_inter_start = if (moe_tp_ok) (tp_rank * (inter / tp_world)) else 0;
    }

    const head_sharded = (tp_world > 1 and (mc.vocab_size % tp_world) == 0 and (mc.vocab_size / tp_world) >= 256);
    const head_vocab_local: u32 = if (head_sharded) mc.vocab_size / tp_world else if (tp_rank == 0) mc.vocab_size else 0;
    const head_vocab_offset: u32 = if (head_sharded) tp_rank * head_vocab_local else 0;

    return .{
        .tp_world = tp_world,
        .tp_rank = tp_rank,
        .n_heads_local = n_heads_loc,
        .head_start = tp_rank * n_heads_loc,
        .o_groups_local = o_groups_loc,
        .o_group_start = tp_rank * o_groups_loc,
        .shared_active = shared_active,
        .shared_sharded = shared_sharded,
        .shared_inter_local = shared_inter_loc,
        .shared_inter_start = shared_inter_start,
        .moe_is_ep = moe_is_ep,
        .n_experts_local = n_experts_local,
        .moe_inter_local = moe_inter_local,
        .moe_inter_start = moe_inter_start,
        .moe_ep_world = moe_ep_world,
        .moe_ep_rank = moe_ep_rank,
        .moe_tp_world = moe_tp_world,
        .moe_tp_rank = moe_tp_rank,
        .moe_inter_min = moe_inter_min,
        .moe_stride_align = stride_align,
        .moe_inter_total = inter,
        .fitq2_fixed_slice = fixed,
        .head_sharded = head_sharded,
        .head_vocab_local = head_vocab_local,
        .head_vocab_offset = head_vocab_offset,
    };
}

pub const WoAMxfpContigGpu = struct {
    q_va: u64,
    sc_va: u64,
    group_n: u32,
    group_k: u32,
    q_stride: u32,
    sc_stride: u32,
    scale_mode: u32,
};

pub const LayerWeights = struct {
    arena: VramArena,
    hc_attn: MhcGpu,
    hc_ffn: MhcGpu,
    attn_norm_va: u64,
    attn_norm_is_bf16: bool,
    wq_a: Ds41Mat,
    q_norm_va: u64,
    q_norm_is_bf16: bool,
    wq_b: Ds41Mat,
    wkv: Ds41Mat,
    kv_norm_va: u64,
    kv_norm_is_bf16: bool,
    wo_a_groups: []Ds41Mat,
    wo_a_descs_va: u64, // Hix2Hi2V6Desc[o_groups_local] when quant_mode == .hi2_v6
    wo_a_mxfp: ?WoAMxfpContigGpu = null,
    wo_b: Ds41Mat,
    attn_sink_va: u64, // float[num_attention_heads]
    compressor: ?CompressorGpu = null,
    indexer: ?IndexerGpu = null,

    ffn_norm_va: u64,
    ffn_norm_is_bf16: bool,
    gate_w_va: u64,
    gate_w_is_bf16: bool,
    gate_i8_va: u64 = 0,
    gate_sc_va: u64 = 0,
    gate_bias_va: u64,
    shared_w1: ?Ds41Mat = null,
    shared_w3: ?Ds41Mat = null,
    shared_w13_descs_va: u64 = 0, // Hix2Hi2V6Desc[2] when shared_active and quant_mode == .hi2_v6
    shared_w2: ?Ds41Mat = null,
    shared_w13_has_cb3: bool = false,
    moe_all_soa_shfl: bool = false,
    moe_all_w13_coal_ok: bool = false,
    experts: Ds41ExpertBank,
    compress_ratio: u32,
    kv_source_slot: ?usize,
    index_source_slot: ?usize,
    is_kv_source: bool,
    is_index_source: bool,
    engram: ?EngramLayerWeights = null,
};

pub const MxfpNvmeExpertPool = struct {
    pub const TensorSliceLoc = struct {
        fd_idx: u32 = 0,
        offset: u64 = 0,
    };
    pub const ExpertLoc = struct {
        w1_q: TensorSliceLoc = .{},
        w1_sc: TensorSliceLoc = .{},
        w3_q: TensorSliceLoc = .{},
        w3_sc: TensorSliceLoc = .{},
        w2_q: TensorSliceLoc = .{},
        w2_sc: TensorSliceLoc = .{},
    };
    pub const SlotEntry = struct {
        layer_idx: u32 = std.math.maxInt(u32),
        eid: u32 = 0,
        ref_bit: bool = false,
        pinned_gen: u64 = 0,
    };
    const FetchJob = struct {
        slot: u32,
        loc: ExpertLoc,
    };

    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: VramArena,
    pool_slots: u32,
    n_offloaded_layers: u32,
    n_experts: u32,
    w13_q_bytes: usize,
    w13_sc_bytes: usize,
    w2_q_bytes: usize,
    w2_sc_bytes: usize,
    w1_q_s: arena_mod.VramSlice,
    w1_sc_s: arena_mod.VramSlice,
    w3_q_s: arena_mod.VramSlice,
    w3_sc_s: arena_mod.VramSlice,
    w2_q_s: arena_mod.VramSlice,
    w2_sc_s: arena_mod.VramSlice,
    w13_weight_stride: u32,
    w13_scales_stride: u32,
    w2_weight_stride: u32,
    w2_scales_stride: u32,

    fd_map: std.StringHashMap(u32),
    fds: std.ArrayList(st.Fd),
    locs: []ExpertLoc,
    entries: []SlotEntry,
    key_to_slot: std.AutoHashMap(u64, u32),
    clock_hand: usize = 0,
    gen: u64 = 1,
    hits: u64 = 0,
    misses: u64 = 0,
    bytes_read: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        n_offloaded_layers: u32,
        n_experts: u32,
        inter_dim: u32,
        hidden_dim: u32,
        is_mxfp4: bool,
        pool_slots: u32,
    ) !MxfpNvmeExpertPool {
        if (pool_slots == 0 or n_offloaded_layers == 0 or n_experts == 0) return error.InvalidArgs;
        const w13_q_bytes: usize = if (is_mxfp4) @as(usize, inter_dim) * (hidden_dim / 2) else @as(usize, inter_dim) * hidden_dim;
        const w13_sc_bytes: usize = @as(usize, inter_dim) * (hidden_dim / 32);
        const w2_q_bytes: usize = if (is_mxfp4) @as(usize, hidden_dim) * (inter_dim / 2) else @as(usize, hidden_dim) * inter_dim;
        const w2_sc_bytes: usize = @as(usize, hidden_dim) * (inter_dim / 32);
        const slots_usize: usize = pool_slots;
        const total_bytes = slots_usize * (w13_q_bytes * 2 + w13_sc_bytes * 2 + w2_q_bytes + w2_sc_bytes) + 64 * 1024;

        var arena = try VramArena.init(device, 0, total_bytes, mem_kind);
        errdefer arena.deinit(device);

        const w1_q_s = try arena.alloc(slots_usize * w13_q_bytes, 256);
        const w1_sc_s = try arena.alloc(slots_usize * w13_sc_bytes, 256);
        const w3_q_s = try arena.alloc(slots_usize * w13_q_bytes, 256);
        const w3_sc_s = try arena.alloc(slots_usize * w13_sc_bytes, 256);
        const w2_q_s = try arena.alloc(slots_usize * w2_q_bytes, 256);
        const w2_sc_s = try arena.alloc(slots_usize * w2_sc_bytes, 256);

        const locs = try allocator.alloc(ExpertLoc, @as(usize, n_offloaded_layers) * n_experts);
        errdefer allocator.free(locs);
        @memset(locs, .{});

        const entries = try allocator.alloc(SlotEntry, slots_usize);
        errdefer allocator.free(entries);
        @memset(entries, .{});

        var key_to_slot = std.AutoHashMap(u64, u32).init(allocator);
        errdefer key_to_slot.deinit();
        try key_to_slot.ensureTotalCapacity(pool_slots);

        return .{
            .allocator = allocator,
            .device = device,
            .arena = arena,
            .pool_slots = pool_slots,
            .n_offloaded_layers = n_offloaded_layers,
            .n_experts = n_experts,
            .w13_q_bytes = w13_q_bytes,
            .w13_sc_bytes = w13_sc_bytes,
            .w2_q_bytes = w2_q_bytes,
            .w2_sc_bytes = w2_sc_bytes,
            .w1_q_s = w1_q_s,
            .w1_sc_s = w1_sc_s,
            .w3_q_s = w3_q_s,
            .w3_sc_s = w3_sc_s,
            .w2_q_s = w2_q_s,
            .w2_sc_s = w2_sc_s,
            .w13_weight_stride = @intCast(w13_q_bytes / 4),
            .w13_scales_stride = @intCast(w13_sc_bytes),
            .w2_weight_stride = @intCast(w2_q_bytes / 4),
            .w2_scales_stride = @intCast(w2_sc_bytes),
            .fd_map = std.StringHashMap(u32).init(allocator),
            .fds = .empty,
            .locs = locs,
            .entries = entries,
            .key_to_slot = key_to_slot,
        };
    }

    pub fn deinit(self: *MxfpNvmeExpertPool) void {
        self.key_to_slot.deinit();
        self.allocator.free(self.entries);
        self.allocator.free(self.locs);
        for (self.fds.items) |fd| engram_mod.closeNvmeFd(fd);
        self.fds.deinit(self.allocator);
        var it = self.fd_map.keyIterator();
        while (it.next()) |kp| self.allocator.free(kp.*);
        self.fd_map.deinit();
        self.arena.deinit(self.device);
    }

    fn getOrOpenFdIdx(self: *MxfpNvmeExpertPool, shard_path: []const u8) !u32 {
        if (self.fd_map.get(shard_path)) |idx| return idx;
        const fd = try engram_mod.openNvmeFd(shard_path, true);
        errdefer engram_mod.closeNvmeFd(fd);
        const dup = try self.allocator.dupe(u8, shard_path);
        errdefer self.allocator.free(dup);
        const idx: u32 = @intCast(self.fds.items.len);
        try self.fds.append(self.allocator, fd);
        try self.fd_map.put(dup, idx);
        return idx;
    }

    pub fn registerExpertLoc(
        self: *MxfpNvmeExpertPool,
        pool_layer_idx: u32,
        eid: u32,
        w1_q: *const SafetensorsDir.TensorLocation,
        w1_sc: *const SafetensorsDir.TensorLocation,
        w3_q: *const SafetensorsDir.TensorLocation,
        w3_sc: *const SafetensorsDir.TensorLocation,
        w2_q: *const SafetensorsDir.TensorLocation,
        w2_sc: *const SafetensorsDir.TensorLocation,
    ) !void {
        if (w1_q.byte_len != self.w13_q_bytes or w1_sc.byte_len != self.w13_sc_bytes or
            w3_q.byte_len != self.w13_q_bytes or w3_sc.byte_len != self.w13_sc_bytes or
            w2_q.byte_len != self.w2_q_bytes or w2_sc.byte_len != self.w2_sc_bytes)
        {
            return error.InvalidWeightShape;
        }
        const idx = @as(usize, pool_layer_idx) * self.n_experts + eid;
        self.locs[idx] = .{
            .w1_q = .{ .fd_idx = try self.getOrOpenFdIdx(w1_q.shard_path), .offset = w1_q.file_offset },
            .w1_sc = .{ .fd_idx = try self.getOrOpenFdIdx(w1_sc.shard_path), .offset = w1_sc.file_offset },
            .w3_q = .{ .fd_idx = try self.getOrOpenFdIdx(w3_q.shard_path), .offset = w3_q.file_offset },
            .w3_sc = .{ .fd_idx = try self.getOrOpenFdIdx(w3_sc.shard_path), .offset = w3_sc.file_offset },
            .w2_q = .{ .fd_idx = try self.getOrOpenFdIdx(w2_q.shard_path), .offset = w2_q.file_offset },
            .w2_sc = .{ .fd_idx = try self.getOrOpenFdIdx(w2_sc.shard_path), .offset = w2_sc.file_offset },
        };
    }

    fn keyFor(layer_idx: u32, eid: u32) u64 {
        return (@as(u64, layer_idx) << 32) | eid;
    }

    fn allocVictimSlot(self: *MxfpNvmeExpertPool) !u32 {
        var scanned: usize = 0;
        const limit = self.entries.len * 2 + 4;
        while (scanned < limit) : (scanned += 1) {
            const s = self.clock_hand;
            self.clock_hand = (self.clock_hand + 1) % self.entries.len;
            const e = &self.entries[s];
            if (e.pinned_gen == self.gen) continue;
            if (e.ref_bit) {
                e.ref_bit = false;
                continue;
            }
            if (e.layer_idx != std.math.maxInt(u32)) {
                _ = self.key_to_slot.remove(keyFor(e.layer_idx, e.eid));
            }
            return @intCast(s);
        }
        return error.ExpertPoolExhausted;
    }

    fn loadJobSlices(self: *MxfpNvmeExpertPool, job: FetchJob, bounce_opt: ?[]u8) !void {
        const s: usize = job.slot;
        const pieces = [6]struct { slice: arena_mod.VramSlice, len: usize, loc: TensorSliceLoc }{
            .{ .slice = self.w1_q_s, .len = self.w13_q_bytes, .loc = job.loc.w1_q },
            .{ .slice = self.w1_sc_s, .len = self.w13_sc_bytes, .loc = job.loc.w1_sc },
            .{ .slice = self.w3_q_s, .len = self.w13_q_bytes, .loc = job.loc.w3_q },
            .{ .slice = self.w3_sc_s, .len = self.w13_sc_bytes, .loc = job.loc.w3_sc },
            .{ .slice = self.w2_q_s, .len = self.w2_q_bytes, .loc = job.loc.w2_q },
            .{ .slice = self.w2_sc_s, .len = self.w2_sc_bytes, .loc = job.loc.w2_sc },
        };
        const fd_items = self.fds.items;
        if (self.arena.buf.host_ptr) |hp| {
            for (pieces) |p| {
                const off = p.slice.offset + s * p.len;
                try engram_mod.preadExact(fd_items[p.loc.fd_idx], hp[off .. off + p.len], p.loc.offset);
            }
        } else {
            const b = bounce_opt.?;
            for (pieces) |p| {
                const dst = b[0..p.len];
                try engram_mod.preadExact(fd_items[p.loc.fd_idx], dst, p.loc.offset);
                try self.arena.copyIn(self.device, .{ .va = p.slice.va + s * p.len, .offset = p.slice.offset + s * p.len, .size = p.len }, dst);
            }
        }
    }

    const WorkerCtx = struct {
        pool: *MxfpNvmeExpertPool,
        jobs: []const FetchJob,
        next_idx: std.atomic.Value(usize),
        err: ?anyerror = null,
        err_lock: std.atomic.Mutex = .unlocked,

        fn run(ctx: *WorkerCtx) void {
            while (true) {
                const ji = ctx.next_idx.fetchAdd(1, .monotonic);
                if (ji >= ctx.jobs.len) break;
                ctx.pool.loadJobSlices(ctx.jobs[ji], null) catch |e| {
                    while (!ctx.err_lock.tryLock()) {}
                    if (ctx.err == null) ctx.err = e;
                    ctx.err_lock.unlock();
                    return;
                };
            }
        }
    };

    pub fn prepareBatchSlotMap(
        self: *MxfpNvmeExpertPool,
        pool_layer_idx: u32,
        raw_eids: []const i32,
        eid_map_out: []i32,
    ) !void {
        if (eid_map_out.len < self.n_experts) return error.LengthMismatch;
        self.gen += 1;
        const eid_to_slot = eid_map_out[0..self.n_experts];
        @memset(eid_to_slot, -1);

        var stack_miss: [512]u32 = undefined;
        var miss_heap: std.ArrayList(u32) = .empty;
        defer miss_heap.deinit(self.allocator);
        var miss_count: usize = 0;

        for (raw_eids) |raw_eid| {
            const eid: u32 = @intCast(@mod(raw_eid, @as(i32, @intCast(self.n_experts))));
            if (eid_to_slot[eid] != -1) continue;
            if (self.key_to_slot.get(keyFor(pool_layer_idx, eid))) |slot| {
                self.entries[slot].ref_bit = true;
                self.entries[slot].pinned_gen = self.gen;
                eid_to_slot[eid] = @intCast(slot);
                self.hits += 1;
            } else {
                eid_to_slot[eid] = -2;
                if (miss_count < stack_miss.len) {
                    stack_miss[miss_count] = eid;
                } else {
                    if (miss_count == stack_miss.len) {
                        try miss_heap.appendSlice(self.allocator, stack_miss[0..]);
                    }
                    try miss_heap.append(self.allocator, eid);
                }
                miss_count += 1;
            }
        }

        const missing_eids: []const u32 = if (miss_count <= stack_miss.len) stack_miss[0..miss_count] else miss_heap.items;
        if (missing_eids.len > 0) {
            const jobs = try self.allocator.alloc(FetchJob, missing_eids.len);
            defer self.allocator.free(jobs);
            const PendingEntry = struct { eid: u32, slot: u32 };
            const pending = try self.allocator.alloc(PendingEntry, missing_eids.len);
            defer self.allocator.free(pending);
            var allocated_n: usize = 0;
            var committed = false;
            errdefer if (!committed) {
                for (pending[0..allocated_n]) |p| {
                    self.entries[p.slot] = .{};
                }
            };
            const loc_base = @as(usize, pool_layer_idx) * self.n_experts;
            for (missing_eids, 0..) |eid, ji| {
                const slot = try self.allocVictimSlot();
                // Pin and reserve slot while loading slices without publishing to key_to_slot yet.
                self.entries[slot] = .{
                    .layer_idx = std.math.maxInt(u32),
                    .eid = 0,
                    .ref_bit = false,
                    .pinned_gen = self.gen,
                };
                pending[ji] = .{ .eid = eid, .slot = slot };
                allocated_n = ji + 1;
                eid_to_slot[eid] = @intCast(slot);
                jobs[ji] = .{ .slot = slot, .loc = self.locs[loc_base + eid] };
            }

            if (self.arena.buf.host_ptr != null and jobs.len >= 4) {
                const n_workers: usize = @min(jobs.len, 8);
                var ctx = WorkerCtx{
                    .pool = self,
                    .jobs = jobs,
                    .next_idx = std.atomic.Value(usize).init(0),
                };
                var threads: [8]?std.Thread = @splat(null);
                for (0..n_workers) |wi| {
                    threads[wi] = std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx}) catch null;
                    if (threads[wi] == null) break;
                }
                var any_spawned = false;
                for (threads[0..n_workers]) |t_opt| {
                    if (t_opt) |_| {
                        any_spawned = true;
                    }
                }
                if (!any_spawned) {
                    WorkerCtx.run(&ctx);
                } else {
                    for (threads[0..n_workers]) |t_opt| {
                        if (t_opt) |t| t.join();
                    }
                }
                if (ctx.err) |e| return e;
            } else {
                const max_piece = @max(self.w13_q_bytes, self.w2_q_bytes);
                const bounce: ?[]u8 = if (self.arena.buf.host_ptr == null) try self.allocator.alloc(u8, max_piece) else null;
                defer if (bounce) |b| self.allocator.free(b);
                for (jobs) |job| try self.loadJobSlices(job, bounce);
            }
            try self.key_to_slot.ensureUnusedCapacity(@intCast(pending.len));
            for (pending) |p| {
                self.key_to_slot.putAssumeCapacity(keyFor(pool_layer_idx, p.eid), p.slot);
                self.entries[p.slot] = .{
                    .layer_idx = pool_layer_idx,
                    .eid = p.eid,
                    .ref_bit = true,
                    .pinned_gen = self.gen,
                };
            }
            committed = true;
            const per_exp = self.w13_q_bytes * 2 + self.w13_sc_bytes * 2 + self.w2_q_bytes + self.w2_sc_bytes;
            self.misses += jobs.len;
            self.bytes_read += jobs.len * per_exp;
        }
    }

    pub fn prepareBatchSlots(
        self: *MxfpNvmeExpertPool,
        pool_layer_idx: u32,
        raw_eids: []const i32,
        mapped_eids: []i32,
    ) !void {
        if (raw_eids.len != mapped_eids.len) return error.LengthMismatch;
        var stack_map: [1024]i32 = undefined;
        const heap_map: ?[]i32 = if (self.n_experts > stack_map.len)
            try self.allocator.alloc(i32, self.n_experts)
        else
            null;
        defer if (heap_map) |hm| self.allocator.free(hm);
        const eid_to_slot: []i32 = if (heap_map) |hm| hm else stack_map[0..self.n_experts];
        try self.prepareBatchSlotMap(pool_layer_idx, raw_eids, eid_to_slot);

        for (raw_eids, mapped_eids) |raw_eid, *dst| {
            const eid: u32 = @intCast(@mod(raw_eid, @as(i32, @intCast(self.n_experts))));
            dst.* = eid_to_slot[eid];
        }
    }
};

pub const DeepSeek41Weights = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mc: model_config.ModelConfig,
    quant_mode: QuantMode,
    tp_plan: TpShardPlan,
    globals_arena: VramArena,
    embed_host_arena: ?VramArena = null,
    host_embed: bool = false,
    host_embed_mlocked: bool = false,
    embed_va: u64,
    embed_is_bf16: bool,
    head_va: u64,
    head_is_bf16: bool,
    norm_va: u64,
    norm_is_bf16: bool,
    layers: []LayerWeights,
    moe_pool: ?*MxfpNvmeExpertPool = null,
    has_offloaded_moe: bool = false,
    engram: ?engram_mod.EngramRuntimeData = null,
    fitq2_pager: ?*expert_pager.MoeExpertPager = null,
    fitq2_copy_queue: ?hal.QueueHandle = null,
    fitq2_vram_slots_per_layer: u32 = 0,
    fitq2_expert_perms: [][]u32 = &.{},
    /// Weighted counts for the first `KvLoan.max_pages` cold experts per layer (in local order)
    /// used for profile-weighted `KvLoan.Plan.initWeighted` when no env override is set.
    fitq2_kv_cold_weights: ?[40][fitq2_experts.KvLoan.max_pages]u64 = null,
    mtp: ?mtp_mod.MtpWeights = null,
    expert_pager: ?*expert_pager.Ds41MoePager = null,
    total_vram_bytes: u64,

    pub fn deinit(self: *DeepSeek41Weights) void {
        if (self.mtp) |*m| m.deinit();
        if (self.engram) |*e| e.deinit();
        if (self.moe_pool) |p| {
            p.deinit();
            self.allocator.destroy(p);
        }
        if (self.expert_pager) |ep| {
            ep.deinit();
            self.allocator.destroy(ep);
        }
        if (self.fitq2_pager) |pager| {
            pager.deinit();
            self.allocator.destroy(pager);
        }
        if (self.fitq2_expert_perms.len > 0) {
            for (self.fitq2_expert_perms) |p| self.allocator.free(p);
            self.allocator.free(self.fitq2_expert_perms);
        }
        if (self.fitq2_copy_queue) |queue| self.device.destroyQueue(queue);
        for (self.layers) |*lay| {
            if (lay.experts == .fitq2) lay.experts.fitq2.deinitCpuTailHostMeta(self.allocator);
            self.allocator.free(lay.wo_a_groups);
            lay.arena.deinit(self.device);
        }
        self.allocator.free(self.layers);
        if (self.embed_host_arena) |*eha| {
            if (self.host_embed_mlocked) {
                if (eha.buf.host_ptr) |hp| ebpf_monitor.tryMunlockRange(@intFromPtr(hp), eha.buf.size);
                self.host_embed_mlocked = false;
            }
            eha.deinit(self.device);
        }
        self.globals_arena.deinit(self.device);
    }
};

// ---------------------------------------------------------------------------
// Unified Safetensors / .hix2pack Tensor Access
// ---------------------------------------------------------------------------

pub const TensorSource = union(enum) {
    dir: *SafetensorsDir,
    pack: *hix2pack.Hix2PackStream,
};

const TensorMeta = struct {
    dtype: st.DType,
    ndim: u8,
    shape: [8]usize,
    byte_len: usize,

    fn shapeSlice(self: *const TensorMeta) []const usize {
        return self.shape[0..self.ndim];
    }

    fn numel(self: *const TensorMeta) usize {
        if (self.ndim == 0) return 0;
        var acc: usize = 1;
        for (self.shapeSlice()) |d| acc *= d;
        return acc;
    }
};

const TensorView = struct {
    allocator: std.mem.Allocator,
    meta: TensorMeta,
    bytes: []const u8,
    owned_buf: ?[]align(64) u8 = null,

    fn deinit(self: *TensorView) void {
        if (self.owned_buf) |b| self.allocator.free(b);
    }
};

fn getTensorMeta(src: TensorSource, name: []const u8) !?TensorMeta {
    switch (src) {
        .dir => |dir| {
            const res = (try dir.getTensor(name)) orelse return null;
            return .{
                .dtype = res.meta.dtype,
                .ndim = res.meta.ndim,
                .shape = res.meta.shape,
                .byte_len = res.bytes.len,
            };
        },
        .pack => |pack| {
            const e = pack.getEntry(name) orelse return null;
            return .{
                .dtype = e.dtype,
                .ndim = e.ndim,
                .shape = e.shape,
                .byte_len = @intCast(e.byte_len),
            };
        },
    }
}

fn getTensorView(allocator: std.mem.Allocator, src: TensorSource, name: []const u8) !?TensorView {
    switch (src) {
        .dir => |dir| {
            const res = (try dir.getTensor(name)) orelse return null;
            st.SafetensorsFile.adviseWillNeed(res.bytes);
            return .{
                .allocator = allocator,
                .meta = .{
                    .dtype = res.meta.dtype,
                    .ndim = res.meta.ndim,
                    .shape = res.meta.shape,
                    .byte_len = res.bytes.len,
                },
                .bytes = res.bytes,
            };
        },
        .pack => |pack| {
            const e = pack.getEntry(name) orelse return null;
            const buf = try pack.readEntryAllocDropCache(allocator, name);
            return .{
                .allocator = allocator,
                .meta = .{
                    .dtype = e.dtype,
                    .ndim = e.ndim,
                    .shape = e.shape,
                    .byte_len = buf.len,
                },
                .bytes = buf,
                .owned_buf = buf,
            };
        },
    }
}

fn reqTensorView(allocator: std.mem.Allocator, src: TensorSource, name: []const u8) !TensorView {
    return (try getTensorView(allocator, src, name)) orelse return error.MissingTensor;
}

fn releaseSourceCache(src: TensorSource) void {
    switch (src) {
        .dir => |dir| dir.releaseShards(),
        .pack => {},
    }
}

fn convertF32BytesToF16BytesAlloc(allocator: std.mem.Allocator, bytes: []const u8) ![]u8 {
    if ((bytes.len % 4) != 0) return error.LengthMismatch;
    const n = bytes.len / 4;
    const out = try allocator.alloc(u8, n * 2);
    for (0..n) |i| {
        const bits = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
        const f: f32 = @bitCast(bits);
        const h: f16 = @floatCast(f);
        std.mem.writeInt(u16, out[i * 2 ..][0..2], @bitCast(h), .little);
    }
    return out;
}

fn uploadDenseConvertedF32(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    tv: TensorView,
) !u64 {
    const n = tv.meta.numel();
    switch (tv.meta.dtype) {
        .f32 => {
            const s = try arena.allocUpload(device, tv.bytes, 256);
            return s.va;
        },
        .f16 => {
            const tmp = try allocator.alloc(f32, n);
            defer allocator.free(tmp);
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, tv.bytes[i * 2 ..][0..2], .little);
                tmp[i] = @floatCast(@as(f16, @bitCast(bits)));
            }
            const s = try arena.allocUpload(device, std.mem.sliceAsBytes(tmp), 256);
            return s.va;
        },
        .bf16 => {
            const tmp = try allocator.alloc(f32, n);
            defer allocator.free(tmp);
            for (0..n) |i| {
                const bits: u32 = @as(u32, std.mem.readInt(u16, tv.bytes[i * 2 ..][0..2], .little)) << 16;
                tmp[i] = @bitCast(bits);
            }
            const s = try arena.allocUpload(device, std.mem.sliceAsBytes(tmp), 256);
            return s.va;
        },
        else => return error.UnsupportedDType,
    }
}

fn convertBf16ToFp16Bytes(allocator: std.mem.Allocator, bf16_bytes: []const u8) ![]u8 {
    if ((bf16_bytes.len & 1) != 0) return error.InvalidWeightShape;
    const out = try allocator.alloc(u8, bf16_bytes.len);
    var i: usize = 0;
    while (i + 1 < bf16_bytes.len) : (i += 2) {
        const bits = std.mem.readInt(u16, bf16_bytes[i..][0..2], .little);
        const f: f32 = @bitCast(@as(u32, bits) << 16);
        const h: f16 = @floatCast(f);
        std.mem.writeInt(u16, out[i..][0..2], @bitCast(h), .little);
    }
    return out;
}

const UploadedTensor = struct { va: u64, is_bf16: bool };

fn uploadNormF16OrBf16(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    tv: TensorView,
) !UploadedTensor {
    if (tv.meta.dtype == .f32) {
        const f16_bytes = try convertF32BytesToF16BytesAlloc(allocator, tv.bytes);
        defer allocator.free(f16_bytes);
        const s = try arena.allocUpload(device, f16_bytes, 256);
        return .{ .va = s.va, .is_bf16 = false };
    }
    return uploadRawF16OrBf16(device, arena, tv);
}

fn uploadRawF16OrBf16Rows(
    device: hal.DeviceHAL,
    arena: *VramArena,
    tv: TensorView,
    row_start: u32,
    row_count: u32,
) !UploadedTensor {
    if (tv.meta.dtype != .bf16 and tv.meta.dtype != .f16) return error.UnsupportedDType;
    if (tv.meta.ndim < 2 or tv.meta.shape[0] == 0) return error.InvalidShape;
    const n_rows: usize = @intCast(tv.meta.shape[0]);
    if (@as(usize, row_start) + row_count > n_rows) return error.InvalidShape;
    const row_bytes = tv.bytes.len / n_rows;
    const off0 = @as(usize, row_start) * row_bytes;
    const len = @as(usize, row_count) * row_bytes;
    const s = try arena.allocUpload(device, tv.bytes[off0 .. off0 + len], 256);
    return .{ .va = s.va, .is_bf16 = (tv.meta.dtype == .bf16) };
}

pub const QuantizedRowsI8 = struct {
    q: []i8,
    sc: []f32,

    pub fn deinit(self: *const QuantizedRowsI8, allocator: std.mem.Allocator) void {
        allocator.free(self.q);
        allocator.free(self.sc);
    }
};

/// Symmetric per-row INT8 quantization (matching `hix2_ds41_router_quant_x_i8`:
/// `scale = absmax / 127.0`, rounded to nearest-even and clamped to `[-127, 127]`).
pub fn quantizeRowsSymI8(
    allocator: std.mem.Allocator,
    raw_bytes: []const u8,
    dtype: st.DType,
    n_rows: usize,
    k_cols: usize,
) !QuantizedRowsI8 {
    const elem_bytes: usize = switch (dtype) {
        .bf16, .f16 => 2,
        .f32 => 4,
        else => return error.UnsupportedDType,
    };
    const need = n_rows * k_cols * elem_bytes;
    if (raw_bytes.len < need) return error.InvalidShape;

    const q = try allocator.alloc(i8, n_rows * k_cols);
    errdefer allocator.free(q);
    const sc = try allocator.alloc(f32, n_rows);
    errdefer allocator.free(sc);

    for (0..n_rows) |r| {
        const row_off = r * k_cols;
        var amax: f32 = 0.0;
        for (0..k_cols) |c| {
            const b = (row_off + c) * elem_bytes;
            const v: f32 = switch (dtype) {
                .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, raw_bytes[b..][0..2], .little)) << 16),
                .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw_bytes[b..][0..2], .little)))),
                .f32 => @bitCast(std.mem.readInt(u32, raw_bytes[b..][0..4], .little)),
                else => unreachable,
            };
            const av = @abs(v);
            if (av > amax) amax = av;
        }
        sc[r] = amax * (1.0 / 127.0);
        const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
        for (0..k_cols) |c| {
            const b = (row_off + c) * elem_bytes;
            const v: f32 = switch (dtype) {
                .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, raw_bytes[b..][0..2], .little)) << 16),
                .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw_bytes[b..][0..2], .little)))),
                .f32 => @bitCast(std.mem.readInt(u32, raw_bytes[b..][0..4], .little)),
                else => unreachable,
            };
            const r_val = @round(v * inv);
            const clamped = std.math.clamp(r_val, -127.0, 127.0);
            q[row_off + c] = @intFromFloat(clamped);
        }
    }
    return .{ .q = q, .sc = sc };
}

fn permuteRowsBytes(
    allocator: std.mem.Allocator,
    src_bytes: []const u8,
    n_rows: usize,
    row_bytes: usize,
    perm: []const u32,
) ![]u8 {
    if (perm.len != n_rows or src_bytes.len < n_rows * row_bytes) return error.InvalidShape;
    const out = try allocator.alloc(u8, n_rows * row_bytes);
    for (perm, 0..) |old_r, new_r| {
        @memcpy(out[new_r * row_bytes ..][0..row_bytes], src_bytes[@as(usize, old_r) * row_bytes ..][0..row_bytes]);
    }
    return out;
}

fn permuteDenseConvertedF32(
    allocator: std.mem.Allocator,
    src_bytes: []const u8,
    dtype: st.DType,
    perm: []const u32,
) ![]f32 {
    const out = try allocator.alloc(f32, perm.len);
    for (perm, 0..) |old_i, new_i| {
        const i: usize = old_i;
        out[new_i] = switch (dtype) {
            .f32 => @bitCast(std.mem.readInt(u32, src_bytes[i * 4 ..][0..4], .little)),
            .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, src_bytes[i * 2 ..][0..2], .little)))),
            .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, src_bytes[i * 2 ..][0..2], .little)) << 16),
            else => {
                allocator.free(out);
                return error.UnsupportedDType;
            },
        };
    }
    return out;
}

fn uploadRawF16OrBf16(
    device: hal.DeviceHAL,
    arena: *VramArena,
    tv: TensorView,
) !UploadedTensor {
    if (tv.meta.dtype != .bf16 and tv.meta.dtype != .f16) return error.UnsupportedDType;
    const s = try arena.allocUpload(device, tv.bytes, 256);
    return .{ .va = s.va, .is_bf16 = (tv.meta.dtype == .bf16) };
}

fn uploadHi2MatrixFromBlob(
    device: hal.DeviceHAL,
    arena: *VramArena,
    blob: []const u8,
    with_gpu_desc: bool,
) !Hi2MatrixGpu {
    const b_slice = try arena.allocUpload(device, blob, 256);
    var desc_arr: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(blob, b_slice.va, &desc_arr);
    const d_va: u64 = if (with_gpu_desc) blk: {
        const ds = try arena.allocUpload(device, std.mem.asBytes(&desc_arr[0]), 128);
        break :blk ds.va;
    } else 0;
    return .{ .desc = desc_arr[0], .desc_va = d_va, .blob_bytes = blob.len };
}

// ---------------------------------------------------------------------------
// MXFP4 / MXFP8 Matrix Lookup, Slicing & 32x32 Scale Expansion
// ---------------------------------------------------------------------------

const MatrixSliceSpec = struct {
    row_start: u32 = 0,
    row_count: u32 = 0, // 0 => full rows
    col_start: u32 = 0,
    col_count: u32 = 0, // 0 => full cols
};

const MxfpLookup = struct {
    q_name: []u8,
    q_view: TensorView,
    sc_view: ?TensorView,
    is_unquantized: bool,
    is_fp4: bool,
    rows: u32,
    cols: u32,
    tiled_32: bool,
    group_size: u32,
    scale_mode: u32,

    fn deinit(self: *MxfpLookup) void {
        const alloc = self.q_view.allocator;
        if (self.sc_view) |*sv| sv.deinit();
        self.q_view.deinit();
        alloc.free(self.q_name);
    }
};

fn findMatrixEntryName(allocator: std.mem.Allocator, src: TensorSource, prefix: []const u8) ![]u8 {
    for ([_][]const u8{ ".weight", ".blocks", "_blocks" }) |suffix| {
        const cand = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, suffix });
        if ((try getTensorMeta(src, cand)) != null) return cand;
        allocator.free(cand);
    }
    return error.MissingTensor;
}

fn findScaleView(allocator: std.mem.Allocator, src: TensorSource, prefix: []const u8, q_name: []const u8) !?TensorView {
    const primary = try ds41_loader.resolveScaleTensorName(allocator, q_name);
    defer allocator.free(primary);
    if (try getTensorView(allocator, src, primary)) |v| return v;

    if (std.mem.endsWith(u8, q_name, ".weight")) {
        const dot_sc = try std.fmt.allocPrint(allocator, "{s}.scale", .{prefix});
        defer allocator.free(dot_sc);
        if (try getTensorView(allocator, src, dot_sc)) |v| return v;
        const dot_scs = try std.fmt.allocPrint(allocator, "{s}.scales", .{prefix});
        defer allocator.free(dot_scs);
        if (try getTensorView(allocator, src, dot_scs)) |v| return v;
    }
    for ([_][]const u8{ ".scales", "_scales", ".scale", "_scale_inv", ".weight_scale_inv" }) |sfx| {
        const alt = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, sfx });
        defer allocator.free(alt);
        if (try getTensorView(allocator, src, alt)) |v| return v;
    }
    return null;
}

fn openMxfpMatrix(
    allocator: std.mem.Allocator,
    src: TensorSource,
    mc: *const model_config.ModelConfig,
    prefix: []const u8,
) !MxfpLookup {
    const q_name = try findMatrixEntryName(allocator, src, prefix);
    errdefer allocator.free(q_name);
    var q_view = try reqTensorView(allocator, src, q_name);
    errdefer q_view.deinit();

    if (q_view.meta.dtype == .f16 or q_view.meta.dtype == .bf16) {
        if (q_view.meta.ndim != 2) return error.InvalidWeightShape;
        return .{
            .q_name = q_name,
            .q_view = q_view,
            .sc_view = null,
            .is_unquantized = true,
            .is_fp4 = false,
            .rows = @intCast(q_view.meta.shape[0]),
            .cols = @intCast(q_view.meta.shape[1]),
            .tiled_32 = false,
            .group_size = 1,
            .scale_mode = 0,
        };
    }

    const kind = ds41_loader.classifyLayerMatrixKind(mc, q_name);
    const is_fp4 = (kind == .mxfp4_ue8m0_32);
    if (kind == .unquantized) return error.InvalidWeightDType;
    if (is_fp4) {
        if (q_view.meta.dtype != .i8 and q_view.meta.dtype != .u8) return error.InvalidWeightDType;
    } else {
        if (q_view.meta.dtype != .f8_e4m3 and q_view.meta.dtype != .u8) return error.InvalidWeightDType;
    }
    if (q_view.meta.ndim != 2 or q_view.meta.shape[0] == 0 or q_view.meta.shape[1] == 0) {
        return error.InvalidWeightShape;
    }
    const n_rows: u32 = @intCast(q_view.meta.shape[0]);
    const k_cols: u32 = @intCast(if (is_fp4) q_view.meta.shape[1] * 2 else q_view.meta.shape[1]);
    const gs: u32 = kind.groupSize(mc.mxfp_group_size);
    if (gs < 32 and is_fp4) return error.UnsupportedQuantGroupSize;
    if ((k_cols % gs) != 0) return error.UnalignedQuantK;

    const sc_view = (try findScaleView(allocator, src, prefix, q_name)) orelse return error.MissingQuantScale;
    errdefer {
        var tmp = sc_view;
        tmp.deinit();
    }
    if (sc_view.meta.ndim != 2 or sc_view.meta.shape[1] != k_cols / gs) {
        return error.InvalidScaleShape;
    }
    const tiled_rows = (n_rows + 31) / 32;
    const is_tiled = if (sc_view.meta.shape[0] == n_rows)
        false
    else if (!is_fp4 and sc_view.meta.shape[0] == tiled_rows)
        true
    else
        return error.InvalidScaleShape;

    return .{
        .q_name = q_name,
        .q_view = q_view,
        .sc_view = sc_view,
        .is_unquantized = false,
        .is_fp4 = is_fp4,
        .rows = n_rows,
        .cols = k_cols,
        .tiled_32 = is_tiled,
        .group_size = gs,
        .scale_mode = switch (kind.scaleMode()) {
            .ue8m0_32 => abi.HIX2_MXFP_SCALE_UE8M0_32,
            .e4m3_16 => abi.HIX2_MXFP_SCALE_E4M3_16,
            .f16_grp => abi.HIX2_MXFP_SCALE_F16_GRP,
        },
    };
}

pub const SlicedMxfpHost = struct {
    allocator: std.mem.Allocator,
    is_unquantized: bool,
    is_bf16: bool,
    is_fp4: bool,
    rows: u32,
    cols: u32,
    group_size: u32,
    scale_mode: u32,
    q_bytes: []u8,
    sc_bytes: []u8,

    pub fn deinit(self: *SlicedMxfpHost) void {
        self.allocator.free(self.q_bytes);
        if (self.sc_bytes.len > 0) self.allocator.free(self.sc_bytes);
    }
};

/// Extract a sliced `(row_start..+row_count, col_start..+col_count)` MXFP matrix on host,
/// expanding any 32x32 tiled MXFP8 scales `[ceil(N/32), K/32]` into per-row `[rows, cols/gs]` scales.
pub fn extractSlicedMxfp(
    allocator: std.mem.Allocator,
    q_bytes_in: []const u8,
    sc_bytes_in: ?[]const u8,
    full_rows: u32,
    full_cols: u32,
    is_unquantized: bool,
    is_bf16: bool,
    is_fp4: bool,
    tiled_32: bool,
    group_size: u32,
    scale_mode: u32,
    sc_elem_bytes: usize,
    slice_spec: MatrixSliceSpec,
) !SlicedMxfpHost {
    const r0 = slice_spec.row_start;
    const rc = if (slice_spec.row_count == 0) full_rows else slice_spec.row_count;
    const k0 = slice_spec.col_start;
    const kc = if (slice_spec.col_count == 0) full_cols else slice_spec.col_count;
    if (r0 + rc > full_rows or k0 + kc > full_cols) return error.InvalidShardGeometry;

    if (is_unquantized) {
        const full_rb: usize = @as(usize, full_cols) * 2;
        const dst_rb: usize = @as(usize, kc) * 2;
        const q_out = try allocator.alloc(u8, @as(usize, rc) * dst_rb);
        errdefer allocator.free(q_out);
        for (0..rc) |ri| {
            const src_off = @as(usize, r0 + ri) * full_rb + @as(usize, k0) * 2;
            @memcpy(q_out[ri * dst_rb ..][0..dst_rb], q_bytes_in[src_off .. src_off + dst_rb]);
        }
        return .{
            .allocator = allocator,
            .is_unquantized = true,
            .is_bf16 = is_bf16,
            .is_fp4 = false,
            .rows = rc,
            .cols = kc,
            .group_size = 1,
            .scale_mode = 0,
            .q_bytes = q_out,
            .sc_bytes = &.{},
        };
    }

    if ((k0 % group_size) != 0 or (kc % group_size) != 0) return error.UnalignedQuantK;
    const full_q_rb: usize = if (is_fp4) full_cols / 2 else full_cols;
    const dst_q_rb: usize = if (is_fp4) kc / 2 else kc;
    const k_q_off: usize = if (is_fp4) k0 / 2 else k0;

    const full_sc_rb: usize = (@as(usize, full_cols) / group_size) * sc_elem_bytes;
    const dst_sc_rb: usize = (@as(usize, kc) / group_size) * sc_elem_bytes;
    const k_sc_off: usize = (@as(usize, k0) / group_size) * sc_elem_bytes;

    const q_out = try allocator.alloc(u8, @as(usize, rc) * dst_q_rb);
    errdefer allocator.free(q_out);
    const sc_out = try allocator.alloc(u8, @as(usize, rc) * dst_sc_rb);
    errdefer allocator.free(sc_out);
    const sc_src = sc_bytes_in orelse return error.MissingQuantScale;

    for (0..rc) |ri| {
        const src_r = r0 + @as(u32, @intCast(ri));
        const q_src_off = @as(usize, src_r) * full_q_rb + k_q_off;
        @memcpy(q_out[ri * dst_q_rb ..][0..dst_q_rb], q_bytes_in[q_src_off .. q_src_off + dst_q_rb]);

        const sc_r: usize = if (tiled_32) src_r / 32 else src_r;
        const sc_src_off = sc_r * full_sc_rb + k_sc_off;
        @memcpy(sc_out[ri * dst_sc_rb ..][0..dst_sc_rb], sc_src[sc_src_off .. sc_src_off + dst_sc_rb]);
    }

    return .{
        .allocator = allocator,
        .is_unquantized = false,
        .is_bf16 = false,
        .is_fp4 = is_fp4,
        .rows = rc,
        .cols = kc,
        .group_size = group_size,
        .scale_mode = scale_mode,
        .q_bytes = q_out,
        .sc_bytes = sc_out,
    };
}

fn finalizeSlicedMxfpMat(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    sl: SlicedMxfpHost,
    convert_i8_blk64: bool,
    allow_pad_64: bool,
) !Ds41Mat {
    if (sl.is_unquantized) {
        if (convert_i8_blk64 and sl.is_bf16 and bf16BytesFitFp16Range(sl.q_bytes)) {
            const f16_bytes = try convertBf16ToFp16Bytes(allocator, sl.q_bytes);
            defer allocator.free(f16_bytes);
            const s = try arena.allocUpload(device, f16_bytes, 256);
            return .{ .f16_or_bf16 = .{
                .va = s.va,
                .rows = sl.rows,
                .cols = sl.cols,
                .is_bf16 = false,
                .fp16_range_safe = true,
            } };
        }
        const s = try arena.allocUpload(device, sl.q_bytes, 256);
        return .{ .f16_or_bf16 = .{
            .va = s.va,
            .rows = sl.rows,
            .cols = sl.cols,
            .is_bf16 = sl.is_bf16,
            .fp16_range_safe = if (sl.is_bf16) bf16BytesFitFp16(sl.q_bytes) else true,
        } };
    }
    const cols_ok = (sl.cols % 64) == 0 or (allow_pad_64 and (sl.cols % 32) == 0);
    if (convert_i8_blk64 and !sl.is_fp4 and cols_ok and sl.group_size > 0 and (64 % sl.group_size) == 0 and (sl.cols % sl.group_size) == 0) {
        var conv = try trellismx_mod.convertMxfp8ToInt8Blk64(
            allocator,
            sl.q_bytes,
            sl.sc_bytes,
            sl.rows,
            sl.cols,
            sl.group_size,
            sl.scale_mode,
        );
        defer conv.deinit();
        const q_slice = try arena.allocUpload(device, std.mem.sliceAsBytes(conv.w_i8), 256);
        const sc_slice = try arena.allocUpload(device, std.mem.sliceAsBytes(conv.blk_sc_f16), 256);
        return .{ .i8_blk = .{
            .w_i8_va = q_slice.va,
            .blk_sc_va = sc_slice.va,
            .rows = conv.rows,
            .cols = conv.cols,
            .blk_k = 64,
            .orig_cols = if (conv.cols != sl.cols) sl.cols else 0,
        } };
    }
    const q_slice = try arena.allocUpload(device, sl.q_bytes, 256);
    const sc_slice = try arena.allocUpload(device, sl.sc_bytes, 256);
    const gm = MxfpMatrixGpu{
        .b_q_va = q_slice.va,
        .b_sc_va = sc_slice.va,
        .rows = sl.rows,
        .cols = sl.cols,
        .group_size = sl.group_size,
        .scale_mode = sl.scale_mode,
    };
    return if (sl.is_fp4) .{ .mxfp4 = gm } else .{ .mxfp8 = gm };
}

fn loadMxfpMatFromSource(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    src: TensorSource,
    mc: *const model_config.ModelConfig,
    prefix: []const u8,
    slice_spec: MatrixSliceSpec,
    convert_i8_blk64: bool,
    allow_pad_64: bool,
) !Ds41Mat {
    var lk = try openMxfpMatrix(allocator, src, mc, prefix);
    defer lk.deinit();

    const sc_elem_b: usize = if (lk.sc_view) |sv| sv.meta.dtype.byteSize() else 1;
    var sl = try extractSlicedMxfp(
        allocator,
        lk.q_view.bytes,
        if (lk.sc_view) |sv| sv.bytes else null,
        lk.rows,
        lk.cols,
        lk.is_unquantized,
        lk.q_view.meta.dtype == .bf16,
        lk.is_fp4,
        lk.tiled_32,
        lk.group_size,
        lk.scale_mode,
        sc_elem_b,
        slice_spec,
    );
    defer sl.deinit();

    return finalizeSlicedMxfpMat(allocator, device, arena, sl, convert_i8_blk64, allow_pad_64);
}

fn loadHi2BlobSliced(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    prefix: []const u8,
    mc: *const model_config.ModelConfig,
    slice_spec: MatrixSliceSpec,
) ![]align(64) u8 {
    const full = try hi2_blob.packSingleHi2V6BlobFromDir(
        allocator,
        dir,
        prefix,
        mc.hi2_rot_in,
        mc.hi2_rot_out,
        mc.hi2_outer_svh,
        mc.hi2_col_seed,
        mc.hi2_row_seed,
        mc.hi2_blk_k,
    );
    if (slice_spec.row_count == 0 and slice_spec.col_count == 0) return full;
    defer allocator.free(full);

    const hdr = try hi2_v6.parseBlobHeader(full);
    if (slice_spec.row_count > 0 and slice_spec.row_count < hdr.r_slice) {
        return try hi2_v6.sliceHi2V6BlobRowSharded(allocator, full, slice_spec.row_start, slice_spec.row_count);
    }
    if (slice_spec.col_count > 0 and slice_spec.col_count < hdr.k_pad) {
        return try hi2_v6.sliceHi2V6BlobKShard(allocator, full, slice_spec.col_start, slice_spec.col_count);
    }
    return try hi2_v6.sliceHi2V6BlobRowSharded(allocator, full, 0, hdr.r_slice);
}

fn engramWkvShardDivisor(n_rows: u32, tp_world: u32) u32 {
    if (tp_world > 1 and (n_rows % tp_world) == 0 and ((n_rows / tp_world) % 32) == 0) {
        return tp_world;
    }
    return 1;
}

fn measureEngramLayerBytes(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    layer: u32,
    tp_world: u32,
) !usize {
    var nb: [256]u8 = undefined;
    var total: usize = 0;
    var wkv_div: usize = 1;
    if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.wkv.weight", .{layer}))) |*loc_in| {
        var loc = loc_in.*;
        defer loc.deinit(allocator);
        if (loc.ndim == 2) wkv_div = engramWkvShardDivisor(@intCast(loc.shape[0]), tp_world);
        total += (loc.byte_len + wkv_div - 1) / wkv_div + 1024;
    }
    if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.wkv.scale", .{layer}))) |*loc_in| {
        var loc = loc_in.*;
        defer loc.deinit(allocator);
        total += (loc.byte_len + wkv_div - 1) / wkv_div + 1024;
    }
    if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.q_weight", .{layer}))) |*loc_in| {
        var loc = loc_in.*;
        defer loc.deinit(allocator);
        total += loc.byte_len * 2 + 1024;
    }
    return total;
}

fn loadDs41MatEx(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    src: TensorSource,
    mc: *const model_config.ModelConfig,
    qmode: QuantMode,
    is_metal: bool,
    prefix: []const u8,
    slice_spec: MatrixSliceSpec,
    allow_pad_64: bool,
) !Ds41Mat {
    if (qmode == .fitq2) {
        const fsrc = fitq2_load_src orelse return error.MissingFitq2Source;
        // Exact records are plain BF16 tensors under the same name: the dense float path loads them.
        if (try fitq2_dense.isExactMatrix(fsrc, prefix)) return loadMxfpMatFromSource(allocator, device, arena, src, mc, prefix, slice_spec, false, allow_pad_64);
        return .{ .fitq2 = try fitq2_dense.loadMat(allocator, device, arena, fsrc, prefix, fitq2SliceOf(slice_spec)) };
    }
    if (qmode == .hi2_v6) {
        if (src != .dir) return error.UnsupportedPackFormat;
        const blob = try loadHi2BlobSliced(allocator, src.dir, prefix, mc, slice_spec);
        defer allocator.free(blob);
        return .{ .hi2v6 = try uploadHi2MatrixFromBlob(device, arena, blob, true) };
    }
    return loadMxfpMatFromSource(allocator, device, arena, src, mc, prefix, slice_spec, !is_metal and qmode == .trellismx, allow_pad_64);
}

fn loadDs41Mat(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    src: TensorSource,
    mc: *const model_config.ModelConfig,
    qmode: QuantMode,
    is_metal: bool,
    prefix: []const u8,
    slice_spec: MatrixSliceSpec,
) !Ds41Mat {
    return loadDs41MatEx(allocator, device, arena, src, mc, qmode, is_metal, prefix, slice_spec, false);
}

// ---------------------------------------------------------------------------
// Measurement / Auto-Offload Estimation
// ---------------------------------------------------------------------------

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

fn scaleHi2ShardedBytes(full: usize, full_rows: u32, full_cols: u32, row_override: u32, col_override: u32) usize {
    if (row_override == 0 and col_override == 0) return align256(full) + 256;
    var scaled: u64 = @intCast(full);
    if (row_override > 0 and full_rows > 0 and row_override < full_rows) {
        scaled = (scaled * row_override + full_rows - 1) / full_rows;
    }
    if (col_override > 0 and full_cols > 0 and col_override < full_cols) {
        scaled = (scaled * col_override + full_cols - 1) / full_cols;
    }
    return align256(@intCast(scaled)) + 4096;
}

fn measureMatrixFootprint(
    src: TensorSource,
    mc: *const model_config.ModelConfig,
    qmode: QuantMode,
    prefix: []const u8,
    row_override: u32,
    col_override: u32,
) !usize {
    if (qmode == .fitq2) fitq2_blk: {
        const fsrc = fitq2_load_src orelse return error.MissingFitq2Source;
        if (try fitq2_dense.isExactMatrix(fsrc, prefix)) break :fitq2_blk; // dense float sizing below
        // Overrides are local row/col counts; any start gives the same size for an aligned slice.
        // wo_a is measured as one row block for all local groups: add per-group descriptor slack.
        return (try fitq2_dense.matBytes(fsrc, prefix, .{ .row_count = row_override, .col_count = col_override })) + 16 * 1024;
    }
    if (qmode == .hi2_v6) {
        if (src != .dir) return error.UnsupportedPackFormat;
        const info = try hi2_blob.measureSingleHi2V6BlobInfo(src.dir, prefix, mc.hi2_rot_in, mc.hi2_blk_k);
        return scaleHi2ShardedBytes(@intCast(info.bytes), info.rows, info.cols, row_override, col_override);
    }
    var name_buf: [256]u8 = undefined;
    for ([_][]const u8{ ".weight", ".blocks", "_blocks" }) |suffix| {
        const cand = try std.fmt.bufPrint(&name_buf, "{s}{s}", .{ prefix, suffix });
        if (try getTensorMeta(src, cand)) |tm| {
            if (tm.dtype == .f16 or tm.dtype == .bf16) {
                const r: usize = if (row_override > 0) row_override else tm.shape[0];
                const c: usize = if (col_override > 0) col_override else tm.shape[1];
                return align256(r * c * 2) + 256;
            }
            const kind = ds41_loader.classifyLayerMatrixKind(mc, cand);
            const is_fp4 = (kind == .mxfp4_ue8m0_32);
            const full_r: usize = tm.shape[0];
            const full_c: usize = if (is_fp4) tm.shape[1] * 2 else tm.shape[1];
            const r: usize = if (row_override > 0) row_override else full_r;
            const c: usize = if (col_override > 0) col_override else full_c;
            const q_bytes = if (is_fp4) r * (c / 2) else r * c;
            const gs: usize = kind.groupSize(mc.mxfp_group_size);
            const sc_bytes = r * (c / gs);
            return align256(q_bytes) + align256(sc_bytes) + 256;
        }
    }
    return error.MissingTensor;
}

fn measureLayerDenseBytes(
    src: TensorSource,
    mc: *const model_config.ModelConfig,
    qmode: QuantMode,
    plan: TpShardPlan,
    layer: u32,
) !usize {
    var nb: [256]u8 = undefined;
    var total: usize = 2 * 1024 * 1024;
    const h = mc.hidden_size;
    const hd = mc.head_dim;

    total += try measureMatrixFootprint(src, mc, qmode, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wq_a", .{layer}), 0, 0);
    total += try measureMatrixFootprint(src, mc, qmode, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wq_b", .{layer}), plan.n_heads_local * hd, 0);
    total += try measureMatrixFootprint(src, mc, qmode, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wkv", .{layer}), 0, 0);
    total += try measureMatrixFootprint(src, mc, qmode, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wo_a", .{layer}), plan.o_groups_local * mc.o_lora_rank, 0);
    total += try measureMatrixFootprint(src, mc, qmode, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wo_b", .{layer}), 0, plan.o_groups_local * mc.o_lora_rank);
    if (plan.shared_active) {
        total += try measureMatrixFootprint(src, mc, qmode, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.shared_experts.w1", .{layer}), plan.shared_inter_local, 0);
        total += try measureMatrixFootprint(src, mc, qmode, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.shared_experts.w3", .{layer}), plan.shared_inter_local, 0);
        total += try measureMatrixFootprint(src, mc, qmode, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.shared_experts.w2", .{layer}), 0, plan.shared_inter_local);
    }

    const ratio = ds41_cfg.compressRatioAt(mc, layer);
    if (ratio > 0 and ds41_cfg.isKvSourceLayer(mc, layer)) {
        total += try measureMatrixFootprint(src, mc, qmode, try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.wkv", .{layer}), 0, 0);
        if (ratio > 1) {
            total += try measureMatrixFootprint(src, mc, qmode, try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.wgate", .{layer}), 0, 0);
        }
        total += try measureMatrixFootprint(src, mc, qmode, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.wk", .{layer}), 0, 0);
    }
    if (ratio > 0 and ds41_cfg.isIndexSourceLayer(mc, layer)) {
        total += try measureMatrixFootprint(src, mc, qmode, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.wq_b", .{layer}), 0, 0);
        total += try measureMatrixFootprint(src, mc, qmode, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.weights_proj", .{layer}), 0, 0);
    }
    _ = h;

    const dense_names = [_][]const u8{
        "hc_attn_fn",       "hc_attn_base",                "hc_attn_scale",
        "hc_ffn_fn",        "hc_ffn_base",                 "hc_ffn_scale",
        "attn_norm.weight", "attn.q_norm.weight",          "attn.kv_norm.weight",
        "attn.attn_sink",   "ffn_norm.weight",             "ffn.gate.weight",
        "ffn.gate.bias",    "attn.compressor.norm.weight", "attn.indexer.k_norm.weight",
    };
    for (dense_names) |dn| {
        const k = try std.fmt.bufPrint(&nb, "layers.{d}.{s}", .{ layer, dn });
        if (try getTensorMeta(src, k)) |tm| {
            total += tm.numel() * 4 + 512;
            if (std.mem.eql(u8, dn, "ffn.gate.weight") and tm.ndim == 2) {
                total += tm.numel() + @as(usize, @intCast(tm.shape[0])) * 4 + 512;
            }
        }
    }
    return total;
}

fn measureLayerExpertGeom(
    allocator: std.mem.Allocator,
    model_path: []const u8,
    src: TensorSource,
    mc: *const model_config.ModelConfig,
    qmode: QuantMode,
    plan: TpShardPlan,
    layer: u32,
) !expert_pager.Ds41LayerGeom {
    var nb: [256]u8 = undefined;
    if (qmode == .trellismx) {
        if (src != .dir) return error.UnsupportedPackFormat;
        const total_b = try trellismx_mod.measureLayerTrellisBytes(
            allocator,
            model_path,
            layer,
            mc.n_routed_experts,
            mc.hidden_size,
            plan.moe_inter_local,
            plan.tp_world,
            plan.tp_rank,
            plan.moe_is_ep,
        );
        const ne_loc = @max(@as(usize, plan.n_experts_local), 1);
        return .{
            .slot_stride_bytes = align256(@max((total_b + ne_loc - 1) / ne_loc, 256)),
            .total_expert_bytes = align256(@max(total_b, 256)),
        };
    }
    if (qmode == .hi2_v6) {
        if (src != .dir) return error.UnsupportedPackFormat;
        var max_expert_bytes: usize = 0;
        var total_expert_bytes: usize = 0;
        for (0..plan.n_experts_local) |ei_loc| {
            const geid: u32 = if (plan.moe_is_ep)
                @intCast(ei_loc * plan.moe_ep_world + plan.moe_ep_rank)
            else
                @intCast(ei_loc);
            const es = planMoeExpertSlice(plan, @intCast(ei_loc));
            const is_sliced = (es.count < mc.intermediate_size) or (es.start != 0);
            var sum_e: usize = 0;
            inline for (.{ "w1", "w3", "w2" }) |part| {
                const p = try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.{s}", .{ layer, geid, part });
                const is_w2 = comptime std.mem.eql(u8, part, "w2");
                const exact_b: usize = @intCast(if (is_sliced)
                    try hi2_blob.measureSingleHi2V6BlobSlicedBytes(
                        allocator,
                        src.dir,
                        p,
                        mc.hi2_rot_in,
                        mc.hi2_blk_k,
                        if (is_w2) 0 else es.start,
                        if (is_w2) 0 else es.count,
                        if (is_w2) es.start else 0,
                        if (is_w2) es.count else 0,
                    )
                else
                    try hi2_blob.measureSingleHi2V6BlobBytes(src.dir, p, mc.hi2_rot_in, mc.hi2_blk_k));
                sum_e += align256(exact_b);
            }
            max_expert_bytes = @max(max_expert_bytes, sum_e);
            total_expert_bytes += sum_e;
        }
        return .{
            .slot_stride_bytes = align256(@max(max_expert_bytes, 256)),
            .total_expert_bytes = align256(@max(total_expert_bytes, 256)),
        };
    }

    const inter = plan.moe_inter_local;
    const h = mc.hidden_size;
    const is_fp4 = (qmode == .mxfp4 or qmode == .mxfp4_mxfp8);
    const w1_q = if (is_fp4) inter * (h / 2) else inter * h;
    const w1_sc = inter * (h / 32);
    const w2_q = if (is_fp4) h * (inter / 2) else h * inter;
    const w2_sc = h * (inter / 32);
    const total = align256(w1_q) + align256(w1_sc) + align256(w1_q) + align256(w1_sc) + align256(w2_q) + align256(w2_sc);
    const geom_base = expert_pager.Ds41LayerGeom{
        .slot_stride_bytes = align256(total),
        .w1_q_bytes = w1_q,
        .w1_sc_bytes = w1_sc,
        .w3_q_bytes = w1_q,
        .w3_sc_bytes = w1_sc,
        .w2_q_bytes = w2_q,
        .w2_sc_bytes = w2_sc,
    };
    return .{
        .slot_stride_bytes = geom_base.slot_stride_bytes,
        .total_expert_bytes = expert_pager.Ds41MoePager.computeMxfpLayout(geom_base, plan.n_experts_local).total_bytes,
        .w1_q_bytes = w1_q,
        .w1_sc_bytes = w1_sc,
        .w3_q_bytes = w1_q,
        .w3_sc_bytes = w1_sc,
        .w2_q_bytes = w2_q,
        .w2_sc_bytes = w2_sc,
    };
}

pub const ModelFootprint = struct {
    mc: model_config.ModelConfig,
    quant_mode: QuantMode,
    tp_plan: TpShardPlan,
    globals_bytes: usize,
    embed_bytes: usize = 0,
    dense_bytes: usize,
    layer_geoms: []expert_pager.Ds41LayerGeom,
    experts_resident_bytes: usize,
    fitq2_compact_expert_bytes: []usize = &.{},

    pub fn deinit(self: *const ModelFootprint, allocator: std.mem.Allocator) void {
        allocator.free(self.layer_geoms);
        if (self.fitq2_compact_expert_bytes.len > 0) allocator.free(self.fitq2_compact_expert_bytes);
    }

    pub fn nonMoeBytes(self: *const ModelFootprint) usize {
        return self.globals_bytes + self.dense_bytes;
    }

    pub fn fitq2Placement(self: *const ModelFootprint, vram_budget_mb: usize) !fitq2_experts.StaticPlacement {
        var page_bytes_sum: usize = 0;
        for (self.layer_geoms) |g| page_bytes_sum = try std.math.add(usize, page_bytes_sum, g.slot_stride_bytes);
        const baseline = try fitq2_experts.staticPlacementForLayerBytes(self.layer_geoms.len, page_bytes_sum, self.tp_plan.n_experts_local, .{ .vram_budget_mb = vram_budget_mb });
        if (self.fitq2_compact_expert_bytes.len > 0) {
            if (try fitq2_experts.CompactPlacement.fromTotals(self.fitq2_compact_expert_bytes, page_bytes_sum, baseline)) |compact| {
                return compact;
            }
        }
        return baseline;
    }

    pub fn fitq2BankBytes(self: *const ModelFootprint, vram_budget_mb: usize) !usize {
        const placement = try self.fitq2Placement(vram_budget_mb);
        var max_page_bytes: usize = 0;
        for (self.layer_geoms) |g| max_page_bytes = @max(max_page_bytes, g.slot_stride_bytes);
        const n = self.tp_plan.n_experts_local;
        const most_lent_rank: usize = if (self.tp_plan.moe_ep_world > 1) 1 else 0;
        const slots = fitq2_experts.prefillBankSlots(n - placement.vram_slots, self.layer_geoms.len, most_lent_rank);
        return twoBanks(slots, max_page_bytes);
    }

    pub fn fitq2StageBytes(self: *const ModelFootprint, vram_budget_mb: usize) !usize {
        const banks = try self.fitq2BankBytes(vram_budget_mb);
        if (banks == 0) return 0;
        const n = self.tp_plan.n_experts_local;
        const decode_bytes = if (fitq2_experts.decodeStageEnabled())
            self.layer_geoms.len * fitq2_experts.decodeStageTableBytes(n) + fitq2_experts.DecodeStage.scratchBytes(n, self.layer_geoms.len)
        else
            0;
        return banks + self.layer_geoms.len * fitq2_experts.stagedTableBytes(n) + decode_bytes;
    }
};

fn twoBanks(slots: usize, page: usize) !usize {
    return std.math.mul(usize, 2, try std.math.mul(usize, slots, page));
}

// The command line reserves the widest shard's double-buffered bank on
// every rank. Only lend whole unused MiB to static weights, and only for
// fixed TP2 or TP4 shards on TP4. Metadata, scratch and other ranks stay separate.
fn localExpertBudget(tp: u32, shard: u32, fixed: bool, budget_mb: usize, reserved: usize, slots: usize, page: usize) !usize {
    if (tp != 4 or (shard != 2 and shard != 4) or !fixed or budget_mb == 0 or reserved == 0) return budget_mb;
    const needed = try twoBanks(slots, page);
    if (needed > reserved) return error.InsufficientFitq2ExpertVram;
    return std.math.add(usize, budget_mb, (reserved - needed) / (1024 * 1024));
}

test "deepseek41 FITQ2 TP4 paired staging credit stays inside both banks" {
    const mib = 1024 * 1024;
    for ([_]u32{ 1, 2, 4, 8 }) |world| {
        try std.testing.expectEqual(@as(usize, if (world == 4) 104 else 100), try localExpertBudget(world, 2, true, 100, 20 * mib + 27, 4, 2 * mib));
    }
    try std.testing.expectEqual(@as(usize, 100), try localExpertBudget(4, 2, false, 100, 20 * mib, 4, 2 * mib));
    try std.testing.expectEqual(@as(usize, 104), try localExpertBudget(4, 4, true, 100, 20 * mib, 4, 2 * mib));
    try std.testing.expectEqual(@as(usize, 100), try localExpertBudget(4, 4, false, 100, 20 * mib, 4, 2 * mib));
    try std.testing.expectEqual(@as(usize, 100), try localExpertBudget(4, 1, true, 100, 20 * mib, 4, 2 * mib));
    try std.testing.expectEqual(@as(usize, 100), try localExpertBudget(4, 2, true, 100, 0, 4, 2 * mib));
    try std.testing.expectEqual(@as(usize, 100), try localExpertBudget(4, 2, true, 100, 16 * mib, 4, 2 * mib));
    try std.testing.expectError(error.InsufficientFitq2ExpertVram, localExpertBudget(4, 2, true, 100, 16 * mib - 1, 4, 2 * mib));
    try std.testing.expectError(error.Overflow, localExpertBudget(4, 2, true, 100, 1, 1, std.math.maxInt(usize)));
}

fn isEngramLayerConfigured(mc: *const model_config.ModelConfig, layer: u32) bool {
    if (mc.engram_layer_ids_len > 0) {
        for (mc.engram_layer_ids[0..mc.engram_layer_ids_len]) |lid| {
            if (lid == layer) return true;
        }
        return false;
    }
    if (layer >= 64) return false;
    return (mc.engram_layer_mask & (@as(u64, 1) << @intCast(layer))) != 0;
}

pub fn measureModelFootprint(
    allocator: std.mem.Allocator,
    model_path: []const u8,
    mc: model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
) !ModelFootprint {
    return measureModelFootprintEx(allocator, model_path, mc, tp_world, tp_rank, false);
}

fn resolveEffectiveModelConfig(
    src: TensorSource,
    mc_in: model_config.ModelConfig,
) !model_config.ModelConfig {
    var mc = mc_in;
    if (mc.hi2_blk_k > 0 or !mc.quant_format.isHi2V6() or src != .dir or mc.num_hidden_layers == 0) return mc;

    const sh_inter: u32 = if (mc.shared_expert_intermediate_size > 0)
        mc.shared_expert_intermediate_size
    else
        mc.intermediate_size;
    if (sh_inter > 0) {
        if (try getTensorMeta(src, "layers.0.ffn.shared_experts.w2.hi2v6_blk_scale")) |tm| {
            if (tm.ndim == 2 and tm.shape[1] > 0 and (sh_inter % tm.shape[1]) == 0) {
                mc.hi2_blk_k = @intCast(sh_inter / tm.shape[1]);
                return mc;
            }
        }
    }
    if (mc.n_routed_experts > 0 and mc.intermediate_size > 0) {
        if (try getTensorMeta(src, "layers.0.ffn.experts.0.w2.hi2v6_blk_scale")) |tm| {
            if (tm.ndim == 2 and tm.shape[1] > 0 and (mc.intermediate_size % tm.shape[1]) == 0) {
                mc.hi2_blk_k = @intCast(mc.intermediate_size / tm.shape[1]);
                return mc;
            }
        }
    }
    return mc;
}

/// Footprint for any DS4.1 checkpoint; FITQ2 sizes from its headers (no payload reads):
/// dense plans and exact tensors per layer, F16-decoded embed and head rows, the FITQ2 Engram
/// WKV shard plus its gate, and the largest routed-expert page per layer (slot stride).
const Fitq2HeatOrder = []const []const u32;

const Fitq2OrderSource = enum {
    env_order,
    expert_profile,
    fitq_stats,
    none,
};

fn resolveFitq2OrderSource(
    has_env_order: bool,
    has_expert_profile: bool,
    has_fitq_stats: bool,
) Fitq2OrderSource {
    if (has_env_order) return .env_order;
    if (has_expert_profile) return .expert_profile;
    if (has_fitq_stats) return .fitq_stats;
    return .none;
}

const LoadedFitq2HeatOrder = struct {
    allocator: std.mem.Allocator,
    parsed: ?std.json.Parsed(Fitq2HeatOrder) = null,
    owned_rows: [][]u32 = &.{},
    owned_flat: []u32 = &.{},
    /// Weighted global per-expert counts `[num_layers * n_routed_experts]` in global expert-ID order.
    /// Empty for order-only sources (`HIX2_DS41_FITQ2_EXPERT_ORDER` env or legacy order-only profile).
    owned_counts: []u64 = &.{},
    source_tag: []const u8 = "fitq_stats.json",

    fn layers(self: *const LoadedFitq2HeatOrder) Fitq2HeatOrder {
        if (self.parsed) |p| return p.value;
        return self.owned_rows;
    }

    fn deinit(self: LoadedFitq2HeatOrder) void {
        if (self.parsed) |p| {
            p.deinit();
        } else {
            if (self.owned_rows.len > 0) self.allocator.free(self.owned_rows);
            if (self.owned_flat.len > 0) self.allocator.free(self.owned_flat);
        }
        if (self.owned_counts.len > 0) self.allocator.free(self.owned_counts);
    }
};

fn buildHeatOrderFromCounts(
    allocator: std.mem.Allocator,
    counts: []const u64,
    num_layers: usize,
    n_routed_experts: usize,
    source_tag: []const u8,
) !LoadedFitq2HeatOrder {
    const total = try std.math.mul(usize, num_layers, n_routed_experts);
    if (counts.len != total) return error.InvalidFitq2ExpertOrder;
    const owned_counts = try allocator.dupe(u64, counts);
    errdefer allocator.free(owned_counts);
    const flat = try allocator.alloc(u32, total);
    errdefer allocator.free(flat);
    const rows = try allocator.alloc([]u32, num_layers);
    errdefer allocator.free(rows);
    for (0..num_layers) |li| {
        const row = flat[li * n_routed_experts ..][0..n_routed_experts];
        const l_counts = owned_counts[li * n_routed_experts ..][0..n_routed_experts];
        for (row, 0..) |*slot, ei| slot.* = @intCast(ei);
        std.mem.sort(u32, row, l_counts, struct {
            fn gt(ctx: []const u64, a: u32, b: u32) bool {
                if (ctx[a] != ctx[b]) return ctx[a] > ctx[b];
                return a < b;
            }
        }.gt);
        rows[li] = row;
    }
    return .{
        .allocator = allocator,
        .owned_rows = rows,
        .owned_flat = flat,
        .owned_counts = owned_counts,
        .source_tag = source_tag,
    };
}

fn cloneHeatOrder(
    allocator: std.mem.Allocator,
    order: []const []const u32,
    num_layers: usize,
    n_routed_experts: usize,
    source_tag: []const u8,
) !LoadedFitq2HeatOrder {
    if (order.len != num_layers) return error.InvalidFitq2ExpertOrder;
    const total = try std.math.mul(usize, num_layers, n_routed_experts);
    const flat = try allocator.alloc(u32, total);
    errdefer allocator.free(flat);
    const rows = try allocator.alloc([]u32, num_layers);
    errdefer allocator.free(rows);
    for (0..num_layers) |li| {
        if (order[li].len != n_routed_experts) return error.InvalidFitq2ExpertOrder;
        const row = flat[li * n_routed_experts ..][0..n_routed_experts];
        @memcpy(row, order[li]);
        rows[li] = row;
    }
    return .{
        .allocator = allocator,
        .owned_rows = rows,
        .owned_flat = flat,
        .source_tag = source_tag,
    };
}

const Fitq2ExpertKey = struct { layer: usize, expert: usize };

fn parseFitq2ExpertGateUpKey(key: []const u8) ?Fitq2ExpertKey {
    const pfx = "layers.";
    const sfx = ".gate_up";
    if (!std.mem.startsWith(u8, key, pfx) or !std.mem.endsWith(u8, key, sfx)) return null;
    const mid = key[pfx.len .. key.len - sfx.len];
    const sep = ".ffn.experts.";
    const pos = std.mem.indexOf(u8, mid, sep) orelse return null;
    const layer = std.fmt.parseInt(usize, mid[0..pos], 10) catch return null;
    const expert = std.fmt.parseInt(usize, mid[pos + sep.len ..], 10) catch return null;
    return .{ .layer = layer, .expert = expert };
}

fn parseFitq2StatsHeatOrder(
    allocator: std.mem.Allocator,
    json: []const u8,
    num_layers: usize,
    n_routed_experts: usize,
) !?LoadedFitq2HeatOrder {
    if (num_layers == 0 or n_routed_experts == 0) return null;
    const total = try std.math.mul(usize, num_layers, n_routed_experts);
    const counts = try allocator.alloc(u64, total);
    defer allocator.free(counts);
    const seen = try allocator.alloc(bool, total);
    defer allocator.free(seen);
    @memset(counts, 0);
    @memset(seen, false);
    var seen_count: usize = 0;

    var scanner = std.json.Scanner.initCompleteInput(allocator, json);
    defer scanner.deinit();
    var depth: usize = 0;
    var in_stats = false;
    var stats_depth: usize = 0;
    var cur_entry: ?Fitq2ExpertKey = null;
    var cur_entry_depth: usize = 0;
    var want_n = false;

    while (true) {
        const tok = scanner.next() catch return null;
        switch (tok) {
            .end_of_document => break,
            .object_begin => depth += 1,
            .object_end => {
                if (in_stats and cur_entry != null and depth == cur_entry_depth) {
                    cur_entry = null;
                    want_n = false;
                }
                if (in_stats and depth == stats_depth) {
                    in_stats = false;
                }
                if (depth > 0) depth -= 1;
            },
            .string, .allocated_string => |s| {
                if (!in_stats and depth == 1 and std.mem.eql(u8, s, "stats")) {
                    in_stats = true;
                    stats_depth = 2;
                } else if (in_stats and depth == stats_depth and cur_entry == null) {
                    if (parseFitq2ExpertGateUpKey(s)) |e| {
                        if (e.layer < num_layers and e.expert < n_routed_experts) {
                            cur_entry = e;
                            cur_entry_depth = stats_depth + 1;
                        }
                    }
                } else if (in_stats and cur_entry != null and depth == cur_entry_depth) {
                    want_n = std.mem.eql(u8, s, "n");
                } else {
                    want_n = false;
                }
            },
            .number, .allocated_number => |num_s| {
                if (want_n) {
                    want_n = false;
                    if (cur_entry) |e| {
                        const idx = e.layer * n_routed_experts + e.expert;
                        const val = std.fmt.parseInt(u64, num_s, 10) catch blk_f: {
                            const f = std.fmt.parseFloat(f64, num_s) catch return null;
                            if (!(f >= 0)) return null;
                            break :blk_f @as(u64, @intFromFloat(f));
                        };
                        if (!seen[idx]) {
                            seen[idx] = true;
                            seen_count += 1;
                        }
                        counts[idx] = val;
                    }
                }
            },
            else => {
                if (want_n) want_n = false;
            },
        }
    }
    if (seen_count != total) return null;
    return try buildHeatOrderFromCounts(allocator, counts, num_layers, n_routed_experts, "fitq_stats.json");
}

const Fitq2LptPerms = struct {
    allocator: std.mem.Allocator,
    perms: [][]u32,
    source_tag: []const u8 = "fitq_stats.json",

    fn deinit(self: Fitq2LptPerms) void {
        for (self.perms) |p| self.allocator.free(p);
        self.allocator.free(self.perms);
    }
};

fn buildPermsFromCounts(
    allocator: std.mem.Allocator,
    counts: []const u64,
    num_layers: usize,
    n_routed_experts: usize,
    tp_world: u32,
    source_tag: []const u8,
) !Fitq2LptPerms {
    const perms = try allocator.alloc([]u32, num_layers);
    var built: usize = 0;
    errdefer {
        for (perms[0..built]) |p| allocator.free(p);
        allocator.free(perms);
    }
    for (0..num_layers) |li| {
        const layer_counts = counts[li * n_routed_experts ..][0..n_routed_experts];
        perms[li] = try fitq2_experts.buildLptEpPerm(allocator, layer_counts, tp_world, @intCast(li));
        built += 1;
    }
    return .{ .allocator = allocator, .perms = perms, .source_tag = source_tag };
}

fn buildPermsFromOrder(
    allocator: std.mem.Allocator,
    order: []const []const u32,
    num_layers: usize,
    n_routed_experts: usize,
    tp_world: u32,
    source_tag: []const u8,
) !Fitq2LptPerms {
    if (order.len != num_layers) return error.InvalidFitq2ExpertOrder;
    const counts = try allocator.alloc(u64, num_layers * n_routed_experts);
    defer allocator.free(counts);
    const seen = try allocator.alloc(bool, n_routed_experts);
    defer allocator.free(seen);
    for (0..num_layers) |li| {
        if (order[li].len != n_routed_experts) return error.InvalidFitq2ExpertOrder;
        @memset(seen, false);
        const dst = counts[li * n_routed_experts ..][0..n_routed_experts];
        for (order[li], 0..) |eid, rank_pos| {
            if (eid >= n_routed_experts or seen[eid]) return error.InvalidFitq2ExpertOrder;
            seen[eid] = true;
            dst[eid] = n_routed_experts - rank_pos;
        }
    }
    return buildPermsFromCounts(allocator, counts, num_layers, n_routed_experts, tp_world, source_tag);
}

test "buildPermsFromOrder rejects duplicate, out-of-range, and short order rows" {
    const t = std.testing;
    const dup_rows = [_][]const u32{&.{ 0, 1, 1, 3 }};
    try t.expectError(error.InvalidFitq2ExpertOrder, buildPermsFromOrder(t.allocator, &dup_rows, 1, 4, 2, "dup"));
    const oob_rows = [_][]const u32{&.{ 0, 1, 2, 4 }};
    try t.expectError(error.InvalidFitq2ExpertOrder, buildPermsFromOrder(t.allocator, &oob_rows, 1, 4, 2, "oob"));
    const short_rows = [_][]const u32{&.{ 0, 1, 2 }};
    try t.expectError(error.InvalidFitq2ExpertOrder, buildPermsFromOrder(t.allocator, &short_rows, 1, 4, 2, "short"));
    const valid_rows = [_][]const u32{&.{ 3, 1, 2, 0 }};
    const perms = try buildPermsFromOrder(t.allocator, &valid_rows, 1, 4, 2, "ok");
    defer perms.deinit();
    try t.expectEqual(@as(usize, 4), perms.perms[0].len);
}

pub fn checkpointIdentity(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_path: []const u8,
    mc: *const model_config.ModelConfig,
    qmode: QuantMode,
) !expert_profile_mod.CheckpointIdentity {
    const fp = try expert_profile_mod.computeCheckpointFingerprint(allocator, io, model_path);
    const trimmed = std.mem.trimEnd(u8, model_path, "/\\");
    const base = std.fs.path.basename(trimmed);
    return .{
        .model_id = if (base.len > 0) base else "deepseek41",
        .checkpoint_fingerprint = fp,
        .arch = "deepseek41",
        .quant_format = @tagName(qmode),
        .num_layers = mc.num_hidden_layers,
        .n_routed_experts = mc.n_routed_experts,
    };
}

fn loadFitq2LptPerms(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_path: []const u8,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    expert_profile_path: ?[]const u8,
    expert_profile_save_path: ?[]const u8,
) !?Fitq2LptPerms {
    const num_layers = mc.num_hidden_layers;
    const n_routed_experts = mc.n_routed_experts;
    if (tp_world <= 1 or n_routed_experts == 0 or (n_routed_experts % tp_world) != 0) return null;

    // Strict precedence: HIX2_DS41_FITQ2_EXPERT_ORDER env > loaded ExpertProfile > fitq_stats.json.
    const has_env_order = util.env.getSlice("HIX2_DS41_FITQ2_EXPERT_ORDER") != null;
    switch (resolveFitq2OrderSource(has_env_order, expert_profile_path != null, true)) {
        .env_order => return null,
        .expert_profile => {
            const ep_path = expert_profile_path.?;
            const id = try checkpointIdentity(allocator, io, model_path, mc, .fitq2);
            defer allocator.free(id.checkpoint_fingerprint);
            if (try expert_profile_mod.ExpertProfile.loadWithBootstrapForCheckpoint(allocator, io, ep_path, expert_profile_save_path, id)) |prof_val| {
                var prof = prof_val;
                defer prof.deinit();
                if (prof.has_counts) {
                    const counts = try prof.weightedCountsAlloc(allocator, expert_profile_mod.DEFAULT_PHASE_WEIGHTS);
                    defer allocator.free(counts);
                    return try buildPermsFromCounts(allocator, counts, num_layers, n_routed_experts, tp_world, "expert-profile");
                }
                return try buildPermsFromOrder(allocator, prof.order(), num_layers, n_routed_experts, tp_world, "expert-profile-legacy");
            }
            // Missing file with load_path == save_path bootstraps cleanly from fitq_stats.json.
        },
        .fitq_stats, .none => {},
    }

    const stats_path = try std.fmt.allocPrint(allocator, "{s}/fitq_stats.json", .{model_path});
    defer allocator.free(stats_path);
    const json = std.Io.Dir.cwd().readFileAlloc(io, stats_path, allocator, .limited(32 * 1024 * 1024)) catch return null;
    defer allocator.free(json);
    const counts = (try fitq2_experts.parseFitq2StatsCounts(allocator, json, num_layers, n_routed_experts)) orelse return null;
    defer allocator.free(counts);
    return try buildPermsFromCounts(allocator, counts, num_layers, n_routed_experts, tp_world, "fitq_stats.json");
}

fn loadFitq2HeatOrder(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_path: []const u8,
    mc: *const model_config.ModelConfig,
    num_layers: usize,
    n_routed_experts: usize,
    expert_profile_path: ?[]const u8,
    expert_profile_save_path: ?[]const u8,
) !?LoadedFitq2HeatOrder {
    // Strict precedence: HIX2_DS41_FITQ2_EXPERT_ORDER env > loaded ExpertProfile > fitq_stats.json.
    const env_order_path = util.env.getSlice("HIX2_DS41_FITQ2_EXPERT_ORDER");
    switch (resolveFitq2OrderSource(env_order_path != null, expert_profile_path != null, true)) {
        .env_order => {
            const path = env_order_path.?;
            const json = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(2 * 1024 * 1024));
            defer allocator.free(json);
            const parsed = try std.json.parseFromSlice(Fitq2HeatOrder, allocator, json, .{});
            errdefer parsed.deinit();
            if (parsed.value.len != num_layers) return error.InvalidFitq2ExpertOrder;
            return .{ .allocator = allocator, .parsed = parsed, .source_tag = "env:HIX2_DS41_FITQ2_EXPERT_ORDER" };
        },
        .expert_profile => {
            const ep_path = expert_profile_path.?;
            const id = try checkpointIdentity(allocator, io, model_path, mc, .fitq2);
            defer allocator.free(id.checkpoint_fingerprint);
            if (try expert_profile_mod.ExpertProfile.loadWithBootstrapForCheckpoint(allocator, io, ep_path, expert_profile_save_path, id)) |prof_val| {
                var prof = prof_val;
                defer prof.deinit();
                if (prof.has_counts) {
                    const counts = try prof.weightedCountsAlloc(allocator, expert_profile_mod.DEFAULT_PHASE_WEIGHTS);
                    defer allocator.free(counts);
                    return try buildHeatOrderFromCounts(allocator, counts, num_layers, n_routed_experts, "expert-profile");
                }
                return try cloneHeatOrder(allocator, prof.order(), num_layers, n_routed_experts, "expert-profile-legacy");
            }
            // Missing file with load_path == save_path bootstraps cleanly from fitq_stats.json.
        },
        .fitq_stats, .none => {},
    }
    const stats_path = try std.fmt.allocPrint(allocator, "{s}/fitq_stats.json", .{model_path});
    defer allocator.free(stats_path);
    const json = std.Io.Dir.cwd().readFileAlloc(io, stats_path, allocator, .limited(32 * 1024 * 1024)) catch return null;
    defer allocator.free(json);
    return try parseFitq2StatsHeatOrder(allocator, json, num_layers, n_routed_experts);
}

pub fn measureModelFootprintIo(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_path: []const u8,
    mc_in: model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
    allow_no_engram: bool,
) !ModelFootprint {
    return measureModelFootprintIoEx(allocator, io, model_path, mc_in, tp_world, tp_rank, allow_no_engram, null, null);
}

pub fn measureModelFootprintIoEx(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_path: []const u8,
    mc_in: model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
    allow_no_engram: bool,
    expert_profile_path: ?[]const u8,
    expert_profile_save_path: ?[]const u8,
) !ModelFootprint {
    const qmode = try QuantMode.fromModelConfig(&mc_in);
    if (qmode != .fitq2) return measureModelFootprintEx(allocator, model_path, mc_in, tp_world, tp_rank, allow_no_engram);

    var dir = try SafetensorsDir.open(allocator, model_path);
    defer dir.deinit();
    const src: TensorSource = .{ .dir = &dir };
    var opened = try fitq_loader_common.openFitq2HeaderAndConfig(allocator, io, model_path, .deepseek41);
    defer opened.hdr.deinit();
    const fsrc: fitq_loader_common.Fitq2Source = .{ .head = &opened.hdr.head, .dir_path = model_path };
    const prev = fitq2_load_src;
    fitq2_load_src = &fsrc;
    defer fitq2_load_src = prev;

    const mc = try resolveEffectiveModelConfig(src, mc_in);
    const shard_mode = sharedShardModeFromEnv(util.env.getDsv41SharedShardMode());
    const plan = try planTpShardingEx(&mc, tp_world, tp_rank, shard_mode);
    const embed_b: usize = @as(usize, mc.vocab_size) * mc.hidden_size * 2;
    const head_b: usize = @as(usize, plan.head_vocab_local) * mc.hidden_size * 2;
    const norm_b: usize = if (plan.head_vocab_local > 0) ((try getTensorMeta(src, "norm.weight")) orelse return error.MissingTensor).byte_len else 0;

    const layer_geoms = try allocator.alloc(expert_pager.Ds41LayerGeom, mc.num_hidden_layers);
    errdefer allocator.free(layer_geoms);
    const compact_enabled = fitq2_experts.compactResidencyEnabled();
    const compact_totals: []usize = if (compact_enabled and plan.n_experts_local > 0)
        try allocator.alloc(usize, plan.n_experts_local)
    else
        &.{};
    errdefer if (compact_totals.len > 0) allocator.free(compact_totals);
    if (compact_totals.len > 0) @memset(compact_totals, 0);
    const heat_order = if (compact_enabled)
        try loadFitq2HeatOrder(allocator, io, model_path, &mc, mc.num_hidden_layers, mc.n_routed_experts, expert_profile_path, expert_profile_save_path)
    else
        null;
    defer if (heat_order) |order| order.deinit();
    // Paired TP4 has two expert owners. Balance their shared IDs once per pair.
    const lpt_perms = if (plan.moe_is_ep and plan.moe_ep_world > 1)
        try loadFitq2LptPerms(allocator, io, model_path, &mc, plan.moe_ep_world, expert_profile_path, expert_profile_save_path)
    else
        null;
    defer if (lpt_perms) |lp| lp.deinit();
    const has_engram_cfg = !allow_no_engram and (mc.engram_layer_mask != 0 or mc.engram_layer_ids_len > 0);
    const hc = @max(mc.hc_count, 4);
    var dense_b: usize = 0;
    var exp_b: usize = 0;
    const peer_compact_all: []usize = if (compact_enabled and lpt_perms != null and plan.moe_is_ep and tp_world > 1 and plan.n_experts_local > 0)
        try allocator.alloc(usize, @as(usize, tp_world) * plan.n_experts_local)
    else
        &.{};
    defer if (peer_compact_all.len > 0) allocator.free(peer_compact_all);
    if (peer_compact_all.len > 0) @memset(peer_compact_all, 0);
    for (0..mc.num_hidden_layers) |li| {
        const l: u32 = @intCast(li);
        dense_b += try measureLayerDenseBytes(src, &mc, qmode, plan, l);
        if (has_engram_cfg and isEngramLayerConfigured(&mc, l)) {
            var nb: [96]u8 = undefined;
            const wkv = try fsrc.lookupMeta(try std.fmt.bufPrint(&nb, "layers.{d}.engram.wkv.weight", .{l}));
            const rows: u32 = @intCast(wkv.shape[0] / @max(tp_world, 1));
            const wkv_pfx = try std.fmt.bufPrint(&nb, "layers.{d}.engram.wkv", .{l});
            dense_b += (try fitq2_dense.matBytes(&fsrc, wkv_pfx, .{ .row_count = if (tp_world > 1) rows else 0 })) +
                @as(usize, hc) * mc.hidden_size * @sizeOf(f32) + 6 * 256;
        }
        var lp = try fitq2_experts.LayerPlan.resolveWithPerm(allocator, fsrc, &mc, plan, l, if (lpt_perms) |perms| perms.perms[li] else null);
        defer lp.deinit();
        if (compact_enabled) {
            if (lpt_perms == null) {
                if (heat_order) |order| try lp.stageByHeat(order.layers()[li]);
            }
            if (lp.experts.len != compact_totals.len) return error.InvalidFitq2ExpertPlacement;
            for (lp.experts, compact_totals, 0..) |expert, *total, ei| {
                const slab = try expert_pager.computeFitqExpertSlabBytes(expert.layout());
                total.* = try std.math.add(usize, total.*, slab);
                if (peer_compact_all.len > 0) {
                    const idx = @as(usize, tp_rank) * plan.n_experts_local + ei;
                    peer_compact_all[idx] = try std.math.add(usize, peer_compact_all[idx], slab);
                }
            }
        }
        var max_page: usize = try lp.pageBytes();
        if (lpt_perms) |perms| {
            if (plan.moe_is_ep and tp_world > 1) {
                for (0..tp_world) |pr| {
                    if (pr == tp_rank) continue;
                    const peer_plan = try planTpShardingEx(&mc, tp_world, @intCast(pr), shard_mode);
                    var peer_lp = try fitq2_experts.LayerPlan.resolveWithPerm(allocator, fsrc, &mc, peer_plan, l, perms.perms[li]);
                    defer peer_lp.deinit();
                    if (peer_compact_all.len > 0) {
                        if (peer_lp.experts.len != plan.n_experts_local) return error.InvalidFitq2ExpertPlacement;
                        for (peer_lp.experts, 0..) |expert, ei| {
                            const slab = try expert_pager.computeFitqExpertSlabBytes(expert.layout());
                            const idx = pr * plan.n_experts_local + ei;
                            peer_compact_all[idx] = try std.math.add(usize, peer_compact_all[idx], slab);
                        }
                    }
                    max_page = @max(max_page, try peer_lp.pageBytes());
                }
            }
        }
        const page = max_page;
        layer_geoms[li] = .{ .slot_stride_bytes = page, .total_expert_bytes = page * plan.n_experts_local };
        dense_b += lp.bankBytes();
        exp_b += page * plan.n_experts_local + 256 * 1024;
    }
    if (peer_compact_all.len > 0) {
        // Bound every prefix slot conservatively by the worst-case EP rank so no peer rank OOMs.
        for (0..tp_world) |pr| {
            for (compact_totals, 0..) |*total, ei| {
                total.* = @max(total.*, peer_compact_all[pr * plan.n_experts_local + ei]);
            }
        }
    }
    return .{
        .mc = mc,
        .quant_mode = qmode,
        .tp_plan = plan,
        .globals_bytes = embed_b + head_b + norm_b + 64 * 1024,
        .embed_bytes = embed_b,
        .dense_bytes = dense_b,
        .layer_geoms = layer_geoms,
        .experts_resident_bytes = exp_b,
        .fitq2_compact_expert_bytes = compact_totals,
    };
}

pub fn measureModelFootprintEx(
    allocator: std.mem.Allocator,
    model_path: []const u8,
    mc_in: model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
    allow_no_engram: bool,
) !ModelFootprint {
    var dir_opt: ?SafetensorsDir = null;
    defer if (dir_opt) |*d| d.deinit();
    var pack_opt: ?hix2pack.Hix2PackStream = null;
    defer if (pack_opt) |*p| p.deinit();

    const qmode = try QuantMode.fromModelConfig(&mc_in);
    // FITQ2 opens its container, which needs an Io: use measureModelFootprintIo.
    if (qmode == .fitq2) return error.Fitq2FootprintNeedsIo;
    const src: TensorSource = if (std.mem.endsWith(u8, model_path, ".hix2pack")) blk: {
        pack_opt = try hix2pack.Hix2PackStream.open(allocator, model_path, false, false);
        break :blk .{ .pack = &(pack_opt.?) };
    } else blk: {
        dir_opt = try SafetensorsDir.open(allocator, model_path);
        if (qmode == .trellismx) {
            _ = try dir_opt.?.applyOverlayIfExists("model-qad-engram-norm-delta.safetensors");
        }
        break :blk .{ .dir = &(dir_opt.?) };
    };
    const mc = try resolveEffectiveModelConfig(src, mc_in);
    const plan = try planTpShardingEx(&mc, tp_world, tp_rank, sharedShardModeFromEnv(util.env.getDsv41SharedShardMode()));

    const emb_m = (try getTensorMeta(src, "embed.weight")) orelse return error.MissingTensor;
    const head_m = if (plan.head_vocab_local > 0) (try getTensorMeta(src, "head.weight")) orelse return error.MissingTensor else null;
    const norm_m = if (plan.head_vocab_local > 0) (try getTensorMeta(src, "norm.weight")) orelse return error.MissingTensor else null;
    const head_b: usize = if (head_m) |hm| (hm.byte_len * plan.head_vocab_local) / @max(@as(usize, mc.vocab_size), 1) else 0;
    const globals_b = emb_m.byte_len + head_b +
        (if (norm_m) |nm| nm.byte_len else 0) +
        64 * 1024;

    var dense_b: usize = 0;
    const layer_geoms = try allocator.alloc(expert_pager.Ds41LayerGeom, mc.num_hidden_layers);
    errdefer allocator.free(layer_geoms);
    const has_engram_cfg = !allow_no_engram and (mc.engram_layer_mask != 0 or mc.engram_layer_ids_len > 0);
    var exp_b: usize = 0;
    for (0..mc.num_hidden_layers) |li| {
        const l: u32 = @intCast(li);
        const engram_b: usize = if (has_engram_cfg and src == .dir and isEngramLayerConfigured(&mc, l))
            try measureEngramLayerBytes(allocator, src.dir, l, plan.tp_world)
        else
            0;
        dense_b += (try measureLayerDenseBytes(src, &mc, qmode, plan, l)) + engram_b;
        const g = try measureLayerExpertGeom(allocator, model_path, src, &mc, qmode, plan, l);
        layer_geoms[li] = g;
        const layer_res_exp = if (qmode == .hi2_v6 or qmode == .trellismx)
            (if (g.total_expert_bytes > 0) g.total_expert_bytes else g.slot_stride_bytes * plan.n_experts_local)
        else
            expert_pager.Ds41MoePager.computeMxfpLayout(g, plan.n_experts_local).total_bytes;
        exp_b += layer_res_exp + 256 * 1024;
    }

    return .{
        .mc = mc,
        .quant_mode = qmode,
        .tp_plan = plan,
        .globals_bytes = globals_b,
        .embed_bytes = emb_m.byte_len,
        .dense_bytes = dense_b,
        .layer_geoms = layer_geoms,
        .experts_resident_bytes = exp_b,
    };
}

// ---------------------------------------------------------------------------
// Loader Entrypoints
// ---------------------------------------------------------------------------

pub fn isUnsupportedPackPath(model_path: []const u8) bool {
    return std.mem.endsWith(u8, model_path, ".hix2pack") or
        std.mem.endsWith(u8, model_path, ".fitq") or
        std.mem.endsWith(u8, model_path, ".gguf");
}

pub fn isUnsupportedContainerPath(model_path: []const u8) bool {
    return std.mem.endsWith(u8, model_path, ".fitq") or
        std.mem.endsWith(u8, model_path, ".gguf");
}

pub fn loadFromDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    mem_kind: hal.MemKind,
    model_dir: []const u8,
    mc: model_config.ModelConfig,
    out_log: anytype,
) !DeepSeek41Weights {
    return loadFromDirWithOptions(allocator, io, device, mem_kind, model_dir, mc, .{}, out_log);
}

pub fn loadFromDirWithOptions(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    mem_kind: hal.MemKind,
    model_dir: []const u8,
    mc: model_config.ModelConfig,
    opts: LoadOptions,
    out_log: anytype,
) !DeepSeek41Weights {
    if (isUnsupportedPackPath(model_dir)) return error.UnsupportedPackFormat;
    if (!mc.quant_format.isHi2V6() and !mc.quant_format.isMxfp() and !mc.quant_format.isTrellisMx()) return error.UnsupportedQuantMethod;
    return loadFromPathEx(allocator, io, device, 0, mem_kind, model_dir, mc, 1, 0, null, opts, out_log);
}

fn reqLocation(allocator: std.mem.Allocator, dir: *SafetensorsDir, name: []const u8) !SafetensorsDir.TensorLocation {
    return (try dir.getTensorLocation(allocator, name)) orelse return error.MissingTensor;
}

fn reqScaleLocation(allocator: std.mem.Allocator, dir: *SafetensorsDir, prefix: []const u8) !SafetensorsDir.TensorLocation {
    var nb: [256]u8 = undefined;
    if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "{s}.scale", .{prefix}))) |loc| return loc;
    if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "{s}.weight_scale_inv", .{prefix}))) |loc| return loc;
    return error.MissingQuantScale;
}

fn preadLocationF32Alloc(allocator: std.mem.Allocator, loc: *const SafetensorsDir.TensorLocation) ![]f32 {
    const raw = try engram_mod.preadFileRangeAlloc(allocator, loc.shard_path, loc.file_offset, loc.byte_len);
    defer allocator.free(raw);
    var n: usize = 1;
    for (loc.shapeSlice()) |d| n *= d;
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    switch (loc.dtype) {
        .f32 => {
            if (raw.len != n * 4) return error.LengthMismatch;
            @memcpy(std.mem.sliceAsBytes(out), raw);
        },
        .f16 => {
            if (raw.len != n * 2) return error.LengthMismatch;
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                out[i] = @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .bf16 => {
            if (raw.len != n * 2) return error.LengthMismatch;
            for (0..n) |i| {
                const bits: u32 = @as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16;
                out[i] = @bitCast(bits);
            }
        },
        else => return error.UnsupportedDType,
    }
    return out;
}

fn loadEngramMxfp8ViaPread(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    dir: *const SafetensorsDir,
    prefix: []const u8,
    tp_world: u32,
    tp_rank: u32,
) !struct { mat: mtp_mod.Mxfp8MatrixGpu, sharded: bool, row_start: u32, total_rows: u32 } {
    var nb: [256]u8 = undefined;
    const w_name = try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix});
    var w_loc = (try dir.getTensorLocation(allocator, w_name)) orelse return error.MissingEngramWeights;
    defer w_loc.deinit(allocator);
    const s_name = try std.fmt.bufPrint(&nb, "{s}.scale", .{prefix});
    var s_loc = (try dir.getTensorLocation(allocator, s_name)) orelse return error.MissingEngramWeights;
    defer s_loc.deinit(allocator);

    if (w_loc.dtype != .f8_e4m3 or s_loc.dtype != .f8_e8m0) return error.UnsupportedDType;
    if (w_loc.ndim != 2) return error.InvalidShape;
    const n_rows: u32 = @intCast(w_loc.shape[0]);
    const k_cols: u32 = @intCast(w_loc.shape[1]);
    const scale_2d32 = (s_loc.ndim >= 2 and s_loc.shape[0] * 32 == n_rows);
    const s_total_rows: u32 = if (scale_2d32) n_rows / 32 else n_rows;
    if (s_total_rows == 0 or (s_loc.byte_len % s_total_rows) != 0) return error.InvalidShape;

    const shard_div = engramWkvShardDivisor(n_rows, tp_world);
    const sharded = (shard_div > 1);
    const row_count: u32 = n_rows / shard_div;
    const row_start: u32 = if (sharded) tp_rank * row_count else 0;

    const w_off: u64 = w_loc.file_offset + @as(u64, row_start) * k_cols;
    const w_len: usize = @as(usize, row_count) * k_cols;
    const s_row_bytes: usize = s_loc.byte_len / s_total_rows;
    const s_r0: u32 = if (scale_2d32) row_start / 32 else row_start;
    const s_rn: u32 = if (scale_2d32) row_count / 32 else row_count;
    const s_off: u64 = s_loc.file_offset + @as(u64, s_r0) * s_row_bytes;
    const s_len: usize = @as(usize, s_rn) * s_row_bytes;

    const w_raw = try engram_mod.preadFileRangeAlloc(allocator, w_loc.shard_path, w_off, w_len);
    defer allocator.free(w_raw);
    const s_raw = try engram_mod.preadFileRangeAlloc(allocator, s_loc.shard_path, s_off, s_len);
    defer allocator.free(s_raw);

    const q_slice = try arena.allocUpload(device, w_raw, 256);
    const sc_slice = try arena.allocUpload(device, s_raw, 256);
    return .{
        .mat = .{
            .q_va = q_slice.va,
            .sc_va = sc_slice.va,
            .n_rows = row_count,
            .k_cols = k_cols,
            .group_size = 32,
            .scale_2d32 = scale_2d32,
        },
        .sharded = sharded,
        .row_start = row_start,
        .total_rows = n_rows,
    };
}

/// Wraps a host F16 `[rows, cols]` table as an owned TensorView so the F16/BF16 upload
/// helpers take FITQ2-decoded embed and head rows unchanged.
fn tensorViewFromF16(allocator: std.mem.Allocator, vals: []const f16, rows: usize, cols: usize) !TensorView {
    if (vals.len != rows * cols) return error.InvalidShape;
    const buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), vals.len * 2);
    @memcpy(buf, std.mem.sliceAsBytes(vals));
    var meta: TensorMeta = .{ .dtype = .f16, .ndim = 2, .shape = @splat(0), .byte_len = buf.len };
    meta.shape[0] = rows;
    meta.shape[1] = cols;
    return .{ .allocator = allocator, .meta = meta, .bytes = buf, .owned_buf = buf };
}

pub fn loadFromPathEx(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    model_path: []const u8,
    mc_in: model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
    offload_cfg_opt: ?expert_pager.MoeOffloadConfig,
    opts: LoadOptions,
    out_log: anytype,
) !DeepSeek41Weights {
    if (isUnsupportedContainerPath(model_path)) return error.UnsupportedPackFormat;
    const is_metal = (device.gfxTarget(dev_idx) == hal.METAL_GFX_TARGET);
    const qmode = try QuantMode.fromModelConfig(&mc_in);

    var dir_opt: ?SafetensorsDir = null;
    defer if (dir_opt) |*d| d.deinit();
    var pack_opt: ?hix2pack.Hix2PackStream = null;
    defer if (pack_opt) |*p| p.deinit();

    const src: TensorSource = if (std.mem.endsWith(u8, model_path, ".hix2pack")) blk: {
        if (qmode == .hi2_v6 or qmode == .trellismx or is_metal) return error.UnsupportedPackFormat;
        pack_opt = try hix2pack.Hix2PackStream.open(allocator, model_path, false, false);
        break :blk .{ .pack = &(pack_opt.?) };
    } else blk: {
        dir_opt = try SafetensorsDir.open(allocator, model_path);
        if (qmode == .trellismx) {
            _ = try dir_opt.?.applyOverlayIfExists("model-qad-engram-norm-delta.safetensors");
        }
        break :blk .{ .dir = &(dir_opt.?) };
    };
    const mc = try resolveEffectiveModelConfig(src, mc_in);
    const plan = try planTpShardingEx(&mc, tp_world, tp_rank, sharedShardModeFromEnv(util.env.getDsv41SharedShardMode()));

    // FITQ2: open the container once per rank; packed/plain8 records load through it,
    // exact records through the same safetensors directory as before.
    var fitq2_opened: ?fitq_loader_common.OpenedFitq2Container = null;
    defer if (fitq2_opened) |*o| o.c.close();
    var fitq2_src_store: fitq_loader_common.Fitq2Source = undefined;
    const prev_fitq2_src = fitq2_load_src;
    defer fitq2_load_src = prev_fitq2_src;
    if (qmode == .fitq2) {
        if (src != .dir or is_metal) return error.UnsupportedPackFormat;
        fitq2_opened = try fitq_loader_common.openFitq2ContainerAndConfig(allocator, io, model_path, .deepseek41, false);
        const oc = &fitq2_opened.?;
        fitq2_src_store = .{ .head = &oc.c.head, .c_opt = &oc.c, .dir_path = oc.dir_path };
        fitq2_load_src = &fitq2_src_store;
    }

    var engram_rt_opt: ?engram_mod.EngramRuntimeData = null;
    errdefer if (engram_rt_opt) |*er| er.deinit();
    const has_engram_cfg = !opts.allow_no_engram and (mc.engram_layer_mask != 0 or mc.engram_layer_ids_len > 0);
    if (has_engram_cfg and qmode == .fitq2) {
        const opened = &fitq2_opened.?;
        engram_rt_opt = try engram_mod.EngramRuntimeData.openFitq2(allocator, &mc, &opened.c, opened.dir_path, opts.tokenizer_path);
        if (tp_rank == 0) {
            try out_log.print("[dsv41-engram] attached {d} packed FITQ2 tables (compressed_vocab={d})\n", .{
                engram_rt_opt.?.layout.n_layers,
                engram_rt_opt.?.layout.compressed_vocab_size,
            });
            try out_log.flush();
        }
    } else if (has_engram_cfg) {
        const dir_ptr = if (dir_opt) |*d| d else return error.UnsupportedPackFormat;
        const default_tok = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{model_path});
        defer allocator.free(default_tok);
        const tok_path = opts.tokenizer_path orelse default_tok;
        var tok = try tokenizer_mod.BpeTokenizer.loadFromFile(allocator, tok_path);
        defer tok.deinit();
        var tmap = try engram_mod.buildCompressedTokenMap(allocator, &tok);
        errdefer tmap.deinit(allocator);
        const layout = try engram_mod.EngramLayout.fromConfig(&mc, &tmap);
        var nvme = engram_mod.EngramNvmeStore.init(allocator);
        errdefer nvme.deinit();

        var enb: [256]u8 = undefined;
        for (0..layout.n_layers) |ei| {
            const lid = layout.layers[ei].layer_id;
            var w_loc = (try dir_ptr.getTensorLocation(allocator, try std.fmt.bufPrint(&enb, "layers.{d}.engram.embed.weight", .{lid}))) orelse
                return error.MissingEngramWeights;
            defer w_loc.deinit(allocator);
            var s_loc = (try dir_ptr.getTensorLocation(allocator, try std.fmt.bufPrint(&enb, "layers.{d}.engram.embed.scale", .{lid}))) orelse
                return error.MissingEngramWeights;
            defer s_loc.deinit(allocator);
            if (w_loc.dtype != .f8_e4m3 or s_loc.dtype != .f8_e8m0) return error.UnsupportedDType;
            if (w_loc.ndim != 2 or s_loc.ndim != 2) return error.InvalidShape;
            if (w_loc.shape[0] != layout.layers[ei].num_embeddings) return error.InvalidEngramTableRows;
            try nvme.registerLayerTable(
                ei,
                w_loc.shard_path,
                w_loc.file_offset,
                s_loc.shard_path,
                s_loc.file_offset,
                @intCast(w_loc.shape[0]),
                @intCast(w_loc.shape[1]),
                @intCast(s_loc.shape[1]),
            );
        }
        if (tp_rank == 0) {
            try out_log.print("[dsv41-engram] attached {d} NVMe MXFP8 tables (compressed_vocab={d})\n", .{
                layout.n_layers,
                tmap.compressed_vocab_size,
            });
            try out_log.flush();
        }
        engram_rt_opt = .{
            .tmap = tmap,
            .layout = layout,
            .nvme = nvme,
        };
    }

    const use_shared_emb = opts.host_embed and opts.shared_embed_va != 0;
    var emb_tv_opt: ?TensorView = if (use_shared_emb) null else if (qmode == .fitq2) blk_fe: {
        const vals = try fitq2_dense.embedF16Alloc(allocator, fitq2_load_src.?, &mc);
        defer allocator.free(vals);
        break :blk_fe try tensorViewFromF16(allocator, vals, mc.vocab_size, mc.hidden_size);
    } else try reqTensorView(allocator, src, "embed.weight");
    defer if (emb_tv_opt) |*et| et.deinit();
    // FITQ2 head is plain8: decode only this rank's vocabulary rows to F16 (the view starts at row 0).
    var head_tv_opt: ?TensorView = if (plan.head_vocab_local == 0) null else if (qmode == .fitq2) blk_fh: {
        const vals = try fitq2_dense.headF16RowsAlloc(allocator, fitq2_load_src.?, &mc, plan.head_vocab_offset, plan.head_vocab_local);
        defer allocator.free(vals);
        break :blk_fh try tensorViewFromF16(allocator, vals, plan.head_vocab_local, mc.hidden_size);
    } else try reqTensorView(allocator, src, "head.weight");
    defer if (head_tv_opt) |*ht| ht.deinit();
    var norm_tv_opt: ?TensorView = if (plan.head_vocab_local > 0) try reqTensorView(allocator, src, "norm.weight") else null;
    defer if (norm_tv_opt) |*nt| nt.deinit();

    const head_bytes: usize = if (head_tv_opt) |ht|
        (ht.bytes.len * plan.head_vocab_local) / @max(@as(usize, @intCast(ht.meta.shape[0])), 1)
    else
        0;
    const glob_size = (if (opts.host_embed) 0 else emb_tv_opt.?.bytes.len) +
        head_bytes +
        (if (norm_tv_opt) |nt| nt.bytes.len else 0) +
        64 * 1024;
    var globals_arena = try VramArena.init(device, dev_idx, glob_size, mem_kind);
    errdefer globals_arena.deinit(device);

    var embed_host_arena: ?VramArena = null;
    errdefer if (embed_host_arena) |*eha| eha.deinit(device);
    const emb: UploadedTensor = if (use_shared_emb)
        .{ .va = opts.shared_embed_va, .is_bf16 = opts.shared_embed_is_bf16 }
    else if (opts.host_embed) blk_he: {
        const he_kind: hal.MemKind = if (is_metal) .host_gpu_cached else .host_pinned;
        var eha = try VramArena.init(device, dev_idx, emb_tv_opt.?.bytes.len + 4096, he_kind);
        errdefer eha.deinit(device);
        const uploaded_emb = try uploadRawF16OrBf16(device, &eha, emb_tv_opt.?);
        embed_host_arena = eha;
        break :blk_he uploaded_emb;
    } else try uploadRawF16OrBf16(device, &globals_arena, emb_tv_opt.?);
    const head: UploadedTensor = if (head_tv_opt) |ht|
        try uploadRawF16OrBf16Rows(device, &globals_arena, ht, if (qmode == .fitq2) 0 else plan.head_vocab_offset, plan.head_vocab_local)
    else
        .{ .va = 0, .is_bf16 = false };
    const norm: UploadedTensor = if (norm_tv_opt) |nt| try uploadNormF16OrBf16(allocator, device, &globals_arena, nt) else .{ .va = 0, .is_bf16 = false };
    releaseSourceCache(src);
    if (tp_rank == 0) {
        try out_log.print("[dsv41-weights] rank={d}/{d} quant={s} host_embed={} globals resident={d:.2} GiB\n", .{
            tp_rank,
            tp_world,
            @tagName(qmode),
            opts.host_embed,
            @as(f64, @floatFromInt(globals_arena.usedBytes())) / (1024.0 * 1024.0 * 1024.0),
        });
        try out_log.flush();
    }

    const want_pager = if (offload_cfg_opt) |oc|
        (oc.vram_budget_mb > 0 or oc.vram_slots_per_layer > 0 or oc.vram_slots_total > 0)
    else
        false;
    if (want_pager and qmode == .trellismx) return error.UnsupportedQuantMethod;

    const layer_geoms = try allocator.alloc(expert_pager.Ds41LayerGeom, mc.num_hidden_layers);
    defer allocator.free(layer_geoms);
    if (qmode != .fitq2) {
        for (0..mc.num_hidden_layers) |li| layer_geoms[li] = try measureLayerExpertGeom(allocator, model_path, src, &mc, qmode, plan, @intCast(li));
    }

    var pager_opt: ?*expert_pager.Ds41MoePager = null;
    errdefer if (pager_opt) |ep| {
        ep.deinit();
        allocator.destroy(ep);
    };
    if (want_pager and qmode != .fitq2) {
        var eff_cfg = offload_cfg_opt.?;
        eff_cfg.dev_idx = dev_idx;
        eff_cfg.vram_kind = mem_kind;
        eff_cfg.min_slots_per_layer = @max(eff_cfg.min_slots_per_layer, mc.num_experts_per_tok);
        const ep_ptr = try allocator.create(expert_pager.Ds41MoePager);
        errdefer allocator.destroy(ep_ptr);
        ep_ptr.* = try expert_pager.Ds41MoePager.init(
            allocator,
            device,
            qmode.legacyExpertFormat() orelse return error.UnsupportedQuantMethod,
            layer_geoms,
            plan.n_experts_local,
            eff_cfg,
        );
        pager_opt = ep_ptr;
    }

    const fitq2_expert_plans: []fitq2_experts.LayerPlan = if (qmode == .fitq2)
        try allocator.alloc(fitq2_experts.LayerPlan, mc.num_hidden_layers)
    else
        &.{};
    var fitq2_layers_planned: usize = 0;
    var packed_layouts: [40]fitq2_experts.PackedLoan = undefined;
    var packed_slots: ?usize = null;
    defer if (fitq2_expert_plans.len != 0) {
        for (fitq2_expert_plans[0..fitq2_layers_planned]) |*layer| layer.deinit();
        allocator.free(fitq2_expert_plans);
    };
    var fitq2_copy_queue: ?hal.QueueHandle = null;
    errdefer if (fitq2_copy_queue) |queue| device.destroyQueue(queue);
    var fitq2_pager: ?*expert_pager.MoeExpertPager = null;
    var fitq2_vram_slots_per_layer: u32 = 0;
    var fitq2_kv_cold_weights: ?[40][fitq2_experts.KvLoan.max_pages]u64 = null;
    errdefer if (fitq2_pager) |pager| {
        pager.deinit();
        allocator.destroy(pager);
    };
    var fitq2_expert_vram: usize = 0;
    var fitq2_lpt_perms: ?Fitq2LptPerms = null;
    defer if (fitq2_lpt_perms) |lp| lp.deinit();
    var trellismx_perms: ?[][]u32 = null;
    defer if (trellismx_perms) |tp_perms| {
        for (tp_perms) |p| {
            if (p.len > 0) allocator.free(p);
        }
        allocator.free(tp_perms);
    };
    if (qmode == .trellismx and plan.moe_is_ep and tp_world > 1 and src == .dir and tp_rank == 0) {
        const tp_perms = try allocator.alloc([]u32, mc.num_hidden_layers);
        @memset(tp_perms, &.{});
        trellismx_perms = tp_perms;
    }
    if (qmode == .fitq2) {
        const heat_order = try loadFitq2HeatOrder(allocator, io, model_path, &mc, fitq2_expert_plans.len, mc.n_routed_experts, opts.expert_profile, opts.expert_profile_save);
        defer if (heat_order) |order| order.deinit();
        if (plan.moe_is_ep and plan.moe_ep_world > 1) {
            fitq2_lpt_perms = try loadFitq2LptPerms(allocator, io, model_path, &mc, plan.moe_ep_world, opts.expert_profile, opts.expert_profile_save);
        }
        if (fitq2_lpt_perms) |lp| {
            if (tp_rank == 0) {
                try out_log.print("[dsv41-fitq2] enabled 2D LPT EP expert balancing from {s}\n", .{lp.source_tag});
            }
        } else if (heat_order) |order| {
            if (tp_rank == 0) {
                try out_log.print("[dsv41-fitq2] preferring hot experts for static VRAM placement from {s}\n", .{order.source_tag});
            }
        }

        const page_bytes = try allocator.alloc(usize, fitq2_expert_plans.len);
        defer allocator.free(page_bytes);
        var max_page_bytes: usize = 0;
        for (fitq2_expert_plans, page_bytes, 0..) |*layer, *bytes, li| {
            layer.* = try fitq2_experts.LayerPlan.resolveWithPerm(allocator, fitq2_src_store, &mc, plan, @intCast(li), if (fitq2_lpt_perms) |lp| lp.perms[li] else null);
            fitq2_layers_planned += 1;
            if (fitq2_lpt_perms == null) {
                if (heat_order) |order| try layer.stageByHeat(order.layers()[li]);
            }
            bytes.* = try layer.pageBytes();
            max_page_bytes = @max(max_page_bytes, bytes.*);
        }
        var local_cfg = offload_cfg_opt;
        if (opts.fitq2_stage_prefill and opts.fitq2_bank_budget_bytes != 0) {
            if (local_cfg) |*oc| {
                if (fitq2_experts.wideLoanEnabled() and fitq2_experts.hotLoanEnabled() and
                    fitq2_experts.decodeStageEnabled() and !fitq2_experts.rankCacheEnabled() and
                    device.gfxTarget(dev_idx) == hal.parseGfxTarget("gfx1030") and
                    util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_PACK_LOAN") orelse "0"))
                {
                    const configured_hot = fitq2_experts.hotLoanSlots(tp_rank);
                    if (configured_hot == 24 and plan.fitq2PairBankEligible(true)) {
                        const hot = try fitq2_experts.PackedLoan.chooseHot(configured_hot, util.env.getSlice("HIX2_DS41_FITQ2_PACK_HOT"));
                        packed_slots = try fitq2_experts.PackedLoan.plan(plan.tp_world, plan.moe_tp_world, true, page_bytes, plan.n_experts_local, fitq2_experts.decodeStageSlots(), hot, &packed_layouts);
                        if (hot != configured_hot) {
                            const slots = packed_slots orelse return error.InvalidFitq2ExpertPlacement;
                            try out_log.print("[fitq2-pack-hot] rank={d} hot={d} slots={d}\n", .{ tp_rank, hot, slots });
                        }
                    }
                }
                const slots = packed_slots orelse fitq2_experts.prefillBankSlots(plan.n_experts_local, fitq2_expert_plans.len, tp_rank);
                const original = oc.vram_budget_mb;
                oc.vram_budget_mb = try localExpertBudget(plan.tp_world, plan.moe_tp_world, plan.fitq2PairBankEligible(packed_slots != null), original, opts.fitq2_bank_budget_bytes, slots, max_page_bytes);
                try out_log.print("[fitq2-bank] rank={d} original_mb={d} local_mb={d} slots={d} page={d} reserved={d}\n", .{ tp_rank, original, oc.vram_budget_mb, slots, max_page_bytes, opts.fitq2_bank_budget_bytes });
            }
        }
        const fixed_placement = try fitq2_experts.staticPlacement(page_bytes, plan.n_experts_local, local_cfg);
        var layer_slots: ?std.json.Parsed([4][40]u32) = null;
        defer if (layer_slots) |ls| ls.deinit();
        if (tp_world == 4 and plan.moe_tp_world == 2 and fitq2_expert_plans.len == 40 and
            heat_order != null and fitq2_experts.compactResidencyEnabled() and
            device.gfxTarget(dev_idx) == hal.parseGfxTarget("gfx1030"))
        {
            if (util.env.getSlice("HIX2_DS41_FITQ2_LAYER_SLOTS")) |path| {
                const json = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(16384));
                defer allocator.free(json);
                layer_slots = try std.json.parseFromSlice([4][40]u32, allocator, json, .{});
                try out_log.print("[fitq2-layer-slots] rank={d} counts={any}\n", .{ tp_rank, layer_slots.?.value[tp_rank] });
            }
        }
        // Build per-layer local expert heat counts aligned with `fitq2_expert_plans[li].experts[slot]`.
        var fitq2_local_counts: []u64 = &.{};
        defer if (fitq2_local_counts.len > 0) allocator.free(fitq2_local_counts);
        if (heat_order) |order| {
            if (order.owned_counts.len == fitq2_expert_plans.len * mc.n_routed_experts) {
                const lc = try allocator.alloc(u64, fitq2_expert_plans.len * plan.n_experts_local);
                for (fitq2_expert_plans, 0..) |*layer, li| {
                    for (layer.experts, 0..) |expert, slot| {
                        const striped_id: usize = @as(usize, expert.local_id) * plan.moe_ep_world + plan.moe_ep_rank;
                        const global_id: usize = if (fitq2_lpt_perms) |lp| lp.perms[li][striped_id] else striped_id;
                        lc[li * plan.n_experts_local + slot] = order.owned_counts[li * mc.n_routed_experts + global_id];
                    }
                }
                fitq2_local_counts = lc;
            }
        }
        const compact = if (fitq2_experts.compactResidencyEnabled())
            try fitq2_experts.CompactPlacement.withinStaticBudgetAuto(
                allocator,
                fitq2_expert_plans,
                page_bytes,
                fixed_placement,
                if (layer_slots) |*ls| &ls.value[tp_rank] else null,
                if (layer_slots == null and fitq2_local_counts.len > 0) fitq2_local_counts else null,
                @min(@as(u32, 8), fixed_placement.vram_slots),
            )
        else
            null;
        defer if (compact) |packed_layout| packed_layout.deinit(allocator);
        if (compact) |packed_layout| {
            if (layer_slots == null and fitq2_local_counts.len > 0) {
                var min_k: usize = std.math.maxInt(usize);
                var max_k: usize = 0;
                var sum_k: usize = 0;
                for (packed_layout.prefix) |row| {
                    const k = row.len + 1;
                    min_k = @min(min_k, k);
                    max_k = @max(max_k, k);
                    sum_k += k;
                }
                if (min_k != max_k) {
                    try out_log.print("[fitq2-auto-slots] rank={d} min={d} max={d} sum={d} vram={d}/{d} ram={d}/{d}\n", .{
                        tp_rank, min_k, max_k, sum_k, packed_layout.placement.vram_bytes, fixed_placement.vram_bytes, packed_layout.placement.ram_bytes, fixed_placement.ram_bytes,
                    });
                }
            }
        }
        const placement = if (compact) |packed_layout| packed_layout.placement else fixed_placement;
        if (fitq2_expert_plans.len == 40 and fitq2_local_counts.len == 40 * plan.n_experts_local) {
            var cw: [40][fitq2_experts.KvLoan.max_pages]u64 = @splat(@splat(0));
            for (0..40) |li| {
                const first_cold: usize = if (compact) |packed_layout| packed_layout.prefix[li].len + 1 else placement.vram_slots;
                for (0..fitq2_experts.KvLoan.max_pages) |p| {
                    const slot = first_cold + p;
                    if (slot < plan.n_experts_local) {
                        cw[li][p] = fitq2_local_counts[li * plan.n_experts_local + slot];
                    }
                }
            }
            fitq2_kv_cold_weights = cw;
        }
        fitq2_vram_slots_per_layer = placement.vram_slots;
        fitq2_expert_vram = placement.vram_bytes;
        fitq2_copy_queue = try device.createQueue(dev_idx, .normal);
        fitq2_pager = try fitq2_experts.initStaticPager(allocator, device, dev_idx, fitq2_copy_queue.?, mem_kind, plan.n_experts_local, placement.vram_slots, page_bytes, if (compact) |packed_layout| packed_layout.prefix else null);
        if (compact != null) {
            try out_log.print("[dsv41-fitq2] rank={d} compact resident experts/layer {d} -> {d} within fixed expert budget {d} bytes\n", .{
                tp_rank, fixed_placement.vram_slots, placement.vram_slots, fixed_placement.vram_bytes,
            });
        }
        if (opts.fitq2_stage_prefill and placement.vram_slots < plan.n_experts_local) {
            const cold = plan.n_experts_local - placement.vram_slots;
            const slots = packed_slots orelse fitq2_experts.prefillBankSlots(cold, fitq2_expert_plans.len, tp_rank);
            const bank_bytes = try std.math.mul(usize, slots, max_page_bytes);
            try fitq2_pager.?.reserveFixedPrefillStage(slots, bank_bytes, mem_kind);
            fitq2_expert_vram += 2 * bank_bytes;
            try out_log.print("[dsv41-fitq2] rank={d} prefill cold experts={d} slots/bank={d} bytes/bank={d}\n", .{ tp_rank, cold, slots, bank_bytes });
        }
        try out_log.print("[dsv41-fitq2] rank={d} experts/layer={d} vram_slots/layer={d} expert_vram_bytes={d} expert_ram_bytes={d}\n", .{
            tp_rank, plan.n_experts_local, placement.vram_slots, placement.vram_bytes, placement.ram_bytes,
        });
        try out_log.flush();
    }

    const layers = try allocator.alloc(LayerWeights, mc.num_hidden_layers);
    errdefer allocator.free(layers);
    var initialized_layers: usize = 0;
    errdefer {
        for (layers[0..initialized_layers]) |*lay| {
            allocator.free(lay.wo_a_groups);
            lay.arena.deinit(device);
        }
    }

    const legacy_expert_vram = if (pager_opt) |ep| ep.totalVramBytes() else 0;
    var total_vram: u64 = globals_arena.usedBytes() + legacy_expert_vram + fitq2_expert_vram;
    const o_rank: u32 = mc.o_lora_rank;
    const ne_loc: usize = plan.n_experts_local;
    const hd: u32 = mc.head_dim;

    var mtp_opt: ?mtp_mod.MtpWeights = null;
    errdefer if (mtp_opt) |*m| m.deinit();
    const mtp_ep_plan = mtp_mod.planMtpEpSharding(ds41_cfg.dsparkExperts(&mc), tp_world, tp_rank);
    const mtp_head_compat = mtp_mod.canUseMtpWithHeadPlan(ds41_cfg.dsparkExperts(&mc), tp_world, plan.head_sharded);
    const load_mtp_on_this_rank = mtp_head_compat and (mtp_ep_plan.is_ep or tp_rank == 0);
    if (!mtp_head_compat and (opts.speculator_mode == .mtp or opts.speculator_mode == .dspark)) {
        return error.UnsupportedTpGeometry;
    }
    if (!mtp_head_compat and opts.speculator_mode == .auto and tp_rank == 0) {
        if (dir_opt) |*dir_ptr| {
            const has_any = if (qmode == .fitq2 and fitq2_load_src != null)
                mtp_mod.MtpWeights.hasFitq2Mtp(fitq2_load_src.?)
            else
                mtp_mod.MtpWeights.hasMtpInDir(dir_ptr);
            if (has_any) {
                try out_log.print("[dsv41-mtp] skipped: head_sharded=true with non-EP DSpark fallback (expert count not divisible by tp_world)\n", .{});
                try out_log.flush();
            }
        }
    }
    var companion_dir: ?SafetensorsDir = null;
    defer if (companion_dir) |*dir| dir.deinit();
    if (load_mtp_on_this_rank) if (opts.mtp_model_path) |path| {
        companion_dir = try SafetensorsDir.open(allocator, path);
    };
    const mtp_dir = if (companion_dir) |*dir| dir else if (dir_opt) |*dir| dir else null;
    if (load_mtp_on_this_rank and mtp_dir != null) {
        const dir_ptr = mtp_dir.?;
        const use_fitq2_mtp = (companion_dir == null and qmode == .fitq2 and fitq2_load_src != null);
        const has_mtp_files = if (use_fitq2_mtp)
            mtp_mod.MtpWeights.hasFitq2Mtp(fitq2_load_src.?)
        else
            mtp_mod.MtpWeights.hasMtpInDir(dir_ptr);
        const want_mtp = switch (opts.speculator_mode) {
            .none => false,
            .mtp, .dspark => true,
            .auto => has_mtp_files,
            else => return error.UnsupportedSpeculatorMode,
        };
        if (want_mtp) {
            if (!has_mtp_files) return error.MissingMtpWeights;
            mtp_opt = if (use_fitq2_mtp)
                try mtp_mod.MtpWeights.loadFitq2FromSourceEx(
                    allocator,
                    device,
                    dev_idx,
                    mem_kind,
                    fitq2_load_src.?,
                    dir_ptr,
                    &mc,
                    mtp_ep_plan.ep_world,
                    mtp_ep_plan.ep_rank,
                    out_log,
                )
            else
                try mtp_mod.MtpWeights.loadFromDirEx(
                    allocator,
                    device,
                    dev_idx,
                    mem_kind,
                    dir_ptr,
                    &mc,
                    mtp_ep_plan.ep_world,
                    mtp_ep_plan.ep_rank,
                    out_log,
                );
            total_vram += mtp_opt.?.total_vram_bytes;
        }
    } else if (tp_rank == 0 and (opts.speculator_mode == .mtp or opts.speculator_mode == .dspark)) {
        return error.UnsupportedSpeculatorMode;
    }

    var moe_is_mxfp4 = (qmode == .mxfp4 or qmode == .mxfp4_mxfp8);
    if (is_metal and qmode != .hi2_v6 and qmode != .trellismx and dir_opt != null and ne_loc > 0 and mc.num_hidden_layers > 0) {
        var e0_loc = try reqLocation(allocator, &dir_opt.?, "layers.0.ffn.experts.0.w1.weight");
        defer e0_loc.deinit(allocator);
        moe_is_mxfp4 = (e0_loc.dtype == .i8 or (e0_loc.dtype == .u8 and e0_loc.shapeSlice().len == 2 and e0_loc.shape[1] == mc.hidden_size / 2));
    }

    var resident_moe_layers: u32 = mc.num_hidden_layers;
    var moe_pool_opt: ?*MxfpNvmeExpertPool = null;
    errdefer if (moe_pool_opt) |p| {
        p.deinit();
        allocator.destroy(p);
    };

    if (is_metal and pager_opt == null and qmode != .hi2_v6 and qmode != .trellismx and dir_opt != null and mc.num_hidden_layers > 0 and ne_loc > 0) {
        const w13_q_bytes: usize = if (moe_is_mxfp4) @as(usize, mc.intermediate_size) * (mc.hidden_size / 2) else @as(usize, mc.intermediate_size) * mc.hidden_size;
        const w13_sc_bytes: usize = @as(usize, mc.intermediate_size) * (mc.hidden_size / 32);
        const w2_q_bytes: usize = if (moe_is_mxfp4) @as(usize, mc.hidden_size) * (mc.intermediate_size / 2) else @as(usize, mc.hidden_size) * mc.intermediate_size;
        const w2_sc_bytes: usize = @as(usize, mc.hidden_size) * (mc.intermediate_size / 32);
        const per_exp_bytes = w13_q_bytes * 2 + w13_sc_bytes * 2 + w2_q_bytes + w2_sc_bytes;
        const per_moe_layer_bytes = ne_loc * (per_exp_bytes + 512);

        if (opts.moe_offload_pct) |pct| {
            const clamped_pct = @min(pct, @as(u8, 100));
            resident_moe_layers = (mc.num_hidden_layers * (@as(u32, 100) - clamped_pct)) / 100;
        } else {
            const vram_budget = device.gpuInfo(dev_idx).vram_bytes;
            if (vram_budget > 0) {
                var non_routed_bytes: usize = 0;
                for (0..mc.num_hidden_layers) |li| {
                    const l: u32 = @intCast(li);
                    const engram_b: usize = if (engram_rt_opt) |*er|
                        (if (er.layout.slotForLayer(l) != null) try measureEngramLayerBytes(allocator, &dir_opt.?, l, tp_world) else 0)
                    else
                        0;
                    non_routed_bytes += (try measureLayerDenseBytes(src, &mc, qmode, plan, l)) + engram_b;
                }
                const fixed_bytes: usize = @as(usize, @intCast(total_vram)) + non_routed_bytes + opts.kv_reserve_bytes + 2 * 1024 * 1024 * 1024;
                const full_bytes: usize = fixed_bytes + mc.num_hidden_layers * per_moe_layer_bytes;
                if (full_bytes > vram_budget) {
                    const default_slots: u32 = @max(mc.n_routed_experts, @as(u32, 1280));
                    const est_slots: usize = opts.moe_pool_slots orelse default_slots;
                    const pool_est = est_slots * per_exp_bytes + 64 * 1024;
                    const avail = if (vram_budget > fixed_bytes + pool_est) vram_budget - fixed_bytes - pool_est else 0;
                    resident_moe_layers = @min(mc.num_hidden_layers, @as(u32, @intCast(avail / per_moe_layer_bytes)));
                }
            }
        }

        if (resident_moe_layers < mc.num_hidden_layers) {
            const n_offloaded: u32 = mc.num_hidden_layers - resident_moe_layers;
            const total_off_exp: u32 = n_offloaded * mc.n_routed_experts;
            const default_slots: u32 = @min(@as(u32, 1280), @max(mc.n_routed_experts, total_off_exp));
            const pool_slots: u32 = opts.moe_pool_slots orelse default_slots;
            const pool_ptr = try allocator.create(MxfpNvmeExpertPool);
            {
                errdefer allocator.destroy(pool_ptr);
                pool_ptr.* = try MxfpNvmeExpertPool.init(
                    allocator,
                    device,
                    mem_kind,
                    n_offloaded,
                    mc.n_routed_experts,
                    mc.intermediate_size,
                    mc.hidden_size,
                    moe_is_mxfp4,
                    pool_slots,
                );
            }
            moe_pool_opt = pool_ptr;
            total_vram += pool_ptr.arena.usedBytes();
            try out_log.print("[dsv41-weights] hybrid MoE: resident_layers={d}/{d} offloaded={d} nvme_pool_slots={d} ({d:.2} GiB)\n", .{
                resident_moe_layers,
                mc.num_hidden_layers,
                n_offloaded,
                pool_slots,
                @as(f64, @floatFromInt(pool_ptr.arena.usedBytes())) / (1024.0 * 1024.0 * 1024.0),
            });
            try out_log.flush();
        }
    }

    // FITQ2 normally copies each small packed slice on demand. On NFS a
    // single rank per EP group can hint the next whole layer for both
    // halves. Limit each advisory call and keep the original loader order.
    const read_ahead = fitq2_expert_plans.len > 0 and tp_world == 4 and plan.moe_tp_rank == 0 and
        device.gfxTarget(dev_idx) == hal.parseGfxTarget("gfx1030") and
        util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_READ_AHEAD") orelse "0");
    if (read_ahead) try out_log.print("[fitq2-read-ahead] rank={d} layers={d}\n", .{ tp_rank, fitq2_expert_plans.len });
    for (0..mc.num_hidden_layers) |li| {
        if (read_ahead and li + 1 < fitq2_expert_plans.len) {
            const first: usize = if (li == 0) 0 else li + 1;
            for (fitq2_expert_plans[first .. li + 2]) |*upcoming| {
                for (upcoming.experts) |*expert| {
                    for ([_][]const u8{ expert.gate_up.qdata_src_bytes, expert.down.qdata_src_bytes }) |data| {
                        var offset: usize = 0;
                        while (offset < data.len) : (offset += 1024 * 1024) {
                            st.SafetensorsFile.adviseWillNeed(data[offset..@min(data.len, offset + 1024 * 1024)]);
                        }
                    }
                }
            }
        }
        var nb: [256]u8 = undefined;
        const l: u32 = @intCast(li);
        const engram_slot: ?usize = if (engram_rt_opt) |*er| er.layout.slotForLayer(l) else null;
        const fitq2_engram: ?Fitq2EngramLayerPlan = if (engram_slot != null and qmode == .fitq2)
            try Fitq2EngramLayerPlan.resolve(&fitq2_src_store, &mc, &engram_rt_opt.?.layout, engram_slot.?, tp_world, tp_rank)
        else
            null;
        const is_moe_resident = (qmode == .hi2_v6 or qmode == .trellismx) or (!is_metal) or (l < resident_moe_layers);
        const engram_b: usize = if (fitq2_engram) |engram|
            engram.arenaBytes()
        else if (engram_slot != null and dir_opt != null)
            try measureEngramLayerBytes(allocator, &dir_opt.?, l, tp_world)
        else
            0;
        const dense_b = try measureLayerDenseBytes(src, &mc, qmode, plan, l);
        const resident_exp_b: usize = if (qmode == .fitq2) blk_fitq: {
            var bytes = fitq2_expert_plans[li].bankBytes();
            if (fitq2_pager.?.canUsePrefillDualStage()) {
                bytes += fitq2_experts.stagedTableBytes(plan.n_experts_local);
                if (fitq2_experts.decodeStageEnabled()) bytes += fitq2_experts.decodeStageTableBytes(plan.n_experts_local);
            }
            break :blk_fitq bytes;
        } else if (pager_opt == null and is_moe_resident) blk_rb: {
            const g = layer_geoms[li];
            break :blk_rb if (qmode == .hi2_v6 or qmode == .trellismx)
                (if (g.total_expert_bytes > 0) g.total_expert_bytes else g.slot_stride_bytes * ne_loc) + 256 * 1024
            else
                expert_pager.Ds41MoePager.computeMxfpLayout(g, ne_loc).total_bytes + 256 * 1024;
        } else 0;
        var l_arena = try VramArena.init(device, dev_idx, dense_b + resident_exp_b + engram_b, mem_kind);
        errdefer l_arena.deinit(device);

        const hc_attn = blk: {
            var fn_tv = try reqTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.hc_attn_fn", .{l}));
            defer fn_tv.deinit();
            var b_tv = try reqTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.hc_attn_base", .{l}));
            defer b_tv.deinit();
            var s_tv = try reqTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.hc_attn_scale", .{l}));
            defer s_tv.deinit();
            break :blk MhcGpu{
                .fn_va = try uploadDenseConvertedF32(allocator, device, &l_arena, fn_tv),
                .base_va = try uploadDenseConvertedF32(allocator, device, &l_arena, b_tv),
                .scale_va = try uploadDenseConvertedF32(allocator, device, &l_arena, s_tv),
            };
        };
        const hc_ffn = blk: {
            var fn_tv = try reqTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.hc_ffn_fn", .{l}));
            defer fn_tv.deinit();
            var b_tv = try reqTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.hc_ffn_base", .{l}));
            defer b_tv.deinit();
            var s_tv = try reqTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.hc_ffn_scale", .{l}));
            defer s_tv.deinit();
            break :blk MhcGpu{
                .fn_va = try uploadDenseConvertedF32(allocator, device, &l_arena, fn_tv),
                .base_va = try uploadDenseConvertedF32(allocator, device, &l_arena, b_tv),
                .scale_va = try uploadDenseConvertedF32(allocator, device, &l_arena, s_tv),
            };
        };

        const attn_norm = blk: {
            var tv = try reqTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.attn_norm.weight", .{l}));
            defer tv.deinit();
            break :blk try uploadNormF16OrBf16(allocator, device, &l_arena, tv);
        };
        const q_norm = blk: {
            var tv = try reqTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.attn.q_norm.weight", .{l}));
            defer tv.deinit();
            break :blk try uploadNormF16OrBf16(allocator, device, &l_arena, tv);
        };
        const kv_norm = blk: {
            var tv = try reqTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.attn.kv_norm.weight", .{l}));
            defer tv.deinit();
            break :blk try uploadNormF16OrBf16(allocator, device, &l_arena, tv);
        };
        const attn_sink_va = blk: {
            var tv = try reqTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.attn.attn_sink", .{l}));
            defer tv.deinit();
            const full_va = try uploadDenseConvertedF32(allocator, device, &l_arena, tv);
            break :blk full_va + @as(u64, plan.head_start) * 4;
        };

        const wq_a = try loadDs41Mat(allocator, device, &l_arena, src, &mc, qmode, is_metal, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wq_a", .{l}), .{});
        const wq_b = try loadDs41Mat(
            allocator,
            device,
            &l_arena,
            src,
            &mc,
            qmode,
            is_metal,
            try std.fmt.bufPrint(&nb, "layers.{d}.attn.wq_b", .{l}),
            .{ .row_start = plan.head_start * hd, .row_count = plan.n_heads_local * hd },
        );
        const wkv = try loadDs41Mat(allocator, device, &l_arena, src, &mc, qmode, is_metal, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wkv", .{l}), .{});
        const wo_b = try loadDs41Mat(
            allocator,
            device,
            &l_arena,
            src,
            &mc,
            qmode,
            is_metal,
            try std.fmt.bufPrint(&nb, "layers.{d}.attn.wo_b", .{l}),
            .{ .col_start = plan.o_group_start * o_rank, .col_count = plan.o_groups_local * o_rank },
        );

        const wo_a_groups = try allocator.alloc(Ds41Mat, plan.o_groups_local);
        errdefer allocator.free(wo_a_groups);
        const woa_pfx = try std.fmt.bufPrint(&nb, "layers.{d}.attn.wo_a", .{l});
        var wo_a_mxfp_opt: ?WoAMxfpContigGpu = null;
        if (qmode == .fitq2) {
            for (0..plan.o_groups_local) |gl| {
                const g_global: u32 = plan.o_group_start + @as(u32, @intCast(gl));
                wo_a_groups[gl] = try loadDs41Mat(allocator, device, &l_arena, src, &mc, qmode, is_metal, woa_pfx, .{ .row_start = g_global * o_rank, .row_count = o_rank });
            }
        } else if (qmode == .hi2_v6) {
            if (src != .dir) return error.UnsupportedPackFormat;
            const full_woa_blob = try hi2_blob.packSingleHi2V6BlobFromDir(
                allocator,
                src.dir,
                woa_pfx,
                mc.hi2_rot_in,
                mc.hi2_rot_out,
                mc.hi2_outer_svh,
                mc.hi2_col_seed,
                mc.hi2_row_seed,
                mc.hi2_blk_k,
            );
            defer allocator.free(full_woa_blob);
            for (0..plan.o_groups_local) |gl| {
                const g_global: u32 = plan.o_group_start + @as(u32, @intCast(gl));
                const g_blob = try hi2_v6.sliceHi2V6BlobRowSharded(allocator, full_woa_blob, g_global * o_rank, o_rank);
                defer allocator.free(g_blob);
                wo_a_groups[gl] = .{ .hi2v6 = try uploadHi2MatrixFromBlob(device, &l_arena, g_blob, true) };
            }
        } else {
            var lk = try openMxfpMatrix(allocator, src, &mc, woa_pfx);
            defer lk.deinit();
            const sc_elem_b: usize = if (lk.sc_view) |sv| sv.meta.dtype.byteSize() else 1;
            const q_grp_stride: usize = @as(usize, o_rank) * lk.cols;
            const sc_grp_stride: usize = @as(usize, o_rank) * (lk.cols / lk.group_size) * sc_elem_b;
            const can_contig_mxfp8 = is_metal and !lk.is_unquantized and !lk.is_fp4 and
                (lk.group_size == 32) and (lk.scale_mode == abi.HIX2_MXFP_SCALE_UE8M0_32) and
                ((q_grp_stride & 255) == 0) and ((sc_grp_stride & 255) == 0) and (lk.cols > 0);
            if (can_contig_mxfp8) {
                const q_all = try allocator.alloc(u8, plan.o_groups_local * q_grp_stride);
                defer allocator.free(q_all);
                const sc_all = try allocator.alloc(u8, plan.o_groups_local * sc_grp_stride);
                defer allocator.free(sc_all);
                for (0..plan.o_groups_local) |gl| {
                    const g_global: u32 = plan.o_group_start + @as(u32, @intCast(gl));
                    var sl = try extractSlicedMxfp(
                        allocator,
                        lk.q_view.bytes,
                        if (lk.sc_view) |sv| sv.bytes else null,
                        lk.rows,
                        lk.cols,
                        lk.is_unquantized,
                        lk.q_view.meta.dtype == .bf16,
                        lk.is_fp4,
                        lk.tiled_32,
                        lk.group_size,
                        lk.scale_mode,
                        sc_elem_b,
                        .{ .row_start = g_global * o_rank, .row_count = o_rank },
                    );
                    defer sl.deinit();
                    @memcpy(q_all[gl * q_grp_stride ..][0..q_grp_stride], sl.q_bytes);
                    @memcpy(sc_all[gl * sc_grp_stride ..][0..sc_grp_stride], sl.sc_bytes);
                }
                const q_slice = try l_arena.allocUpload(device, q_all, 256);
                const sc_slice = try l_arena.allocUpload(device, sc_all, 256);
                for (0..plan.o_groups_local) |gl| {
                    wo_a_groups[gl] = .{ .mxfp8 = .{
                        .b_q_va = q_slice.va + @as(u64, gl) * q_grp_stride,
                        .b_sc_va = sc_slice.va + @as(u64, gl) * sc_grp_stride,
                        .rows = o_rank,
                        .cols = lk.cols,
                        .group_size = lk.group_size,
                        .scale_mode = lk.scale_mode,
                    } };
                }
                wo_a_mxfp_opt = .{
                    .q_va = q_slice.va,
                    .sc_va = sc_slice.va,
                    .group_n = o_rank,
                    .group_k = lk.cols,
                    .q_stride = @intCast(q_grp_stride),
                    .sc_stride = @intCast(sc_grp_stride),
                    .scale_mode = lk.scale_mode,
                };
            } else {
                for (0..plan.o_groups_local) |gl| {
                    const g_global: u32 = plan.o_group_start + @as(u32, @intCast(gl));
                    var sl = try extractSlicedMxfp(
                        allocator,
                        lk.q_view.bytes,
                        if (lk.sc_view) |sv| sv.bytes else null,
                        lk.rows,
                        lk.cols,
                        lk.is_unquantized,
                        lk.q_view.meta.dtype == .bf16,
                        lk.is_fp4,
                        lk.tiled_32,
                        lk.group_size,
                        lk.scale_mode,
                        sc_elem_b,
                        .{ .row_start = g_global * o_rank, .row_count = o_rank },
                    );
                    defer sl.deinit();
                    wo_a_groups[gl] = try finalizeSlicedMxfpMat(allocator, device, &l_arena, sl, !is_metal and qmode == .trellismx, false);
                }
            }
        }
        const wo_a_descs_va: u64 = if (qmode == .hi2_v6) blk: {
            const ds = try allocator.alloc(abi.Hix2Hi2V6Desc, plan.o_groups_local);
            defer allocator.free(ds);
            for (wo_a_groups, 0..) |gm, gi| ds[gi] = gm.hi2v6.desc;
            break :blk (try l_arena.allocUpload(device, std.mem.sliceAsBytes(ds), 256)).va;
        } else 0;

        const ratio = ds41_cfg.compressRatioAt(&mc, l);
        const is_kv_src = (ratio > 0) and ds41_cfg.isKvSourceLayer(&mc, l);
        const is_idx_src = (ratio > 0) and ds41_cfg.isIndexSourceLayer(&mc, l);

        var comp_opt: ?CompressorGpu = null;
        if (is_kv_src) {
            const c_wkv = try loadDs41Mat(allocator, device, &l_arena, src, &mc, qmode, is_metal, try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.wkv", .{l}), .{});
            const c_wgate = if (ratio > 1)
                try loadDs41Mat(allocator, device, &l_arena, src, &mc, qmode, is_metal, try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.wgate", .{l}), .{})
            else
                null;
            var c_norm_tv = try reqTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.norm.weight", .{l}));
            defer c_norm_tv.deinit();
            const c_norm = try uploadNormF16OrBf16(allocator, device, &l_arena, c_norm_tv);
            comp_opt = .{ .wkv = c_wkv, .wgate = c_wgate, .norm_va = c_norm.va, .norm_is_bf16 = c_norm.is_bf16 };
        }

        var idx_opt: ?IndexerGpu = null;
        if (is_idx_src) {
            const i_qb = try loadDs41Mat(allocator, device, &l_arena, src, &mc, qmode, is_metal, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.wq_b", .{l}), .{});
            const i_wp = try loadDs41Mat(allocator, device, &l_arena, src, &mc, qmode, is_metal, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.weights_proj", .{l}), .{});
            var i_wk: ?Ds41Mat = null;
            var kn_va: u64 = 0;
            var kn_bf16 = true;
            if (is_kv_src) {
                i_wk = try loadDs41Mat(allocator, device, &l_arena, src, &mc, qmode, is_metal, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.wk", .{l}), .{});
                var kn_tv = try reqTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.k_norm.weight", .{l}));
                defer kn_tv.deinit();
                const kn = try uploadNormF16OrBf16(allocator, device, &l_arena, kn_tv);
                kn_va = kn.va;
                kn_bf16 = kn.is_bf16;
            }
            idx_opt = .{ .wq_b = i_qb, .weights_proj = i_wp, .wk = i_wk, .k_norm_va = kn_va, .k_norm_is_bf16 = kn_bf16 };
        }

        const ffn_norm = blk: {
            var tv = try reqTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.ffn_norm.weight", .{l}));
            defer tv.deinit();
            break :blk try uploadNormF16OrBf16(allocator, device, &l_arena, tv);
        };
        var expert_perm_owned: ?[]u32 = null;
        defer if (expert_perm_owned) |p| allocator.free(p);
        var expert_perm: ?[]const u32 = if (fitq2_lpt_perms) |lp| lp.perms[li] else null;
        if (qmode == .trellismx and plan.moe_is_ep and tp_world > 1 and src == .dir) {
            const rates = try trellismx_mod.readLayerExpertRates(allocator, model_path, l, mc.n_routed_experts);
            defer allocator.free(rates);
            expert_perm_owned = try trellismx_mod.buildBalancedExpertPerm(allocator, rates, tp_world, l);
            expert_perm = expert_perm_owned;
            if (trellismx_perms) |tp_perms| {
                tp_perms[li] = try allocator.dupe(u32, expert_perm_owned.?);
            }
        }

        var gate_i8_va: u64 = 0;
        var gate_sc_va: u64 = 0;
        const gate_w = blk: {
            var tv = try reqTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.gate.weight", .{l}));
            defer tv.deinit();
            var perm_gate_buf: ?[]u8 = null;
            defer if (perm_gate_buf) |b| allocator.free(b);
            const gate_bytes: []const u8 = if (expert_perm) |p| pblk: {
                if (tv.meta.ndim != 2 or tv.meta.shape[0] != mc.n_routed_experts) break :pblk tv.bytes;
                if (tv.meta.dtype != .bf16 and tv.meta.dtype != .f16) return error.UnsupportedDType;
                const row_b: usize = @as(usize, @intCast(tv.meta.shape[1])) * 2;
                const pb = try permuteRowsBytes(allocator, tv.bytes, p.len, row_b, p);
                perm_gate_buf = pb;
                break :pblk pb;
            } else tv.bytes;
            const uploaded: UploadedTensor = if (perm_gate_buf != null)
                .{ .va = (try l_arena.allocUpload(device, gate_bytes, 256)).va, .is_bf16 = (tv.meta.dtype == .bf16) }
            else
                try uploadRawF16OrBf16(device, &l_arena, tv);
            if (!is_metal and util.env.getDsv41RouterI8Mode() != .off and tv.meta.ndim == 2) {
                const n_rows: usize = @intCast(tv.meta.shape[0]);
                const k_cols: usize = @intCast(tv.meta.shape[1]);
                const qr = try quantizeRowsSymI8(allocator, gate_bytes, tv.meta.dtype, n_rows, k_cols);
                defer qr.deinit(allocator);
                gate_i8_va = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(qr.q), 256)).va;
                gate_sc_va = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(qr.sc), 256)).va;
            }
            break :blk uploaded;
        };
        const gate_bias_va: u64 = if (try getTensorView(allocator, src, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.gate.bias", .{l}))) |br| blk: {
            var tv = br;
            defer tv.deinit();
            if (expert_perm) |p| {
                if (tv.meta.numel() == mc.n_routed_experts) {
                    const pf = try permuteDenseConvertedF32(allocator, tv.bytes, tv.meta.dtype, p);
                    defer allocator.free(pf);
                    break :blk (try l_arena.allocUpload(device, std.mem.sliceAsBytes(pf), 256)).va;
                }
            }
            break :blk try uploadDenseConvertedF32(allocator, device, &l_arena, tv);
        } else 0;
        var sh_w1: ?Ds41Mat = null;
        var sh_w3: ?Ds41Mat = null;
        var sh_w2: ?Ds41Mat = null;
        var sh_w13_descs_va: u64 = 0;
        var shared_w13_has_cb3 = false;
        if (plan.shared_active) {
            const w1_spec_sh = MatrixSliceSpec{ .row_start = plan.shared_inter_start, .row_count = plan.shared_inter_local };
            const w1_name = try std.fmt.bufPrint(&nb, "layers.{d}.ffn.shared_experts.w1", .{l});
            var nb3: [192]u8 = undefined;
            const w3_name = try std.fmt.bufPrint(&nb3, "layers.{d}.ffn.shared_experts.w3", .{l});
            if (qmode == .fitq2) {
                const fsrc = fitq2_load_src orelse return error.MissingFitq2Source;
                var sh_signs = fitq_loader_common.SignCache.init(allocator);
                defer sh_signs.deinit();
                sh_w1 = if (try fitq2_dense.isExactMatrix(fsrc, w1_name))
                    try loadMxfpMatFromSource(allocator, device, &l_arena, src, &mc, w1_name, w1_spec_sh, false, false)
                else
                    .{ .fitq2 = try fitq2_dense.loadMatCached(allocator, device, &l_arena, fsrc, w1_name, fitq2SliceOf(w1_spec_sh), &sh_signs) };
                sh_w3 = if (try fitq2_dense.isExactMatrix(fsrc, w3_name))
                    try loadMxfpMatFromSource(allocator, device, &l_arena, src, &mc, w3_name, w1_spec_sh, false, false)
                else
                    .{ .fitq2 = try fitq2_dense.loadMatCached(allocator, device, &l_arena, fsrc, w3_name, fitq2SliceOf(w1_spec_sh), &sh_signs) };
            } else {
                sh_w1 = try loadDs41Mat(allocator, device, &l_arena, src, &mc, qmode, is_metal, w1_name, w1_spec_sh);
                sh_w3 = try loadDs41Mat(allocator, device, &l_arena, src, &mc, qmode, is_metal, w3_name, w1_spec_sh);
            }
            sh_w2 = try loadDs41MatEx(
                allocator,
                device,
                &l_arena,
                src,
                &mc,
                qmode,
                is_metal,
                try std.fmt.bufPrint(&nb, "layers.{d}.ffn.shared_experts.w2", .{l}),
                .{ .col_start = plan.shared_inter_start, .col_count = plan.shared_inter_local },
                true,
            );
            if (qmode == .hi2_v6) {
                shared_w13_has_cb3 = (((sh_w1.?.hi2v6.desc.flags | sh_w3.?.hi2v6.desc.flags) & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0);
                const pair_descs = [2]abi.Hix2Hi2V6Desc{ sh_w1.?.hi2v6.desc, sh_w3.?.hi2v6.desc };
                sh_w13_descs_va = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(&pair_descs), 256)).va;
            }
        }

        const w1_spec = MatrixSliceSpec{ .row_start = plan.moe_inter_start, .row_count = plan.moe_inter_local };
        const w2_spec = MatrixSliceSpec{ .col_start = plan.moe_inter_start, .col_count = plan.moe_inter_local };
        const experts_bank: Ds41ExpertBank = if (qmode == .fitq2) blk_fitq2: {
            var bank = try fitq2_expert_plans[li].uploadStaticBank(device, &l_arena, fitq2_pager.?, li);
            if (packed_slots != null) bank.packed_loan = packed_layouts[li];
            break :blk_fitq2 .{ .fitq2 = bank };
        } else if (qmode == .trellismx) blk_trellis: {
            if (src != .dir) return error.UnsupportedQuantMethod;
            const tb = try trellismx_mod.loadLayerTrellisBank(
                allocator,
                device,
                &l_arena,
                model_path,
                l,
                mc.n_routed_experts,
                mc.hidden_size,
                plan.moe_inter_local,
                plan.moe_inter_start,
                tp_world,
                tp_rank,
                plan.moe_is_ep,
                expert_perm,
            );
            break :blk_trellis .{ .trellismx = tb };
        } else if (qmode == .hi2_v6) blk_hi2: {
            var w1_d0: abi.Hix2Hi2V6Desc = std.mem.zeroes(abi.Hix2Hi2V6Desc);
            var w2_d0: abi.Hix2Hi2V6Desc = std.mem.zeroes(abi.Hix2Hi2V6Desc);
            var has_blk = false;
            var has_cb3 = false;
            var w1_cid_mask: u64 = 0;
            var w3_cid_mask: u64 = 0;
            var w2_cid_mask: u64 = 0;
            if (pager_opt) |ep| {
                for (0..ne_loc) |ei_loc| {
                    const geid: usize = if (plan.moe_is_ep) ei_loc * plan.moe_ep_world + plan.moe_ep_rank else ei_loc;
                    const es = planMoeExpertSlice(plan, @intCast(ei_loc));
                    const ew1_spec = MatrixSliceSpec{ .row_start = es.start, .row_count = es.count };
                    const ew2_spec = MatrixSliceSpec{ .col_start = es.start, .col_count = es.count };
                    const b1 = try loadHi2BlobSliced(allocator, src.dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w1", .{ l, geid }), &mc, ew1_spec);
                    defer allocator.free(b1);
                    const b3 = try loadHi2BlobSliced(allocator, src.dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w3", .{ l, geid }), &mc, ew1_spec);
                    defer allocator.free(b3);
                    const b2 = try loadHi2BlobSliced(allocator, src.dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w2", .{ l, geid }), &mc, ew2_spec);
                    defer allocator.free(b2);
                    var r1: [1]abi.Hix2Hi2V6Desc = undefined;
                    var r3: [1]abi.Hix2Hi2V6Desc = undefined;
                    var r2: [1]abi.Hix2Hi2V6Desc = undefined;
                    try hi2_blob.fillV6DescsFromBlob(b1, 0, &r1);
                    try hi2_blob.fillV6DescsFromBlob(b3, 0, &r3);
                    try hi2_blob.fillV6DescsFromBlob(b2, 0, &r2);
                    if (ei_loc == 0) {
                        w1_d0 = r1[0];
                        w2_d0 = r2[0];
                    }
                    if (r1[0].blk_k != 0 or r3[0].blk_k != 0 or r2[0].blk_k != 0) has_blk = true;
                    if (((r1[0].flags | r3[0].flags | r2[0].flags) & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0) has_cb3 = true;
                    w1_cid_mask |= hi2DescCidMaskBit(r1[0]);
                    w3_cid_mask |= hi2DescCidMaskBit(r3[0]);
                    w2_cid_mask |= hi2DescCidMaskBit(r2[0]);
                    try ep.stageHi2Expert(li, ei_loc, b1, b3, b2, r1[0], r3[0], r2[0]);
                }
                const pls = &ep.layers[li];
                break :blk_hi2 .{ .hi2v6 = .{
                    .w1_descs_va = pls.w1_descs_va,
                    .w3_descs_va = pls.w3_descs_va,
                    .w2_descs_va = pls.w2_descs_va,
                    .w1_rows_local = plan.moe_inter_local,
                    .w1_cols = mc.hidden_size,
                    .w2_rows = mc.hidden_size,
                    .w2_cols_local = plan.moe_inter_local,
                    .w2_col_off = plan.moe_inter_start,
                    .has_blk_scales = has_blk,
                    .has_cb3 = has_cb3,
                    .has_variable_inter = (plan.moe_inter_min != plan.moe_inter_local),
                    .n_experts_global = mc.n_routed_experts,
                    .n_experts_local = plan.n_experts_local,
                    .is_ep = plan.moe_is_ep,
                    .ep_rank = plan.moe_ep_rank,
                    .ep_world = plan.moe_ep_world,
                    .desc0_w1 = w1_d0,
                    .desc0_w2 = w2_d0,
                    .offloaded = (ep.layerVramSlots(li) < ne_loc),
                    .moe_all_soa_shfl = false,
                    .w1_cid_mask = w1_cid_mask,
                    .w3_cid_mask = w3_cid_mask,
                    .w2_cid_mask = w2_cid_mask,
                } };
            } else {
                const w1_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, ne_loc);
                defer allocator.free(w1_descs);
                const w3_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, ne_loc);
                defer allocator.free(w3_descs);
                const w2_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, ne_loc);
                defer allocator.free(w2_descs);
                var all_soa_shfl = (ne_loc > 0);
                var all_w13_coal_ok = (ne_loc > 0);
                var all_soa = (ne_loc > 0);
                const ShflCheck = struct {
                    fn ok(d: abi.Hix2Hi2V6Desc) bool {
                        if ((d.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0 or
                            (d.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0 or
                            d.blk_k != 0 or d.n_words > 32 or
                            ((d.k_cols >> 4) & 7) != 0 or (d.codes_va & 15) != 0) return false;
                        return switch (d.uniform_cid) {
                            1, 2, 5, 6, 17, 33, 38 => true,
                            else => false,
                        };
                    }
                };
                for (0..ne_loc) |ei_loc| {
                    const geid: usize = if (plan.moe_is_ep) ei_loc * plan.moe_ep_world + plan.moe_ep_rank else ei_loc;
                    const es = planMoeExpertSlice(plan, @intCast(ei_loc));
                    const ew1_spec = MatrixSliceSpec{ .row_start = es.start, .row_count = es.count };
                    const ew2_spec = MatrixSliceSpec{ .col_start = es.start, .col_count = es.count };
                    const b1 = try loadHi2BlobSliced(allocator, src.dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w1", .{ l, geid }), &mc, ew1_spec);
                    defer allocator.free(b1);
                    const b3 = try loadHi2BlobSliced(allocator, src.dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w3", .{ l, geid }), &mc, ew1_spec);
                    defer allocator.free(b3);
                    const b2 = try loadHi2BlobSliced(allocator, src.dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w2", .{ l, geid }), &mc, ew2_spec);
                    defer allocator.free(b2);
                    w1_descs[ei_loc] = (try uploadHi2MatrixFromBlob(device, &l_arena, b1, false)).desc;
                    w3_descs[ei_loc] = (try uploadHi2MatrixFromBlob(device, &l_arena, b3, false)).desc;
                    w2_descs[ei_loc] = (try uploadHi2MatrixFromBlob(device, &l_arena, b2, false)).desc;
                    if (w1_descs[ei_loc].blk_k != 0 or w3_descs[ei_loc].blk_k != 0 or w2_descs[ei_loc].blk_k != 0) has_blk = true;
                    if (((w1_descs[ei_loc].flags | w3_descs[ei_loc].flags | w2_descs[ei_loc].flags) & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0) has_cb3 = true;
                    if (((w1_descs[ei_loc].flags & w3_descs[ei_loc].flags & w2_descs[ei_loc].flags) & abi.HIX2_HI2V6_FLAG_SOA) == 0) all_soa = false;
                    w1_cid_mask |= hi2DescCidMaskBit(w1_descs[ei_loc]);
                    w3_cid_mask |= hi2DescCidMaskBit(w3_descs[ei_loc]);
                    w2_cid_mask |= hi2DescCidMaskBit(w2_descs[ei_loc]);
                    if (!ShflCheck.ok(w1_descs[ei_loc]) or !ShflCheck.ok(w3_descs[ei_loc]) or !ShflCheck.ok(w2_descs[ei_loc])) {
                        all_soa_shfl = false;
                    }
                    if (w1_descs[ei_loc].n_words > 28 or w3_descs[ei_loc].n_words > 28) {
                        all_w13_coal_ok = false;
                    }
                }
                const w1_dva = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(w1_descs), 256)).va;
                const w3_dva = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(w3_descs), 256)).va;
                const w2_dva = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(w2_descs), 256)).va;
                break :blk_hi2 .{ .hi2v6 = .{
                    .w1_descs_va = w1_dva,
                    .w3_descs_va = w3_dva,
                    .w2_descs_va = w2_dva,
                    .w1_rows_local = plan.moe_inter_local,
                    .w1_cols = mc.hidden_size,
                    .w2_rows = mc.hidden_size,
                    .w2_cols_local = plan.moe_inter_local,
                    .w2_col_off = plan.moe_inter_start,
                    .has_blk_scales = has_blk,
                    .has_cb3 = has_cb3,
                    .has_variable_inter = (plan.moe_inter_min != plan.moe_inter_local),
                    .n_experts_global = mc.n_routed_experts,
                    .n_experts_local = plan.n_experts_local,
                    .is_ep = plan.moe_is_ep,
                    .ep_rank = plan.moe_ep_rank,
                    .ep_world = plan.moe_ep_world,
                    .desc0_w1 = w1_descs[0],
                    .desc0_w2 = w2_descs[0],
                    .offloaded = false,
                    .moe_all_soa_shfl = all_soa_shfl,
                    .moe_all_w13_coal_ok = all_w13_coal_ok,
                    .all_soa = all_soa,
                    .w1_cid_mask = w1_cid_mask,
                    .w3_cid_mask = w3_cid_mask,
                    .w2_cid_mask = w2_cid_mask,
                } };
            }
        } else if (is_metal and !is_moe_resident) blk_pool: {
            const pool = moe_pool_opt.?;
            const pool_lidx = l - resident_moe_layers;
            for (0..ne_loc) |ei| {
                const eid: u32 = @intCast(ei);
                var p1: [160]u8 = undefined;
                var p3: [160]u8 = undefined;
                var p2: [160]u8 = undefined;
                const pref1 = try std.fmt.bufPrint(&p1, "layers.{d}.ffn.experts.{d}.w1", .{ l, ei });
                const pref3 = try std.fmt.bufPrint(&p3, "layers.{d}.ffn.experts.{d}.w3", .{ l, ei });
                const pref2 = try std.fmt.bufPrint(&p2, "layers.{d}.ffn.experts.{d}.w2", .{ l, ei });
                var wb1: [176]u8 = undefined;
                var wb3: [176]u8 = undefined;
                var wb2: [176]u8 = undefined;
                var w1_q = try reqLocation(allocator, &dir_opt.?, try std.fmt.bufPrint(&wb1, "{s}.weight", .{pref1}));
                defer w1_q.deinit(allocator);
                var w1_sc = try reqScaleLocation(allocator, &dir_opt.?, pref1);
                defer w1_sc.deinit(allocator);
                var w3_q = try reqLocation(allocator, &dir_opt.?, try std.fmt.bufPrint(&wb3, "{s}.weight", .{pref3}));
                defer w3_q.deinit(allocator);
                var w3_sc = try reqScaleLocation(allocator, &dir_opt.?, pref3);
                defer w3_sc.deinit(allocator);
                var w2_q = try reqLocation(allocator, &dir_opt.?, try std.fmt.bufPrint(&wb2, "{s}.weight", .{pref2}));
                defer w2_q.deinit(allocator);
                var w2_sc = try reqScaleLocation(allocator, &dir_opt.?, pref2);
                defer w2_sc.deinit(allocator);
                try pool.registerExpertLoc(pool_lidx, eid, &w1_q, &w1_sc, &w3_q, &w3_sc, &w2_q, &w2_sc);
            }
            break :blk_pool .{ .mxfp = .{
                .is_mxfp8 = !moe_is_mxfp4,
                .w1_q_va = pool.w1_q_s.va,
                .w1_sc_va = pool.w1_sc_s.va,
                .w3_q_va = pool.w3_q_s.va,
                .w3_sc_va = pool.w3_sc_s.va,
                .w2_q_va = pool.w2_q_s.va,
                .w2_sc_va = pool.w2_sc_s.va,
                .w1_rows_local = mc.intermediate_size,
                .w1_cols = mc.hidden_size,
                .w2_rows = mc.hidden_size,
                .w2_cols_local = mc.intermediate_size,
                .w1_q_stride_bytes = pool.w13_weight_stride * 4,
                .w1_sc_stride = pool.w13_scales_stride,
                .w2_q_stride_bytes = pool.w2_weight_stride * 4,
                .w2_sc_stride = pool.w2_scales_stride,
                .group_size = 32,
                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                .n_experts_global = mc.n_routed_experts,
                .n_experts_local = mc.n_routed_experts,
                .n_vram_slots = pool.pool_slots,
                .is_ep = false,
                .ep_rank = 0,
                .ep_world = 1,
                .offloaded = true,
                .moe_resident = false,
                .moe_pool_layer_idx = pool_lidx,
            } };
        } else if (is_metal) blk_metal_mxfp: {
            var lay_pbuf: [64]u8 = undefined;
            const lay_pref = try std.fmt.bufPrint(&lay_pbuf, "layers.{d}", .{l});
            const exp_w1 = try mtp_mod.MtpWeights.uploadStackedMxfpExperts(allocator, device, &l_arena, &dir_opt.?, lay_pref, mc.n_routed_experts, "w1", mc.intermediate_size, mc.hidden_size, moe_is_mxfp4);
            const exp_w3 = try mtp_mod.MtpWeights.uploadStackedMxfpExperts(allocator, device, &l_arena, &dir_opt.?, lay_pref, mc.n_routed_experts, "w3", mc.intermediate_size, mc.hidden_size, moe_is_mxfp4);
            const exp_w2 = try mtp_mod.MtpWeights.uploadStackedMxfpExperts(allocator, device, &l_arena, &dir_opt.?, lay_pref, mc.n_routed_experts, "w2", mc.hidden_size, mc.intermediate_size, moe_is_mxfp4);
            break :blk_metal_mxfp .{ .mxfp = .{
                .is_mxfp8 = !moe_is_mxfp4,
                .w1_q_va = exp_w1.q_va,
                .w1_sc_va = exp_w1.sc_va,
                .w3_q_va = exp_w3.q_va,
                .w3_sc_va = exp_w3.sc_va,
                .w2_q_va = exp_w2.q_va,
                .w2_sc_va = exp_w2.sc_va,
                .w1_rows_local = mc.intermediate_size,
                .w1_cols = mc.hidden_size,
                .w2_rows = mc.hidden_size,
                .w2_cols_local = mc.intermediate_size,
                .w1_q_stride_bytes = exp_w1.weight_stride_u32 * 4,
                .w1_sc_stride = exp_w1.scales_stride,
                .w2_q_stride_bytes = exp_w2.weight_stride_u32 * 4,
                .w2_sc_stride = exp_w2.scales_stride,
                .group_size = 32,
                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                .n_experts_global = mc.n_routed_experts,
                .n_experts_local = mc.n_routed_experts,
                .n_vram_slots = mc.n_routed_experts,
                .is_ep = false,
                .ep_rank = 0,
                .ep_world = 1,
                .offloaded = false,
                .moe_resident = true,
                .moe_pool_layer_idx = 0,
            } };
        } else blk_mxfp: {
            const g = layer_geoms[li];
            const n_slots: usize = if (pager_opt) |ep| ep.layerVramSlots(li) else ne_loc;
            const ml = expert_pager.Ds41MoePager.computeMxfpLayout(g, n_slots);
            var resident_buf_va: u64 = 0;
            if (pager_opt == null) {
                resident_buf_va = (try l_arena.alloc(ml.total_bytes, 256)).va;
            }
            const base_va: u64 = if (pager_opt) |ep| ep.layers[li].vram_va else resident_buf_va;
            const is_mxfp8 = (qmode == .mxfp8);
            var gs_val: u32 = 32;
            var sm_val: u32 = abi.HIX2_MXFP_SCALE_UE8M0_32;

            for (0..ne_loc) |ei_loc| {
                const geid: usize = if (plan.moe_is_ep) ei_loc * tp_world + tp_rank else ei_loc;
                var lk1 = try openMxfpMatrix(allocator, src, &mc, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w1", .{ l, geid }));
                defer lk1.deinit();
                var lk3 = try openMxfpMatrix(allocator, src, &mc, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w3", .{ l, geid }));
                defer lk3.deinit();
                var lk2 = try openMxfpMatrix(allocator, src, &mc, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w2", .{ l, geid }));
                defer lk2.deinit();

                const sc_b1 = if (lk1.sc_view) |sv| sv.meta.dtype.byteSize() else 1;
                const sc_b3 = if (lk3.sc_view) |sv| sv.meta.dtype.byteSize() else 1;
                const sc_b2 = if (lk2.sc_view) |sv| sv.meta.dtype.byteSize() else 1;
                var sl1 = try extractSlicedMxfp(allocator, lk1.q_view.bytes, if (lk1.sc_view) |sv| sv.bytes else null, lk1.rows, lk1.cols, lk1.is_unquantized, false, lk1.is_fp4, lk1.tiled_32, lk1.group_size, lk1.scale_mode, sc_b1, w1_spec);
                defer sl1.deinit();
                var sl3 = try extractSlicedMxfp(allocator, lk3.q_view.bytes, if (lk3.sc_view) |sv| sv.bytes else null, lk3.rows, lk3.cols, lk3.is_unquantized, false, lk3.is_fp4, lk3.tiled_32, lk3.group_size, lk3.scale_mode, sc_b3, w1_spec);
                defer sl3.deinit();
                var sl2 = try extractSlicedMxfp(allocator, lk2.q_view.bytes, if (lk2.sc_view) |sv| sv.bytes else null, lk2.rows, lk2.cols, lk2.is_unquantized, false, lk2.is_fp4, lk2.tiled_32, lk2.group_size, lk2.scale_mode, sc_b2, w2_spec);
                defer sl2.deinit();

                gs_val = sl1.group_size;
                sm_val = sl1.scale_mode;

                if (pager_opt) |ep| {
                    try ep.stageMxfpExpert(li, ei_loc, sl1.q_bytes, sl1.sc_bytes, sl3.q_bytes, sl3.sc_bytes, sl2.q_bytes, sl2.sc_bytes);
                } else {
                    const slot_off = ei_loc;
                    try device.copyH2D(l_arena.buf, (resident_buf_va - l_arena.buf.va) + ml.w1_q_off + slot_off * ml.w1_q_stride, sl1.q_bytes);
                    try device.copyH2D(l_arena.buf, (resident_buf_va - l_arena.buf.va) + ml.w1_sc_off + slot_off * ml.w1_sc_stride, sl1.sc_bytes);
                    try device.copyH2D(l_arena.buf, (resident_buf_va - l_arena.buf.va) + ml.w3_q_off + slot_off * ml.w3_q_stride, sl3.q_bytes);
                    try device.copyH2D(l_arena.buf, (resident_buf_va - l_arena.buf.va) + ml.w3_sc_off + slot_off * ml.w3_sc_stride, sl3.sc_bytes);
                    try device.copyH2D(l_arena.buf, (resident_buf_va - l_arena.buf.va) + ml.w2_q_off + slot_off * ml.w2_q_stride, sl2.q_bytes);
                    try device.copyH2D(l_arena.buf, (resident_buf_va - l_arena.buf.va) + ml.w2_sc_off + slot_off * ml.w2_sc_stride, sl2.sc_bytes);
                }
            }

            break :blk_mxfp .{ .mxfp = .{
                .is_mxfp8 = is_mxfp8,
                .w1_q_va = base_va + ml.w1_q_off,
                .w1_sc_va = base_va + ml.w1_sc_off,
                .w3_q_va = base_va + ml.w3_q_off,
                .w3_sc_va = base_va + ml.w3_sc_off,
                .w2_q_va = base_va + ml.w2_q_off,
                .w2_sc_va = base_va + ml.w2_sc_off,
                .w1_rows_local = plan.moe_inter_local,
                .w1_cols = mc.hidden_size,
                .w2_rows = mc.hidden_size,
                .w2_cols_local = plan.moe_inter_local,
                .w1_q_stride_bytes = @intCast(ml.w1_q_stride),
                .w1_sc_stride = @intCast(ml.w1_sc_stride),
                .w2_q_stride_bytes = @intCast(ml.w2_q_stride),
                .w2_sc_stride = @intCast(ml.w2_sc_stride),
                .group_size = gs_val,
                .scale_mode = sm_val,
                .n_experts_global = mc.n_routed_experts,
                .n_experts_local = plan.n_experts_local,
                .n_vram_slots = @intCast(n_slots),
                .is_ep = plan.moe_is_ep,
                .ep_rank = tp_rank,
                .ep_world = tp_world,
                .offloaded = (n_slots < ne_loc),
            } };
        };

        var engram_lay_opt: ?EngramLayerWeights = null;
        if (fitq2_engram) |engram| {
            engram_lay_opt = try engram.upload(allocator, device, &l_arena, &fitq2_src_store);
        } else if (engram_slot) |es| {
            const dir_ptr = &dir_opt.?;
            var q_loc = (try dir_ptr.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.q_weight", .{l}))) orelse
                return error.MissingEngramWeights;
            defer q_loc.deinit(allocator);
            var k_loc = (try dir_ptr.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.k_weight", .{l}))) orelse
                return error.MissingEngramWeights;
            defer k_loc.deinit(allocator);
            const q_f32 = try preadLocationF32Alloc(allocator, &q_loc);
            defer allocator.free(q_f32);
            const k_f32 = try preadLocationF32Alloc(allocator, &k_loc);
            defer allocator.free(k_f32);
            if (q_f32.len != k_f32.len) return error.LengthMismatch;
            for (q_f32, k_f32) |*qv, kv| qv.* *= kv;
            const qk_slice = try l_arena.allocUpload(device, std.mem.sliceAsBytes(q_f32), 256);
            const e_wkv = try loadEngramMxfp8ViaPread(allocator, device, &l_arena, dir_ptr, try std.fmt.bufPrint(&nb, "layers.{d}.engram.wkv", .{l}), tp_world, tp_rank);
            const tbl_hd: u32 = engram_rt_opt.?.nvme.tables[es].?.head_dim;
            engram_lay_opt = .{
                .slot = es,
                .embed_head_dim = tbl_hd,
                .wkv = .{ .mxfp = e_wkv.mat },
                .qk_weight_va = qk_slice.va,
                .wkv_sharded = e_wkv.sharded,
                .wkv_row_start = e_wkv.row_start,
                .wkv_total_rows = e_wkv.total_rows,
            };
        }

        total_vram += l_arena.usedBytes();
        releaseSourceCache(src);
        if (tp_rank == 0 and ((l + 1) % 5 == 0 or l == 0 or l + 1 == mc.num_hidden_layers)) {
            try out_log.print("[dsv41-weights] loaded layer {d}/{d} (per-rank vram={d:.2} GiB)\n", .{
                l + 1, mc.num_hidden_layers, @as(f64, @floatFromInt(total_vram)) / (1024.0 * 1024.0 * 1024.0),
            });
            try out_log.flush();
        }
        layers[li] = .{
            .arena = l_arena,
            .hc_attn = hc_attn,
            .hc_ffn = hc_ffn,
            .attn_norm_va = attn_norm.va,
            .attn_norm_is_bf16 = attn_norm.is_bf16,
            .wq_a = wq_a,
            .q_norm_va = q_norm.va,
            .q_norm_is_bf16 = q_norm.is_bf16,
            .wq_b = wq_b,
            .wkv = wkv,
            .kv_norm_va = kv_norm.va,
            .kv_norm_is_bf16 = kv_norm.is_bf16,
            .wo_a_groups = wo_a_groups,
            .wo_a_descs_va = wo_a_descs_va,
            .wo_a_mxfp = wo_a_mxfp_opt,
            .wo_b = wo_b,
            .attn_sink_va = attn_sink_va,
            .compressor = comp_opt,
            .indexer = idx_opt,
            .ffn_norm_va = ffn_norm.va,
            .ffn_norm_is_bf16 = ffn_norm.is_bf16,
            .gate_w_va = gate_w.va,
            .gate_w_is_bf16 = gate_w.is_bf16,
            .gate_i8_va = gate_i8_va,
            .gate_sc_va = gate_sc_va,
            .gate_bias_va = gate_bias_va,
            .shared_w1 = sh_w1,
            .shared_w3 = sh_w3,
            .shared_w13_descs_va = sh_w13_descs_va,
            .shared_w2 = sh_w2,
            .shared_w13_has_cb3 = shared_w13_has_cb3,
            .moe_all_soa_shfl = switch (experts_bank) {
                .hi2v6 => |h| h.moe_all_soa_shfl,
                else => false,
            },
            .moe_all_w13_coal_ok = switch (experts_bank) {
                .hi2v6 => |h| h.moe_all_w13_coal_ok,
                else => false,
            },
            .experts = experts_bank,
            .compress_ratio = ratio,
            .kv_source_slot = ds41_cfg.kvSourceSlotForLayer(&mc, l),
            .index_source_slot = ds41_cfg.indexSourceSlotForLayer(&mc, l),
            .is_kv_source = is_kv_src,
            .is_index_source = is_idx_src,
            .engram = engram_lay_opt,
        };
        initialized_layers += 1;
    }

    return .{
        .allocator = allocator,
        .device = device,
        .dev_idx = dev_idx,
        .mc = mc,
        .quant_mode = qmode,
        .tp_plan = plan,
        .globals_arena = globals_arena,
        .embed_host_arena = embed_host_arena,
        .host_embed = opts.host_embed,
        .embed_va = emb.va,
        .embed_is_bf16 = emb.is_bf16,
        .head_va = head.va,
        .head_is_bf16 = head.is_bf16,
        .norm_va = norm.va,
        .norm_is_bf16 = norm.is_bf16,
        .layers = layers,
        .moe_pool = moe_pool_opt,
        .has_offloaded_moe = (moe_pool_opt != null),
        .engram = engram_rt_opt,
        .fitq2_pager = fitq2_pager,
        .fitq2_copy_queue = fitq2_copy_queue,
        .fitq2_vram_slots_per_layer = fitq2_vram_slots_per_layer,
        .fitq2_kv_cold_weights = fitq2_kv_cold_weights,
        .fitq2_expert_perms = blk_perms: {
            if (fitq2_lpt_perms) |lp| {
                const owned = lp.perms;
                fitq2_lpt_perms = null;
                break :blk_perms owned;
            }
            if (trellismx_perms) |tp_perms| {
                trellismx_perms = null;
                break :blk_perms tp_perms;
            }
            break :blk_perms &.{};
        },
        .mtp = mtp_opt,
        .expert_pager = pager_opt,
        .total_vram_bytes = total_vram,
    };
}

pub const SharedHostEmbed = struct {
    arena: VramArena,
    va: u64,
    is_bf16: bool,
    bytes: usize,

    pub fn deinit(self: *SharedHostEmbed, device: hal.DeviceHAL) void {
        self.arena.deinit(device);
    }
};

/// Loads `embed.weight` once into a single `.host_pinned` allocation on
/// `dev_indices[0]` and grants read access to all devices in `dev_indices`.
/// Returns `null` when multi-GPU sharing is unsupported so callers fall back
/// cleanly to per-rank `host_embed` allocations.
pub fn tryLoadSharedHostEmbed(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    dev_indices: []const u32,
    model_path: []const u8,
    mc_in: model_config.ModelConfig,
) !?SharedHostEmbed {
    if (dev_indices.len <= 1) return null;
    if (device.gfxTarget(dev_indices[0]) == hal.METAL_GFX_TARGET) return null;
    if (device.vtable.grantHostBufferAccess == null) return null;

    const qmode = try QuantMode.fromModelConfig(&mc_in);
    var dir_opt: ?SafetensorsDir = null;
    defer if (dir_opt) |*d| d.deinit();
    var pack_opt: ?hix2pack.Hix2PackStream = null;
    defer if (pack_opt) |*p| p.deinit();

    const src: TensorSource = if (std.mem.endsWith(u8, model_path, ".hix2pack")) blk: {
        if (qmode == .hi2_v6 or qmode == .trellismx) return null;
        pack_opt = try hix2pack.Hix2PackStream.open(allocator, model_path, false, false);
        break :blk .{ .pack = &(pack_opt.?) };
    } else blk: {
        dir_opt = try SafetensorsDir.open(allocator, model_path);
        break :blk .{ .dir = &(dir_opt.?) };
    };
    const mc = try resolveEffectiveModelConfig(src, mc_in);

    var fitq2_opened: ?fitq_loader_common.OpenedFitq2Container = null;
    defer if (fitq2_opened) |*o| o.c.close();
    var fitq2_src_store: fitq_loader_common.Fitq2Source = undefined;
    if (qmode == .fitq2) {
        if (src != .dir) return null;
        fitq2_opened = try fitq_loader_common.openFitq2ContainerAndConfig(allocator, io, model_path, .deepseek41, false);
        const oc = &fitq2_opened.?;
        fitq2_src_store = .{ .head = &oc.c.head, .c_opt = &oc.c, .dir_path = oc.dir_path };
    }

    var emb_tv = if (qmode == .fitq2) blk_fe: {
        const vals = try fitq2_dense.embedF16Alloc(allocator, &fitq2_src_store, &mc);
        defer allocator.free(vals);
        break :blk_fe try tensorViewFromF16(allocator, vals, mc.vocab_size, mc.hidden_size);
    } else try reqTensorView(allocator, src, "embed.weight");
    defer emb_tv.deinit();
    releaseSourceCache(src);

    var eha = try VramArena.init(device, dev_indices[0], emb_tv.bytes.len + 4096, .host_pinned);
    errdefer eha.deinit(device);
    const uploaded_emb = try uploadRawF16OrBf16(device, &eha, emb_tv);
    if (!device.grantHostBufferAccess(eha.buf, dev_indices)) {
        eha.deinit(device);
        return null;
    }
    return .{
        .arena = eha,
        .va = uploaded_emb.va,
        .is_bf16 = uploaded_emb.is_bf16,
        .bytes = emb_tv.bytes.len,
    };
}

test "deepseek41 convertF32BytesToF16BytesAlloc converts FP32 norm weights cleanly" {
    const allocator = std.testing.allocator;
    const src = [_]f32{ 1.0, -0.5, 2.25, 0.125 };
    const dst = try convertF32BytesToF16BytesAlloc(allocator, std.mem.sliceAsBytes(&src));
    defer allocator.free(dst);
    try std.testing.expectEqual(@as(usize, 8), dst.len);
    for (src, 0..) |v, i| {
        const bits = std.mem.readInt(u16, dst[i * 2 ..][0..2], .little);
        const got: f32 = @floatCast(@as(f16, @bitCast(bits)));
        try std.testing.expectApproxEqAbs(v, got, 1e-3);
    }
    try std.testing.expectError(error.LengthMismatch, convertF32BytesToF16BytesAlloc(allocator, "123"));
}

test "deepseek41 isUnsupportedPackPath rejects standalone pack/fitq/gguf paths" {
    try std.testing.expect(isUnsupportedPackPath("/tmp/model.hix2pack"));
    try std.testing.expect(isUnsupportedPackPath("/tmp/model.fitq"));
    try std.testing.expect(isUnsupportedPackPath("/tmp/model.gguf"));
    try std.testing.expect(!isUnsupportedPackPath("/tmp/DeepSeek-V4.1-Flash"));
    try std.testing.expect(!isUnsupportedContainerPath("/tmp/model.hix2pack"));
    try std.testing.expect(isUnsupportedContainerPath("/tmp/model.fitq"));
    try std.testing.expect(isUnsupportedContainerPath("/tmp/model.gguf"));
    try std.testing.expect(model_config.QuantFormat.hi2_v6_1.isHi2V6());
    try std.testing.expect(!model_config.QuantFormat.mxfp4_mxfp8.isHi2V6());
    try std.testing.expect(model_config.QuantFormat.mxfp4_mxfp8.isMxfp());
}

test "deepseek41 MxfpNvmeExpertPool caches hits, preserves pinned slots, and preads exact slices" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Minimal host-backed mock DeviceHAL so MxfpNvmeExpertPool can be verified on CPU without GPU hardware.
    const MockCtx = struct {
        allocs: std.ArrayList([]align(256) u8) = .empty,
        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            return .{ .backend = .cpu, .num_gpus = 1, .gpus = undefined };
        }
        fn deinit(_: *anyopaque) void {}
        fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const buf = std.testing.allocator.alignedAlloc(u8, .fromByteUnits(256), bytes) catch return error.OutOfMemory;
            self.allocs.append(std.testing.allocator, buf) catch return error.OutOfMemory;
            return .{ .va = @intFromPtr(buf.ptr), .size = bytes, .handle = @intCast(self.allocs.items.len), .host_ptr = buf.ptr, .kind = kind, .dev_idx = dev };
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (buf.handle == 0) return;
            const idx: usize = @intCast(buf.handle - 1);
            if (idx < self.allocs.items.len and self.allocs.items[idx].len > 0) {
                std.testing.allocator.free(self.allocs.items[idx]);
                self.allocs.items[idx] = &.{};
            }
        }
        fn enablePeerAccess(_: *anyopaque, _: u32, _: u32, buf: hal.GpuBuf) hal.Error!u64 {
            return buf.va;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.Unsupported;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.Unsupported;
        }
        fn createQueue(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.Unsupported;
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
            return error.Unsupported;
        }
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {
            return error.Unsupported;
        }
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn copyH2D(_: *anyopaque, buf: hal.GpuBuf, off: usize, src: []const u8) hal.Error!void {
            @memcpy(buf.host_ptr.?[off..][0..src.len], src);
        }
        fn copyD2H(_: *anyopaque, dst: []u8, buf: hal.GpuBuf, off: usize) hal.Error!void {
            @memcpy(dst, buf.host_ptr.?[off..][0..dst.len]);
        }
        fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.Unsupported;
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 1;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 0;
        }
        fn gpuInfo(_: *anyopaque, dev: u32) hal.GpuInfo {
            return .{ .dev_idx = dev, .gpu_id = 0, .drm_render_minor = 0, .simd_count = 1, .gfx_target = 0 };
        }
        fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {
            return error.Unsupported;
        }
        fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {
            return error.Unsupported;
        }
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
    };
    const vt = hal.DeviceHAL.VTable{
        .initDevices = MockCtx.initDevices,
        .deinit = MockCtx.deinit,
        .allocMem = MockCtx.allocMem,
        .importDmabuf = MockCtx.importDmabuf,
        .freeMem = MockCtx.freeMem,
        .enablePeerAccess = MockCtx.enablePeerAccess,
        .loadHsaco = MockCtx.loadHsaco,
        .getKernel = MockCtx.getKernel,
        .createQueue = MockCtx.createQueue,
        .destroyQueue = MockCtx.destroyQueue,
        .submitKernel = MockCtx.submitKernel,
        .submitKernelEx = MockCtx.submitKernelEx,
        .flushQueue = MockCtx.flushQueue,
        .submitBarrier = MockCtx.submitBarrier,
        .waitSignal = MockCtx.waitSignal,
        .pollSignal = MockCtx.pollSignal,
        .submitCopyAsync = MockCtx.submitCopyAsync,
        .submitCopyBatchAsync = MockCtx.submitCopyBatchAsync,
        .copyH2D = MockCtx.copyH2D,
        .copyD2H = MockCtx.copyD2H,
        .allocSignal = MockCtx.allocSignal,
        .freeSignal = MockCtx.freeSignal,
        .simdCount = MockCtx.simdCount,
        .gfxTarget = MockCtx.gfxTarget,
        .gpuInfo = MockCtx.gpuInfo,
        .beginGraphCapture = MockCtx.beginGraphCapture,
        .endGraphCapture = MockCtx.endGraphCapture,
        .replayGraph = MockCtx.replayGraph,
    };
    var mock = MockCtx{};
    defer mock.allocs.deinit(allocator);
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &vt };

    const inter: u32 = 4;
    const hidden: u32 = 32;
    const n_exp: u32 = 4;
    const n_layers: u32 = 2;
    const w13_q_b: usize = inter * (hidden / 2); // 64
    const w13_sc_b: usize = inter * (hidden / 32); // 4
    const w2_q_b: usize = hidden * (inter / 2); // 64
    const w2_sc_b: usize = hidden * 1; // 32 (note inter/32=0 for inter=4 so use hidden=32, inter=32!)
    _ = w13_q_b;
    _ = w13_sc_b;
    _ = w2_q_b;
    _ = w2_sc_b;

    const r_inter: u32 = 32;
    const r_hidden: u32 = 32;
    const q13_b: usize = r_inter * (r_hidden / 2); // 512
    const sc13_b: usize = r_inter * (r_hidden / 32); // 32
    const q2_b: usize = r_hidden * (r_inter / 2); // 512
    const sc2_b: usize = r_hidden * (r_inter / 32); // 32
    const exp_bytes = q13_b * 2 + sc13_b * 2 + q2_b + sc2_b;
    const shard_bytes = try allocator.alloc(u8, n_layers * n_exp * exp_bytes);
    defer allocator.free(shard_bytes);
    for (0..n_layers) |li| {
        for (0..n_exp) |ei| {
            const base = (li * n_exp + ei) * exp_bytes;
            const tag: u8 = @intCast(0x20 + li * 16 + ei);
            @memset(shard_bytes[base .. base + exp_bytes], tag);
            shard_bytes[base] = @intCast(li * 10 + ei);
        }
    }
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "experts.bin", .data = shard_bytes });
    const abs_path = try std.fs.path.resolve(allocator, &.{ ".zig-cache/tmp", &tmp.sub_path, "experts.bin" });
    defer allocator.free(abs_path);

    var pool = try MxfpNvmeExpertPool.init(allocator, dev, .host_pinned, n_layers, n_exp, r_inter, r_hidden, true, 4);
    defer pool.deinit();

    for (0..n_layers) |li| {
        for (0..n_exp) |ei| {
            const base: u64 = (li * n_exp + ei) * exp_bytes;
            var l1q = SafetensorsDir.TensorLocation{ .shard_path = try allocator.dupe(u8, abs_path), .file_offset = base, .byte_len = q13_b, .dtype = .i8, .ndim = 2, .shape = .{ r_inter, r_hidden / 2, 0, 0, 0, 0, 0, 0 } };
            defer l1q.deinit(allocator);
            var l1s = SafetensorsDir.TensorLocation{ .shard_path = try allocator.dupe(u8, abs_path), .file_offset = base + q13_b, .byte_len = sc13_b, .dtype = .f8_e8m0, .ndim = 2, .shape = .{ r_inter, r_hidden / 32, 0, 0, 0, 0, 0, 0 } };
            defer l1s.deinit(allocator);
            var l3q = SafetensorsDir.TensorLocation{ .shard_path = try allocator.dupe(u8, abs_path), .file_offset = base + q13_b + sc13_b, .byte_len = q13_b, .dtype = .i8, .ndim = 2, .shape = .{ r_inter, r_hidden / 2, 0, 0, 0, 0, 0, 0 } };
            defer l3q.deinit(allocator);
            var l3s = SafetensorsDir.TensorLocation{ .shard_path = try allocator.dupe(u8, abs_path), .file_offset = base + 2 * q13_b + sc13_b, .byte_len = sc13_b, .dtype = .f8_e8m0, .ndim = 2, .shape = .{ r_inter, r_hidden / 32, 0, 0, 0, 0, 0, 0 } };
            defer l3s.deinit(allocator);
            var l2q = SafetensorsDir.TensorLocation{ .shard_path = try allocator.dupe(u8, abs_path), .file_offset = base + 2 * q13_b + 2 * sc13_b, .byte_len = q2_b, .dtype = .i8, .ndim = 2, .shape = .{ r_hidden, r_inter / 2, 0, 0, 0, 0, 0, 0 } };
            defer l2q.deinit(allocator);
            var l2s = SafetensorsDir.TensorLocation{ .shard_path = try allocator.dupe(u8, abs_path), .file_offset = base + 2 * q13_b + 2 * sc13_b + q2_b, .byte_len = sc2_b, .dtype = .f8_e8m0, .ndim = 2, .shape = .{ r_hidden, r_inter / 32, 0, 0, 0, 0, 0, 0 } };
            defer l2s.deinit(allocator);
            try pool.registerExpertLoc(@intCast(li), @intCast(ei), &l1q, &l1s, &l3q, &l3s, &l2q, &l2s);
        }
    }

    var mapped: [6]i32 = undefined;
    // Batch 0 on layer 0: all 4 experts miss -> fill all 4 pool slots without intra-batch eviction.
    try pool.prepareBatchSlots(0, &.{ 0, 1, 2, 3, 1, 0 }, &mapped);
    try std.testing.expectEqual(@as(u64, 4), pool.misses);
    try std.testing.expectEqual(mapped[1], mapped[4]);
    try std.testing.expectEqual(mapped[0], mapped[5]);
    const hp = pool.arena.buf.host_ptr.?;
    for (0..4) |ei| {
        const s: usize = @intCast(mapped[ei]);
        try std.testing.expectEqual(@as(u8, @intCast(ei)), hp[pool.w1_q_s.offset + s * q13_b]);
        try std.testing.expectEqual(@as(u8, @intCast(0x20 + ei)), hp[pool.w2_sc_s.offset + s * sc2_b + 1]);
    }
    // Repeat layer 0: 100% cache hit.
    try pool.prepareBatchSlots(0, &.{ 3, 2, 1, 0, 0, 2 }, &mapped);
    try std.testing.expectEqual(@as(u64, 4), pool.misses);
    try std.testing.expectEqual(@as(u64, 4), pool.hits);
    // Layer 1 misses all 4 experts -> evicts layer 0 cleanly and verifies new slice contents.
    try pool.prepareBatchSlots(1, &.{ 0, 1, 2, 3, 2, 3 }, &mapped);
    try std.testing.expectEqual(@as(u64, 8), pool.misses);
    for (0..4) |ei| {
        const s: usize = @intCast(mapped[ei]);
        try std.testing.expectEqual(@as(u8, @intCast(10 + ei)), hp[pool.w1_q_s.offset + s * q13_b]);
        try std.testing.expectEqual(@as(u8, @intCast(0x30 + ei)), hp[pool.w2_sc_s.offset + s * sc2_b + 1]);
    }
}

test "bf16BytesFitFp16 detects overflow, Inf/NaN, and subnormal underflow + grouped propagation" {
    const safe = [_]u8{ 0x00, 0x00, 0x80, 0x33, 0x80, 0x3f, 0x7f, 0x47, 0x7f, 0xc7 }; // 0, 2^-24, 1.0, +65280, -65280
    try std.testing.expect(bf16BytesFitFp16(&safe));
    const over = [_]u8{ 0x80, 0x3f, 0x80, 0x47 }; // 1.0, 65536.0
    try std.testing.expect(!bf16BytesFitFp16(&over));
    const tiny = [_]u8{ 0x80, 0x3f, 0x80, 0x32 }; // 1.0, 2^-26 (narrows to zero in FP16)
    try std.testing.expect(!bf16BytesFitFp16(&tiny));
    const inf_val = [_]u8{ 0x80, 0x7f }; // +Inf
    try std.testing.expect(!bf16BytesFitFp16(&inf_val));

    const parent_dense = DenseFloatMatrixGpu{
        .va = 0x1000,
        .rows = 128,
        .cols = 64,
        .is_bf16 = true,
        .fp16_range_safe = bf16BytesFitFp16(&tiny),
    };
    const grp = sliceDenseWoAGroup(parent_dense, 1, 64, 64);
    try std.testing.expect(!grp.f16_or_bf16.fp16_range_safe);
    try std.testing.expectEqual(@as(u64, 0x1000 + 64 * 64 * 2), grp.f16_or_bf16.va);
}

test "convertBf16ToFp16Bytes converts safe BF16 values bit-exact to FP16" {
    const safe_bf16 = [_]u16{ 0x0000, 0x8000, 0x3380, 0x3f80, 0xc060, 0x477f, 0xc77f }; // +0, -0, 2^-24, 1.0, -3.5, +65280, -65280
    var src: [safe_bf16.len * 2]u8 = undefined;
    for (safe_bf16, 0..) |b, i| std.mem.writeInt(u16, src[i * 2 ..][0..2], b, .little);
    const dst = try convertBf16ToFp16Bytes(std.testing.allocator, &src);
    defer std.testing.allocator.free(dst);
    for (safe_bf16, 0..) |b, i| {
        const expected_f: f32 = @bitCast(@as(u32, b) << 16);
        const got_bits = std.mem.readInt(u16, dst[i * 2 ..][0..2], .little);
        const got_f: f32 = @floatCast(@as(f16, @bitCast(got_bits)));
        try std.testing.expectEqual(@as(u32, @bitCast(expected_f)), @as(u32, @bitCast(got_f)));
    }
    // Tiny near-zero BF16 subnormal (2^-26) passes range check and rounds to <= 6e-8; overflow/Inf still rejected.
    const tiny = [_]u8{ 0x80, 0x3f, 0x80, 0x32 }; // 1.0, 2^-26
    try std.testing.expect(bf16BytesFitFp16Range(&tiny));
    const tiny_dst = try convertBf16ToFp16Bytes(std.testing.allocator, &tiny);
    defer std.testing.allocator.free(tiny_dst);
    const tiny_got: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, tiny_dst[2..4], .little))));
    try std.testing.expect(@abs(tiny_got - @as(f32, @bitCast(@as(u32, 0x3280) << 16))) <= 6e-8);
    const over = [_]u8{ 0x80, 0x3f, 0x80, 0x47 }; // 1.0, 65536.0
    try std.testing.expect(!bf16BytesFitFp16Range(&over));
    const inf_val = [_]u8{ 0x80, 0x7f }; // +Inf
    try std.testing.expect(!bf16BytesFitFp16Range(&inf_val));
}

test "finalizeSlicedMxfpMat keeps cols%64==32 as mxfp8 unless allow_pad_64 is true" {
    const allocator = std.testing.allocator;
    const MockCtx = struct {
        allocs: std.ArrayList([]align(256) u8) = .empty,
        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            return .{ .backend = .cpu, .num_gpus = 1, .gpus = undefined };
        }
        fn deinit(_: *anyopaque) void {}
        fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const buf = std.testing.allocator.alignedAlloc(u8, .fromByteUnits(256), bytes) catch return error.OutOfMemory;
            self.allocs.append(std.testing.allocator, buf) catch return error.OutOfMemory;
            return .{ .va = @intFromPtr(buf.ptr), .size = bytes, .handle = @intCast(self.allocs.items.len), .host_ptr = buf.ptr, .kind = kind, .dev_idx = dev };
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (buf.handle == 0) return;
            const idx: usize = @intCast(buf.handle - 1);
            if (idx < self.allocs.items.len and self.allocs.items[idx].len > 0) {
                std.testing.allocator.free(self.allocs.items[idx]);
                self.allocs.items[idx] = &.{};
            }
        }
        fn enablePeerAccess(_: *anyopaque, _: u32, _: u32, buf: hal.GpuBuf) hal.Error!u64 {
            return buf.va;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.Unsupported;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.Unsupported;
        }
        fn createQueue(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.Unsupported;
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
            return error.Unsupported;
        }
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {
            return error.Unsupported;
        }
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn copyH2D(_: *anyopaque, buf: hal.GpuBuf, off: usize, src: []const u8) hal.Error!void {
            @memcpy(buf.host_ptr.?[off..][0..src.len], src);
        }
        fn copyD2H(_: *anyopaque, dst: []u8, buf: hal.GpuBuf, off: usize) hal.Error!void {
            @memcpy(dst, buf.host_ptr.?[off..][0..dst.len]);
        }
        fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.Unsupported;
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 1;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 0;
        }
        fn gpuInfo(_: *anyopaque, dev: u32) hal.GpuInfo {
            return .{ .dev_idx = dev, .gpu_id = 0, .drm_render_minor = 0, .simd_count = 1, .gfx_target = 0 };
        }
        fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {
            return error.Unsupported;
        }
        fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {
            return error.Unsupported;
        }
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
    };
    const vt = hal.DeviceHAL.VTable{
        .initDevices = MockCtx.initDevices,
        .deinit = MockCtx.deinit,
        .allocMem = MockCtx.allocMem,
        .importDmabuf = MockCtx.importDmabuf,
        .freeMem = MockCtx.freeMem,
        .enablePeerAccess = MockCtx.enablePeerAccess,
        .loadHsaco = MockCtx.loadHsaco,
        .getKernel = MockCtx.getKernel,
        .createQueue = MockCtx.createQueue,
        .destroyQueue = MockCtx.destroyQueue,
        .submitKernel = MockCtx.submitKernel,
        .submitKernelEx = MockCtx.submitKernelEx,
        .flushQueue = MockCtx.flushQueue,
        .submitBarrier = MockCtx.submitBarrier,
        .waitSignal = MockCtx.waitSignal,
        .pollSignal = MockCtx.pollSignal,
        .submitCopyAsync = MockCtx.submitCopyAsync,
        .submitCopyBatchAsync = MockCtx.submitCopyBatchAsync,
        .copyH2D = MockCtx.copyH2D,
        .copyD2H = MockCtx.copyD2H,
        .allocSignal = MockCtx.allocSignal,
        .freeSignal = MockCtx.freeSignal,
        .simdCount = MockCtx.simdCount,
        .gfxTarget = MockCtx.gfxTarget,
        .gpuInfo = MockCtx.gpuInfo,
        .beginGraphCapture = MockCtx.beginGraphCapture,
        .endGraphCapture = MockCtx.endGraphCapture,
        .replayGraph = MockCtx.replayGraph,
    };
    var mock = MockCtx{};
    defer mock.allocs.deinit(allocator);
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &vt };
    var arena = try VramArena.init(dev, 0, 16 * 1024, .device_cached);
    defer arena.deinit(dev);

    const rows: u32 = 2;
    const cols: u32 = 288;
    const q_bytes = try allocator.alloc(u8, rows * cols);
    defer allocator.free(q_bytes);
    @memset(q_bytes, 0x38); // 1.0 in E4M3
    const sc_bytes = try allocator.alloc(u8, rows * (cols / 32));
    defer allocator.free(sc_bytes);
    @memset(sc_bytes, 127); // 1.0 in UE8M0
    const sl = SlicedMxfpHost{
        .allocator = allocator,
        .is_unquantized = false,
        .is_bf16 = false,
        .is_fp4 = false,
        .rows = rows,
        .cols = cols,
        .group_size = 32,
        .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
        .q_bytes = q_bytes,
        .sc_bytes = sc_bytes,
    };

    const m_no_pad = try finalizeSlicedMxfpMat(allocator, dev, &arena, sl, true, false);
    try std.testing.expect(m_no_pad == .mxfp8);
    try std.testing.expectEqual(@as(u32, 288), m_no_pad.mxfp8.cols);

    const m_pad = try finalizeSlicedMxfpMat(allocator, dev, &arena, sl, true, true);
    try std.testing.expect(m_pad == .i8_blk);
    try std.testing.expectEqual(@as(u32, 320), m_pad.i8_blk.cols);
    try std.testing.expectEqual(@as(u32, 288), m_pad.i8_blk.orig_cols);
}

test "isMxfp8WeightTensor classifies U8 MXFP8 vs packed MXFP4 accurately" {
    // U8 under mxfp8 checkpoint -> MXFP8 even with [N, K/32]
    try std.testing.expect(mtp_mod.isMxfp8WeightTensor(.u8, 64, 128, 64, 4, .mxfp8));
    // U8 under mixed mxfp4_mxfp8 with [N, K/32] -> MXFP8
    try std.testing.expect(mtp_mod.isMxfp8WeightTensor(.u8, 64, 128, 64, 4, .mxfp4_mxfp8));
    // U8 under mixed mxfp4_mxfp8 with [N, (2*raw_cols)/32 = raw_cols/16] -> MXFP4
    try std.testing.expect(!mtp_mod.isMxfp8WeightTensor(.u8, 64, 64, 64, 4, .mxfp4_mxfp8));
    // U8 under mxfp4 checkpoint -> MXFP4
    try std.testing.expect(!mtp_mod.isMxfp8WeightTensor(.u8, 64, 64, 64, 4, .mxfp4));
    // f8_e4m3 always MXFP8, i8 always MXFP4
    try std.testing.expect(mtp_mod.isMxfp8WeightTensor(.f8_e4m3, 64, 128, 64, 4, .mxfp4_mxfp8));
    try std.testing.expect(!mtp_mod.isMxfp8WeightTensor(.i8, 64, 64, 64, 4, .mxfp4_mxfp8));
}

test "deepseek41 FITQ2 TP4 keeps shared-expert slices on rotation boundaries" {
    const t = std.testing;
    var mc = ds41_cfg.defaultModelConfig();
    mc.quant_format = .fitq;
    mc.quant_version = 2;
    mc.o_groups = 8;
    mc.n_routed_experts = 384;
    mc.intermediate_size = 2304;
    mc.shared_expert_intermediate_size = 2304;

    var covered: u32 = 0;
    for ([_]u32{ 640, 640, 512, 512 }, 0..) |width, rank| {
        const plan = try planTpShardingEx(&mc, 4, @intCast(rank), .padded);
        try t.expect(plan.shared_active and plan.shared_sharded);
        try t.expectEqual(covered, plan.shared_inter_start);
        try t.expectEqual(width, plan.shared_inter_local);
        try t.expectEqual(@as(u32, 0), (plan.shared_inter_start | plan.shared_inter_local) % 128);
        try t.expectEqual(@as(u32, 16), plan.n_heads_local);
        try t.expectEqual(@as(u32, 2), plan.o_groups_local);
        try t.expectEqual(@as(u32, 2), plan.moe_tp_world);
        try t.expectEqual(@as(u32, 2), plan.moe_ep_world);
        try t.expectEqual(@as(u32, 192), plan.n_experts_local);
        try t.expectEqual(@as(u32, 1152), plan.moe_inter_local);
        try t.expectEqual(@as(u32, @intCast((rank % 2) * 1152)), plan.moe_inter_start);
        try t.expectEqual(@as(u32, @intCast(rank / 2)), plan.moe_ep_rank);
        try t.expectEqual(@as(u32, @intCast(rank % 2)), plan.moe_tp_rank);
        covered += width;
    }
    try t.expectEqual(mc.shared_expert_intermediate_size, covered);
}

test "deepseek41 FITQ2 TP8 covers all 18 shared blocks and 384 routed experts" {
    const t = std.testing;
    var mc = ds41_cfg.defaultModelConfig();
    mc.quant_format = .fitq;
    mc.quant_version = 2;
    mc.o_groups = 8;
    mc.n_routed_experts = 384;
    mc.intermediate_size = 2304;
    mc.shared_expert_intermediate_size = 2304;

    var seen: [384]bool = @splat(false);
    var covered: u32 = 0;
    for ([_]u32{ 384, 384, 256, 256, 256, 256, 256, 256 }, 0..) |width, rank| {
        const plan = try planTpShardingEx(&mc, 8, @intCast(rank), .padded);
        try t.expect(plan.shared_active and plan.shared_sharded);
        try t.expectEqual(covered, plan.shared_inter_start);
        try t.expectEqual(width, plan.shared_inter_local);
        try t.expectEqual(@as(u32, 0), (plan.shared_inter_start | plan.shared_inter_local) % 128);
        try t.expectEqual(@as(u32, 8), plan.n_heads_local);
        try t.expectEqual(@as(u32, 1), plan.o_groups_local);
        try t.expectEqual(@as(u32, 8), plan.moe_ep_world);
        try t.expectEqual(@as(u32, 48), plan.n_experts_local);
        try t.expectEqual(mc.intermediate_size, plan.moe_inter_local);
        try t.expectEqual(@as(u32, @intCast(rank)), plan.moe_ep_rank);
        try t.expectEqual(@as(u32, @intCast(rank * 8)), plan.head_start);
        try t.expectEqual(@as(u32, @intCast(rank)), plan.o_group_start);
        for (0..plan.n_experts_local) |local| {
            const global = local * plan.moe_ep_world + plan.moe_ep_rank;
            try t.expect(global < seen.len and !seen[global]);
            seen[global] = true;
        }
        covered += width;
    }
    try t.expectEqual(mc.shared_expert_intermediate_size, covered);
    try t.expect(std.mem.allEqual(bool, &seen, true));
    try t.expectError(error.InvalidTpRank, planTpShardingEx(&mc, 8, 8, .padded));
}

test "deepseek41 FITQ2 expert plan preserves fused gate and up halves" {
    const fitq2 = @import("../../loader/fitq2.zig");
    const t = std.testing;
    var mc = ds41_cfg.defaultModelConfig();
    mc.hidden_size = 256;
    mc.intermediate_size = 128;
    const records = [_]fitq2.Record{
        .{ .name = "layers.0.ffn.experts.0.down", .kind = .@"packed", .layer = 0, .role = "experts", .rank = 2, .shape = .{ 256, 128, 1, 1, 1, 1, 1, 1 }, .code2 = .fq3, .input_major = true, .rot_in = 128, .rot_out = 128 },
        .{ .name = "layers.0.ffn.experts.0.gate_up", .kind = .@"packed", .layer = 0, .role = "experts", .rank = 2, .shape = .{ 256, 256, 1, 1, 1, 1, 1, 1 }, .code2 = .fq2p5, .input_major = true, .rot_in = 128, .rot_out = 128 },
    };
    var head: fitq2.Head = undefined;
    head.records = &records;
    head.skipped = &.{};
    const src: fitq_loader_common.Fitq2Source = .{ .head = &head };
    const expert = try planFitq2Expert(src, &mc, 0, 0);
    try t.expectEqual(@as(u32, 128), expert.gate.r_out);
    try t.expectEqual(@as(u32, 0), expert.gate.rowRanges()[0].row_start);
    try t.expectEqual(@as(u32, 128), expert.up.r_out);
    try t.expectEqual(@as(u32, 128), expert.up.rowRanges()[0].row_start);
    try t.expectEqual(@as(u32, 256), expert.down.r_out);
    try t.expectEqual(@as(u32, 128), expert.down.k_out);
    try t.expectError(error.InvalidFitqExpert, planFitq2Expert(src, &mc, 0, mc.n_routed_experts));
    mc.intermediate_size = 256;
    try t.expectError(error.InvalidFitqShape, planFitq2Expert(src, &mc, 0, 0));
}

test "deepseek41 planTpSharding selects TP vs EP fallback for HI2 v6 vs MXFP" {
    var mc_mxfp = ds41_cfg.defaultModelConfig();
    const p_mxfp_8 = try planTpSharding(&mc_mxfp, 8, 3);
    try std.testing.expectEqual(@as(u32, 8), p_mxfp_8.n_heads_local);
    try std.testing.expectEqual(@as(u32, 24), p_mxfp_8.head_start);
    try std.testing.expectEqual(@as(u32, 4), p_mxfp_8.o_groups_local);
    try std.testing.expectEqual(@as(u32, 12), p_mxfp_8.o_group_start);
    try std.testing.expect(p_mxfp_8.shared_sharded);
    try std.testing.expectEqual(@as(u32, 192), p_mxfp_8.shared_inter_local);
    try std.testing.expect(p_mxfp_8.moe_is_ep);
    try std.testing.expectEqual(@as(u32, 16), p_mxfp_8.n_experts_local);
    try std.testing.expectEqual(mc_mxfp.intermediate_size, p_mxfp_8.moe_inter_local);

    var mc_mxfp_nondiv = mc_mxfp;
    mc_mxfp_nondiv.n_routed_experts = 100;
    const p_mxfp_tp_fb = try planTpSharding(&mc_mxfp_nondiv, 8, 3);
    try std.testing.expect(!p_mxfp_tp_fb.moe_is_ep);
    try std.testing.expectEqual(@as(u32, 192), p_mxfp_tp_fb.moe_inter_local);

    var mc_hi2 = ds41_cfg.defaultModelConfig();
    mc_hi2.quant_format = .hi2_v6_0;
    mc_hi2.hi2_rot_in = 128;
    const p_hi2_2 = try planTpSharding(&mc_hi2, 2, 1);
    try std.testing.expect(p_hi2_2.moe_is_ep);
    try std.testing.expectEqual(@as(u32, 64), p_hi2_2.n_experts_local);
    try std.testing.expect(p_hi2_2.shared_sharded);
    try std.testing.expectEqual(mc_hi2.intermediate_size, p_hi2_2.moe_inter_local);

    const p_hi2_4 = try planTpSharding(&mc_hi2, 4, 2);
    try std.testing.expect(!p_hi2_4.moe_is_ep);
    try std.testing.expectEqual(@as(u32, 4), p_hi2_4.moe_tp_world);
    try std.testing.expectEqual(@as(u32, 1), p_hi2_4.moe_ep_world);
    try std.testing.expectEqual(@as(u32, 128), p_hi2_4.n_experts_local);
    try std.testing.expectEqual(@as(u32, 384), p_hi2_4.moe_inter_local);
    try std.testing.expect(p_hi2_4.shared_sharded);

    var mc_hi2_2304 = mc_hi2;
    mc_hi2_2304.intermediate_size = 2304;
    const p_hi2_2304_4 = try planTpSharding(&mc_hi2_2304, 4, 2);
    try std.testing.expect(!p_hi2_2304_4.moe_is_ep);
    try std.testing.expectEqual(@as(u32, 4), p_hi2_2304_4.moe_tp_world);
    try std.testing.expectEqual(@as(u32, 1), p_hi2_2304_4.moe_ep_world);
    try std.testing.expectEqual(@as(u32, 128), p_hi2_2304_4.n_experts_local);
    try std.testing.expectEqual(@as(u32, 640), p_hi2_2304_4.moe_inter_local);
    try std.testing.expectEqual(@as(u32, 512), p_hi2_2304_4.moe_inter_min);
    try std.testing.expect(p_hi2_2304_4.shared_sharded);

    const p_hi2_8 = try planTpSharding(&mc_hi2, 8, 5);
    try std.testing.expect(p_hi2_8.moe_is_ep);
    try std.testing.expectEqual(@as(u32, 2), p_hi2_8.moe_ep_world);
    try std.testing.expectEqual(@as(u32, 1), p_hi2_8.moe_ep_rank);
    try std.testing.expectEqual(@as(u32, 4), p_hi2_8.moe_tp_world);
    try std.testing.expectEqual(@as(u32, 1), p_hi2_8.moe_tp_rank);
    try std.testing.expectEqual(@as(u32, 64), p_hi2_8.n_experts_local);
    try std.testing.expectEqual(@as(u32, 384), p_hi2_8.moe_inter_local);
    try std.testing.expect(!p_hi2_8.shared_active);
    try std.testing.expect(p_hi2_8.shared_sharded);
    try std.testing.expectEqual(@as(u32, 384), p_hi2_8.shared_inter_local);

    // Hybrid TP=4 x EP=2 for DSV4.1 HI2-2.8bpw (inter=2304=18*128, ne=384, TP=8).
    var mc_ds41_hi2 = mc_hi2;
    mc_ds41_hi2.intermediate_size = 2304;
    mc_ds41_hi2.n_routed_experts = 384;
    var rank_total_inter: [8]u64 = @splat(0);
    for (0..8) |r| {
        const p = try planTpSharding(&mc_ds41_hi2, 8, @intCast(r));
        try std.testing.expect(p.moe_is_ep);
        try std.testing.expectEqual(@as(u32, 2), p.moe_ep_world);
        try std.testing.expectEqual(@as(u32, @intCast(r / 4)), p.moe_ep_rank);
        try std.testing.expectEqual(@as(u32, 4), p.moe_tp_world);
        try std.testing.expectEqual(@as(u32, @intCast(r % 4)), p.moe_tp_rank);
        try std.testing.expectEqual(@as(u32, 192), p.n_experts_local);
        try std.testing.expectEqual(@as(u32, 640), p.moe_inter_local);
        try std.testing.expectEqual(@as(u32, 512), p.moe_inter_min);
        try std.testing.expectEqual(@as(u32, 128), p.moe_stride_align);
        try std.testing.expectEqual(@as(u32, 2304), p.moe_inter_total);
        for (0..p.n_experts_local) |ei| {
            const es = planMoeExpertSlice(p, @intCast(ei));
            try std.testing.expect((es.start % 128) == 0 and (es.count % 128) == 0);
            try std.testing.expect(es.count == 512 or es.count == 640);
            rank_total_inter[r] += es.count;
        }
    }
    // Every rank holds identical total intermediate rows (96*640 + 96*512 = 110592 = 48*2304).
    for (rank_total_inter) |tot_i| {
        try std.testing.expectEqual(@as(u64, 48 * 2304), tot_i);
    }
    // Every local expert partitions [0..2304) with zero overlap and zero gaps.
    for (0..192) |ei| {
        for (0..2) |ep_r| {
            var cursor: u32 = 0;
            for (0..4) |tp_r| {
                const p = try planTpSharding(&mc_ds41_hi2, 8, @intCast(ep_r * 4 + tp_r));
                const es = planMoeExpertSlice(p, @intCast(ei));
                try std.testing.expectEqual(cursor, es.start);
                const exp_cnt: u32 = if (((ei & 1) == 0 and tp_r < 2) or ((ei & 1) == 1 and tp_r >= 2)) 640 else 512;
                try std.testing.expectEqual(exp_cnt, es.count);
                cursor += es.count;
            }
            try std.testing.expectEqual(@as(u32, 2304), cursor);
        }
    }

    const p_hi2_8_r0 = try planTpSharding(&mc_hi2, 8, 0);
    try std.testing.expect(p_hi2_8_r0.shared_active);
    try std.testing.expect(p_hi2_8_r0.shared_sharded);
    try std.testing.expectEqual(@as(u32, 0), p_hi2_8_r0.shared_inter_start);
    try std.testing.expectEqual(@as(u32, 384), p_hi2_8_r0.shared_inter_local);

    // Exact zero-repack TP=2 shared_expert sharding for 2304 @ TP=8, align=128 -> ranks 0 & 4 (1152 each).
    var mc_hi2_sh2304 = mc_hi2;
    mc_hi2_sh2304.shared_expert_intermediate_size = 2304;
    const p_sh_r0 = try planTpSharding(&mc_hi2_sh2304, 8, 0);
    const p_sh_r4 = try planTpSharding(&mc_hi2_sh2304, 8, 4);
    const p_sh_r1 = try planTpSharding(&mc_hi2_sh2304, 8, 1);
    try std.testing.expect(p_sh_r0.shared_active and p_sh_r0.shared_sharded);
    try std.testing.expectEqual(@as(u32, 0), p_sh_r0.shared_inter_start);
    try std.testing.expectEqual(@as(u32, 1152), p_sh_r0.shared_inter_local);
    try std.testing.expect(p_sh_r4.shared_active and p_sh_r4.shared_sharded);
    try std.testing.expectEqual(@as(u32, 1152), p_sh_r4.shared_inter_start);
    try std.testing.expectEqual(@as(u32, 1152), p_sh_r4.shared_inter_local);
    try std.testing.expect(!p_sh_r1.shared_active);
    try std.testing.expectEqual(@as(u32, 8), engramWkvShardDivisor(25600, 8));
    try std.testing.expectEqual(@as(u32, 1), engramWkvShardDivisor(25616, 8));

    // Balanced rot_in=128-aligned shared_expert sharding across all ranks when n_blocks >= tp_world:
    // 2304 @ TP=8 -> [384,384,256x6], 1536 @ TP=8 -> [256x4,128x4], 1408 @ TP=8 -> [256x3,128x5],
    // 2304 @ TP=2 -> 2x1152; falls back to padded active_ranks when n_blocks < tp_world (e.g. 512 @ TP=8).
    var sh_cursor: u32 = 0;
    for (0..8) |r| {
        const pr = try planTpShardingEx(&mc_hi2_sh2304, 8, @intCast(r), .padded);
        const exp_cnt: u32 = if (r < 2) 384 else 256;
        try std.testing.expect(pr.shared_active and pr.shared_sharded);
        try std.testing.expectEqual(sh_cursor, pr.shared_inter_start);
        try std.testing.expectEqual(exp_cnt, pr.shared_inter_local);
        sh_cursor += pr.shared_inter_local;
    }
    try std.testing.expectEqual(@as(u32, 2304), sh_cursor);
    const p_sh_tp2 = try planTpShardingEx(&mc_hi2_sh2304, 2, 1, .padded);
    try std.testing.expect(p_sh_tp2.shared_active and p_sh_tp2.shared_sharded);
    try std.testing.expectEqual(@as(u32, 1152), p_sh_tp2.shared_inter_start);
    try std.testing.expectEqual(@as(u32, 1152), p_sh_tp2.shared_inter_local);

    var sh1536_cursor: u32 = 0;
    for (0..8) |r| {
        const pr = try planTpShardingEx(&mc_hi2, 8, @intCast(r), .padded);
        const exp_cnt: u32 = if (r < 4) 256 else 128;
        try std.testing.expect(pr.shared_active and pr.shared_sharded);
        try std.testing.expectEqual(sh1536_cursor, pr.shared_inter_start);
        try std.testing.expectEqual(exp_cnt, pr.shared_inter_local);
        sh1536_cursor += pr.shared_inter_local;
    }
    try std.testing.expectEqual(@as(u32, 1536), sh1536_cursor);

    var mc_hi2_1408 = mc_hi2;
    mc_hi2_1408.shared_expert_intermediate_size = 1408;
    var sh1408_cursor: u32 = 0;
    for (0..8) |r| {
        const pr = try planTpShardingEx(&mc_hi2_1408, 8, @intCast(r), .padded);
        const exp_cnt: u32 = if (r < 3) 256 else 128;
        try std.testing.expect(pr.shared_active and pr.shared_sharded);
        try std.testing.expectEqual(sh1408_cursor, pr.shared_inter_start);
        try std.testing.expectEqual(exp_cnt, pr.shared_inter_local);
        sh1408_cursor += pr.shared_inter_local;
    }
    try std.testing.expectEqual(@as(u32, 1408), sh1408_cursor);

    // Fallback when n_blocks < tp_world: 512 @ TP=8, align=128 -> 4x128 active + 4 inactive.
    var mc_hi2_512 = mc_hi2;
    mc_hi2_512.shared_expert_intermediate_size = 512;
    const p_512_3 = try planTpShardingEx(&mc_hi2_512, 8, 3, .padded);
    const p_512_4 = try planTpShardingEx(&mc_hi2_512, 8, 4, .padded);
    try std.testing.expect(p_512_3.shared_active and p_512_3.shared_sharded);
    try std.testing.expectEqual(@as(u32, 3 * 128), p_512_3.shared_inter_start);
    try std.testing.expectEqual(@as(u32, 128), p_512_3.shared_inter_local);
    try std.testing.expect(!p_512_4.shared_active);
}

test "deepseek41 quantizeRowsSymI8 matches symmetric per-row Q8 quantization" {
    const allocator = std.testing.allocator;
    const src_f32 = [_]f32{ 0.0, 1.0, -2.0, 0.5, 0.0, 0.0, 0.0, 0.0 };
    const qr = try quantizeRowsSymI8(allocator, std.mem.sliceAsBytes(&src_f32), .f32, 2, 4);
    defer qr.deinit(allocator);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0 / 127.0), qr.sc[0], 1e-6);
    try std.testing.expectEqual(@as(i8, 0), qr.q[0]);
    try std.testing.expectEqual(@as(i8, 64), qr.q[1]);
    try std.testing.expectEqual(@as(i8, -127), qr.q[2]);
    try std.testing.expectEqual(@as(i8, 32), qr.q[3]);
    try std.testing.expectEqual(@as(f32, 0.0), qr.sc[1]);
    for (qr.q[4..8]) |v| try std.testing.expectEqual(@as(i8, 0), v);

    const src_f16 = [_]f16{ -1.5, 0.75, 0.0, 3.0 };
    const qr16 = try quantizeRowsSymI8(allocator, std.mem.sliceAsBytes(&src_f16), .f16, 1, 4);
    defer qr16.deinit(allocator);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0 / 127.0), qr16.sc[0], 1e-6);
    try std.testing.expectEqual(@as(i8, -64), qr16.q[0]);
    try std.testing.expectEqual(@as(i8, 127), qr16.q[3]);

    const src_bf16 = [_]u16{
        @intCast(@as(u32, @bitCast(@as(f32, 2.0))) >> 16),
        @intCast(@as(u32, @bitCast(@as(f32, -1.0))) >> 16),
    };
    const qr_bf = try quantizeRowsSymI8(allocator, std.mem.sliceAsBytes(&src_bf16), .bf16, 1, 2);
    defer qr_bf.deinit(allocator);
    try std.testing.expectEqual(@as(i8, 127), qr_bf.q[0]);
    try std.testing.expectEqual(@as(i8, -64), qr_bf.q[1]);
}

test "deepseek41 QuantMode.fromModelConfig maps HI2 v6 and MXFP modes" {
    var mc = ds41_cfg.defaultModelConfig();
    try std.testing.expectEqual(QuantMode.mxfp4_mxfp8, try QuantMode.fromModelConfig(&mc));
    mc.quant_format = .mxfp4;
    try std.testing.expectEqual(QuantMode.mxfp4, try QuantMode.fromModelConfig(&mc));
    mc.quant_format = .mxfp8;
    try std.testing.expectEqual(QuantMode.mxfp8, try QuantMode.fromModelConfig(&mc));
    mc.quant_format = .hi2_v6_0;
    try std.testing.expectEqual(QuantMode.hi2_v6, try QuantMode.fromModelConfig(&mc));
    mc.quant_format = .hi2_v6_1;
    try std.testing.expectEqual(QuantMode.hi2_v6, try QuantMode.fromModelConfig(&mc));
    mc.quant_format = .none;
    try std.testing.expectError(error.UnsupportedQuantMethod, QuantMode.fromModelConfig(&mc));
}

test "deepseek41 measureModelFootprint reads synthetic MXFP4+MXFP8 .hix2pack across TP ranks" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mc = ds41_cfg.defaultModelConfig();
    mc.quant_format = .mxfp4_mxfp8;
    mc.num_hidden_layers = 1;
    mc.num_attention_heads = 4;
    mc.o_groups = 4;
    mc.hidden_size = 64;
    mc.q_lora_rank = 32;
    mc.kv_lora_rank = 32;
    mc.o_lora_rank = 32;
    mc.qk_nope_head_dim = 32;
    mc.qk_rope_head_dim = 32;
    mc.head_dim = 64;
    mc.v_head_dim = 64;
    mc.intermediate_size = 64;
    mc.shared_expert_intermediate_size = 64;
    mc.n_routed_experts = 4;
    mc.num_experts_per_tok = 2;
    mc.indexer_n_heads = 2;
    mc.indexer_head_dim = 32;
    mc.vocab_size = 64;
    mc.padded_vocab_size = 64;
    mc.engram_layer_mask = 0;

    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_ds41_wt_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }

    const pack_path = try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{tmp_dir});
    defer allocator.free(pack_path);
    const pack_z = try allocator.allocSentinel(u8, pack_path.len, 0);
    defer {
        util.common.unlinkZ(pack_z.ptr);
        allocator.free(pack_z);
    }
    @memcpy(pack_z, pack_path);

    var bufs: std.ArrayList([]u8) = .empty;
    defer {
        for (bufs.items) |b| allocator.free(b);
        bufs.deinit(allocator);
    }
    var shapes_owned: std.ArrayList([]usize) = .empty;
    defer {
        for (shapes_owned.items) |s| allocator.free(s);
        shapes_owned.deinit(allocator);
    }
    var items: std.ArrayList(hix2pack.PackWriteItem) = .empty;
    defer items.deinit(allocator);

    const addTensor = struct {
        fn call(
            alloc: std.mem.Allocator,
            b_list: *std.ArrayList([]u8),
            sh_list: *std.ArrayList([]usize),
            i_list: *std.ArrayList(hix2pack.PackWriteItem),
            name: []const u8,
            dtype: st.DType,
            shape: []const usize,
            byte_len: usize,
        ) !void {
            const name_owned = try alloc.dupe(u8, name);
            try b_list.append(alloc, name_owned);
            const sh_owned = try alloc.dupe(usize, shape);
            try sh_list.append(alloc, sh_owned);
            const buf = try alloc.alloc(u8, byte_len);
            @memset(buf, 1);
            try b_list.append(alloc, buf);
            try i_list.append(alloc, .{
                .name = name_owned,
                .dtype = dtype,
                .shape = sh_owned,
                .data = buf,
            });
        }
    }.call;

    const addMxfp8Dense = struct {
        fn call(
            alloc: std.mem.Allocator,
            b_list: *std.ArrayList([]u8),
            sh_list: *std.ArrayList([]usize),
            i_list: *std.ArrayList(hix2pack.PackWriteItem),
            prefix: []const u8,
            rows: usize,
            cols: usize,
            tiled_scale: bool,
        ) !void {
            var nb: [128]u8 = undefined;
            const w_name = try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix});
            const s1 = [_]usize{ rows, cols };
            try addTensor(alloc, b_list, sh_list, i_list, w_name, .f8_e4m3, &s1, rows * cols);
            const sc_name = try std.fmt.bufPrint(&nb, "{s}.scale", .{prefix});
            const sc_rows = if (tiled_scale) (rows + 31) / 32 else rows;
            const s2 = [_]usize{ sc_rows, cols / 32 };
            try addTensor(alloc, b_list, sh_list, i_list, sc_name, .u8, &s2, sc_rows * (cols / 32));
        }
    }.call;

    try addMxfp8Dense(allocator, &bufs, &shapes_owned, &items, "layers.0.attn.wq_a", 32, 64, true);
    try addMxfp8Dense(allocator, &bufs, &shapes_owned, &items, "layers.0.attn.wq_b", 256, 32, false);
    try addMxfp8Dense(allocator, &bufs, &shapes_owned, &items, "layers.0.attn.wkv", 32, 64, false);
    try addMxfp8Dense(allocator, &bufs, &shapes_owned, &items, "layers.0.attn.wo_a", 128, 64, false);
    try addMxfp8Dense(allocator, &bufs, &shapes_owned, &items, "layers.0.attn.wo_b", 64, 128, false);
    try addMxfp8Dense(allocator, &bufs, &shapes_owned, &items, "layers.0.ffn.shared_experts.w1", 64, 64, false);
    try addMxfp8Dense(allocator, &bufs, &shapes_owned, &items, "layers.0.ffn.shared_experts.w3", 64, 64, false);
    try addMxfp8Dense(allocator, &bufs, &shapes_owned, &items, "layers.0.ffn.shared_experts.w2", 64, 64, false);
    try addMxfp8Dense(allocator, &bufs, &shapes_owned, &items, "layers.0.attn.compressor.wkv", 32, 32, false);
    try addMxfp8Dense(allocator, &bufs, &shapes_owned, &items, "layers.0.attn.indexer.wk", 32, 64, false);
    try addMxfp8Dense(allocator, &bufs, &shapes_owned, &items, "layers.0.attn.indexer.wq_b", 64, 32, false);
    try addMxfp8Dense(allocator, &bufs, &shapes_owned, &items, "layers.0.attn.indexer.weights_proj", 2, 64, false);

    // Routed experts in MXFP4 ([n_exp, rows, cols/2] blocks + [n_exp, rows, cols/32] scales)
    {
        const s_q = [_]usize{ 4, 64, 32 };
        const s_sc = [_]usize{ 4, 64, 2 };
        try addTensor(allocator, &bufs, &shapes_owned, &items, "layers.0.ffn.experts.w1.blocks", .u8, &s_q, 4 * 64 * 32);
        try addTensor(allocator, &bufs, &shapes_owned, &items, "layers.0.ffn.experts.w1.scales", .u8, &s_sc, 4 * 64 * 2);
        try addTensor(allocator, &bufs, &shapes_owned, &items, "layers.0.ffn.experts.w3.blocks", .u8, &s_q, 4 * 64 * 32);
        try addTensor(allocator, &bufs, &shapes_owned, &items, "layers.0.ffn.experts.w3.scales", .u8, &s_sc, 4 * 64 * 2);
        try addTensor(allocator, &bufs, &shapes_owned, &items, "layers.0.ffn.experts.w2.blocks", .u8, &s_q, 4 * 64 * 32);
        try addTensor(allocator, &bufs, &shapes_owned, &items, "layers.0.ffn.experts.w2.scales", .u8, &s_sc, 4 * 64 * 2);
    }

    // Minimal dense norms + embed/head
    const vec64 = [_]usize{64};
    const mat_emb = [_]usize{ 64, 64 };
    try addTensor(allocator, &bufs, &shapes_owned, &items, "embed.weight", .f16, &mat_emb, 64 * 64 * 2);
    try addTensor(allocator, &bufs, &shapes_owned, &items, "norm.weight", .f32, &vec64, 64 * 4);
    try addTensor(allocator, &bufs, &shapes_owned, &items, "head.weight", .f16, &mat_emb, 64 * 64 * 2);

    var meta: hix2pack.ModelMeta = .{};
    meta.hidden_size = mc.hidden_size;
    meta.num_layers = mc.num_hidden_layers;
    meta.vocab_size = mc.vocab_size;
    _ = io;
    _ = try hix2pack.writePackFile(allocator, pack_path, meta, items.items);

    const fp1 = try measureModelFootprint(allocator, pack_path, mc, 1, 0);
    defer fp1.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), fp1.layer_geoms.len);
    try std.testing.expect(fp1.globals_bytes > 0);
    try std.testing.expect(fp1.dense_bytes > 0);
    try std.testing.expectEqual(@as(usize, 64 * 32), fp1.layer_geoms[0].w1_q_bytes);
    try std.testing.expectEqual(@as(usize, 64 * 2), fp1.layer_geoms[0].w1_sc_bytes);
    try std.testing.expect(fp1.layer_geoms[0].slot_stride_bytes >= 3 * (64 * 32 + 64 * 2));

    const fp2 = try measureModelFootprint(allocator, pack_path, mc, 2, 1);
    defer fp2.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 64 * 32), fp2.layer_geoms[0].w1_q_bytes);
    try std.testing.expectEqual(@as(usize, 64 * 2), fp2.layer_geoms[0].w1_sc_bytes);
    try std.testing.expect(fp2.tp_plan.moe_is_ep);
    try std.testing.expectEqual(@as(u32, 2), fp2.tp_plan.n_experts_local);
    try std.testing.expect(fp2.experts_resident_bytes < fp1.experts_resident_bytes);
    // Rank > 0 omits head.weight and norm.weight in both loader and footprint estimator.
    try std.testing.expectEqual(fp1.globals_bytes - (64 * 64 * 2 + 64 * 4), fp2.globals_bytes);
}

test "deepseek41 HI2 footprint uses exact total_expert_bytes and proportional shard scaling" {
    const allocator = std.testing.allocator;
    var threaded = std.Io.Threaded.init(allocator, .{ .environ = std.process.Environ.empty });
    defer threaded.deinit();
    const io = threaded.io();

    // Proportional shard scaling for HI2 blobs
    const full_b = scaleHi2ShardedBytes(8_000_000, 128 * 32, 5120, 0, 0);
    const sharded_row_b = scaleHi2ShardedBytes(8_000_000, 128 * 32, 5120, 16 * 32, 0);
    const sharded_col_b = scaleHi2ShardedBytes(8_000_000, 5120, 128 * 64, 0, 16 * 64);
    try std.testing.expect(sharded_row_b < full_b / 4);
    try std.testing.expect(sharded_col_b < full_b / 2);

    // Mixed-rate HI2 SafetensorsDir: 3 compact experts (code_id=1 -> 2 bits/w) + 1 large expert (code_id=23 -> 8 bits/w)
    const tmp_dir = try util_common.createPrivateTmpDir(allocator, "/tmp/hix2_ds41_hi2_geom_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util_common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }

    var mc = model_config.ModelConfig{};
    mc.arch = .deepseek41;
    mc.quant_format = .hi2_v6_1;
    mc.hidden_size = 32;
    mc.intermediate_size = 32;
    mc.num_hidden_layers = 1;
    mc.num_attention_heads = 2;
    mc.head_dim = 32;
    mc.q_lora_rank = 32;
    mc.kv_lora_rank = 32;
    mc.qk_rope_head_dim = 16;
    mc.o_lora_rank = 32;
    mc.o_groups = 1;
    mc.indexer_n_heads = 2;
    mc.indexer_head_dim = 32;
    mc.n_routed_experts = 4;
    mc.num_experts_per_tok = 2;
    mc.shared_expert_intermediate_size = 32;
    mc.hi2_rot_in = 0;

    var fields: std.ArrayList(st_write.Field) = .empty;
    defer fields.deinit(allocator);
    var bufs: std.ArrayList([]u8) = .empty;
    defer {
        for (bufs.items) |b| allocator.free(b);
        bufs.deinit(allocator);
    }
    var shapes: std.ArrayList([]usize) = .empty;
    defer {
        for (shapes.items) |s| allocator.free(s);
        shapes.deinit(allocator);
    }

    const addSlimHi2 = struct {
        fn call(
            alloc: std.mem.Allocator,
            f_list: *std.ArrayList(st_write.Field),
            b_list: *std.ArrayList([]u8),
            s_list: *std.ArrayList([]usize),
            prefix: []const u8,
            rows: usize,
            cols: usize,
            cid: u8,
        ) !void {
            const words_per_tile: usize = if (cid == 23) 128 else 32; // 8bpp vs 2bpp for 32x16 tile
            const n_tiles = (rows / 32) * (cols / 16);
            const total_words = n_tiles * words_per_tile;
            const sh_c = try alloc.dupe(usize, &.{total_words});
            try s_list.append(alloc, sh_c);
            const b_c = try alloc.alloc(u8, total_words * 4);
            @memset(b_c, 0);
            try b_list.append(alloc, b_c);
            const n_c = try std.fmt.allocPrint(alloc, "{s}.hi2v6_codes", .{prefix});
            try b_list.append(alloc, n_c);
            try f_list.append(alloc, .{ .name = n_c, .dtype = "I32", .shape = sh_c, .data = b_c });

            const sh_t = try alloc.dupe(usize, &.{n_tiles});
            try s_list.append(alloc, sh_t);
            const b_t = try alloc.alloc(u8, n_tiles);
            @memset(b_t, cid);
            try b_list.append(alloc, b_t);
            const n_t = try std.fmt.allocPrint(alloc, "{s}.hi2v6_tile_code_id", .{prefix});
            try b_list.append(alloc, n_t);
            try f_list.append(alloc, .{ .name = n_t, .dtype = "U8", .shape = sh_t, .data = b_t });

            const sh_r = try alloc.dupe(usize, &.{rows});
            try s_list.append(alloc, sh_r);
            const b_r = try alloc.alloc(u8, rows * 4);
            @memset(b_r, 0);
            try b_list.append(alloc, b_r);
            const n_r = try std.fmt.allocPrint(alloc, "{s}.hi2v6_row_scale", .{prefix});
            try b_list.append(alloc, n_r);
            try f_list.append(alloc, .{ .name = n_r, .dtype = "F32", .shape = sh_r, .data = b_r });
        }
    }.call;

    const addExpertPart = struct {
        fn add(alloc: std.mem.Allocator, fl: *std.ArrayList(st_write.Field), bl: *std.ArrayList([]u8), sl: *std.ArrayList([]usize), name: []const u8, dt: []const u8, shape: []const usize, nbytes: usize) !void {
            const so = try alloc.dupe(usize, shape);
            try sl.append(alloc, so);
            const bo = try alloc.alloc(u8, nbytes);
            @memset(bo, 0);
            try bl.append(alloc, bo);
            const no = try alloc.dupe(u8, name);
            try bl.append(alloc, no);
            try fl.append(alloc, .{ .name = no, .dtype = dt, .shape = so, .data = bo });
        }
    }.add;

    for (0..4) |e| {
        const cid: u8 = if (e == 0) 23 else 1;
        inline for (.{ "w1", "w3", "w2" }) |part| {
            var nb: [128]u8 = undefined;
            const p = try std.fmt.bufPrint(&nb, "layers.0.ffn.experts.{d}.{s}", .{ e, part });
            try addSlimHi2(allocator, &fields, &bufs, &shapes, p, 32, 32, cid);
        }
    }
    try addExpertPart(allocator, &fields, &bufs, &shapes, "embed.weight", "F16", &.{ 32, 32 }, 32 * 32 * 2);
    try addExpertPart(allocator, &fields, &bufs, &shapes, "norm.weight", "F32", &.{32}, 32 * 4);
    try addExpertPart(allocator, &fields, &bufs, &shapes, "head.weight", "F16", &.{ 32, 32 }, 32 * 32 * 2);

    const st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{tmp_dir});
    defer allocator.free(st_path);
    try st_write.write(allocator, io, st_path, fields.items);

    var sdir = try SafetensorsDir.open(allocator, tmp_dir);
    defer sdir.deinit();
    const plan = try planTpSharding(&mc, 1, 0);
    const geom = try measureLayerExpertGeom(allocator, tmp_dir, .{ .dir = &sdir }, &mc, .hi2_v6, plan, 0);
    try std.testing.expect(geom.total_expert_bytes > 0);
    try std.testing.expect(geom.total_expert_bytes < geom.slot_stride_bytes * 4);
}

test "deepseek41 measureModelFootprintEx includes Engram tensors unless allow_no_engram is set" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp_dir_buf: [256]u8 = undefined;
    const tmp_dir = try std.fmt.bufPrint(&tmp_dir_buf, "/tmp/hix2_ds41_eng_fp_{d}", .{@import("util").common.getPid()});
    std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    try std.Io.Dir.cwd().createDirPath(io, tmp_dir);
    defer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};

    var mc = model_config.ModelConfig{};
    mc.num_hidden_layers = 1;
    mc.hidden_size = 32;
    mc.intermediate_size = 32;
    mc.shared_expert_intermediate_size = 32;
    mc.n_routed_experts = 1;
    mc.vocab_size = 32;
    mc.num_attention_heads = 1;
    mc.num_key_value_heads = 1;
    mc.head_dim = 32;
    mc.q_lora_rank = 32;
    mc.o_lora_rank = 32;
    mc.o_groups = 1;
    mc.indexer_n_heads = 1;
    mc.indexer_head_dim = 32;
    mc.quant_format = .mxfp8;
    mc.engram_layer_mask = 1;

    var fields = std.ArrayList(st_write.Field).empty;
    defer fields.deinit(allocator);
    var bufs = std.ArrayList([]u8).empty;
    defer {
        for (bufs.items) |b| allocator.free(b);
        bufs.deinit(allocator);
    }
    var shapes = std.ArrayList([]usize).empty;
    defer {
        for (shapes.items) |s| allocator.free(s);
        shapes.deinit(allocator);
    }
    const addT = struct {
        fn add(alloc: std.mem.Allocator, fl: *std.ArrayList(st_write.Field), bl: *std.ArrayList([]u8), sl: *std.ArrayList([]usize), name: []const u8, dt: []const u8, shape: []const usize, nbytes: usize) !void {
            const so = try alloc.dupe(usize, shape);
            try sl.append(alloc, so);
            const bo = try alloc.alloc(u8, nbytes);
            @memset(bo, 0);
            try bl.append(alloc, bo);
            const no = try alloc.dupe(u8, name);
            try bl.append(alloc, no);
            try fl.append(alloc, .{ .name = no, .dtype = dt, .shape = so, .data = bo });
        }
    }.add;

    try addT(allocator, &fields, &bufs, &shapes, "embed.weight", "F16", &.{ 32, 32 }, 32 * 32 * 2);
    try addT(allocator, &fields, &bufs, &shapes, "norm.weight", "F32", &.{32}, 32 * 4);
    try addT(allocator, &fields, &bufs, &shapes, "head.weight", "F16", &.{ 32, 32 }, 32 * 32 * 2);
    inline for (.{
        "layers.0.attn.wq_a.weight",
        "layers.0.attn.wq_b.weight",
        "layers.0.attn.wkv.weight",
        "layers.0.attn.wo_a.weight",
        "layers.0.attn.wo_b.weight",
        "layers.0.ffn.shared_experts.w1.weight",
        "layers.0.ffn.shared_experts.w3.weight",
        "layers.0.ffn.shared_experts.w2.weight",
    }) |tname| {
        try addT(allocator, &fields, &bufs, &shapes, tname, "F16", &.{ 32, 32 }, 32 * 32 * 2);
    }
    try addT(allocator, &fields, &bufs, &shapes, "layers.0.engram.wkv.weight", "F8_E4M3", &.{ 32, 32 }, 1024);
    try addT(allocator, &fields, &bufs, &shapes, "layers.0.engram.wkv.scale", "U8", &.{32}, 32);
    try addT(allocator, &fields, &bufs, &shapes, "layers.0.engram.q_weight", "F16", &.{ 32, 32 }, 2048);

    const st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{tmp_dir});
    defer allocator.free(st_path);
    try st_write.write(allocator, io, st_path, fields.items);

    const fp_with = try measureModelFootprintEx(allocator, tmp_dir, mc, 1, 0, false);
    defer fp_with.deinit(allocator);
    const fp_no = try measureModelFootprintEx(allocator, tmp_dir, mc, 1, 0, true);
    defer fp_no.deinit(allocator);
    // Engram bytes = 1024+1024 + 32+1024 + 2048*2+1024 = 8224 bytes.
    try std.testing.expectEqual(@as(usize, 8224), fp_with.dense_bytes - fp_no.dense_bytes);
}

test "deepseek41 extractSlicedMxfp expands 32x32 tiled MXFP8 scales and slices rows/cols" {
    const allocator = std.testing.allocator;
    const rows: u32 = 36;
    const cols: u32 = 64;
    const q = try allocator.alloc(u8, rows * cols);
    defer allocator.free(q);
    for (q, 0..) |*b, i| b.* = @intCast(i & 0xFF);
    // 2 scale tiles along N (rows 0..31 -> tile 0, rows 32..35 -> tile 1), 2 K-groups of 32.
    const sc = [_]u8{
        101, 102, // tile 0
        111, 112, // tile 1
    };

    var full = try extractSlicedMxfp(allocator, q, &sc, rows, cols, false, false, false, true, 32, abi.HIX2_MXFP_SCALE_UE8M0_32, 1, .{});
    defer full.deinit();
    try std.testing.expectEqual(@as(usize, rows * 2), full.sc_bytes.len);
    try std.testing.expectEqual(@as(u8, 101), full.sc_bytes[31 * 2 + 0]);
    try std.testing.expectEqual(@as(u8, 102), full.sc_bytes[31 * 2 + 1]);
    try std.testing.expectEqual(@as(u8, 111), full.sc_bytes[32 * 2 + 0]);
    try std.testing.expectEqual(@as(u8, 112), full.sc_bytes[35 * 2 + 1]);

    var sliced = try extractSlicedMxfp(allocator, q, &sc, rows, cols, false, false, false, true, 32, abi.HIX2_MXFP_SCALE_UE8M0_32, 1, .{
        .row_start = 30,
        .row_count = 4,
        .col_start = 32,
        .col_count = 32,
    });
    defer sliced.deinit();
    try std.testing.expectEqual(@as(u32, 4), sliced.rows);
    try std.testing.expectEqual(@as(u32, 32), sliced.cols);
    try std.testing.expectEqualSlices(u8, &.{ 102, 102, 112, 112 }, sliced.sc_bytes);
}

test "deepseek41 TrellisMX TP=8 sharding keeps 32-element shared alignment (288->320 pad) and EP=8" {
    var mc = model_config.ModelConfig{};
    mc.arch = .deepseek41;
    mc.quant_format = .trellismx;
    mc.hidden_size = 5120;
    mc.num_attention_heads = 64;
    mc.head_dim = 512;
    mc.q_lora_rank = 1536;
    mc.o_lora_rank = 512;
    mc.o_groups = 16;
    mc.intermediate_size = 2304;
    mc.shared_expert_intermediate_size = 2304;
    mc.n_routed_experts = 384;
    mc.vocab_size = 129_280;

    try std.testing.expectEqual(QuantMode.trellismx, try QuantMode.fromModelConfig(&mc));
    const plan = try planTpSharding(&mc, 8, 2);
    try std.testing.expect(plan.moe_is_ep);
    try std.testing.expectEqual(@as(u32, 48), plan.n_experts_local);
    try std.testing.expectEqual(@as(u32, 2304), plan.moe_inter_local);
    try std.testing.expect(plan.shared_active);
    try std.testing.expect(plan.shared_sharded);
    try std.testing.expectEqual(@as(u32, 288), plan.shared_inter_local);
    try std.testing.expectEqual(@as(u32, 0), plan.shared_inter_local % 32);
    try std.testing.expect(plan.head_sharded);

    const plan_odd = try planTpSharding(&mc, 8, 3);
    try std.testing.expect(plan_odd.shared_active);
    try std.testing.expectEqual(@as(u32, 288), plan_odd.shared_inter_local);
    try std.testing.expectEqual(@as(u32, 48), plan_odd.n_experts_local);
}

test "deepseek41 hi2DescCidMaskBit tracks uniform SoA CIDs and fallback sentinel" {
    var d = std.mem.zeroes(abi.Hix2Hi2V6Desc);
    d.flags = abi.HIX2_HI2V6_FLAG_SOA;
    d.uniform_cid = 6;
    try std.testing.expectEqual(@as(u64, 1) << 6, hi2DescCidMaskBit(d));

    d.uniform_cid = 17;
    try std.testing.expectEqual(@as(u64, 1) << 17, hi2DescCidMaskBit(d));

    d.uniform_cid = 33;
    try std.testing.expectEqual(@as(u64, 1) << 33, hi2DescCidMaskBit(d));

    var cb3 = d;
    cb3.flags |= abi.HIX2_HI2V6_FLAG_HAS_CB3;
    try std.testing.expectEqual(@as(u64, 1) << 63, hi2DescCidMaskBit(cb3));

    var blk = d;
    blk.blk_k = 128;
    try std.testing.expectEqual(@as(u64, 1) << 63, hi2DescCidMaskBit(blk));

    var aos = d;
    aos.flags = 0;
    try std.testing.expectEqual(@as(u64, 1) << 63, hi2DescCidMaskBit(aos));

    var oob = d;
    oob.uniform_cid = 63;
    try std.testing.expectEqual(@as(u64, 1) << 63, hi2DescCidMaskBit(oob));
}

test "deepseek41 ModelFootprint.fitq2StageBytes accounts for compact residency placement" {
    const t = std.testing;
    const mib: usize = 1024 * 1024;
    var geoms = [_]expert_pager.Ds41LayerGeom{
        .{ .slot_stride_bytes = mib, .total_expert_bytes = 4 * mib },
        .{ .slot_stride_bytes = mib, .total_expert_bytes = 4 * mib },
    };
    const base_fp: ModelFootprint = .{
        .mc = .{},
        .quant_mode = .fitq2,
        .tp_plan = .{
            .tp_world = 1,
            .tp_rank = 0,
            .n_heads_local = 0,
            .head_start = 0,
            .o_groups_local = 0,
            .o_group_start = 0,
            .shared_active = false,
            .shared_sharded = false,
            .shared_inter_local = 0,
            .shared_inter_start = 0,
            .moe_is_ep = false,
            .n_experts_local = 4,
            .moe_inter_local = 0,
            .moe_inter_start = 0,
        },
        .globals_bytes = 0,
        .dense_bytes = 0,
        .layer_geoms = &geoms,
        .experts_resident_bytes = 8 * mib,
    };
    // Budget 4 MiB fits 2 un-compacted slots/layer (2 * 2 MiB), leaving 2 cold experts/layer.
    const uncompacted_p = try base_fp.fitq2Placement(4);
    try t.expectEqual(@as(u32, 2), uncompacted_p.vram_slots);
    const uncompacted_stage = try base_fp.fitq2StageBytes(4);

    // Compact totals: 2 MiB regular slot + e0 (1 MiB) + e1 (1 MiB) = 4 MiB => 3 resident slots/layer, 1 cold.
    var compact_totals = [_]usize{ mib, mib, 2 * mib, 2 * mib };
    var compact_fp = base_fp;
    compact_fp.fitq2_compact_expert_bytes = &compact_totals;
    const compact_p = try compact_fp.fitq2Placement(4);
    try t.expectEqual(@as(u32, 3), compact_p.vram_slots);
    try t.expectEqual(@as(usize, 2 * mib), compact_p.ram_bytes);
    const compact_stage = try compact_fp.fitq2StageBytes(4);
    if (uncompacted_p.vram_slots == 2 and compact_p.vram_slots == 3 and
        fitq2_experts.prefillBankSlots(2, geoms.len, 0) == fitq2_experts.prefillBankSlots(1, geoms.len, 0))
    {
        // With wide hot loan auto-enabled, both cold=2 and cold=1 share the loan floor.
        try t.expectEqual(uncompacted_stage, compact_stage);
    } else {
        try t.expect(compact_stage < uncompacted_stage);
        try t.expectEqual(uncompacted_stage - 2 * mib, compact_stage);
    }

    // Above the wide-loan floor (2 layers -> 16 slots/bank), compact residency shrinks stage bytes.
    var large_geoms = [_]expert_pager.Ds41LayerGeom{
        .{ .slot_stride_bytes = mib, .total_expert_bytes = 20 * mib },
        .{ .slot_stride_bytes = mib, .total_expert_bytes = 20 * mib },
    };
    var large_fp = base_fp;
    large_fp.tp_plan.n_experts_local = 20;
    large_fp.layer_geoms = &large_geoms;
    large_fp.experts_resident_bytes = 40 * mib;
    const large_u_p = try large_fp.fitq2Placement(4);
    try t.expectEqual(@as(u32, 2), large_u_p.vram_slots);
    const large_u_stage = try large_fp.fitq2StageBytes(4);
    var large_totals: [20]usize = @splat(2 * mib);
    large_totals[0] = mib;
    large_totals[1] = mib;
    large_fp.fitq2_compact_expert_bytes = &large_totals;
    const large_c_p = try large_fp.fitq2Placement(4);
    try t.expectEqual(@as(u32, 3), large_c_p.vram_slots);
    const large_c_stage = try large_fp.fitq2StageBytes(4);
    try t.expect(large_c_stage < large_u_stage);
    try t.expectEqual(large_u_stage - 2 * mib, large_c_stage);
}

test "parseFitq2StatsHeatOrder sorts experts descending by n with deterministic ties" {
    const t = std.testing;
    const json =
        \\{
        \\  "calib_doc_hashes": ["abc"],
        \\  "stats": {
        \\    "embed_tokens": {"shape": [10, 10]},
        \\    "layers.0.ffn.experts.0.gate_up": {"n": 100, "err": 0.1},
        \\    "layers.0.ffn.experts.0.down": {"n": 9999},
        \\    "layers.0.ffn.experts.1.gate_up": {"n": 500},
        \\    "layers.0.ffn.experts.2.gate_up": {"n": 500},
        \\    "layers.0.ffn.experts.3.gate_up": {"n": 50},
        \\    "layers.1.ffn.experts.0.gate_up": {"n": 10},
        \\    "layers.1.ffn.experts.1.gate_up": {"n": 20},
        \\    "layers.1.ffn.experts.2.gate_up": {"n": 30},
        \\    "layers.1.ffn.experts.3.gate_up": {"n": 40}
        \\  }
        \\}
    ;
    const parsed = (try parseFitq2StatsHeatOrder(t.allocator, json, 2, 4)).?;
    defer parsed.deinit();
    try t.expectEqualSlices(u32, &.{ 1, 2, 0, 3 }, parsed.layers()[0]);
    try t.expectEqualSlices(u32, &.{ 3, 2, 1, 0 }, parsed.layers()[1]);
    // Incomplete stats return null instead of failing model load.
    try t.expect((try parseFitq2StatsHeatOrder(t.allocator, json, 2, 5)) == null);
}

test "FITQ2 paired bank credit requires fixed or explicitly packed equal TP4 shards" {
    const t = std.testing;
    var mc = ds41_cfg.defaultModelConfig();
    mc.quant_format = .fitq;
    mc.quant_version = 2;
    mc.o_groups = 8;
    mc.n_routed_experts = 384;
    mc.intermediate_size = 2304;
    mc.shared_expert_intermediate_size = 2304;
    for (0..8) |ri| {
        const rank: u32 = @intCast(ri);
        const eight = try planWithExpertPairs(&mc, 8, rank, .padded, true);
        try t.expect(!eight.fitq2PairBankEligible(true));
        if (rank >= 4) continue;
        const equal = try planWithExpertPairs(&mc, 4, rank, .padded, true);
        const asymmetric = try planWithAsymmetricPairs(&mc, 4, rank, .padded);
        const full = try planWithTopology(&mc, 4, rank, .padded, false, true);
        try t.expectEqual(@as(u32, 2), asymmetric.moe_ep_world);
        try t.expectEqual(@as(u32, 2), equal.moe_ep_world);
        try t.expect(full.fitq2PairBankEligible(false));
        try t.expect(full.fitq2PairBankEligible(true));
        var unfixed4 = full;
        unfixed4.fitq2_fixed_slice = false;
        try t.expect(!unfixed4.fitq2PairBankEligible(true));
        try t.expect(asymmetric.fitq2PairBankEligible(false));
        try t.expect(asymmetric.fitq2PairBankEligible(true));
        try t.expect(!equal.fitq2PairBankEligible(false));
        try t.expect(equal.fitq2PairBankEligible(true));
        for (0..192) |expert| {
            try t.expectEqualDeep(MoeExpertSlice{ .start = 1152 * (rank % 2), .count = 1152 }, planMoeExpertSlice(equal, @intCast(expert)));
        }
        var wrong = equal;
        wrong.moe_inter_start += 128;
        try t.expect(!wrong.fitq2PairBankEligible(true));
        wrong = equal;
        wrong.moe_inter_min -= 128;
        try t.expect(!wrong.fitq2PairBankEligible(true));
        var wrong4 = full;
        wrong4.moe_inter_local -= 128;
        try t.expect(!wrong4.fitq2PairBankEligible(true));
        wrong4 = full;
        wrong4.n_experts_local = 192;
        try t.expect(!wrong4.fitq2PairBankEligible(true));
    }
}

test "FITQ2 paired expert halves cover all channels and leave TP8 untouched" {
    const t = std.testing;
    var mc = ds41_cfg.defaultModelConfig();
    mc.quant_format = .fitq;
    mc.quant_version = 2;
    mc.o_groups = 8;
    mc.n_routed_experts = 384;
    mc.intermediate_size = 2304;
    mc.shared_expert_intermediate_size = 2304;
    for (0..8) |ri| {
        const r: u32 = @intCast(ri);
        const orig = try planWithExpertPairs(&mc, 8, r, .padded, false);
        try t.expectEqualDeep(orig, try planWithExpertPairs(&mc, 8, r, .padded, true));
        try t.expectEqualDeep(orig, try planWithTopology(&mc, 8, r, .padded, false, true));
        try t.expectEqualDeep(orig, try planWithAsymmetricPairs(&mc, 8, r, .padded));
        if (ri >= 4) continue;
        const unequal = try planWithAsymmetricPairs(&mc, 4, r, .padded);
        const part = fitq2PairSlice(r);
        try t.expectEqual(@as(u32, if (r == 1 or r == 2) 1024 else 1280), part.count);
        try t.expectEqualDeep(part, planMoeExpertSlice(unequal, 0));
        try t.expectEqualDeep(part, planMoeExpertSlice(unequal, 191));
        try t.expectEqual(r / 2, unequal.moe_ep_rank);
        if (r % 2 == 0) {
            const right = fitq2PairSlice(r + 1);
            try t.expectEqual(@as(u32, 0), part.start);
            try t.expectEqual(part.count, right.start);
            try t.expectEqual(@as(u32, 2304), right.start + right.count);
        }
        const all = try planWithTopology(&mc, 4, r, .padded, false, true);
        try t.expect(!all.moe_is_ep and all.moe_ep_world == 1 and all.moe_tp_world == 4);
        try t.expectEqual(@as(u32, 384), all.n_experts_local);
        const expected = fitq2FixedSlice(r);
        const n: u32 = if (r == 0 or r == 3) 640 else 512;
        try t.expectEqual(n, all.moe_inter_local);
        try t.expectEqual(expected.start, all.moe_inter_start);
        try t.expectEqualDeep(expected, planMoeExpertSlice(all, 383));
        if (ri != 0) {
            const prev = fitq2FixedSlice(r - 1);
            try t.expectEqual(prev.start + prev.count, expected.start);
        } else try t.expectEqual(@as(u32, 0), expected.start);
        if (ri == 3) try t.expectEqual(@as(u32, 2304), expected.start + n);
        const plan = try planWithExpertPairs(&mc, 4, r, .padded, true);
        try t.expectEqual(@as(u32, 192), plan.n_experts_local);
        try t.expectEqual(@as(u32, 2), plan.moe_tp_world);
        try t.expectEqual(@as(u32, 2), plan.moe_ep_world);
        try t.expectEqual(r / 2, plan.moe_ep_rank);
        try t.expectEqual(r % 2, plan.moe_tp_rank);
        try t.expectEqual(@as(u32, 1152), plan.moe_inter_local);
        try t.expectEqual((r % 2) * 1152, plan.moe_inter_start);
        try t.expectEqual(@as(u32, 0), (plan.moe_inter_start | plan.moe_inter_local) % 128);
        const ep4 = try planWithExpertPairs(&mc, 4, r, .padded, false);
        try t.expectEqual(ep4.shared_inter_local, plan.shared_inter_local);
        try t.expectEqual(ep4.shared_inter_start, plan.shared_inter_start);
        // Default FITQ2 TP4 uses paired 2x2 TPxEP (#677) rather than EP4.
        try t.expectEqual(@as(u32, 192), ep4.n_experts_local);
    }
}
test "FITQ2 split checkpoint pairs and all trunk expert plan shapes" {
    const t = std.testing;
    const dir = util.env.getSlice("HIX2_DS41_FITQ2_DIR") orelse return error.SkipZigTest;
    const a = t.allocator;
    var opened = try fitq_loader_common.openFitq2ContainerAndConfig(a, t.io, dir, .deepseek41, false);
    defer opened.c.close();
    const src: fitq_loader_common.Fitq2Source = .{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };
    var parts: usize = 0;
    var plans: usize = 0;
    for (0..4) |ri| {
        const tp = try planWithExpertPairs(&opened.mc, 4, @intCast(ri), .padded, true);
        for (0..40) |li| {
            var layer = try fitq2_experts.LayerPlan.resolve(a, src, &opened.mc, tp, @intCast(li));
            defer layer.deinit();
            try t.expectEqual(@as(usize, 192), layer.experts.len);
            for (layer.experts) |*x| {
                try t.expectEqual(@as(u32, 2304), x.gate_up.r_out);
                try t.expectEqual(@as(u32, 1152), x.down.k_out);
                try t.expectEqual(tp.moe_inter_start, x.down.k_lo);
                const ranges = x.gate_up.rowRanges();
                try t.expectEqual(@as(usize, 2), ranges.len);
                for (ranges, 0..) |r, j| {
                    try t.expectEqual(@as(u32, 1152), r.row_count);
                    try t.expectEqual(@as(usize, tp.moe_inter_start) + 2304 * j, @as(usize, r.row_start));
                }
                plans += 1;
            }
            if (li == 0 or li == 19 or li == 39) {
                for ([_]usize{ 0, 191 }) |ei| {
                    try fitq2_experts.checkPairedParts(a, &layer, ei, tp.moe_inter_start);
                    parts += 1;
                }
            }
        }
    }
    try t.expectEqual(@as(usize, 30720), plans);
    try t.expectEqual(@as(usize, 24), parts);
    std.debug.print("[fitq2-pairs] {d} half plans and {d} physical slices passed\\n", .{ plans, parts });
}

test "FITQ2 split checkpoint four-way slices and all trunk expert plan shapes" {
    const t = std.testing;
    const dir = util.env.getSlice("HIX2_DS41_FITQ2_DIR") orelse return error.SkipZigTest;
    const a = t.allocator;
    var opened = try fitq_loader_common.openFitq2ContainerAndConfig(a, t.io, dir, .deepseek41, false);
    defer opened.c.close();
    const src: fitq_loader_common.Fitq2Source = .{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };
    var parts: usize = 0;
    var plans: usize = 0;
    for (0..4) |ri| {
        const tp = try planWithTopology(&opened.mc, 4, @intCast(ri), .padded, false, true);
        for (0..40) |li| {
            var layer = try fitq2_experts.LayerPlan.resolve(a, src, &opened.mc, tp, @intCast(li));
            defer layer.deinit();
            try t.expectEqual(@as(usize, 384), layer.experts.len);
            for (layer.experts) |*x| {
                try t.expectEqual(tp.moe_inter_local * 2, x.gate_up.r_out);
                try t.expectEqual(tp.moe_inter_local, x.down.k_out);
                try t.expectEqual(tp.moe_inter_start, x.down.k_lo);
                const ranges = x.gate_up.rowRanges();
                try t.expectEqual(@as(usize, 2), ranges.len);
                for (ranges, 0..) |r, j| {
                    try t.expectEqual(tp.moe_inter_local, r.row_count);
                    try t.expectEqual(@as(usize, tp.moe_inter_start) + 2304 * j, @as(usize, r.row_start));
                }
                plans += 1;
            }
            if (li == 0 or li == 19 or li == 39) {
                for ([_]usize{ 0, 383 }) |ei| {
                    try fitq2_experts.checkPairedParts(a, &layer, ei, tp.moe_inter_start);
                    parts += 1;
                }
            }
        }
    }
    try t.expectEqual(@as(usize, 61440), plans);
    try t.expectEqual(@as(usize, 24), parts);
    std.debug.print("[fitq2-four] {d} four-way plans and {d} physical slices passed\\n", .{ plans, parts });
}

test "FITQ2 split checkpoint asymmetric pairs and all trunk expert plan shapes" {
    const t = std.testing;
    const dir = util.env.getSlice("HIX2_DS41_FITQ2_DIR") orelse return error.SkipZigTest;
    const a = t.allocator;
    var opened = try fitq_loader_common.openFitq2ContainerAndConfig(a, t.io, dir, .deepseek41, false);
    defer opened.c.close();
    const src: fitq_loader_common.Fitq2Source = .{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };
    var parts: usize = 0;
    var plans: usize = 0;
    for (0..4) |ri| {
        const tp = try planWithAsymmetricPairs(&opened.mc, 4, @intCast(ri), .padded);
        for (0..40) |li| {
            var layer = try fitq2_experts.LayerPlan.resolve(a, src, &opened.mc, tp, @intCast(li));
            defer layer.deinit();
            try t.expectEqual(@as(usize, 192), layer.experts.len);
            for (layer.experts) |*x| {
                try t.expectEqual(2 * tp.moe_inter_local, x.gate_up.r_out);
                try t.expectEqual(tp.moe_inter_local, x.down.k_out);
                try t.expectEqual(tp.moe_inter_start, x.down.k_lo);
                const ranges = x.gate_up.rowRanges();
                try t.expectEqual(@as(usize, 2), ranges.len);
                for (ranges, 0..) |r, j| {
                    try t.expectEqual(tp.moe_inter_local, r.row_count);
                    try t.expectEqual(@as(usize, tp.moe_inter_start) + 2304 * j, @as(usize, r.row_start));
                }
                plans += 1;
            }
            if (li == 0 or li == 19 or li == 39) {
                for ([_]usize{ 0, 191 }) |ei| {
                    try fitq2_experts.checkPairedParts(a, &layer, ei, tp.moe_inter_start);
                    parts += 1;
                }
            }
        }
    }
    try t.expectEqual(@as(usize, 30720), plans);
    try t.expectEqual(@as(usize, 24), parts);
    std.debug.print("[fitq2-asymmetric] {d} asymmetric plans and {d} physical slices passed\\n", .{ plans, parts });
}

test "resolveFitq2OrderSource enforces env > expert_profile > fitq_stats > none precedence" {
    const t = std.testing;
    try t.expectEqual(Fitq2OrderSource.env_order, resolveFitq2OrderSource(true, true, true));
    try t.expectEqual(Fitq2OrderSource.env_order, resolveFitq2OrderSource(true, false, false));
    try t.expectEqual(Fitq2OrderSource.expert_profile, resolveFitq2OrderSource(false, true, true));
    try t.expectEqual(Fitq2OrderSource.expert_profile, resolveFitq2OrderSource(false, true, false));
    try t.expectEqual(Fitq2OrderSource.fitq_stats, resolveFitq2OrderSource(false, false, true));
    try t.expectEqual(Fitq2OrderSource.none, resolveFitq2OrderSource(false, false, false));

    const counts = [_]u64{ 5, 40, 10, 40, 100, 1, 50, 2 };
    const ho = try buildHeatOrderFromCounts(t.allocator, &counts, 2, 4, "expert-profile");
    defer ho.deinit();
    try t.expectEqualStrings("expert-profile", ho.source_tag);
    try t.expectEqualSlices(u64, &counts, ho.owned_counts);
    // Layer 0 ties at 40 break by lowest expert id (1 before 3).
    try t.expectEqualSlices(u32, &.{ 1, 3, 2, 0 }, ho.layers()[0]);
    try t.expectEqualSlices(u32, &.{ 0, 2, 3, 1 }, ho.layers()[1]);
}
