//! Weight uploader and TP=1/2/4 sharder for Mistral-5-Nano `.hix2pack` checkpoints,
//! supporting both HI2 v6.2 + QAD (`hi2v6blob`) and Native zero-requant MXFP4 (`U8` q4 + `U8` UE8M0 scale).

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const model_config = @import("../../loader/model_config.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const vocab_head = @import("../../loader/vocab_head.zig");
const fitq2 = @import("../../loader/fitq2.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const cfgm = @import("config.zig");
const types = @import("types.zig");
const tp_policy = @import("../../sched/tp_policy.zig");
const pp_plan = @import("../../sched/pp_plan.zig");

pub const STAGE_ENTRY_SPEC = pp_plan.StageEntrySpec{
    .embed_prefixes = &.{ "tok_embeddings.", "vis." },
    .head_prefixes = &.{ "wide_readout.", "final_norm.", "output.", "mtp." },
    .layer_prefixes = &.{"blk."},
};

/// Slice `full_blocks` for pipeline stage `stage` using shared `pp_plan.sliceStageLayers`
/// and renumber local `gdp_idx`, `dsa_idx`, `moe_idx` starting from 0.
pub fn sliceStageBlocks(
    allocator: std.mem.Allocator,
    full_blocks: []const cfgm.LayerBlock,
    stage: pp_plan.StageSlice,
) ![]cfgm.LayerBlock {
    const sub = pp_plan.sliceStageLayers(cfgm.LayerBlock, full_blocks, stage);
    const out = try allocator.dupe(cfgm.LayerBlock, sub);
    var ng: u32 = 0;
    var nd: u32 = 0;
    var nm: u32 = 0;
    for (out) |*bm| {
        if (bm.attn_kind == .gdp) {
            bm.gdp_idx = ng;
            ng += 1;
        }
        if (bm.attn_kind == .dsa) {
            bm.dsa_idx = nd;
            nd += 1;
        }
        if (bm.ffn_kind == .shortcut_moe) {
            bm.moe_idx = nm;
            nm += 1;
        }
    }
    return out;
}

pub const Mistral5ShardPlan = struct {
    tp_world: u32,
    tp_rank: u32,
    vocab: tp_policy.TpShardPlan,
    gdp_v_heads: tp_policy.TpShardPlan,
    dsa_q_heads: tp_policy.TpShardPlan,
    moe_inter: tp_policy.TpShardPlan,
    dense_inter: tp_policy.TpShardPlan,
    shared_inter: tp_policy.TpShardPlan,

    pub fn init(mc: *const model_config.ModelConfig, tp_world: u32, tp_rank: u32) !Mistral5ShardPlan {
        try tp_policy.validateTpWorld(tp_world);
        if (tp_rank >= tp_world) return error.InvalidTpRank;
        return .{
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .vocab = try tp_policy.computeExactShard(mc.vocab_size, tp_world, tp_rank, 1),
            .gdp_v_heads = try tp_policy.computeHeadShard(mc.gdp_n_v_heads, tp_world, tp_rank),
            .dsa_q_heads = try tp_policy.computeHeadShard(mc.num_attention_heads, tp_world, tp_rank),
            .moe_inter = try tp_policy.computeExactShard(mc.intermediate_size, tp_world, tp_rank, 1),
            .dense_inter = try tp_policy.computeExactShard(mc.d_rel, tp_world, tp_rank, 1),
            .shared_inter = try tp_policy.computeExactShard(mc.shared_expert_intermediate_size, tp_world, tp_rank, 1),
        };
    }
};

const Arena = arena_mod.VramArena;
const Pack = hix2pack.Hix2PackStream;

fn uploadSlice(device: hal.DeviceHAL, arena: *Arena, data: []const u8, alignment: usize) !u64 {
    const sl = try arena.allocUpload(device, data, alignment);
    return sl.va;
}

fn loadEntryAllocReq(allocator: std.mem.Allocator, pack: *Pack, name: []const u8) ![]align(64) u8 {
    return (try pack.readEntryOptAlloc(allocator, name)) orelse {
        std.log.err("mistral5/weights: missing pack entry '{s}'", .{name});
        return error.MissingPackEntry;
    };
}

fn loadFullRaw(allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *Arena, pack: *Pack, name: []const u8) !u64 {
    const bytes = try loadEntryAllocReq(allocator, pack, name);
    defer allocator.free(bytes);
    return try uploadSlice(device, arena, bytes, 64);
}

fn loadRowSliceRaw(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    pack: *Pack,
    name: []const u8,
    elem_bytes: usize,
    row_start: usize,
    row_count: usize,
    row_cols: usize,
) !u64 {
    const bytes = try loadEntryAllocReq(allocator, pack, name);
    defer allocator.free(bytes);
    const row_bytes = row_cols * elem_bytes;
    const off = row_start * row_bytes;
    const len = row_count * row_bytes;
    if (off + len > bytes.len) return error.ShapeMismatch;
    return try uploadSlice(device, arena, bytes[off..][0..len], 64);
}

fn loadF16MatRowSharded(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    pack: *Pack,
    name: []const u8,
    rows_total: usize,
    cols: usize,
    tp_world: u32,
    tp_rank: u32,
) !types.F16Mat {
    if ((rows_total % tp_world) != 0) return error.UnsupportedTpSharding;
    const r_loc = rows_total / tp_world;
    const r0 = tp_rank * r_loc;
    const va = try loadRowSliceRaw(allocator, device, arena, pack, name, 2, r0, r_loc, cols);
    return .{ .va = va, .rows = @intCast(r_loc), .cols = @intCast(cols) };
}

fn loadF16MatKSharded(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    pack: *Pack,
    name: []const u8,
    rows: usize,
    cols_total: usize,
    tp_world: u32,
    tp_rank: u32,
) !types.F16Mat {
    if (tp_world == 1) {
        const va = try loadFullRaw(allocator, device, arena, pack, name);
        return .{ .va = va, .rows = @intCast(rows), .cols = @intCast(cols_total) };
    }
    if ((cols_total % tp_world) != 0) return error.UnsupportedTpSharding;
    const bytes = try loadEntryAllocReq(allocator, pack, name);
    defer allocator.free(bytes);
    if (bytes.len != rows * cols_total * 2) return error.ShapeMismatch;

    const k_loc = cols_total / tp_world;
    const k0 = tp_rank * k_loc;
    const out = try allocator.alloc(u8, rows * k_loc * 2);
    defer allocator.free(out);
    for (0..rows) |r| {
        const src_row = bytes[r * cols_total * 2 ..];
        const dst_row = out[r * k_loc * 2 ..][0 .. k_loc * 2];
        @memcpy(dst_row, src_row[k0 * 2 ..][0 .. k_loc * 2]);
    }
    const va = try uploadSlice(device, arena, out, 64);
    return .{ .va = va, .rows = @intCast(rows), .cols = @intCast(k_loc) };
}

pub fn hi2V6AllDescsSoa(descs: []const abi.Hix2Hi2V6Desc) bool {
    if (descs.len == 0) return false;
    for (descs) |d| {
        if ((d.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0) return false;
    }
    return true;
}

pub fn hi2V6UniformSoaNoCb3Cid(descs: []const abi.Hix2Hi2V6Desc) ?i32 {
    if (descs.len == 0) return null;
    const cid = descs[0].uniform_cid;
    if (cid < 0) return null;
    for (descs) |d| {
        if ((d.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0) return null;
        if ((d.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0) return null;
        if (d.uniform_cid != cid) return null;
    }
    return cid;
}

pub fn hi2V6AllDescsCid18SoaNoCb3(descs: []const abi.Hix2Hi2V6Desc) bool {
    return hi2V6UniformSoaNoCb3Cid(descs) == @as(?i32, 18);
}

fn uploadHi2V6Blob(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    blob: []const u8,
) !types.Hi2V6Mat {
    const hdr = try hi2_v6.parseBlobHeader(blob);
    const blob_va = try uploadSlice(device, arena, blob, 64);
    const descs = try allocator.alloc(abi.Hix2Hi2V6Desc, hdr.num_slices);
    defer allocator.free(descs);
    try hi2_blob.fillV6DescsFromBlob(blob, blob_va, descs);
    const desc_va = try uploadSlice(device, arena, std.mem.sliceAsBytes(descs), 64);
    const uni_cid = hi2V6UniformSoaNoCb3Cid(descs);
    return .{
        .desc_va = desc_va,
        .desc0 = descs[0],
        .rows = hdr.r_slice,
        .cols = hdr.k_pad,
        .all_soa = hi2V6AllDescsSoa(descs),
        .all_cid18_soa_no_cb3 = uni_cid == @as(?i32, 18),
        .uniform_soa_cid_no_cb3 = uni_cid,
    };
}

fn uploadVocabHead(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    pack: *Pack,
    vocab_start: u32,
    vocab_local: u32,
) !types.VocabHeadWeight {
    const full_blob = try loadEntryAllocReq(allocator, pack, "output.vocab_v6blob");
    defer allocator.free(full_blob);

    var shard = try vocab_head.sliceVocabHeadBlobRowRange(
        allocator,
        full_blob,
        vocab_start,
        vocab_local,
    );
    defer shard.deinit();

    const parsed = try vocab_head.parseVocabHeadHeader(shard.blob);
    const hdr = parsed.header;
    if (hdr.rot_out > 1) return error.UnsupportedHi2Rotation;
    const n_classes: usize = parsed.classes.len;

    const descs_host = try allocator.alloc(abi.Hix2VocabHeadClassDesc, n_classes);
    defer allocator.free(descs_host);

    for (parsed.classes, 0..) |ch, ci| {
        const codes_va = try uploadSlice(device, arena, std.mem.sliceAsBytes(parsed.classCodes(ci)), 128);
        const scales_va = try uploadSlice(device, arena, std.mem.sliceAsBytes(parsed.classScales(ci)), 128);
        var blk_va: u64 = 0;
        if (parsed.classBlkScales(ci)) |bs| {
            blk_va = try uploadSlice(device, arena, std.mem.sliceAsBytes(bs), 128);
        }
        descs_host[ci] = .{
            .codes_va = codes_va,
            .scales_va = scales_va,
            .blk_scale_va = blk_va,
            .stage_off = ch.stage_off,
            .n_rows_valid = ch.n_rows_valid,
            .n_rows_padded = ch.n_rows_padded,
            .n_words = ch.n_words,
            .code_id = ch.code_id,
            .blk_k = ch.blk_k,
            .row_off = vocab_start,
            ._pad = 0,
        };
    }

    const classes_desc = try arena.allocUpload(device, std.mem.sliceAsBytes(descs_host), 128);
    const row_map = try arena.allocUpload(device, std.mem.sliceAsBytes(parsed.row_ids), 128);
    const vrow_to_stage = try arena.allocUpload(device, std.mem.sliceAsBytes(shard.vrow_to_stage), 128);

    const H: usize = hdr.k_cols;
    const pass_m: usize = vocab_head.PASS_MAX_M;
    const stage_m: usize = vocab_head.STAGE_MAX_M;
    const x_hi = try arena.alloc(pass_m * H, 128);
    const x_lo = try arena.alloc(pass_m * H, 128);
    const x_scale = try arena.alloc(pass_m * (H / vocab_head.K_BLOCK) * @sizeOf(f32), 128);
    const stage = try arena.alloc(@as(usize, hdr.total_padded) * stage_m * @sizeOf(f32), 128);

    return .{
        .n_classes = @intCast(n_classes),
        .total_padded = hdr.total_padded,
        .vocab_local = vocab_local,
        .k_cols = hdr.k_cols,
        .rot_in = hdr.rot_in,
        .col_seed = hdr.col_seed,
        .col_off = 0,
        .classes_desc = classes_desc,
        .row_map = row_map,
        .vrow_to_stage = vrow_to_stage,
        .x_hi = x_hi,
        .x_lo = x_lo,
        .x_scale = x_scale,
        .stage = stage,
    };
}

fn loadLinearRowSharded(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    pack: *Pack,
    base_name: []const u8,
    quant_mode: types.QuantMode,
    rows_total: usize,
    cols: usize,
    tp_world: u32,
    tp_rank: u32,
) !types.Mat {
    var nb: [256]u8 = undefined;
    if (quant_mode == .mxfp4) {
        const ename = try std.fmt.bufPrint(&nb, "{s}.f16", .{base_name});
        return .{ .f16 = try loadF16MatRowSharded(allocator, device, arena, pack, ename, rows_total, cols, tp_world, tp_rank) };
    }
    const ename = try std.fmt.bufPrint(&nb, "{s}.hi2v6blob", .{base_name});
    const full_blob = try loadEntryAllocReq(allocator, pack, ename);
    defer allocator.free(full_blob);
    if (tp_world == 1) {
        return .{ .hi2v6 = try uploadHi2V6Blob(allocator, device, arena, full_blob) };
    }
    if ((rows_total % tp_world) != 0) return error.UnsupportedTpSharding;
    const r_loc: u32 = @intCast(rows_total / tp_world);
    const r0: u32 = tp_rank * r_loc;
    const sh_blob = try hi2_v6.sliceHi2V6BlobRowSharded(allocator, full_blob, r0, r_loc);
    defer allocator.free(sh_blob);
    return .{ .hi2v6 = try uploadHi2V6Blob(allocator, device, arena, sh_blob) };
}

fn loadLinearKSharded(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    pack: *Pack,
    base_name: []const u8,
    quant_mode: types.QuantMode,
    rows: usize,
    cols_total: usize,
    tp_world: u32,
    tp_rank: u32,
) !types.Mat {
    var nb: [256]u8 = undefined;
    if (quant_mode == .mxfp4) {
        const ename = try std.fmt.bufPrint(&nb, "{s}.f16", .{base_name});
        return .{ .f16 = try loadF16MatKSharded(allocator, device, arena, pack, ename, rows, cols_total, tp_world, tp_rank) };
    }
    const ename = try std.fmt.bufPrint(&nb, "{s}.hi2v6blob", .{base_name});
    const full_blob = try loadEntryAllocReq(allocator, pack, ename);
    defer allocator.free(full_blob);
    if (tp_world == 1) {
        return .{ .hi2v6 = try uploadHi2V6Blob(allocator, device, arena, full_blob) };
    }
    if ((cols_total % tp_world) != 0) return error.UnsupportedTpSharding;
    const k_loc: u32 = @intCast(cols_total / tp_world);
    const k0: u32 = tp_rank * k_loc;
    const sh_blob = try hi2_v6.sliceHi2V6BlobKShard(allocator, full_blob, k0, k_loc);
    defer allocator.free(sh_blob);
    return .{ .hi2v6 = try uploadHi2V6Blob(allocator, device, arena, sh_blob) };
}

fn loadExperts(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    pack: *Pack,
    prefix: []const u8,
    quant_mode: types.QuantMode,
    n_exp: usize,
    e_hid: usize,
    latent_dim: usize,
    tp_world: u32,
    tp_rank: u32,
    pager_opt: ?*expert_pager.MoeExpertPager,
    moe_layer_idx: usize,
) !types.ExpertBank {
    if ((e_hid % tp_world) != 0) return error.UnsupportedTpSharding;
    const e_hid_loc: usize = e_hid / tp_world;
    const e_hid_off: usize = tp_rank * e_hid_loc;
    var nb: [256]u8 = undefined;

    switch (quant_mode) {
        .fitq2 => return error.UnsupportedQuantMethod,
        .hi2_v6 => {
            const w1_name = try std.fmt.bufPrint(&nb, "{s}.experts.w1.hi2v6blob", .{prefix});
            const w1_full = try loadEntryAllocReq(allocator, pack, w1_name);
            defer allocator.free(w1_full);
            var w1_sh_owned: ?[]align(64) u8 = null;
            defer if (w1_sh_owned) |s| allocator.free(s);
            const w1_blob: []const u8 = if (tp_world == 1) w1_full else blk_w1: {
                const sh = try hi2_v6.sliceHi2V6BlobRowSharded(allocator, w1_full, @intCast(e_hid_off), @intCast(e_hid_loc));
                w1_sh_owned = sh;
                break :blk_w1 sh;
            };

            const w2_name = try std.fmt.bufPrint(&nb, "{s}.experts.w2.hi2v6blob", .{prefix});
            const w2_full = try loadEntryAllocReq(allocator, pack, w2_name);
            defer allocator.free(w2_full);
            var w2_sh_owned: ?[]align(64) u8 = null;
            defer if (w2_sh_owned) |s| allocator.free(s);
            const w2_blob: []const u8 = if (tp_world == 1) w2_full else blk_w2: {
                const sh = try hi2_v6.sliceHi2V6BlobKShard(allocator, w2_full, @intCast(e_hid_off), @intCast(e_hid_loc));
                w2_sh_owned = sh;
                break :blk_w2 sh;
            };

            if (pager_opt) |ep| {
                const h1 = try hi2_v6.parseBlobHeader(w1_blob);
                const h2 = try hi2_v6.parseBlobHeader(w2_blob);
                const d1_arr = try allocator.alloc(abi.Hix2Hi2V6Desc, h1.num_slices);
                defer allocator.free(d1_arr);
                try hi2_blob.fillV6DescsFromBlob(w1_blob, 0, d1_arr);
                const d2_arr = try allocator.alloc(abi.Hix2Hi2V6Desc, h2.num_slices);
                defer allocator.free(d2_arr);
                try hi2_blob.fillV6DescsFromBlob(w2_blob, 0, d2_arr);

                const w1_descs_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(d1_arr), 64);
                const w2_descs_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(d2_arr), 64);
                ep.attachLayerDescTables(moe_layer_idx, arena.buf, w1_descs_sl.offset, arena.buf, w2_descs_sl.offset);
                try ep.stageLayer(moe_layer_idx, w1_blob, w2_blob);

                const w1_ucid = hi2V6UniformSoaNoCb3Cid(d1_arr);
                const w2_ucid = hi2V6UniformSoaNoCb3Cid(d2_arr);
                return .{ .hi2v6 = .{
                    .w1_descs_va = w1_descs_sl.va,
                    .w2_descs_va = w2_descs_sl.va,
                    .w1_desc0 = d1_arr[0],
                    .w2_desc0 = d2_arr[0],
                    .n_experts = @intCast(n_exp),
                    .w1_rows_local = @intCast(e_hid_loc),
                    .w1_cols = @intCast(latent_dim),
                    .w2_rows = @intCast(latent_dim),
                    .w2_cols_local = @intCast(e_hid_loc),
                    .w2_col_off = @intCast(e_hid_off),
                    .w1_all_soa = hi2V6AllDescsSoa(d1_arr),
                    .w2_all_soa = hi2V6AllDescsSoa(d2_arr),
                    .w1_all_cid18_soa_no_cb3 = w1_ucid == @as(?i32, 18),
                    .w2_all_cid18_soa_no_cb3 = w2_ucid == @as(?i32, 18),
                    .w1_uniform_soa_cid = w1_ucid,
                    .w2_uniform_soa_cid = w2_ucid,
                } };
            }

            const w1_up = try uploadHi2V6Blob(allocator, device, arena, w1_blob);
            const w2_up = try uploadHi2V6Blob(allocator, device, arena, w2_blob);
            return .{ .hi2v6 = .{
                .w1_descs_va = w1_up.desc_va,
                .w2_descs_va = w2_up.desc_va,
                .w1_desc0 = w1_up.desc0,
                .w2_desc0 = w2_up.desc0,
                .n_experts = @intCast(n_exp),
                .w1_rows_local = @intCast(e_hid_loc),
                .w1_cols = @intCast(latent_dim),
                .w2_rows = @intCast(latent_dim),
                .w2_cols_local = @intCast(e_hid_loc),
                .w2_col_off = @intCast(e_hid_off),
                .w1_all_soa = w1_up.all_soa,
                .w2_all_soa = w2_up.all_soa,
                .w1_all_cid18_soa_no_cb3 = w1_up.all_cid18_soa_no_cb3,
                .w2_all_cid18_soa_no_cb3 = w2_up.all_cid18_soa_no_cb3,
                .w1_uniform_soa_cid = w1_up.uniform_soa_cid_no_cb3,
                .w2_uniform_soa_cid = w2_up.uniform_soa_cid_no_cb3,
            } };
        },
        .mxfp4 => {
            if ((e_hid_loc % 32) != 0) return error.UnsupportedTpSharding;
            // w1: [E, E_hid, L/2] row-sharded -> [E, E_hid_loc, L/2]
            const w1_q_row_bytes = latent_dim / 2;
            const w1_s_row_bytes = latent_dim / 32;
            const w1_q_full = try loadEntryAllocReq(allocator, pack, try std.fmt.bufPrint(&nb, "{s}.experts.w1.q4", .{prefix}));
            defer allocator.free(w1_q_full);
            const w1_s_full = try loadEntryAllocReq(allocator, pack, try std.fmt.bufPrint(&nb, "{s}.experts.w1.scale", .{prefix}));
            defer allocator.free(w1_s_full);

            const w1_q_va = if (tp_world == 1)
                try uploadSlice(device, arena, w1_q_full, 64)
            else blk_q1: {
                const loc_per_e = e_hid_loc * w1_q_row_bytes;
                const full_per_e = e_hid * w1_q_row_bytes;
                const buf = try allocator.alloc(u8, n_exp * loc_per_e);
                defer allocator.free(buf);
                for (0..n_exp) |e| {
                    @memcpy(buf[e * loc_per_e ..][0..loc_per_e], w1_q_full[e * full_per_e + e_hid_off * w1_q_row_bytes ..][0..loc_per_e]);
                }
                break :blk_q1 try uploadSlice(device, arena, buf, 64);
            };
            const w1_s_va = if (tp_world == 1)
                try uploadSlice(device, arena, w1_s_full, 64)
            else blk_s1: {
                const loc_per_e = e_hid_loc * w1_s_row_bytes;
                const full_per_e = e_hid * w1_s_row_bytes;
                const buf = try allocator.alloc(u8, n_exp * loc_per_e);
                defer allocator.free(buf);
                for (0..n_exp) |e| {
                    @memcpy(buf[e * loc_per_e ..][0..loc_per_e], w1_s_full[e * full_per_e + e_hid_off * w1_s_row_bytes ..][0..loc_per_e]);
                }
                break :blk_s1 try uploadSlice(device, arena, buf, 64);
            };

            // w2: [E, L, E_hid/2] K-sharded -> [E, L, E_hid_loc/2]
            const w2_q_full_row = e_hid / 2;
            const w2_q_loc_row = e_hid_loc / 2;
            const w2_q_off_col = e_hid_off / 2;
            const w2_s_full_row = e_hid / 32;
            const w2_s_loc_row = e_hid_loc / 32;
            const w2_s_off_col = e_hid_off / 32;

            const w2_q_full = try loadEntryAllocReq(allocator, pack, try std.fmt.bufPrint(&nb, "{s}.experts.w2.q4", .{prefix}));
            defer allocator.free(w2_q_full);
            const w2_s_full = try loadEntryAllocReq(allocator, pack, try std.fmt.bufPrint(&nb, "{s}.experts.w2.scale", .{prefix}));
            defer allocator.free(w2_s_full);

            const w2_q_va = if (tp_world == 1)
                try uploadSlice(device, arena, w2_q_full, 64)
            else blk_q2: {
                const buf = try allocator.alloc(u8, n_exp * latent_dim * w2_q_loc_row);
                defer allocator.free(buf);
                for (0..n_exp) |e| {
                    for (0..latent_dim) |r| {
                        const src_off = (e * latent_dim + r) * w2_q_full_row + w2_q_off_col;
                        const dst_off = (e * latent_dim + r) * w2_q_loc_row;
                        @memcpy(buf[dst_off..][0..w2_q_loc_row], w2_q_full[src_off..][0..w2_q_loc_row]);
                    }
                }
                break :blk_q2 try uploadSlice(device, arena, buf, 64);
            };
            const w2_s_va = if (tp_world == 1)
                try uploadSlice(device, arena, w2_s_full, 64)
            else blk_s2: {
                const buf = try allocator.alloc(u8, n_exp * latent_dim * w2_s_loc_row);
                defer allocator.free(buf);
                for (0..n_exp) |e| {
                    for (0..latent_dim) |r| {
                        const src_off = (e * latent_dim + r) * w2_s_full_row + w2_s_off_col;
                        const dst_off = (e * latent_dim + r) * w2_s_loc_row;
                        @memcpy(buf[dst_off..][0..w2_s_loc_row], w2_s_full[src_off..][0..w2_s_loc_row]);
                    }
                }
                break :blk_s2 try uploadSlice(device, arena, buf, 64);
            };

            return .{ .mxfp4 = .{
                .w1_q4_va = w1_q_va,
                .w1_sc_va = w1_s_va,
                .w2_q4_va = w2_q_va,
                .w2_sc_va = w2_s_va,
                .n_experts = @intCast(n_exp),
                .w1_rows_local = @intCast(e_hid_loc),
                .w1_cols = @intCast(latent_dim),
                .w1_q_stride_u32 = @intCast((e_hid_loc * w1_q_row_bytes) / 4),
                .w1_sc_stride = @intCast(e_hid_loc * w1_s_row_bytes),
                .w2_rows = @intCast(latent_dim),
                .w2_cols_local = @intCast(e_hid_loc),
                .w2_q_stride_u32 = @intCast((latent_dim * w2_q_loc_row) / 4),
                .w2_sc_stride = @intCast(latent_dim * w2_s_loc_row),
            } };
        },
    }
}

fn loadDsaWeights(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    pack: *Pack,
    prefix: []const u8,
    quant_mode: types.QuantMode,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
    is_mtp: bool,
) !types.DsaWeights {
    const H: usize = mc.hidden_size;
    const n_q: usize = mc.num_attention_heads;
    const n_kv: usize = mc.num_key_value_heads;
    const hd: usize = mc.head_dim;
    const idx_nh: usize = mc.dsa_n_heads;
    const idx_hd: usize = mc.dsa_head_dim;
    if ((n_q % tp_world) != 0) return error.UnsupportedTpSharding;
    const n_q_loc = n_q / tp_world;
    const wo_col_off: u32 = @intCast(tp_rank * n_q_loc * hd);
    const lmode: types.QuantMode = if (is_mtp) .mxfp4 else quant_mode;
    var nb: [256]u8 = undefined;

    return .{
        .attn_norm_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn_norm.f16", .{prefix})),
        .conn_read_va = if (is_mtp) 0 else try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn_conn.read.f32", .{prefix})),
        .conn_ret_va = if (is_mtp) 0 else try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn_conn.ret.f32", .{prefix})),
        .conn_write_va = if (is_mtp) 0 else try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn_conn.write.f32", .{prefix})),
        .wq = try loadLinearRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.wq", .{prefix}), lmode, n_q * hd, H, tp_world, tp_rank),
        .wk = try loadLinearRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.wk", .{prefix}), lmode, n_kv * hd, H, 1, 0),
        .wv = try loadLinearRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.wv", .{prefix}), lmode, n_kv * hd, H, 1, 0),
        .wo = try loadLinearKSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.wo", .{prefix}), lmode, H, n_q * hd, tp_world, tp_rank),
        .idx_wq_b = try loadLinearRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.idx.wq_b", .{prefix}), lmode, idx_nh * idx_hd, H, 1, 0),
        .idx_wk = try loadLinearRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.idx.wk", .{prefix}), lmode, idx_hd, H, 1, 0),
        .idx_q_norm_w_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.idx.q_norm_w.f16", .{prefix})),
        .idx_q_norm_b_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.idx.q_norm_b.f16", .{prefix})),
        .idx_k_norm_w_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.idx.k_norm_w.f16", .{prefix})),
        .idx_k_norm_b_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.idx.k_norm_b.f16", .{prefix})),
        .idx_weights_proj = try loadF16MatRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.idx.weights_proj.f16", .{prefix}), idx_nh, H, 1, 0),
        .n_q_local = @intCast(n_q_loc),
        .wo_col_off = wo_col_off,
    };
}

fn loadShortcutMoeWeights(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    pack: *Pack,
    prefix: []const u8,
    quant_mode: types.QuantMode,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
    is_mtp: bool,
    mtp_experts_mode: types.QuantMode,
    pager_opt: ?*expert_pager.MoeExpertPager,
    moe_layer_idx: usize,
) !types.ShortcutMoeWeights {
    const H: usize = mc.hidden_size;
    const n_exp: usize = mc.n_routed_experts;
    const e_hid: usize = mc.intermediate_size;
    const e_sh: usize = mc.shared_expert_intermediate_size;
    const l_lat: usize = mc.moe_latent_dim;
    if ((e_sh % tp_world) != 0) return error.UnsupportedTpSharding;
    const sh_loc = e_sh / tp_world;
    const sh_off: u32 = @intCast(tp_rank * sh_loc);
    const lmode: types.QuantMode = if (is_mtp) .mxfp4 else quant_mode;
    const emode: types.QuantMode = if (is_mtp) mtp_experts_mode else quant_mode;
    var nb: [256]u8 = undefined;

    return .{
        .ffn_norm_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.ffn_norm.f16", .{prefix})),
        .conn_read_va = if (is_mtp) 0 else try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.ffn_conn.read.f32", .{prefix})),
        .conn_ret_va = if (is_mtp) 0 else try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.ffn_conn.ret.f32", .{prefix})),
        .conn_write_va = if (is_mtp) 0 else try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.ffn_conn.write.f32", .{prefix})),
        .shortcut_read_va = if (is_mtp) 0 else try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.shortcut_read.f32", .{prefix})),
        .shortcut_norm_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.shortcut_norm.f16", .{prefix})),
        .gate = try loadF16MatRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.gate.f16", .{prefix}), n_exp, H, 1, 0),
        .router_biases_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.router_biases.f32", .{prefix})),
        .shared_w1 = try loadLinearRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.shared.w1", .{prefix}), lmode, e_sh, H, tp_world, tp_rank),
        .shared_w2 = try loadLinearKSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.shared.w2", .{prefix}), lmode, H, e_sh, tp_world, tp_rank),
        .routed_down = try loadLinearRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.routed_down", .{prefix}), lmode, l_lat, H, 1, 0),
        .routed_norm_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.routed_norm.f16", .{prefix})),
        .routed_up = try loadLinearRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.routed_up", .{prefix}), lmode, H, l_lat, 1, 0),
        .experts = try loadExperts(allocator, device, arena, pack, prefix, emode, n_exp, e_hid, l_lat, tp_world, tp_rank, if (is_mtp) null else pager_opt, moe_layer_idx),
        .shared_inter_local = @intCast(sh_loc),
        .shared_w2_col_off = sh_off,
    };
}

pub const PackVramInfo = struct {
    mc: model_config.ModelConfig,
    quant_mode: types.QuantMode,
    has_mtp: bool,
    has_vision: bool,
    n_gdp: u32,
    n_dsa: u32,
    n_moe: u32 = 0,
    n_blocks: u32 = 0,
    weights_bytes_per_rank: u64,
    non_moe_weights_bytes_per_rank: u64 = 0,
    moe_experts_bytes_per_rank: u64 = 0,
    max_moe_page_bytes: u64 = 0,
    mtp_weights_bytes_per_rank: u64 = 0,
    vis_weights_bytes: u64,
};

fn isDsaWkWvEntry(blocks_meta: []const cfgm.LayerBlock, name: []const u8) bool {
    if (std.mem.indexOf(u8, name, ".wk.") == null and std.mem.indexOf(u8, name, ".wv.") == null) return false;
    if (std.mem.startsWith(u8, name, "mtp.")) return true;
    if (!std.mem.startsWith(u8, name, "blk.")) return false;
    const rest = name[4..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const bi = std.fmt.parseInt(u32, rest[0..dot], 10) catch return false;
    for (blocks_meta) |bm| {
        if (bm.block_index == bi) return bm.attn_kind == .dsa;
    }
    return false;
}

fn measureHi2BlobMaxSliceBytes(
    allocator: std.mem.Allocator,
    pack: *const Pack,
    ent: *const hix2pack.Hix2PackEntry,
    n_exp: usize,
    tp_world: u32,
) !u64 {
    if (ent.byte_len < @sizeOf(hi2_v6.Hi2V6BlobHeader) or n_exp == 0 or tp_world == 0) return 0;
    var hdr_buf: [@sizeOf(hi2_v6.Hi2V6BlobHeader)]u8 align(64) = undefined;
    try pack.readEntryRange(ent, 0, &hdr_buf);
    const hdr: *const hi2_v6.Hi2V6BlobHeader = @ptrCast(@alignCast(&hdr_buf));
    if (!std.mem.eql(u8, &hdr.magic, &hi2_v6.HI2_V6_BLOB_MAGIC) or hdr.num_slices != n_exp) {
        return std.math.divCeil(u64, std.math.divCeil(u64, ent.byte_len, tp_world) catch unreachable, n_exp) catch unreachable;
    }
    const is_soa = (hdr.flags & hi2_v6.BLOB_FLAG_SOA) != 0;
    const has_blk_scale = (hdr.flags & hi2_v6.BLOB_FLAG_HAS_BLK_SCALE) != 0;
    const tiles_per_slice: u64 = (@as(u64, hdr.r_slice) / hi2_v6.TILE_H_V6) * (@as(u64, hdr.k_pad) / hi2_v6.TILE_W_V6);
    var max_codes_bytes: u64 = tiles_per_slice * @as(u64, hdr.n_words) * 4;
    if (!is_soa and hdr.slice_codes_off_off != 0) {
        const sco_bytes: usize = n_exp * @sizeOf(u64);
        if (hdr.slice_codes_off_off + sco_bytes <= ent.byte_len) {
            const raw_sco = try allocator.alignedAlloc(u8, .fromByteUnits(64), sco_bytes);
            defer allocator.free(raw_sco);
            try pack.readEntryRange(ent, hdr.slice_codes_off_off, raw_sco);
            const sco: []const u64 = @as([*]const u64, @ptrCast(@alignCast(raw_sco.ptr)))[0..n_exp];
            max_codes_bytes = 0;
            for (0..n_exp) |s| {
                const next_w: u64 = if (s + 1 < n_exp) sco[s + 1] else hdr.total_words;
                const w_s = next_w -| sco[s];
                max_codes_bytes = @max(max_codes_bytes, w_s * 4);
            }
        }
    }
    const sh_codes = std.math.divCeil(u64, max_codes_bytes, tp_world) catch unreachable;
    const sh_to: u64 = if (is_soa) 0 else std.math.divCeil(u64, (tiles_per_slice + 1) * 4, tp_world) catch unreachable;
    const sh_tc: u64 = if (is_soa) 0 else std.math.divCeil(u64, tiles_per_slice, tp_world) catch unreachable;
    const sh_rs = std.math.divCeil(u64, @as(u64, hdr.r_slice) * 4, tp_world) catch unreachable;
    const sh_bs: u64 = if (has_blk_scale and hdr.blk_k > 0)
        std.math.divCeil(u64, @as(u64, hdr.r_slice) * (hdr.k_pad / hdr.blk_k) * 2, tp_world) catch unreachable
    else
        0;
    return std.mem.alignForward(u64, sh_codes, 64) +
        std.mem.alignForward(u64, sh_to, 64) +
        std.mem.alignForward(u64, sh_tc, 64) +
        std.mem.alignForward(u64, sh_rs, 64) +
        std.mem.alignForward(u64, sh_bs, 64);
}

pub fn readPackVramInfo(allocator: std.mem.Allocator, pack_path: []const u8, tp_world: u32) !PackVramInfo {
    var threaded = std.Io.Threaded.init_single_threaded;
    return readPackVramInfoExStage(allocator, threaded.io(), pack_path, tp_world, null);
}

pub fn readPackVramInfoForStage(allocator: std.mem.Allocator, io: std.Io, pack_path: []const u8, tp_world: u32, stage_opt: ?pp_plan.StageSlice) !PackVramInfo {
    return readPackVramInfoExStage(allocator, io, pack_path, tp_world, stage_opt);
}

pub fn readPackVramInfoEx(allocator: std.mem.Allocator, io: std.Io, pack_path: []const u8, tp_world: u32) !PackVramInfo {
    return readPackVramInfoExStage(allocator, io, pack_path, tp_world, null);
}

pub fn readPackVramInfoExStage(allocator: std.mem.Allocator, io: std.Io, pack_path: []const u8, tp_world: u32, stage_opt: ?pp_plan.StageSlice) !PackVramInfo {
    if (fitq_loader_common.isFitq2Path(io, pack_path)) {
        if (stage_opt != null) return error.Unsupported;
        return readFitq2VramInfo(allocator, io, pack_path, tp_world);
    }
    var pack = try Pack.open(allocator, pack_path, false, false);
    defer pack.deinit();
    const cfg_bytes = (try pack.readEntryOptAlloc(allocator, "meta.config_json")) orelse return error.MissingConfigJson;
    defer allocator.free(cfg_bytes);
    var mc = try model_config.parseConfigJson(allocator, cfg_bytes);
    if (try pack.readEntryOptAlloc(allocator, "meta.params_json")) |pb| {
        defer allocator.free(pb);
        model_config.applyParamsJson(&mc, allocator, pb);
    }
    const qm: types.QuantMode = if (mc.quant_format.isHi2V6()) .hi2_v6 else if (mc.quant_format == .mxfp4) .mxfp4 else return error.UnsupportedQuantMethod;
    const full_blocks_meta = try cfgm.parsePattern(allocator, mc.hybridLayerPatternSlice());
    defer allocator.free(full_blocks_meta);
    const stage = stage_opt orelse pp_plan.StageSlice.fullModel(@intCast(full_blocks_meta.len));
    try stage.validate(@intCast(full_blocks_meta.len));
    const blocks_meta = if (stage_opt != null) try sliceStageBlocks(allocator, full_blocks_meta, stage) else full_blocks_meta;
    defer if (stage_opt != null) allocator.free(blocks_meta);
    var block_in_stage: [256]bool = @splat(false);
    for (blocks_meta) |bm| {
        if (bm.block_index < block_in_stage.len) block_in_stage[bm.block_index] = true;
    }
    var n_gdp: u32 = 0;
    var n_dsa: u32 = 0;
    var n_moe: u32 = 0;
    for (blocks_meta) |bm| {
        if (bm.attn_kind == .gdp) n_gdp += 1;
        if (bm.attn_kind == .dsa) n_dsa += 1;
        if (bm.ffn_kind == .shortcut_moe) n_moe += 1;
    }
    const has_mtp = stage.has_head and (pack.getEntry("mtp.linear.f16") != null);
    const has_vision = stage.has_embed and (pack.getEntry("vis.patch_conv.f16") != null);
    const has_vocab_head = stage.has_head and (pack.getEntry("output.vocab_v6blob") != null);

    var total_weights_bytes: u64 = 0;
    var moe_experts_bytes: u64 = 0;
    var mtp_bytes: u64 = 0;
    var vis_weights_bytes: u64 = 0;
    for (pack.entries) |ent| {
        // Partitioned tensors scale ~1/tp_world (including tok_embeddings & GDP wk/wv); small replicated tensors stay 1x.
        if (std.mem.startsWith(u8, ent.name, "meta.")) continue;
        if (stage_opt != null) {
            if (pp_plan.parseLayerIndex(ent.name, &.{"blk."})) |bi| {
                if (bi >= block_in_stage.len or !block_in_stage[bi]) continue;
            } else if (!pp_plan.entryBelongsToStage(ent.name, stage, STAGE_ENTRY_SPEC)) {
                continue;
            }
        }
        if (std.mem.startsWith(u8, ent.name, "vis.")) {
            // Vision weights are loaded solely on TP rank 0.
            vis_weights_bytes += std.mem.alignForward(u64, ent.byte_len, 64);
            continue;
        }
        const rank_bytes: u64 = if (std.mem.indexOf(u8, ent.name, ".routed_down.") != null or
            std.mem.indexOf(u8, ent.name, ".routed_up.") != null or
            std.mem.indexOf(u8, ent.name, ".gate.") != null or
            std.mem.indexOf(u8, ent.name, ".router_biases.") != null or
            std.mem.indexOf(u8, ent.name, ".idx.") != null or
            isDsaWkWvEntry(blocks_meta, ent.name) or
            std.mem.indexOf(u8, ent.name, "_norm") != null or
            std.mem.indexOf(u8, ent.name, "_conn") != null or
            std.mem.indexOf(u8, ent.name, "shortcut_read") != null or
            std.mem.eql(u8, ent.name, "mtp.linear.f16"))
            ent.byte_len
        else
            (ent.byte_len + tp_world - 1) / tp_world;

        total_weights_bytes += rank_bytes;
        if (std.mem.startsWith(u8, ent.name, "mtp.")) {
            mtp_bytes += rank_bytes;
        } else if (std.mem.indexOf(u8, ent.name, ".experts.") != null and std.mem.endsWith(u8, ent.name, ".hi2v6blob")) {
            moe_experts_bytes += rank_bytes;
        }
    }
    var max_moe_page_est: u64 = 0;
    if (n_moe > 0 and qm == .hi2_v6 and mc.n_routed_experts > 0) {
        var nb_buf: [128]u8 = undefined;
        for (blocks_meta) |bm| {
            if (bm.ffn_kind != .shortcut_moe) continue;
            const w1_ent = pack.getEntry(try std.fmt.bufPrint(&nb_buf, "blk.{d}.experts.w1.hi2v6blob", .{bm.block_index})) orelse continue;
            const w2_ent = pack.getEntry(try std.fmt.bufPrint(&nb_buf, "blk.{d}.experts.w2.hi2v6blob", .{bm.block_index})) orelse continue;
            const w1_max = try measureHi2BlobMaxSliceBytes(allocator, &pack, w1_ent, mc.n_routed_experts, tp_world);
            const w2_max = try measureHi2BlobMaxSliceBytes(allocator, &pack, w2_ent, mc.n_routed_experts, tp_world);
            const slab_max = std.mem.alignForward(u64, std.mem.alignForward(u64, w1_max, 64) + w2_max, 256);
            max_moe_page_est = @max(max_moe_page_est, slab_max);
        }
    }
    // Tight alignment + hi2v6 descriptor + slice-header + optional vocab_head stage headroom.
    const vis_reserve: u64 = if (has_vision) vis_weights_bytes else 0;
    const vh_headroom: u64 = if (has_vocab_head) (@as(u64, mc.vocab_size / tp_world + 1024) * 32 * 4 + 16 * 1024 * 1024) else 0;
    const headroom: u64 = vis_reserve + vh_headroom + 64 * 1024 * 1024;
    const padded = total_weights_bytes + headroom;
    const non_moe_padded = (total_weights_bytes -| moe_experts_bytes) +
        @as(u64, n_moe) * mc.n_routed_experts * 2 * @sizeOf(abi.Hix2Hi2V6Desc) + headroom;
    const max_page_est: u64 = max_moe_page_est;
    return .{
        .mc = mc,
        .quant_mode = qm,
        .has_mtp = has_mtp,
        .has_vision = has_vision,
        .n_gdp = n_gdp,
        .n_dsa = n_dsa,
        .n_moe = n_moe,
        .n_blocks = @intCast(blocks_meta.len),
        .weights_bytes_per_rank = std.mem.alignForward(u64, padded, 4096),
        .non_moe_weights_bytes_per_rank = std.mem.alignForward(u64, non_moe_padded, 4096),
        .moe_experts_bytes_per_rank = moe_experts_bytes,
        .max_moe_page_bytes = max_page_est,
        .mtp_weights_bytes_per_rank = mtp_bytes,
        .vis_weights_bytes = vis_weights_bytes,
    };
}

fn measureMoePageBytesPerLayer(
    allocator: std.mem.Allocator,
    pack: *Pack,
    blocks_meta: []const cfgm.LayerBlock,
    n_moe: usize,
    n_exp: usize,
    e_hid_off: usize,
    e_hid_loc: usize,
    tp_world: u32,
) ![]usize {
    const out = try allocator.alloc(usize, n_moe);
    errdefer allocator.free(out);
    var nb: [256]u8 = undefined;
    var mi: usize = 0;
    for (blocks_meta) |bm| {
        if (bm.ffn_kind != .shortcut_moe) continue;
        const w1_full = try loadEntryAllocReq(allocator, pack, try std.fmt.bufPrint(&nb, "blk.{d}.experts.w1.hi2v6blob", .{bm.block_index}));
        defer allocator.free(w1_full);
        const w2_full = try loadEntryAllocReq(allocator, pack, try std.fmt.bufPrint(&nb, "blk.{d}.experts.w2.hi2v6blob", .{bm.block_index}));
        defer allocator.free(w2_full);
        var w1_sh_owned: ?[]align(64) u8 = null;
        defer if (w1_sh_owned) |s| allocator.free(s);
        var w2_sh_owned: ?[]align(64) u8 = null;
        defer if (w2_sh_owned) |s| allocator.free(s);
        const w1_blob: []const u8 = if (tp_world == 1) w1_full else blk1: {
            const s = try hi2_v6.sliceHi2V6BlobRowSharded(allocator, w1_full, @intCast(e_hid_off), @intCast(e_hid_loc));
            w1_sh_owned = s;
            break :blk1 s;
        };
        const w2_blob: []const u8 = if (tp_world == 1) w2_full else blk2: {
            const s = try hi2_v6.sliceHi2V6BlobKShard(allocator, w2_full, @intCast(e_hid_off), @intCast(e_hid_loc));
            w2_sh_owned = s;
            break :blk2 s;
        };
        out[mi] = try expert_pager.MoeExpertPager.measurePackLayerPageBytes(allocator, w1_blob, w2_blob, n_exp);
        mi += 1;
    }
    return out;
}

pub fn loadWeights(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    pack: *Pack,
    mc_in: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
) !types.Weights {
    return loadWeightsEx(allocator, device, arena, pack, mc_in, tp_world, tp_rank, true, true, null, null);
}

pub fn loadWeightsEx(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    pack: *Pack,
    mc_in: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
    load_vision: bool,
    load_mtp: bool,
    offload_cfg_opt: ?expert_pager.MoeOffloadConfig,
    q_copy_opt: ?hal.QueueHandle,
) !types.Weights {
    return loadWeightsExStage(allocator, device, arena, pack, mc_in, tp_world, tp_rank, load_vision, load_mtp, offload_cfg_opt, q_copy_opt, null);
}

pub fn loadWeightsExStage(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    pack: *Pack,
    mc_in: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
    load_vision_in: bool,
    load_mtp_in: bool,
    offload_cfg_opt: ?expert_pager.MoeOffloadConfig,
    q_copy_opt: ?hal.QueueHandle,
    stage_opt: ?pp_plan.StageSlice,
) !types.Weights {
    tp_policy.validateTpWorld(tp_world) catch return error.UnsupportedTpWorld;
    if (tp_rank >= tp_world) return error.InvalidTpRank;
    if (mc_in.arch != .mistral5) return error.UnsupportedModelArchitecture;

    const quant_mode: types.QuantMode = if (mc_in.quant_format.isHi2V6())
        .hi2_v6
    else if (mc_in.quant_format == .mxfp4)
        .mxfp4
    else
        return error.UnsupportedQuantMethod;

    const full_blocks_meta = try cfgm.parsePattern(allocator, mc_in.hybridLayerPatternSlice());
    const stage = stage_opt orelse pp_plan.StageSlice.fullModel(@intCast(full_blocks_meta.len));
    try stage.validate(@intCast(full_blocks_meta.len));
    const blocks_meta = if (stage_opt != null) blk_sb: {
        defer allocator.free(full_blocks_meta);
        break :blk_sb try sliceStageBlocks(allocator, full_blocks_meta, stage);
    } else full_blocks_meta;
    errdefer allocator.free(blocks_meta);

    const load_vision = stage.has_embed and load_vision_in;
    const load_mtp = stage.has_head and load_mtp_in;

    const blocks = try allocator.alloc(types.BlockWeights, blocks_meta.len);
    errdefer allocator.free(blocks);

    const H: usize = mc_in.hidden_size;
    const V: usize = mc_in.vocab_size;
    if ((V % tp_world) != 0) return error.UnsupportedTpSharding;
    const vocab_local: u32 = @intCast(V / tp_world);
    const vocab_start: u32 = tp_rank * vocab_local;

    var tok_emb_f16: ?types.F16Mat = null;
    var tok_emb_i8: ?types.RowI8Emb = null;
    if (stage.has_embed) {
        if (pack.getEntry("tok_embeddings.row_i8") != null) {
            const i8_va = try loadRowSliceRaw(allocator, device, arena, pack, "tok_embeddings.row_i8", 1, vocab_start, vocab_local, H);
            const sc_va = try loadRowSliceRaw(allocator, device, arena, pack, "tok_embeddings.row_scale", 2, vocab_start, vocab_local, 1);
            tok_emb_i8 = .{ .row_i8_va = i8_va, .row_scale_va = sc_va, .rows = vocab_local, .cols = @intCast(H) };
        } else {
            tok_emb_f16 = try loadF16MatRowSharded(allocator, device, arena, pack, "tok_embeddings.f16", V, H, tp_world, tp_rank);
        }
    }

    const readout_va: u64 = if (stage.has_head)
        try loadFullRaw(allocator, device, arena, pack, "wide_readout.read_logit.f32")
    else
        0;
    const final_norm_va: u64 = if (stage.has_head)
        try loadFullRaw(allocator, device, arena, pack, "final_norm.f16")
    else
        0;

    var out_local: ?types.F16Mat = null;
    var vocab_lm_head: ?types.VocabHeadWeight = null;
    if (stage.has_head) {
        if (pack.getEntry("output.vocab_v6blob") != null) {
            vocab_lm_head = try uploadVocabHead(allocator, device, arena, pack, vocab_start, vocab_local);
        } else {
            out_local = try loadF16MatRowSharded(allocator, device, arena, pack, "output.f16", V, H, tp_world, tp_rank);
        }
    }

    var n_moe_cfg: usize = 0;
    for (blocks_meta) |bm| {
        if (bm.ffn_kind == .shortcut_moe) n_moe_cfg += 1;
    }

    var ep_opt: ?expert_pager.MoeExpertPager = null;
    errdefer if (ep_opt) |*ep| ep.deinit();
    if (offload_cfg_opt) |ocfg| {
        const want_pager = (ocfg.vram_budget_mb > 0 or ocfg.vram_slots_per_layer > 0 or ocfg.vram_slots_total > 0);
        if (want_pager and quant_mode == .hi2_v6 and n_moe_cfg > 0) {
            if ((mc_in.intermediate_size % tp_world) != 0) return error.UnsupportedTpSharding;
            const e_hid_loc = mc_in.intermediate_size / tp_world;
            const e_hid_off = tp_rank * e_hid_loc;
            const pb_per_layer = try measureMoePageBytesPerLayer(allocator, pack, blocks_meta, n_moe_cfg, mc_in.n_routed_experts, e_hid_off, e_hid_loc, tp_world);
            defer allocator.free(pb_per_layer);
            var cfg_eff = ocfg;
            cfg_eff.min_slots_per_layer = @max(ocfg.min_slots_per_layer, mc_in.num_experts_per_tok);
            ep_opt = try expert_pager.MoeExpertPager.initStaged(
                allocator,
                device,
                q_copy_opt,
                n_moe_cfg,
                mc_in.n_routed_experts,
                pb_per_layer,
                cfg_eff,
            );
        }
    }
    const pager_ptr: ?*expert_pager.MoeExpertPager = if (ep_opt != null) &(ep_opt.?) else null;

    var n_gdp: u32 = 0;
    var n_dsa: u32 = 0;
    var n_moe: u32 = 0;
    var nb: [256]u8 = undefined;
    var pfx_buf: [64]u8 = undefined;

    for (blocks_meta, 0..) |bm, idx| {
        const bi = bm.block_index;
        const pfx = try std.fmt.bufPrint(&pfx_buf, "blk.{d}", .{bi});
        var bw = types.BlockWeights{
            .block_index = bi,
            .src_layer_index = bm.src_layer_index,
            .attn_kind = bm.attn_kind,
            .ffn_kind = bm.ffn_kind,
            .gdp_idx = bm.gdp_idx,
            .dsa_idx = bm.dsa_idx,
            .moe_idx = bm.moe_idx,
        };

        switch (bm.attn_kind) {
            .gdp => {
                n_gdp += 1;
                const n_h: usize = mc_in.gdp_n_v_heads;
                if ((n_h % tp_world) != 0) return error.UnsupportedTpSharding;
                const h_loc = n_h / tp_world;
                const h_off = tp_rank * h_loc;
                const dqk: usize = mc_in.gdp_qk_head_dim;
                const dv: usize = mc_in.gdp_v_head_dim;
                const nhh: usize = mc_in.gdp_num_householder;
                const conv_k: usize = mc_in.gdp_conv_kernel_size;

                bw.gdp = .{
                    .attn_norm_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn_norm.f16", .{pfx})),
                    .conn_read_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn_conn.read.f32", .{pfx})),
                    .conn_ret_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn_conn.ret.f32", .{pfx})),
                    .conn_write_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn_conn.write.f32", .{pfx})),
                    .wq = try loadLinearRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.wq", .{pfx}), quant_mode, n_h * dqk, H, tp_world, tp_rank),
                    .wk = try loadLinearRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.wk", .{pfx}), quant_mode, n_h * nhh * dqk, H, tp_world, tp_rank),
                    .wv = try loadLinearRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.wv", .{pfx}), quant_mode, n_h * nhh * dv, H, tp_world, tp_rank),
                    .wo_gate = try loadLinearRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.wo_gate", .{pfx}), quant_mode, n_h * dv, H, tp_world, tp_rank),
                    .wo = try loadLinearKSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.wo", .{pfx}), quant_mode, H, n_h * dv, tp_world, tp_rank),
                    .w_decay = try loadF16MatRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.w_decay.f16", .{pfx}), n_h, H, tp_world, tp_rank),
                    .w_beta = try loadF16MatRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.w_beta.f16", .{pfx}), n_h * nhh, H, tp_world, tp_rank),
                    .q_conv1d_va = try loadRowSliceRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.q_conv1d.f16", .{pfx}), 2, h_off * dqk, h_loc * dqk, conv_k),
                    .k_conv1d_va = try loadRowSliceRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.k_conv1d.f16", .{pfx}), 2, h_off * nhh * dqk, h_loc * nhh * dqk, conv_k),
                    .v_conv1d_va = try loadRowSliceRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.v_conv1d.f16", .{pfx}), 2, h_off * nhh * dv, h_loc * nhh * dv, conv_k),
                    .a_log_va = try loadRowSliceRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.a_log.f32", .{pfx}), 4, h_off, h_loc, 1),
                    .dt_bias_va = try loadRowSliceRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.dt_bias.f32", .{pfx}), 4, h_off, h_loc, 1),
                    .o_norm_va = try loadRowSliceRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.attn.o_norm.f16", .{pfx}), 2, h_off * dv, h_loc * dv, 1),
                    .n_heads_local = @intCast(h_loc),
                    .wo_col_off = @intCast(h_off * dv),
                };
            },
            .dsa => {
                n_dsa += 1;
                bw.dsa = try loadDsaWeights(allocator, device, arena, pack, pfx, quant_mode, mc_in, tp_world, tp_rank, false);
            },
            .none => {},
        }

        switch (bm.ffn_kind) {
            .dense => {
                const d_dense: usize = mc_in.d_rel;
                if ((d_dense % tp_world) != 0) return error.UnsupportedTpSharding;
                const inter_loc = d_dense / tp_world;
                bw.dense = .{
                    .ffn_norm_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.ffn_norm.f16", .{pfx})),
                    .conn_read_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.ffn_conn.read.f32", .{pfx})),
                    .conn_ret_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.ffn_conn.ret.f32", .{pfx})),
                    .conn_write_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.ffn_conn.write.f32", .{pfx})),
                    .w1 = try loadLinearRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.ffn.w1", .{pfx}), quant_mode, d_dense, H, tp_world, tp_rank),
                    .w2 = try loadLinearKSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&nb, "{s}.ffn.w2", .{pfx}), quant_mode, H, d_dense, tp_world, tp_rank),
                    .inter_local = @intCast(inter_loc),
                    .w2_col_off = @intCast(tp_rank * inter_loc),
                };
            },
            .shortcut_moe => {
                bw.moe = try loadShortcutMoeWeights(allocator, device, arena, pack, pfx, quant_mode, mc_in, tp_world, tp_rank, false, .mxfp4, pager_ptr, n_moe);
                n_moe += 1;
            },
            .none => {},
        }
        blocks[idx] = bw;
    }

    var mtp_w: ?types.MtpWeights = null;
    if (load_mtp and pack.getEntry("mtp.linear.f16") != null) {
        const mtp_emode: types.QuantMode = if (pack.getEntry("mtp.experts.w1.hi2v6blob") != null) .hi2_v6 else .mxfp4;
        mtp_w = .{
            .norm_h_va = try loadFullRaw(allocator, device, arena, pack, "mtp.norm_h.f16"),
            .norm_e_va = try loadFullRaw(allocator, device, arena, pack, "mtp.norm_e.f16"),
            .linear = try loadF16MatRowSharded(allocator, device, arena, pack, "mtp.linear.f16", H, 2 * H, 1, 0),
            .norm_va = try loadFullRaw(allocator, device, arena, pack, "mtp.norm.f16"),
            .dsa = try loadDsaWeights(allocator, device, arena, pack, "mtp", .mxfp4, mc_in, tp_world, tp_rank, true),
            .moe = try loadShortcutMoeWeights(allocator, device, arena, pack, "mtp", .mxfp4, mc_in, tp_world, tp_rank, true, mtp_emode, null, 0),
        };
    }

    var vision_w: ?types.VisionWeights = null;
    if (load_vision and tp_rank == 0 and pack.getEntry("vis.patch_conv.f16") != null) {
        const vh: usize = mc_in.vis_hidden_size;
        const vi_dim: usize = mc_in.vis_intermediate_size;
        const vl: usize = mc_in.vis_num_hidden_layers;
        const vh_heads: usize = mc_in.vis_num_attention_heads;
        if (vh_heads == 0 or (vh % vh_heads) != 0) return error.InvalidModelConfig;
        const vhd = vh / vh_heads;
        if (vhd != 64 and vhd != 128) return error.UnsupportedVisionHeadDim;
        const ps: usize = mc_in.vis_patch_size;
        const ms: usize = mc_in.vis_spatial_merge_size;
        const patch_k_raw: usize = 3 * ps * ps;
        const patch_k_pad: usize = std.mem.alignForward(usize, patch_k_raw, 8);
        const merge_in: usize = vh * ms * ms;

        const vis_blocks = try allocator.alloc(types.VisionBlockWeights, vl);
        errdefer allocator.free(vis_blocks);
        for (0..vl) |li| {
            const vpfx = try std.fmt.bufPrint(&nb, "vis.blk.{d}", .{li});
            var kbuf: [256]u8 = undefined;
            vis_blocks[li] = .{
                .attn_norm_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&kbuf, "{s}.attn_norm.f16", .{vpfx})),
                .wqkv = try loadF16MatRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&kbuf, "{s}.wqkv.f16", .{vpfx}), 3 * vh, vh, 1, 0),
                .wo = try loadF16MatRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&kbuf, "{s}.wo.f16", .{vpfx}), vh, vh, 1, 0),
                .ffn_norm_va = try loadFullRaw(allocator, device, arena, pack, try std.fmt.bufPrint(&kbuf, "{s}.ffn_norm.f16", .{vpfx})),
                .w13 = try loadF16MatRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&kbuf, "{s}.w13.f16", .{vpfx}), 2 * vi_dim, vh, 1, 0),
                .w2 = try loadF16MatRowSharded(allocator, device, arena, pack, try std.fmt.bufPrint(&kbuf, "{s}.w2.f16", .{vpfx}), vh, vi_dim, 1, 0),
            };
        }
        const pre_mm_va: u64 = if (mc_in.vis_pre_mm_norm and pack.getEntry("vis.pre_mm_norm.f16") != null)
            try loadFullRaw(allocator, device, arena, pack, "vis.pre_mm_norm.f16")
        else
            0;
        vision_w = .{
            .patch_conv = try loadF16MatRowSharded(allocator, device, arena, pack, "vis.patch_conv.f16", vh, patch_k_pad, 1, 0),
            .ln_pre_va = try loadFullRaw(allocator, device, arena, pack, "vis.ln_pre.f16"),
            .blocks = vis_blocks,
            .pre_mm_norm_va = pre_mm_va,
            .patch_merger = try loadF16MatRowSharded(allocator, device, arena, pack, "vis.patch_merger.f16", vh, merge_in, 1, 0),
            .adapter_w_in = try loadF16MatRowSharded(allocator, device, arena, pack, "vis.adapter.w_in.f16", H, vh, 1, 0),
            .adapter_w_out = try loadF16MatRowSharded(allocator, device, arena, pack, "vis.adapter.w_out.f16", H, H, 1, 0),
            .hidden_size = @intCast(vh),
            .intermediate_size = @intCast(vi_dim),
            .num_heads = @intCast(vh_heads),
            .head_dim = @intCast(vh / vh_heads),
            .patch_size = @intCast(ps),
            .patch_k_raw = @intCast(patch_k_raw),
            .patch_k_pad = @intCast(patch_k_pad),
            .spatial_merge_size = @intCast(ms),
            .max_image_size = mc_in.vis_image_size,
            .rope_theta = mc_in.vis_rope_theta,
            .layer_norm_eps = mc_in.vis_layer_norm_eps,
            .projector_gelu_tanh = mc_in.vis_projector_gelu_tanh,
            .image_token_id = mc_in.image_token_id orelse 10,
            .image_break_token_id = mc_in.vis_image_break_token_id orelse 12,
            .image_end_token_id = mc_in.vis_image_end_token_id orelse 13,
        };
    }

    return .{
        .mc = mc_in.*,
        .quant_mode = quant_mode,
        .blocks_meta = blocks_meta,
        .blocks = blocks,
        .tok_embeddings = tok_emb_f16,
        .tok_embeddings_i8 = tok_emb_i8,
        .wide_readout_logit_va = readout_va,
        .final_norm_va = final_norm_va,
        .output_local = out_local,
        .vocab_lm_head = vocab_lm_head,
        .vocab_start = vocab_start,
        .vocab_local = vocab_local,
        .expert_pager = ep_opt,
        .mtp = mtp_w,
        .vision = vision_w,
        .n_gdp = n_gdp,
        .n_dsa = n_dsa,
        .n_moe = n_moe,
        .tp_world = tp_world,
        .tp_rank = tp_rank,
        .hi2_col_seed = mc_in.hi2_col_seed,
    };
}

const M5FitqNames = struct {
    layers_pfx: []const u8,
    experts_name: []const u8,
    embedding: ?[]const u8,
    head: ?[]const u8,

    fn fromSource(src: *const fitq_loader_common.Fitq2Source) M5FitqNames {
        const opt = src.optionalNames();
        return .{
            .layers_pfx = opt.layers orelse "layers.",
            .experts_name = opt.experts orelse "experts",
            .embedding = opt.embedding,
            .head = opt.head,
        };
    }

    fn formatLayerPrefix(self: M5FitqNames, buf: []u8, layer_idx: u32) ![]const u8 {
        if (std.mem.endsWith(u8, self.layers_pfx, ".")) {
            return std.fmt.bufPrint(buf, "{s}{d}", .{ self.layers_pfx, layer_idx });
        }
        return std.fmt.bufPrint(buf, "{s}.{d}", .{ self.layers_pfx, layer_idx });
    }
};

fn isM5FitqReplicated(blocks_meta: []const cfgm.LayerBlock, name: []const u8) bool {
    if (std.mem.indexOf(u8, name, "routed_expert_down_proj") != null or
        std.mem.indexOf(u8, name, "routed_expert_up_proj") != null or
        std.mem.indexOf(u8, name, ".routed_down") != null or
        std.mem.indexOf(u8, name, ".routed_up") != null or
        std.mem.indexOf(u8, name, ".gate.") != null or
        std.mem.endsWith(u8, name, ".gate") or
        std.mem.indexOf(u8, name, "router_biases") != null or
        std.mem.indexOf(u8, name, ".indexer.") != null or
        std.mem.indexOf(u8, name, ".idx.") != null or
        std.mem.indexOf(u8, name, "norm") != null or
        std.mem.indexOf(u8, name, "connection") != null or
        std.mem.indexOf(u8, name, "_conn") != null or
        std.mem.indexOf(u8, name, "shortcut_read") != null or
        std.mem.indexOf(u8, name, "shortcut_moe_reader") != null or
        std.mem.indexOf(u8, name, "wide_residual_readout") != null or
        std.mem.indexOf(u8, name, "wide_readout") != null)
    {
        return true;
    }
    if (std.mem.indexOf(u8, name, ".wk") != null or std.mem.indexOf(u8, name, ".wv") != null) {
        if (std.mem.indexOf(u8, name, "layers.") != null) {
            const p = std.mem.indexOf(u8, name, "layers.").? + 7;
            const rest = name[p..];
            if (std.mem.indexOfScalar(u8, rest, '.')) |dot| {
                if (std.fmt.parseInt(u32, rest[0..dot], 10)) |li| {
                    for (blocks_meta) |bm| {
                        if (bm.src_layer_index == li) return bm.attn_kind == .dsa;
                    }
                } else |_| {}
            }
        }
        return isDsaWkWvEntry(blocks_meta, name);
    }
    return false;
}

fn findM5ExpertRecName(
    idx: fitq2.Index,
    buf: *[256]u8,
    buf2: *[256]u8,
    nm: M5FitqNames,
    bm: cfgm.LayerBlock,
    e: usize,
    comptime which: []const u8,
) ![]const u8 {
    var pbuf1: [96]u8 = undefined;
    var pbuf2: [96]u8 = undefined;
    const lp_src = try nm.formatLayerPrefix(&pbuf1, bm.src_layer_index);
    const lp_blk = try std.fmt.bufPrint(&pbuf2, "blk.{d}", .{bm.block_index});
    const c1 = try std.fmt.bufPrint(buf, "{s}.{s}.{d}.{s}.weight", .{ lp_src, nm.experts_name, e, which });
    if (idx.find(c1)) |rec| return rec.name;
    const c2 = c1[0 .. c1.len - ".weight".len];
    if (idx.find(c2)) |rec| return rec.name;
    const c3 = try std.fmt.bufPrint(buf2, "{s}.experts.{d}.{s}.weight", .{ lp_blk, e, which });
    if (idx.find(c3)) |rec| return rec.name;
    const c4 = c3[0 .. c3.len - ".weight".len];
    if (idx.find(c4)) |rec| return rec.name;
    return error.MissingFitqTensor;
}

fn measureFitq2MoePageBytesPerLayerFromSource(
    allocator: std.mem.Allocator,
    src: *const fitq_loader_common.Fitq2Source,
    blocks_meta: []const cfgm.LayerBlock,
    mc: *const model_config.ModelConfig,
    n_moe: usize,
    tp_world: u32,
    tp_rank: u32,
) ![]usize {
    const out = try allocator.alloc(usize, n_moe);
    errdefer allocator.free(out);
    if (n_moe == 0) return out;
    if ((mc.intermediate_size % tp_world) != 0) return error.UnsupportedTpSharding;
    const e_hid_loc: u32 = @intCast(mc.intermediate_size / tp_world);
    const e_hid_off: u32 = tp_rank * e_hid_loc;
    const n_exp: usize = mc.n_routed_experts;
    const nm = M5FitqNames.fromSource(src);
    const idx = src.head.index();
    const w1_shard: fitq_loader_common.QuantBlobShard = if (tp_world == 1) .full else .{ .row_shard = .{ .row_lo = e_hid_off, .row_count = e_hid_loc } };
    const w2_shard: fitq_loader_common.QuantBlobShard = if (tp_world == 1) .full else .{ .k_shard = .{ .k_lo = e_hid_off, .k_slice = e_hid_loc } };
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    var mi: usize = 0;
    for (blocks_meta) |bm| {
        if (bm.ffn_kind != .shortcut_moe) continue;
        var max_slab: usize = 256;
        for (0..n_exp) |e| {
            const w1_name = try findM5ExpertRecName(idx, &b1, &b2, nm, bm, e, "w1");
            const w1_meta = try src.lookupMeta(w1_name);
            const w1_plan = try fitq_loader_common.ResolvedMatrixPlan.resolve(w1_meta, w1_shard, fitq_loader_common.v2_codec_opts);
            const w2_name = try findM5ExpertRecName(idx, &b1, &b2, nm, bm, e, "w2");
            const w2_meta = try src.lookupMeta(w2_name);
            const w2_plan = try fitq_loader_common.ResolvedMatrixPlan.resolve(w2_meta, w2_shard, fitq_loader_common.v2_codec_opts);
            const os_hint: u64 = if (w2_plan.rot_out > 1) 1 else 0;
            const layout = expert_pager.FitqExpertLayout{
                .w13 = w1_plan.toPagerLayout(0, 0, true),
                .w2 = w2_plan.toPagerLayout(0, os_hint, false),
            };
            max_slab = @max(max_slab, try expert_pager.computeFitqExpertSlabBytes(layout));
        }
        out[mi] = max_slab;
        mi += 1;
    }
    return out;
}

fn readFitq2VramInfo(
    allocator: std.mem.Allocator,
    io: std.Io,
    fitq2_path: []const u8,
    tp_world: u32,
) !PackVramInfo {
    var opened = try fitq_loader_common.openFitq2HeaderAndConfig(allocator, io, fitq2_path, .mistral5);
    defer opened.hdr.deinit();
    const mc = opened.mc;
    if (tp_world == 0) return error.UnsupportedTpWorld;
    const blocks_meta = try cfgm.parsePattern(allocator, mc.hybridLayerPatternSlice());
    defer allocator.free(blocks_meta);
    var n_gdp: u32 = 0;
    var n_dsa: u32 = 0;
    var n_moe: u32 = 0;
    for (blocks_meta) |bm| {
        if (bm.attn_kind == .gdp) n_gdp += 1;
        if (bm.attn_kind == .dsa) n_dsa += 1;
        if (bm.ffn_kind == .shortcut_moe) n_moe += 1;
    }

    const src = fitq_loader_common.Fitq2Source{ .head = &opened.hdr.head };
    var total_bytes: u64 = 0;
    var moe_bytes: u64 = 0;
    var vis_bytes: u64 = 0;
    for (opened.hdr.head.records) |rec| {
        if (std.mem.eql(u8, rec.role, "mtp") or std.mem.eql(u8, rec.role, "drafter")) continue;
        const raw = fitq_loader_common.headerRecordBytes(&rec);
        if (std.mem.eql(u8, rec.role, "vision") or std.mem.startsWith(u8, rec.name, "vis.") or std.mem.startsWith(u8, rec.name, "vision_encoder.")) {
            vis_bytes += std.mem.alignForward(u64, raw, 64);
            continue;
        }
        const is_exp = std.mem.eql(u8, rec.role, "experts") or std.mem.indexOf(u8, rec.name, ".experts.") != null;
        const rank_bytes: u64 = if (rec.kind == .signs or (!is_exp and isM5FitqReplicated(blocks_meta, rec.name)))
            std.mem.alignForward(u64, raw, 64)
        else
            std.mem.alignForward(u64, (raw + tp_world - 1) / tp_world, 64);
        total_bytes += rank_bytes;
        if (is_exp) moe_bytes += rank_bytes;
    }

    var max_moe_page: u64 = 0;
    if (n_moe > 0 and mc.n_routed_experts > 0) {
        const pb = try measureFitq2MoePageBytesPerLayerFromSource(allocator, &src, blocks_meta, &mc, n_moe, tp_world, 0);
        defer allocator.free(pb);
        for (pb) |p| max_moe_page = @max(max_moe_page, p);
    }

    const os_stride: u64 = std.mem.alignForward(u64, ((@as(u64, mc.moe_latent_dim) + 31) / 32) * 4, 64);
    const out_signs_reserve: u64 = @as(u64, n_moe) * @as(u64, mc.n_routed_experts) * os_stride;
    const desc_reserve: u64 = @as(u64, n_moe) * @as(u64, mc.n_routed_experts) * 2 * @sizeOf(abi.Hix2FitqDesc) +
        @as(u64, blocks_meta.len) * 16 * @sizeOf(abi.Hix2FitqDesc);
    const headroom: u64 = desc_reserve + out_signs_reserve + 64 * 1024 * 1024;
    return .{
        .mc = mc,
        .quant_mode = .fitq2,
        .has_mtp = false,
        .has_vision = false,
        .n_gdp = n_gdp,
        .n_dsa = n_dsa,
        .n_moe = n_moe,
        .weights_bytes_per_rank = std.mem.alignForward(u64, total_bytes + headroom, 4096),
        .non_moe_weights_bytes_per_rank = std.mem.alignForward(u64, (total_bytes -| moe_bytes) + headroom, 4096),
        .moe_experts_bytes_per_rank = moe_bytes,
        .max_moe_page_bytes = max_moe_page,
        .mtp_weights_bytes_per_rank = 0,
        .vis_weights_bytes = vis_bytes,
    };
}

fn findM5Rec(idx: fitq2.Index, lp_src: []const u8, lp_blk: []const u8, rel_a: []const u8, rel_b: ?[]const u8) ![]const u8 {
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    var b3: [256]u8 = undefined;
    var b4: [256]u8 = undefined;
    var b5: [256]u8 = undefined;
    var b6: [256]u8 = undefined;
    var cands: [6]?[]const u8 = .{ null, null, null, null, null, null };
    var n: usize = 0;
    cands[n] = try std.fmt.bufPrint(&b1, "{s}.{s}.weight", .{ lp_src, rel_a });
    n += 1;
    cands[n] = try std.fmt.bufPrint(&b2, "{s}.{s}", .{ lp_src, rel_a });
    n += 1;
    if (rel_b) |rb| {
        cands[n] = try std.fmt.bufPrint(&b3, "{s}.{s}.weight", .{ lp_src, rb });
        n += 1;
        cands[n] = try std.fmt.bufPrint(&b4, "{s}.{s}", .{ lp_src, rb });
        n += 1;
    }
    cands[n] = try std.fmt.bufPrint(&b5, "{s}.{s}.weight", .{ lp_blk, rel_a });
    n += 1;
    cands[n] = try std.fmt.bufPrint(&b6, "{s}.{s}", .{ lp_blk, rel_a });
    n += 1;
    return fitq_loader_common.findFirstRecordName(idx, cands[0..n]);
}

fn uploadF32AsF16(allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *Arena, vals: []const f32) !u64 {
    const tmp = try allocator.alloc(u16, vals.len);
    defer allocator.free(tmp);
    for (vals, 0..) |v, i| tmp[i] = @bitCast(@as(f16, @floatCast(v)));
    return uploadSlice(device, arena, std.mem.sliceAsBytes(tmp), 64);
}

fn loadFitq2FullF32(allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *Arena, src: *const fitq_loader_common.Fitq2Source, name: []const u8) !u64 {
    const vals = try src.decodeToF32Alloc(allocator, name);
    defer allocator.free(vals);
    return uploadSlice(device, arena, std.mem.sliceAsBytes(vals), 64);
}

fn loadFitq2FullF16(allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *Arena, src: *const fitq_loader_common.Fitq2Source, name: []const u8) !u64 {
    const vals = try src.decodeToF32Alloc(allocator, name);
    defer allocator.free(vals);
    return uploadF32AsF16(allocator, device, arena, vals);
}

fn loadFitq2RowSliceF32(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    src: *const fitq_loader_common.Fitq2Source,
    name: []const u8,
    row_start: usize,
    row_count: usize,
    row_cols: usize,
) !u64 {
    const vals = try src.decodeToF32Alloc(allocator, name);
    defer allocator.free(vals);
    const off = row_start * row_cols;
    const len = row_count * row_cols;
    if (off + len > vals.len) return error.ShapeMismatch;
    return uploadSlice(device, arena, std.mem.sliceAsBytes(vals[off..][0..len]), 64);
}

fn loadFitq2RowSliceF16(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    src: *const fitq_loader_common.Fitq2Source,
    name: []const u8,
    row_start: usize,
    row_count: usize,
    row_cols: usize,
) !u64 {
    const vals = try src.decodeToF32Alloc(allocator, name);
    defer allocator.free(vals);
    const off = row_start * row_cols;
    const len = row_count * row_cols;
    if (off + len > vals.len) return error.ShapeMismatch;
    return uploadF32AsF16(allocator, device, arena, vals[off..][0..len]);
}

fn loadFitq2F16MatRowSharded(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    src: *const fitq_loader_common.Fitq2Source,
    name: []const u8,
    rows_total: usize,
    cols: usize,
    tp_world: u32,
    tp_rank: u32,
) !types.F16Mat {
    if ((rows_total % tp_world) != 0) return error.UnsupportedTpSharding;
    const r_loc = rows_total / tp_world;
    const r0 = tp_rank * r_loc;
    const va = try loadFitq2RowSliceF16(allocator, device, arena, src, name, r0, r_loc, cols);
    return .{ .va = va, .rows = @intCast(r_loc), .cols = @intCast(cols) };
}

fn loadFitq2Linear(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    src: *const fitq_loader_common.Fitq2Source,
    sign_cache: *fitq_loader_common.SignCache,
    name: []const u8,
    rows_total: usize,
    cols_total: usize,
    tp_world: u32,
    tp_rank: u32,
    k_sharded: bool,
) !types.Mat {
    const meta = try src.lookupMeta(name);
    if (meta.rank != 2 or meta.shape[0] != rows_total or meta.shape[1] != cols_total) return error.ShapeMismatch;
    const shard: fitq_loader_common.QuantBlobShard = if (tp_world == 1)
        .full
    else if (k_sharded) blk_k: {
        if ((cols_total % tp_world) != 0) return error.UnsupportedTpSharding;
        const k_loc: u32 = @intCast(cols_total / tp_world);
        break :blk_k .{ .k_shard = .{ .k_lo = tp_rank * k_loc, .k_slice = k_loc } };
    } else blk_r: {
        if ((rows_total % tp_world) != 0) return error.UnsupportedTpSharding;
        const r_loc: u32 = @intCast(rows_total / tp_world);
        break :blk_r .{ .row_shard = .{ .row_lo = tp_rank * r_loc, .row_count = r_loc } };
    };
    if (meta.kind == .@"packed" or meta.kind == .plain8) {
        const d = try fitq_loader_common.buildSingleMatrixDesc(
            fitq_loader_common.Fitq2Source,
            allocator,
            device,
            arena,
            src,
            sign_cache,
            fitq_loader_common.v2_codec_opts,
            meta,
            shard,
            null,
        );
        const desc_va = try uploadSlice(device, arena, std.mem.asBytes(&d), 64);
        return .{ .fitq2 = .{
            .desc = d,
            .desc_va = desc_va,
            .has_out_rot = d.rot_out > 1,
        } };
    }
    if (k_sharded) {
        if ((cols_total % tp_world) != 0) return error.UnsupportedTpSharding;
        const vals = try src.decodeToF32Alloc(allocator, name);
        defer allocator.free(vals);
        const k_loc = cols_total / tp_world;
        const k0 = tp_rank * k_loc;
        const out = try allocator.alloc(u16, rows_total * k_loc);
        defer allocator.free(out);
        for (0..rows_total) |r| {
            for (0..k_loc) |c| {
                out[r * k_loc + c] = @bitCast(@as(f16, @floatCast(vals[r * cols_total + k0 + c])));
            }
        }
        return .{ .f16 = .{
            .va = try uploadSlice(device, arena, std.mem.sliceAsBytes(out), 64),
            .rows = @intCast(rows_total),
            .cols = @intCast(k_loc),
        } };
    }
    return .{ .f16 = try loadFitq2F16MatRowSharded(allocator, device, arena, src, name, rows_total, cols_total, tp_world, tp_rank) };
}

fn loadFitq2Experts(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    src: *const fitq_loader_common.Fitq2Source,
    sign_cache: *fitq_loader_common.SignCache,
    nm: M5FitqNames,
    bm: cfgm.LayerBlock,
    n_exp: usize,
    e_hid: usize,
    latent_dim: usize,
    tp_world: u32,
    tp_rank: u32,
    pager_opt: ?*expert_pager.MoeExpertPager,
    moe_layer_idx: usize,
) !types.ExpertBank {
    if ((e_hid % tp_world) != 0) return error.UnsupportedTpSharding;
    const e_hid_loc: usize = e_hid / tp_world;
    const e_hid_off: usize = tp_rank * e_hid_loc;
    const idx = src.head.index();
    const w1_shard: fitq_loader_common.QuantBlobShard = if (tp_world == 1) .full else .{ .row_shard = .{ .row_lo = @intCast(e_hid_off), .row_count = @intCast(e_hid_loc) } };
    const w2_shard: fitq_loader_common.QuantBlobShard = if (tp_world == 1) .full else .{ .k_shard = .{ .k_lo = @intCast(e_hid_off), .k_slice = @intCast(e_hid_loc) } };

    const d1_arr = try allocator.alloc(abi.Hix2FitqDesc, n_exp);
    defer allocator.free(d1_arr);
    const d2_arr = try allocator.alloc(abi.Hix2FitqDesc, n_exp);
    defer allocator.free(d2_arr);

    var w1_code_mask: u32 = 0;
    var w2_code_mask: u32 = 0;
    var w1_has_out_rot = false;
    var w2_has_out_rot = false;
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;

    const SharedExpertSignIn = struct {
        has_first: bool = false,
        rot_in: u32 = 0,
        k_lo: u32 = 0,
        k_out: u32 = 0,
        sign_in_va: u64 = 0,
        sign_in_name: ?[]const u8 = null,
        sign_in_bytes: []const u8 = &.{},

        fn checkOrRecord(
            self: *@This(),
            src_arg: *const fitq_loader_common.Fitq2Source,
            plan: *const fitq_loader_common.ResolvedMatrixPlan,
        ) !?fitq_loader_common.RecordMeta {
            if (!self.has_first) {
                self.has_first = true;
                self.rot_in = plan.rot_in;
                self.k_lo = plan.k_lo;
                self.k_out = plan.k_out;
            } else if (plan.rot_in != self.rot_in or plan.k_lo != self.k_lo or plan.k_out != self.k_out) {
                return error.UnsupportedFitqRotationBlock;
            }
            if (plan.rot_in <= 1) return null;
            const sname = plan.sign_in_name orelse return error.MissingFitqSignIn;
            const smeta = try src_arg.lookupMeta(sname);
            if (smeta.kind != .signs) return error.InvalidFitqSignIn;
            if (self.sign_in_name) |first_name| {
                const same_bits = std.mem.eql(u8, smeta.name, first_name) or std.mem.eql(u8, smeta.signs_bits_bytes, self.sign_in_bytes);
                if (!same_bits) return error.UnsupportedFitqRotationBlock;
            } else {
                self.sign_in_name = smeta.name;
                self.sign_in_bytes = smeta.signs_bits_bytes;
            }
            return smeta;
        }

        fn resolveUpload(
            self: *@This(),
            al: std.mem.Allocator,
            dev: hal.DeviceHAL,
            ar: *Arena,
            src_arg: *const fitq_loader_common.Fitq2Source,
            sc: *fitq_loader_common.SignCache,
            plan: *const fitq_loader_common.ResolvedMatrixPlan,
        ) !u64 {
            const smeta = (try self.checkOrRecord(src_arg, plan)) orelse return 0;
            if (self.sign_in_va == 0) {
                self.sign_in_va = try sc.uploadSignIn(fitq_loader_common.Fitq2Source, al, dev, ar, src_arg, smeta.name, plan.k_lo, plan.k_out, plan.rot_in, null);
            }
            return self.sign_in_va;
        }
    };

    var w1_sign_guard: SharedExpertSignIn = .{};
    var w2_sign_guard: SharedExpertSignIn = .{};

    if (pager_opt) |ep| {
        const layouts = try allocator.alloc(expert_pager.FitqExpertLayout, n_exp);
        defer allocator.free(layouts);

        const os_bytes_per_exp: usize = ((latent_dim + 31) / 32) * 4;
        const os_stride: usize = std.mem.alignForward(usize, os_bytes_per_exp, 64);
        const w2_os_host = try allocator.alloc(u8, n_exp * os_stride);
        defer allocator.free(w2_os_host);
        @memset(w2_os_host, 0);

        for (0..n_exp) |e| {
            const w1_name = try findM5ExpertRecName(idx, &b1, &b2, nm, bm, e, "w1");
            const w1_meta = try src.lookupMeta(w1_name);
            if (w1_meta.rank != 2 or w1_meta.shape[0] != e_hid or w1_meta.shape[1] != latent_dim) return error.InvalidFitqShape;
            const w1_plan = try fitq_loader_common.ResolvedMatrixPlan.resolve(w1_meta, w1_shard, fitq_loader_common.v2_codec_opts);
            const sign_in_va = try w1_sign_guard.resolveUpload(allocator, device, arena, src, sign_cache, &w1_plan);
            if (w1_plan.rot_out > 1) w1_has_out_rot = true;
            d1_arr[e] = .{
                .qdata_va = 0,
                .eff_scale_va = 0,
                .sign_in_va = sign_in_va,
                .out_signs_va = 0,
                .r_total = w1_plan.r_out,
                .k_cols = w1_plan.k_out,
                .code = w1_plan.code_id,
                .rot_in = w1_plan.rot_in,
                .rot_out = w1_plan.rot_out,
                .flags = w1_plan.flags,
                .pad = .{ w1_plan.unit_bits, 0 },
            };
            w1_code_mask |= @as(u32, 1) << @intCast(w1_plan.code_id);
            layouts[e].w13 = w1_plan.toPagerLayout(sign_in_va, 0, true);

            const w2_name = try findM5ExpertRecName(idx, &b1, &b2, nm, bm, e, "w2");
            const w2_meta = try src.lookupMeta(w2_name);
            if (w2_meta.rank != 2 or w2_meta.shape[0] != latent_dim or w2_meta.shape[1] != e_hid) return error.InvalidFitqShape;
            const w2_plan = try fitq_loader_common.ResolvedMatrixPlan.resolve(w2_meta, w2_shard, fitq_loader_common.v2_codec_opts);
            const w2_sign_in_va = try w2_sign_guard.resolveUpload(allocator, device, arena, src, sign_cache, &w2_plan);
            if (w2_plan.rot_out > 1) {
                w2_has_out_rot = true;
                try w2_plan.copyOutSignsBytes(allocator, w2_os_host[e * os_stride ..][0..os_bytes_per_exp]);
            }
            d2_arr[e] = .{
                .qdata_va = 0,
                .eff_scale_va = 0,
                .sign_in_va = w2_sign_in_va,
                .out_signs_va = 0,
                .r_total = w2_plan.r_out,
                .k_cols = w2_plan.k_out,
                .code = w2_plan.code_id,
                .rot_in = w2_plan.rot_in,
                .rot_out = w2_plan.rot_out,
                .flags = w2_plan.flags,
                .pad = .{ w2_plan.unit_bits, 0 },
            };
            w2_code_mask |= @as(u32, 1) << @intCast(w2_plan.code_id);
            layouts[e].w2 = w2_plan.toPagerLayout(w2_sign_in_va, 0, false);
        }

        if (w2_has_out_rot) {
            const w2_os_sl = try arena.allocUpload(device, w2_os_host, 64);
            for (0..n_exp) |e| {
                if (d2_arr[e].rot_out > 1) {
                    const os_va = w2_os_sl.va + @as(u64, e) * os_stride;
                    d2_arr[e].out_signs_va = os_va;
                    layouts[e].w2.fixed_out_signs_va = os_va;
                    layouts[e].w2.out_signs_len = 0;
                }
            }
        }

        const w1_descs_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(d1_arr), 64);
        const w2_descs_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(d2_arr), 64);
        const M5CopyCtx = struct {
            allocator: std.mem.Allocator,
            src: *const fitq_loader_common.Fitq2Source,
            nm: M5FitqNames,
            bm: cfgm.LayerBlock,
            w1_shard: fitq_loader_common.QuantBlobShard,
            w2_shard: fitq_loader_common.QuantBlobShard,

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
                var lb1: [256]u8 = undefined;
                var lb2: [256]u8 = undefined;
                const ename = if (is_w13)
                    try findM5ExpertRecName(self.src.head.index(), &lb1, &lb2, self.nm, self.bm, eid, "w1")
                else
                    try findM5ExpertRecName(self.src.head.index(), &lb1, &lb2, self.nm, self.bm, eid, "w2");
                const meta = try self.src.lookupMeta(ename);
                const shard = if (is_w13) self.w1_shard else self.w2_shard;
                const plan = try fitq_loader_common.ResolvedMatrixPlan.resolve(meta, shard, fitq_loader_common.v2_codec_opts);
                if (plan.needs_reencode_plain8) {
                    const full_f32 = try self.src.decodeToF32Alloc(self.allocator, meta.name);
                    defer self.allocator.free(full_f32);
                    plan.encodeF32SliceToPlain8Buffers(full_f32, qdata_dst, eff_scale_dst);
                    return;
                }
                try plan.fillEffScaleBytes(eff_scale_dst);
                if (plan.rot_in > 1 and sign_in_dst.len > 0) {
                    const sname = plan.sign_in_name orelse return error.MissingFitqSignIn;
                    const smeta = try self.src.lookupMeta(sname);
                    if (smeta.kind != .signs) return error.InvalidFitqSignIn;
                    const sliced = try fitq_loader_common.sliceSignBitsBytes(self.allocator, smeta.signs_bits_bytes, &.{.{ .row_start = plan.k_lo, .row_count = plan.k_out }});
                    defer self.allocator.free(sliced);
                    const sbytes = std.mem.sliceAsBytes(sliced);
                    if (sbytes.len != sign_in_dst.len) return error.InvalidFitqSigns;
                    @memcpy(sign_in_dst, sbytes);
                }
                try plan.copyOutSignsBytes(self.allocator, out_signs_dst);
                try plan.copyQdataBytes(qdata_dst);
            }
        };
        const copy_ctx = M5CopyCtx{
            .allocator = allocator,
            .src = src,
            .nm = nm,
            .bm = bm,
            .w1_shard = w1_shard,
            .w2_shard = w2_shard,
        };
        try ep.stageLayerFitq(moe_layer_idx, .{
            .experts = layouts,
            .copy_ctx = &copy_ctx,
            .copy_fn = M5CopyCtx.copy,
        });
        ep.attachLayerDescTables(moe_layer_idx, arena.buf, w1_descs_sl.offset, arena.buf, w2_descs_sl.offset);

        return .{ .fitq2 = .{
            .w1_descs_va = w1_descs_sl.va,
            .w2_descs_va = w2_descs_sl.va,
            .w1_desc0 = d1_arr[0],
            .w2_desc0 = d2_arr[0],
            .n_experts = @intCast(n_exp),
            .w1_rows_local = @intCast(e_hid_loc),
            .w1_cols = @intCast(latent_dim),
            .w2_rows = @intCast(latent_dim),
            .w2_cols_local = @intCast(e_hid_loc),
            .w2_col_off = @intCast(e_hid_off),
            .w1_code_mask = w1_code_mask,
            .w2_code_mask = w2_code_mask,
            .w1_has_out_rot = w1_has_out_rot,
            .w2_has_out_rot = w2_has_out_rot,
            .w2_out_signs_resident = w2_has_out_rot,
        } };
    }

    for (0..n_exp) |e| {
        const w1_name = try findM5ExpertRecName(idx, &b1, &b2, nm, bm, e, "w1");
        const w1_meta = try src.lookupMeta(w1_name);
        if (w1_meta.rank != 2 or w1_meta.shape[0] != e_hid or w1_meta.shape[1] != latent_dim) return error.InvalidFitqShape;
        const w1_plan = try fitq_loader_common.ResolvedMatrixPlan.resolve(w1_meta, w1_shard, fitq_loader_common.v2_codec_opts);
        _ = try w1_sign_guard.checkOrRecord(src, &w1_plan);
        d1_arr[e] = try fitq_loader_common.buildSingleMatrixDesc(fitq_loader_common.Fitq2Source, allocator, device, arena, src, sign_cache, fitq_loader_common.v2_codec_opts, w1_meta, w1_shard, null);
        w1_code_mask |= @as(u32, 1) << @intCast(d1_arr[e].code);
        if (d1_arr[e].rot_out > 1) w1_has_out_rot = true;

        const w2_name = try findM5ExpertRecName(idx, &b1, &b2, nm, bm, e, "w2");
        const w2_meta = try src.lookupMeta(w2_name);
        if (w2_meta.rank != 2 or w2_meta.shape[0] != latent_dim or w2_meta.shape[1] != e_hid) return error.InvalidFitqShape;
        const w2_plan = try fitq_loader_common.ResolvedMatrixPlan.resolve(w2_meta, w2_shard, fitq_loader_common.v2_codec_opts);
        _ = try w2_sign_guard.checkOrRecord(src, &w2_plan);
        d2_arr[e] = try fitq_loader_common.buildSingleMatrixDesc(fitq_loader_common.Fitq2Source, allocator, device, arena, src, sign_cache, fitq_loader_common.v2_codec_opts, w2_meta, w2_shard, null);
        w2_code_mask |= @as(u32, 1) << @intCast(d2_arr[e].code);
        if (d2_arr[e].rot_out > 1) w2_has_out_rot = true;
    }

    const w1_descs_va = try uploadSlice(device, arena, std.mem.sliceAsBytes(d1_arr), 64);
    const w2_descs_va = try uploadSlice(device, arena, std.mem.sliceAsBytes(d2_arr), 64);
    return .{ .fitq2 = .{
        .w1_descs_va = w1_descs_va,
        .w2_descs_va = w2_descs_va,
        .w1_desc0 = d1_arr[0],
        .w2_desc0 = d2_arr[0],
        .n_experts = @intCast(n_exp),
        .w1_rows_local = @intCast(e_hid_loc),
        .w1_cols = @intCast(latent_dim),
        .w2_rows = @intCast(latent_dim),
        .w2_cols_local = @intCast(e_hid_loc),
        .w2_col_off = @intCast(e_hid_off),
        .w1_code_mask = w1_code_mask,
        .w2_code_mask = w2_code_mask,
        .w1_has_out_rot = w1_has_out_rot,
        .w2_has_out_rot = w2_has_out_rot,
        .w2_out_signs_resident = w2_has_out_rot,
    } };
}

pub fn loadWeightsFromFitq2Ex(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    arena: *Arena,
    fitq2_path: []const u8,
    tp_world: u32,
    tp_rank: u32,
    offload_cfg_opt: ?expert_pager.MoeOffloadConfig,
    q_copy_opt: ?hal.QueueHandle,
) !types.Weights {
    tp_policy.validateTpWorld(tp_world) catch return error.UnsupportedTpWorld;
    if (tp_rank >= tp_world) return error.InvalidTpRank;

    const opened = try fitq_loader_common.openFitq2ContainerAndConfig(
        allocator,
        io,
        fitq2_path,
        .mistral5,
        !fitq_loader_common.skipVerifySha256Env(),
    );
    var c = opened.c;
    defer c.close();
    const mc = opened.mc;
    const src = fitq_loader_common.Fitq2Source{ .head = &c.head, .c_opt = &c, .dir_path = opened.dir_path };
    const idx = c.index();
    const nm = M5FitqNames.fromSource(&src);

    var sign_cache = fitq_loader_common.SignCache.init(allocator);
    defer sign_cache.deinit();

    const blocks_meta = try cfgm.parsePattern(allocator, mc.hybridLayerPatternSlice());
    errdefer allocator.free(blocks_meta);
    const blocks = try allocator.alloc(types.BlockWeights, blocks_meta.len);
    errdefer allocator.free(blocks);

    const H: usize = mc.hidden_size;
    const V: usize = mc.vocab_size;
    if ((V % tp_world) != 0) return error.UnsupportedTpSharding;
    const vocab_local: u32 = @intCast(V / tp_world);
    const vocab_start: u32 = tp_rank * vocab_local;

    const emb_name = try fitq_loader_common.findFirstRecordName(idx, &.{
        nm.embedding,
        "tok_embeddings.weight",
        "tok_embeddings",
        "model.embed_tokens.weight",
        "tok_embeddings.f16",
    });
    const emb_meta = try src.lookupMeta(emb_name);
    var tok_emb_f16: ?types.F16Mat = null;
    var tok_emb_i8: ?types.RowI8Emb = null;
    if (emb_meta.direct_u8) |du8| {
        const row_off: usize = vocab_start;
        const row_cnt: usize = vocab_local;
        const sc_b: usize = if (du8.scale_is_f32) 4 else 2;
        const sliced_view: fitq_loader_common.DirectU8View = .{
            .u8_bytes = du8.u8_bytes[row_off * H ..][0 .. row_cnt * H],
            .scale_bytes = du8.scale_bytes[row_off * sc_b ..][0 .. row_cnt * sc_b],
            .scale_is_f32 = du8.scale_is_f32,
        };
        const i8_buf = try allocator.alloc(u8, row_cnt * H);
        defer allocator.free(i8_buf);
        const sc_buf = try allocator.alloc(u16, row_cnt);
        defer allocator.free(sc_buf);
        fitq_loader_common.fillU8AndF16ScaleFromDirect(sliced_view, row_cnt, H, i8_buf, sc_buf);
        tok_emb_i8 = .{
            .row_i8_va = try uploadSlice(device, arena, i8_buf, 64),
            .row_scale_va = try uploadSlice(device, arena, std.mem.sliceAsBytes(sc_buf), 64),
            .rows = vocab_local,
            .cols = @intCast(H),
        };
    } else {
        tok_emb_f16 = try loadFitq2F16MatRowSharded(allocator, device, arena, &src, emb_name, V, H, tp_world, tp_rank);
    }

    const readout_name = try fitq_loader_common.findFirstRecordName(idx, &.{
        "wide_residual_readout.read_logit",
        "wide_readout.read_logit.f32",
    });
    const readout_va = try loadFitq2FullF32(allocator, device, arena, &src, readout_name);
    const final_norm_name = try fitq_loader_common.findFirstRecordName(idx, &.{
        "norm.weight",
        "norm",
        "model.norm.weight",
        "final_norm.f16",
    });
    const final_norm_va = try loadFitq2FullF16(allocator, device, arena, &src, final_norm_name);

    const head_name = try fitq_loader_common.findFirstRecordName(idx, &.{
        nm.head,
        "output.weight",
        "output",
        "lm_head.weight",
        "output.f16",
    });
    var out_local: ?types.F16Mat = null;
    var out_fitq2: ?types.FitqMat = null;
    const head_mat = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, head_name, V, H, tp_world, tp_rank, false);
    switch (head_mat) {
        .fitq2 => |fm| out_fitq2 = fm,
        .f16 => |f16m| out_local = f16m,
        .hi2v6 => unreachable,
    }

    var n_moe_cfg: usize = 0;
    for (blocks_meta) |bm| {
        if (bm.ffn_kind == .shortcut_moe) n_moe_cfg += 1;
    }

    var ep_opt: ?expert_pager.MoeExpertPager = null;
    errdefer if (ep_opt) |*ep| ep.deinit();
    if (offload_cfg_opt) |ocfg| {
        const want_pager = (ocfg.vram_budget_mb > 0 or ocfg.vram_slots_per_layer > 0 or ocfg.vram_slots_total > 0);
        if (want_pager and n_moe_cfg > 0) {
            const pb_per_layer = try measureFitq2MoePageBytesPerLayerFromSource(allocator, &src, blocks_meta, &mc, n_moe_cfg, tp_world, tp_rank);
            defer allocator.free(pb_per_layer);
            var cfg_eff = ocfg;
            cfg_eff.min_slots_per_layer = @max(ocfg.min_slots_per_layer, mc.num_experts_per_tok);
            ep_opt = try expert_pager.MoeExpertPager.initStaged(
                allocator,
                device,
                q_copy_opt,
                n_moe_cfg,
                mc.n_routed_experts,
                pb_per_layer,
                cfg_eff,
            );
        }
    }
    const pager_ptr: ?*expert_pager.MoeExpertPager = if (ep_opt != null) &(ep_opt.?) else null;

    var n_gdp: u32 = 0;
    var n_dsa: u32 = 0;
    var n_moe: u32 = 0;
    var pfx1_buf: [96]u8 = undefined;
    var pfx2_buf: [64]u8 = undefined;

    for (blocks_meta, 0..) |bm, b_idx| {
        const lp_src = try nm.formatLayerPrefix(&pfx1_buf, bm.src_layer_index);
        const lp_blk = try std.fmt.bufPrint(&pfx2_buf, "blk.{d}", .{bm.block_index});
        var bw = types.BlockWeights{
            .block_index = bm.block_index,
            .src_layer_index = bm.src_layer_index,
            .attn_kind = bm.attn_kind,
            .ffn_kind = bm.ffn_kind,
            .gdp_idx = bm.gdp_idx,
            .dsa_idx = bm.dsa_idx,
            .moe_idx = bm.moe_idx,
        };

        switch (bm.attn_kind) {
            .gdp => {
                n_gdp += 1;
                const n_h: usize = mc.gdp_n_v_heads;
                if ((n_h % tp_world) != 0) return error.UnsupportedTpSharding;
                const h_loc = n_h / tp_world;
                const h_off = tp_rank * h_loc;
                const dqk: usize = mc.gdp_qk_head_dim;
                const dv: usize = mc.gdp_v_head_dim;
                const nhh: usize = mc.gdp_num_householder;
                const conv_k: usize = mc.gdp_conv_kernel_size;

                bw.gdp = .{
                    .attn_norm_va = try loadFitq2FullF16(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention_norm", "attn_norm")),
                    .conn_read_va = try loadFitq2FullF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention_connection.reader.read_logit", "attn_conn.read.f32")),
                    .conn_ret_va = try loadFitq2FullF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention_connection.writer.discount.retention_logit", "attn_conn.ret.f32")),
                    .conn_write_va = try loadFitq2FullF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention_connection.writer.write_logit", "attn_conn.write.f32")),
                    .wq = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "attention.wq", "attn.wq"), n_h * dqk, H, tp_world, tp_rank, false),
                    .wk = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "attention.wk", "attn.wk"), n_h * nhh * dqk, H, tp_world, tp_rank, false),
                    .wv = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "attention.wv", "attn.wv"), n_h * nhh * dv, H, tp_world, tp_rank, false),
                    .wo_gate = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "attention.wo_gate", "attn.wo_gate"), n_h * dv, H, tp_world, tp_rank, false),
                    .wo = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "attention.wo", "attn.wo"), H, n_h * dv, tp_world, tp_rank, true),
                    .w_decay = try loadFitq2F16MatRowSharded(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention.w_decay", "attn.w_decay"), n_h, H, tp_world, tp_rank),
                    .w_beta = try loadFitq2F16MatRowSharded(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention.w_beta", "attn.w_beta"), n_h * nhh, H, tp_world, tp_rank),
                    .q_conv1d_va = try loadFitq2RowSliceF16(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention.q_conv1d", "attn.q_conv1d"), h_off * dqk, h_loc * dqk, conv_k),
                    .k_conv1d_va = try loadFitq2RowSliceF16(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention.k_conv1d", "attn.k_conv1d"), h_off * nhh * dqk, h_loc * nhh * dqk, conv_k),
                    .v_conv1d_va = try loadFitq2RowSliceF16(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention.v_conv1d", "attn.v_conv1d"), h_off * nhh * dv, h_loc * nhh * dv, conv_k),
                    .a_log_va = try loadFitq2RowSliceF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention.decay.A_log", "attn.a_log.f32"), h_off, h_loc, 1),
                    .dt_bias_va = try loadFitq2RowSliceF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention.decay.dt_bias", "attn.dt_bias.f32"), h_off, h_loc, 1),
                    .o_norm_va = try loadFitq2RowSliceF16(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention.o_norm", "attn.o_norm"), h_off * dv, h_loc * dv, 1),
                    .n_heads_local = @intCast(h_loc),
                    .wo_col_off = @intCast(h_off * dv),
                };
            },
            .dsa => {
                n_dsa += 1;
                const n_q: usize = mc.num_attention_heads;
                const n_kv: usize = mc.num_key_value_heads;
                const hd: usize = mc.head_dim;
                const idx_nh: usize = mc.dsa_n_heads;
                const idx_hd: usize = mc.dsa_head_dim;
                if ((n_q % tp_world) != 0) return error.UnsupportedTpSharding;
                const n_q_loc = n_q / tp_world;

                bw.dsa = .{
                    .attn_norm_va = try loadFitq2FullF16(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention_norm", "attn_norm")),
                    .conn_read_va = try loadFitq2FullF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention_connection.reader.read_logit", "attn_conn.read.f32")),
                    .conn_ret_va = try loadFitq2FullF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention_connection.writer.discount.retention_logit", "attn_conn.ret.f32")),
                    .conn_write_va = try loadFitq2FullF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention_connection.writer.write_logit", "attn_conn.write.f32")),
                    .wq = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "attention.wq", "attn.wq"), n_q * hd, H, tp_world, tp_rank, false),
                    .wk = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "attention.wk", "attn.wk"), n_kv * hd, H, 1, 0, false),
                    .wv = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "attention.wv", "attn.wv"), n_kv * hd, H, 1, 0, false),
                    .wo = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "attention.wo", "attn.wo"), H, n_q * hd, tp_world, tp_rank, true),
                    .idx_wq_b = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "attention.indexer.wq_b", "idx.wq_b"), idx_nh * idx_hd, H, 1, 0, false),
                    .idx_wk = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "attention.indexer.wk", "idx.wk"), idx_hd, H, 1, 0, false),
                    .idx_q_norm_w_va = try loadFitq2FullF16(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention.indexer.q_input_norm.weight", "idx.q_norm_w.f16")),
                    .idx_q_norm_b_va = try loadFitq2FullF16(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention.indexer.q_input_norm.bias", "idx.q_norm_b.f16")),
                    .idx_k_norm_w_va = try loadFitq2FullF16(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention.indexer.k_norm.weight", "idx.k_norm_w.f16")),
                    .idx_k_norm_b_va = try loadFitq2FullF16(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention.indexer.k_norm.bias", "idx.k_norm_b.f16")),
                    .idx_weights_proj = try loadFitq2F16MatRowSharded(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "attention.indexer.weights_proj", "idx.weights_proj"), idx_nh, H, 1, 0),
                    .n_q_local = @intCast(n_q_loc),
                    .wo_col_off = @intCast(tp_rank * n_q_loc * hd),
                };
            },
            .none => {},
        }

        switch (bm.ffn_kind) {
            .dense => {
                const d_dense: usize = mc.d_rel;
                if ((d_dense % tp_world) != 0) return error.UnsupportedTpSharding;
                const inter_loc = d_dense / tp_world;
                bw.dense = .{
                    .ffn_norm_va = try loadFitq2FullF16(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "ffn_norm", "ffn_norm.f16")),
                    .conn_read_va = try loadFitq2FullF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "ffn_connection.reader.read_logit", "ffn_conn.read.f32")),
                    .conn_ret_va = try loadFitq2FullF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "ffn_connection.writer.discount.retention_logit", "ffn_conn.ret.f32")),
                    .conn_write_va = try loadFitq2FullF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "ffn_connection.writer.write_logit", "ffn_conn.write.f32")),
                    .w1 = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "ffn.ffn.w1", "ffn.w1"), d_dense, H, tp_world, tp_rank, false),
                    .w2 = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "ffn.ffn.w2", "ffn.w2"), H, d_dense, tp_world, tp_rank, true),
                    .inter_local = @intCast(inter_loc),
                    .w2_col_off = @intCast(tp_rank * inter_loc),
                };
            },
            .shortcut_moe => {
                const n_exp: usize = mc.n_routed_experts;
                const e_hid: usize = mc.intermediate_size;
                const e_sh: usize = mc.shared_expert_intermediate_size;
                const l_lat: usize = mc.moe_latent_dim;
                if ((e_sh % tp_world) != 0) return error.UnsupportedTpSharding;
                const sh_loc = e_sh / tp_world;
                bw.moe = .{
                    .ffn_norm_va = try loadFitq2FullF16(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "ffn_norm", "ffn_norm.f16")),
                    .conn_read_va = try loadFitq2FullF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "ffn_connection.reader.read_logit", "ffn_conn.read.f32")),
                    .conn_ret_va = try loadFitq2FullF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "ffn_connection.writer.discount.retention_logit", "ffn_conn.ret.f32")),
                    .conn_write_va = try loadFitq2FullF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "ffn_connection.writer.write_logit", "ffn_conn.write.f32")),
                    .shortcut_read_va = try loadFitq2FullF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "shortcut_moe_reader.read_logit", "shortcut_read.f32")),
                    .shortcut_norm_va = try loadFitq2FullF16(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "shortcut_moe_pre_norm", "shortcut_norm")),
                    .gate = try loadFitq2F16MatRowSharded(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "gate", "gate.f16"), n_exp, H, 1, 0),
                    .router_biases_va = try loadFitq2FullF32(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "router_biases", "router_biases.f32")),
                    .shared_w1 = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "shared_experts.w1", "shared.w1"), e_sh, H, tp_world, tp_rank, false),
                    .shared_w2 = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "shared_experts.w2", "shared.w2"), H, e_sh, tp_world, tp_rank, true),
                    .routed_down = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "routed_expert_down_proj", "routed_down"), l_lat, H, 1, 0, false),
                    .routed_norm_va = try loadFitq2FullF16(allocator, device, arena, &src, try findM5Rec(idx, lp_src, lp_blk, "routed_expert_norm", "routed_norm")),
                    .routed_up = try loadFitq2Linear(allocator, device, arena, &src, &sign_cache, try findM5Rec(idx, lp_src, lp_blk, "routed_expert_up_proj", "routed_up"), H, l_lat, 1, 0, false),
                    .experts = try loadFitq2Experts(allocator, device, arena, &src, &sign_cache, nm, bm, n_exp, e_hid, l_lat, tp_world, tp_rank, pager_ptr, n_moe),
                    .shared_inter_local = @intCast(sh_loc),
                    .shared_w2_col_off = @intCast(tp_rank * sh_loc),
                };
                n_moe += 1;
            },
            .none => {},
        }
        blocks[b_idx] = bw;
    }

    return .{
        .mc = mc,
        .quant_mode = .fitq2,
        .blocks_meta = blocks_meta,
        .blocks = blocks,
        .tok_embeddings = tok_emb_f16,
        .tok_embeddings_i8 = tok_emb_i8,
        .wide_readout_logit_va = readout_va,
        .final_norm_va = final_norm_va,
        .output_local = out_local,
        .output_fitq2 = out_fitq2,
        .vocab_lm_head = null,
        .vocab_start = vocab_start,
        .vocab_local = vocab_local,
        .expert_pager = ep_opt,
        .mtp = null,
        .vision = null,
        .n_gdp = n_gdp,
        .n_dsa = n_dsa,
        .n_moe = n_moe,
        .tp_world = tp_world,
        .tp_rank = tp_rank,
        .hi2_col_seed = mc.hi2_col_seed,
    };
}

test "packMistral5ToPath + readPackVramInfo supports Option C4 row_i8 emb, HIX2VHB1 head, cid2/cid5 experts, and cid2 MTP" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const st = @import("../../loader/safetensors.zig");
    const st_dir = @import("../../loader/safetensors_dir.zig");
    const pack_mod = @import("pack.zig");

    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();

    const dir_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp_dir.sub_path});
    defer allocator.free(dir_path);
    try std.Io.Dir.cwd().createDirPath(io, dir_path);

    const params_json =
        \\{
        \\  "dim": 128,
        \\  "n_layers": 2,
        \\  "head_dim": 64,
        \\  "hidden_dim": 256,
        \\  "n_heads": 4,
        \\  "n_kv_heads": 1,
        \\  "vocab_size": 32,
        \\  "hybrid_layer_pattern": "-*E",
        \\  "squared_relu_tanh_clamp_scale": 16.0,
        \\  "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "dsa": {"topk": 16, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6},
        \\  "moe": {"num_experts": 4, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": 128, "expert_latent_dim": 128},
        \\  "quantization_config": {
        \\    "quant_method": "hi2",
        \\    "version": "6.1",
        \\    "rot_in": 128,
        \\    "blk_k": 128
        \\  },
        \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}}
        \\}
    ;
    const mc = try model_config.parseConfigJson(allocator, params_json);

    const SynthTensor = struct {
        name: []const u8,
        dtype_str: []const u8,
        shape: [4]usize = .{ 0, 0, 0, 0 },
        n_dims: usize = 0,
        data: []u8,
    };
    var tensors = std.ArrayList(SynthTensor).empty;
    defer {
        for (tensors.items) |t| allocator.free(t.data);
        tensors.deinit(allocator);
    }
    const helper = struct {
        fn makeShape(shp: []const usize) struct { arr: [4]usize, n: usize } {
            var arr: [4]usize = .{ 0, 0, 0, 0 };
            for (shp, 0..) |d, i| arr[i] = d;
            return .{ .arr = arr, .n = shp.len };
        }
        fn addVal(al: std.mem.Allocator, list: *std.ArrayList(SynthTensor), name: []const u8, dt: st.DType, shp: []const usize, fill_u8: u8) !void {
            var n: usize = 1;
            for (shp) |d| n *= d;
            const buf = try al.alloc(u8, n * dt.byteSize());
            @memset(buf, fill_u8);
            const dstr: []const u8 = switch (dt) {
                .bf16 => "BF16",
                .f16 => "F16",
                .f32 => "F32",
                .u8 => "U8",
                .i8 => "I8",
                .u32 => "U32",
                else => return error.UnsupportedDType,
            };
            const ms = makeShape(shp);
            try list.append(al, .{ .name = name, .dtype_str = dstr, .shape = ms.arr, .n_dims = ms.n, .data = buf });
        }
        fn addOneF16(al: std.mem.Allocator, list: *std.ArrayList(SynthTensor), name: []const u8, shp: []const usize) !void {
            var n: usize = 1;
            for (shp) |d| n *= d;
            const buf = try al.alloc(u8, n * 2);
            for (0..n) |i| std.mem.writeInt(u16, buf[i * 2 ..][0..2], 0x3C00, .little);
            const ms = makeShape(shp);
            try list.append(al, .{ .name = name, .dtype_str = "F16", .shape = ms.arr, .n_dims = ms.n, .data = buf });
        }
    };
    var owned_names = std.ArrayList([]const u8).empty;
    defer {
        for (owned_names.items) |n| allocator.free(n);
        owned_names.deinit(allocator);
    }
    const trackAddHi2 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensor), names: *std.ArrayList([]const u8), prefix: []const u8, rows: usize, cols: usize, cid: u8) !void {
            const spec = try hi2_v6.codeSpec(cid);
            const n_rt = rows / 16;
            const n_kt = cols / 16;
            const n_tiles = n_rt * n_kt;
            const n_words_tot = n_tiles * spec.n_words;
            const n1 = try std.fmt.allocPrint(al, "{s}.hi2v6_codes", .{prefix});
            try names.append(al, n1);
            try helper.addVal(al, list, n1, .u32, &.{n_words_tot}, 0);
            const n2 = try std.fmt.allocPrint(al, "{s}.hi2v6_tile_code_id", .{prefix});
            try names.append(al, n2);
            try helper.addVal(al, list, n2, .u8, &.{n_rt}, cid);
            const n3 = try std.fmt.allocPrint(al, "{s}.hi2v6_row_scale", .{prefix});
            try names.append(al, n3);
            try helper.addOneF16(al, list, n3, &.{rows});
            const n4 = try std.fmt.allocPrint(al, "{s}.hi2v6_blk_scale", .{prefix});
            try names.append(al, n4);
            try helper.addOneF16(al, list, n4, &.{ rows, cols / 128 });
        }
    }.go;

    // Option C4 row_i8 embeddings
    try helper.addVal(allocator, &tensors, "tok_embeddings.hi2v5_row_i8", .i8, &.{ 32, 128 }, 7);
    try helper.addOneF16(allocator, &tensors, "tok_embeddings.hi2v5_row_scale", &.{32});
    try helper.addVal(allocator, &tensors, "wide_residual_readout.read_logit", .f32, &.{3}, 0);
    try helper.addVal(allocator, &tensors, "norm.weight", .bf16, &.{128}, 0);

    // Mixed plain6 (row 0..15) + plain8 (row 16..31) output HIX2VHB1 head with row_ids
    {
        const n_kt: usize = 128 / 16; // 8
        const words_p6 = 48 * n_kt;
        const words_p8 = 64 * n_kt;
        try helper.addVal(allocator, &tensors, "output.hi2v6_codes", .u32, &.{words_p6 + words_p8}, 0);
        const tc_buf = try allocator.alloc(u8, 2);
        tc_buf[0] = 22; // plain6
        tc_buf[1] = 23; // plain8
        try tensors.append(allocator, .{ .name = "output.hi2v6_tile_code_id", .dtype_str = "U8", .shape = .{ 2, 0, 0, 0 }, .n_dims = 1, .data = tc_buf });
        try helper.addOneF16(allocator, &tensors, "output.hi2v6_row_scale", &.{32});
        try helper.addOneF16(allocator, &tensors, "output.hi2v6_blk_scale", &.{ 32, 1 });
        const ids_buf = try allocator.alloc(u8, 32 * 4);
        for (0..32) |ri| std.mem.writeInt(u32, ids_buf[ri * 4 ..][0..4], @intCast(ri), .little);
        try tensors.append(allocator, .{ .name = "output.hi2v6_row_ids", .dtype_str = "U32", .shape = .{ 32, 0, 0, 0 }, .n_dims = 1, .data = ids_buf });
    }

    // Block 0 ('-'): dense FFN at layers.0 (cid=23)
    try helper.addVal(allocator, &tensors, "layers.0.ffn_norm.weight", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "layers.0.ffn_connection.reader.read_logit", .f32, &.{3}, 0);
    try helper.addVal(allocator, &tensors, "layers.0.ffn_connection.writer.discount.retention_logit", .f32, &.{3}, 0);
    try helper.addVal(allocator, &tensors, "layers.0.ffn_connection.writer.write_logit", .f32, &.{3}, 0);
    try trackAddHi2(allocator, &tensors, &owned_names, "layers.0.ffn.ffn.w1", 256, 128, 23);
    try trackAddHi2(allocator, &tensors, &owned_names, "layers.0.ffn.ffn.w2", 128, 256, 23);

    // Block 1 ('*E'): DSA + Shortcut MoE at layers.1 (cid=5 w1, cid=2 w2)
    try helper.addVal(allocator, &tensors, "layers.1.attention_norm.weight", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "layers.1.attention_connection.reader.read_logit", .f32, &.{3}, 0);
    try helper.addVal(allocator, &tensors, "layers.1.attention_connection.writer.discount.retention_logit", .f32, &.{3}, 0);
    try helper.addVal(allocator, &tensors, "layers.1.attention_connection.writer.write_logit", .f32, &.{3}, 0);
    try trackAddHi2(allocator, &tensors, &owned_names, "layers.1.attention.wq", 256, 128, 23);
    try trackAddHi2(allocator, &tensors, &owned_names, "layers.1.attention.wk", 64, 128, 23);
    try trackAddHi2(allocator, &tensors, &owned_names, "layers.1.attention.wv", 64, 128, 23);
    try trackAddHi2(allocator, &tensors, &owned_names, "layers.1.attention.wo", 128, 256, 23);
    try trackAddHi2(allocator, &tensors, &owned_names, "layers.1.attention.indexer.wq_b", 64, 128, 23);
    try trackAddHi2(allocator, &tensors, &owned_names, "layers.1.attention.indexer.wk", 32, 128, 23);
    try helper.addVal(allocator, &tensors, "layers.1.attention.indexer.q_input_norm.weight", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "layers.1.attention.indexer.q_input_norm.bias", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "layers.1.attention.indexer.k_norm.weight", .bf16, &.{32}, 0);
    try helper.addVal(allocator, &tensors, "layers.1.attention.indexer.k_norm.bias", .bf16, &.{32}, 0);
    try helper.addVal(allocator, &tensors, "layers.1.attention.indexer.weights_proj.weight", .bf16, &.{ 2, 128 }, 0);
    try helper.addVal(allocator, &tensors, "layers.1.ffn_norm.weight", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "layers.1.ffn_connection.reader.read_logit", .f32, &.{3}, 0);
    try helper.addVal(allocator, &tensors, "layers.1.ffn_connection.writer.discount.retention_logit", .f32, &.{3}, 0);
    try helper.addVal(allocator, &tensors, "layers.1.ffn_connection.writer.write_logit", .f32, &.{3}, 0);
    try helper.addVal(allocator, &tensors, "layers.1.shortcut_moe_reader.read_logit", .f32, &.{3}, 0);
    try helper.addVal(allocator, &tensors, "layers.1.shortcut_moe_pre_norm.weight", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "layers.1.gate.weight", .bf16, &.{ 4, 128 }, 0);
    try helper.addVal(allocator, &tensors, "layers.1.router_biases", .f32, &.{4}, 0);
    try trackAddHi2(allocator, &tensors, &owned_names, "layers.1.shared_experts.w1", 128, 128, 23);
    try trackAddHi2(allocator, &tensors, &owned_names, "layers.1.shared_experts.w2", 128, 128, 23);
    try trackAddHi2(allocator, &tensors, &owned_names, "layers.1.routed_expert_down_proj", 128, 128, 23);
    try helper.addVal(allocator, &tensors, "layers.1.routed_expert_norm.weight", .bf16, &.{128}, 0);
    try trackAddHi2(allocator, &tensors, &owned_names, "layers.1.routed_expert_up_proj", 128, 128, 23);
    for (0..4) |ei| {
        const w1_p = try std.fmt.allocPrint(allocator, "layers.1.experts.{d}.w1", .{ei});
        defer allocator.free(w1_p);
        try trackAddHi2(allocator, &tensors, &owned_names, w1_p, 128, 128, 5); // cid=5 (2.75 bpw)
        const w2_p = try std.fmt.allocPrint(allocator, "layers.1.experts.{d}.w2", .{ei});
        defer allocator.free(w2_p);
        try trackAddHi2(allocator, &tensors, &owned_names, w2_p, 128, 128, 2); // cid=2 (2.5 bpw)
    }

    // MTP layer with HI2 v6.2 experts (cid=2)
    try helper.addVal(allocator, &tensors, "mtp_norm_h.weight", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "mtp_norm_e.weight", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "mtp_linear.weight", .bf16, &.{ 128, 256 }, 0);
    try helper.addVal(allocator, &tensors, "mtp_norm.weight", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.attention_norm.weight", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.attention.wq.weight", .bf16, &.{ 256, 128 }, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.attention.wk.weight", .bf16, &.{ 64, 128 }, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.attention.wv.weight", .bf16, &.{ 64, 128 }, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.attention.wo.weight", .bf16, &.{ 128, 256 }, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.attention.indexer.wq_b.weight", .bf16, &.{ 64, 128 }, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.attention.indexer.wk.weight", .bf16, &.{ 32, 128 }, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.attention.indexer.q_input_norm.weight", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.attention.indexer.q_input_norm.bias", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.attention.indexer.k_norm.weight", .bf16, &.{32}, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.attention.indexer.k_norm.bias", .bf16, &.{32}, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.attention.indexer.weights_proj.weight", .bf16, &.{ 2, 128 }, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.ffn_norm.weight", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.shortcut_moe_pre_norm.weight", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.gate.weight", .bf16, &.{ 4, 128 }, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.router_biases", .f32, &.{4}, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.shared_experts.w1.weight", .bf16, &.{ 128, 128 }, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.shared_experts.w2.weight", .bf16, &.{ 128, 128 }, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.routed_expert_down_proj.weight", .bf16, &.{ 128, 128 }, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.routed_expert_norm.weight", .bf16, &.{128}, 0);
    try helper.addVal(allocator, &tensors, "mtp_layers.0.routed_expert_up_proj.weight", .bf16, &.{ 128, 128 }, 0);
    for (0..4) |ei| {
        const mw1_p = try std.fmt.allocPrint(allocator, "mtp_layers.0.experts.{d}.w1", .{ei});
        defer allocator.free(mw1_p);
        try trackAddHi2(allocator, &tensors, &owned_names, mw1_p, 128, 128, 2);
        const mw2_p = try std.fmt.allocPrint(allocator, "mtp_layers.0.experts.{d}.w2", .{ei});
        defer allocator.free(mw2_p);
        try trackAddHi2(allocator, &tensors, &owned_names, mw2_p, 128, 128, 2);
    }

    const sf_path = try std.fmt.allocPrint(allocator, "{s}/consolidated.safetensors", .{dir_path});
    defer allocator.free(sf_path);
    {
        var hdr_json = std.ArrayList(u8).empty;
        defer hdr_json.deinit(allocator);
        try hdr_json.append(allocator, '{');
        var off: usize = 0;
        for (tensors.items, 0..) |t, ti| {
            if (ti > 0) try hdr_json.append(allocator, ',');
            try hdr_json.append(allocator, '"');
            try hdr_json.appendSlice(allocator, t.name);
            try hdr_json.appendSlice(allocator, "\":{\"dtype\":\"");
            try hdr_json.appendSlice(allocator, t.dtype_str);
            try hdr_json.appendSlice(allocator, "\",\"shape\":[");
            for (t.shape[0..t.n_dims], 0..) |d, si| {
                if (si > 0) try hdr_json.append(allocator, ',');
                var db: [32]u8 = undefined;
                try hdr_json.appendSlice(allocator, try std.fmt.bufPrint(&db, "{d}", .{d}));
            }
            var b0: [32]u8 = undefined;
            var b1: [32]u8 = undefined;
            try hdr_json.appendSlice(allocator, "],\"data_offsets\":[");
            try hdr_json.appendSlice(allocator, try std.fmt.bufPrint(&b0, "{d}", .{off}));
            try hdr_json.append(allocator, ',');
            off += t.data.len;
            try hdr_json.appendSlice(allocator, try std.fmt.bufPrint(&b1, "{d}", .{off}));
            try hdr_json.appendSlice(allocator, "]}");
        }
        try hdr_json.append(allocator, '}');
        var sf_file = try std.Io.Dir.cwd().createFile(io, sf_path, .{});
        defer sf_file.close(io);
        var lbuf: [8]u8 = undefined;
        std.mem.writeInt(u64, &lbuf, @intCast(hdr_json.items.len), .little);
        try sf_file.writeStreamingAll(io, &lbuf);
        try sf_file.writeStreamingAll(io, hdr_json.items);
        for (tensors.items) |t| try sf_file.writeStreamingAll(io, t.data);
    }

    const pack_path = try std.fmt.allocPrint(allocator, "{s}/test_m5_c4.hix2pack", .{dir_path});
    defer allocator.free(pack_path);
    var sdir = try st_dir.SafetensorsDir.open(allocator, dir_path);
    defer sdir.deinit();

    const dummy_id: [32]u8 = @splat(0x7B);
    var out_buf: [1024]u8 = undefined;
    var out_w = std.Io.Writer.fixed(&out_buf);
    const hdr = try pack_mod.packMistral5ToPath(allocator, &sdir, &mc, params_json, null, null, &dummy_id, pack_path, &out_w);
    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_ARCH_MISTRAL5) != 0);
    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_HI2_V6) != 0);
    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_HI2_V6_1) != 0);

    var ps = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, true);
    defer ps.deinit();
    try std.testing.expect(ps.getEntry("tok_embeddings.row_i8") != null);
    try std.testing.expect(ps.getEntry("tok_embeddings.row_scale") != null);
    try std.testing.expect(ps.getEntry("tok_embeddings.f16") == null);
    try std.testing.expect(ps.getEntry("output.f16") == null);
    const vh_blob = (try ps.readEntryOptAlloc(allocator, "output.vocab_v6blob")).?;
    defer allocator.free(vh_blob);
    const vh_parsed = try vocab_head.parseVocabHeadHeader(vh_blob);
    try std.testing.expectEqual(@as(u32, 32), vh_parsed.header.vocab_total);
    try std.testing.expectEqual(@as(usize, 2), vh_parsed.classes.len);
    var vh_shard0 = try vocab_head.sliceVocabHeadBlobRowRange(allocator, vh_blob, 0, 16);
    defer vh_shard0.deinit();
    const sh_parsed = try vocab_head.parseVocabHeadHeader(vh_shard0.blob);
    try std.testing.expectEqual(@as(u32, 16), sh_parsed.header.vocab_total);
    try std.testing.expect(ps.getEntry("mtp.experts.w1.hi2v6blob") != null);
    try std.testing.expect(ps.getEntry("mtp.experts.w2.hi2v6blob") != null);

    const vram_tp1 = try readPackVramInfo(allocator, pack_path, 1);
    const vram_tp2 = try readPackVramInfo(allocator, pack_path, 2);
    try std.testing.expectEqual(@as(u32, 1), vram_tp1.n_moe);
    try std.testing.expect(vram_tp1.has_mtp);
    try std.testing.expect(vram_tp1.moe_experts_bytes_per_rank > 0);
    try std.testing.expect(vram_tp1.max_moe_page_bytes > 0);
    try std.testing.expect(vram_tp1.mtp_weights_bytes_per_rank > 0);
    try std.testing.expect(vram_tp1.non_moe_weights_bytes_per_rank < vram_tp1.weights_bytes_per_rank);
    try std.testing.expect(vram_tp2.moe_experts_bytes_per_rank < vram_tp1.moe_experts_bytes_per_rank);
}

test "Mistral-5 FITQ 2.0 directory readPackVramInfo, resident TP=1/TP=2, sign_in dedup, and MoeExpertPager offload" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const MockHal = struct {
        allocs: std.ArrayList([]align(4096) u8) = .empty,
        sig_vals: [16]u64 align(64) = @splat(1),
        next_sig: usize = 0,
        allocator: std.mem.Allocator,

        fn deinit(self: *@This()) void {
            for (self.allocs.items) |buf| self.allocator.free(buf);
            self.allocs.deinit(self.allocator);
        }
        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn deinitFn(_: *anyopaque) void {}
        fn allocMem(ctx_p: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx_p));
            const buf = self.allocator.alignedAlloc(u8, .fromByteUnits(4096), @max(bytes, 4096)) catch return error.OutOfMemory;
            @memset(buf, 0);
            self.allocs.append(self.allocator, buf) catch return error.OutOfMemory;
            return .{
                .va = @intFromPtr(buf.ptr),
                .size = buf.len,
                .handle = self.allocs.items.len,
                .host_ptr = if (kind == .host_pinned or kind == .host_gpu_cached) buf.ptr else null,
                .kind = kind,
                .dev_idx = dev,
            };
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn enablePeer(_: *anyopaque, _: u32, _: u32, buf: hal.GpuBuf) hal.Error!u64 {
            return buf.va;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.Unsupported;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.Unsupported;
        }
        fn createQueue(_: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return .{ .dev_idx = dev, .idx = 1 };
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, sig: ?*hal.Signal) hal.Error!void {
            if (sig) |s| s.host_ptr.?.* = 0;
        }
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, dst_va: u64, src_va: u64, nbytes: usize, sig: ?*hal.Signal) hal.Error!void {
            if (nbytes > 0) @memcpy(@as([*]u8, @ptrFromInt(dst_va))[0..nbytes], @as([*]const u8, @ptrFromInt(src_va))[0..nbytes]);
            if (sig) |s| s.host_ptr.?.* = 0;
        }
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, sig: ?*hal.Signal) hal.Error!void {
            if (sig) |s| s.host_ptr.?.* = 0;
        }
        fn copyH2D(_: *anyopaque, dst: hal.GpuBuf, off: usize, src: []const u8) hal.Error!void {
            @memcpy(@as([*]u8, @ptrFromInt(dst.va + off))[0..src.len], src);
        }
        fn copyD2H(_: *anyopaque, dst: []u8, src: hal.GpuBuf, off: usize) hal.Error!void {
            @memcpy(dst, @as([*]const u8, @ptrFromInt(src.va + off))[0..dst.len]);
        }
        fn allocSignal(ctx_p: *anyopaque, _: u32) hal.Error!hal.Signal {
            const self: *@This() = @ptrCast(@alignCast(ctx_p));
            const idx = self.next_sig % self.sig_vals.len;
            self.next_sig += 1;
            self.sig_vals[idx] = 1;
            return .{
                .handle_va = @intFromPtr(&self.sig_vals[idx]) - 8,
                .host_ptr = @ptrCast(&self.sig_vals[idx]),
            };
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 144;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
        fn beginGraph(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn endGraph(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}
        fn sdmaSupported(_: *anyopaque, _: u32, _: hal.SdmaLane) bool {
            return false;
        }
        const vtable: hal.DeviceHAL.VTable = .{
            .initDevices = initDevices,
            .deinit = deinitFn,
            .allocMem = allocMem,
            .importDmabuf = importDmabuf,
            .freeMem = freeMem,
            .enablePeerAccess = enablePeer,
            .loadHsaco = loadHsaco,
            .getKernel = getKernel,
            .createQueue = createQueue,
            .destroyQueue = destroyQueue,
            .submitKernel = submitKernel,
            .submitKernelEx = submitKernelEx,
            .flushQueue = flushQueue,
            .submitBarrier = submitBarrier,
            .waitSignal = waitSignal,
            .pollSignal = pollSignal,
            .submitCopyAsync = submitCopyAsync,
            .submitCopyBatchAsync = submitCopyBatchAsync,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .allocSignal = allocSignal,
            .freeSignal = freeSignal,
            .simdCount = simdCount,
            .gfxTarget = gfxTarget,
            .beginGraphCapture = beginGraph,
            .endGraphCapture = endGraph,
            .replayGraph = replayGraph,
            .sdmaSupported = sdmaSupported,
        };
        fn halInterface(self: *@This()) hal.DeviceHAL {
            return .{ .ctx = self, .vtable = &vtable };
        }
    };

    const Builder = struct {
        const Part = struct {
            st_name: []const u8,
            dtype_str: []const u8,
            shape: [3]usize,
            rank: usize,
            data: []const u8,
        };
        const RecBuild = struct {
            name: []const u8,
            rec_json: []const u8,
            sha_hex: [64]u8,
        };
        al: std.mem.Allocator,
        parts: std.ArrayList(Part) = .empty,
        recs: std.ArrayList(RecBuild) = .empty,
        owned: std.ArrayList([]u8) = .empty,

        fn deinit(self: *@This()) void {
            for (self.owned.items) |buf| self.al.free(buf);
            self.owned.deinit(self.al);
            self.parts.deinit(self.al);
            self.recs.deinit(self.al);
        }
        fn keep(self: *@This(), buf: []u8) ![]u8 {
            try self.owned.append(self.al, buf);
            return buf;
        }
        fn addRec(self: *@This(), name: []const u8, rec_json: []u8, dig: [32]u8) !void {
            const nm_copy = try self.keep(try self.al.dupe(u8, name));
            _ = try self.keep(rec_json);
            try self.recs.append(self.al, .{
                .name = nm_copy,
                .rec_json = rec_json,
                .sha_hex = std.fmt.bytesToHex(dig, .lower),
            });
        }
        fn addExact(self: *@This(), name: []const u8, layer: i32, role: []const u8, dt_str: []const u8, shape: []const usize, data: []const u8) !void {
            const buf = try self.keep(try self.al.dupe(u8, data));
            const st_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::data", .{name}));
            var shp3: [3]usize = .{ 0, 0, 0 };
            for (shape, 0..) |d, i| shp3[i] = d;
            try self.parts.append(self.al, .{ .st_name = st_k, .dtype_str = dt_str, .shape = shp3, .rank = shape.len, .data = buf });
            var dig: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(buf, &dig, .{});
            var rj: std.Io.Writer.Allocating = .init(self.al);
            try rj.writer.print("{{\"dtype\":\"{s}\",\"kind\":\"exact\",\"layer\":{d},\"parts\":{{\"data\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[", .{ dt_str, layer, st_k, role });
            for (shape, 0..) |d, i| {
                if (i > 0) try rj.writer.writeByte(',');
                try rj.writer.print("{d}", .{d});
            }
            try rj.writer.print("],\"shard\":0}}", .{});
            try self.addRec(name, try rj.toOwnedSlice(), dig);
        }
        fn addExactF32(self: *@This(), name: []const u8, layer: i32, role: []const u8, shape: []const usize, val: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= d;
            const buf = try self.al.alloc(u8, n * 4);
            defer self.al.free(buf);
            const bits: u32 = @bitCast(val);
            for (0..n) |i| std.mem.writeInt(u32, buf[i * 4 ..][0..4], bits, .little);
            try self.addExact(name, layer, role, "F32", shape, buf);
        }
        fn addSigns(self: *@This(), name: []const u8, k: usize, block: usize, seed: u32) !void {
            const nw = (k + 31) / 32;
            const buf = try self.keep(try self.al.alloc(u8, nw * 4));
            for (0..nw) |i| std.mem.writeInt(u32, buf[i * 4 ..][0..4], seed +% @as(u32, @intCast(i)) *% 0x9E3779B9, .little);
            const st_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::bits", .{name}));
            try self.parts.append(self.al, .{ .st_name = st_k, .dtype_str = "U32", .shape = .{ nw, 0, 0 }, .rank = 1, .data = buf });
            var dig: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(buf, &dig, .{});
            const rj = try std.fmt.allocPrint(self.al, "{{\"block\":{d},\"kind\":\"signs\",\"layer\":-1,\"n\":{d},\"parts\":{{\"bits\":\"{s}\"}},\"role\":\"signs\",\"shape\":[{d}],\"shard\":0}}", .{ block, k, st_k, k });
            try self.addRec(name, rj, dig);
        }
        fn addInt8Row(self: *@This(), name: []const u8, role: []const u8, rows: usize, cols: usize) !void {
            const sc = try self.keep(try self.al.alloc(u8, rows * 2));
            for (0..rows) |r| std.mem.writeInt(u16, sc[r * 2 ..][0..2], 0x3800, .little);
            const q = try self.keep(try self.al.alloc(u8, rows * cols));
            @memset(q, 130);
            const sc_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::scale", .{name}));
            const u8_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::u8", .{name}));
            try self.parts.append(self.al, .{ .st_name = sc_k, .dtype_str = "F16", .shape = .{ rows, 0, 0 }, .rank = 1, .data = sc });
            try self.parts.append(self.al, .{ .st_name = u8_k, .dtype_str = "U8", .shape = .{ rows, cols, 0 }, .rank = 2, .data = q });
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            h.update(sc);
            h.update(q);
            const rj = try std.fmt.allocPrint(self.al, "{{\"kind\":\"int8row\",\"layer\":-1,\"parts\":{{\"scale\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[{d},{d}],\"shard\":0}}", .{ sc_k, u8_k, role, rows, cols });
            try self.addRec(name, rj, h.finalResult());
        }
        fn addPacked(self: *@This(), name: []const u8, layer: i32, role: []const u8, code: fitq2.Code, rows: usize, cols: usize, rot_in: usize, rot_out: usize, sign_in: ?[]const u8) !void {
            const W = code.spec().W;
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            var rj: std.Io.Writer.Allocating = .init(self.al);
            const sr_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::s_row", .{name}));
            const st_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::streams", .{name}));
            var os_k: []const u8 = "";
            if (rot_out > 1) {
                const nw = (rows + 31) / 32;
                const os = try self.keep(try self.al.alloc(u8, nw * 4));
                for (0..nw) |i| std.mem.writeInt(u32, os[i * 4 ..][0..4], 0xAAAAAAAA, .little);
                os_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::out_signs", .{name}));
                try self.parts.append(self.al, .{ .st_name = os_k, .dtype_str = "U32", .shape = .{ nw, 0, 0 }, .rank = 1, .data = os });
                h.update(os);
            }
            const sr = try self.keep(try self.al.alloc(u8, rows * 4));
            for (0..rows) |r| std.mem.writeInt(u32, sr[r * 4 ..][0..4], @bitCast(@as(f32, 0.05)), .little);
            const st = try self.keep(try self.al.alloc(u8, (cols / 16) * (rows / 16) * W * 4));
            @memset(st, 0x33);
            try self.parts.append(self.al, .{ .st_name = sr_k, .dtype_str = "F32", .shape = .{ rows, 0, 0 }, .rank = 1, .data = sr });
            try self.parts.append(self.al, .{ .st_name = st_k, .dtype_str = "U32", .shape = .{ cols / 16, rows / 16, W }, .rank = 3, .data = st });
            h.update(sr);
            h.update(st);
            const unit_f32: f32 = 0.0625;
            if (rot_out > 1) {
                try rj.writer.print("{{\"code\":\"{s}\",\"kind\":\"packed\",\"layer\":{d},\"parts\":{{\"out_signs\":\"{s}\",\"s_row\":\"{s}\",\"streams\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ code.name(), layer, os_k, sr_k, st_k, role, rot_in, rot_out, rows, cols });
            } else {
                try rj.writer.print("{{\"code\":\"{s}\",\"kind\":\"packed\",\"layer\":{d},\"parts\":{{\"s_row\":\"{s}\",\"streams\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ code.name(), layer, sr_k, st_k, role, rot_in, rot_out, rows, cols });
            }
            if (sign_in) |sn| try rj.writer.print(",\"sign_in\":\"{s}\"", .{sn});
            try rj.writer.print(",\"unit\":{d}}}", .{unit_f32});
            try self.addRec(name, try rj.toOwnedSlice(), h.finalResult());
        }
        fn addPlain8(self: *@This(), name: []const u8, layer: i32, role: []const u8, rows: usize, cols: usize, rot_in: usize, rot_out: usize, sign_in: ?[]const u8) !void {
            const sr = try self.keep(try self.al.alloc(u8, rows * 4));
            for (0..rows) |r| std.mem.writeInt(u32, sr[r * 4 ..][0..4], @bitCast(@as(f32, 0.02)), .little);
            const u8_b = try self.keep(try self.al.alloc(u8, rows * cols));
            @memset(u8_b, 129);
            const sr_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::s_row", .{name}));
            const u8_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::u8", .{name}));
            try self.parts.append(self.al, .{ .st_name = sr_k, .dtype_str = "F32", .shape = .{ rows, 0, 0 }, .rank = 1, .data = sr });
            try self.parts.append(self.al, .{ .st_name = u8_k, .dtype_str = "U8", .shape = .{ rows, cols, 0 }, .rank = 2, .data = u8_b });
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            h.update(sr);
            h.update(u8_b);
            var rj: std.Io.Writer.Allocating = .init(self.al);
            try rj.writer.print("{{\"kind\":\"plain8\",\"layer\":{d},\"parts\":{{\"s_row\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ layer, sr_k, u8_k, role, rot_in, rot_out, rows, cols });
            if (sign_in) |sn| try rj.writer.print(",\"sign_in\":\"{s}\"", .{sn});
            try rj.writer.writeByte('}');
            try self.addRec(name, try rj.toOwnedSlice(), h.finalResult());
        }
        fn finish(self: *@This(), io_arg: std.Io, out_dir: []const u8, cfg_bytes: []const u8) !void {
            std.sort.pdq(RecBuild, self.recs.items, {}, struct {
                fn lt(_: void, lhs: RecBuild, rhs: RecBuild) bool {
                    return std.mem.lessThan(u8, lhs.name, rhs.name);
                }
            }.lt);
            var st_hdr: std.Io.Writer.Allocating = .init(self.al);
            defer st_hdr.deinit();
            try st_hdr.writer.writeByte('{');
            var off: u64 = 0;
            for (self.parts.items, 0..) |p, pi| {
                if (pi > 0) try st_hdr.writer.writeByte(',');
                try st_hdr.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":", .{ p.st_name, p.dtype_str });
                if (p.rank == 1)
                    try st_hdr.writer.print("[{d}]", .{p.shape[0]})
                else if (p.rank == 2)
                    try st_hdr.writer.print("[{d},{d}]", .{ p.shape[0], p.shape[1] })
                else
                    try st_hdr.writer.print("[{d},{d},{d}]", .{ p.shape[0], p.shape[1], p.shape[2] });
                try st_hdr.writer.print(",\"data_offsets\":[{d},{d}]}}", .{ off, off + p.data.len });
                off += p.data.len;
            }
            try st_hdr.writer.writeByte('}');
            while ((st_hdr.written().len % 8) != 0) try st_hdr.writer.writeByte(' ');

            const shard_name = "model-00001-of-00001.safetensors";
            const shard_path = try std.fs.path.join(self.al, &.{ out_dir, shard_name });
            defer self.al.free(shard_path);
            const sf = try std.Io.Dir.cwd().createFile(io_arg, shard_path, .{});
            defer sf.close(io_arg);
            var sh_hash = std.crypto.hash.sha2.Sha256.init(.{});
            var len_le: [8]u8 = undefined;
            std.mem.writeInt(u64, &len_le, st_hdr.written().len, .little);
            try sf.writeStreamingAll(io_arg, &len_le);
            sh_hash.update(&len_le);
            try sf.writeStreamingAll(io_arg, st_hdr.written());
            sh_hash.update(st_hdr.written());
            for (self.parts.items) |p| {
                try sf.writeStreamingAll(io_arg, p.data);
                sh_hash.update(p.data);
            }
            const shard_bytes = 8 + st_hdr.written().len + off;
            const shard_doff = 8 + st_hdr.written().len;
            const shard_sha = std.fmt.bytesToHex(sh_hash.finalResult(), .lower);

            var ts_buf: std.Io.Writer.Allocating = .init(self.al);
            defer ts_buf.deinit();
            var t_buf: std.Io.Writer.Allocating = .init(self.al);
            defer t_buf.deinit();
            try ts_buf.writer.writeByte('{');
            try t_buf.writer.writeByte('{');
            for (self.recs.items, 0..) |rb, ri| {
                if (ri > 0) {
                    try ts_buf.writer.writeByte(',');
                    try t_buf.writer.writeByte(',');
                }
                try ts_buf.writer.print("\"{s}\":\"{s}\"", .{ rb.name, &rb.sha_hex });
                try t_buf.writer.print("\"{s}\":{s}", .{ rb.name, rb.rec_json });
            }
            try ts_buf.writer.writeByte('}');
            try t_buf.writer.writeByte('}');

            const w_placeholder = "0000000000000000000000000000000000000000000000000000000000000000";
            const names_json = "{\"embedding\":\"tok_embeddings.weight\",\"experts\":\"experts\",\"head\":\"output.weight\",\"layers\":\"layers.\"}";
            var man_aw: std.Io.Writer.Allocating = .init(self.al);
            defer man_aw.deinit();
            try man_aw.writer.print(
                "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{s},\"shards\":[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"{s}\",\"group\":\"model\",\"sha256\":\"{s}\"}}],\"signature\":\"{s}\",\"snapshot\":\"2.0\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{s},\"tile_order\":\"input_major\",\"version\":2}}",
                .{ names_json, shard_bytes, shard_doff, shard_name, &shard_sha, w_placeholder, ts_buf.written(), w_placeholder, t_buf.written() },
            );
            const man_bytes = man_aw.written();

            const parsed = try std.json.parseFromSlice(std.json.Value, self.al, t_buf.written(), .{});
            defer parsed.deinit();
            var wh = std.crypto.hash.sha2.Sha256.init(.{});
            wh.update("{\"tensor_sha256\":");
            wh.update(ts_buf.written());
            wh.update(",\"tensors\":{");
            for (self.recs.items, 0..) |rb, ri| {
                if (ri > 0) wh.update(",");
                const kh = try std.fmt.allocPrint(self.al, "\"{s}\":{{", .{rb.name});
                defer self.al.free(kh);
                wh.update(kh);
                const obj = parsed.value.object.get(rb.name).?.object;
                var okeys: std.ArrayList([]const u8) = .empty;
                defer okeys.deinit(self.al);
                var it = obj.iterator();
                while (it.next()) |e| {
                    if (std.mem.eql(u8, e.key_ptr.*, "parts") or std.mem.eql(u8, e.key_ptr.*, "shard")) continue;
                    try okeys.append(self.al, e.key_ptr.*);
                }
                std.sort.pdq([]const u8, okeys.items, {}, struct {
                    fn lt(_: void, lhs: []const u8, rhs: []const u8) bool {
                        return std.mem.lessThan(u8, lhs, rhs);
                    }
                }.lt);
                for (okeys.items, 0..) |k, ki| {
                    if (ki > 0) wh.update(",");
                    const v = obj.get(k).?;
                    if (std.mem.eql(u8, k, "unit")) {
                        const fv: f64 = switch (v) {
                            .float => v.float,
                            .integer => @floatFromInt(v.integer),
                            else => unreachable,
                        };
                        var ub: [17]u8 = undefined;
                        wh.update(std.fmt.bufPrint(&ub, "\"unit\":\"{x:0>8}\"", .{@as(u32, @bitCast(@as(f32, @floatCast(fv))))}) catch unreachable);
                    } else {
                        const vj = try std.json.Stringify.valueAlloc(self.al, v, .{ .whitespace = .minified });
                        defer self.al.free(vj);
                        const kvs = try std.fmt.allocPrint(self.al, "\"{s}\":{s}", .{ k, vj });
                        defer self.al.free(kvs);
                        wh.update(kvs);
                    }
                }
                wh.update("}");
            }
            wh.update("}}");
            const w_hex_real = std.fmt.bytesToHex(wh.finalResult(), .lower);
            const w_idx = std.mem.indexOf(u8, man_bytes, "\"weights_sha256\":\"").? + "\"weights_sha256\":\"".len;
            @memcpy(man_bytes[w_idx..][0..64], &w_hex_real);

            var sh = std.crypto.hash.sha2.Sha256.init(.{});
            sh.update(man_bytes);
            const sig_hex = std.fmt.bytesToHex(sh.finalResult(), .lower);
            const sig_idx = std.mem.indexOf(u8, man_bytes, "\"signature\":\"").? + "\"signature\":\"".len;
            @memcpy(man_bytes[sig_idx..][0..64], &sig_hex);

            const cfg_p = try std.fs.path.join(self.al, &.{ out_dir, "config.json" });
            defer self.al.free(cfg_p);
            try std.Io.Dir.cwd().writeFile(io_arg, .{ .sub_path = cfg_p, .data = cfg_bytes });
            const man_p = try std.fs.path.join(self.al, &.{ out_dir, fitq2.manifest_filename });
            defer self.al.free(man_p);
            try std.Io.Dir.cwd().writeFile(io_arg, .{ .sub_path = man_p, .data = man_bytes });
        }
    };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);

    // Hybrid pattern "M-*E": block 0 GDP (layers.0), block 1 dense (layers.1), block 2 DSA + shortcut MoE (layers.2).
    const cfg_json =
        \\{
        \\  "model_type": "mistral5_nano",
        \\  "dim": 256,
        \\  "n_layers": 3,
        \\  "head_dim": 64,
        \\  "hidden_dim": 256,
        \\  "n_heads": 4,
        \\  "n_kv_heads": 1,
        \\  "vocab_size": 64,
        \\  "hybrid_layer_pattern": "M-*E",
        \\  "squared_relu_tanh_clamp_scale": 16.0,
        \\  "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "dsa": {"topk": 16, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6},
        \\  "moe": {"num_experts": 4, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": 256, "expert_latent_dim": 128, "shared_expert_hidden_dim": 256},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        \\  "quantization_config": {"quant_method": "fitq", "manifest": "fitq_manifest.json", "tile_order": "input_major", "version": "2.0"}
        \\}
    ;
    var b = Builder{ .al = allocator };
    defer b.deinit();

    try b.addSigns("signs.256.a", 256, 256, 0x1111);
    try b.addSigns("signs.256.b128", 256, 128, 0x3333);
    try b.addSigns("signs.128.a", 128, 128, 0x2222);

    try b.addInt8Row("tok_embeddings.weight", "embed", 64, 256);
    try b.addExactF32("wide_residual_readout.read_logit", -1, "norm", &.{3}, 0.1);
    try b.addExactF32("norm.weight", -1, "norm", &.{256}, 1.0);
    try b.addPacked("output.weight", -1, "head", .fq4, 64, 256, 256, 1, "signs.256.a");

    // Layer 0 (M): GDP
    try b.addExactF32("layers.0.attention_norm.weight", 0, "norm", &.{256}, 1.0);
    try b.addExactF32("layers.0.attention_connection.reader.read_logit", 0, "norm", &.{3}, 0.0);
    try b.addExactF32("layers.0.attention_connection.writer.discount.retention_logit", 0, "norm", &.{3}, 0.0);
    try b.addExactF32("layers.0.attention_connection.writer.write_logit", 0, "norm", &.{3}, 0.0);
    try b.addPacked("layers.0.attention.wq.weight", 0, "linear", .fq4, 256, 256, 256, 1, "signs.256.a");
    try b.addPacked("layers.0.attention.wk.weight", 0, "linear", .fq4, 768, 256, 256, 1, "signs.256.a");
    try b.addPacked("layers.0.attention.wv.weight", 0, "linear", .fq4, 384, 256, 256, 1, "signs.256.a");
    try b.addPacked("layers.0.attention.wo_gate.weight", 0, "linear", .fq4, 128, 256, 256, 1, "signs.256.a");
    try b.addPacked("layers.0.attention.wo.weight", 0, "linear", .fq4, 256, 128, 128, 1, "signs.128.a");
    try b.addExactF32("layers.0.attention.w_decay.weight", 0, "linear", &.{ 2, 256 }, 0.1);
    try b.addExactF32("layers.0.attention.w_beta.weight", 0, "linear", &.{ 6, 256 }, 0.1);
    try b.addExactF32("layers.0.attention.q_conv1d.weight", 0, "linear", &.{ 256, 4 }, 0.1);
    try b.addExactF32("layers.0.attention.k_conv1d.weight", 0, "linear", &.{ 768, 4 }, 0.1);
    try b.addExactF32("layers.0.attention.v_conv1d.weight", 0, "linear", &.{ 384, 4 }, 0.1);
    try b.addExactF32("layers.0.attention.decay.A_log", 0, "norm", &.{2}, 0.0);
    try b.addExactF32("layers.0.attention.decay.dt_bias", 0, "norm", &.{2}, 0.0);
    try b.addExactF32("layers.0.attention.o_norm.weight", 0, "norm", &.{128}, 1.0);

    // Layer 1 (-): Dense
    try b.addExactF32("layers.1.ffn_norm.weight", 1, "norm", &.{256}, 1.0);
    try b.addExactF32("layers.1.ffn_connection.reader.read_logit", 1, "norm", &.{3}, 0.0);
    try b.addExactF32("layers.1.ffn_connection.writer.discount.retention_logit", 1, "norm", &.{3}, 0.0);
    try b.addExactF32("layers.1.ffn_connection.writer.write_logit", 1, "norm", &.{3}, 0.0);
    try b.addPlain8("layers.1.ffn.ffn.w1.weight", 1, "linear", 256, 256, 1, 1, null);
    try b.addPacked("layers.1.ffn.ffn.w2.weight", 1, "linear", .fq4, 256, 256, 128, 128, "signs.256.b128");

    // Layer 2 (*E): DSA + Shortcut MoE
    try b.addExactF32("layers.2.attention_norm.weight", 2, "norm", &.{256}, 1.0);
    try b.addExactF32("layers.2.attention_connection.reader.read_logit", 2, "norm", &.{3}, 0.0);
    try b.addExactF32("layers.2.attention_connection.writer.discount.retention_logit", 2, "norm", &.{3}, 0.0);
    try b.addExactF32("layers.2.attention_connection.writer.write_logit", 2, "norm", &.{3}, 0.0);
    try b.addPacked("layers.2.attention.wq.weight", 2, "linear", .fq4, 256, 256, 256, 1, "signs.256.a");
    try b.addPacked("layers.2.attention.wk.weight", 2, "linear", .fq4, 64, 256, 256, 1, "signs.256.a");
    try b.addPacked("layers.2.attention.wv.weight", 2, "linear", .fq4, 64, 256, 256, 1, "signs.256.a");
    try b.addPacked("layers.2.attention.wo.weight", 2, "linear", .fq4, 256, 256, 128, 1, "signs.256.b128");
    try b.addPacked("layers.2.attention.indexer.wq_b.weight", 2, "linear", .fq4, 64, 256, 256, 1, "signs.256.a");
    try b.addPacked("layers.2.attention.indexer.wk.weight", 2, "linear", .fq4, 32, 256, 256, 1, "signs.256.a");
    try b.addExactF32("layers.2.attention.indexer.q_input_norm.weight", 2, "norm", &.{256}, 1.0);
    try b.addExactF32("layers.2.attention.indexer.q_input_norm.bias", 2, "norm", &.{256}, 0.0);
    try b.addExactF32("layers.2.attention.indexer.k_norm.weight", 2, "norm", &.{32}, 1.0);
    try b.addExactF32("layers.2.attention.indexer.k_norm.bias", 2, "norm", &.{32}, 0.0);
    try b.addExactF32("layers.2.attention.indexer.weights_proj.weight", 2, "linear", &.{ 2, 256 }, 0.1);
    try b.addExactF32("layers.2.ffn_norm.weight", 2, "norm", &.{256}, 1.0);
    try b.addExactF32("layers.2.ffn_connection.reader.read_logit", 2, "norm", &.{3}, 0.0);
    try b.addExactF32("layers.2.ffn_connection.writer.discount.retention_logit", 2, "norm", &.{3}, 0.0);
    try b.addExactF32("layers.2.ffn_connection.writer.write_logit", 2, "norm", &.{3}, 0.0);
    try b.addExactF32("layers.2.shortcut_moe_reader.read_logit", 2, "norm", &.{3}, 0.0);
    try b.addExactF32("layers.2.shortcut_moe_pre_norm.weight", 2, "norm", &.{256}, 1.0);
    try b.addExactF32("layers.2.gate.weight", 2, "linear", &.{ 4, 256 }, 0.1);
    try b.addExactF32("layers.2.router_biases", 2, "norm", &.{4}, 0.0);
    try b.addPacked("layers.2.shared_experts.w1.weight", 2, "linear", .fq4, 256, 256, 256, 1, "signs.256.a");
    try b.addPacked("layers.2.shared_experts.w2.weight", 2, "linear", .fq4, 256, 256, 128, 1, "signs.256.b128");
    try b.addPacked("layers.2.routed_expert_down_proj.weight", 2, "linear", .fq4, 128, 256, 256, 1, "signs.256.a");
    try b.addExactF32("layers.2.routed_expert_norm.weight", 2, "norm", &.{128}, 1.0);
    try b.addPacked("layers.2.routed_expert_up_proj.weight", 2, "linear", .fq4, 256, 128, 128, 1, "signs.128.a");
    for (0..4) |e| {
        const w1_k = try std.fmt.allocPrint(allocator, "layers.2.experts.{d}.w1.weight", .{e});
        defer allocator.free(w1_k);
        const w2_k = try std.fmt.allocPrint(allocator, "layers.2.experts.{d}.w2.weight", .{e});
        defer allocator.free(w2_k);
        const code: fitq2.Code = if (e < 2) .fq4 else .fq2p5;
        try b.addPacked(w1_k, 2, "experts", code, 256, 128, 128, 1, "signs.128.a");
        try b.addPacked(w2_k, 2, "experts", code, 128, 256, 128, 128, "signs.256.b128");
    }

    try b.finish(io, dir_path, cfg_json);

    try std.testing.expect(fitq_loader_common.isFitq2Path(io, dir_path));
    const v1 = try readPackVramInfoEx(allocator, io, dir_path, 1);
    const v2 = try readPackVramInfoEx(allocator, io, dir_path, 2);
    try std.testing.expectEqual(types.QuantMode.fitq2, v1.quant_mode);
    try std.testing.expectEqual(@as(u32, 1), v1.n_gdp);
    try std.testing.expectEqual(@as(u32, 1), v1.n_dsa);
    try std.testing.expectEqual(@as(u32, 1), v1.n_moe);
    try std.testing.expect(v1.moe_experts_bytes_per_rank > 0);
    try std.testing.expect(v2.moe_experts_bytes_per_rank < v1.moe_experts_bytes_per_rank);

    // TP=1 resident load: verify sign_in dedup, int8row embedding, output_fitq2, and mixed code mask.
    {
        var mock = MockHal{ .allocator = allocator };
        defer mock.deinit();
        const dev = mock.halInterface();
        var arena = try Arena.init(dev, 0, @intCast(v1.weights_bytes_per_rank), .device_cached);
        defer arena.deinit(dev);
        var w = try loadWeightsFromFitq2Ex(allocator, io, dev, &arena, dir_path, 1, 0, null, null);
        defer w.deinit(allocator);
        try std.testing.expectEqual(types.QuantMode.fitq2, w.quant_mode);
        try std.testing.expect(w.tok_embeddings_i8 != null);
        try std.testing.expect(w.output_fitq2 != null);
        try std.testing.expect(w.blocks[0].gdp.?.wq == .fitq2);
        try std.testing.expect(w.blocks[0].gdp.?.wk == .fitq2);
        try std.testing.expectEqual(w.blocks[0].gdp.?.wq.fitq2.desc.sign_in_va, w.blocks[0].gdp.?.wk.fitq2.desc.sign_in_va);
        try std.testing.expect(w.blocks[1].dense.?.w2.fitq2.has_out_rot);
        const eb = w.blocks[2].moe.?.experts.fitq2;
        try std.testing.expectEqual((@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ4) | (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ2P5), eb.w1_code_mask);
        try std.testing.expect(eb.w2_has_out_rot);
        try std.testing.expect(eb.w2_out_signs_resident);
    }

    // TP=2 offloaded load: verify MoeExpertPager staging, shared w1/w2 sign_in, and resident w2.out_signs.
    {
        var mock = MockHal{ .allocator = allocator };
        defer mock.deinit();
        const dev = mock.halInterface();
        var arena = try Arena.init(dev, 0, @intCast(v2.weights_bytes_per_rank), .device_cached);
        defer arena.deinit(dev);
        const q_copy = try dev.createQueue(0, .normal);
        defer dev.destroyQueue(q_copy);
        var w = try loadWeightsFromFitq2Ex(allocator, io, dev, &arena, dir_path, 2, 1, .{
            .dev_idx = 0,
            .vram_kind = .device_cached,
            .vram_slots_per_layer = 2,
            .ram_slots_per_layer = 4,
        }, q_copy);
        defer w.deinit(allocator);
        try std.testing.expect(w.expert_pager != null);
        try std.testing.expectEqual(@as(u32, 128), w.blocks[2].moe.?.experts.fitq2.w1_rows_local);
        try std.testing.expectEqual(@as(u32, 128), w.blocks[2].moe.?.experts.fitq2.w2_cols_local);
        try std.testing.expect(w.blocks[2].moe.?.experts.fitq2.w2_out_signs_resident);
        try std.testing.expect(w.blocks[2].moe.?.experts.fitq2.w1_desc0.sign_in_va != 0);
        try std.testing.expect(w.blocks[2].moe.?.experts.fitq2.w2_desc0.sign_in_va != 0);
        try std.testing.expect(w.blocks[2].moe.?.experts.fitq2.w2_desc0.out_signs_va != 0);
    }

    // Resident mode negative tests: reject mismatched per-expert sign_in and rot_in.
    for ([_]enum { w1_sign_alt, w2_rot_mismatch }{ .w1_sign_alt, .w2_rot_mismatch }) |case_kind| {
        var tmp_bad = std.testing.tmpDir(.{});
        defer tmp_bad.cleanup();
        const bad_dir = try tmp_bad.dir.realPathFileAlloc(io, ".", allocator);
        defer allocator.free(bad_dir);
        const bad_cfg =
            \\{
            \\  "model_type": "mistral5_nano",
            \\  "dim": 256,
            \\  "n_layers": 1,
            \\  "head_dim": 64,
            \\  "hidden_dim": 256,
            \\  "n_heads": 4,
            \\  "n_kv_heads": 1,
            \\  "vocab_size": 64,
            \\  "hybrid_layer_pattern": "*E",
            \\  "squared_relu_tanh_clamp_scale": 16.0,
            \\  "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
            \\  "dsa": {"topk": 16, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6},
            \\  "moe": {"num_experts": 2, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": 256, "expert_latent_dim": 128, "shared_expert_hidden_dim": 256},
            \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
            \\  "quantization_config": {"quant_method": "fitq", "manifest": "fitq_manifest.json", "tile_order": "input_major", "version": "2.0"}
            \\}
        ;
        var bb = Builder{ .al = allocator };
        defer bb.deinit();
        try bb.addSigns("signs.256.a", 256, 256, 0x1111);
        try bb.addSigns("signs.256.b128", 256, 128, 0x3333);
        try bb.addSigns("signs.128.a", 128, 128, 0x2222);
        try bb.addSigns("signs.128.alt", 128, 128, 0x9999);
        try bb.addInt8Row("tok_embeddings.weight", "embed", 64, 256);
        try bb.addExactF32("wide_residual_readout.read_logit", -1, "norm", &.{3}, 0.1);
        try bb.addExactF32("norm.weight", -1, "norm", &.{256}, 1.0);
        try bb.addPacked("output.weight", -1, "head", .fq4, 64, 256, 256, 1, "signs.256.a");
        try bb.addExactF32("layers.0.attention_norm.weight", 0, "norm", &.{256}, 1.0);
        try bb.addExactF32("layers.0.attention_connection.reader.read_logit", 0, "norm", &.{3}, 0.0);
        try bb.addExactF32("layers.0.attention_connection.writer.discount.retention_logit", 0, "norm", &.{3}, 0.0);
        try bb.addExactF32("layers.0.attention_connection.writer.write_logit", 0, "norm", &.{3}, 0.0);
        try bb.addPacked("layers.0.attention.wq.weight", 0, "linear", .fq4, 256, 256, 256, 1, "signs.256.a");
        try bb.addPacked("layers.0.attention.wk.weight", 0, "linear", .fq4, 64, 256, 256, 1, "signs.256.a");
        try bb.addPacked("layers.0.attention.wv.weight", 0, "linear", .fq4, 64, 256, 256, 1, "signs.256.a");
        try bb.addPacked("layers.0.attention.wo.weight", 0, "linear", .fq4, 256, 256, 128, 1, "signs.256.b128");
        try bb.addPacked("layers.0.attention.indexer.wq_b.weight", 0, "linear", .fq4, 64, 256, 256, 1, "signs.256.a");
        try bb.addPacked("layers.0.attention.indexer.wk.weight", 0, "linear", .fq4, 32, 256, 256, 1, "signs.256.a");
        try bb.addExactF32("layers.0.attention.indexer.q_input_norm.weight", 0, "norm", &.{256}, 1.0);
        try bb.addExactF32("layers.0.attention.indexer.q_input_norm.bias", 0, "norm", &.{256}, 0.0);
        try bb.addExactF32("layers.0.attention.indexer.k_norm.weight", 0, "norm", &.{32}, 1.0);
        try bb.addExactF32("layers.0.attention.indexer.k_norm.bias", 0, "norm", &.{32}, 0.0);
        try bb.addExactF32("layers.0.attention.indexer.weights_proj.weight", 0, "linear", &.{ 2, 256 }, 0.1);
        try bb.addExactF32("layers.0.ffn_norm.weight", 0, "norm", &.{256}, 1.0);
        try bb.addExactF32("layers.0.ffn_connection.reader.read_logit", 0, "norm", &.{3}, 0.0);
        try bb.addExactF32("layers.0.ffn_connection.writer.discount.retention_logit", 0, "norm", &.{3}, 0.0);
        try bb.addExactF32("layers.0.ffn_connection.writer.write_logit", 0, "norm", &.{3}, 0.0);
        try bb.addExactF32("layers.0.shortcut_moe_reader.read_logit", 0, "norm", &.{3}, 0.0);
        try bb.addExactF32("layers.0.shortcut_moe_pre_norm.weight", 0, "norm", &.{256}, 1.0);
        try bb.addExactF32("layers.0.gate.weight", 0, "linear", &.{ 2, 256 }, 0.1);
        try bb.addExactF32("layers.0.router_biases", 0, "norm", &.{2}, 0.0);
        try bb.addPacked("layers.0.shared_experts.w1.weight", 0, "linear", .fq4, 256, 256, 256, 1, "signs.256.a");
        try bb.addPacked("layers.0.shared_experts.w2.weight", 0, "linear", .fq4, 256, 256, 128, 1, "signs.256.b128");
        try bb.addPacked("layers.0.routed_expert_down_proj.weight", 0, "linear", .fq4, 128, 256, 256, 1, "signs.256.a");
        try bb.addExactF32("layers.0.routed_expert_norm.weight", 0, "norm", &.{128}, 1.0);
        try bb.addPacked("layers.0.routed_expert_up_proj.weight", 0, "linear", .fq4, 256, 128, 128, 1, "signs.128.a");
        try bb.addPacked("layers.0.experts.0.w1.weight", 0, "experts", .fq4, 256, 128, 128, 1, "signs.128.a");
        try bb.addPacked("layers.0.experts.0.w2.weight", 0, "experts", .fq4, 128, 256, 128, 128, "signs.256.b128");
        if (case_kind == .w1_sign_alt) {
            try bb.addPacked("layers.0.experts.1.w1.weight", 0, "experts", .fq4, 256, 128, 128, 1, "signs.128.alt");
            try bb.addPacked("layers.0.experts.1.w2.weight", 0, "experts", .fq4, 128, 256, 128, 128, "signs.256.b128");
        } else {
            try bb.addPacked("layers.0.experts.1.w1.weight", 0, "experts", .fq4, 256, 128, 128, 1, "signs.128.a");
            try bb.addPlain8("layers.0.experts.1.w2.weight", 0, "experts", 128, 256, 1, 1, null);
        }
        try bb.finish(io, bad_dir, bad_cfg);

        const vb = try readPackVramInfoEx(allocator, io, bad_dir, 1);
        var mock = MockHal{ .allocator = allocator };
        defer mock.deinit();
        const dev = mock.halInterface();
        var arena = try Arena.init(dev, 0, @intCast(vb.weights_bytes_per_rank), .device_cached);
        defer arena.deinit(dev);
        try std.testing.expectError(
            error.UnsupportedFitqRotationBlock,
            loadWeightsFromFitq2Ex(allocator, io, dev, &arena, bad_dir, 1, 0, null, null),
        );
    }
}

test "Mistral5ShardPlan supports non-power-of-2 TP=3 and rejects indivisible dimensions" {
    const t = std.testing;
    var mc = model_config.ModelConfig{
        .arch = .mistral5,
        .quant_format = .hi2_v6_1,
        .vocab_size = 96_000,
        .gdp_n_v_heads = 24,
        .num_attention_heads = 12,
        .intermediate_size = 768,
        .d_rel = 1536,
        .shared_expert_intermediate_size = 384,
    };

    var sum_v: u32 = 0;
    var sum_q: u32 = 0;
    var sum_g: u32 = 0;
    for (0..3) |r| {
        const p = try Mistral5ShardPlan.init(&mc, 3, @intCast(r));
        try t.expectEqual(sum_v, p.vocab.off);
        try t.expectEqual(@as(u32, 32_000), p.vocab.len);
        try t.expectEqual(@as(u32, 8), p.gdp_v_heads.len);
        try t.expectEqual(@as(u32, 4), p.dsa_q_heads.len);
        try t.expectEqual(@as(u32, 256), p.moe_inter.len);
        try t.expectEqual(@as(u32, 512), p.dense_inter.len);
        try t.expectEqual(@as(u32, 128), p.shared_inter.len);
        sum_v += p.vocab.len;
        sum_q += p.dsa_q_heads.len;
        sum_g += p.gdp_v_heads.len;
    }
    try t.expectEqual(mc.vocab_size, sum_v);
    try t.expectEqual(mc.num_attention_heads, sum_q);
    try t.expectEqual(mc.gdp_n_v_heads, sum_g);

    // Indivisible head count fails closed cleanly.
    mc.num_attention_heads = 16;
    try t.expectError(error.UnsupportedTpSharding, Mistral5ShardPlan.init(&mc, 3, 0));
    mc.num_attention_heads = 12;
    mc.vocab_size = 100_000;
    try t.expectError(error.UnsupportedTpSharding, Mistral5ShardPlan.init(&mc, 3, 0));
    try t.expectError(error.InvalidTpWorld, Mistral5ShardPlan.init(&mc, 0, 0));
    try t.expectError(error.InvalidTpWorld, Mistral5ShardPlan.init(&mc, 9, 0));
}
