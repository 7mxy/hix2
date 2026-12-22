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
const cfgm = @import("config.zig");
const types = @import("types.zig");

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
    const has_mtp = pack.getEntry("mtp.linear.f16") != null;
    const has_vision = pack.getEntry("vis.patch_conv.f16") != null;
    const has_vocab_head = pack.getEntry("output.vocab_v6blob") != null;

    var total_weights_bytes: u64 = 0;
    var moe_experts_bytes: u64 = 0;
    var mtp_bytes: u64 = 0;
    var vis_weights_bytes: u64 = 0;
    for (pack.entries) |ent| {
        // Partitioned tensors scale ~1/tp_world (including tok_embeddings & GDP wk/wv); small replicated tensors stay 1x.
        if (std.mem.startsWith(u8, ent.name, "meta.")) continue;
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
    if (tp_world != 1 and tp_world != 2 and tp_world != 4) return error.UnsupportedTpWorld;
    if (tp_rank >= tp_world) return error.InvalidTpRank;
    if (mc_in.arch != .mistral5) return error.UnsupportedModelArchitecture;

    const quant_mode: types.QuantMode = if (mc_in.quant_format.isHi2V6())
        .hi2_v6
    else if (mc_in.quant_format == .mxfp4)
        .mxfp4
    else
        return error.UnsupportedQuantMethod;

    const blocks_meta = try cfgm.parsePattern(allocator, mc_in.hybridLayerPatternSlice());
    errdefer allocator.free(blocks_meta);

    const blocks = try allocator.alloc(types.BlockWeights, blocks_meta.len);
    errdefer allocator.free(blocks);

    const H: usize = mc_in.hidden_size;
    const V: usize = mc_in.vocab_size;
    if ((V % tp_world) != 0) return error.UnsupportedTpSharding;
    const vocab_local: u32 = @intCast(V / tp_world);
    const vocab_start: u32 = tp_rank * vocab_local;

    var tok_emb_f16: ?types.F16Mat = null;
    var tok_emb_i8: ?types.RowI8Emb = null;
    if (pack.getEntry("tok_embeddings.row_i8") != null) {
        const i8_va = try loadRowSliceRaw(allocator, device, arena, pack, "tok_embeddings.row_i8", 1, vocab_start, vocab_local, H);
        const sc_va = try loadRowSliceRaw(allocator, device, arena, pack, "tok_embeddings.row_scale", 2, vocab_start, vocab_local, 1);
        tok_emb_i8 = .{ .row_i8_va = i8_va, .row_scale_va = sc_va, .rows = vocab_local, .cols = @intCast(H) };
    } else {
        tok_emb_f16 = try loadF16MatRowSharded(allocator, device, arena, pack, "tok_embeddings.f16", V, H, tp_world, tp_rank);
    }

    const readout_va = try loadFullRaw(allocator, device, arena, pack, "wide_readout.read_logit.f32");
    const final_norm_va = try loadFullRaw(allocator, device, arena, pack, "final_norm.f16");

    var out_local: ?types.F16Mat = null;
    var vocab_lm_head: ?types.VocabHeadWeight = null;
    if (pack.getEntry("output.vocab_v6blob") != null) {
        vocab_lm_head = try uploadVocabHead(allocator, device, arena, pack, vocab_start, vocab_local);
    } else {
        out_local = try loadF16MatRowSharded(allocator, device, arena, pack, "output.f16", V, H, tp_world, tp_rank);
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
