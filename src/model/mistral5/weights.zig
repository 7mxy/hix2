//! Weight uploader and TP=1/2/4 sharder for Mistral-5-Nano `.hix2pack` checkpoints,
//! supporting both HI2 v6.2 + QAD (`hi2v6blob`) and Native zero-requant MXFP4 (`U8` q4 + `U8` UE8M0 scale).

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const model_config = @import("../../loader/model_config.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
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

pub fn hi2V6AllDescsCid18SoaNoCb3(descs: []const abi.Hix2Hi2V6Desc) bool {
    if (descs.len == 0) return false;
    for (descs) |d| {
        if ((d.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0) return false;
        if ((d.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0) return false;
        if (d.uniform_cid != 18) return false;
    }
    return true;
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
    return .{
        .desc_va = desc_va,
        .desc0 = descs[0],
        .rows = hdr.r_slice,
        .cols = hdr.k_pad,
        .all_soa = hi2V6AllDescsSoa(descs),
        .all_cid18_soa_no_cb3 = hi2V6AllDescsCid18SoaNoCb3(descs),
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
            const w1_up = if (tp_world == 1)
                try uploadHi2V6Blob(allocator, device, arena, w1_full)
            else blk_w1: {
                const sh = try hi2_v6.sliceHi2V6BlobRowSharded(allocator, w1_full, @intCast(e_hid_off), @intCast(e_hid_loc));
                defer allocator.free(sh);
                break :blk_w1 try uploadHi2V6Blob(allocator, device, arena, sh);
            };

            const w2_name = try std.fmt.bufPrint(&nb, "{s}.experts.w2.hi2v6blob", .{prefix});
            const w2_full = try loadEntryAllocReq(allocator, pack, w2_name);
            defer allocator.free(w2_full);
            const w2_up = if (tp_world == 1)
                try uploadHi2V6Blob(allocator, device, arena, w2_full)
            else blk_w2: {
                const sh = try hi2_v6.sliceHi2V6BlobKShard(allocator, w2_full, @intCast(e_hid_off), @intCast(e_hid_loc));
                defer allocator.free(sh);
                break :blk_w2 try uploadHi2V6Blob(allocator, device, arena, sh);
            };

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
    const emode: types.QuantMode = if (is_mtp) .mxfp4 else quant_mode;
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
        .experts = try loadExperts(allocator, device, arena, pack, prefix, emode, n_exp, e_hid, l_lat, tp_world, tp_rank),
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
    weights_bytes_per_rank: u64,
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
    for (blocks_meta) |bm| {
        if (bm.attn_kind == .gdp) n_gdp += 1;
        if (bm.attn_kind == .dsa) n_dsa += 1;
    }
    const has_mtp = pack.getEntry("mtp.linear.f16") != null;
    const has_vision = pack.getEntry("vis.patch_conv.f16") != null;

    var total_weights_bytes: u64 = 0;
    var vis_weights_bytes: u64 = 0;
    for (pack.entries) |ent| {
        // Partitioned tensors scale ~1/tp_world (including tok_embeddings & GDP wk/wv); small replicated tensors stay 1x.
        if (std.mem.startsWith(u8, ent.name, "meta.")) continue;
        if (std.mem.startsWith(u8, ent.name, "vis.")) {
            // Vision weights are loaded solely on TP rank 0.
            vis_weights_bytes += std.mem.alignForward(u64, ent.byte_len, 64);
            continue;
        }
        if (std.mem.indexOf(u8, ent.name, ".routed_down.") != null or
            std.mem.indexOf(u8, ent.name, ".routed_up.") != null or
            std.mem.indexOf(u8, ent.name, ".gate.") != null or
            std.mem.indexOf(u8, ent.name, ".router_biases.") != null or
            std.mem.indexOf(u8, ent.name, ".idx.") != null or
            isDsaWkWvEntry(blocks_meta, ent.name) or
            std.mem.indexOf(u8, ent.name, "_norm") != null or
            std.mem.indexOf(u8, ent.name, "_conn") != null or
            std.mem.indexOf(u8, ent.name, "shortcut_read") != null or
            std.mem.eql(u8, ent.name, "mtp.linear.f16"))
        {
            total_weights_bytes += ent.byte_len;
        } else {
            total_weights_bytes += (ent.byte_len + tp_world - 1) / tp_world;
        }
    }
    // Tight alignment + hi2v6 descriptor + slice-header headroom (~64 MiB).
    // Include rank-0 vision weights in weights_bytes_per_rank; vision scratch arena is accounted separately in VramBreakdown.
    const vis_reserve: u64 = if (has_vision) vis_weights_bytes else 0;
    const padded = total_weights_bytes + vis_reserve + 64 * 1024 * 1024;
    return .{
        .mc = mc,
        .quant_mode = qm,
        .has_mtp = has_mtp,
        .has_vision = has_vision,
        .n_gdp = n_gdp,
        .n_dsa = n_dsa,
        .weights_bytes_per_rank = std.mem.alignForward(u64, padded, 4096),
        .vis_weights_bytes = vis_weights_bytes,
    };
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
    return loadWeightsEx(allocator, device, arena, pack, mc_in, tp_world, tp_rank, true);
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

    const tok_emb = try loadF16MatRowSharded(allocator, device, arena, pack, "tok_embeddings.f16", V, H, tp_world, tp_rank);
    const readout_va = try loadFullRaw(allocator, device, arena, pack, "wide_readout.read_logit.f32");
    const final_norm_va = try loadFullRaw(allocator, device, arena, pack, "final_norm.f16");
    const out_local = try loadF16MatRowSharded(allocator, device, arena, pack, "output.f16", V, H, tp_world, tp_rank);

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
                n_moe += 1;
                bw.moe = try loadShortcutMoeWeights(allocator, device, arena, pack, pfx, quant_mode, mc_in, tp_world, tp_rank, false);
            },
            .none => {},
        }
        blocks[idx] = bw;
    }

    var mtp_w: ?types.MtpWeights = null;
    if (pack.getEntry("mtp.linear.f16") != null) {
        mtp_w = .{
            .norm_h_va = try loadFullRaw(allocator, device, arena, pack, "mtp.norm_h.f16"),
            .norm_e_va = try loadFullRaw(allocator, device, arena, pack, "mtp.norm_e.f16"),
            .linear = try loadF16MatRowSharded(allocator, device, arena, pack, "mtp.linear.f16", H, 2 * H, 1, 0),
            .norm_va = try loadFullRaw(allocator, device, arena, pack, "mtp.norm.f16"),
            .dsa = try loadDsaWeights(allocator, device, arena, pack, "mtp", .mxfp4, mc_in, tp_world, tp_rank, true),
            .moe = try loadShortcutMoeWeights(allocator, device, arena, pack, "mtp", .mxfp4, mc_in, tp_world, tp_rank, true),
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
        .tok_embeddings = tok_emb,
        .wide_readout_logit_va = readout_va,
        .final_norm_va = final_norm_va,
        .output_local = out_local,
        .vocab_start = vocab_start,
        .vocab_local = vocab_local,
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
