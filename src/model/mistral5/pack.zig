//! Streaming `.hix2pack` packer for Mistral-5-Nano (`Mistral5ForCausalLM`, `95B-A7B`),
//! supporting both:
//!   1) HI2 v6.2 + QAD (`u24_p3sum_k3p75` experts + `plain8` projections, `outer_svh=true`)
//!   2) Native zero-requant MXFP4 (`U8` nibbles + `U8` UE8M0 scales + BF16->F16 projections)
//! Includes optional `mtp_layers.0` (`MXFP4` + `F16`) and `tekken.json` (`meta.tokenizer_json`).

const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const st = @import("../../loader/safetensors.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const model_config = @import("../../loader/model_config.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const model_pack = @import("../pack.zig");
const m5_cfg = @import("config.zig");

const readExactFd = util.common.readExactFd;
const addPlan = model_pack.pushPlanSpec;

fn shapeMatches(actual: []const usize, expected: []const usize) bool {
    if (actual.len != expected.len) return false;
    for (actual, expected) |a, e| {
        if (a != e) return false;
    }
    return true;
}

fn hashFileSample(h: *std.crypto.hash.sha2.Sha256, fd: linux.fd_t) !void {
    const end_rc = linux.lseek(fd, 0, linux.SEEK.END);
    if (linux.errno(end_rc) != .SUCCESS) return error.SeekFailed;
    const fsize: u64 = @intCast(end_rc);
    var sz_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &sz_le, fsize, .little);
    h.update(&sz_le);

    if (linux.errno(linux.lseek(fd, 0, linux.SEEK.SET)) != .SUCCESS) return error.SeekFailed;
    var buf: [4096]u8 = undefined;
    const head_want: usize = @min(buf.len, @as(usize, @intCast(fsize)));
    if (head_want > 0) {
        try readExactFd(fd, buf[0..head_want]);
        h.update(buf[0..head_want]);
    }
    if (fsize > buf.len) {
        const tail_off: i64 = @intCast(fsize - buf.len);
        if (linux.errno(linux.lseek(fd, tail_off, linux.SEEK.SET)) != .SUCCESS) return error.SeekFailed;
        try readExactFd(fd, &buf);
        h.update(&buf);
    }
}

fn computePackSourceId(
    allocator: std.mem.Allocator,
    dir: *const st_dir.SafetensorsDir,
    mc: *const model_config.ModelConfig,
    cfg_json_bytes: []const u8,
    gen_json_opt: ?[]const u8,
    tok_bytes_opt: ?[]const u8,
    params_json_opt: ?[]const u8,
    has_vision: bool,
) ![32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(if (mc.quant_format.isHi2V6()) "mistral5v1:hi2v6:" else "mistral5v1:mxfp4:");
    h.update(dir.dir_path);
    h.update("\x00");
    h.update(cfg_json_bytes);
    h.update("\x00");
    if (gen_json_opt) |gb| {
        h.update("gen:1:");
        var glen_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &glen_le, gb.len, .little);
        h.update(&glen_le);
        h.update(gb);
    } else {
        h.update("gen:0:");
    }
    if (tok_bytes_opt) |tb| {
        h.update("tok:1:");
        var tlen_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &tlen_le, tb.len, .little);
        h.update(&tlen_le);
        h.update(tb);
    } else {
        h.update("tok:0:");
    }
    if (params_json_opt) |pb| {
        h.update("params:1:");
        var plen_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &plen_le, pb.len, .little);
        h.update(&plen_le);
        h.update(pb);
    }
    if (has_vision) h.update("vis:1:");

    var cnt_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &cnt_le, dir.shard_names.items.len, .little);
    h.update(&cnt_le);
    for (dir.shard_names.items) |sname| {
        h.update(sname);
        h.update("\x00");
        const sp = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir.dir_path, sname }, 0);
        defer allocator.free(sp);
        const rc = linux.open(sp.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(rc);
        defer _ = linux.close(fd);
        try hashFileSample(&h, fd);
    }
    if (dir.mtp_file != null) {
        h.update("mtp.safetensors\x00");
        const mp = try std.fmt.allocPrintSentinel(allocator, "{s}/mtp.safetensors", .{dir.dir_path}, 0);
        defer allocator.free(mp);
        const mrc = linux.open(mp.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(mrc) == .SUCCESS) {
            const mfd: linux.fd_t = @intCast(mrc);
            defer _ = linux.close(mfd);
            try hashFileSample(&h, mfd);
        }
    }

    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

pub fn expectedPackFlags(mc: *const model_config.ModelConfig) !u32 {
    const qflag: u32 = switch (mc.quant_format) {
        .hi2_v6_0 => hix2pack.PACK_FLAG_HI2_V6,
        .hi2_v6_1 => hix2pack.PACK_FLAG_HI2_V6 | hix2pack.PACK_FLAG_HI2_V6_1,
        .mxfp4 => hix2pack.PACK_FLAG_MXFP4,
        else => return error.UnsupportedQuantMethod,
    };
    return hix2pack.PACK_FLAG_ARCH_MISTRAL5 | qflag;
}

fn readTokenizerBytesOpt(allocator: std.mem.Allocator, model_dir: []const u8) !?[]u8 {
    const cands = [_][]const u8{
        "tekken.json",
        "tokenizer.json",
        "tokenizer-compat/tokenizer.json",
    };
    const trimmed = std.mem.trimEnd(u8, model_dir, "/");
    for (cands) |rel| {
        const p = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ trimmed, rel });
        defer allocator.free(p);
        if (try model_config.readSmallFilePosix(allocator, p, 96 * 1024 * 1024)) |bytes| {
            return bytes;
        }
    }
    return null;
}

fn addLinearPlan(
    allocator: std.mem.Allocator,
    specs: *std.ArrayList(model_pack.PlanSpec),
    dir: *st_dir.SafetensorsDir,
    mc: *const model_config.ModelConfig,
    src_prefix: []const u8,
    dst_prefix: []const u8,
    rows: usize,
    cols: usize,
) !void {
    var nb: [256]u8 = undefined;
    if (mc.quant_format.isHi2V6()) {
        const nbytes = try hi2_blob.measureSingleHi2V6BlobBytes(dir, src_prefix, mc.hi2_rot_in, mc.hi2_blk_k);
        const dst_k = try std.fmt.bufPrint(&nb, "{s}.hi2v6blob", .{dst_prefix});
        try addPlan(allocator, specs, dst_k, .u8, &.{@intCast(nbytes)});
    } else {
        const dst_k = try std.fmt.bufPrint(&nb, "{s}.f16", .{dst_prefix});
        try addPlan(allocator, specs, dst_k, .f16, &.{ rows, cols });
    }
}

fn writeLinearEntry(
    allocator: std.mem.Allocator,
    sw: *hix2pack.PackStreamWriter,
    dir: *st_dir.SafetensorsDir,
    mc: *const model_config.ModelConfig,
    src_prefix: []const u8,
    dst_prefix: []const u8,
    rows: usize,
    cols: usize,
) !void {
    var kb: [256]u8 = undefined;
    var nb: [256]u8 = undefined;
    if (mc.quant_format.isHi2V6()) {
        const blob = try hi2_blob.packSingleHi2V6BlobFromDir(
            allocator,
            dir,
            src_prefix,
            mc.hi2_rot_in,
            mc.hi2_rot_out,
            mc.hi2_outer_svh,
            mc.hi2_col_seed,
            mc.hi2_row_seed,
            mc.hi2_blk_k,
        );
        defer allocator.free(blob);
        const dst_k = try std.fmt.bufPrint(&nb, "{s}.hi2v6blob", .{dst_prefix});
        try sw.writeNextEntry(dst_k, blob);
    } else {
        const src_k = try std.fmt.bufPrint(&kb, "{s}.weight", .{src_prefix});
        const res = try st_dir.getTensorReq(dir, src_k);
        if (!shapeMatches(res.meta.shapeSlice(), &.{ rows, cols })) return error.ShapeMismatch;
        const b = try st_dir.tensorBytesConverted(allocator, res, .f16);
        defer allocator.free(b);
        const dst_k = try std.fmt.bufPrint(&nb, "{s}.f16", .{dst_prefix});
        try sw.writeNextEntry(dst_k, b);
    }
}

fn writeConvEntry(
    allocator: std.mem.Allocator,
    sw: *hix2pack.PackStreamWriter,
    dir: *st_dir.SafetensorsDir,
    src_k: []const u8,
    dst_k: []const u8,
    dt: st.DType,
    expected_shape: []const usize,
) !void {
    const res = try st_dir.getTensorReq(dir, src_k);
    if (!shapeMatches(res.meta.shapeSlice(), expected_shape)) return error.ShapeMismatch;
    const b = try st_dir.tensorBytesConverted(allocator, res, dt);
    defer allocator.free(b);
    try sw.writeNextEntry(dst_k, b);
}

fn writePatchConvF16(
    allocator: std.mem.Allocator,
    sw: *hix2pack.PackStreamWriter,
    dir: *st_dir.SafetensorsDir,
    src_k: []const u8,
    dst_k: []const u8,
    out_ch: usize,
    ps: usize,
    patch_k_pad: usize,
) !void {
    const res = try st_dir.getTensorReq(dir, src_k);
    if (!shapeMatches(res.meta.shapeSlice(), &.{ out_ch, 3, ps, ps })) return error.ShapeMismatch;
    const raw = try st_dir.tensorBytesConverted(allocator, res, .f16);
    defer allocator.free(raw);
    const patch_k = 3 * ps * ps;
    if (patch_k_pad == patch_k) {
        try sw.writeNextEntry(dst_k, raw);
        return;
    }
    const row_src_bytes = patch_k * 2;
    const row_dst_bytes = patch_k_pad * 2;
    const padded = try allocator.alloc(u8, out_ch * row_dst_bytes);
    defer allocator.free(padded);
    @memset(padded, 0);
    for (0..out_ch) |r| {
        @memcpy(
            padded[r * row_dst_bytes .. r * row_dst_bytes + row_src_bytes],
            raw[r * row_src_bytes .. (r + 1) * row_src_bytes],
        );
    }
    try sw.writeNextEntry(dst_k, padded);
}

fn writeStackedF16(
    allocator: std.mem.Allocator,
    sw: *hix2pack.PackStreamWriter,
    dir: *st_dir.SafetensorsDir,
    src_keys: []const []const u8,
    dst_k: []const u8,
    rows_per: []const usize,
    cols: usize,
) !void {
    var total_bytes: usize = 0;
    for (rows_per) |r| total_bytes += r * cols * 2;
    const buf = try allocator.alloc(u8, total_bytes);
    defer allocator.free(buf);
    var off: usize = 0;
    for (src_keys, rows_per) |sk, r| {
        const res = try st_dir.getTensorReq(dir, sk);
        if (!shapeMatches(res.meta.shapeSlice(), &.{ r, cols })) return error.ShapeMismatch;
        const b = try st_dir.tensorBytesConverted(allocator, res, .f16);
        defer allocator.free(b);
        const want = r * cols * 2;
        if (b.len != want) return error.ShapeMismatch;
        @memcpy(buf[off .. off + want], b);
        off += want;
    }
    try sw.writeNextEntry(dst_k, buf);
}

fn writeStackedMxfp4Experts(
    allocator: std.mem.Allocator,
    sw: *hix2pack.PackStreamWriter,
    dir: *st_dir.SafetensorsDir,
    layer_prefix: []const u8,
    weight_name: []const u8,
    dst_base: []const u8,
    num_experts: usize,
    rows: usize,
    cols: usize,
) !void {
    if ((cols % 32) != 0) return error.InvalidWeightShape;
    const q_cols = cols / 2;
    const s_cols = cols / 32;
    const q_per_e = rows * q_cols;
    const s_per_e = rows * s_cols;

    var kb: [256]u8 = undefined;
    var nb: [256]u8 = undefined;

    {
        const q_all = try allocator.alloc(u8, num_experts * q_per_e);
        defer allocator.free(q_all);
        for (0..num_experts) |e| {
            const k = try std.fmt.bufPrint(&kb, "{s}.experts.{d}.{s}.weight", .{ layer_prefix, e, weight_name });
            const res = try st_dir.getTensorReq(dir, k);
            if (res.meta.dtype != .u8 or !shapeMatches(res.meta.shapeSlice(), &.{ rows, q_cols })) return error.ShapeMismatch;
            @memcpy(q_all[e * q_per_e ..][0..q_per_e], res.bytes);
        }
        const dst_q = try std.fmt.bufPrint(&nb, "{s}.q4", .{dst_base});
        try sw.writeNextEntry(dst_q, q_all);
    }

    {
        const s_all = try allocator.alloc(u8, num_experts * s_per_e);
        defer allocator.free(s_all);
        for (0..num_experts) |e| {
            const k = try std.fmt.bufPrint(&kb, "{s}.experts.{d}.{s}.weight_scale", .{ layer_prefix, e, weight_name });
            const res = try st_dir.getTensorReq(dir, k);
            if ((res.meta.dtype != .u8 and res.meta.dtype != .f8_e8m0) or !shapeMatches(res.meta.shapeSlice(), &.{ rows, s_cols })) return error.ShapeMismatch;
            @memcpy(s_all[e * s_per_e ..][0..s_per_e], res.bytes);
        }
        const dst_s = try std.fmt.bufPrint(&nb, "{s}.scale", .{dst_base});
        try sw.writeNextEntry(dst_s, s_all);
    }
}

pub fn packMistral5CheckpointAtomic(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    var cfgs = try model_pack.loadModelConfigs(allocator, model_dir, true);
    defer cfgs.deinit(allocator);
    if (cfgs.mc.arch != .mistral5) return error.UnsupportedModelArchitecture;
    try cfgs.mc.validateKernelSupport();

    const dir_trim = std.mem.trimEnd(u8, model_dir, "/");
    var sdir = try st_dir.SafetensorsDir.open(allocator, dir_trim);
    defer sdir.deinit();

    const tok_bytes_opt = try readTokenizerBytesOpt(allocator, dir_trim);
    defer if (tok_bytes_opt) |tb| allocator.free(tb);

    const params_path = try std.fmt.allocPrint(allocator, "{s}/params.json", .{dir_trim});
    defer allocator.free(params_path);
    const params_bytes_opt = try model_config.readSmallFilePosix(allocator, params_path, 4 * 1024 * 1024);
    defer if (params_bytes_opt) |pb| allocator.free(pb);

    const has_vision = (try sdir.getTensor("vision_encoder.patch_conv.weight")) != null;
    const cfg_bytes = cfgs.cfg_json orelse return error.MissingConfigJson;
    const src_id = try computePackSourceId(allocator, &sdir, &cfgs.mc, cfg_bytes, cfgs.gen_json, tok_bytes_opt, params_bytes_opt, has_vision);
    const flags = try expectedPackFlags(&cfgs.mc);

    if (model_pack.checkExistingPack(allocator, out_pack_path, flags, &src_id)) |existing_hdr| {
        out.print("[pack-mistral5] reusing up-to-date pack {s} ({d} entries)\n", .{ out_pack_path, existing_hdr.num_entries }) catch {};
        out.flush() catch {};
        return existing_hdr;
    }

    const lock = try model_pack.PackLock.acquire(allocator, out_pack_path);
    defer lock.release();

    if (model_pack.checkExistingPack(allocator, out_pack_path, flags, &src_id)) |existing_hdr| {
        return existing_hdr;
    }

    const tmp_path_z = try model_pack.allocTmpPathZ(allocator, out_pack_path);
    defer allocator.free(tmp_path_z);

    var cleaned = false;
    errdefer if (!cleaned) {
        _ = linux.unlink(tmp_path_z.ptr);
    };

    const hdr = try packMistral5ToPathEx(allocator, &sdir, &cfgs.mc, cfg_bytes, cfgs.gen_json, tok_bytes_opt, params_bytes_opt, &src_id, tmp_path_z, out);
    try model_pack.renameTmpOver(allocator, tmp_path_z, out_pack_path);
    cleaned = true;
    return hdr;
}

pub fn packMistral5ToPath(
    allocator: std.mem.Allocator,
    dir: *st_dir.SafetensorsDir,
    mc: *const model_config.ModelConfig,
    cfg_json_bytes: []const u8,
    gen_json_bytes: ?[]const u8,
    tok_json_bytes: ?[]const u8,
    src_id: *const [32]u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    return packMistral5ToPathEx(allocator, dir, mc, cfg_json_bytes, gen_json_bytes, tok_json_bytes, null, src_id, out_pack_path, out);
}

pub fn packMistral5ToPathEx(
    allocator: std.mem.Allocator,
    dir: *st_dir.SafetensorsDir,
    mc: *const model_config.ModelConfig,
    cfg_json_bytes: []const u8,
    gen_json_bytes: ?[]const u8,
    tok_json_bytes: ?[]const u8,
    params_json_bytes: ?[]const u8,
    src_id: *const [32]u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    const blocks = try m5_cfg.parsePattern(allocator, mc.hybridLayerPatternSlice());
    defer allocator.free(blocks);

    const H: usize = mc.hidden_size;
    const V: usize = mc.vocab_size;
    const S: usize = mc.wide_residual_streams;
    const D_dense: usize = mc.d_rel;
    const n_exp: usize = mc.n_routed_experts;
    const E_hid: usize = mc.intermediate_size;
    const E_sh: usize = mc.shared_expert_intermediate_size;
    const L_lat: usize = mc.moe_latent_dim;

    // GDP dims
    const gdp_nqk: usize = mc.gdp_n_qk_heads;
    const gdp_nv: usize = mc.gdp_n_v_heads;
    const gdp_dqk: usize = mc.gdp_qk_head_dim;
    const gdp_dv: usize = mc.gdp_v_head_dim;
    const gdp_nhh: usize = mc.gdp_num_householder;
    const gdp_conv_k: usize = mc.gdp_conv_kernel_size;
    const gdp_q_dim: usize = gdp_nqk * gdp_dqk;
    const gdp_k_dim: usize = gdp_nhh * gdp_nqk * gdp_dqk;
    const gdp_v_dim: usize = gdp_nhh * gdp_nv * gdp_dv;
    const gdp_o_dim: usize = gdp_nv * gdp_dv;

    // DSA dims
    const dsa_nq: usize = mc.num_attention_heads;
    const dsa_nkv: usize = mc.num_key_value_heads;
    const dsa_hd: usize = mc.head_dim;
    const idx_nh: usize = mc.dsa_n_heads;
    const idx_hd: usize = mc.dsa_head_dim;

    const flags = try expectedPackFlags(mc);
    const has_mtp = (try dir.getTensor("mtp_linear.weight")) != null;
    const emb_i8_mode = (try dir.getTensor("tok_embeddings.hi2v5_row_i8")) != null;
    const head_vh_mode = mc.quant_format.isHi2V6() and (try hi2_blob.hasVocabHeadInDir(dir, "output"));
    const mtp_hi2v6_mode = has_mtp and mc.quant_format.isHi2V6() and ((try dir.getTensor("mtp_layers.0.experts.0.w1.hi2v6_codes")) != null);
    const has_vision = (try dir.getTensor("vision_encoder.patch_conv.weight")) != null;
    const has_pre_mm_norm = has_vision and ((try dir.getTensor("pre_mm_projector_norm.weight")) != null);
    const vis_h: usize = mc.vis_hidden_size;
    const vis_i: usize = mc.vis_intermediate_size;
    const vis_l: usize = mc.vis_num_hidden_layers;
    const vis_ps: usize = mc.vis_patch_size;
    const vis_ms: usize = mc.vis_spatial_merge_size;
    const vis_patch_k: usize = 3 * vis_ps * vis_ps;
    const vis_patch_k_pad: usize = std.mem.alignForward(usize, vis_patch_k, 8);
    const vis_merge_in: usize = vis_h * vis_ms * vis_ms;

    var specs = std.ArrayList(model_pack.PlanSpec).empty;
    defer model_pack.deinitPlanSpecs(allocator, &specs);

    var lbuf: [64]u8 = undefined;
    var kb: [256]u8 = undefined;
    var nb: [256]u8 = undefined;

    if (emb_i8_mode) {
        const emb_i8_r = try st_dir.getTensorReq(dir, "tok_embeddings.hi2v5_row_i8");
        if (emb_i8_r.meta.dtype != .i8 or !shapeMatches(emb_i8_r.meta.shapeSlice(), &.{ V, H })) return error.ShapeMismatch;
        const emb_sc_r = try st_dir.getTensorReq(dir, "tok_embeddings.hi2v5_row_scale");
        if (!shapeMatches(emb_sc_r.meta.shapeSlice(), &.{V})) return error.ShapeMismatch;
        try addPlan(allocator, &specs, "tok_embeddings.row_i8", .i8, &.{ V, H });
        try addPlan(allocator, &specs, "tok_embeddings.row_scale", .f16, &.{V});
    } else {
        try addPlan(allocator, &specs, "tok_embeddings.f16", .f16, &.{ V, H });
    }
    try addPlan(allocator, &specs, "wide_readout.read_logit.f32", .f32, &.{S});
    try addPlan(allocator, &specs, "final_norm.f16", .f16, &.{H});
    if (head_vh_mode) {
        const out_bytes = try hi2_blob.measureSingleVocabHeadBlobBytes(
            allocator,
            dir,
            "output",
            mc.hi2_rot_in,
            mc.hi2_rot_out,
            mc.hi2_col_seed,
            mc.hi2_row_seed,
            mc.hi2_blk_k,
        );
        try addPlan(allocator, &specs, "output.vocab_v6blob", .u8, &.{@intCast(out_bytes)});
    } else {
        try addPlan(allocator, &specs, "output.f16", .f16, &.{ V, H });
    }

    for (blocks) |b| {
        const bi = b.block_index;
        const si = b.src_layer_index;
        const lpfx = try std.fmt.bufPrint(&lbuf, "layers.{d}", .{si});

        switch (b.attn_kind) {
            .gdp => {
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.f16", .{bi}), .f16, &.{H});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.read.f32", .{bi}), .f32, &.{S});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.ret.f32", .{bi}), .f32, &.{S});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.write.f32", .{bi}), .f32, &.{S});

                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wq", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wq", .{bi}), gdp_q_dim, H);
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wk", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wk", .{bi}), gdp_k_dim, H);
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wv", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wv", .{bi}), gdp_v_dim, H);
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wo_gate", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wo_gate", .{bi}), gdp_o_dim, H);
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wo", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wo", .{bi}), H, gdp_o_dim);
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn.w_decay.f16", .{bi}), .f16, &.{ gdp_nv, H });
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn.w_beta.f16", .{bi}), .f16, &.{ gdp_nhh * gdp_nv, H });
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn.q_conv1d.f16", .{bi}), .f16, &.{ gdp_q_dim, gdp_conv_k });
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn.k_conv1d.f16", .{bi}), .f16, &.{ gdp_k_dim, gdp_conv_k });
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn.v_conv1d.f16", .{bi}), .f16, &.{ gdp_v_dim, gdp_conv_k });
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn.a_log.f32", .{bi}), .f32, &.{gdp_nv});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn.dt_bias.f32", .{bi}), .f32, &.{gdp_nv});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn.o_norm.f16", .{bi}), .f16, &.{gdp_o_dim});
            },
            .dsa => {
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.f16", .{bi}), .f16, &.{H});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.read.f32", .{bi}), .f32, &.{S});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.ret.f32", .{bi}), .f32, &.{S});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.write.f32", .{bi}), .f32, &.{S});

                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wq", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wq", .{bi}), dsa_nq * dsa_hd, H);
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wk", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wk", .{bi}), dsa_nkv * dsa_hd, H);
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wv", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wv", .{bi}), dsa_nkv * dsa_hd, H);
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wo", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wo", .{bi}), H, dsa_nq * dsa_hd);
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.indexer.wq_b", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.idx.wq_b", .{bi}), idx_nh * idx_hd, H);
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.indexer.wk", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.idx.wk", .{bi}), idx_hd, H);
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.idx.q_norm_w.f16", .{bi}), .f16, &.{H});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.idx.q_norm_b.f16", .{bi}), .f16, &.{H});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.idx.k_norm_w.f16", .{bi}), .f16, &.{idx_hd});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.idx.k_norm_b.f16", .{bi}), .f16, &.{idx_hd});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.idx.weights_proj.f16", .{bi}), .f16, &.{ idx_nh, H });
            },
            .none => {},
        }

        switch (b.ffn_kind) {
            .dense => {
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.f16", .{bi}), .f16, &.{H});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.read.f32", .{bi}), .f32, &.{S});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.ret.f32", .{bi}), .f32, &.{S});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.write.f32", .{bi}), .f32, &.{S});
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.ffn.ffn.w1", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.ffn.w1", .{bi}), D_dense, H);
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.ffn.ffn.w2", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.ffn.w2", .{bi}), H, D_dense);
            },
            .shortcut_moe => {
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.f16", .{bi}), .f16, &.{H});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.read.f32", .{bi}), .f32, &.{S});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.ret.f32", .{bi}), .f32, &.{S});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.write.f32", .{bi}), .f32, &.{S});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.shortcut_read.f32", .{bi}), .f32, &.{S});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.shortcut_norm.f16", .{bi}), .f16, &.{H});
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.gate.f16", .{bi}), .f16, &.{ n_exp, H });
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.router_biases.f32", .{bi}), .f32, &.{n_exp});
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.shared_experts.w1", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.shared.w1", .{bi}), E_sh, H);
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.shared_experts.w2", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.shared.w2", .{bi}), H, E_sh);
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.routed_expert_down_proj", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.routed_down", .{bi}), L_lat, H);
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.routed_norm.f16", .{bi}), .f16, &.{L_lat});
                try addLinearPlan(allocator, &specs, dir, mc, try std.fmt.bufPrint(&kb, "{s}.routed_expert_up_proj", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.routed_up", .{bi}), H, L_lat);

                if (mc.quant_format.isHi2V6()) {
                    const w1_b = try hi2_blob.measurePerExpertHi2V6BlobBytes(allocator, dir, lpfx, "w1", n_exp, @intCast(E_hid), @intCast(L_lat), mc.hi2_rot_in, mc.hi2_blk_k);
                    const w2_b = try hi2_blob.measurePerExpertHi2V6BlobBytes(allocator, dir, lpfx, "w2", n_exp, @intCast(L_lat), @intCast(E_hid), mc.hi2_rot_in, mc.hi2_blk_k);
                    try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.experts.w1.hi2v6blob", .{bi}), .u8, &.{@intCast(w1_b)});
                    try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.experts.w2.hi2v6blob", .{bi}), .u8, &.{@intCast(w2_b)});
                } else {
                    try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.experts.w1.q4", .{bi}), .u8, &.{ n_exp, E_hid, L_lat / 2 });
                    try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.experts.w1.scale", .{bi}), .u8, &.{ n_exp, E_hid, L_lat / 32 });
                    try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.experts.w2.q4", .{bi}), .u8, &.{ n_exp, L_lat, E_hid / 2 });
                    try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "blk.{d}.experts.w2.scale", .{bi}), .u8, &.{ n_exp, L_lat, E_hid / 32 });
                }
            },
            .none => {},
        }
    }

    if (has_mtp) {
        try addPlan(allocator, &specs, "mtp.norm_h.f16", .f16, &.{H});
        try addPlan(allocator, &specs, "mtp.norm_e.f16", .f16, &.{H});
        try addPlan(allocator, &specs, "mtp.linear.f16", .f16, &.{ H, 2 * H });
        try addPlan(allocator, &specs, "mtp.norm.f16", .f16, &.{H});
        try addPlan(allocator, &specs, "mtp.attn_norm.f16", .f16, &.{H});
        try addPlan(allocator, &specs, "mtp.attn.wq.f16", .f16, &.{ dsa_nq * dsa_hd, H });
        try addPlan(allocator, &specs, "mtp.attn.wk.f16", .f16, &.{ dsa_nkv * dsa_hd, H });
        try addPlan(allocator, &specs, "mtp.attn.wv.f16", .f16, &.{ dsa_nkv * dsa_hd, H });
        try addPlan(allocator, &specs, "mtp.attn.wo.f16", .f16, &.{ H, dsa_nq * dsa_hd });
        try addPlan(allocator, &specs, "mtp.idx.wq_b.f16", .f16, &.{ idx_nh * idx_hd, H });
        try addPlan(allocator, &specs, "mtp.idx.wk.f16", .f16, &.{ idx_hd, H });
        try addPlan(allocator, &specs, "mtp.idx.q_norm_w.f16", .f16, &.{H});
        try addPlan(allocator, &specs, "mtp.idx.q_norm_b.f16", .f16, &.{H});
        try addPlan(allocator, &specs, "mtp.idx.k_norm_w.f16", .f16, &.{idx_hd});
        try addPlan(allocator, &specs, "mtp.idx.k_norm_b.f16", .f16, &.{idx_hd});
        try addPlan(allocator, &specs, "mtp.idx.weights_proj.f16", .f16, &.{ idx_nh, H });
        try addPlan(allocator, &specs, "mtp.ffn_norm.f16", .f16, &.{H});
        try addPlan(allocator, &specs, "mtp.shortcut_norm.f16", .f16, &.{H});
        try addPlan(allocator, &specs, "mtp.gate.f16", .f16, &.{ n_exp, H });
        try addPlan(allocator, &specs, "mtp.router_biases.f32", .f32, &.{n_exp});
        try addPlan(allocator, &specs, "mtp.shared.w1.f16", .f16, &.{ E_sh, H });
        try addPlan(allocator, &specs, "mtp.shared.w2.f16", .f16, &.{ H, E_sh });
        try addPlan(allocator, &specs, "mtp.routed_down.f16", .f16, &.{ L_lat, H });
        try addPlan(allocator, &specs, "mtp.routed_norm.f16", .f16, &.{L_lat});
        try addPlan(allocator, &specs, "mtp.routed_up.f16", .f16, &.{ H, L_lat });
        if (mtp_hi2v6_mode) {
            const mtp_w1_b = try hi2_blob.measurePerExpertHi2V6BlobBytes(allocator, dir, "mtp_layers.0", "w1", n_exp, @intCast(E_hid), @intCast(L_lat), mc.hi2_rot_in, mc.hi2_blk_k);
            const mtp_w2_b = try hi2_blob.measurePerExpertHi2V6BlobBytes(allocator, dir, "mtp_layers.0", "w2", n_exp, @intCast(L_lat), @intCast(E_hid), mc.hi2_rot_in, mc.hi2_blk_k);
            try addPlan(allocator, &specs, "mtp.experts.w1.hi2v6blob", .u8, &.{@intCast(mtp_w1_b)});
            try addPlan(allocator, &specs, "mtp.experts.w2.hi2v6blob", .u8, &.{@intCast(mtp_w2_b)});
        } else {
            try addPlan(allocator, &specs, "mtp.experts.w1.q4", .u8, &.{ n_exp, E_hid, L_lat / 2 });
            try addPlan(allocator, &specs, "mtp.experts.w1.scale", .u8, &.{ n_exp, E_hid, L_lat / 32 });
            try addPlan(allocator, &specs, "mtp.experts.w2.q4", .u8, &.{ n_exp, L_lat, E_hid / 2 });
            try addPlan(allocator, &specs, "mtp.experts.w2.scale", .u8, &.{ n_exp, L_lat, E_hid / 32 });
        }
    }

    if (has_vision) {
        try addPlan(allocator, &specs, "vis.patch_conv.f16", .f16, &.{ vis_h, vis_patch_k_pad });
        try addPlan(allocator, &specs, "vis.ln_pre.f16", .f16, &.{vis_h});
        for (0..vis_l) |vi| {
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "vis.blk.{d}.attn_norm.f16", .{vi}), .f16, &.{vis_h});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "vis.blk.{d}.wqkv.f16", .{vi}), .f16, &.{ 3 * vis_h, vis_h });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "vis.blk.{d}.wo.f16", .{vi}), .f16, &.{ vis_h, vis_h });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "vis.blk.{d}.ffn_norm.f16", .{vi}), .f16, &.{vis_h});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "vis.blk.{d}.w13.f16", .{vi}), .f16, &.{ 2 * vis_i, vis_h });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nb, "vis.blk.{d}.w2.f16", .{vi}), .f16, &.{ vis_h, vis_i });
        }
        if (has_pre_mm_norm) {
            try addPlan(allocator, &specs, "vis.pre_mm_norm.f16", .f16, &.{vis_h});
        }
        try addPlan(allocator, &specs, "vis.patch_merger.f16", .f16, &.{ vis_h, vis_merge_in });
        try addPlan(allocator, &specs, "vis.adapter.w_in.f16", .f16, &.{ H, vis_h });
        try addPlan(allocator, &specs, "vis.adapter.w_out.f16", .f16, &.{ H, H });
    }

    try addPlan(allocator, &specs, "meta.config_json", .u8, &.{cfg_json_bytes.len});
    try addPlan(allocator, &specs, "meta.source_id", .u8, &.{src_id.len});
    if (gen_json_bytes) |gb| try addPlan(allocator, &specs, "meta.generation_config_json", .u8, &.{gb.len});
    if (tok_json_bytes) |tb| try addPlan(allocator, &specs, "meta.tokenizer_json", .u8, &.{tb.len});
    if (params_json_bytes) |pb| try addPlan(allocator, &specs, "meta.params_json", .u8, &.{pb.len});

    const plan_items = try model_pack.allocPlanItems(allocator, specs.items);
    defer allocator.free(plan_items);

    const meta = hix2pack.ModelMeta{
        .tp_world = 1,
        .tp_rank = 0,
        .hidden_size = @intCast(H),
        .num_layers = @intCast(blocks.len),
        .vocab_size = @intCast(V),
        .n_experts = @intCast(n_exp),
        .intermediate_size = @intCast(E_hid),
        .flags = flags,
    };

    const out_path_z = try allocator.allocSentinel(u8, out_pack_path.len, 0);
    defer allocator.free(out_path_z);
    @memcpy(out_path_z, out_pack_path);

    var sw = try hix2pack.PackStreamWriter.beginExclusive(allocator, out_pack_path, meta, plan_items);
    var finished = false;
    errdefer if (!finished) {
        _ = linux.unlink(out_path_z.ptr);
    };
    defer sw.deinit();

    out.print("[pack-mistral5] streaming {d} entries ({s}) -> {s}\n", .{
        specs.items.len,
        if (mc.quant_format.isHi2V6()) "hi2_v6" else "mxfp4",
        out_pack_path,
    }) catch {};
    out.flush() catch {};

    if (emb_i8_mode) {
        try writeConvEntry(allocator, &sw, dir, "tok_embeddings.hi2v5_row_i8", "tok_embeddings.row_i8", .i8, &.{ V, H });
        try writeConvEntry(allocator, &sw, dir, "tok_embeddings.hi2v5_row_scale", "tok_embeddings.row_scale", .f16, &.{V});
    } else {
        try writeConvEntry(allocator, &sw, dir, "tok_embeddings.weight", "tok_embeddings.f16", .f16, &.{ V, H });
    }
    try writeConvEntry(allocator, &sw, dir, "wide_residual_readout.read_logit", "wide_readout.read_logit.f32", .f32, &.{S});
    try writeConvEntry(allocator, &sw, dir, "norm.weight", "final_norm.f16", .f16, &.{H});
    if (head_vh_mode) {
        const out_blob = try hi2_blob.packSingleVocabHeadBlobFromDir(
            allocator,
            dir,
            "output",
            mc.hi2_rot_in,
            mc.hi2_rot_out,
            mc.hi2_col_seed,
            mc.hi2_row_seed,
            mc.hi2_blk_k,
        );
        defer allocator.free(out_blob);
        try sw.writeNextEntry("output.vocab_v6blob", out_blob);
    } else {
        try writeConvEntry(allocator, &sw, dir, "output.weight", "output.f16", .f16, &.{ V, H });
    }

    for (blocks) |b| {
        const bi = b.block_index;
        const si = b.src_layer_index;
        const lpfx = try std.fmt.bufPrint(&lbuf, "layers.{d}", .{si});

        switch (b.attn_kind) {
            .gdp => {
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention_norm.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.f16", .{bi}), .f16, &.{H});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention_connection.reader.read_logit", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.read.f32", .{bi}), .f32, &.{S});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention_connection.writer.discount.retention_logit", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.ret.f32", .{bi}), .f32, &.{S});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention_connection.writer.write_logit", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.write.f32", .{bi}), .f32, &.{S});

                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wq", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wq", .{bi}), gdp_q_dim, H);
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wk", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wk", .{bi}), gdp_k_dim, H);
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wv", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wv", .{bi}), gdp_v_dim, H);
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wo_gate", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wo_gate", .{bi}), gdp_o_dim, H);
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wo", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wo", .{bi}), H, gdp_o_dim);
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention.w_decay.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.w_decay.f16", .{bi}), .f16, &.{ gdp_nv, H });
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention.w_beta.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.w_beta.f16", .{bi}), .f16, &.{ gdp_nhh * gdp_nv, H });
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention.q_conv1d.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.q_conv1d.f16", .{bi}), .f16, &.{ gdp_q_dim, gdp_conv_k });
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention.k_conv1d.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.k_conv1d.f16", .{bi}), .f16, &.{ gdp_k_dim, gdp_conv_k });
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention.v_conv1d.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.v_conv1d.f16", .{bi}), .f16, &.{ gdp_v_dim, gdp_conv_k });
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention.decay.A_log", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.a_log.f32", .{bi}), .f32, &.{gdp_nv});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention.decay.dt_bias", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.dt_bias.f32", .{bi}), .f32, &.{gdp_nv});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention.o_norm.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.o_norm.f16", .{bi}), .f16, &.{gdp_o_dim});
            },
            .dsa => {
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention_norm.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.f16", .{bi}), .f16, &.{H});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention_connection.reader.read_logit", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.read.f32", .{bi}), .f32, &.{S});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention_connection.writer.discount.retention_logit", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.ret.f32", .{bi}), .f32, &.{S});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention_connection.writer.write_logit", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn_conn.write.f32", .{bi}), .f32, &.{S});

                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wq", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wq", .{bi}), dsa_nq * dsa_hd, H);
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wk", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wk", .{bi}), dsa_nkv * dsa_hd, H);
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wv", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wv", .{bi}), dsa_nkv * dsa_hd, H);
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.wo", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.attn.wo", .{bi}), H, dsa_nq * dsa_hd);
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.indexer.wq_b", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.idx.wq_b", .{bi}), idx_nh * idx_hd, H);
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.attention.indexer.wk", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.idx.wk", .{bi}), idx_hd, H);
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention.indexer.q_input_norm.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.idx.q_norm_w.f16", .{bi}), .f16, &.{H});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention.indexer.q_input_norm.bias", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.idx.q_norm_b.f16", .{bi}), .f16, &.{H});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention.indexer.k_norm.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.idx.k_norm_w.f16", .{bi}), .f16, &.{idx_hd});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention.indexer.k_norm.bias", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.idx.k_norm_b.f16", .{bi}), .f16, &.{idx_hd});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.attention.indexer.weights_proj.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.idx.weights_proj.f16", .{bi}), .f16, &.{ idx_nh, H });
            },
            .none => {},
        }

        switch (b.ffn_kind) {
            .dense => {
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.ffn_norm.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.f16", .{bi}), .f16, &.{H});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.ffn_connection.reader.read_logit", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.read.f32", .{bi}), .f32, &.{S});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.ffn_connection.writer.discount.retention_logit", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.ret.f32", .{bi}), .f32, &.{S});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.ffn_connection.writer.write_logit", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.write.f32", .{bi}), .f32, &.{S});
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.ffn.ffn.w1", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.ffn.w1", .{bi}), D_dense, H);
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.ffn.ffn.w2", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.ffn.w2", .{bi}), H, D_dense);
            },
            .shortcut_moe => {
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.ffn_norm.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.f16", .{bi}), .f16, &.{H});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.ffn_connection.reader.read_logit", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.read.f32", .{bi}), .f32, &.{S});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.ffn_connection.writer.discount.retention_logit", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.ret.f32", .{bi}), .f32, &.{S});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.ffn_connection.writer.write_logit", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.ffn_conn.write.f32", .{bi}), .f32, &.{S});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.shortcut_moe_reader.read_logit", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.shortcut_read.f32", .{bi}), .f32, &.{S});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.shortcut_moe_pre_norm.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.shortcut_norm.f16", .{bi}), .f16, &.{H});
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.gate.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.gate.f16", .{bi}), .f16, &.{ n_exp, H });
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.router_biases", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.router_biases.f32", .{bi}), .f32, &.{n_exp});
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.shared_experts.w1", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.shared.w1", .{bi}), E_sh, H);
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.shared_experts.w2", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.shared.w2", .{bi}), H, E_sh);
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.routed_expert_down_proj", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.routed_down", .{bi}), L_lat, H);
                try writeConvEntry(allocator, &sw, dir, try std.fmt.bufPrint(&kb, "{s}.routed_expert_norm.weight", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.routed_norm.f16", .{bi}), .f16, &.{L_lat});
                try writeLinearEntry(allocator, &sw, dir, mc, try std.fmt.bufPrint(&kb, "{s}.routed_expert_up_proj", .{lpfx}), try std.fmt.bufPrint(&nb, "blk.{d}.routed_up", .{bi}), H, L_lat);

                if (mc.quant_format.isHi2V6()) {
                    const w1_blob = try hi2_blob.packPerExpertHi2V6BlobFromDir(allocator, dir, lpfx, "w1", n_exp, @intCast(E_hid), @intCast(L_lat), mc.hi2_rot_in, mc.hi2_rot_out, mc.hi2_outer_svh, mc.hi2_col_seed, mc.hi2_row_seed, mc.hi2_blk_k);
                    defer allocator.free(w1_blob);
                    try sw.writeNextEntry(try std.fmt.bufPrint(&nb, "blk.{d}.experts.w1.hi2v6blob", .{bi}), w1_blob);

                    const w2_blob = try hi2_blob.packPerExpertHi2V6BlobFromDir(allocator, dir, lpfx, "w2", n_exp, @intCast(L_lat), @intCast(E_hid), mc.hi2_rot_in, mc.hi2_rot_out, mc.hi2_outer_svh, mc.hi2_col_seed, mc.hi2_row_seed, mc.hi2_blk_k);
                    defer allocator.free(w2_blob);
                    try sw.writeNextEntry(try std.fmt.bufPrint(&nb, "blk.{d}.experts.w2.hi2v6blob", .{bi}), w2_blob);
                } else {
                    try writeStackedMxfp4Experts(allocator, &sw, dir, lpfx, "w1", try std.fmt.bufPrint(&nb, "blk.{d}.experts.w1", .{bi}), n_exp, E_hid, L_lat);
                    try writeStackedMxfp4Experts(allocator, &sw, dir, lpfx, "w2", try std.fmt.bufPrint(&nb, "blk.{d}.experts.w2", .{bi}), n_exp, L_lat, E_hid);
                }
            },
            .none => {},
        }
    }

    if (has_mtp) {
        try writeConvEntry(allocator, &sw, dir, "mtp_norm_h.weight", "mtp.norm_h.f16", .f16, &.{H});
        try writeConvEntry(allocator, &sw, dir, "mtp_norm_e.weight", "mtp.norm_e.f16", .f16, &.{H});
        try writeConvEntry(allocator, &sw, dir, "mtp_linear.weight", "mtp.linear.f16", .f16, &.{ H, 2 * H });
        try writeConvEntry(allocator, &sw, dir, "mtp_norm.weight", "mtp.norm.f16", .f16, &.{H});
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.attention_norm.weight", "mtp.attn_norm.f16", .f16, &.{H});
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.attention.wq.weight", "mtp.attn.wq.f16", .f16, &.{ dsa_nq * dsa_hd, H });
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.attention.wk.weight", "mtp.attn.wk.f16", .f16, &.{ dsa_nkv * dsa_hd, H });
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.attention.wv.weight", "mtp.attn.wv.f16", .f16, &.{ dsa_nkv * dsa_hd, H });
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.attention.wo.weight", "mtp.attn.wo.f16", .f16, &.{ H, dsa_nq * dsa_hd });
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.attention.indexer.wq_b.weight", "mtp.idx.wq_b.f16", .f16, &.{ idx_nh * idx_hd, H });
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.attention.indexer.wk.weight", "mtp.idx.wk.f16", .f16, &.{ idx_hd, H });
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.attention.indexer.q_input_norm.weight", "mtp.idx.q_norm_w.f16", .f16, &.{H});
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.attention.indexer.q_input_norm.bias", "mtp.idx.q_norm_b.f16", .f16, &.{H});
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.attention.indexer.k_norm.weight", "mtp.idx.k_norm_w.f16", .f16, &.{idx_hd});
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.attention.indexer.k_norm.bias", "mtp.idx.k_norm_b.f16", .f16, &.{idx_hd});
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.attention.indexer.weights_proj.weight", "mtp.idx.weights_proj.f16", .f16, &.{ idx_nh, H });
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.ffn_norm.weight", "mtp.ffn_norm.f16", .f16, &.{H});
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.shortcut_moe_pre_norm.weight", "mtp.shortcut_norm.f16", .f16, &.{H});
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.gate.weight", "mtp.gate.f16", .f16, &.{ n_exp, H });
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.router_biases", "mtp.router_biases.f32", .f32, &.{n_exp});
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.shared_experts.w1.weight", "mtp.shared.w1.f16", .f16, &.{ E_sh, H });
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.shared_experts.w2.weight", "mtp.shared.w2.f16", .f16, &.{ H, E_sh });
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.routed_expert_down_proj.weight", "mtp.routed_down.f16", .f16, &.{ L_lat, H });
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.routed_expert_norm.weight", "mtp.routed_norm.f16", .f16, &.{L_lat});
        try writeConvEntry(allocator, &sw, dir, "mtp_layers.0.routed_expert_up_proj.weight", "mtp.routed_up.f16", .f16, &.{ H, L_lat });
        if (mtp_hi2v6_mode) {
            const mtp_w1_blob = try hi2_blob.packPerExpertHi2V6BlobFromDir(allocator, dir, "mtp_layers.0", "w1", n_exp, @intCast(E_hid), @intCast(L_lat), mc.hi2_rot_in, mc.hi2_rot_out, mc.hi2_outer_svh, mc.hi2_col_seed, mc.hi2_row_seed, mc.hi2_blk_k);
            defer allocator.free(mtp_w1_blob);
            try sw.writeNextEntry("mtp.experts.w1.hi2v6blob", mtp_w1_blob);

            const mtp_w2_blob = try hi2_blob.packPerExpertHi2V6BlobFromDir(allocator, dir, "mtp_layers.0", "w2", n_exp, @intCast(L_lat), @intCast(E_hid), mc.hi2_rot_in, mc.hi2_rot_out, mc.hi2_outer_svh, mc.hi2_col_seed, mc.hi2_row_seed, mc.hi2_blk_k);
            defer allocator.free(mtp_w2_blob);
            try sw.writeNextEntry("mtp.experts.w2.hi2v6blob", mtp_w2_blob);
        } else {
            try writeStackedMxfp4Experts(allocator, &sw, dir, "mtp_layers.0", "w1", "mtp.experts.w1", n_exp, E_hid, L_lat);
            try writeStackedMxfp4Experts(allocator, &sw, dir, "mtp_layers.0", "w2", "mtp.experts.w2", n_exp, L_lat, E_hid);
        }
    }

    if (has_vision) {
        var kb1: [256]u8 = undefined;
        var kb2: [256]u8 = undefined;
        var kb3: [256]u8 = undefined;
        try writePatchConvF16(allocator, &sw, dir, "vision_encoder.patch_conv.weight", "vis.patch_conv.f16", vis_h, vis_ps, vis_patch_k_pad);
        try writeConvEntry(allocator, &sw, dir, "vision_encoder.ln_pre.weight", "vis.ln_pre.f16", .f16, &.{vis_h});
        for (0..vis_l) |vi| {
            const vlpfx = try std.fmt.bufPrint(&lbuf, "vision_encoder.transformer.layers.{d}", .{vi});
            try writeConvEntry(
                allocator,
                &sw,
                dir,
                try std.fmt.bufPrint(&kb, "{s}.attention_norm.weight", .{vlpfx}),
                try std.fmt.bufPrint(&nb, "vis.blk.{d}.attn_norm.f16", .{vi}),
                .f16,
                &.{vis_h},
            );
            const q_k = try std.fmt.bufPrint(&kb1, "{s}.attention.wq.weight", .{vlpfx});
            const k_k = try std.fmt.bufPrint(&kb2, "{s}.attention.wk.weight", .{vlpfx});
            const v_k = try std.fmt.bufPrint(&kb3, "{s}.attention.wv.weight", .{vlpfx});
            try writeStackedF16(
                allocator,
                &sw,
                dir,
                &.{ q_k, k_k, v_k },
                try std.fmt.bufPrint(&nb, "vis.blk.{d}.wqkv.f16", .{vi}),
                &.{ vis_h, vis_h, vis_h },
                vis_h,
            );
            try writeConvEntry(
                allocator,
                &sw,
                dir,
                try std.fmt.bufPrint(&kb, "{s}.attention.wo.weight", .{vlpfx}),
                try std.fmt.bufPrint(&nb, "vis.blk.{d}.wo.f16", .{vi}),
                .f16,
                &.{ vis_h, vis_h },
            );
            try writeConvEntry(
                allocator,
                &sw,
                dir,
                try std.fmt.bufPrint(&kb, "{s}.ffn_norm.weight", .{vlpfx}),
                try std.fmt.bufPrint(&nb, "vis.blk.{d}.ffn_norm.f16", .{vi}),
                .f16,
                &.{vis_h},
            );
            const w1_k = try std.fmt.bufPrint(&kb1, "{s}.feed_forward.w1.weight", .{vlpfx});
            const w3_k = try std.fmt.bufPrint(&kb2, "{s}.feed_forward.w3.weight", .{vlpfx});
            try writeStackedF16(
                allocator,
                &sw,
                dir,
                &.{ w1_k, w3_k },
                try std.fmt.bufPrint(&nb, "vis.blk.{d}.w13.f16", .{vi}),
                &.{ vis_i, vis_i },
                vis_h,
            );
            try writeConvEntry(
                allocator,
                &sw,
                dir,
                try std.fmt.bufPrint(&kb, "{s}.feed_forward.w2.weight", .{vlpfx}),
                try std.fmt.bufPrint(&nb, "vis.blk.{d}.w2.f16", .{vi}),
                .f16,
                &.{ vis_h, vis_i },
            );
        }
        if (has_pre_mm_norm) {
            try writeConvEntry(allocator, &sw, dir, "pre_mm_projector_norm.weight", "vis.pre_mm_norm.f16", .f16, &.{vis_h});
        }
        try writeConvEntry(allocator, &sw, dir, "patch_merger.merging_layer.weight", "vis.patch_merger.f16", .f16, &.{ vis_h, vis_merge_in });
        try writeConvEntry(allocator, &sw, dir, "vision_language_adapter.w_in.weight", "vis.adapter.w_in.f16", .f16, &.{ H, vis_h });
        try writeConvEntry(allocator, &sw, dir, "vision_language_adapter.w_out.weight", "vis.adapter.w_out.f16", .f16, &.{ H, H });
    }

    try sw.writeNextEntry("meta.config_json", cfg_json_bytes);
    try sw.writeNextEntry("meta.source_id", src_id);
    if (gen_json_bytes) |gb| try sw.writeNextEntry("meta.generation_config_json", gb);
    if (tok_json_bytes) |tb| try sw.writeNextEntry("meta.tokenizer_json", tb);
    if (params_json_bytes) |pb| try sw.writeNextEntry("meta.params_json", pb);

    const hdr = try sw.finish();
    finished = true;
    out.print("[PASS] pack_mistral5_checkpoint ({s}): entries={d} payload={d:.2} GiB\n", .{
        out_pack_path,
        hdr.num_entries,
        @as(f64, @floatFromInt(hdr.payload_bytes)) / (1024.0 * 1024.0 * 1024.0),
    }) catch {};
    out.flush() catch {};
    return hdr;
}

test "packMistral5ToPath packs synthetic MXFP4 checkpoint cleanly and validates sha256" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();

    const dir_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp_dir.sub_path});
    defer allocator.free(dir_path);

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
        \\  "moe": {"num_experts": 4, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": 64, "expert_latent_dim": 32, "experts_fake_quant": "mxfp4"},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}}
        \\}
    ;
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    const mc = try model_config.parseConfigJson(allocator, params_json);

    const SynthTensor = struct {
        name: []const u8,
        dtype_str: []const u8,
        shape: []const usize,
        data: []u8,
    };
    var tensors = std.ArrayList(SynthTensor).empty;
    defer {
        for (tensors.items) |t| allocator.free(t.data);
        tensors.deinit(allocator);
    }
    const helper = struct {
        fn addZeros(al: std.mem.Allocator, list: *std.ArrayList(SynthTensor), name: []const u8, dt: st.DType, shp: []const usize) !void {
            var n: usize = 1;
            for (shp) |d| n *= d;
            const buf = try al.alloc(u8, n * dt.byteSize());
            @memset(buf, 0);
            const dstr: []const u8 = switch (dt) {
                .bf16 => "BF16",
                .f32 => "F32",
                .u8 => "U8",
                else => return error.UnsupportedDType,
            };
            try list.append(al, .{ .name = name, .dtype_str = dstr, .shape = shp, .data = buf });
        }
    };

    try helper.addZeros(allocator, &tensors, "tok_embeddings.weight", .bf16, &.{ 32, 128 });
    try helper.addZeros(allocator, &tensors, "wide_residual_readout.read_logit", .f32, &.{3});
    try helper.addZeros(allocator, &tensors, "norm.weight", .bf16, &.{128});
    try helper.addZeros(allocator, &tensors, "output.weight", .bf16, &.{ 32, 128 });

    // Block 0 ('-'): dense FFN at layers.0
    try helper.addZeros(allocator, &tensors, "layers.0.ffn_norm.weight", .bf16, &.{128});
    try helper.addZeros(allocator, &tensors, "layers.0.ffn_connection.reader.read_logit", .f32, &.{3});
    try helper.addZeros(allocator, &tensors, "layers.0.ffn_connection.writer.discount.retention_logit", .f32, &.{3});
    try helper.addZeros(allocator, &tensors, "layers.0.ffn_connection.writer.write_logit", .f32, &.{3});
    try helper.addZeros(allocator, &tensors, "layers.0.ffn.ffn.w1.weight", .bf16, &.{ 256, 128 });
    try helper.addZeros(allocator, &tensors, "layers.0.ffn.ffn.w2.weight", .bf16, &.{ 128, 256 });

    // Block 1 ('*E'): DSA + Shortcut MoE at layers.1
    try helper.addZeros(allocator, &tensors, "layers.1.attention_norm.weight", .bf16, &.{128});
    try helper.addZeros(allocator, &tensors, "layers.1.attention_connection.reader.read_logit", .f32, &.{3});
    try helper.addZeros(allocator, &tensors, "layers.1.attention_connection.writer.discount.retention_logit", .f32, &.{3});
    try helper.addZeros(allocator, &tensors, "layers.1.attention_connection.writer.write_logit", .f32, &.{3});
    try helper.addZeros(allocator, &tensors, "layers.1.attention.wq.weight", .bf16, &.{ 256, 128 });
    try helper.addZeros(allocator, &tensors, "layers.1.attention.wk.weight", .bf16, &.{ 64, 128 });
    try helper.addZeros(allocator, &tensors, "layers.1.attention.wv.weight", .bf16, &.{ 64, 128 });
    try helper.addZeros(allocator, &tensors, "layers.1.attention.wo.weight", .bf16, &.{ 128, 256 });
    try helper.addZeros(allocator, &tensors, "layers.1.attention.indexer.wq_b.weight", .bf16, &.{ 64, 128 });
    try helper.addZeros(allocator, &tensors, "layers.1.attention.indexer.wk.weight", .bf16, &.{ 32, 128 });
    try helper.addZeros(allocator, &tensors, "layers.1.attention.indexer.q_input_norm.weight", .bf16, &.{128});
    try helper.addZeros(allocator, &tensors, "layers.1.attention.indexer.q_input_norm.bias", .bf16, &.{128});
    try helper.addZeros(allocator, &tensors, "layers.1.attention.indexer.k_norm.weight", .bf16, &.{32});
    try helper.addZeros(allocator, &tensors, "layers.1.attention.indexer.k_norm.bias", .bf16, &.{32});
    try helper.addZeros(allocator, &tensors, "layers.1.attention.indexer.weights_proj.weight", .bf16, &.{ 2, 128 });
    try helper.addZeros(allocator, &tensors, "layers.1.ffn_norm.weight", .bf16, &.{128});
    try helper.addZeros(allocator, &tensors, "layers.1.ffn_connection.reader.read_logit", .f32, &.{3});
    try helper.addZeros(allocator, &tensors, "layers.1.ffn_connection.writer.discount.retention_logit", .f32, &.{3});
    try helper.addZeros(allocator, &tensors, "layers.1.ffn_connection.writer.write_logit", .f32, &.{3});
    try helper.addZeros(allocator, &tensors, "layers.1.shortcut_moe_reader.read_logit", .f32, &.{3});
    try helper.addZeros(allocator, &tensors, "layers.1.shortcut_moe_pre_norm.weight", .bf16, &.{128});
    try helper.addZeros(allocator, &tensors, "layers.1.gate.weight", .bf16, &.{ 4, 128 });
    try helper.addZeros(allocator, &tensors, "layers.1.router_biases", .f32, &.{4});
    try helper.addZeros(allocator, &tensors, "layers.1.shared_experts.w1.weight", .bf16, &.{ 64, 128 });
    try helper.addZeros(allocator, &tensors, "layers.1.shared_experts.w2.weight", .bf16, &.{ 128, 64 });
    try helper.addZeros(allocator, &tensors, "layers.1.routed_expert_down_proj.weight", .bf16, &.{ 32, 128 });
    try helper.addZeros(allocator, &tensors, "layers.1.routed_expert_norm.weight", .bf16, &.{32});
    try helper.addZeros(allocator, &tensors, "layers.1.routed_expert_up_proj.weight", .bf16, &.{ 128, 32 });
    const exp_names = [_][]const u8{
        "layers.1.experts.0.w1.weight",       "layers.1.experts.1.w1.weight",
        "layers.1.experts.2.w1.weight",       "layers.1.experts.3.w1.weight",
        "layers.1.experts.0.w1.weight_scale", "layers.1.experts.1.w1.weight_scale",
        "layers.1.experts.2.w1.weight_scale", "layers.1.experts.3.w1.weight_scale",
        "layers.1.experts.0.w2.weight",       "layers.1.experts.1.w2.weight",
        "layers.1.experts.2.w2.weight",       "layers.1.experts.3.w2.weight",
        "layers.1.experts.0.w2.weight_scale", "layers.1.experts.1.w2.weight_scale",
        "layers.1.experts.2.w2.weight_scale", "layers.1.experts.3.w2.weight_scale",
    };
    for (exp_names[0..4]) |en| try helper.addZeros(allocator, &tensors, en, .u8, &.{ 64, 16 });
    for (exp_names[4..8]) |en| try helper.addZeros(allocator, &tensors, en, .u8, &.{ 64, 1 });
    for (exp_names[8..12]) |en| try helper.addZeros(allocator, &tensors, en, .u8, &.{ 32, 32 });
    for (exp_names[12..16]) |en| try helper.addZeros(allocator, &tensors, en, .u8, &.{ 32, 2 });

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
            for (t.shape, 0..) |d, si| {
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
    const pack_path = try std.fmt.allocPrint(allocator, "{s}/test_m5.hix2pack", .{dir_path});
    defer allocator.free(pack_path);

    var sdir = try st_dir.SafetensorsDir.open(allocator, dir_path);
    defer sdir.deinit();

    const dummy_id: [32]u8 = @splat(0x5A);
    var out_buf: [1024]u8 = undefined;
    var out_w = std.Io.Writer.fixed(&out_buf);
    const hdr = try packMistral5ToPath(allocator, &sdir, &mc, params_json, null, null, &dummy_id, pack_path, &out_w);
    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_ARCH_MISTRAL5) != 0);
    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_MXFP4) != 0);

    var ps = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, true);
    defer ps.deinit();
    const w1_q4 = (try ps.readEntryOptAlloc(allocator, "blk.1.experts.w1.q4")).?;
    defer allocator.free(w1_q4);
    try std.testing.expectEqual(@as(usize, 4 * 64 * 16), w1_q4.len);

    const sid_none = try computePackSourceId(allocator, &sdir, &mc, params_json, null, null, null, false);
    const sid_gen = try computePackSourceId(allocator, &sdir, &mc, params_json, "{\"eos\":2}", null, null, false);
    const sid_tok1 = try computePackSourceId(allocator, &sdir, &mc, params_json, null, "{\"v\":1}", null, false);
    const sid_tok2 = try computePackSourceId(allocator, &sdir, &mc, params_json, null, "{\"v\":2}", null, false);
    const sid_vis = try computePackSourceId(allocator, &sdir, &mc, params_json, null, null, null, true);
    try std.testing.expect(!std.mem.eql(u8, &sid_none, &sid_gen));
    try std.testing.expect(!std.mem.eql(u8, &sid_none, &sid_tok1));
    try std.testing.expect(!std.mem.eql(u8, &sid_tok1, &sid_tok2));
    try std.testing.expect(!std.mem.eql(u8, &sid_none, &sid_vis));
}
