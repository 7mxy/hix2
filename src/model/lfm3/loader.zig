//! LFM3 text-backbone weight loader & prefix resolver.
//!
//! Handles both:
//!   - `LiquidAI/LFM3-Omni-2B` (`model.language_model.*` + multimodal towers skipped in text/spotlight mode)
//!   - `LiquidAI/LFM3-1.7B` / `LFM3-2B` (`model.*` flat text-only safetensors/packs)
//!   - `language_model.model.*` / unprefixed checkpoints
const std = @import("std");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const fitq2 = @import("../../loader/fitq2.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const model_config = @import("../../loader/model_config.zig");
const st = @import("../../loader/safetensors.zig");
const cfgm = @import("config.zig");
const runner = @import("runner.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");
const spotlight_head_mod = @import("../spotlight_head.zig");
const abi = @import("abi");

const C = cfgm.Lfm3Config;

pub const TextPrefix = enum {
    model_language_model,
    language_model_model,
    model,
    flat,

    pub fn str(self: TextPrefix) []const u8 {
        return switch (self) {
            .model_language_model => "model.language_model.",
            .language_model_model => "language_model.model.",
            .model => "model.",
            .flat => "",
        };
    }
};

const prefix_order = [_]TextPrefix{
    .model_language_model,
    .language_model_model,
    .model,
    .flat,
};

pub fn detectTextPrefixInPack(pack: *const hix2pack.Hix2PackStream) !TextPrefix {
    var buf: [96]u8 = undefined;
    for (prefix_order) |pfx| {
        const key = std.fmt.bufPrint(&buf, "{s}embed_tokens.weight", .{pfx.str()}) catch continue;
        if (pack.getEntry(key) != null) return pfx;
    }
    return error.MissingTensor;
}

pub fn detectTextPrefixInSafetensors(sf: *const st.SafetensorsFile) !TextPrefix {
    var buf: [96]u8 = undefined;
    for (prefix_order) |pfx| {
        const key = std.fmt.bufPrint(&buf, "{s}embed_tokens.weight", .{pfx.str()}) catch continue;
        if (sf.getTensor(key) != null) return pfx;
    }
    return error.MissingTensor;
}

pub const isFitq2Path = fitq_loader_common.isFitq2Path;

pub fn detectTextPrefixInFitq2(idx: fitq2.Index, emb_hint: ?[]const u8) !TextPrefix {
    var buf: [128]u8 = undefined;
    for (prefix_order) |pfx| {
        const key = std.fmt.bufPrint(&buf, "{s}embed_tokens.weight", .{pfx.str()}) catch continue;
        if (idx.find(key) != null) return pfx;
    }
    if (emb_hint) |eh| {
        for (prefix_order) |pfx| {
            const want = std.fmt.bufPrint(&buf, "{s}embed_tokens.weight", .{pfx.str()}) catch continue;
            if (std.mem.eql(u8, eh, want) and idx.find(eh) != null) return pfx;
        }
    }
    return error.MissingTensor;
}

fn formatLayerKey(buf: []u8, pfx: TextPrefix, layer_idx: usize, suffix: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ pfx.str(), layer_idx, suffix });
}

fn uploadEntry(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    pack: *const hix2pack.Hix2PackStream,
    name: []const u8,
) !u64 {
    if (pack.getEntry(name) == null) return error.MissingTensor;
    const buf = try pack.readEntryAlloc(allocator, name);
    defer allocator.free(buf);
    return (try arena.allocUpload(device, buf, 256)).va;
}

fn loadHi4Mat(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    pack: *const hix2pack.Hix2PackStream,
    base: []const u8,
    rows: usize,
    cols: usize,
) !runner.Hi4Mat {
    var nbuf: [320]u8 = undefined;
    var out: runner.Hi4Mat = .{
        .wq = 0,
        .s1 = 0,
        .s2 = 0,
        .sumq = 0,
        .signs = 0,
        .rows = @intCast(rows),
        .k = @intCast(cols),
        .group = 0,
    };
    const wname = try std.fmt.bufPrint(&nbuf, "{s}.hi4_weight", .{base});
    const we = pack.getEntry(wname) orelse return error.MissingHi4Weight;
    const wshape = we.shapeSlice();
    if (wshape.len != 2 or wshape[0] != rows or wshape[1] * 8 != cols) return error.InvalidHi4Shape;
    out.wq = try uploadEntry(allocator, device, arena, pack, wname);

    const gsname = try std.fmt.bufPrint(&nbuf, "{s}.hi4_group_scale", .{base});
    const ge = pack.getEntry(gsname) orelse return error.MissingHi4GroupScale;
    const gshape = ge.shapeSlice();
    if (gshape.len != 2 or gshape[0] != rows or gshape[1] == 0) return error.InvalidHi4Shape;
    const group: u32 = @intCast(cols / gshape[1]);
    if (group != 16 and group != 32 and group != 128) return error.UnsupportedHi4Group;
    out.group = group;
    out.s2 = try uploadEntry(allocator, device, arena, pack, gsname);

    const s1name = try std.fmt.bufPrint(&nbuf, "{s}.hi4_row_scale", .{base});
    out.s1 = try uploadEntry(allocator, device, arena, pack, s1name);

    const sqname = try std.fmt.bufPrint(&nbuf, "{s}.hi4_sumq", .{base});
    out.sumq = try uploadEntry(allocator, device, arena, pack, sqname);

    const signsname = try std.fmt.bufPrint(&nbuf, "{s}.hi4_rot_signs", .{base});
    if (pack.getEntry(signsname) != null) out.signs = try uploadEntry(allocator, device, arena, pack, signsname);

    var b2: [320]u8 = undefined;
    const ern = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_rows", .{base});
    if (pack.getEntry(ern) != null) {
        const er = pack.getEntry(ern).?;
        out.esc_rows = try uploadEntry(allocator, device, arena, pack, ern);
        const ers = er.shapeSlice();
        var n_esc: usize = 1;
        for (ers) |d| n_esc *= d;
        out.n_esc_rows = @intCast(n_esc);
        const ewn = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_weight8", .{base});
        out.esc_w8 = try uploadEntry(allocator, device, arena, pack, ewn);
        const esqn = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_sumq", .{base});
        out.esc_sumq = try uploadEntry(allocator, device, arena, pack, esqn);
    }
    const ecn = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_cols", .{base});
    if (pack.getEntry(ecn) != null) {
        const ece = pack.getEntry(ecn).?;
        out.esc_cols = try uploadEntry(allocator, device, arena, pack, ecn);
        const ecs_shape = ece.shapeSlice();
        var n_ec: usize = 1;
        for (ecs_shape) |d| n_ec *= d;
        out.n_esc_cols = @intCast(n_ec);
        const ecw = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_col_weight8", .{base});
        out.esc_col_w8 = try uploadEntry(allocator, device, arena, pack, ecw);
        const ecs = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_col_scale", .{base});
        out.esc_scale = try uploadEntry(allocator, device, arena, pack, ecs);
        if (out.n_esc_cols > runner.hi4_max_esc_cols) return error.TooManyHi4EscCols;
    }
    try runner.loadHi4V2Meta(allocator, pack, base, &out);
    return out;
}

/// Uploads the 24-layer LFM3 text backbone from `.hix2pack` under whichever prefix
/// the checkpoint carries (`model.language_model.*` for LFM3-Omni-2B, `model.*` for LFM3-1.7B/2B,
/// `language_model.model.*`, or unprefixed). Ignores vision/audio/speech towers.
pub fn loadBackboneWeights(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    pack: *const hix2pack.Hix2PackStream,
) !runner.Weights {
    const pfx = try detectTextPrefixInPack(pack);
    const H: usize = C.hidden;
    var w: runner.Weights = undefined;
    w.lm_head = null;
    w.has_hi4 = false;
    w.has_hi2v7 = false;
    w.has_fitq2 = false;

    var nb: [192]u8 = undefined;
    const emb_name = try std.fmt.bufPrint(&nb, "{s}embed_tokens.weight", .{pfx.str()});
    w.embed = try runner.upload(allocator, device, arena, pack, emb_name, @as(usize, C.vocab_size) * H);

    const emb_norm_name = try std.fmt.bufPrint(&nb, "{s}embedding_norm.weight", .{pfx.str()});
    w.embed_norm = (try runner.upload(allocator, device, arena, pack, emb_norm_name, H)).va;

    const Helper = struct {
        fn get(
            a: std.mem.Allocator,
            d: hal.DeviceHAL,
            ar: *arena_mod.VramArena,
            p: *const hix2pack.Hix2PackStream,
            tp: TextPrefix,
            buf: []u8,
            idx: usize,
            suffix: []const u8,
            n: usize,
        ) !u64 {
            const name = try formatLayerKey(buf, tp, idx, suffix);
            return (try runner.upload(a, d, ar, p, name, n)).va;
        }

        fn mat(
            a: std.mem.Allocator,
            d: hal.DeviceHAL,
            ar: *arena_mod.VramArena,
            p: *const hix2pack.Hix2PackStream,
            tp: TextPrefix,
            buf: []u8,
            idx: usize,
            suffix: []const u8,
            rows: usize,
            cols: usize,
        ) !runner.Mat {
            const base = try formatLayerKey(buf, tp, idx, suffix);
            if (try hi2_v7_loader.loadHi2V7FromPack(a, d, ar, p, base, rows, cols)) |v7| return .{ .hi2v7 = v7 };
            var nbuf: [320]u8 = undefined;
            const wname = try std.fmt.bufPrint(&nbuf, "{s}.weight", .{base});
            if (p.getEntry(wname) != null) return .{ .f16 = (try runner.upload(a, d, ar, p, wname, rows * cols)).va };
            return .{ .hi4 = try loadHi4Mat(a, d, ar, p, base, rows, cols) };
        }
    };

    for (0..C.layers) |i| {
        var l = runner.LayerW{};
        l.op_norm = try Helper.get(allocator, device, arena, pack, pfx, &nb, i, "operator_norm.weight", H);
        l.post_op_norm = try Helper.get(allocator, device, arena, pack, pfx, &nb, i, "post_operator_norm.weight", H);
        l.ffn_norm = try Helper.get(allocator, device, arena, pack, pfx, &nb, i, "ffn_norm.weight", H);
        l.post_ffn_norm = try Helper.get(allocator, device, arena, pack, pfx, &nb, i, "post_ffn_norm.weight", H);
        l.w1 = try Helper.mat(allocator, device, arena, pack, pfx, &nb, i, "feed_forward.w1", C.inter, H);
        l.w3 = try Helper.mat(allocator, device, arena, pack, pfx, &nb, i, "feed_forward.w3", C.inter, H);
        l.w2 = try Helper.mat(allocator, device, arena, pack, pfx, &nb, i, "feed_forward.w2", H, C.inter);
        switch (C.kinds[i]) {
            .conv => {
                l.in_proj = try Helper.mat(allocator, device, arena, pack, pfx, &nb, i, "conv.in_proj", 3 * H, H);
                l.conv_w = try Helper.get(allocator, device, arena, pack, pfx, &nb, i, "conv.conv.weight", H * C.conv_k);
                l.out_proj = try Helper.mat(allocator, device, arena, pack, pfx, &nb, i, "conv.out_proj", H, H);
            },
            .full_attn, .sliding_attn => {
                const qd: usize = @as(usize, C.n_q) * C.head_dim;
                const kd: usize = @as(usize, C.n_kv) * C.head_dim;
                l.q_proj = try Helper.mat(allocator, device, arena, pack, pfx, &nb, i, "self_attn.q_proj", qd, H);
                l.k_proj = try Helper.mat(allocator, device, arena, pack, pfx, &nb, i, "self_attn.k_proj", kd, H);
                l.v_proj = try Helper.mat(allocator, device, arena, pack, pfx, &nb, i, "self_attn.v_proj", kd, H);
                l.o_proj = try Helper.mat(allocator, device, arena, pack, pfx, &nb, i, "self_attn.o_proj", H, qd);
                l.gate_proj = try Helper.mat(allocator, device, arena, pack, pfx, &nb, i, "self_attn.gate_proj", C.n_q, H);
                l.q_norm = try Helper.get(allocator, device, arena, pack, pfx, &nb, i, "self_attn.q_norm.weight", C.head_dim);
                l.k_norm = try Helper.get(allocator, device, arena, pack, pfx, &nb, i, "self_attn.k_norm.weight", C.head_dim);
            },
        }
        if (l.w1.hi4 != null or l.w2.hi4 != null or l.w3.hi4 != null or
            l.in_proj.hi4 != null or l.out_proj.hi4 != null or l.q_proj.hi4 != null or
            l.k_proj.hi4 != null or l.v_proj.hi4 != null or l.o_proj.hi4 != null or
            l.gate_proj.hi4 != null) w.has_hi4 = true;
        if (l.w1.hi2v7 != null or l.w2.hi2v7 != null or l.w3.hi2v7 != null or
            l.in_proj.hi2v7 != null or l.out_proj.hi2v7 != null or l.q_proj.hi2v7 != null or
            l.k_proj.hi2v7 != null or l.v_proj.hi2v7 != null or l.o_proj.hi2v7 != null or
            l.gate_proj.hi2v7 != null) w.has_hi2v7 = true;
        w.layers[i] = l;
    }
    return w;
}

pub const Fitq2VramEstimate = struct {
    mc: model_config.ModelConfig,
    weights_bytes: usize,
};

/// Estimates the arena VRAM required for an LFM3 text backbone loaded from a FITQ 2.0 directory.
/// Exact tensors (norms, conv weights, exact matrices) and `.int8row` matrices expand to FP16 on
/// device, `.signs` buffers are deduplicated by record name (matching `SignCache`), and multimodal
/// towers are excluded.
pub fn estimateFitq2RecordVramBytes(rec: *const fitq2.Record) u64 {
    return switch (rec.kind) {
        .@"packed", .plain8 => fitq_loader_common.headerRecordBytes(rec) + 512,
        .int8row => @as(u64, rec.shape[0]) * @as(u64, rec.shape[1]) * 2 + 256,
        .exact => blk: {
            var elems: u64 = 1;
            for (rec.shapeSlice()) |d| elems *= @intCast(d);
            break :blk elems * 2 + 256;
        },
        .signs => fitq_loader_common.headerRecordBytes(rec) + 256,
        else => 0,
    };
}

fn isExcludedFitq2Role(role: []const u8) bool {
    return std.mem.eql(u8, role, "vision") or
        std.mem.eql(u8, role, "audio") or
        std.mem.eql(u8, role, "speech") or
        std.mem.eql(u8, role, "table") or
        std.mem.eql(u8, role, "mtp") or
        std.mem.eql(u8, role, "drafter");
}

pub fn estimateFitq2TextBackboneVram(
    allocator: std.mem.Allocator,
    io: std.Io,
    fitq2_path: []const u8,
) !Fitq2VramEstimate {
    var opened = try fitq_loader_common.openFitq2HeaderAndConfig(allocator, io, fitq2_path, null);
    defer opened.hdr.deinit();
    try cfgm.checkAgainst(&opened.mc);

    const idx = opened.hdr.head.index();
    const names_node = opened.hdr.head.meta.get("names");
    const emb_hint = if (names_node) |nm| (if (nm.get("embedding")) |v| v.string() else null) else null;
    const head_hint = if (names_node) |nm| (if (nm.get("head")) |v| v.string() else null) else null;

    const emb_name = fitq_loader_common.findFirstRecordName(idx, &.{
        emb_hint,
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "embed_tokens.weight",
    }) catch null;
    const head_name = fitq_loader_common.findFirstRecordName(idx, &.{
        head_hint,
        "lm_head.weight",
        "model.language_model.lm_head.weight",
        "language_model.model.lm_head.weight",
        "model.lm_head.weight",
        emb_name,
    }) catch null;

    var seen_signs = std.StringHashMap(void).init(allocator);
    defer seen_signs.deinit();

    var total: u64 = @as(u64, C.vocab_size) * C.hidden * 2 + 256;
    if (head_name) |hn| {
        if (idx.find(hn)) |hrec| {
            const tied = (emb_name != null and std.mem.eql(u8, hn, emb_name.?));
            if (!tied or hrec.kind == .@"packed" or hrec.kind == .plain8) {
                total += estimateFitq2RecordVramBytes(hrec);
            }
        }
    }

    for (opened.hdr.head.records) |*rec| {
        if (rec.kind == .signs) {
            if (!seen_signs.contains(rec.name)) {
                try seen_signs.put(rec.name, {});
                total += estimateFitq2RecordVramBytes(rec);
            }
            continue;
        }
        if (emb_name != null and std.mem.eql(u8, rec.name, emb_name.?)) continue;
        if (head_name != null and std.mem.eql(u8, rec.name, head_name.?)) continue;
        if (isExcludedFitq2Role(rec.role)) continue;
        if (!C.isTextBackboneTensor(rec.name)) continue;
        total += estimateFitq2RecordVramBytes(rec);
    }

    total += 64 * 1024 * 1024;
    return .{
        .mc = opened.mc,
        .weights_bytes = @intCast(total),
    };
}

fn uploadFitq2F16Slice(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    vals: []const f32,
) !arena_mod.VramSlice {
    const f16_u16 = try allocator.alloc(u16, vals.len);
    defer allocator.free(f16_u16);
    for (vals, 0..) |v, i| f16_u16[i] = @bitCast(@as(f16, @floatCast(v)));
    return try arena.allocUpload(device, std.mem.sliceAsBytes(f16_u16), 256);
}

pub fn uploadFitq2F16Tensor(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const fitq_loader_common.Fitq2Source,
    name: []const u8,
    expect_elems: usize,
) !arena_mod.VramSlice {
    const idx = src.c_opt.?.index();
    const rec = try idx.lookup(name, null);
    var elems: usize = 1;
    for (rec.shapeSlice()) |d| elems *= d;
    if (elems != expect_elems) return error.UnexpectedShape;
    const vals = try src.decodeToF32Alloc(allocator, name);
    defer allocator.free(vals);
    if (vals.len != expect_elems) return error.UnexpectedShape;
    return try uploadFitq2F16Slice(allocator, device, arena, vals);
}

pub fn uploadFitq2Mat(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const fitq_loader_common.Fitq2Source,
    sign_in_cache: *fitq_loader_common.SignCache,
    name: []const u8,
    exp_rows: usize,
    exp_cols: usize,
) !runner.Mat {
    const idx = src.c_opt.?.index();
    const rec = try idx.lookup(name, null);
    if (rec.rank != 2 or rec.shape[0] != exp_rows or rec.shape[1] != exp_cols) {
        return error.InvalidFitqShape;
    }
    switch (rec.kind) {
        .@"packed", .plain8 => {
            if (rec.rot_in > fitq_loader_common.v2_codec_opts.max_rot_in or
                rec.rot_out > fitq_loader_common.v2_codec_opts.max_rot_out)
            {
                return error.UnsupportedFitqRotation;
            }
            const meta = try src.lookupMeta(name);
            const desc = try fitq_loader_common.buildSingleMatrixDesc(
                fitq_loader_common.Fitq2Source,
                allocator,
                device,
                arena,
                src,
                sign_in_cache,
                fitq_loader_common.v2_codec_opts,
                meta,
                .full,
                null,
            );
            const d_sl = try arena.allocUpload(device, std.mem.asBytes(&desc), 64);
            return .{ .fitq2 = .{ .desc = desc, .desc_va = d_sl.va } };
        },
        .exact, .int8row => {
            const vals = try src.decodeToF32Alloc(allocator, name);
            defer allocator.free(vals);
            const sl = try uploadFitq2F16Slice(allocator, device, arena, vals);
            return .{ .f16 = sl.va };
        },
        else => return error.UnsupportedFitqTensorKind,
    }
}

/// Uploads the 24-layer LFM3 text backbone from a sharded FITQ 2.0 directory (`fitq_manifest.json`).
/// Supports `model.language_model.*`, `language_model.model.*`, `model.*`, and unprefixed layouts,
/// decodes `embed_tokens.weight` to FP16 for `embed_gather`, keeps tied exact/int8row heads aliased
/// to `w.embed`, and loads packed/plain8/untied `lm_head` into `w.lm_head`.
pub fn loadBackboneWeightsFromFitq2(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    fitq2_path: []const u8,
) !runner.Weights {
    const opened = try fitq_loader_common.openFitq2ContainerAndConfig(
        allocator,
        io,
        fitq2_path,
        null,
        !fitq_loader_common.skipVerifySha256Env(),
    );
    var c = opened.c;
    defer c.close();
    try cfgm.checkAgainst(&opened.mc);
    try opened.mc.validateKernelSupport();

    const idx = c.index();
    const src = fitq_loader_common.Fitq2Source{ .head = &c.head, .c_opt = &c, .dir_path = opened.dir_path };
    var sign_in_cache = fitq_loader_common.SignCache.init(allocator);
    defer sign_in_cache.deinit();

    const names_node = c.head.meta.get("names");
    const emb_hint = if (names_node) |nm| (if (nm.get("embedding")) |v| v.string() else null) else null;
    const head_hint = if (names_node) |nm| (if (nm.get("head")) |v| v.string() else null) else null;
    const layers_hint = if (names_node) |nm| (if (nm.get("layers")) |v| v.string() else null) else null;

    const pfx = try detectTextPrefixInFitq2(idx, emb_hint);
    var nb: [256]u8 = undefined;
    const emb_name = try fitq_loader_common.findFirstRecordName(idx, &.{
        emb_hint,
        try std.fmt.bufPrint(&nb, "{s}embed_tokens.weight", .{pfx.str()}),
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "embed_tokens.weight",
    });
    const emb_rec = try idx.lookup(emb_name, null);
    if (emb_rec.rank != 2 or emb_rec.shape[0] != C.vocab_size or emb_rec.shape[1] != C.hidden) {
        return error.InvalidFitqShape;
    }

    var w: runner.Weights = undefined;
    w.lm_head = null;
    w.has_hi4 = false;
    w.has_hi2v7 = false;
    w.has_fitq2 = false;

    w.embed = try uploadFitq2F16Tensor(allocator, device, arena, &src, emb_name, @as(usize, C.vocab_size) * C.hidden);

    var en_buf: [192]u8 = undefined;
    const emb_norm_name = try fitq_loader_common.findFirstRecordName(idx, &.{
        try std.fmt.bufPrint(&en_buf, "{s}embedding_norm.weight", .{pfx.str()}),
        "model.language_model.embedding_norm.weight",
        "language_model.model.embedding_norm.weight",
        "model.embedding_norm.weight",
        "embedding_norm.weight",
    });
    w.embed_norm = (try uploadFitq2F16Tensor(allocator, device, arena, &src, emb_norm_name, C.hidden)).va;

    const head_name = try fitq_loader_common.findFirstRecordName(idx, &.{
        head_hint,
        "lm_head.weight",
        "model.language_model.lm_head.weight",
        "language_model.model.lm_head.weight",
        "model.lm_head.weight",
        emb_name,
    });
    const head_tied = std.mem.eql(u8, head_name, emb_name);
    if (!head_tied or emb_rec.kind == .@"packed" or emb_rec.kind == .plain8) {
        const hm = try uploadFitq2Mat(allocator, device, arena, &src, &sign_in_cache, head_name, C.vocab_size, C.hidden);
        w.lm_head = hm;
        if (hm.fitq2 != null) w.has_fitq2 = true;
    }

    var probe_buf: [160]u8 = undefined;
    var lp_buf: [160]u8 = undefined;
    const layer_prefix: []const u8 = if (layers_hint != null and idx.find(try std.fmt.bufPrint(&probe_buf, "{s}0.operator_norm.weight", .{layers_hint.?})) != null)
        layers_hint.?
    else
        try std.fmt.bufPrint(&lp_buf, "{s}layers.", .{pfx.str()});

    const H: usize = C.hidden;
    for (0..C.layers) |i| {
        var l = runner.LayerW{};
        const norm = struct {
            fn f(
                a: std.mem.Allocator,
                d: hal.DeviceHAL,
                ar: *arena_mod.VramArena,
                s: *const fitq_loader_common.Fitq2Source,
                buf: []u8,
                lp: []const u8,
                idx_l: usize,
                sfx: []const u8,
                elems: usize,
            ) !u64 {
                const nm = try std.fmt.bufPrint(buf, "{s}{d}.{s}", .{ lp, idx_l, sfx });
                return (try uploadFitq2F16Tensor(a, d, ar, s, nm, elems)).va;
            }
        }.f;
        const mat = struct {
            fn f(
                a: std.mem.Allocator,
                d: hal.DeviceHAL,
                ar: *arena_mod.VramArena,
                s: *const fitq_loader_common.Fitq2Source,
                sc: *fitq_loader_common.SignCache,
                buf: []u8,
                lp: []const u8,
                idx_l: usize,
                sfx: []const u8,
                rows: usize,
                cols: usize,
            ) !runner.Mat {
                const nm = try std.fmt.bufPrint(buf, "{s}{d}.{s}", .{ lp, idx_l, sfx });
                return try uploadFitq2Mat(a, d, ar, s, sc, nm, rows, cols);
            }
        }.f;

        l.op_norm = try norm(allocator, device, arena, &src, &nb, layer_prefix, i, "operator_norm.weight", H);
        l.post_op_norm = try norm(allocator, device, arena, &src, &nb, layer_prefix, i, "post_operator_norm.weight", H);
        l.ffn_norm = try norm(allocator, device, arena, &src, &nb, layer_prefix, i, "ffn_norm.weight", H);
        l.post_ffn_norm = try norm(allocator, device, arena, &src, &nb, layer_prefix, i, "post_ffn_norm.weight", H);
        l.w1 = try mat(allocator, device, arena, &src, &sign_in_cache, &nb, layer_prefix, i, "feed_forward.w1.weight", C.inter, H);
        l.w3 = try mat(allocator, device, arena, &src, &sign_in_cache, &nb, layer_prefix, i, "feed_forward.w3.weight", C.inter, H);
        l.w2 = try mat(allocator, device, arena, &src, &sign_in_cache, &nb, layer_prefix, i, "feed_forward.w2.weight", H, C.inter);
        switch (C.kinds[i]) {
            .conv => {
                l.in_proj = try mat(allocator, device, arena, &src, &sign_in_cache, &nb, layer_prefix, i, "conv.in_proj.weight", 3 * H, H);
                l.conv_w = try norm(allocator, device, arena, &src, &nb, layer_prefix, i, "conv.conv.weight", H * C.conv_k);
                l.out_proj = try mat(allocator, device, arena, &src, &sign_in_cache, &nb, layer_prefix, i, "conv.out_proj.weight", H, H);
            },
            .full_attn, .sliding_attn => {
                const qd: usize = @as(usize, C.n_q) * C.head_dim;
                const kd: usize = @as(usize, C.n_kv) * C.head_dim;
                l.q_proj = try mat(allocator, device, arena, &src, &sign_in_cache, &nb, layer_prefix, i, "self_attn.q_proj.weight", qd, H);
                l.k_proj = try mat(allocator, device, arena, &src, &sign_in_cache, &nb, layer_prefix, i, "self_attn.k_proj.weight", kd, H);
                l.v_proj = try mat(allocator, device, arena, &src, &sign_in_cache, &nb, layer_prefix, i, "self_attn.v_proj.weight", kd, H);
                l.o_proj = try mat(allocator, device, arena, &src, &sign_in_cache, &nb, layer_prefix, i, "self_attn.o_proj.weight", H, qd);
                l.gate_proj = try mat(allocator, device, arena, &src, &sign_in_cache, &nb, layer_prefix, i, "self_attn.gate_proj.weight", C.n_q, H);
                l.q_norm = try norm(allocator, device, arena, &src, &nb, layer_prefix, i, "self_attn.q_norm.weight", C.head_dim);
                l.k_norm = try norm(allocator, device, arena, &src, &nb, layer_prefix, i, "self_attn.k_norm.weight", C.head_dim);
            },
        }
        if (l.w1.fitq2 != null or l.w2.fitq2 != null or l.w3.fitq2 != null or
            l.in_proj.fitq2 != null or l.out_proj.fitq2 != null or l.q_proj.fitq2 != null or
            l.k_proj.fitq2 != null or l.v_proj.fitq2 != null or l.o_proj.fitq2 != null or
            l.gate_proj.fitq2 != null) w.has_fitq2 = true;
        w.layers[i] = l;
    }
    return w;
}

/// Formats the sibling candidate path `<dirname>/spotlight_head.safetensors` (re-export of shared helper).
pub const formatSiblingSpotlightHeadPath = spotlight_head_mod.formatSiblingSpotlightHeadPath;

/// Auto-detects `spotlight_head.safetensors` next to `model_dir` or `pack_path` if present (re-export of shared helper).
pub const autoDetectSpotlightHeadPath = spotlight_head_mod.autoDetectSpotlightHeadPath;

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "detectTextPrefixInSafetensors distinguishes LFM3-Omni-2B vs LFM3-1.7B vs language_model.model" {
    const a = std.testing.allocator;
    const cases = [_]struct { key: []const u8, want: TextPrefix }{
        .{ .key = "model.language_model.embed_tokens.weight", .want = .model_language_model },
        .{ .key = "language_model.model.embed_tokens.weight", .want = .language_model_model },
        .{ .key = "model.embed_tokens.weight", .want = .model },
        .{ .key = "embed_tokens.weight", .want = .flat },
    };
    for (cases) |tc| {
        const hdr = try std.fmt.allocPrint(
            a,
            "{{\"{s}\":{{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[0,2]}}}}",
            .{tc.key},
        );
        defer a.free(hdr);
        var buf = std.ArrayList(u8).empty;
        defer buf.deinit(a);
        var lb: [8]u8 = undefined;
        std.mem.writeInt(u64, &lb, hdr.len, .little);
        try buf.appendSlice(a, &lb);
        try buf.appendSlice(a, hdr);
        try buf.appendSlice(a, &.{ 0, 0 });
        var sf = try st.SafetensorsFile.fromSlice(a, buf.items);
        defer sf.deinit();
        try std.testing.expectEqual(tc.want, try detectTextPrefixInSafetensors(&sf));
    }
}

test "formatSiblingSpotlightHeadPath checks cwd '.' for bare filenames and parent dir for nested packs" {
    const a = std.testing.allocator;
    const bare = try formatSiblingSpotlightHeadPath(a, "model.hix2pack");
    defer a.free(bare);
    try std.testing.expectEqualStrings("./spotlight_head.safetensors", bare);

    const nested = try formatSiblingSpotlightHeadPath(a, "/weights/lfm3/model.hix2pack");
    defer a.free(nested);
    try std.testing.expectEqualStrings("/weights/lfm3/spotlight_head.safetensors", nested);
}
