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
const st = @import("../../loader/safetensors.zig");
const cfgm = @import("config.zig");
const runner = @import("runner.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");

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
    if (group != 16 and group != 32) return error.UnsupportedHi4Group;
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
        const ecs = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_col_scale", .{base});
        out.esc_col_w8 = try uploadEntry(allocator, device, arena, pack, ecw);
        out.esc_scale = try uploadEntry(allocator, device, arena, pack, ecs);
        if (out.n_esc_cols > runner.hi4_max_esc_cols) return error.TooManyHi4EscCols;
    }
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
    w.has_hi4 = false;
    w.has_hi2v7 = false;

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

/// Formats the sibling candidate path `<dirname>/spotlight_head.safetensors` (using `.` when
/// `pack_or_dir_path` is a bare filename such as `model.hix2pack`).
pub fn formatSiblingSpotlightHeadPath(allocator: std.mem.Allocator, pack_or_dir_path: []const u8) ![]u8 {
    const trimmed = std.mem.trimEnd(u8, pack_or_dir_path, "/");
    const dir = std.fs.path.dirname(trimmed) orelse ".";
    return std.fmt.allocPrint(allocator, "{s}/spotlight_head.safetensors", .{dir});
}

/// Auto-detects `spotlight_head.safetensors` next to `model_dir` or `pack_path` if present.
pub fn autoDetectSpotlightHeadPath(
    allocator: std.mem.Allocator,
    io: std.Io,
    pack_or_dir_path: []const u8,
) !?[]u8 {
    const trimmed = std.mem.trimEnd(u8, pack_or_dir_path, "/");
    if (trimmed.len > 0) {
        // 1. If `pack_or_dir_path` is a directory, check `<dir>/spotlight_head.safetensors`.
        const direct = try std.fmt.allocPrint(allocator, "{s}/spotlight_head.safetensors", .{trimmed});
        if (std.Io.Dir.cwd().access(io, direct, .{})) |_| {
            return direct;
        } else |_| {
            allocator.free(direct);
        }
    }
    // 2. If `pack_or_dir_path` is a file (including a bare filename in cwd), check `<dirname>/spotlight_head.safetensors`.
    const sibling = try formatSiblingSpotlightHeadPath(allocator, pack_or_dir_path);
    if (std.Io.Dir.cwd().access(io, sibling, .{})) |_| {
        return sibling;
    } else |_| {
        allocator.free(sibling);
    }
    return null;
}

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
