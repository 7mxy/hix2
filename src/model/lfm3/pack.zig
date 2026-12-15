//! LFM3 checkpoint (LFM3-Omni-2B or text-only LFM3) -> `.hix2pack`.
//!
//! The model is shipped unquantized (BF16). The pack keeps HF tensor names as the runner indexes
//! them and converts BF16 -> FP16, the gfx1030 compute dtype. F32 tensors (the codec iSTFT window)
//! stay F32. LFM3-Omni names are kept unchanged. Text-only LFM3 checkpoints use flat
//! `model.*`/`lm_head.*` keys: `model.*` is mapped to `model.language_model.*` for the runner, and
//! the unused `lm_head.*` tensor is dropped (the runner reuses the tied `embed_tokens` matrix).
//! When present, the audio codec lives in `audio_tokenizer/model.safetensors` and is stored in the
//! same pack under the `audio_tokenizer.` prefix; text-only LFM3 has no `audio_tokenizer` directory
//! and is packed without codec tensors.
const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const st = @import("../../loader/safetensors.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const model_config = @import("../../loader/model_config.zig");
const model_pack = @import("../pack.zig");

pub const CODEC_PREFIX = "audio_tokenizer.";

/// Largest finite FP16 magnitude. A BF16 weight above this would become +/-inf.
const F16_MAX: f32 = 65504.0;

const Source = struct {
    dir: *st_dir.SafetensorsDir,
    key: []const u8,
    name: []const u8,
};

/// Text-only LFM3 ships tied `lm_head.*` weights the runner never loads (`embed_tokens` is reused
/// as the output head), so they are omitted from the pack.
fn isSkippedLfm3Key(key: []const u8) bool {
    return std.mem.startsWith(u8, key, "lm_head.");
}

/// Packed entry name for one source tensor. `.lfm3_omni` keeps its original names. Text-only
/// `.lfm3` checkpoints are flat (`model.embed_tokens.*`, `model.embedding_norm.*`,
/// `model.layers.*`), while the runner indexes `model.language_model.*`; remap that prefix.
pub fn mapPackedName(
    allocator: std.mem.Allocator,
    arch: model_config.ModelArch,
    prefix: []const u8,
    key: []const u8,
) ![]const u8 {
    if (arch == .lfm3 and prefix.len == 0 and
        std.mem.startsWith(u8, key, "model.") and
        !std.mem.startsWith(u8, key, "model.language_model."))
    {
        return std.fmt.allocPrint(allocator, "model.language_model.{s}", .{key["model.".len..]});
    }
    return std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, key });
}

fn outDtype(d: st.DType) !st.DType {
    return switch (d) {
        .bf16, .f16 => .f16,
        .f32 => .f32,
        else => error.UnsupportedDType,
    };
}

/// Fails if converting this BF16 tensor to FP16 would overflow (keeps the "never trade quality" rule).
pub fn checkBf16FitsF16(bytes: []const u8) !void {
    var i: usize = 0;
    while (i + 1 < bytes.len) : (i += 2) {
        const f = util.common.bf16BitsToF32(std.mem.readInt(u16, bytes[i..][0..2], .little));
        if (std.math.isFinite(f) and @abs(f) > F16_MAX) return error.Bf16OutOfFp16Range;
    }
}

fn lessStr(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn collectKeys(allocator: std.mem.Allocator, dir: *st_dir.SafetensorsDir, out: *std.ArrayList([]const u8)) !void {
    var it = dir.key_to_shard.keyIterator();
    while (it.next()) |k| try out.append(allocator, k.*);
    std.mem.sort([]const u8, out.items[out.items.len - dir.key_to_shard.count() ..], {}, lessStr);
}

fn cstr(allocator: std.mem.Allocator, s: []const u8) ![:0]u8 {
    const z = try allocator.allocSentinel(u8, s.len, 0);
    @memcpy(z, s);
    return z;
}

fn fileExists(allocator: std.mem.Allocator, path: []const u8) bool {
    const z = cstr(allocator, path) catch return false;
    defer allocator.free(z);
    return linux.errno(linux.access(z.ptr, 0)) == .SUCCESS;
}

pub fn packLfm3CheckpointAtomic(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const cfgs = try model_pack.loadModelConfigs(arena, model_dir, true);
    const cfg_bytes = cfgs.cfg_json.?;
    const gen_bytes = cfgs.gen_json;
    const mc = cfgs.mc;
    if (mc.arch != .lfm3_omni and mc.arch != .lfm3) return error.UnsupportedModelArchitecture;
    try mc.validateKernelSupport();

    var main_dir = try st_dir.SafetensorsDir.open(arena, model_dir);
    defer main_dir.deinit();
    // Text-only LFM3 has no audio_tokenizer directory; the codec tensors are optional.
    const codec_dir_path = try std.fmt.allocPrint(arena, "{s}/audio_tokenizer", .{model_dir});
    const codec_file = try std.fmt.allocPrint(arena, "{s}/model.safetensors", .{codec_dir_path});
    var codec_dir: ?st_dir.SafetensorsDir = null;
    if (fileExists(arena, codec_file)) codec_dir = try st_dir.SafetensorsDir.open(arena, codec_dir_path);
    defer if (codec_dir) |*d| d.deinit();

    // Deterministic order: main tensors by name, then codec tensors by name.
    var sources = std.ArrayList(Source).empty;
    var keys = std.ArrayList([]const u8).empty;
    try collectKeys(arena, &main_dir, &keys);
    for (keys.items) |k| {
        if (mc.arch == .lfm3 and isSkippedLfm3Key(k)) continue;
        const name = try mapPackedName(arena, mc.arch, "", k);
        try sources.append(arena, .{ .dir = &main_dir, .key = k, .name = name });
    }
    if (codec_dir) |*cd| {
        var ckeys = std.ArrayList([]const u8).empty;
        try collectKeys(arena, cd, &ckeys);
        for (ckeys.items) |k| {
            const name = try mapPackedName(arena, mc.arch, CODEC_PREFIX, k);
            try sources.append(arena, .{ .dir = cd, .key = k, .name = name });
        }
    }

    // Plan + source id (config, then every tensor name/dtype/shape).
    var id_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    id_hasher.update("lfm3v1:");
    id_hasher.update(cfg_bytes);

    var plan = std.ArrayList(hix2pack.PackPlanItem).empty;
    for (sources.items) |src| {
        const res = (try src.dir.getTensor(src.key)) orelse return error.MissingTensor;
        const dt = try outDtype(res.meta.dtype);
        const shape = try arena.dupe(usize, res.meta.shapeSlice());
        try plan.append(arena, .{ .name = src.name, .dtype = dt, .shape = shape, .byte_len = res.meta.numel() * dt.byteSize() });
        id_hasher.update(src.name);
        id_hasher.update(&.{@as(u8, @backingInt(res.meta.dtype))});
        for (shape) |d| id_hasher.update(std.mem.asBytes(&@as(u64, d)));
    }
    var src_id: [32]u8 = undefined;
    id_hasher.final(&src_id);

    try plan.append(arena, .{ .name = "meta.config_json", .dtype = .u8, .shape = &.{cfg_bytes.len}, .byte_len = cfg_bytes.len });
    if (gen_bytes) |g| try plan.append(arena, .{ .name = "meta.generation_config_json", .dtype = .u8, .shape = &.{g.len}, .byte_len = g.len });
    try plan.append(arena, .{ .name = "meta.source_id", .dtype = .u8, .shape = &.{src_id.len}, .byte_len = src_id.len });

    const meta = hix2pack.ModelMeta{
        .hidden_size = mc.hidden_size,
        .num_layers = mc.num_hidden_layers,
        .vocab_size = mc.vocab_size,
        .n_experts = 0,
        .intermediate_size = mc.intermediate_size,
        .flags = hix2pack.PACK_FLAG_ARCH_LFM3,
    };

    const tmp_z = try model_pack.allocTmpPathZ(arena, out_pack_path);

    var sw = try hix2pack.PackStreamWriter.beginExclusive(arena, tmp_z, meta, plan.items);
    var finished = false;
    errdefer if (!finished) {
        _ = linux.unlink(tmp_z.ptr);
    };
    defer sw.deinit();

    try out.print("[pack-lfm3] {d} tensors -> {s}\n", .{ sources.items.len, out_pack_path });
    try out.flush();

    for (sources.items) |src| {
        const res = (try src.dir.getTensor(src.key)) orelse return error.MissingTensor;
        if (res.meta.dtype == .bf16) try checkBf16FitsF16(res.bytes);
        const want = try outDtype(res.meta.dtype);
        const buf = try st_dir.tensorBytesConverted(allocator, res, want);
        defer allocator.free(buf);
        try sw.writeNextEntry(src.name, buf);
    }
    try sw.writeNextEntry("meta.config_json", cfg_bytes);
    if (gen_bytes) |g| try sw.writeNextEntry("meta.generation_config_json", g);
    try sw.writeNextEntry("meta.source_id", &src_id);

    const hdr = try sw.finish();
    finished = true;
    try model_pack.renameTmpOver(arena, tmp_z, out_pack_path);
    try out.print("[PASS] pack_lfm3_checkpoint ({s}): entries={d} payload={d:.2} GiB\n", .{
        out_pack_path,
        hdr.num_entries,
        @as(f64, @floatFromInt(hdr.payload_bytes)) / (1024.0 * 1024.0 * 1024.0),
    });
    try out.flush();
    return hdr;
}

test "mapPackedName remaps flat lfm3 keys and leaves lfm3_omni and codec names unchanged" {
    const allocator = std.testing.allocator;
    const expectEqualStrings = std.testing.expectEqualStrings;

    const embed = try mapPackedName(allocator, .lfm3, "", "model.embed_tokens.weight");
    defer allocator.free(embed);
    try expectEqualStrings("model.language_model.embed_tokens.weight", embed);

    const embed_norm = try mapPackedName(allocator, .lfm3, "", "model.embedding_norm.weight");
    defer allocator.free(embed_norm);
    try expectEqualStrings("model.language_model.embedding_norm.weight", embed_norm);

    const layer = try mapPackedName(allocator, .lfm3, "", "model.layers.5.self_attn.q_proj.weight");
    defer allocator.free(layer);
    try expectEqualStrings("model.language_model.layers.5.self_attn.q_proj.weight", layer);

    const already = try mapPackedName(allocator, .lfm3, "", "model.language_model.embed_tokens.weight");
    defer allocator.free(already);
    try expectEqualStrings("model.language_model.embed_tokens.weight", already);

    // lm_head is omitted for text-only LFM3 only.
    try std.testing.expect(isSkippedLfm3Key("lm_head.weight"));
    try std.testing.expect(!isSkippedLfm3Key("model.embed_tokens.weight"));

    // LFM3-Omni keeps its original names (and its lm_head key).
    const omni = try mapPackedName(allocator, .lfm3_omni, "", "model.embed_tokens.weight");
    defer allocator.free(omni);
    try expectEqualStrings("model.embed_tokens.weight", omni);
    const omni_lm_head = try mapPackedName(allocator, .lfm3_omni, "", "lm_head.weight");
    defer allocator.free(omni_lm_head);
    try expectEqualStrings("lm_head.weight", omni_lm_head);

    // Codec-prefixed entries are never remapped.
    const codec = try mapPackedName(allocator, .lfm3, CODEC_PREFIX, "model.embedding_norm.weight");
    defer allocator.free(codec);
    try expectEqualStrings("audio_tokenizer.model.embedding_norm.weight", codec);
}
