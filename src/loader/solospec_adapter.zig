//! NVIDIA SoloSpec LoRA adapter & metadata loader.
//! Method & adapter format specification credited to NVIDIA Research (NVlabs/SoloSpec).

const std = @import("std");
const builtin = @import("builtin");
const st = @import("safetensors.zig");

pub const MAX_SOLOSPEC_BLOCK: u32 = 8;
pub const DEFAULT_SOLOSPEC_BLOCK: u32 = 8;
pub const DEFAULT_CARRY_TOPK: u32 = 8;
pub const CARRY_PARTS: usize = 64;
pub const CARRY_TOPK: usize = 8;

pub const ProjectionKind = enum(u8) {
    q_proj = 0,
    k_proj = 1,
    v_proj = 2,
    o_proj = 3,
    in_proj_qkv = 4,
    in_proj_z = 5,
    in_proj_a = 6,
    in_proj_b = 7,
    out_proj = 8,

    pub fn fromStr(s: []const u8) ?ProjectionKind {
        if (std.mem.eql(u8, s, "q_proj")) return .q_proj;
        if (std.mem.eql(u8, s, "k_proj")) return .k_proj;
        if (std.mem.eql(u8, s, "v_proj")) return .v_proj;
        if (std.mem.eql(u8, s, "o_proj")) return .o_proj;
        if (std.mem.eql(u8, s, "in_proj_qkv")) return .in_proj_qkv;
        if (std.mem.eql(u8, s, "in_proj_z")) return .in_proj_z;
        if (std.mem.eql(u8, s, "in_proj_a")) return .in_proj_a;
        if (std.mem.eql(u8, s, "in_proj_b")) return .in_proj_b;
        if (std.mem.eql(u8, s, "out_proj")) return .out_proj;
        return null;
    }

    pub fn isGdn(self: ProjectionKind) bool {
        return switch (self) {
            .in_proj_qkv, .in_proj_z, .in_proj_a, .in_proj_b, .out_proj => true,
            else => false,
        };
    }
};

pub const LiteTreeConfig = struct {
    d_embed: u32 = 0,
    depth: u32 = 0,
    topk: u32 = 0,
    r: u32 = 0,
    d_h: u32 = 0,
    hid: u32 = 0,
    m_h: u32 = 0,
};

pub const AdapterConfig = struct {
    r: u32,
    lora_alpha: f32,
    scaling: f32,
    use_dora: bool = false,
    block_size: u32 = DEFAULT_SOLOSPEC_BLOCK,
    mask_token_id: ?u32 = null,
    carry_topk: u32 = DEFAULT_CARRY_TOPK,
    lora_off_at_seed: bool = false,
    has_litetree: bool = false,
    litetree: LiteTreeConfig = .{},
};

pub const LoraPairMeta = struct {
    layer_idx: u32,
    proj: ProjectionKind,
    r: u32,
    in_features: u32,
    out_features: u32,
};

pub const AdapterMetaSummary = struct {
    allocator: std.mem.Allocator,
    cfg: AdapterConfig,
    pairs: []LoraPairMeta,

    pub fn deinit(self: *AdapterMetaSummary) void {
        if (self.pairs.len > 0) self.allocator.free(self.pairs);
    }
};

pub const LoraMatrixPairHost = struct {
    layer_idx: u32,
    proj: ProjectionKind,
    r: u32,
    in_features: u32,
    out_features: u32,
    a_f16: []u16, // [r, in_features]
    b_f16: []u16, // [out_features, r]

    pub fn deinit(self: *LoraMatrixPairHost, allocator: std.mem.Allocator) void {
        if (self.a_f16.len > 0) allocator.free(self.a_f16);
        if (self.b_f16.len > 0) allocator.free(self.b_f16);
    }
};

pub const AdapterBundleHost = struct {
    allocator: std.mem.Allocator,
    cfg: AdapterConfig,
    pairs: []LoraMatrixPairHost,

    pub fn deinit(self: *AdapterBundleHost) void {
        for (self.pairs) |*p| p.deinit(self.allocator);
        if (self.pairs.len > 0) self.allocator.free(self.pairs);
    }
};

pub const ParsedLoraKey = struct {
    layer_idx: u32,
    proj: ProjectionKind,
    is_lora_b: bool,
};

/// Parse standard HuggingFace PEFT / SoloSpec LoRA tensor names such as:
///   `base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight`
///   `base_model.model.layers.12.linear_attn.out_proj.lora_B.default.weight`
///   `model.layers.0.mixer.in_proj_qkv.lora_A.weight`
pub fn parseLoraKey(name: []const u8) ?ParsedLoraKey {
    const marker = "layers.";
    const m_idx = std.mem.indexOf(u8, name, marker) orelse return null;
    var rest = name[m_idx + marker.len ..];
    const dot1 = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer_idx = std.fmt.parseInt(u32, rest[0..dot1], 10) catch return null;
    rest = rest[dot1 + 1 ..];

    const dot2 = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const block_kind = rest[0..dot2];
    if (!std.mem.eql(u8, block_kind, "self_attn") and
        !std.mem.eql(u8, block_kind, "linear_attn") and
        !std.mem.eql(u8, block_kind, "mixer"))
    {
        return null;
    }
    rest = rest[dot2 + 1 ..];

    const dot3 = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const proj = ProjectionKind.fromStr(rest[0..dot3]) orelse return null;
    rest = rest[dot3 + 1 ..];

    const is_lora_b: bool = if (std.mem.startsWith(u8, rest, "lora_A."))
        false
    else if (std.mem.startsWith(u8, rest, "lora_B."))
        true
    else
        return null;

    if (!std.mem.endsWith(u8, rest, ".weight")) return null;

    return .{
        .layer_idx = layer_idx,
        .proj = proj,
        .is_lora_b = is_lora_b,
    };
}

fn jsonFloat(v: std.json.Value) ?f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn jsonU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        .float => |f| if (f >= 0.0 and f <= @as(f64, @floatFromInt(std.math.maxInt(u32)))) @intFromFloat(f) else null,
        else => null,
    };
}

pub fn parseAdapterConfigJson(allocator: std.mem.Allocator, bytes: []const u8) !AdapterConfig {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();

    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidAdapterConfig,
    };

    if (obj.get("peft_type")) |pt| {
        if (pt == .string and !std.ascii.eqlIgnoreCase(pt.string, "LORA")) {
            return error.UnsupportedSoloSpecPeftType;
        }
    }
    const use_dora = if (obj.get("use_dora")) |ud| (ud == .bool and ud.bool) else false;
    if (use_dora) return error.UnsupportedSoloSpecDora;

    const use_rslora = if (obj.get("use_rslora")) |ur| (ur == .bool and ur.bool) else false;

    const r_val = obj.get("r") orelse return error.InvalidAdapterConfig;
    const r = jsonU32(r_val) orelse return error.InvalidAdapterConfig;
    if (r == 0) return error.InvalidAdapterConfig;

    const alpha_f64: f64 = if (obj.get("lora_alpha")) |la|
        jsonFloat(la) orelse return error.InvalidAdapterConfig
    else
        @floatFromInt(r);
    const lora_alpha: f32 = @floatCast(alpha_f64);
    const denom: f64 = if (use_rslora) @sqrt(@as(f64, @floatFromInt(r))) else @as(f64, @floatFromInt(r));
    const scaling: f32 = @floatCast(alpha_f64 / denom);

    var cfg = AdapterConfig{
        .r = r,
        .lora_alpha = lora_alpha,
        .scaling = scaling,
        .use_dora = false,
    };

    if (obj.get("block_size") orelse obj.get("draft_block_size") orelse obj.get("width")) |bs| {
        if (jsonU32(bs)) |b| {
            cfg.block_size = @max(@as(u32, 2), @min(b, MAX_SOLOSPEC_BLOCK));
        }
    }
    if (obj.get("mask_token_id")) |mt| {
        if (jsonU32(mt)) |mid| cfg.mask_token_id = mid;
    }
    if (obj.get("carry_topk")) |ck| {
        if (jsonU32(ck)) |c| cfg.carry_topk = @max(@as(u32, 1), @min(c, DEFAULT_CARRY_TOPK));
    }
    if (obj.get("lora_off_at_seed")) |ls| {
        if (ls == .bool) cfg.lora_off_at_seed = ls.bool;
    }
    return cfg;
}

pub fn applySoloSpecConfigJson(allocator: std.mem.Allocator, cfg: *AdapterConfig, bytes: []const u8) !void {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidSoloSpecConfig,
    };
    if (obj.get("block_size") orelse obj.get("draft_block_size") orelse obj.get("width")) |bs| {
        if (jsonU32(bs)) |b| {
            cfg.block_size = @max(@as(u32, 2), @min(b, MAX_SOLOSPEC_BLOCK));
        }
    }
    if (obj.get("mask_token_id")) |mt| {
        if (jsonU32(mt)) |mid| cfg.mask_token_id = mid;
    }
    if (obj.get("carry_topk")) |ck| {
        if (jsonU32(ck)) |c| cfg.carry_topk = @max(@as(u32, 1), @min(c, DEFAULT_CARRY_TOPK));
    }
    if (obj.get("lora_off_at_seed")) |ls| {
        if (ls == .bool) cfg.lora_off_at_seed = ls.bool;
    }
}

pub fn parseLiteTreeConfigJson(allocator: std.mem.Allocator, bytes: []const u8) !LiteTreeConfig {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidLiteTreeConfig,
    };
    var lt = LiteTreeConfig{};
    if (obj.get("d_embed")) |v| lt.d_embed = jsonU32(v) orelse 0;
    if (obj.get("depth")) |v| lt.depth = jsonU32(v) orelse 0;
    if (obj.get("K") orelse obj.get("topk")) |v| lt.topk = jsonU32(v) orelse 0;
    if (obj.get("r")) |v| lt.r = jsonU32(v) orelse 0;
    if (obj.get("d_h")) |v| lt.d_h = jsonU32(v) orelse 0;
    if (obj.get("hid")) |v| lt.hid = jsonU32(v) orelse 0;
    if (obj.get("m_h")) |v| lt.m_h = jsonU32(v) orelse 0;
    return lt;
}

/// Resolve the SoloSpec mask token ID (default `<|fim_pad|>`) from HuggingFace `tokenizer.json`.
pub fn resolveMaskTokenIdFromTokenizerJson(allocator: std.mem.Allocator, bytes: []const u8) ?u32 {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{ .ignore_unknown_fields = true }) catch return null;
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return null,
    };
    const candidates = [_][]const u8{ "<|fim_pad|>", "<|mask|>", "[MASK]", "<mask>" };
    const added_tokens = if (root.get("added_tokens")) |at| (if (at == .array) at.array.items else null) else null;
    const model_vocab = if (root.get("model")) |m| (if (m == .object) blk_v: {
        if (m.object.get("vocab")) |vocab| {
            if (vocab == .object) break :blk_v vocab.object;
        }
        break :blk_v null;
    } else null) else null;

    for (candidates) |cand| {
        if (added_tokens) |items| {
            for (items) |item| {
                if (item != .object) continue;
                const cval = item.object.get("content") orelse continue;
                if (cval == .string and std.mem.eql(u8, cval.string, cand)) {
                    if (item.object.get("id")) |idv| {
                        if (jsonU32(idv)) |id| return id;
                    }
                }
            }
        }
        if (model_vocab) |vocab| {
            if (vocab.get(cand)) |idv| {
                if (jsonU32(idv)) |id| return id;
            }
        }
    }
    return null;
}

fn bf16ToF16Bits(bf: u16) u16 {
    const f_u32: u32 = @as(u32, bf) << 16;
    const f: f32 = @bitCast(f_u32);
    const h: f16 = @floatCast(f);
    return @bitCast(h);
}

fn convertTensorToF16Alloc(
    allocator: std.mem.Allocator,
    sf: *const st.SafetensorsFile,
    tm: *const st.TensorMeta,
) ![]u16 {
    const n = tm.numel();
    const raw = sf.tensorBytes(tm);
    const out = try allocator.alloc(u16, n);
    errdefer allocator.free(out);

    switch (tm.dtype) {
        .f16 => {
            if (raw.len != n * 2) return error.InvalidTensorSize;
            const src = std.mem.bytesAsSlice(u16, raw);
            if (@alignOf(u16) <= 2) {
                @memcpy(out, src);
            } else {
                for (0..n) |i| out[i] = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            }
        },
        .bf16 => {
            if (raw.len != n * 2) return error.InvalidTensorSize;
            for (0..n) |i| {
                const bf = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                out[i] = bf16ToF16Bits(bf);
            }
        },
        .f32 => {
            if (raw.len != n * 4) return error.InvalidTensorSize;
            for (0..n) |i| {
                const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                const fv: f32 = @bitCast(bits);
                const hv: f16 = @floatCast(fv);
                out[i] = @bitCast(hv);
            }
        },
        else => return error.UnsupportedSoloSpecDType,
    }
    return out;
}

const PendingPair = struct {
    layer_idx: u32,
    proj: ProjectionKind,
    r: u32 = 0,
    in_features: u32 = 0,
    out_features: u32 = 0,
    a_f16: ?[]u16 = null,
    b_f16: ?[]u16 = null,
};

fn ingestSafetensorsFile(
    allocator: std.mem.Allocator,
    sf: *const st.SafetensorsFile,
    expected_r: u32,
    map: *std.AutoHashMap(u64, PendingPair),
) !void {
    for (sf.tensors) |*tm| {
        const pk = parseLoraKey(tm.name) orelse continue;
        if (tm.ndim != 2) return error.InvalidLoraTensorRank;
        if (tm.shape[0] == 0 or tm.shape[1] == 0) return error.InvalidLoraTensorShape;
        const rows = std.math.cast(u32, tm.shape[0]) orelse return error.InvalidLoraTensorShape;
        const cols = std.math.cast(u32, tm.shape[1]) orelse return error.InvalidLoraTensorShape;

        const key: u64 = (@as(u64, pk.layer_idx) << 8) | @intFromEnum(pk.proj);
        const gop = try map.getOrPut(key);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{
                .layer_idx = pk.layer_idx,
                .proj = pk.proj,
            };
        }

        if (!pk.is_lora_b) {
            if (rows != expected_r) return error.LoraRankMismatch;
            if (gop.value_ptr.a_f16 != null) return error.DuplicateLoraMatrix;
            const f16_data = try convertTensorToF16Alloc(allocator, sf, tm);
            errdefer allocator.free(f16_data);
            gop.value_ptr.r = rows;
            gop.value_ptr.in_features = cols;
            gop.value_ptr.a_f16 = f16_data;
        } else {
            if (cols != expected_r) return error.LoraRankMismatch;
            if (gop.value_ptr.b_f16 != null) return error.DuplicateLoraMatrix;
            const f16_data = try convertTensorToF16Alloc(allocator, sf, tm);
            errdefer allocator.free(f16_data);
            gop.value_ptr.r = cols;
            gop.value_ptr.out_features = rows;
            gop.value_ptr.b_f16 = f16_data;
        }
    }
}

pub fn loadSafetensorsFromSlice(
    allocator: std.mem.Allocator,
    cfg: AdapterConfig,
    st_slices: []const []const u8,
) !AdapterBundleHost {
    var map = std.AutoHashMap(u64, PendingPair).init(allocator);
    defer {
        var it = map.valueIterator();
        while (it.next()) |p| {
            if (p.a_f16) |a| allocator.free(a);
            if (p.b_f16) |b| allocator.free(b);
        }
        map.deinit();
    }

    for (st_slices) |slice| {
        var sf = try st.SafetensorsFile.fromSlice(allocator, slice);
        defer sf.deinit();
        try ingestSafetensorsFile(allocator, &sf, cfg.r, &map);
    }

    return finalizePendingMap(allocator, cfg, &map);
}

fn finalizePendingMap(
    allocator: std.mem.Allocator,
    cfg: AdapterConfig,
    map: *std.AutoHashMap(u64, PendingPair),
) !AdapterBundleHost {
    var list: std.ArrayList(LoraMatrixPairHost) = .empty;
    errdefer {
        for (list.items) |*p| p.deinit(allocator);
        list.deinit(allocator);
    }

    var it = map.valueIterator();
    while (it.next()) |pp| {
        const a = pp.a_f16 orelse return error.IncompleteLoraPair;
        const b = pp.b_f16 orelse return error.IncompleteLoraPair;
        try list.append(allocator, .{
            .layer_idx = pp.layer_idx,
            .proj = pp.proj,
            .r = pp.r,
            .in_features = pp.in_features,
            .out_features = pp.out_features,
            .a_f16 = a,
            .b_f16 = b,
        });
        pp.a_f16 = null;
        pp.b_f16 = null;
    }

    const pairs = try list.toOwnedSlice(allocator);
    if (pairs.len == 0) return error.EmptySoloSpecAdapter;
    std.sort.block(LoraMatrixPairHost, pairs, {}, struct {
        fn lessThan(_: void, lhs: LoraMatrixPairHost, rhs: LoraMatrixPairHost) bool {
            if (lhs.layer_idx != rhs.layer_idx) return lhs.layer_idx < rhs.layer_idx;
            return @intFromEnum(lhs.proj) < @intFromEnum(rhs.proj);
        }
    }.lessThan);

    return .{
        .allocator = allocator,
        .cfg = cfg,
        .pairs = pairs,
    };
}

fn readOptionalFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    max_bytes: usize,
) !?[]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_bytes)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
}

fn openAndIngestSafetensorsPath(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    expected_r: u32,
    map: *std.AutoHashMap(u64, PendingPair),
) !void {
    if (builtin.os.tag == .linux) {
        var sf = try st.SafetensorsFile.open(allocator, path);
        defer sf.deinit();
        try ingestSafetensorsFile(allocator, &sf, expected_r, map);
    } else {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(2 * 1024 * 1024 * 1024));
        defer allocator.free(bytes);
        var sf = try st.SafetensorsFile.fromSlice(allocator, bytes);
        defer sf.deinit();
        try ingestSafetensorsFile(allocator, &sf, expected_r, map);
    }
}

fn readSafetensorsHeaderPairs(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    expected_r: u32,
    map: *std.AutoHashMap(u64, LoraPairMeta),
) !void {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.openFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    var len_buf: [8]u8 = undefined;
    const len_n = try file.readPositionalAll(io, &len_buf, 0);
    if (len_n < 8) return error.InvalidSafetensors;
    const hdr_len_u64 = std.mem.readInt(u64, &len_buf, .little);
    if (hdr_len_u64 == 0 or hdr_len_u64 > 64 * 1024 * 1024) return error.InvalidSafetensors;
    const hdr_len: usize = @intCast(hdr_len_u64);

    const hdr_buf = try allocator.alloc(u8, hdr_len);
    defer allocator.free(hdr_buf);
    const hdr_n = try file.readPositionalAll(io, hdr_buf, 8);
    if (hdr_n < hdr_len) return error.InvalidSafetensors;

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, hdr_buf, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |obj| obj,
        else => return error.InvalidSafetensors,
    };

    var it = root.iterator();
    while (it.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) continue;
        const pk = parseLoraKey(entry.key_ptr.*) orelse continue;
        const obj = switch (entry.value_ptr.*) {
            .object => |o| o,
            else => return error.InvalidSafetensors,
        };
        const shape_val = obj.get("shape") orelse return error.InvalidSafetensors;
        const shape_arr = switch (shape_val) {
            .array => |a| a,
            else => return error.InvalidSafetensors,
        };
        if (shape_arr.items.len != 2) return error.InvalidLoraTensorRank;
        const rows = jsonU32(shape_arr.items[0]) orelse return error.InvalidSafetensors;
        const cols = jsonU32(shape_arr.items[1]) orelse return error.InvalidSafetensors;
        if (rows == 0 or cols == 0) return error.InvalidLoraTensorShape;

        const key: u64 = (@as(u64, pk.layer_idx) << 8) | @intFromEnum(pk.proj);
        const gop = try map.getOrPut(key);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{
                .layer_idx = pk.layer_idx,
                .proj = pk.proj,
                .r = expected_r,
                .in_features = 0,
                .out_features = 0,
            };
        }
        if (!pk.is_lora_b) {
            if (rows != expected_r) return error.LoraRankMismatch;
            if (gop.value_ptr.in_features != 0) return error.DuplicateLoraMatrix;
            gop.value_ptr.r = rows;
            gop.value_ptr.in_features = cols;
        } else {
            if (cols != expected_r) return error.LoraRankMismatch;
            if (gop.value_ptr.out_features != 0) return error.DuplicateLoraMatrix;
            gop.value_ptr.r = cols;
            gop.value_ptr.out_features = rows;
        }
    }
}

fn loadAdapterConfigs(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
) !AdapterConfig {
    const ac_path = try std.fmt.allocPrint(allocator, "{s}/adapter_config.json", .{dir});
    defer allocator.free(ac_path);
    const ac_bytes = try std.Io.Dir.cwd().readFileAlloc(io, ac_path, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(ac_bytes);
    var cfg = try parseAdapterConfigJson(allocator, ac_bytes);

    const sc_path = try std.fmt.allocPrint(allocator, "{s}/solospec_config.json", .{dir});
    defer allocator.free(sc_path);
    if (try readOptionalFile(allocator, io, sc_path, 4 * 1024 * 1024)) |sc_bytes| {
        defer allocator.free(sc_bytes);
        try applySoloSpecConfigJson(allocator, &cfg, sc_bytes);
    }

    const lt_cfg_path = try std.fmt.allocPrint(allocator, "{s}/litetree/config.json", .{dir});
    defer allocator.free(lt_cfg_path);
    if (try readOptionalFile(allocator, io, lt_cfg_path, 4 * 1024 * 1024)) |lt_bytes| {
        defer allocator.free(lt_bytes);
        cfg.litetree = try parseLiteTreeConfigJson(allocator, lt_bytes);
        cfg.has_litetree = true;
    }
    return cfg;
}

/// Read SoloSpec adapter config and LoRA tensor shapes from safetensors JSON headers only (zero weight payload I/O).
pub fn loadAdapterMetaSummary(
    allocator: std.mem.Allocator,
    io: std.Io,
    adapter_dir: []const u8,
) !AdapterMetaSummary {
    const dir = std.mem.trimEnd(u8, adapter_dir, "/");
    const cfg = try loadAdapterConfigs(allocator, io, dir);

    var map = std.AutoHashMap(u64, LoraPairMeta).init(allocator);
    defer map.deinit();

    const single_st_path = try std.fmt.allocPrint(allocator, "{s}/adapter_model.safetensors", .{dir});
    defer allocator.free(single_st_path);
    const index_st_path = try std.fmt.allocPrint(allocator, "{s}/adapter_model.safetensors.index.json", .{dir});
    defer allocator.free(index_st_path);

    if (try readOptionalFile(allocator, io, index_st_path, 16 * 1024 * 1024)) |idx_bytes| {
        defer allocator.free(idx_bytes);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidAdapterIndex,
        };
        const wm = root.get("weight_map") orelse return error.InvalidAdapterIndex;
        if (wm != .object) return error.InvalidAdapterIndex;

        var seen = std.StringHashMap(void).init(allocator);
        defer seen.deinit();
        var wm_it = wm.object.iterator();
        while (wm_it.next()) |entry| {
            if (entry.value_ptr.* != .string) continue;
            const shard_rel = entry.value_ptr.string;
            if (seen.contains(shard_rel)) continue;
            try seen.put(shard_rel, {});
            const shard_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, shard_rel });
            defer allocator.free(shard_path);
            try readSafetensorsHeaderPairs(allocator, io, shard_path, cfg.r, &map);
        }
    } else {
        try readSafetensorsHeaderPairs(allocator, io, single_st_path, cfg.r, &map);
    }

    var list: std.ArrayList(LoraPairMeta) = .empty;
    errdefer list.deinit(allocator);
    var it = map.valueIterator();
    while (it.next()) |pm| {
        if (pm.in_features == 0 or pm.out_features == 0) return error.IncompleteLoraPair;
        try list.append(allocator, pm.*);
    }
    const pairs = try list.toOwnedSlice(allocator);
    if (pairs.len == 0) return error.EmptySoloSpecAdapter;
    return .{
        .allocator = allocator,
        .cfg = cfg,
        .pairs = pairs,
    };
}

/// Compute per-rank TP-sliced LoRA input/output dimensions for a SoloSpec adapter projection.
pub fn slicedLoraDims(
    proj: ProjectionKind,
    in_features: u32,
    out_features: u32,
    H: u32,
    D: u32,
    sh: anytype,
) error{ShapeMismatch}!struct { in_dim: u32, out_dim: u32 } {
    return switch (proj) {
        .q_proj => blk: {
            if (in_features != H) return error.ShapeMismatch;
            if (out_features < sh.qsa_q_row_off + sh.qsa_q_rows_local) return error.ShapeMismatch;
            break :blk .{ .in_dim = H, .out_dim = sh.qsa_q_rows_local };
        },
        .k_proj, .v_proj => blk: {
            if (in_features != H) return error.ShapeMismatch;
            const rows_loc = sh.qsa_kv_rows_local;
            const row_off = sh.qsa_kv_row_off;
            if (out_features < row_off + rows_loc or rows_loc != sh.h_kv_local * D) return error.ShapeMismatch;
            break :blk .{ .in_dim = H, .out_dim = rows_loc };
        },
        .o_proj => blk: {
            const cols_loc = sh.qsa_o_k_slice;
            if (out_features != H or in_features < sh.qsa_o_k_lo + cols_loc) return error.ShapeMismatch;
            break :blk .{ .in_dim = cols_loc, .out_dim = H };
        },
        .in_proj_qkv => blk: {
            if (in_features != H) return error.ShapeMismatch;
            const max_end = @max(sh.gdn_q_row_off + sh.k_dim_local, @max(sh.gdn_k_row_off + sh.k_dim_local, sh.gdn_v_row_off + sh.v_dim_local));
            if (out_features < max_end) return error.ShapeMismatch;
            break :blk .{ .in_dim = H, .out_dim = sh.c_gdn_local };
        },
        .in_proj_z => blk: {
            if (in_features != H or out_features < sh.gdn_z_row_off + sh.v_dim_local) return error.ShapeMismatch;
            break :blk .{ .in_dim = H, .out_dim = sh.v_dim_local };
        },
        .in_proj_a, .in_proj_b => blk: {
            if (in_features != H or out_features < sh.gdn_hv_lo + sh.h_v_local) return error.ShapeMismatch;
            break :blk .{ .in_dim = H, .out_dim = sh.h_v_local };
        },
        .out_proj => blk: {
            if (out_features != H or in_features < sh.gdn_out_k_lo + sh.v_dim_local) return error.ShapeMismatch;
            break :blk .{ .in_dim = sh.v_dim_local, .out_dim = H };
        },
    };
}

/// Compute per-rank runtime scratch + snapshot pool VRAM bytes for SoloSpec.
pub fn computeSoloSpecRuntimeScratchBytes(
    r: u32,
    H: u32,
    v_loc: usize,
    fixed_snap_stride: usize,
    snap_pool_count: usize,
) usize {
    const sz_mid = MAX_SOLOSPEC_BLOCK * @as(usize, r) * 2 + 256;
    const sz_in_ids = MAX_SOLOSPEC_BLOCK * CARRY_TOPK * 4 + 256;
    const sz_in_wts = MAX_SOLOSPEC_BLOCK * CARRY_TOPK * 4 + 256;
    const sz_vfh = MAX_SOLOSPEC_BLOCK * @as(usize, H) * 2 + 256;
    const sz_logits = MAX_SOLOSPEC_BLOCK * v_loc * 4 + 256;
    const sz_preds = MAX_SOLOSPEC_BLOCK * 4 + 256;
    const sz_argmax = MAX_SOLOSPEC_BLOCK * 64 * 4 + 256;
    const sz_cpart = MAX_SOLOSPEC_BLOCK * CARRY_PARTS * CARRY_TOPK * 4 + 256;
    const sz_cvec = MAX_SOLOSPEC_BLOCK * CARRY_TOPK * 4 + 256;
    const total_snap = snap_pool_count * (@max(fixed_snap_stride, 256) + 256);
    return sz_mid + sz_in_ids + sz_in_wts +
        sz_vfh + 2 * sz_logits + 4 * sz_preds + 2 * sz_argmax +
        2 * sz_cpart + 2 * sz_cvec + total_snap + 64 * 1024;
}

/// Load a complete SoloSpec LoRA adapter bundle from a local adapter directory.
pub fn loadAdapterDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    adapter_dir: []const u8,
) !AdapterBundleHost {
    const dir = std.mem.trimEnd(u8, adapter_dir, "/");
    const cfg = try loadAdapterConfigs(allocator, io, dir);

    var map = std.AutoHashMap(u64, PendingPair).init(allocator);
    defer {
        var it = map.valueIterator();
        while (it.next()) |p| {
            if (p.a_f16) |a| allocator.free(a);
            if (p.b_f16) |b| allocator.free(b);
        }
        map.deinit();
    }

    const single_st_path = try std.fmt.allocPrint(allocator, "{s}/adapter_model.safetensors", .{dir});
    defer allocator.free(single_st_path);
    const index_st_path = try std.fmt.allocPrint(allocator, "{s}/adapter_model.safetensors.index.json", .{dir});
    defer allocator.free(index_st_path);

    if (try readOptionalFile(allocator, io, index_st_path, 16 * 1024 * 1024)) |idx_bytes| {
        defer allocator.free(idx_bytes);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidAdapterIndex,
        };
        const wm = root.get("weight_map") orelse return error.InvalidAdapterIndex;
        if (wm != .object) return error.InvalidAdapterIndex;

        var seen = std.StringHashMap(void).init(allocator);
        defer seen.deinit();
        var wm_it = wm.object.iterator();
        while (wm_it.next()) |entry| {
            if (entry.value_ptr.* != .string) continue;
            const shard_rel = entry.value_ptr.string;
            if (seen.contains(shard_rel)) continue;
            try seen.put(shard_rel, {});
            const shard_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, shard_rel });
            defer allocator.free(shard_path);
            try openAndIngestSafetensorsPath(allocator, io, shard_path, cfg.r, &map);
        }
    } else {
        try openAndIngestSafetensorsPath(allocator, io, single_st_path, cfg.r, &map);
    }

    return finalizePendingMap(allocator, cfg, &map);
}

pub fn sliceRowsF16(
    allocator: std.mem.Allocator,
    src: []const u16,
    total_cols: u32,
    row_start: u32,
    row_count: u32,
) ![]u16 {
    const out = try allocator.alloc(u16, @as(usize, row_count) * @as(usize, total_cols));
    const start_elem = @as(usize, row_start) * @as(usize, total_cols);
    @memcpy(out, src[start_elem .. start_elem + out.len]);
    return out;
}

pub fn sliceColsF16(
    allocator: std.mem.Allocator,
    src: []const u16,
    rows: u32,
    total_cols: u32,
    col_start: u32,
    col_count: u32,
) ![]u16 {
    const out = try allocator.alloc(u16, @as(usize, rows) * @as(usize, col_count));
    for (0..@as(usize, rows)) |ri| {
        const s_off = ri * @as(usize, total_cols) + @as(usize, col_start);
        const d_off = ri * @as(usize, col_count);
        @memcpy(out[d_off .. d_off + @as(usize, col_count)], src[s_off .. s_off + @as(usize, col_count)]);
    }
    return out;
}

pub fn prepareDraftInputs(
    anchor_tok: u32,
    mask_token_id: u32,
    block_w: usize,
    carry_len: usize,
    carry_ids: *const [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32,
    carry_wts: *const [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32,
    out_ids: *[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32,
    out_wts: *[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32,
) void {
    @memset(out_ids, mask_token_id);
    @memset(out_wts, 0.0);
    for (0..block_w) |row| {
        out_wts[row * CARRY_TOPK] = 1.0;
    }
    out_ids[0] = anchor_tok;

    const eff_carry = @min(carry_len, block_w -| 1);
    for (0..eff_carry) |ci| {
        const dst_row = (1 + ci) * CARRY_TOPK;
        const src_row = ci * CARRY_TOPK;
        @memcpy(out_ids[dst_row .. dst_row + CARRY_TOPK], carry_ids[src_row .. src_row + CARRY_TOPK]);
        @memcpy(out_wts[dst_row .. dst_row + CARRY_TOPK], carry_wts[src_row .. src_row + CARRY_TOPK]);
    }
}

pub fn mergePartCandidatesHost(
    tp_world: usize,
    m_tokens: usize,
    topk: usize,
    vocab_offs: []const u32,
    part_vals: []const f32,
    part_ids: []const u32,
    out_argmax: ?*[MAX_SOLOSPEC_BLOCK]u32,
    out_carry_ids: ?*[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32,
    out_carry_wts: ?*[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32,
) void {
    const row_cand = CARRY_PARTS * topk;
    const per_rank = m_tokens * row_cand;
    for (0..m_tokens) |t| {
        var best_v: [CARRY_TOPK]f32 = @splat(-1.0e30);
        var best_id: [CARRY_TOPK]u32 = @splat(std.math.maxInt(u32));
        for (0..tp_world) |r| {
            const base = r * per_rank + t * row_cand;
            const v_off = vocab_offs[r];
            for (0..row_cand) |ci| {
                const raw_id = part_ids[base + ci];
                if (raw_id == std.math.maxInt(u32)) continue;
                const gid = raw_id + v_off;
                const val = part_vals[base + ci];
                var dup = false;
                for (0..topk) |k| {
                    if (best_id[k] == gid) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                var ins: ?usize = null;
                for (0..topk) |k| {
                    if (val > best_v[k] or (val == best_v[k] and gid < best_id[k])) {
                        ins = k;
                        break;
                    }
                }
                if (ins) |pos| {
                    var j: usize = topk - 1;
                    while (j > pos) : (j -= 1) {
                        best_v[j] = best_v[j - 1];
                        best_id[j] = best_id[j - 1];
                    }
                    best_v[pos] = val;
                    best_id[pos] = gid;
                }
            }
        }
        if (out_argmax) |oa| oa[t] = best_id[0];
        if (out_carry_ids) |cids| {
            if (out_carry_wts) |cwts| {
                const max_v = best_v[0];
                var sum_e: f32 = 0.0;
                for (0..topk) |k| {
                    const e = if (best_id[k] != std.math.maxInt(u32)) @exp(best_v[k] - max_v) else 0.0;
                    cids[t * CARRY_TOPK + k] = if (best_id[k] != std.math.maxInt(u32)) best_id[k] else best_id[0];
                    cwts[t * CARRY_TOPK + k] = e;
                    sum_e += e;
                }
                const inv_e: f32 = if (sum_e > 0.0) (1.0 / sum_e) else 1.0;
                for (0..topk) |k| cwts[t * CARRY_TOPK + k] *= inv_e;
                for (topk..CARRY_TOPK) |k| {
                    cids[t * CARRY_TOPK + k] = best_id[0];
                    cwts[t * CARRY_TOPK + k] = 0.0;
                }
            }
        }
    }
}

pub fn extractCarryFromLogitsHost(
    logits: []const f32,
    m_tokens: usize,
    vocab_size: usize,
    softcap: f32,
    mask_token_id: u32,
    topk: usize,
    out_ids: *[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32,
    out_wts: *[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32,
) void {
    const eff_k = @min(topk, CARRY_TOPK);
    for (0..m_tokens) |t| {
        const row = logits[t * vocab_size ..][0..vocab_size];
        var best_v: [CARRY_TOPK]f32 = @splat(-std.math.inf(f32));
        var best_id: [CARRY_TOPK]u32 = @splat(0);
        var selected: [CARRY_TOPK]bool = @splat(false);
        for (row, 0..) |raw_v, vid_usize| {
            const vid: u32 = @intCast(vid_usize);
            if (vid == mask_token_id) continue;
            const val: f32 = if (softcap > 0.0) @floatCast(std.math.tanh(@as(f64, raw_v) / @as(f64, softcap)) * @as(f64, softcap)) else raw_v;
            if (!std.math.isFinite(val)) continue;
            var ins: ?usize = null;
            for (0..eff_k) |k| {
                if (!selected[k] or val > best_v[k]) {
                    ins = k;
                    break;
                }
            }
            if (ins) |pos| {
                var j: usize = eff_k - 1;
                while (j > pos) : (j -= 1) {
                    best_v[j] = best_v[j - 1];
                    best_id[j] = best_id[j - 1];
                    selected[j] = selected[j - 1];
                }
                best_v[pos] = val;
                best_id[pos] = vid;
                selected[pos] = true;
            }
        }
        const fallback_id: u32 = if (selected[0]) best_id[0] else 0;
        const max_v: f32 = if (selected[0]) best_v[0] else 0.0;
        var sum_e: f32 = 0.0;
        for (0..eff_k) |k| {
            if (selected[k]) {
                const e = @exp(best_v[k] - max_v);
                out_ids[t * CARRY_TOPK + k] = best_id[k];
                out_wts[t * CARRY_TOPK + k] = e;
                sum_e += e;
            } else {
                out_ids[t * CARRY_TOPK + k] = fallback_id;
                out_wts[t * CARRY_TOPK + k] = 0.0;
            }
        }
        const inv: f32 = if (sum_e > 0.0) 1.0 / sum_e else 1.0;
        for (0..eff_k) |k| out_wts[t * CARRY_TOPK + k] *= inv;
        for (eff_k..CARRY_TOPK) |k| {
            out_ids[t * CARRY_TOPK + k] = fallback_id;
            out_wts[t * CARRY_TOPK + k] = 0.0;
        }
    }
}

test "parseAdapterConfigJson validates LORA, scaling, DoRA rejection, and optional fields" {
    const alloc = std.testing.allocator;
    const cfg = try parseAdapterConfigJson(alloc,
        \\{
        \\  "peft_type": "LORA",
        \\  "r": 128,
        \\  "lora_alpha": 256,
        \\  "use_dora": false,
        \\  "block_size": 16,
        \\  "mask_token_id": 248077,
        \\  "carry_topk": 8,
        \\  "lora_off_at_seed": true
        \\}
    );
    try std.testing.expectEqual(@as(u32, 128), cfg.r);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), cfg.scaling, 1e-6);
    try std.testing.expectEqual(@as(u32, MAX_SOLOSPEC_BLOCK), cfg.block_size);
    try std.testing.expectEqual(@as(?u32, 248077), cfg.mask_token_id);
    try std.testing.expect(cfg.lora_off_at_seed);

    try std.testing.expectError(error.UnsupportedSoloSpecDora, parseAdapterConfigJson(alloc,
        \\{"peft_type": "LORA", "r": 64, "lora_alpha": 128, "use_dora": true}
    ));

    const rslora = try parseAdapterConfigJson(alloc,
        \\{"peft_type": "LORA", "r": 16, "lora_alpha": 32, "use_rslora": true}
    );
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), rslora.scaling, 1e-6);
}

test "parseLoraKey routes QSA, GDN, and mixer LoRA keys" {
    const k1 = parseLoraKey("base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight").?;
    try std.testing.expectEqual(@as(u32, 3), k1.layer_idx);
    try std.testing.expectEqual(ProjectionKind.q_proj, k1.proj);
    try std.testing.expect(!k1.is_lora_b);

    const k2 = parseLoraKey("base_model.model.layers.17.linear_attn.out_proj.lora_B.default.weight").?;
    try std.testing.expectEqual(@as(u32, 17), k2.layer_idx);
    try std.testing.expectEqual(ProjectionKind.out_proj, k2.proj);
    try std.testing.expect(k2.is_lora_b);

    const k3 = parseLoraKey("model.layers.2.linear_attn.in_proj_qkv.lora_A.weight").?;
    try std.testing.expectEqual(ProjectionKind.in_proj_qkv, k3.proj);
    try std.testing.expect(k3.proj.isGdn());

    try std.testing.expect(parseLoraKey("model.layers.0.mlp.gate_proj.lora_A.weight") == null);
}

test "resolveMaskTokenIdFromTokenizerJson detects <|fim_pad|>" {
    const alloc = std.testing.allocator;
    const tok_json =
        \\{
        \\  "added_tokens": [
        \\    {"id": 248076, "content": "<|fim_middle|>"},
        \\    {"id": 248077, "content": "<|fim_pad|>"}
        \\  ]
        \\}
    ;
    try std.testing.expectEqual(@as(?u32, 248077), resolveMaskTokenIdFromTokenizerJson(alloc, tok_json));

    const tok_pri =
        \\{
        \\  "added_tokens": [{"id": 99, "content": "[MASK]"}],
        \\  "model": {"vocab": {"<|fim_pad|>": 248077}}
        \\}
    ;
    try std.testing.expectEqual(@as(?u32, 248077), resolveMaskTokenIdFromTokenizerJson(alloc, tok_pri));
}

test "loadSafetensorsFromSlice converts BF16/F32 LoRA tensors and slices for TP" {
    const alloc = std.testing.allocator;

    // Build minimal synthetic safetensors with 1 BF16 lora_A [2, 4] and 1 F32 lora_B [6, 2]
    const hdr =
        \\{"base_model.model.layers.5.self_attn.o_proj.lora_A.weight":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]},"base_model.model.layers.5.self_attn.o_proj.lora_B.weight":{"dtype":"F32","shape":[6,2],"data_offsets":[16,64]}}
    ;
    var buf = try alloc.alloc(u8, 8 + hdr.len + 64);
    defer alloc.free(buf);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8 .. 8 + hdr.len], hdr);
    const pay = buf[8 + hdr.len ..];

    // BF16 for 1.5 is 0x3FC0, 2.0 is 0x4000
    for (0..8) |i| {
        const val_f32: f32 = @as(f32, @floatFromInt(i + 1)) * 0.5;
        const bf: u16 = @intCast(@as(u32, @bitCast(val_f32)) >> 16);
        std.mem.writeInt(u16, pay[i * 2 ..][0..2], bf, .little);
    }
    for (0..12) |i| {
        const val_f32: f32 = -@as(f32, @floatFromInt(i + 1)) * 0.25;
        std.mem.writeInt(u32, pay[16 + i * 4 ..][0..4], @bitCast(val_f32), .little);
    }

    const cfg = AdapterConfig{ .r = 2, .lora_alpha = 4.0, .scaling = 2.0 };
    var bundle = try loadSafetensorsFromSlice(alloc, cfg, &.{buf});
    defer bundle.deinit();

    try std.testing.expectEqual(@as(usize, 1), bundle.pairs.len);
    const p = bundle.pairs[0];
    try std.testing.expectEqual(@as(u32, 5), p.layer_idx);
    try std.testing.expectEqual(ProjectionKind.o_proj, p.proj);
    try std.testing.expectEqual(@as(u32, 4), p.in_features);
    try std.testing.expectEqual(@as(u32, 6), p.out_features);
    const a0: f32 = @floatCast(@as(f16, @bitCast(p.a_f16[0])));
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), a0, 1e-2);
    const b1: f32 = @floatCast(@as(f16, @bitCast(p.b_f16[1])));
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), b1, 1e-3);

    const a_col_slice = try sliceColsF16(alloc, p.a_f16, p.r, p.in_features, 2, 2);
    defer alloc.free(a_col_slice);
    try std.testing.expectEqual(p.a_f16[2], a_col_slice[0]);
    try std.testing.expectEqual(p.a_f16[6], a_col_slice[2]);
}

test "SoloSpec prediction carry extraction, shift, and TP candidate merge" {
    var ids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(0);
    var wts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(0.0);

    const logits = [_]f32{
        0.1, 1.0, 3.0, -1.0, 99.0, 2.0,
        4.0, -2.0, 0.0, 4.0, 50.0, -5.0,
    };
    extractCarryFromLogitsHost(&logits, 2, 6, 0.0, 4, 3, &ids, &wts);
    try std.testing.expectEqual(@as(u32, 2), ids[0]);
    try std.testing.expectEqual(@as(u32, 5), ids[1]);
    try std.testing.expectEqual(@as(u32, 1), ids[2]);
    try std.testing.expect(ids[0] != 4 and ids[1] != 4 and ids[2] != 4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), wts[0] + wts[1] + wts[2], 1e-5);

    var draft_ids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = undefined;
    var draft_wts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = undefined;
    prepareDraftInputs(42, 4, 4, 1, &ids, &wts, &draft_ids, &draft_wts);
    try std.testing.expectEqual(@as(u32, 42), draft_ids[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), draft_wts[0], 1e-6);
    try std.testing.expectEqual(@as(u32, 2), draft_ids[CARRY_TOPK + 0]);
    try std.testing.expectEqual(@as(u32, 5), draft_ids[CARRY_TOPK + 1]);
    try std.testing.expectEqual(@as(u32, 4), draft_ids[2 * CARRY_TOPK]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), draft_wts[2 * CARRY_TOPK], 1e-6);
    try std.testing.expectEqual(@as(u32, 4), draft_ids[3 * CARRY_TOPK]);

    const m_toks: usize = 1;
    const tk: usize = 2;
    const rc = CARRY_PARTS * tk;
    const pv = try std.testing.allocator.alloc(f32, 2 * rc);
    defer std.testing.allocator.free(pv);
    const pi = try std.testing.allocator.alloc(u32, 2 * rc);
    defer std.testing.allocator.free(pi);
    @memset(pv, -1.0e30);
    @memset(pi, std.math.maxInt(u32));
    pv[0] = 2.5;
    pi[0] = 7;
    pv[rc + 0] = 4.5;
    pi[rc + 0] = 3;
    pv[rc + 1] = 1.5;
    pi[rc + 1] = 1;
    var am: [MAX_SOLOSPEC_BLOCK]u32 = @splat(0);
    var mc_ids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(0);
    var mc_wts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(0.0);
    mergePartCandidatesHost(2, m_toks, tk, &.{ 0, 100 }, pv, pi, &am, &mc_ids, &mc_wts);
    try std.testing.expectEqual(@as(u32, 103), am[0]);
    try std.testing.expectEqual(@as(u32, 103), mc_ids[0]);
    try std.testing.expectEqual(@as(u32, 7), mc_ids[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), mc_wts[0] + mc_wts[1], 1e-5);

    var mc_ids_only: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(0);
    var mc_wts_only: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(0.0);
    mergePartCandidatesHost(2, m_toks, tk, &.{ 0, 100 }, pv, pi, null, &mc_ids_only, &mc_wts_only);
    try std.testing.expectEqualSlices(u32, &mc_ids, &mc_ids_only);
    try std.testing.expectApproxEqAbs(mc_wts[0], mc_wts_only[0], 1e-6);

    var u_ids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(99);
    var u_wts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(99.0);
    const edge_logits = [_]f32{ 9.0, -1.0e30 };
    extractCarryFromLogitsHost(&edge_logits, 1, 2, 0.0, 0, 2, &u_ids, &u_wts);
    try std.testing.expectEqual(@as(u32, 1), u_ids[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), u_wts[0], 1e-6);
    try std.testing.expectEqual(@as(u32, 1), u_ids[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), u_wts[1], 1e-6);
}

test "loadSafetensorsFromSlice rejects empty bundles and duplicate projections" {
    const alloc = std.testing.allocator;
    const empty_hdr = "{}";
    var empty_buf = try alloc.alloc(u8, 8 + empty_hdr.len);
    defer alloc.free(empty_buf);
    std.mem.writeInt(u64, empty_buf[0..8], empty_hdr.len, .little);
    @memcpy(empty_buf[8..], empty_hdr);
    const cfg = AdapterConfig{ .r = 2, .lora_alpha = 4.0, .scaling = 2.0 };
    try std.testing.expectError(error.EmptySoloSpecAdapter, loadSafetensorsFromSlice(alloc, cfg, &.{empty_buf}));

    const dup_hdr =
        \\{"base_model.model.layers.0.self_attn.q_proj.lora_A.weight":{"dtype":"F16","shape":[2,4],"data_offsets":[0,16]},"base_model.model.layers.0.self_attn.q_proj.lora_B.weight":{"dtype":"F16","shape":[4,2],"data_offsets":[16,32]}}
    ;
    var dup_buf = try alloc.alloc(u8, 8 + dup_hdr.len + 32);
    defer alloc.free(dup_buf);
    std.mem.writeInt(u64, dup_buf[0..8], dup_hdr.len, .little);
    @memcpy(dup_buf[8 .. 8 + dup_hdr.len], dup_hdr);
    @memset(dup_buf[8 + dup_hdr.len ..], 0);
    try std.testing.expectError(error.DuplicateLoraMatrix, loadSafetensorsFromSlice(alloc, cfg, &.{ dup_buf, dup_buf }));
}
