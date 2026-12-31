//! Native HuggingFace safetensors loader and YaRN/compressed RoPE generator
//! for DeepSeek-V4.1-Flash DSpine2 b8. Eliminates offline Python packing and
//! precomputed projection tables so any prompt length >= 128 runs directly.
const std = @import("std");
const safetensors = @import("../../loader/safetensors.zig");
const fitq = @import("../../loader/fitq.zig");
const fwht_host = @import("../../loader/fwht_host.zig");
const mxfp = @import("../../quant/mxfp.zig");
const tail = @import("dspine_tail.zig");

pub const H = tail.D; // 5120
pub const R = 64; // qk_rope_head_dim
pub const V = tail.V; // 129280
pub const CORE_K = 8192;
pub const NUM_STAGES = 3;
pub const NUM_EXPERTS = 128;

pub const RopeConfig = struct {
    theta: f64 = 160000.0,
    factor: f64 = 16.0,
    beta_fast: f64 = 32.0,
    beta_slow: f64 = 1.0,
    original_max_pos: f64 = 65536.0,
    noise_token_id: u32 = 128799,
};

/// Compute YaRN-compressed RoPE (cos, sin) pairs for `[start_pos, start_pos + count)`.
/// Output layout: `count * R` f32 values (`count * (R/2)` interleaved `{cos, sin}`).
pub fn computeCompressedRope(cfg: RopeConfig, start_pos: usize, count: usize, out: []f32) !void {
    if (out.len < count * R) return error.BufferTooSmall;
    if (cfg.theta <= 1.0 or cfg.factor <= 0.0 or cfg.original_max_pos <= 0.0) return error.InvalidRopeConfig;
    const half = R / 2;
    const log_theta = @log(cfg.theta);
    const two_pi = 2.0 * std.math.pi;
    const lo_raw = @as(f64, @floatFromInt(R)) * @log(cfg.original_max_pos / (cfg.beta_fast * two_pi)) / (2.0 * log_theta);
    const hi_raw = @as(f64, @floatFromInt(R)) * @log(cfg.original_max_pos / (cfg.beta_slow * two_pi)) / (2.0 * log_theta);
    const lo: f64 = @floatFromInt(@max(@as(i64, 0), @as(i64, @intFromFloat(@floor(lo_raw)))));
    const hi: f64 = @floatFromInt(@min(@as(i64, R - 1), @as(i64, @intFromFloat(@ceil(hi_raw)))));
    if (hi <= lo) return error.InvalidRopeConfig;

    var inv_freq: [half]f64 = undefined;
    for (0..half) |d| {
        const keep = 1.0 - std.math.clamp((@as(f64, @floatFromInt(d)) - lo) / (hi - lo), 0.0, 1.0);
        const base_f = 1.0 / std.math.pow(f64, cfg.theta, @as(f64, @floatFromInt(2 * d)) / @as(f64, @floatFromInt(R)));
        inv_freq[d] = base_f / cfg.factor * (1.0 - keep) + base_f * keep;
    }

    for (0..count) |t| {
        const p: f64 = @floatFromInt(start_pos + t);
        const dst = out[t * R ..][0..R];
        for (0..half) |d| {
            const angle = p * inv_freq[d];
            dst[2 * d] = @floatCast(@cos(angle));
            dst[2 * d + 1] = @floatCast(@sin(angle));
        }
    }
}

pub fn parseRopeConfig(allocator: std.mem.Allocator, json_bytes: []const u8) !RopeConfig {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfig;
    const text = if (parsed.value.object.get("text_config")) |tc|
        (if (tc == .object) tc.object else return error.InvalidConfig)
    else
        parsed.value.object;
    var cfg: RopeConfig = .{};
    if (getNum(text, "compress_rope_theta")) |v| cfg.theta = v;
    if (getNum(text, "dspark_noise_token_id")) |v| {
        if (v < 0 or v >= V) return error.InvalidConfig;
        cfg.noise_token_id = @intFromFloat(v);
    }
    if (text.get("rope_scaling")) |rs| {
        if (rs == .object) {
            if (getNum(rs.object, "factor")) |v| cfg.factor = v;
            if (getNum(rs.object, "beta_fast")) |v| cfg.beta_fast = v;
            if (getNum(rs.object, "beta_slow")) |v| cfg.beta_slow = v;
            if (getNum(rs.object, "original_max_position_embeddings")) |v| cfg.original_max_pos = v;
        }
    }
    return cfg;
}

fn getNum(obj: std.json.ObjectMap, key: []const u8) ?f64 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

inline fn e8m0Scale(b: u8) f32 {
    if (b == 0) return std.math.exp2(@as(f32, -127.0));
    if (b == 0xff) return std.math.nan(f32);
    return @bitCast(@as(u32, b) << 23);
}

/// Convert raw tensor bytes (F32, F16, BF16, or FP8 E4M3 with UE8M0 block scales) into F32.
pub fn decodeToF32(
    meta: *const safetensors.TensorMeta,
    raw: []const u8,
    scale_meta: ?*const safetensors.TensorMeta,
    scale_raw: ?[]const u8,
    out: []f32,
) !void {
    const n = meta.numel();
    if (out.len != n) return error.TensorSizeMismatch;
    switch (meta.dtype) {
        .f32 => {
            const src = std.mem.bytesAsSlice(f32, raw);
            if (src.len != n) return error.TensorSizeMismatch;
            @memcpy(out, src);
        },
        .f16 => {
            const src = std.mem.bytesAsSlice(f16, raw);
            if (src.len != n) return error.TensorSizeMismatch;
            for (src, out) |s, *d| d.* = @floatCast(s);
        },
        .bf16 => {
            const src = std.mem.bytesAsSlice(u16, raw);
            if (src.len != n) return error.TensorSizeMismatch;
            for (src, out) |s, *d| d.* = fitq.bf16ToF32(s);
        },
        .f8_e4m3 => {
            const sm = scale_meta orelse return error.MissingFp8Scale;
            const sraw = scale_raw orelse return error.MissingFp8Scale;
            if (meta.ndim != 2 or sm.ndim != 2) return error.UnsupportedFp8Shape;
            const rows = meta.shape[0];
            const cols = meta.shape[1];
            const srows = sm.shape[0];
            const scols = sm.shape[1];
            if (srows == 0 or scols == 0 or rows % srows != 0 or cols % scols != 0) return error.UnsupportedFp8Shape;
            const bn = rows / srows;
            const bk = cols / scols;
            if (raw.len != n or sraw.len != srows * scols) return error.TensorSizeMismatch;
            for (0..rows) |r| {
                const sr = r / bn;
                const wrow = raw[r * cols ..][0..cols];
                const drow = out[r * cols ..][0..cols];
                for (0..scols) |sc_i| {
                    const sc = e8m0Scale(sraw[sr * scols + sc_i]);
                    const c0 = sc_i * bk;
                    for (0..bk) |k| {
                        drow[c0 + k] = mxfp.fp8E4m3ToF32(wrow[c0 + k]) * sc;
                    }
                }
            }
        },
        else => return error.UnsupportedDType,
    }
}

/// Convert raw tensor bytes (F32, F16, BF16, or FP8 E4M3 with UE8M0 block scales) into F16.
pub fn decodeToF16(
    meta: *const safetensors.TensorMeta,
    raw: []const u8,
    scale_meta: ?*const safetensors.TensorMeta,
    scale_raw: ?[]const u8,
    out: []f16,
) !void {
    const n = meta.numel();
    if (out.len != n) return error.TensorSizeMismatch;
    switch (meta.dtype) {
        .f16 => {
            const src = std.mem.bytesAsSlice(f16, raw);
            if (src.len != n) return error.TensorSizeMismatch;
            @memcpy(out, src);
        },
        .f32 => {
            const src = std.mem.bytesAsSlice(f32, raw);
            if (src.len != n) return error.TensorSizeMismatch;
            for (src, out) |s, *d| d.* = @floatCast(s);
        },
        .bf16 => {
            const src = std.mem.bytesAsSlice(u16, raw);
            if (src.len != n) return error.TensorSizeMismatch;
            for (src, out) |s, *d| d.* = @floatCast(fitq.bf16ToF32(s));
        },
        .f8_e4m3 => {
            const sm = scale_meta orelse return error.MissingFp8Scale;
            const sraw = scale_raw orelse return error.MissingFp8Scale;
            if (meta.ndim != 2 or sm.ndim != 2) return error.UnsupportedFp8Shape;
            const rows = meta.shape[0];
            const cols = meta.shape[1];
            const srows = sm.shape[0];
            const scols = sm.shape[1];
            if (srows == 0 or scols == 0 or rows % srows != 0 or cols % scols != 0) return error.UnsupportedFp8Shape;
            const bn = rows / srows;
            const bk = cols / scols;
            if (raw.len != n or sraw.len != srows * scols) return error.TensorSizeMismatch;
            for (0..rows) |r| {
                const sr = r / bn;
                const wrow = raw[r * cols ..][0..cols];
                const drow = out[r * cols ..][0..cols];
                for (0..scols) |sc_i| {
                    const sc = e8m0Scale(sraw[sr * scols + sc_i]);
                    const c0 = sc_i * bk;
                    for (0..bk) |k| {
                        drow[c0 + k] = @floatCast(mxfp.fp8E4m3ToF32(wrow[c0 + k]) * sc);
                    }
                }
            }
        },
        else => return error.UnsupportedDType,
    }
}

/// Unrotate rows `[row_start, row_start + row_count)` of a FITQ2 target `embed.weight`
/// or `head.weight` directly into FP16, matching `pack.py:unrotate` with zero Python.
pub fn unrotateFitq2Rows(
    q_bytes: []const u8,
    scales: []const f32,
    signs_bits: ?[]const u32,
    row_start: usize,
    row_count: usize,
    out_f16: []f16,
) !void {
    if (out_f16.len != row_count * H) return error.TensorSizeMismatch;
    if (signs_bits) |sb| {
        if (sb.len * 32 != H) return error.InvalidSignShape;
    }
    var row_buf: [H]f32 = undefined;
    for (0..row_count) |ri| {
        const r = row_start + ri;
        const sc = scales[r];
        const qrow = q_bytes[r * H ..][0..H];
        for (0..H) |c| {
            row_buf[c] = (@as(f32, @floatFromInt(qrow[c])) - 128.0) * sc;
        }
        if (signs_bits) |sb| {
            var tile: usize = 0;
            while (tile < H) : (tile += 128) {
                fwht_host.fwht128InplaceF32(row_buf[tile..][0..128]);
            }
            for (0..H) |c| {
                const bit = (sb[c >> 5] >> @intCast(c & 31)) & 1;
                if (bit != 0) row_buf[c] = -row_buf[c];
            }
        }
        const dst = out_f16[ri * H ..][0..H];
        for (0..H) |c| dst[c] = @floatCast(row_buf[c]);
    }
}

/// Read an open HF safetensors directory (e.g. `DeepSeek-V4.1-Flash-1214-DSpine2-b8`).
pub const HfBundle = struct {
    allocator: std.mem.Allocator,
    dir: []u8,
    files: []safetensors.SafetensorsFile,
    map: std.StringHashMapUnmanaged(usize) = .{},
    rope: RopeConfig,

    pub fn open(allocator: std.mem.Allocator, io: std.Io, dir: []const u8) !HfBundle {
        const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir});
        defer allocator.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(cfg_bytes);
        const rope = try parseRopeConfig(allocator, cfg_bytes);

        const idx_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{dir});
        defer allocator.free(idx_path);
        const idx_bytes = try std.Io.Dir.cwd().readFileAlloc(io, idx_path, allocator, .limited(16 * 1024 * 1024));
        defer allocator.free(idx_bytes);

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
        defer parsed.deinit();
        const wm = parsed.value.object.get("weight_map") orelse return error.InvalidIndex;
        if (wm != .object) return error.InvalidIndex;

        var shard_names: std.ArrayList([]u8) = .empty;
        defer {
            for (shard_names.items) |s| allocator.free(s);
            shard_names.deinit(allocator);
        }
        var shard_ids = std.StringHashMapUnmanaged(usize){};
        defer shard_ids.deinit(allocator);

        var it = wm.object.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* != .string) return error.InvalidIndex;
            const sname = e.value_ptr.string;
            if (!shard_ids.contains(sname)) {
                const dup = try allocator.dupe(u8, sname);
                errdefer allocator.free(dup);
                try shard_ids.put(allocator, dup, shard_names.items.len);
                try shard_names.append(allocator, dup);
            }
        }

        const files = try allocator.alloc(safetensors.SafetensorsFile, shard_names.items.len);
        var opened: usize = 0;
        errdefer {
            for (files[0..opened]) |*f| f.deinit();
            allocator.free(files);
        }
        for (shard_names.items, 0..) |sname, i| {
            const p = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, sname });
            defer allocator.free(p);
            files[i] = try safetensors.SafetensorsFile.open(allocator, p);
            opened += 1;
        }

        var map: std.StringHashMapUnmanaged(usize) = .{};
        errdefer {
            var mit = map.keyIterator();
            while (mit.next()) |k| allocator.free(k.*);
            map.deinit(allocator);
        }
        for (files, 0..) |*f, fi| {
            for (f.tensors) |*t| {
                if (map.contains(t.name)) continue;
                const k = try allocator.dupe(u8, t.name);
                try map.put(allocator, k, fi);
            }
        }

        return .{
            .allocator = allocator,
            .dir = try allocator.dupe(u8, dir),
            .files = files,
            .map = map,
            .rope = rope,
        };
    }

    pub fn deinit(self: *HfBundle) void {
        var mit = self.map.keyIterator();
        while (mit.next()) |k| self.allocator.free(k.*);
        self.map.deinit(self.allocator);
        for (self.files) |*f| f.deinit();
        self.allocator.free(self.files);
        self.allocator.free(self.dir);
    }

    pub fn get(self: *const HfBundle, name: []const u8) !struct { meta: *const safetensors.TensorMeta, raw: []const u8 } {
        const fi = self.map.get(name) orelse return error.MissingTensor;
        const f = &self.files[fi];
        const m = f.getTensor(name) orelse return error.MissingTensor;
        return .{ .meta = m, .raw = f.tensorBytes(m) };
    }

    pub fn readF32(self: *const HfBundle, name: []const u8, out: []f32) !void {
        const t = try self.get(name);
        if (t.meta.dtype == .f8_e4m3 and std.mem.endsWith(u8, name, ".weight")) {
            const sname = try std.fmt.allocPrint(self.allocator, "{s}scale", .{name[0 .. name.len - "weight".len]});
            defer self.allocator.free(sname);
            const st = try self.get(sname);
            return decodeToF32(t.meta, t.raw, st.meta, st.raw, out);
        }
        return decodeToF32(t.meta, t.raw, null, null, out);
    }

    pub fn readF16(self: *const HfBundle, name: []const u8, out: []f16) !void {
        const t = try self.get(name);
        if (t.meta.dtype == .f8_e4m3 and std.mem.endsWith(u8, name, ".weight")) {
            const sname = try std.fmt.allocPrint(self.allocator, "{s}scale", .{name[0 .. name.len - "weight".len]});
            defer self.allocator.free(sname);
            const st = try self.get(sname);
            return decodeToF16(t.meta, t.raw, st.meta, st.raw, out);
        }
        return decodeToF16(t.meta, t.raw, null, null, out);
    }

    pub fn readRawBytes(self: *const HfBundle, name: []const u8) ![]const u8 {
        return (try self.get(name)).raw;
    }

    pub fn readCoreIds(self: *const HfBundle, out: *[CORE_K]u32) !void {
        const t = try self.get("selected_prefix_bridge.core_ids");
        if (t.meta.numel() != CORE_K) return error.InvalidBridgeVocab;
        switch (t.meta.dtype) {
            .i64 => {
                const src = std.mem.bytesAsSlice(i64, t.raw);
                for (src, out) |v, *d| {
                    if (v < 0 or v >= V) return error.InvalidBridgeVocab;
                    d.* = @intCast(v);
                }
            },
            .i32 => {
                const src = std.mem.bytesAsSlice(i32, t.raw);
                for (src, out) |v, *d| {
                    if (v < 0 or v >= V) return error.InvalidBridgeVocab;
                    d.* = @intCast(v);
                }
            },
            .u32 => {
                const src = std.mem.bytesAsSlice(u32, t.raw);
                for (src, out) |v, *d| {
                    if (v >= V) return error.InvalidBridgeVocab;
                    d.* = v;
                }
            },
            else => return error.UnsupportedDType,
        }
    }
};

/// Reader for target FITQ2 `embed.weight`, `head.weight`, and `norm.weight`.
pub const TargetTables = struct {
    allocator: std.mem.Allocator,
    f1: safetensors.SafetensorsFile,
    f2: safetensors.SafetensorsFile,
    norm_meta: *const safetensors.TensorMeta,
    emb_q: []const u8,
    emb_s: []const f32,
    head_q: []const u8,
    head_s: []const f32,
    head_signs: []const u32,

    pub fn open(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) !TargetTables {
        // Resolve shard filenames from model.safetensors.index.json when present; fall back to
        // the canonical single-shard/2-shard names only if no index exists.
        var p1: []u8 = undefined;
        var p2: []u8 = undefined;
        var resolved = false;
        const idx_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{model_dir});
        defer allocator.free(idx_path);
        if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, allocator, .limited(16 * 1024 * 1024))) |idx_bytes| {
            defer allocator.free(idx_bytes);
            if (std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{})) |parsed_val| {
                var parsed = parsed_val;
                defer parsed.deinit();
                if (parsed.value == .object) {
                    if (parsed.value.object.get("weight_map")) |wm| {
                        if (wm == .object) {
                            const s1 = wm.object.get("embed.weight.q");
                            const s2 = wm.object.get("head.weight.q");
                            if (s1 != null and s1.? == .string and s2 != null and s2.? == .string) {
                                p1 = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, s1.?.string });
                                errdefer allocator.free(p1);
                                p2 = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, s2.?.string });
                                resolved = true;
                            }
                        }
                    }
                }
            } else |_| {}
        } else |_| {}
        if (!resolved) {
            p1 = try std.fmt.allocPrint(allocator, "{s}/model-00001-of-00054.safetensors", .{model_dir});
            errdefer allocator.free(p1);
            p2 = try std.fmt.allocPrint(allocator, "{s}/model-00002-of-00054.safetensors", .{model_dir});
        }
        defer allocator.free(p1);
        defer allocator.free(p2);
        var f1 = try safetensors.SafetensorsFile.open(allocator, p1);
        errdefer f1.deinit();
        var f2 = try safetensors.SafetensorsFile.open(allocator, p2);
        errdefer f2.deinit();

        const norm_m = f1.getTensor("norm.weight") orelse return error.MissingTargetNorm;
        const eq_m = f1.getTensor("embed.weight.q") orelse return error.MissingTargetEmbed;
        const es_m = f1.getTensor("embed.weight.scales") orelse return error.MissingTargetEmbedScales;
        const hq_m = f2.getTensor("head.weight.q") orelse return error.MissingTargetHead;
        const hs_m = f2.getTensor("head.weight.s_row") orelse return error.MissingTargetHeadScales;
        const sg_m = f2.getTensor("HEAD.in.lm_head.signs") orelse return error.MissingTargetHeadSigns;
        if (eq_m.numel() != V * H or hq_m.numel() != V * H or es_m.numel() != V or hs_m.numel() != V)
            return error.InvalidTargetShape;
        const es_f32 = try allocReadF32(allocator, &f1, es_m);
        errdefer allocator.free(es_f32);
        const hs_f32 = try allocReadF32(allocator, &f2, hs_m);
        errdefer allocator.free(hs_f32);
        const sg_raw = f2.tensorBytes(sg_m);
        const sg_u32 = try allocator.alloc(u32, sg_raw.len / 4);
        errdefer allocator.free(sg_u32);
        @memcpy(std.mem.sliceAsBytes(sg_u32), sg_raw);

        return .{
            .allocator = allocator,
            .f1 = f1,
            .f2 = f2,
            .norm_meta = norm_m,
            .emb_q = f1.tensorBytes(eq_m),
            .emb_s = es_f32,
            .head_q = f2.tensorBytes(hq_m),
            .head_s = hs_f32,
            .head_signs = sg_u32,
        };
    }

    fn allocReadF32(allocator: std.mem.Allocator, f: *const safetensors.SafetensorsFile, m: *const safetensors.TensorMeta) ![]f32 {
        const out = try allocator.alloc(f32, m.numel());
        errdefer allocator.free(out);
        try decodeToF32(m, f.tensorBytes(m), null, null, out);
        return out;
    }

    pub fn deinit(self: *TargetTables) void {
        self.allocator.free(self.head_signs);
        self.allocator.free(self.head_s);
        self.allocator.free(self.emb_s);
        self.f2.deinit();
        self.f1.deinit();
    }

    pub fn readNormF32(self: *const TargetTables, out: []f32) !void {
        try decodeToF32(self.norm_meta, self.f1.tensorBytes(self.norm_meta), null, null, out);
    }

    pub fn readEmbedRows(self: *const TargetTables, row_start: usize, row_count: usize, out: []f16) !void {
        return unrotateFitq2Rows(self.emb_q, self.emb_s, null, row_start, row_count, out);
    }

    pub fn readHeadRows(self: *const TargetTables, row_start: usize, row_count: usize, out: []f16) !void {
        return unrotateFitq2Rows(self.head_q, self.head_s, self.head_signs, row_start, row_count, out);
    }
};

test "computeCompressedRope produces finite unit-norm pairs across dynamic positions" {
    const cfg: RopeConfig = .{};
    var out: [16 * R]f32 = undefined;
    for ([_]usize{ 0, 1, 127, 4095, 54174, 131072, 262000 }) |pos| {
        try computeCompressedRope(cfg, pos, 16, &out);
        for (0..16) |t| {
            for (0..R / 2) |d| {
                const c = out[t * R + 2 * d];
                const s = out[t * R + 2 * d + 1];
                try std.testing.expect(std.math.isFinite(c) and std.math.isFinite(s));
                try std.testing.expectApproxEqAbs(@as(f32, 1.0), c * c + s * s, 1e-5);
            }
        }
    }
    // Position 0 must always be (cos=1, sin=0).
    try computeCompressedRope(cfg, 0, 1, out[0..R]);
    for (0..R / 2) |d| {
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), out[2 * d], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), out[2 * d + 1], 1e-6);
    }
}

test "decodeToF32 handles fp8 e4m3 with ue8m0 block scales" {
    const t = std.testing;
    // 1x32 weight row: 0x38 = 1.0 in E4M3FN; scale 128 = 2^(128-127) = 2.0
    var w: [32]u8 = @splat(0x38);
    w[1] = 0x40; // 2.0 in E4M3FN
    const sc = [_]u8{128};
    const wm = safetensors.TensorMeta{ .name = @constCast("w"), .dtype = .f8_e4m3, .shape = .{ 1, 32, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .data_off_start = 0, .data_off_end = 32 };
    const sm = safetensors.TensorMeta{ .name = @constCast("s"), .dtype = .f8_e8m0, .shape = .{ 1, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .data_off_start = 0, .data_off_end = 1 };
    var out: [32]f32 = undefined;
    try decodeToF32(&wm, &w, &sm, &sc, &out);
    try t.expectApproxEqAbs(@as(f32, 2.0), out[0], 1e-5);
    try t.expectApproxEqAbs(@as(f32, 4.0), out[1], 1e-5);
    try t.expectApproxEqAbs(@as(f32, 2.0), out[31], 1e-5);
}

test "e8m0Scale matches exp2(b-127) for finite exponents" {
    try std.testing.expectApproxEqRel(std.math.exp2(@as(f32, -127.0)), e8m0Scale(0), 1e-6);
    try std.testing.expectApproxEqRel(@as(f32, 1.0), e8m0Scale(127), 1e-6);
    try std.testing.expectApproxEqRel(@as(f32, 2.0), e8m0Scale(128), 1e-6);
    try std.testing.expectApproxEqRel(@as(f32, 0.5), e8m0Scale(126), 1e-6);
}
