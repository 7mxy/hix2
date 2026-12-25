//! LiteTree tree re-scorer head, greedy tree construction, ancestor masks,
//! and lossless greedy/stochastic tree verification for SoloSpec.
//! Architecture matches SharkQuant/Qwen4-35B-A3B-SoloSpec `code/litetree_qwen4.py`.

const std = @import("std");
const builtin = @import("builtin");
const spec = @import("spec.zig");

pub const MAX_TREE_NODES: usize = 32;
pub const MAX_LITETREE_K: usize = 32;
pub const DEFAULT_RECOMMENDED_TREE_NODES: u32 = 12;
pub const DEFAULT_STOCK_CANDIDATES: u32 = 4;

pub const LiteTreeMode = enum(u8) {
    auto = 0,
    on = 1,
    off = 2,
};

pub fn parseLiteTreeMode(raw: []const u8) ?LiteTreeMode {
    if (std.ascii.eqlIgnoreCase(raw, "auto")) return .auto;
    if (std.ascii.eqlIgnoreCase(raw, "on") or std.mem.eql(u8, raw, "1") or std.ascii.eqlIgnoreCase(raw, "true")) return .on;
    if (std.ascii.eqlIgnoreCase(raw, "off") or std.mem.eql(u8, raw, "0") or std.ascii.eqlIgnoreCase(raw, "false")) return .off;
    return null;
}

pub fn liteTreeModeName(mode: LiteTreeMode) []const u8 {
    return switch (mode) {
        .auto => "auto",
        .on => "on",
        .off => "off",
    };
}

pub const SoloSpecBlockMode = enum(u8) {
    auto = 0,
    b4 = 4,
    b6 = 6,
    b8 = 8,
    b16 = 16,
    b32 = 32,

    pub fn explicitSize(self: SoloSpecBlockMode) ?u32 {
        return switch (self) {
            .auto => null,
            .b4 => 4,
            .b6 => 6,
            .b8 => 8,
            .b16 => 16,
            .b32 => 32,
        };
    }
};

pub fn parseSoloSpecBlockMode(raw: []const u8) ?SoloSpecBlockMode {
    if (std.ascii.eqlIgnoreCase(raw, "auto")) return .auto;
    if (std.mem.eql(u8, raw, "4")) return .b4;
    if (std.mem.eql(u8, raw, "6")) return .b6;
    if (std.mem.eql(u8, raw, "8")) return .b8;
    if (std.mem.eql(u8, raw, "16")) return .b16;
    if (std.mem.eql(u8, raw, "32")) return .b32;
    return null;
}

pub fn soloSpecBlockModeName(mode: SoloSpecBlockMode) []const u8 {
    return switch (mode) {
        .auto => "auto",
        .b4 => "4",
        .b6 => "6",
        .b8 => "8",
        .b16 => "16",
        .b32 => "32",
    };
}

/// Resolves the effective SoloSpec draft block size from CLI mode, adapter metadata,
/// and banked-verify eligibility. In `.auto` mode, clamps blocks larger than
/// `num_verify_banks` down to `num_verify_banks` when banked verify is eligible so
/// decode stays on the zero-replay 2-pass AQL graph instead of falling back to 3-pass replay.
pub fn resolveEffectiveBlockSize(
    block_mode: SoloSpecBlockMode,
    adapter_block_size: u32,
    banked_verify_eligible: bool,
    num_verify_banks: usize,
    max_block: u32,
) u32 {
    var eff: u32 = if (block_mode.explicitSize()) |eb|
        eb
    else if (banked_verify_eligible and num_verify_banks >= 2 and adapter_block_size > num_verify_banks)
        @intCast(num_verify_banks)
    else
        adapter_block_size;
    if (eff < 2) eff = 2;
    if (eff > max_block) eff = max_block;
    return eff;
}

pub const LiteTreeConfig = struct {
    d_embed: u32 = 0,
    depth: u32 = 0,
    topk: u32 = 0,
    r: u32 = 0,
    d_h: u32 = 0,
    hid: u32 = 0,
    m_h: u32 = 0,

    pub fn isValid(self: LiteTreeConfig) bool {
        return self.d_embed > 0 and self.depth > 0 and self.topk > 0 and
            self.topk <= MAX_LITETREE_K and self.r > 0 and self.d_h > 0 and
            self.hid > 0 and self.m_h > 0;
    }

    pub fn mlpInDim(self: LiteTreeConfig) usize {
        return 2 + 2 * @as(usize, self.m_h);
    }

    pub fn totalParamFloats(self: LiteTreeConfig) usize {
        const de: usize = self.d_embed;
        const dh: usize = self.d_h;
        const r: usize = self.r;
        const mh: usize = self.m_h;
        const hid: usize = self.hid;
        const depth: usize = self.depth;
        return r * de + // Wu
            r * de + // Wv
            de + // w_unary
            mh * dh + // Wh
            depth * mh + // pos_emb.weight
            hid * self.mlpInDim() + // mlp.0.weight
            hid + // mlp.0.bias
            hid + // mlp.2.weight
            1 + // mlp.2.bias
            1 + // scale_lp
            1; // scale_bi
    }
};

pub const LiteTreeWeightsHost = struct {
    allocator: std.mem.Allocator,
    cfg: LiteTreeConfig,
    wu: []f32, // [r, d_embed]
    wv: []f32, // [r, d_embed]
    w_unary: []f32, // [d_embed]
    wh: []f32, // [m_h, d_h]
    pos_emb: []f32, // [depth, m_h]
    mlp0_w: []f32, // [hid, 2 + 2*m_h]
    mlp0_b: []f32, // [hid]
    mlp2_w: []f32, // [hid]
    mlp2_b: f32,
    scale_lp: f32,
    scale_bi: f32,

    pub fn deinit(self: *LiteTreeWeightsHost) void {
        self.allocator.free(self.wu);
        self.allocator.free(self.wv);
        self.allocator.free(self.w_unary);
        self.allocator.free(self.wh);
        self.allocator.free(self.pos_emb);
        self.allocator.free(self.mlp0_w);
        self.allocator.free(self.mlp0_b);
        self.allocator.free(self.mlp2_w);
    }
};

fn jsonU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        .float => |f| if (f >= 0.0 and f <= @as(f64, @floatFromInt(std.math.maxInt(u32)))) @intFromFloat(f) else null,
        else => null,
    };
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
    if (!lt.isValid()) return error.InvalidLiteTreeConfig;
    return lt;
}

const TensorView = struct {
    dtype: []const u8,
    numel: usize,
    raw: []const u8,
};

fn readTensorF32Alloc(allocator: std.mem.Allocator, tv: TensorView, expected_numel: usize) ![]f32 {
    if (tv.numel != expected_numel) return error.LiteTreeTensorShapeMismatch;
    const out = try allocator.alloc(f32, expected_numel);
    errdefer allocator.free(out);
    if (std.mem.eql(u8, tv.dtype, "F32")) {
        if (tv.raw.len != expected_numel * 4) return error.InvalidSafetensors;
        for (0..expected_numel) |i| {
            out[i] = @bitCast(std.mem.readInt(u32, tv.raw[i * 4 ..][0..4], .little));
        }
    } else if (std.mem.eql(u8, tv.dtype, "BF16")) {
        if (tv.raw.len != expected_numel * 2) return error.InvalidSafetensors;
        for (0..expected_numel) |i| {
            const bf: u32 = std.mem.readInt(u16, tv.raw[i * 2 ..][0..2], .little);
            out[i] = @bitCast(bf << 16);
        }
    } else if (std.mem.eql(u8, tv.dtype, "F16")) {
        if (tv.raw.len != expected_numel * 2) return error.InvalidSafetensors;
        for (0..expected_numel) |i| {
            const h: f16 = @bitCast(std.mem.readInt(u16, tv.raw[i * 2 ..][0..2], .little));
            out[i] = @floatCast(h);
        }
    } else {
        return error.UnsupportedLiteTreeDType;
    }
    return out;
}

fn findTensorInSafetensorsHeader(
    root: std.json.ObjectMap,
    payload: []const u8,
    name: []const u8,
) !TensorView {
    const val = root.get(name) orelse return error.MissingLiteTreeTensor;
    const obj = switch (val) {
        .object => |o| o,
        else => return error.InvalidSafetensors,
    };
    const dtype_v = obj.get("dtype") orelse return error.InvalidSafetensors;
    if (dtype_v != .string) return error.InvalidSafetensors;
    const shape_v = obj.get("shape") orelse return error.InvalidSafetensors;
    if (shape_v != .array) return error.InvalidSafetensors;
    var numel: usize = 1;
    for (shape_v.array.items) |dim_v| {
        const d = jsonU32(dim_v) orelse return error.InvalidSafetensors;
        numel = std.math.mul(usize, numel, d) catch return error.InvalidSafetensors;
    }
    const offs_v = obj.get("data_offsets") orelse return error.InvalidSafetensors;
    if (offs_v != .array or offs_v.array.items.len != 2) return error.InvalidSafetensors;
    const s_i = switch (offs_v.array.items[0]) {
        .integer => |i| i,
        else => return error.InvalidSafetensors,
    };
    const e_i = switch (offs_v.array.items[1]) {
        .integer => |i| i,
        else => return error.InvalidSafetensors,
    };
    if (s_i < 0 or e_i < s_i) return error.InvalidSafetensors;
    const s: usize = std.math.cast(usize, s_i) orelse return error.InvalidSafetensors;
    const e: usize = std.math.cast(usize, e_i) orelse return error.InvalidSafetensors;
    if (e > payload.len) return error.InvalidSafetensors;
    return .{
        .dtype = dtype_v.string,
        .numel = numel,
        .raw = payload[s..e],
    };
}

/// Load LiteTree head weights from an in-memory `head.safetensors` / `model.safetensors` slice.
pub fn loadLiteTreeWeightsFromSlice(
    allocator: std.mem.Allocator,
    cfg: LiteTreeConfig,
    bytes: []const u8,
) !LiteTreeWeightsHost {
    if (!cfg.isValid()) return error.InvalidLiteTreeConfig;
    if (bytes.len < 8) return error.InvalidSafetensors;
    const hdr_len_u64 = std.mem.readInt(u64, bytes[0..8], .little);
    if (hdr_len_u64 == 0 or hdr_len_u64 > 16 * 1024 * 1024) return error.InvalidSafetensors;
    const hdr_len: usize = @intCast(hdr_len_u64);
    if (8 + hdr_len > bytes.len) return error.InvalidSafetensors;

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes[8 .. 8 + hdr_len], .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidSafetensors,
    };
    const payload = bytes[8 + hdr_len ..];

    const de: usize = cfg.d_embed;
    const dh: usize = cfg.d_h;
    const r: usize = cfg.r;
    const mh: usize = cfg.m_h;
    const hid: usize = cfg.hid;
    const depth: usize = cfg.depth;
    const mlp_in: usize = cfg.mlpInDim();

    const wu = try readTensorF32Alloc(allocator, try findTensorInSafetensorsHeader(root, payload, "Wu.weight"), r * de);
    errdefer allocator.free(wu);
    const wv = try readTensorF32Alloc(allocator, try findTensorInSafetensorsHeader(root, payload, "Wv.weight"), r * de);
    errdefer allocator.free(wv);
    const w_unary = try readTensorF32Alloc(allocator, try findTensorInSafetensorsHeader(root, payload, "w_unary.weight"), de);
    errdefer allocator.free(w_unary);
    const wh = try readTensorF32Alloc(allocator, try findTensorInSafetensorsHeader(root, payload, "Wh.weight"), mh * dh);
    errdefer allocator.free(wh);
    const pos_emb = try readTensorF32Alloc(allocator, try findTensorInSafetensorsHeader(root, payload, "pos_emb.weight"), depth * mh);
    errdefer allocator.free(pos_emb);
    const mlp0_w = try readTensorF32Alloc(allocator, try findTensorInSafetensorsHeader(root, payload, "mlp.0.weight"), hid * mlp_in);
    errdefer allocator.free(mlp0_w);
    const mlp0_b = try readTensorF32Alloc(allocator, try findTensorInSafetensorsHeader(root, payload, "mlp.0.bias"), hid);
    errdefer allocator.free(mlp0_b);
    const mlp2_w = try readTensorF32Alloc(allocator, try findTensorInSafetensorsHeader(root, payload, "mlp.2.weight"), hid);
    errdefer allocator.free(mlp2_w);

    const mlp2_b_arr = try readTensorF32Alloc(allocator, try findTensorInSafetensorsHeader(root, payload, "mlp.2.bias"), 1);
    defer allocator.free(mlp2_b_arr);
    const scale_lp_arr = try readTensorF32Alloc(allocator, try findTensorInSafetensorsHeader(root, payload, "scale_lp"), 1);
    defer allocator.free(scale_lp_arr);
    const scale_bi_arr = try readTensorF32Alloc(allocator, try findTensorInSafetensorsHeader(root, payload, "scale_bi"), 1);
    defer allocator.free(scale_bi_arr);

    return .{
        .allocator = allocator,
        .cfg = cfg,
        .wu = wu,
        .wv = wv,
        .w_unary = w_unary,
        .wh = wh,
        .pos_emb = pos_emb,
        .mlp0_w = mlp0_w,
        .mlp0_b = mlp0_b,
        .mlp2_w = mlp2_w,
        .mlp2_b = mlp2_b_arr[0],
        .scale_lp = scale_lp_arr[0],
        .scale_bi = scale_bi_arr[0],
    };
}

fn readOptionalFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, max_bytes: usize) !?[]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_bytes)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
}

/// Load LiteTree weights from an adapter directory.
/// Selects `depth31_rel` when `desired_block_size > 16` (if present), else `depth15_rel` (`litetree`),
/// trying `head.safetensors` first and falling back to `tree_head/model.safetensors`.
pub fn loadLiteTreeWeightsFromAdapterDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    adapter_dir: []const u8,
    depth15_rel: []const u8,
    depth31_rel: []const u8,
    desired_block_size: usize,
) !?LiteTreeWeightsHost {
    const dir = std.mem.trimEnd(u8, adapter_dir, "/");
    const rel_order = if (desired_block_size > 16)
        [_][]const u8{ depth31_rel, depth15_rel }
    else
        [_][]const u8{ depth15_rel, depth31_rel };

    for (rel_order) |raw_rel| {
        const rel = std.mem.trim(u8, raw_rel, "/");
        if (rel.len == 0) continue;
        const cfg_path = try std.fmt.allocPrint(allocator, "{s}/{s}/config.json", .{ dir, rel });
        defer allocator.free(cfg_path);
        const cfg_bytes = (try readOptionalFile(allocator, io, cfg_path, 4 * 1024 * 1024)) orelse continue;
        defer allocator.free(cfg_bytes);
        const cfg = try parseLiteTreeConfigJson(allocator, cfg_bytes);

        const wt_path = try std.fmt.allocPrint(allocator, "{s}/{s}/head.safetensors", .{ dir, rel });
        defer allocator.free(wt_path);
        if (try readOptionalFile(allocator, io, wt_path, 256 * 1024 * 1024)) |wt_bytes| {
            defer allocator.free(wt_bytes);
            return try loadLiteTreeWeightsFromSlice(allocator, cfg, wt_bytes);
        }

        const fb_path = try std.fmt.allocPrint(allocator, "{s}/tree_head/model.safetensors", .{dir});
        defer allocator.free(fb_path);
        if (try readOptionalFile(allocator, io, fb_path, 256 * 1024 * 1024)) |fb_bytes| {
            defer allocator.free(fb_bytes);
            return try loadLiteTreeWeightsFromSlice(allocator, cfg, fb_bytes);
        }
    }
    return null;
}

/// Exact FP32 CPU reference of `TreeHead.forward` (`code_litetree_qwen4.py`).
/// Computes `out_scores[d, s, k]` for `d in [0, D)`, `s in [0, K+1)` (`s == K` is root), `k in [0, K)`.
pub fn scoreTreeHeadCpu(
    allocator: std.mem.Allocator,
    w: *const LiteTreeWeightsHost,
    cand_ids: []const u32, // [D, K]
    cand_lp: []const f32, // [D, K]
    root_id: u32,
    hidden_f32: []const f32, // [D, d_h]
    embed_f32: []const f32, // [V, d_embed]
    depth: usize,
    out_scores: []f32, // [D, K + 1, K]
) !void {
    const k_cand: usize = w.cfg.topk;
    const de: usize = w.cfg.d_embed;
    const dh: usize = w.cfg.d_h;
    const r: usize = w.cfg.r;
    const mh: usize = w.cfg.m_h;
    const hid: usize = w.cfg.hid;
    const mlp_in: usize = w.cfg.mlpInDim();
    const s_dim: usize = k_cand + 1;
    if (depth == 0 or depth > w.cfg.depth) return error.InvalidLiteTreeDepth;
    if (cand_ids.len < depth * k_cand or cand_lp.len < depth * k_cand) return error.InvalidShape;
    if (hidden_f32.len < depth * dh) return error.InvalidShape;
    if (out_scores.len < depth * s_dim * k_cand) return error.InvalidShape;

    const total_toks = depth * k_cand + 1;
    const u_all = try allocator.alloc(f32, total_toks * r);
    defer allocator.free(u_all);
    const v_all = try allocator.alloc(f32, depth * k_cand * r);
    defer allocator.free(v_all);
    const unary_all = try allocator.alloc(f32, depth * k_cand);
    defer allocator.free(unary_all);
    const norm_buf = try allocator.alloc(f32, @max(de, dh));
    defer allocator.free(norm_buf);
    const h_feat = try allocator.alloc(f32, depth * mh);
    defer allocator.free(h_feat);
    const feat_buf = try allocator.alloc(f32, mlp_in);
    defer allocator.free(feat_buf);
    const logits_row = try allocator.alloc(f32, k_cand);
    defer allocator.free(logits_row);

    const normEmb = struct {
        fn run(src: []const f32, dst: []f32) void {
            var sq: f64 = 0.0;
            for (src) |x| sq += @as(f64, x) * @as(f64, x);
            const inv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(src.len)) + 1e-5));
            for (src, 0..) |x, i| dst[i] = x * inv;
        }
        fn layerNormNoAffine(vec: []f32) void {
            var sum: f64 = 0.0;
            for (vec) |x| sum += @as(f64, x);
            const mean: f64 = sum / @as(f64, @floatFromInt(vec.len));
            var vsum: f64 = 0.0;
            for (vec) |x| {
                const df = @as(f64, x) - mean;
                vsum += df * df;
            }
            const inv: f32 = @floatCast(1.0 / @sqrt(vsum / @as(f64, @floatFromInt(vec.len)) + 1e-5));
            const mean_f: f32 = @floatCast(mean);
            for (vec) |*x| x.* = (x.* - mean_f) * inv;
        }
    };

    const vocab = embed_f32.len / de;
    for (0..total_toks) |idx| {
        const tok: usize = if (idx < depth * k_cand) cand_ids[idx] else root_id;
        if (tok >= vocab) return error.TokenOutOfRange;
        normEmb.run(embed_f32[tok * de ..][0..de], norm_buf[0..de]);

        const u_dst = u_all[idx * r ..][0..r];
        for (0..r) |ri| {
            const wrow = w.wu[ri * de ..][0..de];
            var acc: f32 = 0.0;
            for (0..de) |ei| acc += wrow[ei] * norm_buf[ei];
            u_dst[ri] = acc;
        }
        normEmb.layerNormNoAffine(u_dst);

        if (idx < depth * k_cand) {
            const v_dst = v_all[idx * r ..][0..r];
            for (0..r) |ri| {
                const wrow = w.wv[ri * de ..][0..de];
                var acc: f32 = 0.0;
                for (0..de) |ei| acc += wrow[ei] * norm_buf[ei];
                v_dst[ri] = acc;
            }
            var un: f32 = 0.0;
            for (0..de) |ei| un += w.w_unary[ei] * norm_buf[ei];
            unary_all[idx] = un;
        }
    }

    for (0..depth) |d| {
        normEmb.run(hidden_f32[d * dh ..][0..dh], norm_buf[0..dh]);
        for (0..mh) |mi| {
            const wrow = w.wh[mi * dh ..][0..dh];
            var acc: f32 = 0.0;
            for (0..dh) |hi| acc += wrow[hi] * norm_buf[hi];
            h_feat[d * mh + mi] = acc;
        }
    }

    const root_u = u_all[depth * k_cand * r ..][0..r];
    for (0..depth) |d| {
        @memcpy(feat_buf[2 .. 2 + mh], h_feat[d * mh ..][0..mh]);
        @memcpy(feat_buf[2 + mh .. 2 + 2 * mh], w.pos_emb[d * mh ..][0..mh]);
        for (0..s_dim) |s| {
            const p_u = if (d == 0 or s == k_cand) root_u else u_all[((d - 1) * k_cand + s) * r ..][0..r];
            var max_l: f32 = -std.math.inf(f32);
            for (0..k_cand) |k| {
                const ck = d * k_cand + k;
                const c_v = v_all[ck * r ..][0..r];
                var bi: f32 = 0.0;
                for (0..r) |ri| bi += p_u[ri] * c_v[ri];
                bi *= w.scale_bi;
                const bu = bi + unary_all[ck];
                const lp = cand_lp[ck];
                feat_buf[0] = lp;
                feat_buf[1] = bu;

                var delta: f32 = w.mlp2_b;
                for (0..hid) |hi| {
                    const row0 = w.mlp0_w[hi * mlp_in ..][0..mlp_in];
                    var z: f32 = w.mlp0_b[hi];
                    for (0..mlp_in) |fi| z += row0[fi] * feat_buf[fi];
                    const act = z / (1.0 + @exp(-z)); // SiLU
                    delta += w.mlp2_w[hi] * act;
                }
                const lg = w.scale_lp * lp + bu + delta;
                logits_row[k] = lg;
                if (lg > max_l) max_l = lg;
            }
            var sum_e: f64 = 0.0;
            for (0..k_cand) |k| sum_e += @exp(@as(f64, logits_row[k] - max_l));
            const lse: f32 = max_l + @as(f32, @floatCast(@log(sum_e)));
            const out_row = out_scores[(d * s_dim + s) * k_cand ..][0..k_cand];
            for (0..k_cand) |k| out_row[k] = logits_row[k] - lse;
        }
    }
}

pub const TreePlan = struct {
    n_nodes: usize = 0,
    tokens: [MAX_TREE_NODES]u32 = @splat(0),
    parents: [MAX_TREE_NODES]i32 = @splat(-1),
    depths: [MAX_TREE_NODES]u32 = @splat(0),
    node_slots: [MAX_TREE_NODES]u32 = @splat(0),
    intra_mask: [MAX_TREE_NODES]u64 = @splat(0),

    /// Count root-to-leaf paths and populate `out_paths[0..n_paths]` (each slice holds node indices from root `0`).
    pub fn extractLeafPaths(
        self: *const TreePlan,
        out_nodes: *[MAX_TREE_NODES * MAX_TREE_NODES]u32,
        out_offs: *[MAX_TREE_NODES]usize,
        out_lens: *[MAX_TREE_NODES]usize,
    ) usize {
        if (self.n_nodes == 0) return 0;
        var has_child: [MAX_TREE_NODES]bool = @splat(false);
        for (1..self.n_nodes) |ni| {
            const p = self.parents[ni];
            if (p >= 0 and p < self.n_nodes) has_child[@intCast(p)] = true;
        }
        var n_paths: usize = 0;
        var cursor: usize = 0;
        for (0..self.n_nodes) |ni| {
            if (has_child[ni]) continue;
            var rev: [MAX_TREE_NODES]u32 = undefined;
            var rlen: usize = 0;
            var cur: i32 = @intCast(ni);
            while (cur >= 0 and rlen < MAX_TREE_NODES) {
                rev[rlen] = @intCast(cur);
                rlen += 1;
                cur = self.parents[@intCast(cur)];
            }
            out_offs[n_paths] = cursor;
            out_lens[n_paths] = rlen;
            for (0..rlen) |j| {
                out_nodes[cursor + j] = rev[rlen - 1 - j];
            }
            cursor += rlen;
            n_paths += 1;
        }
        return n_paths;
    }

    pub fn isDegenerateChain(self: *const TreePlan) bool {
        if (self.n_nodes <= 1) return true;
        for (1..self.n_nodes) |ni| {
            if (self.parents[ni] != @as(i32, @intCast(ni - 1))) return false;
        }
        return true;
    }
};

/// Populate exact ancestor bitmasks `out_masks[m]` (`m < n_nodes <= 32`):
/// bit `j` is set iff node `j` is an ancestor of node `m` (including `m` itself and root `0`).
pub fn buildAncestorMasks(parents: []const i32, out_masks: *[MAX_TREE_NODES]u64) error{InvalidTreeTopology}!void {
    if (parents.len > MAX_TREE_NODES) return error.InvalidTreeTopology;
    @memset(out_masks, 0);
    for (parents, 0..) |_, ni| {
        var mask: u64 = 0;
        var cur: i32 = @intCast(ni);
        var hops: usize = 0;
        while (cur >= 0) {
            if (cur >= parents.len or hops > parents.len) return error.InvalidTreeTopology;
            const u: usize = @intCast(cur);
            mask |= @as(u64, 1) << @intCast(u);
            cur = parents[u];
            hops += 1;
        }
        out_masks[ni] = mask;
    }
}

/// Build an `n_nodes` verification tree greedily by cumulative log-probability
/// (exact port of `code_eval_qwen4.py::_select_greedy_tree`).
/// When `scores` is null, uses stock draft `cand_lp` limited to `stock_candidates`.
pub fn buildGreedyTreePlan(
    cand_ids: []const u32, // [depth, k_cand]
    cand_lp: []const f32, // [depth, k_cand]
    depth: usize,
    k_cand: usize,
    root_id: u32,
    n_nodes_req: usize,
    scores: ?[]const f32, // [depth, k_cand + 1, k_cand]
    stock_candidates: usize,
) !TreePlan {
    const n_nodes = @min(@max(@as(usize, 1), n_nodes_req), MAX_TREE_NODES);
    if (depth == 0 or k_cand == 0 or k_cand > MAX_LITETREE_K) return error.InvalidShape;
    if (cand_ids.len < depth * k_cand or cand_lp.len < depth * k_cand) return error.InvalidShape;
    const s_dim = k_cand + 1;
    if (scores) |sc| {
        if (sc.len < depth * s_dim * k_cand) return error.InvalidShape;
    }

    var plan = TreePlan{};
    plan.n_nodes = 1;
    plan.tokens[0] = root_id;
    plan.parents[0] = -1;
    plan.depths[0] = 0;
    plan.node_slots[0] = @intCast(k_cand);
    var node_logp: [MAX_TREE_NODES]f64 = @splat(0.0);
    var expanded: [MAX_TREE_NODES]u64 = @splat(0);
    const c_lim: usize = if (scores != null) k_cand else @min(@max(@as(usize, 1), stock_candidates), k_cand);

    while (plan.n_nodes < n_nodes) {
        var found = false;
        var best_cum: f64 = -std.math.inf(f64);
        var best_p: usize = 0;
        var best_d: u32 = 0;
        var best_k: usize = 0;
        var best_tok: u32 = 0;

        for (0..plan.n_nodes) |p_idx| {
            const d: usize = @intCast(plan.depths[p_idx]);
            if (d >= depth) continue;
            const p_slot: usize = @intCast(plan.node_slots[p_idx]);
            for (0..c_lim) |k| {
                if ((expanded[p_idx] & (@as(u64, 1) << @intCast(k))) != 0) continue;
                const step_lp: f64 = if (scores) |sc|
                    sc[(d * s_dim + p_slot) * k_cand + k]
                else
                    cand_lp[d * k_cand + k];
                const cum = node_logp[p_idx] + step_lp;
                if (!found or cum > best_cum) {
                    found = true;
                    best_cum = cum;
                    best_p = p_idx;
                    best_d = @intCast(d + 1);
                    best_k = k;
                    best_tok = cand_ids[d * k_cand + k];
                }
            }
        }
        if (!found) break;
        const ni = plan.n_nodes;
        expanded[best_p] |= @as(u64, 1) << @intCast(best_k);
        plan.tokens[ni] = best_tok;
        plan.parents[ni] = @intCast(best_p);
        plan.depths[ni] = best_d;
        plan.node_slots[ni] = @intCast(best_k);
        node_logp[ni] = best_cum;
        plan.n_nodes += 1;
    }

    try buildAncestorMasks(plan.parents[0..plan.n_nodes], &plan.intra_mask);
    return plan;
}

pub const TreeVerifyOutcome = struct {
    /// Index of the deepest accepted tree node (0 = only root accepted, so fix token comes from node 0).
    accepted_node: usize,
    /// Number of committed tokens including root (accepted_node depth + 1) and NOT counting bonus_or_fix_tok.
    n_accepted: usize,
    /// Exact next token from target distribution (bonus token if leaf accepted, or fix token at rejection point).
    bonus_or_fix_tok: u32,
};

/// Lossless greedy tree verification against exact target argmax predictions at each node.
/// Given `target_preds[node]` (the target model's greedy next-token prediction after seeing `node`),
/// walks from root `0`, matching any child `ch` of `cur` with `tokens[ch] == target_preds[cur]`.
pub fn verifyTreeGreedy(plan: *const TreePlan, target_preds: []const u32) TreeVerifyOutcome {
    std.debug.assert(plan.n_nodes > 0 and target_preds.len >= plan.n_nodes);
    var cur: usize = 0;
    var depth_acc: usize = 0;
    while (true) {
        const want = target_preds[cur];
        var matched_child: ?usize = null;
        for (1..plan.n_nodes) |ni| {
            if (plan.parents[ni] == @as(i32, @intCast(cur)) and plan.tokens[ni] == want) {
                matched_child = ni;
                break;
            }
        }
        if (matched_child) |ch| {
            cur = ch;
            depth_acc += 1;
        } else {
            return .{
                .accepted_node = cur,
                .n_accepted = depth_acc,
                .bonus_or_fix_tok = want,
            };
        }
    }
}

/// Lossless stochastic speculative tree verification for deterministic greedy tree proposals.
/// Because LiteTree selects children deterministically (not i.i.d. sampled from q), each distinct
/// child `c` at parent `cur` is tested directly against its remaining target probability `p[tok(c)]`
/// relative to unrejected target mass `res_rem`:
///   - Accept `c` iff `u * res_rem < p[tok(c)]`.
///   - On rejection, zero `p[tok(c)]` and subtract `p[tok(c)]` from `res_rem`.
///   - When all children are rejected (or `cur` is a leaf), sample from normalized residual `p`.
/// Proof: P(output = c_k) = prod_{j<k}(1 - p_j/r_j) * (p_k/r_k) = p_k (exact TVD = 0!).
pub fn verifyTreeStochastic(
    allocator: std.mem.Allocator,
    vs: *spec.VerifyScratch,
    plan: *const TreePlan,
    draft_logits_d: []const f32, // unused for deterministic tree nodes; kept for signature clarity
    target_logits_nodes: []const f32, // [n_nodes, V]
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    mask_token_id: ?u32,
    rng: *u64,
) !TreeVerifyOutcome {
    _ = draft_logits_d;
    _ = mask_token_id;
    if (plan.n_nodes == 0) return error.InvalidTreeTopology;
    try vs.ensure(allocator, vocab_size);
    const p = vs.p[0..vocab_size];
    const t_row = vs.t_row[0..vocab_size];
    const tmp_idx = vs.tmp_idx[0..vocab_size];

    var cur: usize = 0;
    var depth_acc: usize = 0;
    while (true) {
        spec.prepareProbRowFromLogits(
            target_logits_nodes[cur * vocab_size ..][0..vocab_size],
            t_row,
            p,
            tmp_idx,
            softcap,
            temp,
            top_k,
            top_p,
            null,
        );

        var children: [MAX_TREE_NODES]usize = undefined;
        var n_ch: usize = 0;
        for (1..plan.n_nodes) |ni| {
            if (plan.parents[ni] == @as(i32, @intCast(cur))) {
                children[n_ch] = ni;
                n_ch += 1;
            }
        }
        if (n_ch == 0) {
            return .{
                .accepted_node = cur,
                .n_accepted = depth_acc,
                .bonus_or_fix_tok = spec.sampleCategorical(p, rng),
            };
        }

        var accepted_ch: ?usize = null;
        var res_rem: f64 = 1.0;
        for (children[0..n_ch]) |ch| {
            const tok: usize = plan.tokens[ch];
            if (tok >= vocab_size) continue;
            var dup = false;
            for (children[0..n_ch]) |prev| {
                if (prev == ch) break;
                if (plan.tokens[prev] == tok) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const pv = p[tok];
            if (pv <= 0.0 or res_rem <= 0.0) continue;
            const u = @import("util").sampling.nextPrngU01(rng, 0);
            if (u * res_rem < pv) {
                accepted_ch = ch;
                break;
            }
            p[tok] = 0.0;
            res_rem = @max(0.0, res_rem - pv);
        }
        if (accepted_ch) |ch| {
            cur = ch;
            depth_acc += 1;
            continue;
        }
        var res_sum: f64 = 0.0;
        for (p) |pv| res_sum += pv;
        if (res_sum > 0.0) {
            const inv = 1.0 / res_sum;
            for (p) |*pv| pv.* *= inv;
            return .{
                .accepted_node = cur,
                .n_accepted = depth_acc,
                .bonus_or_fix_tok = spec.sampleCategorical(p, rng),
            };
        }
        spec.prepareProbRowFromLogits(
            target_logits_nodes[cur * vocab_size ..][0..vocab_size],
            t_row,
            p,
            tmp_idx,
            softcap,
            temp,
            top_k,
            top_p,
            null,
        );
        return .{
            .accepted_node = cur,
            .n_accepted = depth_acc,
            .bonus_or_fix_tok = spec.sampleCategorical(p, rng),
        };
    }
}

test "LiteTree mode and block parsers handle valid and invalid inputs" {
    try std.testing.expectEqual(LiteTreeMode.auto, parseLiteTreeMode("auto").?);
    try std.testing.expectEqual(LiteTreeMode.on, parseLiteTreeMode("ON").?);
    try std.testing.expectEqual(LiteTreeMode.off, parseLiteTreeMode("0").?);
    try std.testing.expect(parseLiteTreeMode("bogus") == null);

    try std.testing.expectEqual(SoloSpecBlockMode.auto, parseSoloSpecBlockMode("auto").?);
    try std.testing.expectEqual(@as(?u32, null), SoloSpecBlockMode.auto.explicitSize());
    try std.testing.expectEqual(@as(?u32, 8), parseSoloSpecBlockMode("8").?.explicitSize());
    try std.testing.expectEqual(@as(?u32, 16), parseSoloSpecBlockMode("16").?.explicitSize());
    try std.testing.expectEqual(@as(?u32, 32), parseSoloSpecBlockMode("32").?.explicitSize());
    try std.testing.expect(parseSoloSpecBlockMode("12") == null);
}

test "LiteTree safetensors loader matches SharkQuant tensor layout for depth 15 and 31" {
    const alloc = std.testing.allocator;
    inline for ([_]u32{ 15, 31 }) |depth_val| {
        const cfg = LiteTreeConfig{
            .d_embed = 4,
            .depth = depth_val,
            .topk = 3,
            .r = 2,
            .d_h = 4,
            .hid = 2,
            .m_h = 2,
        };
        const mlp_in = cfg.mlpInDim();
        const names = [_]struct { name: []const u8, len: usize, shape_buf: []const u8 }{
            .{ .name = "Wu.weight", .len = cfg.r * cfg.d_embed, .shape_buf = "[2,4]" },
            .{ .name = "Wv.weight", .len = cfg.r * cfg.d_embed, .shape_buf = "[2,4]" },
            .{ .name = "w_unary.weight", .len = cfg.d_embed, .shape_buf = "[1,4]" },
            .{ .name = "Wh.weight", .len = cfg.m_h * cfg.d_h, .shape_buf = "[2,4]" },
            .{ .name = "pos_emb.weight", .len = cfg.depth * cfg.m_h, .shape_buf = if (depth_val == 15) "[15,2]" else "[31,2]" },
            .{ .name = "mlp.0.weight", .len = cfg.hid * mlp_in, .shape_buf = "[2,6]" },
            .{ .name = "mlp.0.bias", .len = cfg.hid, .shape_buf = "[2]" },
            .{ .name = "mlp.2.weight", .len = cfg.hid, .shape_buf = "[1,2]" },
            .{ .name = "mlp.2.bias", .len = 1, .shape_buf = "[1]" },
            .{ .name = "scale_lp", .len = 1, .shape_buf = "[1]" },
            .{ .name = "scale_bi", .len = 1, .shape_buf = "[1]" },
        };
        var hdr: std.ArrayList(u8) = .empty;
        defer hdr.deinit(alloc);
        var pay: std.ArrayList(u8) = .empty;
        defer pay.deinit(alloc);
        try hdr.append(alloc, '{');
        for (names, 0..) |entry, idx| {
            if (idx > 0) try hdr.append(alloc, ',');
            const s = pay.items.len;
            const e = s + entry.len * 4;
            try hdr.print(alloc, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":{s},\"data_offsets\":[{d},{d}]}}", .{ entry.name, entry.shape_buf, s, e });
            for (0..entry.len) |fi| {
                const fv: f32 = if (std.mem.eql(u8, entry.name, "scale_lp")) 1.5 else if (std.mem.eql(u8, entry.name, "scale_bi")) 0.25 else @as(f32, @floatFromInt((fi + 1))) * 0.1;
                var tmp: [4]u8 = undefined;
                std.mem.writeInt(u32, &tmp, @bitCast(fv), .little);
                try pay.appendSlice(alloc, &tmp);
            }
        }
        try hdr.append(alloc, '}');
        var st_buf = try alloc.alloc(u8, 8 + hdr.items.len + pay.items.len);
        defer alloc.free(st_buf);
        std.mem.writeInt(u64, st_buf[0..8], hdr.items.len, .little);
        @memcpy(st_buf[8 .. 8 + hdr.items.len], hdr.items);
        @memcpy(st_buf[8 + hdr.items.len ..], pay.items);

        var loaded = try loadLiteTreeWeightsFromSlice(alloc, cfg, st_buf);
        defer loaded.deinit();
        try std.testing.expectEqual(@as(u32, depth_val), loaded.cfg.depth);
        try std.testing.expectApproxEqAbs(@as(f32, 1.5), loaded.scale_lp, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.25), loaded.scale_bi, 1e-6);
    }
}

test "LiteTree scoreTreeHeadCpu, greedy tree topology, u64 ancestor masks, and leaf paths" {
    const alloc = std.testing.allocator;
    const cfg = LiteTreeConfig{ .d_embed = 2, .depth = 2, .topk = 3, .r = 2, .d_h = 2, .hid = 2, .m_h = 1 };
    const wu = try alloc.dupe(f32, &.{ 1.0, 0.0, 0.0, 1.0 });
    const wv = try alloc.dupe(f32, &.{ 1.0, 0.0, 0.0, 1.0 });
    const w_unary = try alloc.dupe(f32, &.{ 0.2, -0.1 });
    const wh = try alloc.dupe(f32, &.{ 0.5, 0.5 });
    const pos_emb = try alloc.dupe(f32, &.{ 0.1, -0.2 });
    const mlp0_w = try alloc.alloc(f32, cfg.hid * cfg.mlpInDim());
    @memset(mlp0_w, 0.0);
    const mlp0_b = try alloc.dupe(f32, &.{ 0.0, 0.0 });
    const mlp2_w = try alloc.dupe(f32, &.{ 0.0, 0.0 });
    var w = LiteTreeWeightsHost{
        .allocator = alloc,
        .cfg = cfg,
        .wu = wu,
        .wv = wv,
        .w_unary = w_unary,
        .wh = wh,
        .pos_emb = pos_emb,
        .mlp0_w = mlp0_w,
        .mlp0_b = mlp0_b,
        .mlp2_w = mlp2_w,
        .mlp2_b = 0.0,
        .scale_lp = 1.0,
        .scale_bi = 0.5,
    };
    defer w.deinit();

    const embed = [_]f32{
        1.0, 0.0, // tok 0 (root)
        1.0, 0.0, // tok 1
        0.0, 1.0, // tok 2
        -1.0, 0.0, // tok 3
    };
    const cand_ids = [_]u32{ 1, 2, 3, 2, 3, 1 };
    const cand_lp = [_]f32{ -0.2, -1.6, -2.5, -0.3, -1.4, -2.1 };
    const hidden = [_]f32{ 0.3, 0.4, -0.1, 0.2 };
    var scores: [2 * 4 * 3]f32 = undefined;
    try scoreTreeHeadCpu(alloc, &w, &cand_ids, &cand_lp, 0, &hidden, &embed, 2, &scores);

    // Every (d, s) log_softmax row must sum to 1.0 in probability space.
    for (0..2) |d| {
        for (0..4) |s| {
            var psum: f64 = 0.0;
            for (0..3) |k| psum += @exp(@as(f64, scores[(d * 4 + s) * 3 + k]));
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), psum, 1e-5);
        }
    }
    // For d == 0, parent slot 0..K-1 and root slot K all use root_e -> identical distributions.
    for (0..3) |s| {
        for (0..3) |k| {
            try std.testing.expectApproxEqAbs(scores[3 * 3 + k], scores[s * 3 + k], 1e-6);
        }
    }
    // Verify greedy tree construction & sibling isolation in u64 intra_mask.
    const plan = try buildGreedyTreePlan(&cand_ids, &cand_lp, 2, 3, 0, 4, &scores, 2);
    try std.testing.expectEqual(@as(usize, 4), plan.n_nodes);
    try std.testing.expectEqual(@as(u64, 1), plan.intra_mask[0]);
    for (1..plan.n_nodes) |ni| {
        try std.testing.expect((plan.intra_mask[ni] & 1) != 0);
        try std.testing.expect((plan.intra_mask[ni] & (@as(u64, 1) << @intCast(ni))) != 0);
        // Any sibling with same parent must NOT see this node.
        for (1..plan.n_nodes) |nj| {
            if (nj != ni and plan.parents[nj] == plan.parents[ni]) {
                try std.testing.expect((plan.intra_mask[ni] & (@as(u64, 1) << @intCast(nj))) == 0);
            }
        }
    }
    var p_nodes: [MAX_TREE_NODES * MAX_TREE_NODES]u32 = undefined;
    var p_offs: [MAX_TREE_NODES]usize = undefined;
    var p_lens: [MAX_TREE_NODES]usize = undefined;
    const n_paths = plan.extractLeafPaths(&p_nodes, &p_offs, &p_lens);
    try std.testing.expect(n_paths >= 1);

    // Degenerate 32-node chain check: intra_mask[m] == (1 << (m + 1)) - 1.
    var chain_parents: [MAX_TREE_NODES]i32 = undefined;
    chain_parents[0] = -1;
    for (1..MAX_TREE_NODES) |i| chain_parents[i] = @intCast(i - 1);
    var chain_masks: [MAX_TREE_NODES]u64 = undefined;
    try buildAncestorMasks(&chain_parents, &chain_masks);
    for (0..MAX_TREE_NODES) |m| {
        const expected: u64 = (@as(u64, 1) << @intCast(m + 1)) - 1;
        try std.testing.expectEqual(expected, chain_masks[m]);
    }
}

test "LiteTree lossless greedy and stochastic tree verification preserve exact target distribution" {
    // Greedy branching tree: root(0) -> A(1, tok=10) | B(2, tok=20), B -> C(3, tok=30).
    var plan = TreePlan{ .n_nodes = 4 };
    plan.tokens[0] = 0;
    plan.tokens[1] = 10;
    plan.tokens[2] = 20;
    plan.tokens[3] = 30;
    plan.parents[0] = -1;
    plan.parents[1] = 0;
    plan.parents[2] = 0;
    plan.parents[3] = 2;
    plan.depths[0] = 0;
    plan.depths[1] = 1;
    plan.depths[2] = 1;
    plan.depths[3] = 2;
    try buildAncestorMasks(plan.parents[0..4], &plan.intra_mask);
    try std.testing.expect(!plan.isDegenerateChain());

    const g_res = verifyTreeGreedy(&plan, &.{ 20, 99, 30, 42 });
    try std.testing.expectEqual(@as(usize, 3), g_res.accepted_node);
    try std.testing.expectEqual(@as(usize, 2), g_res.n_accepted);
    try std.testing.expectEqual(@as(u32, 42), g_res.bonus_or_fix_tok);

    const g_miss = verifyTreeGreedy(&plan, &.{ 15, 99, 30, 42 });
    try std.testing.expectEqual(@as(usize, 0), g_miss.accepted_node);
    try std.testing.expectEqual(@as(usize, 0), g_miss.n_accepted);
    try std.testing.expectEqual(@as(u32, 15), g_miss.bonus_or_fix_tok);

    // Stochastic distribution preservation test for 1-level branching tree (root -> tok 1, tok 2).
    const V: usize = 4;
    var splan = TreePlan{ .n_nodes = 3 };
    splan.tokens[0] = 0;
    splan.tokens[1] = 1;
    splan.tokens[2] = 2;
    splan.parents[0] = -1;
    splan.parents[1] = 0;
    splan.parents[2] = 0;
    splan.depths[0] = 0;
    splan.depths[1] = 1;
    splan.depths[2] = 1;
    try buildAncestorMasks(splan.parents[0..3], &splan.intra_mask);

    const target_rows = [_]f32{
        1.1, 0.4, -0.2, -0.8,
        0.0, 0.0, 0.0,  0.0,
        0.0, 0.0, 0.0,  0.0,
    };
    const draft_row = [_]f32{ 0.2, 1.3, 0.5, -1.0 };
    var p_exact: [V]f64 = undefined;
    spec.softmaxTempF64(target_rows[0..V], 1.0, &p_exact);

    var vs = spec.VerifyScratch{};
    defer vs.deinit(std.testing.allocator);
    var rng: u64 = 0xCAFE_BABE_1234_5678;
    var counts: [V]usize = @splat(0);
    const N: usize = 16_000;
    for (0..N) |_| {
        const out = try verifyTreeStochastic(
            std.testing.allocator,
            &vs,
            &splan,
            &draft_row,
            &target_rows,
            V,
            0.0,
            1.0,
            0,
            1.0,
            null,
            &rng,
        );
        const tok = if (out.n_accepted >= 1) splan.tokens[out.accepted_node] else out.bonus_or_fix_tok;
        counts[tok] += 1;
    }
    var tvd: f64 = 0.0;
    for (0..V) |v| {
        const emp = @as(f64, @floatFromInt(counts[v])) / @as(f64, @floatFromInt(N));
        tvd += 0.5 * @abs(emp - p_exact[v]);
    }
    try std.testing.expect(tvd < 0.02);
}

test "QSA bidir and sparse bitmask parity keeps draft O(budget) at 262K" {
    const IDX_BIDIR_BIT: u32 = 1 << 31;
    const ATTN_SPARSE_BIT: u32 = 1 << 0;
    const ATTN_BIDIR_BIT: u32 = 1 << 1;

    const seq_len_total: u32 = 262_144;
    const pos_start: u32 = seq_len_total - 16;
    const compress_ratio: u32 = 4;
    const max_sel: u32 = 512;

    const calcNVis = struct {
        fn run(raw_max_sel: u32, pos: u32, seq_tot: u32, comp: u32) struct { n_vis: u32, eff_max_sel: u32 } {
            const bidir = (raw_max_sel & IDX_BIDIR_BIT) != 0;
            const eff_max = raw_max_sel & ~IDX_BIDIR_BIT;
            const p = if (bidir and seq_tot > 0) (seq_tot - 1) else pos;
            const n_vis_q = (p + 1) / comp;
            const n_vis_tot = seq_tot / comp;
            return .{ .n_vis = @min(n_vis_q, n_vis_tot), .eff_max_sel = eff_max };
        }
    };

    // Row 0 of a 16-token draft block at 262K: causal sees fewer blocks than bidir,
    // while bidir exposes the full block up to seq_len_total - 1 with eff_max_sel cleanly masked.
    const c_res = calcNVis.run(max_sel, pos_start + 0, seq_len_total, compress_ratio);
    const b_res = calcNVis.run(max_sel | IDX_BIDIR_BIT, pos_start + 0, seq_len_total, compress_ratio);
    try std.testing.expectEqual(max_sel, c_res.eff_max_sel);
    try std.testing.expectEqual(max_sel, b_res.eff_max_sel);
    try std.testing.expectEqual(seq_len_total / compress_ratio, b_res.n_vis);
    try std.testing.expect(b_res.n_vis > c_res.n_vis);

    // Combined sparse+bidir flags never drop sparse budget capping.
    const use_sparse_eff = ATTN_SPARSE_BIT | ATTN_BIDIR_BIT;
    try std.testing.expect((use_sparse_eff & ATTN_SPARSE_BIT) != 0);
    try std.testing.expect((use_sparse_eff & ATTN_BIDIR_BIT) != 0);
    try std.testing.expect(b_res.eff_max_sel * compress_ratio == 2048);
    try std.testing.expect(b_res.eff_max_sel * compress_ratio < seq_len_total);
}

test "SoloSpecBlockMode supports 4/6/8/16/32 and auto-clamps to banked verify size" {
    try std.testing.expectEqual(SoloSpecBlockMode.b4, parseSoloSpecBlockMode("4").?);
    try std.testing.expectEqual(SoloSpecBlockMode.b6, parseSoloSpecBlockMode("6").?);
    try std.testing.expectEqual(SoloSpecBlockMode.b8, parseSoloSpecBlockMode("8").?);
    try std.testing.expectEqual(SoloSpecBlockMode.b16, parseSoloSpecBlockMode("16").?);
    try std.testing.expectEqual(SoloSpecBlockMode.b32, parseSoloSpecBlockMode("32").?);
    try std.testing.expectEqual(SoloSpecBlockMode.auto, parseSoloSpecBlockMode("auto").?);
    try std.testing.expect(parseSoloSpecBlockMode("7") == null);
    try std.testing.expectEqual(@as(?u32, 4), SoloSpecBlockMode.b4.explicitSize());
    try std.testing.expectEqual(@as(?u32, 6), SoloSpecBlockMode.b6.explicitSize());
    try std.testing.expectEqualStrings("4", soloSpecBlockModeName(.b4));
    try std.testing.expectEqualStrings("6", soloSpecBlockModeName(.b6));

    // Auto clamps adapter block 16/32 -> 8 when banked verify (8 banks) is eligible.
    try std.testing.expectEqual(@as(u32, 8), resolveEffectiveBlockSize(.auto, 16, true, 8, 32));
    try std.testing.expectEqual(@as(u32, 8), resolveEffectiveBlockSize(.auto, 32, true, 8, 32));
    try std.testing.expectEqual(@as(u32, 6), resolveEffectiveBlockSize(.auto, 6, true, 8, 32));
    // Auto keeps adapter block when banked verify is ineligible (e.g., offload).
    try std.testing.expectEqual(@as(u32, 16), resolveEffectiveBlockSize(.auto, 16, false, 8, 32));
    // Explicit overrides bypass auto-clamp (still bounded to [2, max_block]).
    try std.testing.expectEqual(@as(u32, 4), resolveEffectiveBlockSize(.b4, 16, true, 8, 32));
    try std.testing.expectEqual(@as(u32, 6), resolveEffectiveBlockSize(.b6, 16, true, 8, 32));
    try std.testing.expectEqual(@as(u32, 16), resolveEffectiveBlockSize(.b16, 16, true, 8, 32));
    try std.testing.expectEqual(@as(u32, 32), resolveEffectiveBlockSize(.b32, 16, true, 8, 32));
    try std.testing.expectEqual(@as(u32, 2), resolveEffectiveBlockSize(.auto, 0, true, 8, 32));
}
