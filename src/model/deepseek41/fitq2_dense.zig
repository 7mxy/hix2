//! DeepSeek-V4.1 FITQ2: per-layer plans for the dense (non-routed-expert) projections.
//!
//! Maps the HI2 loader's TP slices (`weights.zig` `MatrixSliceSpec`) onto FITQ2 record
//! shards, resolves every packed / plain8 projection with the shared FITQ loader, and checks
//! exact (unquantized) tensors for presence and shape. Upload goes through the same
//! `fitq_loader_common.uploadMatrixPlan` path as the Engram WKV and expert projections, and
//! the result is a `fitq2_projection.Projection` per matrix.
//!
//! The runner only sees `Projection`s; this file owns which records exist per layer and how
//! each one is sliced for a TP rank.

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const model_config = @import("../../loader/model_config.zig");
const fitq = @import("../../loader/fitq_loader_common.zig");
const fitq2_projection = @import("fitq2_projection.zig");
const mtp_core = @import("../../spec/mtp_core.zig");

pub const MAX_O_GROUPS_LOCAL: usize = 32;

/// TP slice of one `[N, K]` matrix: rows `[row_start, row_start+row_count)`, cols likewise.
/// A zero count means the full extent. Same meaning as `weights.zig` `MatrixSliceSpec`.
pub const Slice = struct {
    row_start: u32 = 0,
    row_count: u32 = 0,
    col_start: u32 = 0,
    col_count: u32 = 0,
};

/// The subset of `weights.TpShardPlan` the dense plans need (kept local to avoid an import cycle).
pub const TpSlice = struct {
    tp_world: u32,
    tp_rank: u32,
    n_heads_local: u32,
    head_start: u32,
    o_groups_local: u32,
    o_group_start: u32,
    shared_active: bool,
    shared_inter_local: u32,
    shared_inter_start: u32,
    head_sharded: bool = false,
    head_vocab_local: u32 = 0,
    head_vocab_offset: u32 = 0,
};

pub fn sliceToShard(s: Slice, n_full: u32, k_full: u32) !fitq.QuantBlobShard {
    const rows_partial = s.row_count != 0 and !(s.row_start == 0 and s.row_count == n_full);
    const cols_partial = s.col_count != 0 and !(s.col_start == 0 and s.col_count == k_full);
    if (rows_partial and cols_partial) return error.UnsupportedFitq2Slice;
    if (rows_partial) return .{ .row_shard = .{ .row_lo = s.row_start, .row_count = s.row_count } };
    if (cols_partial) return .{ .k_shard = .{ .k_lo = s.col_start, .k_slice = s.col_count } };
    return .full;
}

pub const MatPlan = struct {
    name: []const u8,
    plan: fitq.ResolvedMatrixPlan,

    pub fn arenaBytes(self: *const MatPlan) usize {
        const p = &self.plan;
        return p.qdataLen() + p.effScaleLen() + p.signInLen() + p.outSignsLen() + @sizeOf(abi.Hix2FitqDesc) + 5 * 256;
    }

    pub fn upload(
        self: *const MatPlan,
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        arena: *arena_mod.VramArena,
        src: *const fitq.Fitq2Source,
        sign_cache: *fitq.SignCache,
    ) !fitq2_projection.Projection {
        const desc = try fitq.uploadMatrixPlan(fitq.Fitq2Source, allocator, device, arena, src, sign_cache, fitq.v2_codec_opts, self.name, &self.plan, null);
        const desc_sl = try arena.allocUpload(device, std.mem.asBytes(&desc), 64);
        return .{ .desc = desc, .desc_va = desc_sl.va };
    }
};

/// Resolves one packed or plain8 matrix record `<prefix>.weight` for a TP slice.
/// `want_rows` / `want_cols` (0 = skip) check the full record shape against the model config.
pub fn resolveMat(src: *const fitq.Fitq2Source, prefix_buf: []u8, prefix: []const u8, s: Slice, want_rows: u32, want_cols: u32) !MatPlan {
    const name = try std.fmt.bufPrint(prefix_buf, "{s}.weight", .{prefix});
    const meta = try src.lookupMeta(name);
    switch (meta.kind) {
        .@"packed", .plain8 => {},
        else => return error.UnexpectedFitq2Kind,
    }
    if (meta.rank != 2) return error.InvalidFitqShape;
    const n_full: u32 = @intCast(meta.shape[0]);
    const k_full: u32 = @intCast(meta.shape[1]);
    if ((want_rows != 0 and n_full != want_rows) or (want_cols != 0 and k_full != want_cols)) return error.InvalidFitq2DenseShape;
    const shard = try sliceToShard(s, n_full, k_full);
    const plan = try fitq.ResolvedMatrixPlan.resolve(meta, shard, fitq.v2_codec_opts);
    return .{ .name = meta.name, .plan = plan };
}

/// An exact tensor the dense path reads as-is (norms, compressor, router, mHC, ...).
pub const ExactRef = struct {
    name: []const u8,
    elems: usize,
};

fn exactRef(src: *const fitq.Fitq2Source, buf: []u8, name: []const u8, want_elems: usize) !ExactRef {
    const full = try std.fmt.bufPrint(buf, "{s}", .{name});
    const meta = try src.lookupMeta(full);
    if (meta.kind != .exact) return error.UnexpectedFitq2Kind;
    var elems: usize = 1;
    for (meta.shape[0..meta.rank]) |d| elems *= d;
    if (want_elems != 0 and elems != want_elems) return error.InvalidFitq2DenseShape;
    return .{ .name = meta.name, .elems = elems };
}

/// A matrix that is packed/plain8 in some layers and exact in others (indexer.wk, compressor).
pub const AnyMat = union(enum) {
    quant: MatPlan,
    exact: ExactRef,

    pub fn arenaBytes(self: *const AnyMat) usize {
        return switch (self.*) {
            .quant => |*m| m.arenaBytes(),
            .exact => |e| std.mem.alignForward(usize, e.elems * 2, 256) + 256,
        };
    }
};

fn resolveAny(src: *const fitq.Fitq2Source, buf: []u8, prefix: []const u8, s: Slice, want_rows: u32, want_cols: u32) !AnyMat {
    var nb: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix});
    const meta = try src.lookupMeta(name);
    if (meta.kind == .exact) {
        // Exact matrices are loaded whole (small: compressor, one indexer.wk); slices are applied on upload.
        return .{ .exact = try exactRef(src, buf, name, @as(usize, want_rows) * want_cols) };
    }
    return .{ .quant = try resolveMat(src, buf, prefix, s, want_rows, want_cols) };
}

pub const DenseLayerPlan = struct {
    layer: u32,
    wq_a: MatPlan,
    wq_b: MatPlan,
    wkv: MatPlan,
    wo_a: [MAX_O_GROUPS_LOCAL]MatPlan = undefined,
    n_wo_a: u32 = 0,
    wo_b: MatPlan,
    sh_w1: ?MatPlan = null,
    sh_w3: ?MatPlan = null,
    sh_w2: ?MatPlan = null,
    idx_wq_b: ?MatPlan = null,
    idx_wk: ?AnyMat = null,
    comp_wkv: ?AnyMat = null,
    comp_wgate: ?AnyMat = null,
    exact_bytes: usize = 0,

    /// Resolves every dense projection of layer `l` for one TP rank.
    pub fn resolve(src: *const fitq.Fitq2Source, mc: *const model_config.ModelConfig, tp: TpSlice, l: u32) !DenseLayerPlan {
        const hd = mc.head_dim;
        const hidden = mc.hidden_size;
        const o_rank = mc.o_lora_rank;
        const q_rank = mc.q_lora_rank;
        const n_heads = mc.num_attention_heads;
        if (mc.o_groups == 0 or n_heads % mc.o_groups != 0) return error.InvalidFitq2DenseShape;
        if (tp.o_groups_local > MAX_O_GROUPS_LOCAL) return error.InvalidFitq2DenseShape;

        var pb: [160]u8 = undefined;
        var nb: [160]u8 = undefined;
        var out: DenseLayerPlan = .{
            .layer = l,
            .wq_a = try resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "layers.{d}.attn.wq_a", .{l}), .{}, q_rank, hidden),
            .wq_b = try resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "layers.{d}.attn.wq_b", .{l}), .{ .row_start = tp.head_start * hd, .row_count = tp.n_heads_local * hd }, n_heads * hd, q_rank),
            .wkv = try resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "layers.{d}.attn.wkv", .{l}), .{}, hd, hidden),
            .wo_b = try resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "layers.{d}.attn.wo_b", .{l}), .{ .col_start = tp.o_group_start * o_rank, .col_count = tp.o_groups_local * o_rank }, hidden, mc.o_groups * o_rank),
        };
        // Grouped low-rank output: wo_a is [o_groups * o_rank, n_heads * hd / o_groups]; group g owns rows g*o_rank.
        const grp_in = (n_heads * hd) / mc.o_groups;
        for (0..tp.o_groups_local) |gl| {
            const g: u32 = tp.o_group_start + @as(u32, @intCast(gl));
            out.wo_a[gl] = try resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "layers.{d}.attn.wo_a", .{l}), .{ .row_start = g * o_rank, .row_count = o_rank }, mc.o_groups * o_rank, grp_in);
        }
        out.n_wo_a = tp.o_groups_local;

        if (tp.shared_active) {
            const sh_inter = mc.shared_expert_intermediate_size;
            const rs: Slice = .{ .row_start = tp.shared_inter_start, .row_count = tp.shared_inter_local };
            out.sh_w1 = try resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "layers.{d}.ffn.shared_experts.w1", .{l}), rs, sh_inter, hidden);
            out.sh_w3 = try resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "layers.{d}.ffn.shared_experts.w3", .{l}), rs, sh_inter, hidden);
            out.sh_w2 = try resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "layers.{d}.ffn.shared_experts.w2", .{l}), .{ .col_start = tp.shared_inter_start, .col_count = tp.shared_inter_local }, hidden, sh_inter);
        }

        // Indexer (index-source layers) and compressor (kv-source layers): present only on some layers.
        if (src.hasRecord(try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.wq_b.weight", .{l}))) {
            const ih = mc.indexer_n_heads;
            const id = mc.indexer_head_dim;
            out.idx_wq_b = try resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "layers.{d}.attn.indexer.wq_b", .{l}), .{}, ih * id, q_rank);
        }
        if (src.hasRecord(try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.wk.weight", .{l}))) {
            out.idx_wk = try resolveAny(src, &nb, try std.fmt.bufPrint(&pb, "layers.{d}.attn.indexer.wk", .{l}), .{}, mc.indexer_head_dim, mc.head_dim); // input is the compressed KV row (head_dim), not hidden
        }
        if (src.hasRecord(try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.wkv.weight", .{l}))) {
            out.comp_wkv = try resolveAny(src, &nb, try std.fmt.bufPrint(&pb, "layers.{d}.attn.compressor.wkv", .{l}), .{}, 0, hidden);
        }
        if (src.hasRecord(try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.wgate.weight", .{l}))) {
            out.comp_wgate = try resolveAny(src, &nb, try std.fmt.bufPrint(&pb, "layers.{d}.attn.compressor.wgate", .{l}), .{}, 0, hidden);
        }

        // Exact per-layer tensors the HI2 path also loads (counted for the VRAM estimate).
        const exact_names = [_][]const u8{
            "attn.attn_sink",  "attn.kv_norm.weight", "attn.q_norm.weight", "attn_norm.weight", "ffn_norm.weight",
            "ffn.gate.weight", "ffn.gate.bias",       "hc_attn_base",       "hc_attn_fn",       "hc_attn_scale",
            "hc_ffn_base",     "hc_ffn_fn",           "hc_ffn_scale",
        };
        for (exact_names) |suffix| {
            const nm = try std.fmt.bufPrint(&pb, "layers.{d}.{s}", .{ l, suffix });
            if (!src.hasRecord(nm)) continue;
            const e = try exactRef(src, &nb, nm, 0);
            out.exact_bytes += std.mem.alignForward(usize, e.elems * 4, 256);
        }
        return out;
    }

    pub fn arenaBytes(self: *const DenseLayerPlan) usize {
        var total: usize = self.wq_a.arenaBytes() + self.wq_b.arenaBytes() + self.wkv.arenaBytes() + self.wo_b.arenaBytes() + self.exact_bytes;
        for (self.wo_a[0..self.n_wo_a]) |*m| total += m.arenaBytes();
        inline for (.{ "sh_w1", "sh_w3", "sh_w2", "idx_wq_b" }) |f| {
            if (@field(self, f)) |*m| total += m.arenaBytes();
        }
        inline for (.{ "idx_wk", "comp_wkv", "comp_wgate" }) |f| {
            if (@field(self, f)) |*m| total += m.arenaBytes();
        }
        return total;
    }
};

/// Head (`head.weight`, plain8 `[vocab, hidden]`), sliced by vocabulary when the head is TP-sharded.
pub fn resolveHead(src: *const fitq.Fitq2Source, mc: *const model_config.ModelConfig, tp: TpSlice) !MatPlan {
    var nb: [160]u8 = undefined;
    const s: Slice = if (tp.head_sharded) .{ .row_start = tp.head_vocab_offset, .row_count = tp.head_vocab_local } else .{};
    return resolveMat(src, &nb, "head", s, mc.vocab_size, mc.hidden_size);
}

/// Streams row-independent (`rot_out <= 1`) `head.weight` rows into a Q4 shadow LM head
/// for draft-side greedy argmax (supports DS4.1 `H = 7168` via `max_hidden = 8192`).
pub fn buildHeadQ4Shadow(
    allocator: std.mem.Allocator,
    src: *const fitq.Fitq2Source,
    mc: *const model_config.ModelConfig,
    tp: TpSlice,
) !?mtp_core.Q4LmHeadHost {
    const row_start: usize = if (tp.head_sharded) tp.head_vocab_offset else 0;
    const v_loc: usize = if (tp.head_sharded) tp.head_vocab_local else mc.vocab_size;
    return mtp_core.buildQ4LmHeadFromSource(allocator, src, "head.weight", row_start, v_loc, mc.hidden_size, 8192);
}

/// Converts int8row rows (`u8 - 128` times a per-row F16 or F32 scale) to F16, the layout the
/// HI2 path keeps for `embed.weight`. `out` holds `rows * cols` values.
pub fn int8RowToF16(u8_bytes: []const u8, scale_bytes: []const u8, rows: usize, cols: usize, out: []f16) !void {
    if (u8_bytes.len != rows * cols or out.len != rows * cols) return error.InvalidFitqShape;
    const scale_is_f32 = if (scale_bytes.len == rows * 4) true else if (scale_bytes.len == rows * 2) false else return error.InvalidFitqShape;
    for (0..rows) |r| {
        const sc: f32 = if (scale_is_f32)
            @bitCast(std.mem.readInt(u32, scale_bytes[r * 4 ..][0..4], .little))
        else
            @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, scale_bytes[r * 2 ..][0..2], .little))));
        const row = u8_bytes[r * cols ..][0..cols];
        const dst = out[r * cols ..][0..cols];
        for (row, dst) |q, *d| d.* = @floatCast(@as(f32, @floatFromInt(@as(i32, q) - 128)) * sc);
    }
}

/// Decodes the int8row `embed.weight` record to a host F16 `[vocab, hidden]` table (about
/// 1.3 GB for DS4.1). Needs the opened container (`c_opt`) for payload access.
pub fn embedF16Alloc(allocator: std.mem.Allocator, src: *const fitq.Fitq2Source, mc: *const model_config.ModelConfig) ![]f16 {
    const c = src.c_opt orelse return error.MissingFitq2Container;
    const rec = try c.index().lookup("embed.weight", null);
    if (rec.kind != .int8row or rec.rank != 2) return error.UnexpectedFitq2Kind;
    if (rec.shape[0] != mc.vocab_size or rec.shape[1] != mc.hidden_size) return error.InvalidFitq2DenseShape;
    const out = try allocator.alloc(f16, rec.shape[0] * rec.shape[1]);
    errdefer allocator.free(out);
    try int8RowToF16(rec.parts.u8, rec.parts.scale, rec.shape[0], rec.shape[1], out);
    return out;
}

// ---------------------------------------------------------------------------
// Loader entry helpers used by weights.zig (`QuantMode.fitq2`).
// ---------------------------------------------------------------------------

/// True when `<prefix>.weight` is an exact (unquantized) record; those load through the
/// ordinary safetensors path because FITQ2 stores them as plain tensors under the same name.
pub fn isExactMatrix(src: *const fitq.Fitq2Source, prefix: []const u8) !bool {
    var nb: [192]u8 = undefined;
    const meta = try src.lookupMeta(try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}));
    return meta.kind == .exact;
}

/// Resolves and uploads one packed/plain8 matrix for a TP slice, reusing `signs`.
pub fn loadMatCached(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const fitq.Fitq2Source,
    prefix: []const u8,
    s: Slice,
    signs: *fitq.SignCache,
) !fitq2_projection.Projection {
    var nb: [192]u8 = undefined;
    const mp = try resolveMat(src, &nb, prefix, s, 0, 0);
    return mp.upload(allocator, device, arena, src, signs);
}

/// Resolves and uploads one packed/plain8 matrix for a TP slice.
pub fn loadMat(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const fitq.Fitq2Source,
    prefix: []const u8,
    s: Slice,
) !fitq2_projection.Projection {
    var signs = fitq.SignCache.init(allocator);
    defer signs.deinit();
    return loadMatCached(allocator, device, arena, src, prefix, s, &signs);
}

/// Arena bytes `loadMat` needs for the same matrix and slice.
pub fn matBytes(src: *const fitq.Fitq2Source, prefix: []const u8, s: Slice) !usize {
    var nb: [192]u8 = undefined;
    const mp = try resolveMat(src, &nb, prefix, s, 0, 0);
    return mp.arenaBytes();
}

/// Decodes rows `[row_lo, row_lo+rows)` of the plain8 `head.weight` to F16, the layout the
/// runner's logits path reads. Needs the opened container (`c_opt`).
pub fn headF16RowsAlloc(allocator: std.mem.Allocator, src: *const fitq.Fitq2Source, mc: *const model_config.ModelConfig, row_lo: u32, rows: u32) ![]f16 {
    const meta = try src.lookupMeta("head.weight");
    if (meta.rank != 2 or meta.shape[0] != mc.vocab_size or meta.shape[1] != mc.hidden_size) return error.InvalidFitq2DenseShape;
    if (@as(usize, row_lo) + rows > meta.shape[0]) return error.InvalidFitq2DenseShape;
    const full = try src.decodeToF32Alloc(allocator, "head.weight");
    defer allocator.free(full);
    const k = meta.shape[1];
    const out = try allocator.alloc(f16, @as(usize, rows) * k);
    for (full[@as(usize, row_lo) * k ..][0..out.len], out) |v, *o| o.* = @floatCast(v);
    return out;
}

pub const PreflightSummary = struct {
    layers: u32 = 0,
    ranks: u32 = 0,
    dense_bytes_per_rank: [8]u64 = @splat(0),
    head_bytes_per_rank: [8]u64 = @splat(0),
    n_packed: u32 = 0,
    n_plain8: u32 = 0,
    n_exact_mats: u32 = 0,
};

fn countKind(sum: *PreflightSummary, m: *const MatPlan) void {
    if (m.plan.code_id == m.plan.plain8_code_id) sum.n_plain8 += 1 else sum.n_packed += 1;
}

/// CPU-only: resolves every dense plan of every layer for every TP rank against a real
/// checkpoint's headers (no payload reads). `planner` maps (world, rank) to a `TpSlice`.
pub fn preflight(
    src: *const fitq.Fitq2Source,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    planner: anytype,
) !PreflightSummary {
    var sum: PreflightSummary = .{ .layers = mc.num_hidden_layers, .ranks = tp_world };
    if (tp_world == 0 or tp_world > 8) return error.InvalidTpWorld;
    for (0..tp_world) |r| {
        const tp: TpSlice = try planner.slice(mc, tp_world, @intCast(r));
        for (0..mc.num_hidden_layers) |l| {
            const p = try DenseLayerPlan.resolve(src, mc, tp, @intCast(l));
            sum.dense_bytes_per_rank[r] += p.arenaBytes();
            if (r == 0) {
                for ([_]*const MatPlan{ &p.wq_a, &p.wq_b, &p.wkv, &p.wo_b }) |m| countKind(&sum, m);
                for (p.wo_a[0..p.n_wo_a]) |*m| countKind(&sum, m);
                inline for (.{ "sh_w1", "sh_w3", "sh_w2", "idx_wq_b" }) |f| {
                    if (@field(p, f)) |*m| countKind(&sum, m);
                }
                inline for (.{ "idx_wk", "comp_wkv", "comp_wgate" }) |f| {
                    if (@field(p, f)) |*m| switch (m.*) {
                        .quant => |*q| countKind(&sum, q),
                        .exact => sum.n_exact_mats += 1,
                    };
                }
            }
        }
        const head = try resolveHead(src, mc, tp);
        sum.head_bytes_per_rank[r] = head.arenaBytes();
    }
    return sum;
}

test "fitq2 dense slice maps to row or K shards" {
    const t = std.testing;
    try t.expect((try sliceToShard(.{}, 64, 64)) == .full);
    try t.expect((try sliceToShard(.{ .row_start = 0, .row_count = 64 }, 64, 64)) == .full);
    const rs = try sliceToShard(.{ .row_start = 16, .row_count = 32 }, 64, 64);
    try t.expectEqual(@as(u32, 16), rs.row_shard.row_lo);
    const ks = try sliceToShard(.{ .col_start = 128, .col_count = 128 }, 64, 256);
    try t.expectEqual(@as(u32, 128), ks.k_shard.k_lo);
    try t.expectError(error.UnsupportedFitq2Slice, sliceToShard(.{ .row_start = 0, .row_count = 16, .col_start = 0, .col_count = 16 }, 64, 64));
}

test "fitq2 int8row embed decode matches the f32 reference" {
    const t = std.testing;
    const q = [_]u8{ 128, 129, 127, 255, 0, 130 };
    var sc: [4]u8 = undefined;
    std.mem.writeInt(u16, sc[0..2], @bitCast(@as(f16, 0.5)), .little);
    std.mem.writeInt(u16, sc[2..4], @bitCast(@as(f16, 0.25)), .little);
    var out: [6]f16 = undefined;
    try int8RowToF16(&q, &sc, 2, 3, &out);
    const want = [_]f32{ 0, 0.5, -0.5, 31.75, -32, 0.5 };
    for (out, want) |o, w| try t.expectEqual(w, @as(f32, @floatCast(o)));
    const ref = try fitq.decodeInt8RowToF32Alloc(t.allocator, &q, &sc, 2, 3);
    defer t.allocator.free(ref);
    for (out, ref) |o, r| try t.expectEqual(r, @as(f32, @floatCast(o)));
}
