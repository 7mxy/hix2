//! Zero-repack safetensors descriptor & validator for `tencent/Hy4.1-flash-INT4`.
//!
//! Strictly keeps the 4 Engram embedding shards (`~126.72 GB` total BF16) as
//! header-only NVMe disk descriptors (`openHeaderOnly` + fd) — NEVER mmaps them
//! into GPU VRAM or full host RAM. All quantized weights (`I32` `pack-quantized`
//! INT4 g128 and `F8_E4M3` 128x128 block-scaled FP8) are indexed in-place.

const std = @import("std");
const st = @import("../../loader/safetensors.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const hy_cfg = @import("config.zig");

pub const TensorRef = struct {
    shard_idx: usize,
    offset_in_file: u64,
    byte_len: u64,
    dtype: st.DType,
    shape: [4]u64 = @splat(0),
    ndim: u8 = 0,
};

pub const EngramDiskShard = struct {
    slot: u32,
    backbone_layer_idx: u32,
    layer_id_1based: u32,
    shard_path: []u8,
    /// Absolute byte offset of row 0 in `shard_path`.
    data_offset: u64,
    total_rows: u64,
    head_dim: u32,
    row_bytes: u64,
    dtype: st.DType,

    pub fn deinit(self: *EngramDiskShard, allocator: std.mem.Allocator) void {
        allocator.free(self.shard_path);
    }

    pub fn byteOffsetForRow(self: *const EngramDiskShard, row: u64) !u64 {
        if (row >= self.total_rows) return error.EngramRowOutOfRange;
        return self.data_offset + row * self.row_bytes;
    }
};

pub const Hy41Manifest = struct {
    allocator: std.mem.Allocator,
    config: hy_cfg.Hy41Config,
    dir: st_dir.SafetensorsDir,
    engram_shards: [hy_cfg.MAX_ENGRAM_LAYERS]?EngramDiskShard = @splat(null),
    num_engram_shards: u32 = 0,
    has_dfly21: bool = false,
    has_lookup_table: bool = false,
    lookup_table_len: u32 = 0,

    pub fn open(allocator: std.mem.Allocator, model_dir: []const u8) !Hy41Manifest {
        const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
        defer allocator.free(cfg_path);

        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(
            std.Io.Threaded.global_single_threaded.io(),
            cfg_path,
            allocator,
            .limited(4 * 1024 * 1024),
        );
        defer allocator.free(cfg_bytes);

        const cfg = try hy_cfg.parseConfigJson(allocator, cfg_bytes);
        var dir = try st_dir.SafetensorsDir.open(allocator, model_dir);
        errdefer dir.deinit();

        var self = Hy41Manifest{
            .allocator = allocator,
            .config = cfg,
            .dir = dir,
        };
        errdefer self.deinitEngramShards();

        try self.scanAndValidate();
        return self;
    }

    fn deinitEngramShards(self: *Hy41Manifest) void {
        for (&self.engram_shards) |*slot| {
            if (slot.*) |*s| {
                s.deinit(self.allocator);
                slot.* = null;
            }
        }
        self.num_engram_shards = 0;
    }

    pub fn deinit(self: *Hy41Manifest) void {
        self.deinitEngramShards();
        self.dir.deinit();
    }

    fn inspectHeaderRef(self: *const Hy41Manifest, name: []const u8) !?struct { ref: TensorRef, path: []u8 } {
        var loc = (try self.dir.getTensorLocation(self.allocator, name)) orelse return null;
        errdefer loc.deinit(self.allocator);
        var ref = TensorRef{
            // TensorLocation tracks `shard_path` directly rather than a shard index.
            .shard_idx = 0,
            .offset_in_file = loc.file_offset,
            .byte_len = loc.byte_len,
            .dtype = loc.dtype,
            .ndim = @intCast(@min(loc.ndim, 4)),
        };
        for (0..ref.ndim) |i| ref.shape[i] = loc.shape[i];
        return .{ .ref = ref, .path = loc.shard_path };
    }

    fn scanAndValidate(self: *Hy41Manifest) !void {
        // Validate backbone anchors (header-only: zero full mmap of large shards).
        const embed_info = (try self.inspectHeaderRef("model.embed_tokens.weight")) orelse return error.MissingEmbedTokens;
        defer self.allocator.free(embed_info.path);
        if (embed_info.ref.ndim != 2 or embed_info.ref.shape[0] != self.config.vocab_size or embed_info.ref.shape[1] != self.config.hidden_size) {
            return error.InvalidEmbedShape;
        }

        // Validate representative INT4 MoE layer (layer 1) without reading payload.
        if (self.config.num_hidden_layers > 1 and self.config.layer_mlp[1] == .latent_moe) {
            const gu = (try self.inspectHeaderRef("model.layers.1.mlp.experts.gate_up_proj_packed")) orelse return error.MissingMoeExperts;
            defer self.allocator.free(gu.path);
            const expected_k_packed = self.config.routed_expert_hidden_size / 8;
            if (gu.ref.dtype != .i32 or gu.ref.ndim != 3 or
                gu.ref.shape[0] != self.config.n_routed_experts or
                gu.ref.shape[1] != 2 * self.config.moe_intermediate_size or
                gu.ref.shape[2] != expected_k_packed)
            {
                return error.InvalidMoePackedShape;
            }
            const gusc = (try self.inspectHeaderRef("model.layers.1.mlp.experts.gate_up_proj_scale")) orelse return error.MissingMoeScales;
            defer self.allocator.free(gusc.path);
            if (gusc.ref.dtype != .bf16 or gusc.ref.ndim != 3 or
                gusc.ref.shape[2] != self.config.routed_expert_hidden_size / self.config.moe_int4_group_size)
            {
                return error.InvalidMoeScaleShape;
            }
        }

        // Register Engram tables as strictly disk-only descriptors (openHeaderOnly).
        var name_buf: [160]u8 = undefined;
        for (0..self.config.num_engram_layers) |slot_idx| {
            const spec = self.config.engram_layers[slot_idx];
            const emb_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.engram_layer.multi_head_embedding.embedding.weight", .{spec.backbone_layer_idx});
            const info = (try self.inspectHeaderRef(emb_name)) orelse return error.MissingEngramTable;
            var path_owned = true;
            errdefer if (path_owned) self.allocator.free(info.path);
            const expected_dim = self.config.engramHeadDim();
            if (info.ref.ndim != 2 or info.ref.shape[1] != expected_dim) return error.InvalidEngramShape;
            if (spec.total_rows != 0 and info.ref.shape[0] != spec.total_rows) return error.InvalidEngramRowCount;
            try validateEngramDtype(info.ref.dtype);
            self.engram_shards[slot_idx] = .{
                .slot = @intCast(slot_idx),
                .backbone_layer_idx = spec.backbone_layer_idx,
                .layer_id_1based = spec.layer_id_1based,
                .shard_path = info.path,
                .data_offset = info.ref.offset_in_file,
                .total_rows = info.ref.shape[0],
                .head_dim = @intCast(info.ref.shape[1]),
                .row_bytes = info.ref.shape[1] * info.ref.dtype.byteSize(),
                .dtype = info.ref.dtype,
            };
            path_owned = false;
            self.num_engram_shards += 1;

            if (!self.has_lookup_table) {
                const lt_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.engram_layer.lookup_table", .{spec.backbone_layer_idx});
                if (try self.inspectHeaderRef(lt_name)) |lt| {
                    defer self.allocator.free(lt.path);
                    if (lt.ref.dtype != .i32 or lt.ref.ndim != 1 or lt.ref.shape[0] > self.config.vocab_size) {
                        return error.InvalidLookupTable;
                    }
                    self.has_lookup_table = true;
                    self.lookup_table_len = @intCast(lt.ref.shape[0]);
                }
            }
        }

        // Check DFly2.1 presence (header-only): validate both weight and matching BF16 block scale.
        if (try self.inspectHeaderRef("model.dfly_layers.lm_head.weight")) |df| {
            defer self.allocator.free(df.path);
            if (df.ref.dtype != .f8_e4m3 or df.ref.ndim != 2 or
                df.ref.shape[0] != self.config.vocab_size or df.ref.shape[1] != self.config.hidden_size)
            {
                return error.InvalidDflyLmHead;
            }
            const df_sc = (try self.inspectHeaderRef("model.dfly_layers.lm_head.weight_scale")) orelse return error.MissingDflyLmHeadScale;
            defer self.allocator.free(df_sc.path);
            try validateFp8B128Pair(df.ref, df_sc.ref, self.config.fp8_block_m, self.config.fp8_block_k);
            self.has_dfly21 = true;
        }
    }

    pub fn totalEngramDiskBytes(self: *const Hy41Manifest) u64 {
        var total: u64 = 0;
        for (0..self.num_engram_shards) |i| {
            if (self.engram_shards[i]) |s| total += s.total_rows * s.row_bytes;
        }
        return total;
    }
};

/// Compute exact packed byte size for `compressed-tensors` INT4 `pack-quantized` matrix.
pub fn int4PackedBytes(rows: u64, cols: u64) u64 {
    return rows * ((cols + 7) / 8) * @sizeOf(i32);
}

/// Compute exact BF16 scale byte size for group-128 INT4 matrix.
pub fn int4ScaleBytes(rows: u64, cols: u64, group_size: u64) u64 {
    return rows * ((cols + group_size - 1) / group_size) * @sizeOf(u16);
}

/// Compute exact BF16 block-scale shape/bytes for FP8 `E4M3FN` `block_m x block_k`.
pub fn fp8BlockScaleBytes(rows: u64, cols: u64, block_m: u64, block_k: u64) u64 {
    return ((rows + block_m - 1) / block_m) * ((cols + block_k - 1) / block_k) * @sizeOf(u16);
}

/// Validate Engram embedding table dtype (official Hy4.1-flash-INT4 tables are strictly BF16).
pub fn validateEngramDtype(dtype: st.DType) !void {
    if (dtype != .bf16) return error.InvalidEngramDtype;
}

/// Validate FP8 E4M3FN tensor + BF16 block-128x128 scale metadata pair.
pub fn validateFp8B128Pair(w: TensorRef, sc: TensorRef, block_m: u64, block_k: u64) !void {
    if (w.dtype != .f8_e4m3 or w.ndim != 2) return error.InvalidFp8Weight;
    if (sc.dtype != .bf16 or sc.ndim != 2) return error.InvalidFp8Scale;
    const exp_m = (w.shape[0] + block_m - 1) / block_m;
    const exp_k = (w.shape[1] + block_k - 1) / block_k;
    if (sc.shape[0] != exp_m or sc.shape[1] != exp_k) return error.Fp8ScaleShapeMismatch;
}
