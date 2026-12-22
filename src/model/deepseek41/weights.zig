//! DeepSeek-V4.1-Flash (`HI2 v6.2` safetensors directory, read-only) GPU weight loader.
//!
//! Allocates one `VramArena` per transformer layer (~4.6 GiB each on M5U, well below
//! Metal's `maxBufferLength`) plus one globals arena (`embed`, `head`, `norm`, descriptors)
//! so the entire 184 GiB checkpoint stays resident in unified `MTLResourceStorageModeShared`
//! memory with zero disk writes into the source checkpoint directory.

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const st_dir_mod = @import("../../loader/safetensors_dir.zig");
const st = @import("../../loader/safetensors.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const model_config = @import("../../loader/model_config.zig");
const spec = @import("../../spec/spec.zig");
const tokenizer_mod = @import("../../loader/tokenizer.zig");
const ds41_cfg = @import("config.zig");
const engram_mod = @import("engram.zig");
const mtp_mod = @import("mtp.zig");

const SafetensorsDir = st_dir_mod.SafetensorsDir;
const VramArena = arena_mod.VramArena;

pub const EngramLayerWeights = struct {
    slot: usize,
    embed_head_dim: u32,
    wkv: mtp_mod.Mxfp8MatrixGpu,
    qk_weight_va: u64, // float[hc_count, hidden] = f32(q_weight) * f32(k_weight)
};

pub const LoadOptions = struct {
    allow_no_engram: bool = false,
    tokenizer_path: ?[]const u8 = null,
    speculator_mode: spec.SpeculatorMode = .auto,
};

pub const Hi2MatrixGpu = struct {
    desc: abi.Hix2Hi2V6Desc,
    desc_va: u64,
    blob_bytes: usize,
};

pub const MhcGpu = struct {
    fn_va: u64,   // float[24, 4*H]
    base_va: u64, // float[24]
    scale_va: u64,// float[3]
};

pub const CompressorGpu = struct {
    wkv: Hi2MatrixGpu,
    wgate: ?Hi2MatrixGpu = null,
    norm_va: u64,
    norm_is_bf16: bool,
};

pub const IndexerGpu = struct {
    wq_b: Hi2MatrixGpu,
    weights_proj: Hi2MatrixGpu,
    wk: ?Hi2MatrixGpu = null,
    k_norm_va: u64 = 0,
    k_norm_is_bf16: bool = true,
};

pub const LayerWeights = struct {
    arena: VramArena,
    hc_attn: MhcGpu,
    hc_ffn: MhcGpu,
    attn_norm_va: u64,
    attn_norm_is_bf16: bool,
    wq_a: Hi2MatrixGpu,
    q_norm_va: u64,
    q_norm_is_bf16: bool,
    wq_b: Hi2MatrixGpu,
    wkv: Hi2MatrixGpu,
    kv_norm_va: u64,
    kv_norm_is_bf16: bool,
    wo_a_groups: []Hi2MatrixGpu, // o_groups slices of [o_lora_rank, group_in]
    wo_a_descs_va: u64, // Hix2Hi2V6Desc[o_groups]
    wo_b: Hi2MatrixGpu,
    attn_sink_va: u64, // float[num_attention_heads]
    compressor: ?CompressorGpu = null,
    indexer: ?IndexerGpu = null,

    ffn_norm_va: u64,
    ffn_norm_is_bf16: bool,
    gate_w_va: u64,
    gate_w_is_bf16: bool,
    gate_bias_va: u64,
    shared_w1: Hi2MatrixGpu,
    shared_w3: Hi2MatrixGpu,
    shared_w13_descs_va: u64, // Hix2Hi2V6Desc[2] (w1, w3)
    shared_w2: Hi2MatrixGpu,
    w1_descs_va: u64, // Hix2Hi2V6Desc[n_routed_experts]
    w3_descs_va: u64,
    w2_descs_va: u64,
    moe_has_blk_scales: bool = false,
    compress_ratio: u32,
    kv_source_slot: ?usize,
    index_source_slot: ?usize,
    is_kv_source: bool,
    is_index_source: bool,
    engram: ?EngramLayerWeights = null,
};

pub const DeepSeek41Weights = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    mc: model_config.ModelConfig,
    globals_arena: VramArena,
    embed_va: u64,
    embed_is_bf16: bool,
    head_va: u64,
    head_is_bf16: bool,
    norm_va: u64,
    norm_is_bf16: bool,
    layers: []LayerWeights,
    engram: ?engram_mod.EngramRuntimeData = null,
    mtp: ?mtp_mod.MtpWeights = null,
    total_vram_bytes: u64,

    pub fn deinit(self: *DeepSeek41Weights) void {
        if (self.mtp) |*m| m.deinit();
        if (self.engram) |*e| e.deinit();
        for (self.layers) |*lay| {
            self.allocator.free(lay.wo_a_groups);
            lay.arena.deinit(self.device);
        }
        self.allocator.free(self.layers);
        self.globals_arena.deinit(self.device);
    }
};

fn uploadDenseConvertedF32(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    res: SafetensorsDir.LookupResult,
) !u64 {
    const n = res.meta.numel();
    switch (res.meta.dtype) {
        .f32 => {
            const s = try arena.allocUpload(device, res.bytes, 256);
            return s.va;
        },
        .f16 => {
            const tmp = try allocator.alloc(f32, n);
            defer allocator.free(tmp);
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, res.bytes[i * 2 ..][0..2], .little);
                tmp[i] = @floatCast(@as(f16, @bitCast(bits)));
            }
            const s = try arena.allocUpload(device, std.mem.sliceAsBytes(tmp), 256);
            return s.va;
        },
        .bf16 => {
            const tmp = try allocator.alloc(f32, n);
            defer allocator.free(tmp);
            for (0..n) |i| {
                const bits: u32 = @as(u32, std.mem.readInt(u16, res.bytes[i * 2 ..][0..2], .little)) << 16;
                tmp[i] = @bitCast(bits);
            }
            const s = try arena.allocUpload(device, std.mem.sliceAsBytes(tmp), 256);
            return s.va;
        },
        else => return error.UnsupportedDType,
    }
}

fn convertF32BytesToF16BytesAlloc(allocator: std.mem.Allocator, bytes: []const u8) ![]u8 {
    if ((bytes.len % 4) != 0) return error.LengthMismatch;
    const n = bytes.len / 4;
    const out = try allocator.alloc(u8, n * 2);
    for (0..n) |i| {
        const bits = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
        const f: f32 = @bitCast(bits);
        const h: f16 = @floatCast(f);
        std.mem.writeInt(u16, out[i * 2 ..][0..2], @bitCast(h), .little);
    }
    return out;
}

const UploadedTensor = struct { va: u64, is_bf16: bool };

fn uploadNormF16OrBf16(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    res: SafetensorsDir.LookupResult,
) !UploadedTensor {
    if (res.meta.dtype == .f32) {
        const f16_bytes = try convertF32BytesToF16BytesAlloc(allocator, res.bytes);
        defer allocator.free(f16_bytes);
        const s = try arena.allocUpload(device, f16_bytes, 256);
        return .{ .va = s.va, .is_bf16 = false };
    }
    return uploadRawF16OrBf16(device, arena, res);
}

fn uploadRawF16OrBf16(
    device: hal.DeviceHAL,
    arena: *VramArena,
    res: SafetensorsDir.LookupResult,
) !UploadedTensor {
    if (res.meta.dtype != .bf16 and res.meta.dtype != .f16) return error.UnsupportedDType;
    const s = try arena.allocUpload(device, res.bytes, 256);
    return .{ .va = s.va, .is_bf16 = (res.meta.dtype == .bf16) };
}

fn uploadHi2MatrixFromBlob(
    device: hal.DeviceHAL,
    arena: *VramArena,
    blob: []const u8,
    with_gpu_desc: bool,
) !Hi2MatrixGpu {
    const b_slice = try arena.allocUpload(device, blob, 256);
    var desc_arr: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(blob, b_slice.va, &desc_arr);
    const d_va: u64 = if (with_gpu_desc) blk: {
        const ds = try arena.allocUpload(device, std.mem.asBytes(&desc_arr[0]), 128);
        break :blk ds.va;
    } else 0;
    return .{ .desc = desc_arr[0], .desc_va = d_va, .blob_bytes = blob.len };
}

fn loadHi2MatrixFromDir(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    dir: *SafetensorsDir,
    prefix: []const u8,
    mc: *const model_config.ModelConfig,
    with_gpu_desc: bool,
) !Hi2MatrixGpu {
    const blob = try hi2_blob.packSingleHi2V6BlobFromDir(
        allocator,
        dir,
        prefix,
        mc.hi2_rot_in,
        mc.hi2_rot_out,
        mc.hi2_outer_svh,
        mc.hi2_col_seed,
        mc.hi2_row_seed,
        mc.hi2_blk_k,
    );
    defer allocator.free(blob);
    return uploadHi2MatrixFromBlob(device, arena, blob, with_gpu_desc);
}

fn preadLocationF32Alloc(allocator: std.mem.Allocator, loc: *const SafetensorsDir.TensorLocation) ![]f32 {
    const raw = try engram_mod.preadFileRangeAlloc(allocator, loc.shard_path, loc.file_offset, loc.byte_len);
    defer allocator.free(raw);
    var n: usize = 1;
    for (loc.shapeSlice()) |d| n *= d;
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    switch (loc.dtype) {
        .f32 => {
            if (raw.len != n * 4) return error.LengthMismatch;
            @memcpy(std.mem.sliceAsBytes(out), raw);
        },
        .f16 => {
            if (raw.len != n * 2) return error.LengthMismatch;
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                out[i] = @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .bf16 => {
            if (raw.len != n * 2) return error.LengthMismatch;
            for (0..n) |i| {
                const bits: u32 = @as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16;
                out[i] = @bitCast(bits);
            }
        },
        else => return error.UnsupportedDType,
    }
    return out;
}

fn loadEngramMxfp8ViaPread(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    dir: *const SafetensorsDir,
    prefix: []const u8,
) !mtp_mod.Mxfp8MatrixGpu {
    var nb: [256]u8 = undefined;
    const w_name = try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix});
    var w_loc = (try dir.getTensorLocation(allocator, w_name)) orelse return error.MissingEngramWeights;
    defer w_loc.deinit(allocator);
    const s_name = try std.fmt.bufPrint(&nb, "{s}.scale", .{prefix});
    var s_loc = (try dir.getTensorLocation(allocator, s_name)) orelse return error.MissingEngramWeights;
    defer s_loc.deinit(allocator);

    if (w_loc.dtype != .f8_e4m3 or s_loc.dtype != .f8_e8m0) return error.UnsupportedDType;
    if (w_loc.ndim != 2) return error.InvalidShape;
    const n_rows: u32 = @intCast(w_loc.shape[0]);
    const k_cols: u32 = @intCast(w_loc.shape[1]);

    const w_raw = try engram_mod.preadFileRangeAlloc(allocator, w_loc.shard_path, w_loc.file_offset, w_loc.byte_len);
    defer allocator.free(w_raw);
    const s_raw = try engram_mod.preadFileRangeAlloc(allocator, s_loc.shard_path, s_loc.file_offset, s_loc.byte_len);
    defer allocator.free(s_raw);

    const q_slice = try arena.allocUpload(device, w_raw, 256);
    const sc_slice = try arena.allocUpload(device, s_raw, 256);
    const scale_2d32 = (s_loc.ndim >= 2 and s_loc.shape[0] * 32 == n_rows);
    return .{
        .q_va = q_slice.va,
        .sc_va = sc_slice.va,
        .n_rows = n_rows,
        .k_cols = k_cols,
        .group_size = 32,
        .scale_2d32 = scale_2d32,
    };
}

fn measureLayerBytes(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    mc: *const model_config.ModelConfig,
    layer: u32,
    with_engram: bool,
) !usize {
    var nb: [256]u8 = undefined;
    var total: usize = 2 * 1024 * 1024; // descriptors + alignment slack
    const prefixes = [_][]const u8{
        "attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b",
        "ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2",
    };
    for (prefixes) |sfx| {
        const p = try std.fmt.bufPrint(&nb, "layers.{d}.{s}", .{ layer, sfx });
        total += @intCast(try hi2_blob.measureSingleHi2V6BlobBytes(dir, p, mc.hi2_rot_in, mc.hi2_blk_k));
    }
    total += 2 * 1024 * 1024; // wo_a group header/desc slack
    for (0..mc.n_routed_experts) |e| {
        inline for (.{ "w1", "w3", "w2" }) |part| {
            const p = try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.{s}", .{ layer, e, part });
            total += @intCast(try hi2_blob.measureSingleHi2V6BlobBytes(dir, p, mc.hi2_rot_in, mc.hi2_blk_k));
            total += 512;
        }
    }
    const ratio = ds41_cfg.compressRatioAt(mc, layer);
    if (ratio > 0 and ds41_cfg.isKvSourceLayer(mc, layer)) {
        const p_wkv = try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.wkv", .{layer});
        total += @intCast(try hi2_blob.measureSingleHi2V6BlobBytes(dir, p_wkv, mc.hi2_rot_in, mc.hi2_blk_k));
        if (ratio > 1) {
            const p_wg = try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.wgate", .{layer});
            total += @intCast(try hi2_blob.measureSingleHi2V6BlobBytes(dir, p_wg, mc.hi2_rot_in, mc.hi2_blk_k));
        }
        const p_wk = try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.wk", .{layer});
        total += @intCast(try hi2_blob.measureSingleHi2V6BlobBytes(dir, p_wk, mc.hi2_rot_in, mc.hi2_blk_k));
    }
    if (ratio > 0 and ds41_cfg.isIndexSourceLayer(mc, layer)) {
        const p_qb = try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.wq_b", .{layer});
        total += @intCast(try hi2_blob.measureSingleHi2V6BlobBytes(dir, p_qb, mc.hi2_rot_in, mc.hi2_blk_k));
        const p_wp = try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.weights_proj", .{layer});
        total += @intCast(try hi2_blob.measureSingleHi2V6BlobBytes(dir, p_wp, mc.hi2_rot_in, mc.hi2_blk_k));
    }
    // Add dense/norm/mHC/router tensors bytes directly from safetensors metadata
    const dense_names = [_][]const u8{
        "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
        "hc_ffn_fn",  "hc_ffn_base",  "hc_ffn_scale",
        "attn_norm.weight", "attn.q_norm.weight", "attn.kv_norm.weight", "attn.attn_sink",
        "ffn_norm.weight", "ffn.gate.weight", "ffn.gate.bias",
        "attn.compressor.norm.weight", "attn.indexer.k_norm.weight",
    };
    for (dense_names) |dn| {
        const k = try std.fmt.bufPrint(&nb, "layers.{d}.{s}", .{ layer, dn });
        if (try dir.getTensor(k)) |tr| {
            total += tr.meta.numel() * 4 + 512;
        }
    }
    if (with_engram) {
        if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.wkv.weight", .{layer}))) |*loc_in| {
            var loc = loc_in.*;
            defer loc.deinit(allocator);
            total += loc.byte_len + 1024;
        }
        if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.wkv.scale", .{layer}))) |*loc_in| {
            var loc = loc_in.*;
            defer loc.deinit(allocator);
            total += loc.byte_len + 1024;
        }
        if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.q_weight", .{layer}))) |*loc_in| {
            var loc = loc_in.*;
            defer loc.deinit(allocator);
            total += loc.byte_len * 2 + 1024;
        }
    }
    return total;
}

fn reqTensor(dir: *SafetensorsDir, name: []const u8) !SafetensorsDir.LookupResult {
    return (try dir.getTensor(name)) orelse return error.MissingTensor;
}

pub fn isUnsupportedPackPath(model_path: []const u8) bool {
    return std.mem.endsWith(u8, model_path, ".hix2pack") or
        std.mem.endsWith(u8, model_path, ".fitq") or
        std.mem.endsWith(u8, model_path, ".gguf");
}

pub fn loadFromDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    mem_kind: hal.MemKind,
    model_dir: []const u8,
    mc: model_config.ModelConfig,
    out_log: anytype,
) !DeepSeek41Weights {
    return loadFromDirWithOptions(allocator, io, device, mem_kind, model_dir, mc, .{}, out_log);
}

pub fn loadFromDirWithOptions(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    mem_kind: hal.MemKind,
    model_dir: []const u8,
    mc: model_config.ModelConfig,
    opts: LoadOptions,
    out_log: anytype,
) !DeepSeek41Weights {
    _ = io;
    if (isUnsupportedPackPath(model_dir)) return error.UnsupportedPackFormat;
    if (!mc.quant_format.isHi2V6()) return error.UnsupportedQuantMethod;
    var dir = try SafetensorsDir.open(allocator, model_dir);
    defer dir.deinit();

    var nb: [256]u8 = undefined;
    var engram_rt_opt: ?engram_mod.EngramRuntimeData = null;
    errdefer if (engram_rt_opt) |*er| er.deinit();
    const has_engram_cfg = !opts.allow_no_engram and (mc.engram_layer_mask != 0 or mc.engram_layer_ids_len > 0);
    if (has_engram_cfg) {
        const default_tok = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{model_dir});
        defer allocator.free(default_tok);
        const tok_path = opts.tokenizer_path orelse default_tok;
        var tok = try tokenizer_mod.BpeTokenizer.loadFromFile(allocator, tok_path);
        defer tok.deinit();
        var tmap = try engram_mod.buildCompressedTokenMap(allocator, &tok);
        errdefer tmap.deinit(allocator);
        const layout = try engram_mod.EngramLayout.fromConfig(&mc, &tmap);
        var nvme = engram_mod.EngramNvmeStore.init(allocator);
        errdefer nvme.deinit();

        for (0..layout.n_layers) |ei| {
            const lid = layout.layers[ei].layer_id;
            var w_loc = (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.embed.weight", .{lid}))) orelse
                return error.MissingEngramWeights;
            defer w_loc.deinit(allocator);
            var s_loc = (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.embed.scale", .{lid}))) orelse
                return error.MissingEngramWeights;
            defer s_loc.deinit(allocator);
            if (w_loc.dtype != .f8_e4m3 or s_loc.dtype != .f8_e8m0) return error.UnsupportedDType;
            if (w_loc.ndim != 2 or s_loc.ndim != 2) return error.InvalidShape;
            if (w_loc.shape[0] != layout.layers[ei].num_embeddings) return error.InvalidEngramTableRows;
            try nvme.registerLayerTable(
                ei,
                w_loc.shard_path,
                w_loc.file_offset,
                s_loc.shard_path,
                s_loc.file_offset,
                @intCast(w_loc.shape[0]),
                @intCast(w_loc.shape[1]),
                @intCast(s_loc.shape[1]),
            );
        }
        try out_log.print("[dsv41-engram] attached {d} NVMe MXFP8 tables (compressed_vocab={d})\n", .{
            layout.n_layers,
            tmap.compressed_vocab_size,
        });
        try out_log.flush();
        engram_rt_opt = .{
            .tmap = tmap,
            .layout = layout,
            .nvme = nvme,
        };
    }

    const emb_res = try reqTensor(&dir, "embed.weight");
    const head_res = try reqTensor(&dir, "head.weight");
    const norm_res = try reqTensor(&dir, "norm.weight");

    const glob_size = emb_res.bytes.len + head_res.bytes.len + norm_res.bytes.len + 64 * 1024;
    var globals_arena = try VramArena.init(device, 0, glob_size, mem_kind);
    errdefer globals_arena.deinit(device);

    const emb = try uploadRawF16OrBf16(device, &globals_arena, emb_res);
    const head = try uploadRawF16OrBf16(device, &globals_arena, head_res);
    const norm = try uploadNormF16OrBf16(allocator, device, &globals_arena, norm_res);
    dir.releaseShards();
    try out_log.print("[dsv41-weights] globals resident={d:.2} GiB\n", .{
        @as(f64, @floatFromInt(globals_arena.usedBytes())) / (1024.0 * 1024.0 * 1024.0),
    });
    try out_log.flush();

    const layers = try allocator.alloc(LayerWeights, mc.num_hidden_layers);
    errdefer allocator.free(layers);
    var initialized_layers: usize = 0;
    errdefer {
        for (layers[0..initialized_layers]) |*lay| {
            allocator.free(lay.wo_a_groups);
            lay.arena.deinit(device);
        }
    }

    var total_vram: u64 = globals_arena.usedBytes();
    const o_groups: usize = ds41_cfg.oGroups(&mc);
    const o_rank: u32 = mc.o_lora_rank;
    const ne: usize = mc.n_routed_experts;

    for (0..mc.num_hidden_layers) |li| {
        const l: u32 = @intCast(li);
        const engram_slot: ?usize = if (engram_rt_opt) |*er| er.layout.slotForLayer(l) else null;
        const l_bytes = try measureLayerBytes(allocator, &dir, &mc, l, engram_slot != null);
        var l_arena = try VramArena.init(device, 0, l_bytes, mem_kind);
        errdefer l_arena.deinit(device);

        const hc_attn = MhcGpu{
            .fn_va = try uploadDenseConvertedF32(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.hc_attn_fn", .{l}))),
            .base_va = try uploadDenseConvertedF32(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.hc_attn_base", .{l}))),
            .scale_va = try uploadDenseConvertedF32(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.hc_attn_scale", .{l}))),
        };
        const hc_ffn = MhcGpu{
            .fn_va = try uploadDenseConvertedF32(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.hc_ffn_fn", .{l}))),
            .base_va = try uploadDenseConvertedF32(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.hc_ffn_base", .{l}))),
            .scale_va = try uploadDenseConvertedF32(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.hc_ffn_scale", .{l}))),
        };

        const attn_norm = try uploadRawF16OrBf16(device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn_norm.weight", .{l})));
        const q_norm = try uploadRawF16OrBf16(device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.q_norm.weight", .{l})));
        const kv_norm = try uploadRawF16OrBf16(device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.kv_norm.weight", .{l})));
        const attn_sink_va = try uploadDenseConvertedF32(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.attn_sink", .{l})));

        const wq_a = try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wq_a", .{l}), &mc, true);
        const wq_b = try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wq_b", .{l}), &mc, true);
        const wkv = try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wkv", .{l}), &mc, true);
        const wo_b = try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wo_b", .{l}), &mc, true);

        const wo_a_groups = try allocator.alloc(Hi2MatrixGpu, o_groups);
        errdefer allocator.free(wo_a_groups);
        {
            const wo_a_full = try hi2_blob.packSingleHi2V6BlobFromDir(
                allocator,
                &dir,
                try std.fmt.bufPrint(&nb, "layers.{d}.attn.wo_a", .{l}),
                mc.hi2_rot_in,
                mc.hi2_rot_out,
                mc.hi2_outer_svh,
                mc.hi2_col_seed,
                mc.hi2_row_seed,
                mc.hi2_blk_k,
            );
            defer allocator.free(wo_a_full);
            for (0..o_groups) |g| {
                const sub_blob = try hi2_v6.sliceHi2V6BlobRowSharded(allocator, wo_a_full, @intCast(g * o_rank), o_rank);
                defer allocator.free(sub_blob);
                wo_a_groups[g] = try uploadHi2MatrixFromBlob(device, &l_arena, sub_blob, true);
            }
        }
        const wo_a_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, o_groups);
        defer allocator.free(wo_a_descs);
        for (wo_a_groups, 0..) |g_mat, g| wo_a_descs[g] = g_mat.desc;
        const wo_a_descs_va = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(wo_a_descs), 256)).va;

        const ratio = ds41_cfg.compressRatioAt(&mc, l);
        const is_kv_src = (ratio > 0) and ds41_cfg.isKvSourceLayer(&mc, l);
        const is_idx_src = (ratio > 0) and ds41_cfg.isIndexSourceLayer(&mc, l);

        var comp_opt: ?CompressorGpu = null;
        if (is_kv_src) {
            const c_wkv = try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.wkv", .{l}), &mc, true);
            const c_wgate = if (ratio > 1)
                try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.wgate", .{l}), &mc, true)
            else
                null;
            const c_norm = try uploadRawF16OrBf16(device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.norm.weight", .{l})));
            comp_opt = .{ .wkv = c_wkv, .wgate = c_wgate, .norm_va = c_norm.va, .norm_is_bf16 = c_norm.is_bf16 };
        }

        var idx_opt: ?IndexerGpu = null;
        if (is_idx_src) {
            const i_qb = try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.wq_b", .{l}), &mc, true);
            const i_wp = try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.weights_proj", .{l}), &mc, true);
            var i_wk: ?Hi2MatrixGpu = null;
            var kn_va: u64 = 0;
            var kn_bf16 = true;
            if (is_kv_src) {
                i_wk = try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.wk", .{l}), &mc, true);
                const kn = try uploadRawF16OrBf16(device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.k_norm.weight", .{l})));
                kn_va = kn.va;
                kn_bf16 = kn.is_bf16;
            }
            idx_opt = .{ .wq_b = i_qb, .weights_proj = i_wp, .wk = i_wk, .k_norm_va = kn_va, .k_norm_is_bf16 = kn_bf16 };
        }

        const ffn_norm = try uploadRawF16OrBf16(device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn_norm.weight", .{l})));
        const gate_w = try uploadRawF16OrBf16(device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.gate.weight", .{l})));
        const gate_bias_va: u64 = if (try dir.getTensor(try std.fmt.bufPrint(&nb, "layers.{d}.ffn.gate.bias", .{l}))) |br|
            try uploadDenseConvertedF32(allocator, device, &l_arena, br)
        else
            0;

        const sh_w1 = try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.shared_experts.w1", .{l}), &mc, true);
        const sh_w3 = try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.shared_experts.w3", .{l}), &mc, true);
        const sh_w13_descs = [2]abi.Hix2Hi2V6Desc{ sh_w1.desc, sh_w3.desc };
        const shared_w13_descs_va = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(&sh_w13_descs), 256)).va;
        const sh_w2 = try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.shared_experts.w2", .{l}), &mc, true);

        const w1_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, ne);
        defer allocator.free(w1_descs);
        const w3_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, ne);
        defer allocator.free(w3_descs);
        const w2_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, ne);
        defer allocator.free(w2_descs);

        var layer_moe_has_blk_scales = false;
        for (0..ne) |ei| {
            const w1 = (try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w1", .{ l, ei }), &mc, false)).desc;
            const w3 = (try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w3", .{ l, ei }), &mc, false)).desc;
            const w2 = (try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w2", .{ l, ei }), &mc, false)).desc;
            w1_descs[ei] = w1;
            w3_descs[ei] = w3;
            w2_descs[ei] = w2;
            if (w1.blk_k != 0 or w3.blk_k != 0 or w2.blk_k != 0) layer_moe_has_blk_scales = true;
        }
        const w1_descs_va = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(w1_descs), 256)).va;
        const w3_descs_va = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(w3_descs), 256)).va;
        const w2_descs_va = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(w2_descs), 256)).va;

        var engram_lay_opt: ?EngramLayerWeights = null;
        if (engram_slot) |es| {
            var q_loc = (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.q_weight", .{l}))) orelse
                return error.MissingEngramWeights;
            defer q_loc.deinit(allocator);
            var k_loc = (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.k_weight", .{l}))) orelse
                return error.MissingEngramWeights;
            defer k_loc.deinit(allocator);
            const q_f32 = try preadLocationF32Alloc(allocator, &q_loc);
            defer allocator.free(q_f32);
            const k_f32 = try preadLocationF32Alloc(allocator, &k_loc);
            defer allocator.free(k_f32);
            if (q_f32.len != k_f32.len) return error.LengthMismatch;
            for (q_f32, k_f32) |*qv, kv| qv.* *= kv;
            const qk_slice = try l_arena.allocUpload(device, std.mem.sliceAsBytes(q_f32), 256);
            const e_wkv = try loadEngramMxfp8ViaPread(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.engram.wkv", .{l}));
            const tbl_hd: u32 = engram_rt_opt.?.nvme.tables[es].?.head_dim;
            engram_lay_opt = .{
                .slot = es,
                .embed_head_dim = tbl_hd,
                .wkv = e_wkv,
                .qk_weight_va = qk_slice.va,
            };
        }

        total_vram += l_arena.usedBytes();
        dir.releaseShards();
        if ((l + 1) % 5 == 0 or l == 0 or l + 1 == mc.num_hidden_layers) {
            try out_log.print("[dsv41-weights] loaded layer {d}/{d} (resident={d:.2} GiB)\n", .{
                l + 1, mc.num_hidden_layers, @as(f64, @floatFromInt(total_vram)) / (1024.0 * 1024.0 * 1024.0),
            });
            try out_log.flush();
        }
        layers[li] = .{
            .arena = l_arena,
            .hc_attn = hc_attn,
            .hc_ffn = hc_ffn,
            .attn_norm_va = attn_norm.va,
            .attn_norm_is_bf16 = attn_norm.is_bf16,
            .wq_a = wq_a,
            .q_norm_va = q_norm.va,
            .q_norm_is_bf16 = q_norm.is_bf16,
            .wq_b = wq_b,
            .wkv = wkv,
            .kv_norm_va = kv_norm.va,
            .kv_norm_is_bf16 = kv_norm.is_bf16,
            .wo_a_groups = wo_a_groups,
            .wo_a_descs_va = wo_a_descs_va,
            .wo_b = wo_b,
            .attn_sink_va = attn_sink_va,
            .compressor = comp_opt,
            .indexer = idx_opt,
            .ffn_norm_va = ffn_norm.va,
            .ffn_norm_is_bf16 = ffn_norm.is_bf16,
            .gate_w_va = gate_w.va,
            .gate_w_is_bf16 = gate_w.is_bf16,
            .gate_bias_va = gate_bias_va,
            .shared_w1 = sh_w1,
            .shared_w3 = sh_w3,
            .shared_w13_descs_va = shared_w13_descs_va,
            .shared_w2 = sh_w2,
            .w1_descs_va = w1_descs_va,
            .w3_descs_va = w3_descs_va,
            .w2_descs_va = w2_descs_va,
            .moe_has_blk_scales = layer_moe_has_blk_scales,
            .compress_ratio = ratio,
            .kv_source_slot = ds41_cfg.kvSourceSlotForLayer(&mc, l),
            .index_source_slot = ds41_cfg.indexSourceSlotForLayer(&mc, l),
            .is_kv_source = is_kv_src,
            .is_index_source = is_idx_src,
            .engram = engram_lay_opt,
        };
        initialized_layers += 1;
    }

    var mtp_opt: ?mtp_mod.MtpWeights = null;
    errdefer if (mtp_opt) |*m| m.deinit();
    const has_mtp_files = mtp_mod.MtpWeights.hasMtpInDir(&dir);
    const want_mtp = switch (opts.speculator_mode) {
        .none => false,
        .mtp, .dspark => true,
        .auto => has_mtp_files,
        else => return error.UnsupportedSpeculatorMode,
    };
    if (want_mtp) {
        if (!has_mtp_files) return error.MissingMtpWeights;
        mtp_opt = try mtp_mod.MtpWeights.loadFromDir(allocator, device, mem_kind, &dir, &mc, out_log);
        total_vram += mtp_opt.?.total_vram_bytes;
    }

    return .{
        .allocator = allocator,
        .device = device,
        .mc = mc,
        .globals_arena = globals_arena,
        .embed_va = emb.va,
        .embed_is_bf16 = emb.is_bf16,
        .head_va = head.va,
        .head_is_bf16 = head.is_bf16,
        .norm_va = norm.va,
        .norm_is_bf16 = norm.is_bf16,
        .layers = layers,
        .engram = engram_rt_opt,
        .mtp = mtp_opt,
        .total_vram_bytes = total_vram,
    };
}

test "deepseek41 convertF32BytesToF16BytesAlloc converts FP32 norm weights cleanly" {
    const allocator = std.testing.allocator;
    const src = [_]f32{ 1.0, -0.5, 2.25, 0.125 };
    const dst = try convertF32BytesToF16BytesAlloc(allocator, std.mem.sliceAsBytes(&src));
    defer allocator.free(dst);
    try std.testing.expectEqual(@as(usize, 8), dst.len);
    for (src, 0..) |v, i| {
        const bits = std.mem.readInt(u16, dst[i * 2 ..][0..2], .little);
        const got: f32 = @floatCast(@as(f16, @bitCast(bits)));
        try std.testing.expectApproxEqAbs(v, got, 1e-3);
    }
    try std.testing.expectError(error.LengthMismatch, convertF32BytesToF16BytesAlloc(allocator, "123"));
}

test "deepseek41 isUnsupportedPackPath rejects standalone pack/fitq/gguf paths" {
    try std.testing.expect(isUnsupportedPackPath("/tmp/model.hix2pack"));
    try std.testing.expect(isUnsupportedPackPath("/tmp/model.fitq"));
    try std.testing.expect(isUnsupportedPackPath("/tmp/model.gguf"));
    try std.testing.expect(!isUnsupportedPackPath("/tmp/DeepSeek-V4.1-Flash"));
    try std.testing.expect(model_config.QuantFormat.hi2_v6_1.isHi2V6());
    try std.testing.expect(!model_config.QuantFormat.mxfp4_mxfp8.isHi2V6());
}
