//! Weight loader and VRAM footprint inspection for Muse-Glimmer-1.5 checkpoints across:
//! 1. HuggingFace `safetensors` directories (`fractional_q4` uint4 packed, `HI2BLOB7`, and dense BF16/F16)
//! 2. `FITQ 1.0` containers (`t2`..`t6`, `plain8`, `int8row`, `exact`)
//! 3. `FITQ 2.0` sharded directories (`fitq_manifest.json`, `fq0p5`..`fq6`, `plain8`, `int8row`, `exact`)
//! 4. `GGUF` / `GGML` containers (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `F16`, `BF16`, `F32`)
//!
//! Norm scale convention (verified against HF/FITQ/GGUF reference checkpoints):
//! - Safetensors & FITQ 1.0/2.0 store centered `(w - 1)` weights for the 4 per-layer RMSNorms -> uploaded as `1.0f + w` (`f32`).
//! - GGUF pre-adds `+1.0` during conversion -> uploaded verbatim as `f32`.
//! - Final output norm is uncentered in all formats -> uploaded verbatim as `f32`.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const model_config = @import("../../loader/model_config.zig");
const st = @import("../../loader/safetensors.zig");
const SafetensorsDir = @import("../../loader/safetensors_dir.zig").SafetensorsDir;
const fitq = @import("../../loader/fitq.zig");
const fitq2 = @import("../../loader/fitq2.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const gguf = @import("../../loader/gguf.zig");
const ggml_quant = @import("../../loader/ggml_quant.zig");
const fq4_layout = @import("../../loader/fq4_layout.zig");
const hi2_v7 = @import("../../quant/hi2_v7.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");
const pp_plan = @import("../../sched/pp_plan.zig");
const types = @import("types.zig");

const Arena = arena_mod.VramArena;

pub const SpecFormat = enum {
    safetensors_dir,
    fitq_file,
    fitq2_dir,
    gguf_file,
};

pub const SpecVramInfo = struct {
    format: SpecFormat,
    mc: model_config.ModelConfig,
    weights_bytes_est: u64,
    weights_host_embed_bytes: u64,
    weights_dev_embed_bytes: u64,
    embed_bytes_est: u64,
    host_embed_recommended: bool,
};

pub const HostBacking = struct {
    sf_dir: ?SafetensorsDir = null,
    fitq_file: ?fitq.FitqFile = null,
    fitq2_container: ?fitq2.Container = null,
    gguf_file: ?gguf.GgufFile = null,
    owned_slices: std.ArrayList([]align(64) u8) = .empty,

    pub fn deinit(self: *HostBacking, allocator: std.mem.Allocator) void {
        for (self.owned_slices.items) |sl| allocator.free(sl);
        self.owned_slices.deinit(allocator);
        if (self.sf_dir) |*sd| sd.deinit();
        if (self.fitq_file) |*ff| ff.deinit();
        if (self.fitq2_container) |*fc| fc.close();
        if (self.gguf_file) |*gf| gf.deinit();
    }
};

pub const Weights = struct {
    allocator: std.mem.Allocator,
    format: SpecFormat,
    mc: model_config.ModelConfig,
    embed: types.EmbedStorage,
    lm_head: types.Mat,
    final_norm_va: u64,
    layers: []types.LayerWeights,
    has_fq4: bool,
    has_fitq: bool,
    has_fitq2: bool = false,
    has_hi2v7: bool = false,
    has_ggml: bool,
    stage: pp_plan.StageSlice = pp_plan.StageSlice.fullModel(1),
    tp: types.GlimmerTpPlan = .{
        .tp_world = 1,
        .tp_rank = 0,
        .q_heads_loc = 0,
        .q_head_start = 0,
        .kv_heads_loc = 0,
        .kv_head_start = 0,
        .kv_replicated = false,
        .inter_loc = 0,
        .inter_start = 0,
        .vocab_loc = 0,
        .vocab_start = 0,
    },
    host_backing: HostBacking,

    pub fn deinit(self: *Weights) void {
        self.allocator.free(self.layers);
        self.host_backing.deinit(self.allocator);
    }

    pub fn loadFromSpec(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        arena: *Arena,
        spec_path: []const u8,
        host_embed_opt: ?bool,
    ) !Weights {
        return loadFromSpecForStage(allocator, io, device, arena, spec_path, host_embed_opt, null);
    }

    pub fn loadFromSpecForStage(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        arena: *Arena,
        spec_path: []const u8,
        host_embed_opt: ?bool,
        stage_opt: ?pp_plan.StageSlice,
    ) !Weights {
        return loadFromSpecForTpStage(allocator, io, device, arena, spec_path, host_embed_opt, 1, 0, stage_opt);
    }

    pub fn loadFromSpecForTpStage(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        arena: *Arena,
        spec_path: []const u8,
        host_embed_opt: ?bool,
        tp_world: u32,
        tp_rank: u32,
        stage_opt: ?pp_plan.StageSlice,
    ) !Weights {
        const is_metal = (device.gfxTarget(0) == hal.METAL_GFX_TARGET);
        const fmt = detectSpecFormatInIo(io, spec_path);
        if (tp_world > 1 and fmt != .safetensors_dir) return error.UnsupportedTpFormat;
        var w = switch (fmt) {
            .fitq_file => if (is_metal) return error.UnsupportedFormatOnMetal else try loadFromFitq(allocator, io, device, arena, spec_path, host_embed_opt, stage_opt),
            .fitq2_dir => try loadFromFitq2(allocator, io, device, arena, spec_path, host_embed_opt, stage_opt),
            .gguf_file => if (is_metal) return error.UnsupportedFormatOnMetal else try loadFromGguf(allocator, io, device, arena, spec_path, host_embed_opt, stage_opt),
            .safetensors_dir => try loadFromSafetensorsDirForTp(allocator, io, device, arena, spec_path, host_embed_opt, tp_world, tp_rank, stage_opt),
        };
        if (tp_world == 1) w.tp = types.GlimmerTpPlan.initSingle(&w.mc);
        return w;
    }
};

/// Extracts the checkpoint folder from either `<dir>` or `<dir>/fitq_manifest.json`.
pub const fitq2DirPath = fitq_loader_common.fitq2DirPath;

pub fn detectSpecFormat(spec_path: []const u8) SpecFormat {
    if (std.mem.endsWith(u8, spec_path, ".fitq")) return .fitq_file;
    if (std.mem.endsWith(u8, spec_path, ".gguf")) return .gguf_file;
    if (std.mem.eql(u8, spec_path, fitq2.manifest_filename) or
        std.mem.endsWith(u8, spec_path, "/" ++ fitq2.manifest_filename))
    {
        return .fitq2_dir;
    }
    return .safetensors_dir;
}

pub fn detectSpecFormatInIo(io: std.Io, spec_path: []const u8) SpecFormat {
    const base = detectSpecFormat(spec_path);
    if (base != .safetensors_dir) return base;
    if (fitq2.isDir(io, fitq2DirPath(spec_path)) catch false) return .fitq2_dir;
    return .safetensors_dir;
}

pub fn resolveFitqModelConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    fitq_path: []const u8,
    ff_opt: ?*const fitq.FitqFile,
) !model_config.ModelConfig {
    var mc: model_config.ModelConfig = blk: {
        if (std.fs.path.dirname(fitq_path)) |dir| {
            if (try model_config.loadFromDir(allocator, io, dir)) |mc_dir| {
                if (mc_dir.arch != .muse_glimmer) return error.UnsupportedModelArchitecture;
                break :blk mc_dir;
            }
        }
        var opened_ff: ?fitq.FitqFile = null;
        defer if (opened_ff) |*f| f.deinit();
        const ff_ptr: *const fitq.FitqFile = if (ff_opt) |p| p else blk_open: {
            opened_ff = try fitq.FitqFile.open(allocator, io, fitq_path, .{
                .verify_signature = false,
                .verify_weights_sha256 = false,
                .verify_part_gaps = false,
                .verify_tensor_sha256 = false,
                .verify_pad_and_sign_bits = false,
            });
            break :blk_open &opened_ff.?;
        };
        if (ff_ptr.model_config_json) |cfg_json| {
            const mc_emb = try model_config.parseConfigJson(allocator, cfg_json);
            if (mc_emb.arch != .muse_glimmer) return error.UnsupportedModelArchitecture;
            break :blk mc_emb;
        }
        break :blk model_config.defaultsForArch(.muse_glimmer);
    };
    mc.quant_format = .fitq;
    mc.quant_version = 1;
    return mc;
}

pub fn loadDirModelConfig(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !model_config.ModelConfig {
    const mc_opt = try model_config.loadFromDir(allocator, io, dir_path);
    const mc = mc_opt orelse return model_config.defaultsForArch(.muse_glimmer);
    if (mc.arch != .muse_glimmer) return error.UnsupportedModelArchitecture;
    return mc;
}

pub fn parseConfigFromGguf(allocator: std.mem.Allocator, io: std.Io, gf: *const gguf.GgufFile, gguf_path: []const u8) !model_config.ModelConfig {
    var mc = model_config.defaultsForArch(.muse_glimmer);
    mc.quant_format = .ggml;

    // Optional sibling config.json (if user colocated it with the GGUF).
    if (std.fs.path.dirname(gguf_path)) |parent| {
        const sib_cfg = try std.fmt.allocPrint(allocator, "{s}/config.json", .{parent});
        defer allocator.free(sib_cfg);
        if (std.Io.Dir.cwd().readFileAlloc(io, sib_cfg, allocator, .limited(16 * 1024 * 1024))) |bytes| {
            defer allocator.free(bytes);
            if (model_config.parseConfigJson(allocator, bytes)) |parsed| {
                if (parsed.arch == .muse_glimmer) {
                    mc = parsed;
                    mc.quant_format = .ggml;
                }
            } else |_| {}
        } else |_| {}
    }

    const arch_name = gf.getString("general.architecture") orelse "gemma3";
    var kbuf: [160]u8 = undefined;
    const key = struct {
        fn k(buf: []u8, a: []const u8, sfx: []const u8) []const u8 {
            return std.fmt.bufPrint(buf, "{s}.{s}", .{ a, sfx }) catch "";
        }
    }.k;

    if (gf.getU32(key(&kbuf, arch_name, "block_count"))) |v| mc.num_hidden_layers = v;
    if (gf.getU32(key(&kbuf, arch_name, "embedding_length"))) |v| mc.hidden_size = v;
    if (gf.getU32(key(&kbuf, arch_name, "feed_forward_length"))) |v| mc.intermediate_size = v;
    if (gf.getU32(key(&kbuf, arch_name, "attention.head_count"))) |v| mc.num_attention_heads = v;
    if (gf.getU32(key(&kbuf, arch_name, "attention.head_count_kv"))) |v| mc.num_key_value_heads = v;
    if (gf.getU32(key(&kbuf, arch_name, "attention.key_length"))) |v| mc.head_dim = v;
    if (gf.getU32(key(&kbuf, arch_name, "attention.sliding_window"))) |v| {
        if (v > 0) mc.sliding_window_size = v;
    }
    if (gf.getU32(key(&kbuf, arch_name, "context_length"))) |v| {
        if (v > 0) mc.max_position_embeddings = v;
    }
    if (gf.getF32(key(&kbuf, arch_name, "rope.freq_base"))) |v| {
        if (v > 0) mc.rope_theta = v;
    }
    if (gf.getF32(key(&kbuf, arch_name, "attention.layer_norm_rms_epsilon"))) |v| mc.rms_norm_eps = v;
    if (gf.getF32(key(&kbuf, arch_name, "final_logit_softcapping"))) |v| mc.final_logit_softcapping = v;
    if (gf.getF32(key(&kbuf, arch_name, "logit_scale"))) |v| {
        if (v > 0) mc.output_multiplier = v;
    }
    if (gf.getU32("tokenizer.ggml.eos_token_id")) |v| {
        mc.eos_token_id = v;
        mc.eos_token_ids[0] = v;
        mc.eos_token_count = 1;
        if (gf.getU32("tokenizer.ggml.eot_token_id")) |eot| {
            if (eot != v) {
                mc.eos_token_ids[1] = eot;
                mc.eos_token_count = 2;
            }
        }
    }
    if (gf.getU32("tokenizer.ggml.bos_token_id")) |v| mc.bos_token_id = v;
    if (gf.getU32("tokenizer.ggml.padding_token_id")) |v| mc.pad_token_id = v;

    if (gf.findTensor("token_embd.weight")) |emb| {
        mc.vocab_size = @intCast(emb.dims[1]);
        mc.padded_vocab_size = mc.vocab_size;
    }
    return mc;
}

pub fn readVramInfo(allocator: std.mem.Allocator, io: std.Io, spec_path: []const u8) !SpecVramInfo {
    return readVramInfoForStage(allocator, io, spec_path, null);
}

pub fn readVramInfoForStage(
    allocator: std.mem.Allocator,
    io: std.Io,
    spec_path: []const u8,
    stage_opt: ?pp_plan.StageSlice,
) !SpecVramInfo {
    return readVramInfoForTpStage(allocator, io, spec_path, 1, 0, stage_opt);
}

pub fn readVramInfoForTpStage(
    allocator: std.mem.Allocator,
    io: std.Io,
    spec_path: []const u8,
    tp_world: u32,
    tp_rank: u32,
    stage_opt: ?pp_plan.StageSlice,
) !SpecVramInfo {
    const fmt = detectSpecFormatInIo(io, spec_path);
    switch (fmt) {
        .safetensors_dir => {
            var mc = try loadDirModelConfig(allocator, io, spec_path);
            const stage = stage_opt orelse pp_plan.StageSlice.fullModel(mc.num_hidden_layers);
            try stage.validate(mc.num_hidden_layers);
            const tp = try types.GlimmerTpPlan.init(&mc, tp_world, tp_rank);
            var sd = try SafetensorsDir.open(allocator, spec_path);
            defer sd.deinit();
            const est = try estimateSafetensorsDirVramForTpStage(&sd, &mc, tp, stage);
            if (est.has_fq4 and !mc.quant_format.isFractionalQ4()) {
                mc.quant_format = .fractional_q4;
            }
            const host_rec = stage.has_embed and est.embed_bytes > 1280 * 1024 * 1024;
            return .{
                .format = .safetensors_dir,
                .mc = mc,
                .weights_bytes_est = if (host_rec) est.host_embed_bytes else est.dev_embed_bytes,
                .weights_host_embed_bytes = est.host_embed_bytes,
                .weights_dev_embed_bytes = est.dev_embed_bytes,
                .embed_bytes_est = est.embed_bytes,
                .host_embed_recommended = host_rec,
            };
        },
        .fitq_file => {
            const mc = resolveFitqModelConfig(allocator, io, spec_path, null) catch blk_fb: {
                var fb = model_config.defaultsForArch(.muse_glimmer);
                fb.quant_format = .fitq;
                break :blk_fb fb;
            };
            const stage = stage_opt orelse pp_plan.StageSlice.fullModel(mc.num_hidden_layers);
            try stage.validate(mc.num_hidden_layers);
            const emb_bytes: u64 = if (stage.has_embed) @as(u64, mc.vocab_size) * mc.hidden_size * 2 else 0;
            const w_host = types.estimateWeightsVramBytesForStage(&mc, stage, true);
            const w_dev = types.estimateWeightsVramBytesForStage(&mc, stage, false);
            return .{
                .format = .fitq_file,
                .mc = mc,
                .weights_bytes_est = w_host,
                .weights_host_embed_bytes = w_host,
                .weights_dev_embed_bytes = w_dev,
                .embed_bytes_est = emb_bytes,
                .host_embed_recommended = stage.has_embed,
            };
        },
        .fitq2_dir => {
            const dir_path = fitq2DirPath(spec_path);
            const mc = try resolveFitq2ModelConfig(allocator, io, dir_path);
            const stage = stage_opt orelse pp_plan.StageSlice.fullModel(mc.num_hidden_layers);
            try stage.validate(mc.num_hidden_layers);
            var hdr = try fitq2.readHeader(allocator, io, dir_path, null);
            defer hdr.deinit();
            const est = try estimateFitq2DirVramForStage(allocator, &hdr.head, &mc, stage);
            const host_rec = stage.has_embed and est.embed_bytes > 1280 * 1024 * 1024;
            return .{
                .format = .fitq2_dir,
                .mc = mc,
                .weights_bytes_est = if (host_rec) est.host_embed_bytes else est.dev_embed_bytes,
                .weights_host_embed_bytes = est.host_embed_bytes,
                .weights_dev_embed_bytes = est.dev_embed_bytes,
                .embed_bytes_est = est.embed_bytes,
                .host_embed_recommended = host_rec,
            };
        },
        .gguf_file => {
            var gf = try gguf.GgufFile.open(allocator, spec_path);
            defer gf.deinit();
            const mc = try parseConfigFromGguf(allocator, io, &gf, spec_path);
            const stage = stage_opt orelse pp_plan.StageSlice.fullModel(mc.num_hidden_layers);
            try stage.validate(mc.num_hidden_layers);
            const has_output_weight = (gf.findTensor("output.weight") != null);
            const gguf_spec = pp_plan.StageEntrySpec{
                .embed_prefixes = &.{"token_embd."},
                .head_prefixes = &.{ "output.", "output_norm." },
                .layer_prefixes = &.{"blk."},
            };
            var non_emb_bytes: u64 = 0;
            for (gf.tensors) |t| {
                const is_tok_emb = std.mem.eql(u8, t.name, "token_embd.weight");
                if (is_tok_emb) {
                    if (has_output_weight or !stage.has_head) continue;
                } else if (!pp_plan.entryBelongsToStage(t.name, stage, gguf_spec)) {
                    continue;
                }
                if (ggml_quant.GgmlKind.fromGgufType(t.ggml_type)) |kind| {
                    const k_cols: usize = @intCast(t.dims[0]);
                    const r_rows: usize = if (t.n_dims >= 2) @intCast(t.dims[1]) else 1;
                    const r_pad: u64 = ((r_rows + 63) / 64) * 64;
                    const row_b: u64 = kind.repackedRowBytes(@intCast(k_cols)) catch t.byte_len;
                    non_emb_bytes += r_pad * row_b + 4096;
                } else {
                    const n_el: u64 = if (t.n_dims >= 2) @as(u64, t.dims[0]) * @as(u64, t.dims[1]) else @as(u64, t.dims[0]);
                    non_emb_bytes += if (t.n_dims == 1) n_el * 4 + 256 else n_el * 2 + 256;
                }
            }
            const emb_bytes: u64 = if (!stage.has_embed)
                0
            else if (gf.findTensor("token_embd.weight")) |t|
                @intCast(gf.tensorData(t).len)
            else
                @as(u64, mc.vocab_size) * mc.hidden_size;
            const dev_emb_bytes: u64 = if (stage.has_embed) @as(u64, mc.vocab_size) * mc.hidden_size * 2 else 0;
            const w_host = non_emb_bytes + 64 * 1024 * 1024;
            const w_dev = w_host + dev_emb_bytes;
            return .{
                .format = .gguf_file,
                .mc = mc,
                .weights_bytes_est = w_host,
                .weights_host_embed_bytes = w_host,
                .weights_dev_embed_bytes = w_dev,
                .embed_bytes_est = emb_bytes,
                .host_embed_recommended = stage.has_embed,
            };
        },
    }
}

fn uploadNormVecF32(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    src_bytes: []const u8,
    dtype: st.DType,
    expected_len: usize,
    add_unit_offset: bool,
) !u64 {
    const out = try allocator.alloc(f32, expected_len);
    defer allocator.free(out);
    const offset: f32 = if (add_unit_offset) 1.0 else 0.0;
    switch (dtype) {
        .f32 => {
            if (src_bytes.len != expected_len * 4) return error.ShapeMismatch;
            for (0..expected_len) |i| {
                const bits = std.mem.readInt(u32, src_bytes[i * 4 ..][0..4], .little);
                out[i] = @as(f32, @bitCast(bits)) + offset;
            }
        },
        .f16 => {
            if (src_bytes.len != expected_len * 2) return error.ShapeMismatch;
            for (0..expected_len) |i| {
                const bits = std.mem.readInt(u16, src_bytes[i * 2 ..][0..2], .little);
                const v: f16 = @bitCast(bits);
                out[i] = @as(f32, @floatCast(v)) + offset;
            }
        },
        .bf16 => {
            if (src_bytes.len != expected_len * 2) return error.ShapeMismatch;
            for (0..expected_len) |i| {
                const bits = std.mem.readInt(u16, src_bytes[i * 2 ..][0..2], .little);
                out[i] = util.common.bf16BitsToF32(bits) + offset;
            }
        },
        else => return error.UnsupportedNormDtype,
    }
    const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(out), 64);
    return sl.va;
}

fn convertStToF16Bytes(
    allocator: std.mem.Allocator,
    res: SafetensorsDir.LookupResult,
) ![]align(64) u8 {
    const n: usize = @intCast(res.meta.numel());
    switch (res.meta.dtype) {
        .f16 => {
            const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), res.bytes.len);
            @memcpy(out, res.bytes);
            return out;
        },
        .bf16 => {
            const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), n * 2);
            for (0..n) |i| {
                const b = std.mem.readInt(u16, res.bytes[i * 2 ..][0..2], .little);
                std.mem.writeInt(u16, out[i * 2 ..][0..2], util.common.bf16BitsToF16Bits(b), .little);
            }
            return out;
        },
        .f32 => {
            const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), n * 2);
            for (0..n) |i| {
                const b = std.mem.readInt(u32, res.bytes[i * 4 ..][0..4], .little);
                const f: f32 = @bitCast(b);
                const h: f16 = @floatCast(f);
                std.mem.writeInt(u16, out[i * 2 ..][0..2], @bitCast(h), .little);
            }
            return out;
        },
        else => return error.UnsupportedDtype,
    }
}

fn readOptionalDirTyped(
    comptime T: type,
    allocator: std.mem.Allocator,
    sd: *SafetensorsDir,
    name: []const u8,
    want_dtype: st.DType,
) !?[]T {
    const res = (try sd.getTensor(name)) orelse return null;
    if (res.meta.dtype != want_dtype) return error.UnexpectedDType;
    const n: usize = @intCast(res.meta.numel());
    if (res.bytes.len != n * @sizeOf(T)) return error.UnexpectedShape;
    const out = try allocator.alloc(T, n);
    @memcpy(std.mem.sliceAsBytes(out), res.bytes);
    return out;
}

const Hi2V7ShardSpec = union(enum) {
    none,
    row: struct { row_off: u32, row_count: u32 },
    col: struct { col_off: u32, col_count: u32 },
};

/// Loads `<prefix>.hi2v7blob` and optional sibling overlays from a multi-shard `SafetensorsDir`,
/// optionally slicing rows or K-columns on the fly for tensor-parallel ranks.
/// Returns `null` when `<prefix>.hi2v7blob` is absent.
fn loadHi2V7FromSafetensorsDir(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    sd: *SafetensorsDir,
    prefix: []const u8,
    exp_rows: u32,
    exp_cols: u32,
    shard: Hi2V7ShardSpec,
) !?hi2_v7_loader.Hi2V7Mat {
    var nb: [320]u8 = undefined;
    const blob_name = try std.fmt.bufPrint(&nb, "{s}.hi2v7blob", .{prefix});
    const res = (try sd.getTensor(blob_name)) orelse return null;
    if (res.meta.dtype != .u8 and res.meta.dtype != .i8) return error.UnexpectedDType;

    const raw_blob_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), res.bytes.len);
    defer allocator.free(raw_blob_buf);
    @memcpy(raw_blob_buf, res.bytes);

    var sliced_blob_opt: ?[]align(64) u8 = null;
    defer if (sliced_blob_opt) |b| allocator.free(b);
    const blob_buf: []const u8 = switch (shard) {
        .none => raw_blob_buf,
        .row => |rs| blk_r: {
            const s = try hi2_v7.sliceHi2V7BlobRowSharded(allocator, raw_blob_buf, rs.row_off, rs.row_count);
            sliced_blob_opt = s;
            break :blk_r s;
        },
        .col => |cs| blk_c: {
            const s = try hi2_v7.sliceHi2V7BlobKShardPadded(allocator, raw_blob_buf, cs.col_off, cs.col_count);
            sliced_blob_opt = s;
            break :blk_c s;
        },
    };
    const out_rows: u32 = switch (shard) {
        .row => |rs| rs.row_count,
        else => exp_rows,
    };
    const out_cols: u32 = switch (shard) {
        .col => |cs| cs.col_count,
        else => exp_cols,
    };

    const sm_name = try std.fmt.bufPrint(&nb, "{s}.hi2v7_scale_mult", .{prefix});
    const sm_buf = try readOptionalDirTyped(f32, allocator, sd, sm_name, .f32);
    defer if (sm_buf) |b| allocator.free(b);

    const ds_name = try std.fmt.bufPrint(&nb, "{s}.hi2v7_draft_scale", .{prefix});
    const ds_buf = try readOptionalDirTyped(u16, allocator, sd, ds_name, .f16);
    defer if (ds_buf) |b| allocator.free(b);

    const dz_name = try std.fmt.bufPrint(&nb, "{s}.hi2v7_draft_zp", .{prefix});
    const dz_buf = try readOptionalDirTyped(u16, allocator, sd, dz_name, .f16);
    defer if (dz_buf) |b| allocator.free(b);

    const ics_name = try std.fmt.bufPrint(&nb, "{s}.hi2v7_inv_col_scale", .{prefix});
    const ics_buf = try readOptionalDirTyped(u16, allocator, sd, ics_name, .f16);
    defer if (ics_buf) |b| allocator.free(b);

    var sm_slice: ?[]const f32 = sm_buf;
    var ics_slice: ?[]const u16 = ics_buf;
    var ds_owned: ?[]u16 = null;
    defer if (ds_owned) |b| allocator.free(b);
    var dz_owned: ?[]u16 = null;
    defer if (dz_owned) |b| allocator.free(b);
    var ds_slice: ?[]const u16 = ds_buf;
    var dz_slice: ?[]const u16 = dz_buf;
    switch (shard) {
        .none => {},
        .row => |rs| {
            if (sm_buf) |b| sm_slice = b[rs.row_off..][0..rs.row_count];
            const n_grp: usize = exp_cols / hi2_v7.DRAFT_U2_GROUP_SIZE;
            if (ds_buf) |b| ds_slice = b[@as(usize, rs.row_off) * n_grp ..][0 .. @as(usize, rs.row_count) * n_grp];
            if (dz_buf) |b| dz_slice = b[@as(usize, rs.row_off) * n_grp ..][0 .. @as(usize, rs.row_count) * n_grp];
        },
        .col => |cs| {
            if (ics_buf) |b| ics_slice = b[cs.col_off..][0..cs.col_count];
            const g_src: usize = exp_cols / hi2_v7.DRAFT_U2_GROUP_SIZE;
            const g_off: usize = cs.col_off / hi2_v7.DRAFT_U2_GROUP_SIZE;
            const g_dst: usize = cs.col_count / hi2_v7.DRAFT_U2_GROUP_SIZE;
            if (ds_buf) |b| {
                const tmp = try allocator.alloc(u16, @as(usize, exp_rows) * g_dst);
                for (0..exp_rows) |r| @memcpy(tmp[r * g_dst ..][0..g_dst], b[r * g_src + g_off ..][0..g_dst]);
                ds_owned = tmp;
                ds_slice = tmp;
            }
            if (dz_buf) |b| {
                const tmp = try allocator.alloc(u16, @as(usize, exp_rows) * g_dst);
                for (0..exp_rows) |r| @memcpy(tmp[r * g_dst ..][0..g_dst], b[r * g_src + g_off ..][0..g_dst]);
                dz_owned = tmp;
                dz_slice = tmp;
            }
        },
    }

    return try hi2_v7_loader.uploadHi2V7BlobEx(device, arena, blob_buf, .{
        .qad_scale_mult = sm_slice,
        .draft_scale = ds_slice,
        .draft_zp = dz_slice,
        .inv_col_scale = ics_slice,
    }, out_rows, out_cols, shard == .col);
}

fn loadStMat(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    sd: *SafetensorsDir,
    prefix: []const u8,
    exp_rows: u32,
    exp_cols: u32,
    group_size: u32,
    shard: Hi2V7ShardSpec,
) !types.Mat {
    if (try loadHi2V7FromSafetensorsDir(allocator, device, arena, sd, prefix, exp_rows, exp_cols, shard)) |v7| {
        return .{ .hi2v7 = v7 };
    }
    if (shard != .none) return error.UnsupportedTpFormat;
    var nb: [256]u8 = undefined;
    const packed_name = try std.fmt.bufPrint(&nb, "{s}.weight_packed", .{prefix});
    if (try sd.getTensor(packed_name)) |pk| {
        if (pk.meta.ndim != 2 or pk.meta.shape[0] != exp_rows or pk.meta.shape[1] * 2 != exp_cols) {
            return error.ShapeMismatch;
        }
        var sb: [256]u8 = undefined;
        var ob: [256]u8 = undefined;
        const sc_res = (try sd.getTensor(try std.fmt.bufPrint(&sb, "{s}.weight_scale", .{prefix}))) orelse return error.MissingWeightScale;
        const off_res = (try sd.getTensor(try std.fmt.bufPrint(&ob, "{s}.weight_offset", .{prefix}))) orelse return error.MissingWeightOffset;
        const sc_bytes = if (sc_res.meta.dtype == .f16)
            null
        else
            try convertStToF16Bytes(allocator, sc_res);
        defer if (sc_bytes) |b| allocator.free(b);
        const off_bytes = if (off_res.meta.dtype == .f16)
            null
        else
            try convertStToF16Bytes(allocator, off_res);
        defer if (off_bytes) |b| allocator.free(b);

        const desc = try fq4_layout.allocUploadKTile32(
            allocator,
            device,
            arena,
            pk.bytes,
            sc_bytes orelse sc_res.bytes,
            off_bytes orelse off_res.bytes,
            exp_rows,
            exp_cols,
            group_size,
            64,
        );
        return .{ .fq4 = desc };
    }

    const wt_name = try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix});
    const wt = (try sd.getTensor(wt_name)) orelse return error.MissingWeightTensor;
    if (wt.meta.ndim != 2 or wt.meta.shape[0] != exp_rows or wt.meta.shape[1] != exp_cols) {
        return error.ShapeMismatch;
    }
    const f16_bytes = try convertStToF16Bytes(allocator, wt);
    defer allocator.free(f16_bytes);
    const sl = try arena.allocUpload(device, f16_bytes, 64);
    return .{ .f16 = .{ .va = sl.va, .rows = exp_rows, .cols = exp_cols } };
}

fn findStPrefix(sd: *SafetensorsDir, candidates: []const []const u8) ![]const u8 {
    for (candidates) |cand| {
        if (try sd.getTensor(cand) != null) return cand;
    }
    return error.MissingTensor;
}

fn loadFromSafetensorsDirForTp(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    arena: *Arena,
    dir_path: []const u8,
    host_embed_opt: ?bool,
    tp_world: u32,
    tp_rank: u32,
    stage_opt: ?pp_plan.StageSlice,
) !Weights {
    var mc = try loadDirModelConfig(allocator, io, dir_path);
    const stage = stage_opt orelse pp_plan.StageSlice.fullModel(mc.num_hidden_layers);
    try stage.validate(mc.num_hidden_layers);
    const tp = try types.GlimmerTpPlan.init(&mc, tp_world, tp_rank);
    var sd = try SafetensorsDir.open(allocator, dir_path);
    var transferred_sd = false;
    errdefer if (!transferred_sd) sd.deinit();

    const layer_prefix: []const u8 = if ((try sd.getTensor("model.language_model.layers.0.input_layernorm.weight")) != null)
        "model.language_model.layers."
    else if ((try sd.getTensor("model.layers.0.input_layernorm.weight")) != null)
        "model.layers."
    else
        return error.MissingLayerNorm;

    const emb_prefix: []const u8 = if ((try sd.getTensor("model.language_model.embed_tokens.weight_packed")) != null or
        (try sd.getTensor("model.language_model.embed_tokens.weight")) != null)
        "model.language_model.embed_tokens"
    else
        "model.embed_tokens";

    var emb_pk_buf: [128]u8 = undefined;
    var emb_sc_buf: [128]u8 = undefined;
    var emb_off_buf: [128]u8 = undefined;
    var emb_wt_buf: [128]u8 = undefined;
    const emb_is_fq4 = (try sd.getTensor(try std.fmt.bufPrint(&emb_pk_buf, "{s}.weight_packed", .{emb_prefix}))) != null;
    if (emb_is_fq4 and !mc.quant_format.isFractionalQ4()) {
        mc.quant_format = .fractional_q4;
    }

    const H = mc.hidden_size;
    const I = mc.intermediate_size;
    const Q_rows = mc.num_attention_heads * mc.head_dim;
    const KV_rows = mc.num_key_value_heads * mc.head_dim;
    const V = mc.vocab_size;
    const gs = @max(@as(u32, 1), mc.fq4_group_size);

    const emb_bytes_est: u64 = if (emb_is_fq4)
        (@as(u64, V) * H) / 2 + ((@as(u64, V) * H) / gs) * 4
    else
        @as(u64, V) * H * 2;
    const use_host_embed = host_embed_opt orelse (emb_bytes_est > 1280 * 1024 * 1024);

    var backing = HostBacking{};
    errdefer backing.deinit(allocator);

    var keep_sd_in_backing = false;
    const embed: types.EmbedStorage = if (!stage.has_embed)
        .{ .none = {} }
    else if (emb_is_fq4) blk_fq4: {
        const pk = (try sd.getTensor(try std.fmt.bufPrint(&emb_pk_buf, "{s}.weight_packed", .{emb_prefix}))).?;
        const sc = (try sd.getTensor(try std.fmt.bufPrint(&emb_sc_buf, "{s}.weight_scale", .{emb_prefix}))) orelse return error.MissingWeightScale;
        const off = (try sd.getTensor(try std.fmt.bufPrint(&emb_off_buf, "{s}.weight_offset", .{emb_prefix}))) orelse return error.MissingWeightOffset;
        if (use_host_embed) {
            keep_sd_in_backing = true;
            const sc_u16: []const u16 = if (sc.meta.dtype == .f16)
                @as([*]const u16, @ptrCast(@alignCast(sc.bytes.ptr)))[0 .. sc.bytes.len / 2]
            else blk_sc: {
                const conv = try convertStToF16Bytes(allocator, sc);
                errdefer allocator.free(conv);
                try backing.owned_slices.append(allocator, conv);
                break :blk_sc @as([*]const u16, @ptrCast(@alignCast(conv.ptr)))[0 .. conv.len / 2];
            };
            const off_u16: []const u16 = if (off.meta.dtype == .f16)
                @as([*]const u16, @ptrCast(@alignCast(off.bytes.ptr)))[0 .. off.bytes.len / 2]
            else blk_off: {
                const conv = try convertStToF16Bytes(allocator, off);
                errdefer allocator.free(conv);
                try backing.owned_slices.append(allocator, conv);
                break :blk_off @as([*]const u16, @ptrCast(@alignCast(conv.ptr)))[0 .. conv.len / 2];
            };
            break :blk_fq4 .{ .host_fq4 = .{
                .packed_u8 = pk.bytes,
                .scale_f16 = sc_u16,
                .offset_f16 = off_u16,
                .vocab = V,
                .hidden = H,
                .group_size = gs,
            } };
        }
        const sc_f16 = try convertStToF16Bytes(allocator, sc);
        defer allocator.free(sc_f16);
        const off_f16 = try convertStToF16Bytes(allocator, off);
        defer allocator.free(off_f16);
        const pk_va = (try arena.allocUpload(device, pk.bytes, 64)).va;
        const sc_va = (try arena.allocUpload(device, sc_f16, 64)).va;
        const off_va = (try arena.allocUpload(device, off_f16, 64)).va;
        break :blk_fq4 .{ .fq4 = .{
            .packed_va = pk_va,
            .scale_va = sc_va,
            .offset_va = off_va,
            .n_rows = V,
            .k_cols = H,
            .group_size = gs,
            .layout = abi.HIX2_FQ4_LAYOUT_ROW_MAJOR,
        } };
    } else blk_dense: {
        const wt = (try sd.getTensor(try std.fmt.bufPrint(&emb_wt_buf, "{s}.weight", .{emb_prefix}))) orelse return error.MissingEmbedTokens;
        if (use_host_embed) {
            keep_sd_in_backing = true;
            const words: []const u16 = @as([*]const u16, @ptrCast(@alignCast(wt.bytes.ptr)))[0 .. wt.bytes.len / 2];
            break :blk_dense switch (wt.meta.dtype) {
                .bf16 => .{ .host_bf16 = .{ .data = words, .vocab = V, .hidden = H } },
                .f16 => .{ .host_f16 = .{ .data = words, .vocab = V, .hidden = H } },
                else => return error.UnsupportedEmbedDtype,
            };
        }
        const f16_bytes = try convertStToF16Bytes(allocator, wt);
        defer allocator.free(f16_bytes);
        const sl = try arena.allocUpload(device, f16_bytes, 64);
        break :blk_dense .{ .f16 = sl.va };
    };

    const head_prefix: []const u8 = if ((try sd.getTensor("lm_head.hi2v7blob")) != null or
        (try sd.getTensor("lm_head.weight_packed")) != null or
        (try sd.getTensor("lm_head.weight")) != null)
        "lm_head"
    else if ((try sd.getTensor("model.language_model.lm_head.hi2v7blob")) != null or
        (try sd.getTensor("model.language_model.lm_head.weight_packed")) != null or
        (try sd.getTensor("model.language_model.lm_head.weight")) != null)
        "model.language_model.lm_head"
    else
        emb_prefix;
    const is_tp = tp.tp_world > 1;
    const hd = mc.head_dim;
    const lm_head: types.Mat = if (stage.has_head)
        try loadStMat(
            allocator,
            device,
            arena,
            &sd,
            head_prefix,
            V,
            H,
            gs,
            if (is_tp) .{ .row = .{ .row_off = tp.vocab_start, .row_count = tp.vocab_loc } } else .none,
        )
    else
        .{ .f16 = .{ .va = 0, .rows = 0, .cols = 0 } };

    const final_norm_va: u64 = if (stage.has_head) blk_fn: {
        const fn_name = try findStPrefix(&sd, &.{
            "model.language_model.norm.weight",
            "model.norm.weight",
            "norm.weight",
        });
        const fn_res = (try sd.getTensor(fn_name)).?;
        break :blk_fn try uploadNormVecF32(allocator, device, arena, fn_res.bytes, fn_res.meta.dtype, H, false);
    } else 0;

    const layers = try allocator.alloc(types.LayerWeights, stage.layerCount());
    errdefer allocator.free(layers);

    var has_fq4 = (stage.has_head and lm_head == .fq4) or (stage.has_embed and embed == .fq4);
    var has_hi2v7 = (stage.has_head and lm_head == .hi2v7);
    for (0..stage.layerCount()) |local_li| {
        const li: usize = @intCast(stage.layer_start + @as(u32, @intCast(local_li)));
        var nb: [256]u8 = undefined;
        const in_res = (try sd.getTensor(try std.fmt.bufPrint(&nb, "{s}{d}.input_layernorm.weight", .{ layer_prefix, li }))) orelse return error.MissingNorm;
        const pa_res = (try sd.getTensor(try std.fmt.bufPrint(&nb, "{s}{d}.post_attention_layernorm.weight", .{ layer_prefix, li }))) orelse return error.MissingNorm;
        const pre_ffn_res = (try sd.getTensor(try std.fmt.bufPrint(&nb, "{s}{d}.pre_feedforward_layernorm.weight", .{ layer_prefix, li }))) orelse return error.MissingNorm;
        const post_ffn_res = (try sd.getTensor(try std.fmt.bufPrint(&nb, "{s}{d}.post_feedforward_layernorm.weight", .{ layer_prefix, li }))) orelse return error.MissingNorm;

        const qn_opt = try sd.getTensor(try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.q_norm.weight", .{ layer_prefix, li }));
        const kn_opt = try sd.getTensor(try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.k_norm.weight", .{ layer_prefix, li }));

        const q_shard: Hi2V7ShardSpec = if (is_tp) .{ .row = .{ .row_off = tp.q_head_start * hd, .row_count = tp.q_heads_loc * hd } } else .none;
        const kv_shard: Hi2V7ShardSpec = if (is_tp) .{ .row = .{ .row_off = tp.kv_head_start * hd, .row_count = tp.kv_heads_loc * hd } } else .none;
        const o_shard: Hi2V7ShardSpec = if (is_tp) .{ .col = .{ .col_off = tp.q_head_start * hd, .col_count = tp.q_heads_loc * hd } } else .none;
        const i_row_shard: Hi2V7ShardSpec = if (is_tp) .{ .row = .{ .row_off = tp.inter_start, .row_count = tp.inter_loc } } else .none;
        const i_col_shard: Hi2V7ShardSpec = if (is_tp) .{ .col = .{ .col_off = tp.inter_start, .col_count = tp.inter_loc } } else .none;

        const q_proj = try loadStMat(allocator, device, arena, &sd, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.q_proj", .{ layer_prefix, li }), Q_rows, H, gs, q_shard);
        const k_proj = try loadStMat(allocator, device, arena, &sd, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.k_proj", .{ layer_prefix, li }), KV_rows, H, gs, kv_shard);
        const v_proj = try loadStMat(allocator, device, arena, &sd, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.v_proj", .{ layer_prefix, li }), KV_rows, H, gs, kv_shard);
        const gate_proj = try loadStMat(allocator, device, arena, &sd, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.gate_proj", .{ layer_prefix, li }), Q_rows, H, gs, q_shard);
        const o_proj = try loadStMat(allocator, device, arena, &sd, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.o_proj", .{ layer_prefix, li }), H, Q_rows, gs, o_shard);
        const mlp_gate = try loadStMat(allocator, device, arena, &sd, try std.fmt.bufPrint(&nb, "{s}{d}.mlp.gate_proj", .{ layer_prefix, li }), I, H, gs, i_row_shard);
        const mlp_up = try loadStMat(allocator, device, arena, &sd, try std.fmt.bufPrint(&nb, "{s}{d}.mlp.up_proj", .{ layer_prefix, li }), I, H, gs, i_row_shard);
        const mlp_down = try loadStMat(allocator, device, arena, &sd, try std.fmt.bufPrint(&nb, "{s}{d}.mlp.down_proj", .{ layer_prefix, li }), H, I, gs, i_col_shard);

        for ([_]types.Mat{ q_proj, k_proj, v_proj, gate_proj, o_proj, mlp_gate, mlp_up, mlp_down }) |m| {
            if (m == .fq4) has_fq4 = true;
            if (m == .hi2v7) has_hi2v7 = true;
        }

        const is_swa = mc.isSlidingLayer(@intCast(li));
        layers[local_li] = .{
            .input_norm_va = try uploadNormVecF32(allocator, device, arena, in_res.bytes, in_res.meta.dtype, H, true),
            .post_attn_norm_va = try uploadNormVecF32(allocator, device, arena, pa_res.bytes, pa_res.meta.dtype, H, true),
            .pre_ffn_norm_va = try uploadNormVecF32(allocator, device, arena, pre_ffn_res.bytes, pre_ffn_res.meta.dtype, H, true),
            .post_ffn_norm_va = try uploadNormVecF32(allocator, device, arena, post_ffn_res.bytes, post_ffn_res.meta.dtype, H, true),
            .q_norm_va = if (qn_opt) |qn| try uploadNormVecF32(allocator, device, arena, qn.bytes, qn.meta.dtype, mc.head_dim, true) else 0,
            .k_norm_va = if (kn_opt) |kn| try uploadNormVecF32(allocator, device, arena, kn.bytes, kn.meta.dtype, mc.head_dim, true) else 0,
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .gate_proj = gate_proj,
            .o_proj = o_proj,
            .mlp_gate = mlp_gate,
            .mlp_up = mlp_up,
            .mlp_down = mlp_down,
            .is_sliding = is_swa,
            .window_size = if (is_swa) mc.sliding_window_size else 0,
            .kv_ring_slots = if (is_swa) types.slidingRingSlots(mc.sliding_window_size) else 0,
            .rope_theta = mc.glimmerLayerRopeTheta(@intCast(li)),
        };
    }

    if (keep_sd_in_backing) {
        backing.sf_dir = sd;
        transferred_sd = true;
    } else {
        sd.deinit();
        transferred_sd = true;
    }

    return .{
        .allocator = allocator,
        .format = .safetensors_dir,
        .mc = mc,
        .embed = embed,
        .lm_head = lm_head,
        .final_norm_va = final_norm_va,
        .layers = layers,
        .has_fq4 = has_fq4,
        .has_fitq = false,
        .has_fitq2 = false,
        .has_hi2v7 = has_hi2v7,
        .has_ggml = false,
        .stage = stage,
        .tp = tp,
        .host_backing = backing,
    };
}

const fitqCodeToAbi = fitq_loader_common.fitq1CodeToAbiId;

fn uploadFitqNormF32(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    ff: *const fitq.FitqFile,
    name: []const u8,
    expected_len: usize,
    add_unit_offset: bool,
) !u64 {
    const vals = try ff.decodeExactToF32(allocator, name);
    defer allocator.free(vals);
    if (vals.len != expected_len) return error.ShapeMismatch;
    if (add_unit_offset) {
        for (vals) |*v| v.* += 1.0;
    }
    const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(vals), 64);
    return sl.va;
}

fn uploadFitqMat(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    ff: *const fitq.FitqFile,
    name: []const u8,
    exp_rows: u32,
    exp_cols: u32,
) !types.Mat {
    const rec = try ff.requireRecord(name);
    if (rec.shape.len != 2 or rec.shape[0] != exp_rows or rec.shape[1] != exp_cols) {
        return error.InvalidFitqShape;
    }
    switch (rec.payload) {
        .@"packed" => |p| {
            const q_sl = try arena.allocUpload(device, ff.partBytes(p.streams), 64);
            const scale_u16 = try ff.partU16Slice(p.s_row);
            const eff = try allocator.alloc(f32, exp_rows);
            defer allocator.free(eff);
            for (0..exp_rows) |r| {
                const s: f16 = @bitCast(scale_u16[r]);
                eff[r] = p.unit * @as(f32, @floatCast(s));
            }
            const eff_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(eff), 64);
            var sign_in_va: u64 = 0;
            if (p.rot_in > 1) {
                const sign_name = p.sign_in orelse return error.MissingFitqSigns;
                const sg_rec = try ff.requireRecord(sign_name);
                if (sg_rec.payload != .signs) return error.InvalidFitqSigns;
                const sl = try arena.allocUpload(device, ff.partBytes(sg_rec.payload.signs.bits), 64);
                sign_in_va = sl.va;
            }
            var out_signs_va: u64 = 0;
            if (p.rot_out > 1) {
                const os_span = p.out_signs orelse return error.MissingFitqOutSigns;
                const sl = try arena.allocUpload(device, ff.partBytes(os_span), 64);
                out_signs_va = sl.va;
            }
            const desc = abi.Hix2FitqDesc{
                .qdata_va = q_sl.va,
                .eff_scale_va = eff_sl.va,
                .sign_in_va = sign_in_va,
                .out_signs_va = out_signs_va,
                .r_total = exp_rows,
                .k_cols = exp_cols,
                .code = fitqCodeToAbi(p.code),
                .rot_in = p.rot_in,
                .rot_out = p.rot_out,
                .flags = 0,
                .pad = .{ 0, 0 },
            };
            const d_sl = try arena.allocUpload(device, std.mem.asBytes(&desc), 64);
            return .{ .fitq = .{ .desc = desc, .desc_va = d_sl.va } };
        },
        .plain8 => |pl| {
            const q_sl = try arena.allocUpload(device, ff.partBytes(pl.u8_part), 64);
            const scale_u16 = try ff.partU16Slice(pl.s_row);
            const eff = try allocator.alloc(f32, exp_rows);
            defer allocator.free(eff);
            for (0..exp_rows) |r| {
                const s: f16 = @bitCast(scale_u16[r]);
                eff[r] = @floatCast(s);
            }
            const eff_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(eff), 64);
            var sign_in_va: u64 = 0;
            if (pl.rot_in > 1) {
                const sign_name = pl.sign_in orelse return error.MissingFitqSigns;
                const sg_rec = try ff.requireRecord(sign_name);
                if (sg_rec.payload != .signs) return error.InvalidFitqSigns;
                const sl = try arena.allocUpload(device, ff.partBytes(sg_rec.payload.signs.bits), 64);
                sign_in_va = sl.va;
            }
            var out_signs_va: u64 = 0;
            if (pl.rot_out > 1) {
                const os_span = pl.out_signs orelse return error.MissingFitqOutSigns;
                const sl = try arena.allocUpload(device, ff.partBytes(os_span), 64);
                out_signs_va = sl.va;
            }
            const desc = abi.Hix2FitqDesc{
                .qdata_va = q_sl.va,
                .eff_scale_va = eff_sl.va,
                .sign_in_va = sign_in_va,
                .out_signs_va = out_signs_va,
                .r_total = exp_rows,
                .k_cols = exp_cols,
                .code = abi.HIX2_FITQ_CODE_PLAIN8,
                .rot_in = pl.rot_in,
                .rot_out = pl.rot_out,
                .flags = 0,
                .pad = .{ 0, 0 },
            };
            const d_sl = try arena.allocUpload(device, std.mem.asBytes(&desc), 64);
            return .{ .fitq = .{ .desc = desc, .desc_va = d_sl.va } };
        },
        .exact => {
            const vals = try ff.decodeExactToF32(allocator, name);
            defer allocator.free(vals);
            const f16_u16 = try allocator.alloc(u16, vals.len);
            defer allocator.free(f16_u16);
            for (vals, 0..) |v, i| f16_u16[i] = @bitCast(@as(f16, @floatCast(v)));
            const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(f16_u16), 64);
            return .{ .f16 = .{ .va = sl.va, .rows = exp_rows, .cols = exp_cols } };
        },
        else => return error.UnsupportedFitqTensorKind,
    }
}

const findFitqRecordName = fitq_loader_common.findFirstFitq1RecordName;

fn loadFromFitq(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    arena: *Arena,
    fitq_path: []const u8,
    host_embed_opt: ?bool,
    stage_opt: ?pp_plan.StageSlice,
) !Weights {
    var ff = try fitq.FitqFile.open(allocator, io, fitq_path, .{});
    var transferred_ff = false;
    errdefer if (!transferred_ff) ff.deinit();
    var keep_ff_in_backing = false;

    const mc = try resolveFitqModelConfig(allocator, io, fitq_path, &ff);
    const stage = stage_opt orelse pp_plan.StageSlice.fullModel(mc.num_hidden_layers);
    try stage.validate(mc.num_hidden_layers);

    var backing = HostBacking{};
    errdefer backing.deinit(allocator);

    const H = mc.hidden_size;
    const I = mc.intermediate_size;
    const Q_rows = mc.num_attention_heads * mc.head_dim;
    const KV_rows = mc.num_key_value_heads * mc.head_dim;
    const V = mc.vocab_size;

    const emb_name = try findFitqRecordName(&ff, &.{
        ff.names.embedding,
        "model.language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "embed_tokens.weight",
    });
    const emb_rec = try ff.requireRecord(emb_name);
    const emb_bytes_est: u64 = @as(u64, V) * H * 2;
    const use_host_embed = host_embed_opt orelse (emb_bytes_est > 1280 * 1024 * 1024);

    const embed: types.EmbedStorage = if (!stage.has_embed)
        .{ .none = {} }
    else switch (emb_rec.payload) {
        .exact => |ex| blk_ex: {
            const raw = ff.partBytes(ex.data);
            if (use_host_embed and (ex.dtype == .BF16 or ex.dtype == .F16)) {
                keep_ff_in_backing = true;
                const words: []const u16 = @as([*]const u16, @ptrCast(@alignCast(raw.ptr)))[0 .. raw.len / 2];
                break :blk_ex if (ex.dtype == .BF16)
                    .{ .host_bf16 = .{ .data = words, .vocab = V, .hidden = H } }
                else
                    .{ .host_f16 = .{ .data = words, .vocab = V, .hidden = H } };
            }
            const vals = try ff.decodeExactToF32(allocator, emb_name);
            defer allocator.free(vals);
            const f16_u16 = try allocator.alloc(u16, vals.len);
            if (use_host_embed) {
                const raw_owned = try allocator.alignedAlloc(u8, .fromByteUnits(64), f16_u16.len * 2);
                const out_words: [*]u16 = @ptrCast(@alignCast(raw_owned.ptr));
                for (vals, 0..) |v, i| out_words[i] = @bitCast(@as(f16, @floatCast(v)));
                allocator.free(f16_u16);
                try backing.owned_slices.append(allocator, raw_owned);
                break :blk_ex .{ .host_f16 = .{ .data = out_words[0..vals.len], .vocab = V, .hidden = H } };
            }
            defer allocator.free(f16_u16);
            for (vals, 0..) |v, i| f16_u16[i] = @bitCast(@as(f16, @floatCast(v)));
            const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(f16_u16), 64);
            break :blk_ex .{ .f16 = sl.va };
        },
        .int8row => |ir| blk_i8: {
            const q_bytes = ff.partBytes(ir.u8_part);
            const sc_bytes = ff.partBytes(ir.scale);
            const sc_f32 = try allocator.alignedAlloc(u8, .fromByteUnits(64), @as(usize, V) * 4);
            const sc_dst: [*]f32 = @ptrCast(@alignCast(sc_f32.ptr));
            const sc_u16: []const u16 = @as([*]const u16, @ptrCast(@alignCast(sc_bytes.ptr)))[0 .. sc_bytes.len / 2];
            for (0..V) |r| {
                const h: f16 = @bitCast(sc_u16[r]);
                sc_dst[r] = @floatCast(h);
            }
            if (use_host_embed) {
                keep_ff_in_backing = true;
                try backing.owned_slices.append(allocator, sc_f32);
                const q_i8: []const i8 = @as([*]const i8, @ptrCast(q_bytes.ptr))[0..q_bytes.len];
                break :blk_i8 .{ .host_int8row = .{ .q = q_i8, .scales = sc_dst[0..V], .vocab = V, .hidden = H } };
            }
            defer allocator.free(sc_f32);
            const q_i8: []const i8 = @as([*]const i8, @ptrCast(q_bytes.ptr))[0..q_bytes.len];
            const f16_u16 = try allocator.alloc(u16, @as(usize, V) * H);
            defer allocator.free(f16_u16);
            for (0..V) |r| {
                const s = sc_dst[r];
                const row_off = r * H;
                for (0..H) |c| {
                    f16_u16[row_off + c] = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(q_i8[row_off + c])) * s)));
                }
            }
            const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(f16_u16), 64);
            break :blk_i8 .{ .f16 = sl.va };
        },
        .@"packed", .plain8 => blk_dec: {
            const vals = try ff.decodeMatrixToF32(allocator, emb_name);
            defer allocator.free(vals);
            if (use_host_embed) {
                const raw_owned = try allocator.alignedAlloc(u8, .fromByteUnits(64), vals.len * 2);
                const out_words: [*]u16 = @ptrCast(@alignCast(raw_owned.ptr));
                for (vals, 0..) |v, i| out_words[i] = @bitCast(@as(f16, @floatCast(v)));
                try backing.owned_slices.append(allocator, raw_owned);
                break :blk_dec .{ .host_f16 = .{ .data = out_words[0..vals.len], .vocab = V, .hidden = H } };
            }
            const f16_u16 = try allocator.alloc(u16, vals.len);
            defer allocator.free(f16_u16);
            for (vals, 0..) |v, i| f16_u16[i] = @bitCast(@as(f16, @floatCast(v)));
            const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(f16_u16), 64);
            break :blk_dec .{ .f16 = sl.va };
        },
        else => return error.UnsupportedFitqEmbedKind,
    };

    const head_name = try findFitqRecordName(&ff, &.{
        ff.names.head,
        "lm_head.weight",
        "model.language_model.lm_head.weight",
        emb_name,
    });
    const lm_head: types.Mat = if (stage.has_head)
        try uploadFitqMat(allocator, device, arena, &ff, head_name, V, H)
    else
        .{ .f16 = .{ .va = 0, .rows = 0, .cols = 0 } };

    const final_norm_va: u64 = if (stage.has_head) blk_fn: {
        const fn_name = try findFitqRecordName(&ff, &.{
            "model.language_model.norm.weight",
            "model.norm.weight",
            "norm.weight",
        });
        break :blk_fn try uploadFitqNormF32(allocator, device, arena, &ff, fn_name, H, false);
    } else 0;

    var probe_buf: [128]u8 = undefined;
    const layer_prefix: []const u8 = if (ff.getRecord(try std.fmt.bufPrint(&probe_buf, "{s}0.input_layernorm.weight", .{ff.names.layers})) != null)
        ff.names.layers
    else if (ff.getRecord("model.language_model.layers.0.input_layernorm.weight") != null)
        "model.language_model.layers."
    else
        "model.layers.";

    const layers = try allocator.alloc(types.LayerWeights, stage.layerCount());
    errdefer allocator.free(layers);

    var has_fitq = (stage.has_head and lm_head == .fitq);
    for (0..stage.layerCount()) |local_li| {
        const li: usize = @intCast(stage.layer_start + @as(u32, @intCast(local_li)));
        var nb: [256]u8 = undefined;
        const in_norm = try uploadFitqNormF32(allocator, device, arena, &ff, try std.fmt.bufPrint(&nb, "{s}{d}.input_layernorm.weight", .{ layer_prefix, li }), H, true);
        const pa_norm = try uploadFitqNormF32(allocator, device, arena, &ff, try std.fmt.bufPrint(&nb, "{s}{d}.post_attention_layernorm.weight", .{ layer_prefix, li }), H, true);
        const pre_ffn_norm = try uploadFitqNormF32(allocator, device, arena, &ff, try std.fmt.bufPrint(&nb, "{s}{d}.pre_feedforward_layernorm.weight", .{ layer_prefix, li }), H, true);
        const post_ffn_norm = try uploadFitqNormF32(allocator, device, arena, &ff, try std.fmt.bufPrint(&nb, "{s}{d}.post_feedforward_layernorm.weight", .{ layer_prefix, li }), H, true);

        var qn_buf: [256]u8 = undefined;
        var kn_buf: [256]u8 = undefined;
        const qn_name = try std.fmt.bufPrint(&qn_buf, "{s}{d}.self_attn.q_norm.weight", .{ layer_prefix, li });
        const kn_name = try std.fmt.bufPrint(&kn_buf, "{s}{d}.self_attn.k_norm.weight", .{ layer_prefix, li });
        const qn_va: u64 = if (ff.getRecord(qn_name) != null)
            try uploadFitqNormF32(allocator, device, arena, &ff, qn_name, mc.head_dim, true)
        else
            0;
        const kn_va: u64 = if (ff.getRecord(kn_name) != null)
            try uploadFitqNormF32(allocator, device, arena, &ff, kn_name, mc.head_dim, true)
        else
            0;

        const q_proj = try uploadFitqMat(allocator, device, arena, &ff, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.q_proj.weight", .{ layer_prefix, li }), Q_rows, H);
        const k_proj = try uploadFitqMat(allocator, device, arena, &ff, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.k_proj.weight", .{ layer_prefix, li }), KV_rows, H);
        const v_proj = try uploadFitqMat(allocator, device, arena, &ff, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.v_proj.weight", .{ layer_prefix, li }), KV_rows, H);
        const gate_proj = try uploadFitqMat(allocator, device, arena, &ff, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.gate_proj.weight", .{ layer_prefix, li }), Q_rows, H);
        const o_proj = try uploadFitqMat(allocator, device, arena, &ff, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.o_proj.weight", .{ layer_prefix, li }), H, Q_rows);
        const mlp_gate = try uploadFitqMat(allocator, device, arena, &ff, try std.fmt.bufPrint(&nb, "{s}{d}.mlp.gate_proj.weight", .{ layer_prefix, li }), I, H);
        const mlp_up = try uploadFitqMat(allocator, device, arena, &ff, try std.fmt.bufPrint(&nb, "{s}{d}.mlp.up_proj.weight", .{ layer_prefix, li }), I, H);
        const mlp_down = try uploadFitqMat(allocator, device, arena, &ff, try std.fmt.bufPrint(&nb, "{s}{d}.mlp.down_proj.weight", .{ layer_prefix, li }), H, I);

        for ([_]types.Mat{ q_proj, k_proj, v_proj, gate_proj, o_proj, mlp_gate, mlp_up, mlp_down }) |m| {
            if (m == .fitq) has_fitq = true;
        }

        const is_swa = mc.isSlidingLayer(@intCast(li));
        layers[local_li] = .{
            .input_norm_va = in_norm,
            .post_attn_norm_va = pa_norm,
            .pre_ffn_norm_va = pre_ffn_norm,
            .post_ffn_norm_va = post_ffn_norm,
            .q_norm_va = qn_va,
            .k_norm_va = kn_va,
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .gate_proj = gate_proj,
            .o_proj = o_proj,
            .mlp_gate = mlp_gate,
            .mlp_up = mlp_up,
            .mlp_down = mlp_down,
            .is_sliding = is_swa,
            .window_size = if (is_swa) mc.sliding_window_size else 0,
            .kv_ring_slots = if (is_swa) types.slidingRingSlots(mc.sliding_window_size) else 0,
            .rope_theta = mc.glimmerLayerRopeTheta(@intCast(li)),
        };
    }

    if (keep_ff_in_backing) {
        backing.fitq_file = ff;
        transferred_ff = true;
    } else {
        ff.deinit();
        transferred_ff = true;
    }

    return .{
        .allocator = allocator,
        .format = .fitq_file,
        .mc = mc,
        .embed = embed,
        .lm_head = lm_head,
        .final_norm_va = final_norm_va,
        .layers = layers,
        .has_fq4 = false,
        .has_fitq = has_fitq,
        .has_fitq2 = false,
        .has_hi2v7 = false,
        .has_ggml = false,
        .stage = stage,
        .tp = types.GlimmerTpPlan.initSingle(&mc),
        .host_backing = backing,
    };
}

// ---------------------------------------------------------------------------
// FITQ 2.0 sharded directory loader (Muse-Glimmer-1.5-30B-FITQ2-K6, etc.)
// ---------------------------------------------------------------------------

pub fn resolveFitq2ModelConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
) !model_config.ModelConfig {
    var mc = (try model_config.loadFromDir(allocator, io, dir_path)) orelse return error.MissingConfigJson;
    if (mc.arch != .muse_glimmer) return error.UnsupportedModelArchitecture;
    mc.quant_format = .fitq;
    mc.quant_version = 2;
    return mc;
}

const findFitq2RecordName = fitq_loader_common.findFirstRecordName;
const decodeFitq2ExactToF32 = fitq_loader_common.decodeExactDataToF32Alloc;

fn uploadFitq2NormF32(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    idx: fitq2.Index,
    name: []const u8,
    expected_len: usize,
    add_unit_offset: bool,
) !u64 {
    const rec = try idx.lookup(name, null);
    if (rec.kind != .exact) return error.UnsupportedFitqTensorKind;
    const dtype = rec.dtype orelse return error.UnsupportedNormDtype;
    const vals = try decodeFitq2ExactToF32(allocator, dtype, rec.parts.data, expected_len);
    defer allocator.free(vals);
    if (add_unit_offset) {
        for (vals) |*v| v.* += 1.0;
    }
    const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(vals), 64);
    return sl.va;
}

fn uploadFitq2Mat(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    src: *const fitq_loader_common.Fitq2Source,
    sign_in_cache: *fitq_loader_common.SignCache,
    name: []const u8,
    exp_rows: u32,
    exp_cols: u32,
) !types.Mat {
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
            return .{ .fitq = .{ .desc = desc, .desc_va = d_sl.va } };
        },
        .exact => {
            const dtype = rec.dtype orelse return error.UnsupportedDtype;
            const elems = @as(usize, exp_rows) * exp_cols;
            const vals = try decodeFitq2ExactToF32(allocator, dtype, rec.parts.data, elems);
            defer allocator.free(vals);
            const f16_u16 = try allocator.alloc(u16, elems);
            defer allocator.free(f16_u16);
            for (vals, 0..) |v, i| f16_u16[i] = @bitCast(@as(f16, @floatCast(v)));
            const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(f16_u16), 64);
            return .{ .f16 = .{ .va = sl.va, .rows = exp_rows, .cols = exp_cols } };
        },
        else => return error.UnsupportedFitqTensorKind,
    }
}

fn estimateFitq2RecordVram(rec: *const fitq2.Record) u64 {
    return switch (rec.kind) {
        .@"packed", .plain8 => fitq_loader_common.headerRecordBytes(rec) + 512,
        .int8row => @as(u64, rec.shape[0]) * @as(u64, rec.shape[1]) + @as(u64, rec.shape[0]) * 4 + 512,
        .exact => blk: {
            var elems: u64 = 1;
            for (rec.shapeSlice()) |d| elems *= @intCast(d);
            // Match uploaded runtime representation: 2D exact matrices (including F8_E4M3/F8_E5M2)
            // expand to F16 in uploadFitq2Mat; 1D exact norm vectors expand to F32 in uploadFitq2NormF32.
            const bsz: u64 = if (rec.rank == 2)
                2
            else if (rec.rank == 1)
                4
            else if (rec.dtype) |dt|
                dt.byteSize()
            else
                0;
            break :blk elems * bsz + 256;
        },
        .signs => fitq_loader_common.headerRecordBytes(rec) + 128,
        else => 0,
    };
}

fn estimateFitq2DirVramForStage(
    allocator: std.mem.Allocator,
    head: *const fitq2.Head,
    mc: *const model_config.ModelConfig,
    stage: pp_plan.StageSlice,
) !StDirEst {
    const idx = head.index();
    const names_node = head.meta.get("names");
    const emb_hint = if (names_node) |nm| (if (nm.get("embedding")) |v| v.string() else null) else null;
    const head_hint = if (names_node) |nm| (if (nm.get("head")) |v| v.string() else null) else null;
    const emb_name = findFitq2RecordName(idx, &.{
        emb_hint,
        "model.language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "embed_tokens.weight",
    }) catch null;
    const head_name = findFitq2RecordName(idx, &.{
        head_hint,
        "lm_head.weight",
        "model.language_model.lm_head.weight",
        emb_name,
    }) catch null;
    const fn_name = findFitq2RecordName(idx, &.{
        "model.language_model.norm.weight",
        "model.norm.weight",
        "norm.weight",
    }) catch null;
    const f2_spec = pp_plan.StageEntrySpec{
        .embed_prefixes = &.{},
        .head_prefixes = &.{},
        .layer_prefixes = &.{ "model.language_model.layers.", "model.layers.", "layers." },
    };

    var seen_signs = std.StringHashMap(void).init(allocator);
    defer seen_signs.deinit();

    var non_emb_bytes: u64 = 0;
    var emb_bytes: u64 = if (stage.has_embed) @as(u64, mc.vocab_size) * mc.hidden_size * 2 else 0;
    for (head.records) |*rec| {
        if (rec.kind == .signs) {
            if (!seen_signs.contains(rec.name)) {
                try seen_signs.put(rec.name, {});
                non_emb_bytes += estimateFitq2RecordVram(rec);
            }
            continue;
        }
        const is_emb = (emb_name != null and std.mem.eql(u8, rec.name, emb_name.?));
        const is_head = (head_name != null and std.mem.eql(u8, rec.name, head_name.?));
        const is_fn = (fn_name != null and std.mem.eql(u8, rec.name, fn_name.?));
        if (is_emb) {
            if (stage.has_embed) emb_bytes = @as(u64, mc.vocab_size) * mc.hidden_size * 2;
            if (!is_head or !stage.has_head) continue;
        } else if ((is_head or is_fn) and !stage.has_head) {
            continue;
        } else if (!pp_plan.entryBelongsToStage(rec.name, stage, f2_spec)) {
            continue;
        }
        if (std.mem.eql(u8, rec.role, "vision") or std.mem.eql(u8, rec.role, "table") or
            std.mem.eql(u8, rec.role, "mtp") or std.mem.eql(u8, rec.role, "drafter"))
        {
            continue;
        }
        non_emb_bytes += estimateFitq2RecordVram(rec);
    }

    const host_embed_bytes = non_emb_bytes + 64 * 1024 * 1024;
    return .{
        .host_embed_bytes = host_embed_bytes,
        .dev_embed_bytes = host_embed_bytes + emb_bytes,
        .embed_bytes = emb_bytes,
        .has_fq4 = false,
    };
}

fn loadFromFitq2(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    arena: *Arena,
    fitq2_path: []const u8,
    host_embed_opt: ?bool,
    stage_opt: ?pp_plan.StageSlice,
) !Weights {
    const opened = try fitq_loader_common.openFitq2ContainerAndConfigEx(allocator, io, fitq2_path, .muse_glimmer, !fitq_loader_common.skipVerifySha256Env(), true);
    var c = opened.c;
    const mc = opened.mc;
    const stage = stage_opt orelse pp_plan.StageSlice.fullModel(mc.num_hidden_layers);
    try stage.validate(mc.num_hidden_layers);
    const dir_path = opened.dir_path;
    var transferred_fc = false;
    errdefer if (!transferred_fc) c.close();
    var keep_fc_in_backing = false;

    const idx = c.index();
    const src = fitq_loader_common.Fitq2Source{ .head = &c.head, .c_opt = &c, .dir_path = dir_path };
    var backing = HostBacking{};
    errdefer backing.deinit(allocator);

    var sign_in_cache = fitq_loader_common.SignCache.init(allocator);
    defer sign_in_cache.deinit();

    const H = mc.hidden_size;
    const I = mc.intermediate_size;
    const Q_rows = mc.num_attention_heads * mc.head_dim;
    const KV_rows = mc.num_key_value_heads * mc.head_dim;
    const V = mc.vocab_size;

    const names_node = c.head.meta.get("names");
    const emb_hint = if (names_node) |nm| (if (nm.get("embedding")) |v| v.string() else null) else null;
    const head_hint = if (names_node) |nm| (if (nm.get("head")) |v| v.string() else null) else null;
    const layers_hint = if (names_node) |nm| (if (nm.get("layers")) |v| v.string() else null) else null;

    const emb_name = try findFitq2RecordName(idx, &.{
        emb_hint,
        "model.language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "embed_tokens.weight",
    });
    const emb_rec = try idx.lookup(emb_name, null);
    if (emb_rec.rank != 2 or emb_rec.shape[0] != V or emb_rec.shape[1] != H) return error.InvalidFitqShape;
    const emb_bytes_est: u64 = @as(u64, V) * H * 2;
    const use_host_embed = host_embed_opt orelse (emb_bytes_est > 1280 * 1024 * 1024);

    const embed: types.EmbedStorage = if (!stage.has_embed)
        .{ .none = {} }
    else switch (emb_rec.kind) {
        .exact => blk_ex: {
            const dtype = emb_rec.dtype orelse return error.UnsupportedEmbedDtype;
            const raw = emb_rec.parts.data;
            if (use_host_embed and (dtype == .BF16 or dtype == .F16)) {
                keep_fc_in_backing = true;
                const words: []const u16 = @as([*]const u16, @ptrCast(@alignCast(raw.ptr)))[0 .. raw.len / 2];
                break :blk_ex if (dtype == .BF16)
                    .{ .host_bf16 = .{ .data = words, .vocab = V, .hidden = H } }
                else
                    .{ .host_f16 = .{ .data = words, .vocab = V, .hidden = H } };
            }
            const vals = try decodeFitq2ExactToF32(allocator, dtype, raw, @as(usize, V) * H);
            defer allocator.free(vals);
            if (use_host_embed) {
                const raw_owned = try allocator.alignedAlloc(u8, .fromByteUnits(64), vals.len * 2);
                const out_words: [*]u16 = @ptrCast(@alignCast(raw_owned.ptr));
                for (vals, 0..) |v, i| out_words[i] = @bitCast(@as(f16, @floatCast(v)));
                try backing.owned_slices.append(allocator, raw_owned);
                break :blk_ex .{ .host_f16 = .{ .data = out_words[0..vals.len], .vocab = V, .hidden = H } };
            }
            const f16_u16 = try allocator.alloc(u16, vals.len);
            defer allocator.free(f16_u16);
            for (vals, 0..) |v, i| f16_u16[i] = @bitCast(@as(f16, @floatCast(v)));
            const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(f16_u16), 64);
            break :blk_ex .{ .f16 = sl.va };
        },
        .int8row => blk_i8: {
            const q_bytes = emb_rec.parts.u8;
            const sc_bytes = emb_rec.parts.scale;
            const scale_is_f32 = if (sc_bytes.len == @as(usize, V) * 4)
                true
            else if (sc_bytes.len == @as(usize, V) * 2)
                false
            else
                return error.InvalidFitqShape;
            const sc_f32 = try allocator.alignedAlloc(u8, .fromByteUnits(64), @as(usize, V) * 4);
            const sc_dst: [*]f32 = @ptrCast(@alignCast(sc_f32.ptr));
            for (0..V) |r| {
                sc_dst[r] = if (scale_is_f32)
                    @bitCast(std.mem.readInt(u32, sc_bytes[r * 4 ..][0..4], .little))
                else
                    fitq.f16ToF32(std.mem.readInt(u16, sc_bytes[r * 2 ..][0..2], .little));
            }
            if (use_host_embed) {
                try backing.owned_slices.append(allocator, sc_f32);
                const q_owned = try allocator.alignedAlloc(u8, .fromByteUnits(64), q_bytes.len);
                const q_i8_dst: [*]i8 = @ptrCast(q_owned.ptr);
                // FITQ 2.0 int8row stores biased u8 (q = u - 128); convert to signed i8 for host_int8row.
                for (q_bytes, 0..) |uv, i| q_i8_dst[i] = @intCast(@as(i32, uv) - 128);
                try backing.owned_slices.append(allocator, q_owned);
                break :blk_i8 .{ .host_int8row = .{ .q = q_i8_dst[0..q_bytes.len], .scales = sc_dst[0..V], .vocab = V, .hidden = H } };
            }
            defer allocator.free(sc_f32);
            const f16_u16 = try allocator.alloc(u16, @as(usize, V) * H);
            defer allocator.free(f16_u16);
            for (0..V) |r| {
                const s = sc_dst[r];
                const row_off = r * H;
                for (0..H) |col| {
                    const q_i: i32 = @as(i32, q_bytes[row_off + col]) - 128;
                    f16_u16[row_off + col] = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(q_i)) * s)));
                }
            }
            const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(f16_u16), 64);
            break :blk_i8 .{ .f16 = sl.va };
        },
        .@"packed", .plain8 => blk_dec: {
            const sign_bits: []const u8 = if (emb_rec.rot_in > 1) blk_sg: {
                const sname = emb_rec.sign_in orelse return error.MissingFitqSigns;
                const srec = try idx.lookup(sname, null);
                if (srec.kind != .signs) return error.InvalidFitqSigns;
                break :blk_sg srec.parts.bits;
            } else &.{};
            const elems = @as(usize, V) * H;
            const vals = try allocator.alloc(f32, elems);
            defer allocator.free(vals);
            const scratch_f64 = try allocator.alloc(f64, elems);
            defer allocator.free(scratch_f64);
            const streams_or_u8 = if (emb_rec.kind == .@"packed") emb_rec.parts.streams else emb_rec.parts.u8;
            fitq2.decodeMatrixOriginal(
                if (emb_rec.kind == .@"packed") emb_rec.code2 else null,
                streams_or_u8,
                emb_rec.parts.s_row,
                sign_bits,
                emb_rec.parts.out_signs,
                V,
                H,
                emb_rec.rot_in,
                emb_rec.rot_out,
                emb_rec.unit32(),
                vals,
                scratch_f64,
            );
            if (use_host_embed) {
                const raw_owned = try allocator.alignedAlloc(u8, .fromByteUnits(64), vals.len * 2);
                const out_words: [*]u16 = @ptrCast(@alignCast(raw_owned.ptr));
                for (vals, 0..) |v, i| out_words[i] = @bitCast(@as(f16, @floatCast(v)));
                try backing.owned_slices.append(allocator, raw_owned);
                break :blk_dec .{ .host_f16 = .{ .data = out_words[0..vals.len], .vocab = V, .hidden = H } };
            }
            const f16_u16 = try allocator.alloc(u16, vals.len);
            defer allocator.free(f16_u16);
            for (vals, 0..) |v, i| f16_u16[i] = @bitCast(@as(f16, @floatCast(v)));
            const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(f16_u16), 64);
            break :blk_dec .{ .f16 = sl.va };
        },
        else => return error.UnsupportedFitqEmbedKind,
    };

    const head_name = try findFitq2RecordName(idx, &.{
        head_hint,
        "lm_head.weight",
        "model.language_model.lm_head.weight",
        emb_name,
    });
    const lm_head: types.Mat = if (stage.has_head)
        try uploadFitq2Mat(allocator, device, arena, &src, &sign_in_cache, head_name, V, H)
    else
        .{ .f16 = .{ .va = 0, .rows = 0, .cols = 0 } };

    const final_norm_va: u64 = if (stage.has_head) blk_fn: {
        const fn_name = try findFitq2RecordName(idx, &.{
            "model.language_model.norm.weight",
            "model.norm.weight",
            "norm.weight",
        });
        break :blk_fn try uploadFitq2NormF32(allocator, device, arena, idx, fn_name, H, false);
    } else 0;

    var probe_buf: [128]u8 = undefined;
    const layer_prefix: []const u8 = if (layers_hint != null and idx.find(try std.fmt.bufPrint(&probe_buf, "{s}0.input_layernorm.weight", .{layers_hint.?})) != null)
        layers_hint.?
    else if (idx.find("model.language_model.layers.0.input_layernorm.weight") != null)
        "model.language_model.layers."
    else
        "model.layers.";

    const layers = try allocator.alloc(types.LayerWeights, stage.layerCount());
    errdefer allocator.free(layers);

    var has_fitq2 = stage.has_head and lm_head.isFitq2();
    for (0..stage.layerCount()) |local_li| {
        const li: usize = @intCast(stage.layer_start + @as(u32, @intCast(local_li)));
        var nb: [256]u8 = undefined;
        const in_norm = try uploadFitq2NormF32(allocator, device, arena, idx, try std.fmt.bufPrint(&nb, "{s}{d}.input_layernorm.weight", .{ layer_prefix, li }), H, true);
        const pa_norm = try uploadFitq2NormF32(allocator, device, arena, idx, try std.fmt.bufPrint(&nb, "{s}{d}.post_attention_layernorm.weight", .{ layer_prefix, li }), H, true);
        const pre_ffn_norm = try uploadFitq2NormF32(allocator, device, arena, idx, try std.fmt.bufPrint(&nb, "{s}{d}.pre_feedforward_layernorm.weight", .{ layer_prefix, li }), H, true);
        const post_ffn_norm = try uploadFitq2NormF32(allocator, device, arena, idx, try std.fmt.bufPrint(&nb, "{s}{d}.post_feedforward_layernorm.weight", .{ layer_prefix, li }), H, true);

        var qn_buf: [256]u8 = undefined;
        var kn_buf: [256]u8 = undefined;
        const qn_name = try std.fmt.bufPrint(&qn_buf, "{s}{d}.self_attn.q_norm.weight", .{ layer_prefix, li });
        const kn_name = try std.fmt.bufPrint(&kn_buf, "{s}{d}.self_attn.k_norm.weight", .{ layer_prefix, li });
        const qn_va: u64 = if (idx.find(qn_name) != null)
            try uploadFitq2NormF32(allocator, device, arena, idx, qn_name, mc.head_dim, true)
        else
            0;
        const kn_va: u64 = if (idx.find(kn_name) != null)
            try uploadFitq2NormF32(allocator, device, arena, idx, kn_name, mc.head_dim, true)
        else
            0;

        const q_proj = try uploadFitq2Mat(allocator, device, arena, &src, &sign_in_cache, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.q_proj.weight", .{ layer_prefix, li }), Q_rows, H);
        const k_proj = try uploadFitq2Mat(allocator, device, arena, &src, &sign_in_cache, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.k_proj.weight", .{ layer_prefix, li }), KV_rows, H);
        const v_proj = try uploadFitq2Mat(allocator, device, arena, &src, &sign_in_cache, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.v_proj.weight", .{ layer_prefix, li }), KV_rows, H);
        const gate_proj = try uploadFitq2Mat(allocator, device, arena, &src, &sign_in_cache, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.gate_proj.weight", .{ layer_prefix, li }), Q_rows, H);
        const o_proj = try uploadFitq2Mat(allocator, device, arena, &src, &sign_in_cache, try std.fmt.bufPrint(&nb, "{s}{d}.self_attn.o_proj.weight", .{ layer_prefix, li }), H, Q_rows);
        const mlp_gate = try uploadFitq2Mat(allocator, device, arena, &src, &sign_in_cache, try std.fmt.bufPrint(&nb, "{s}{d}.mlp.gate_proj.weight", .{ layer_prefix, li }), I, H);
        const mlp_up = try uploadFitq2Mat(allocator, device, arena, &src, &sign_in_cache, try std.fmt.bufPrint(&nb, "{s}{d}.mlp.up_proj.weight", .{ layer_prefix, li }), I, H);
        const mlp_down = try uploadFitq2Mat(allocator, device, arena, &src, &sign_in_cache, try std.fmt.bufPrint(&nb, "{s}{d}.mlp.down_proj.weight", .{ layer_prefix, li }), H, I);

        for ([_]types.Mat{ q_proj, k_proj, v_proj, gate_proj, o_proj, mlp_gate, mlp_up, mlp_down }) |m| {
            if (m.isFitq2()) has_fitq2 = true;
        }

        const is_swa = mc.isSlidingLayer(@intCast(li));
        layers[local_li] = .{
            .input_norm_va = in_norm,
            .post_attn_norm_va = pa_norm,
            .pre_ffn_norm_va = pre_ffn_norm,
            .post_ffn_norm_va = post_ffn_norm,
            .q_norm_va = qn_va,
            .k_norm_va = kn_va,
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .gate_proj = gate_proj,
            .o_proj = o_proj,
            .mlp_gate = mlp_gate,
            .mlp_up = mlp_up,
            .mlp_down = mlp_down,
            .is_sliding = is_swa,
            .window_size = if (is_swa) mc.sliding_window_size else 0,
            .kv_ring_slots = if (is_swa) types.slidingRingSlots(mc.sliding_window_size) else 0,
            .rope_theta = mc.glimmerLayerRopeTheta(@intCast(li)),
        };
    }

    if (keep_fc_in_backing) {
        backing.fitq2_container = c;
        transferred_fc = true;
    } else {
        c.close();
        transferred_fc = true;
    }

    return .{
        .allocator = allocator,
        .format = .fitq2_dir,
        .mc = mc,
        .embed = embed,
        .lm_head = lm_head,
        .final_norm_va = final_norm_va,
        .layers = layers,
        .has_fq4 = false,
        .has_fitq = false,
        .has_fitq2 = has_fitq2,
        .has_hi2v7 = false,
        .has_ggml = false,
        .stage = stage,
        .tp = types.GlimmerTpPlan.initSingle(&mc),
        .host_backing = backing,
    };
}

fn unpermuteInterleavedRow(lr: u32, head_dim: u32) u32 {
    if (head_dim == 0) return lr;
    const half = head_dim / 2;
    const h_base = (lr / head_dim) * head_dim;
    const in_h = lr % head_dim;
    return if (in_h < half) h_base + in_h * 2 else h_base + (in_h - half) * 2 + 1;
}

fn uploadGgufDenseToF16(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    gf: *const gguf.GgufFile,
    info: *const gguf.TensorInfo,
    unpermute_rope_hd: u32,
) !types.Mat {
    const k_cols: u32 = @intCast(info.dims[0]);
    const r_rows: u32 = @intCast(info.dims[1]);
    const n: usize = @as(usize, r_rows) * k_cols;
    const raw = gf.tensorData(info);
    if (unpermute_rope_hd != 0 and ((unpermute_rope_hd % 2) != 0 or (r_rows % unpermute_rope_hd) != 0)) {
        return error.InvalidRopeHeadDim;
    }
    switch (info.ggml_type) {
        .f16 => {
            if (unpermute_rope_hd == 0) {
                const sl = try arena.allocUpload(device, raw, 64);
                return .{ .f16 = .{ .va = sl.va, .rows = r_rows, .cols = k_cols } };
            }
            const out = try allocator.alloc(u16, n);
            defer allocator.free(out);
            const raw_u16: [*]const u16 = @ptrCast(@alignCast(raw.ptr));
            for (0..r_rows) |lr_u| {
                const sr: usize = unpermuteInterleavedRow(@intCast(lr_u), unpermute_rope_hd);
                @memcpy(out[lr_u * k_cols ..][0..k_cols], raw_u16[sr * k_cols ..][0..k_cols]);
            }
            const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(out), 64);
            return .{ .f16 = .{ .va = sl.va, .rows = r_rows, .cols = k_cols } };
        },
        .bf16 => {
            const out = try allocator.alloc(u16, n);
            defer allocator.free(out);
            for (0..r_rows) |lr_u| {
                const sr: usize = unpermuteInterleavedRow(@intCast(lr_u), unpermute_rope_hd);
                for (0..k_cols) |c| {
                    const si = sr * k_cols + c;
                    const di = lr_u * k_cols + c;
                    const b = std.mem.readInt(u16, raw[si * 2 ..][0..2], .little);
                    out[di] = util.common.bf16BitsToF16Bits(b);
                }
            }
            const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(out), 64);
            return .{ .f16 = .{ .va = sl.va, .rows = r_rows, .cols = k_cols } };
        },
        .f32 => {
            const out = try allocator.alloc(u16, n);
            defer allocator.free(out);
            for (0..r_rows) |lr_u| {
                const sr: usize = unpermuteInterleavedRow(@intCast(lr_u), unpermute_rope_hd);
                for (0..k_cols) |c| {
                    const si = sr * k_cols + c;
                    const di = lr_u * k_cols + c;
                    const b = std.mem.readInt(u32, raw[si * 4 ..][0..4], .little);
                    const f: f32 = @bitCast(b);
                    out[di] = @bitCast(@as(f16, @floatCast(f)));
                }
            }
            const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(out), 64);
            return .{ .f16 = .{ .va = sl.va, .rows = r_rows, .cols = k_cols } };
        },
        else => return error.UnsupportedGgmlType,
    }
}

fn uploadGgufNormF32(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    gf: *const gguf.GgufFile,
    name: []const u8,
    expected_len: usize,
) !u64 {
    const info = gf.findTensor(name) orelse return error.MissingGgufTensor;
    const dtype: st.DType = switch (info.ggml_type) {
        .f32 => .f32,
        .f16 => .f16,
        .bf16 => .bf16,
        else => return error.UnsupportedNormDtype,
    };
    return uploadNormVecF32(allocator, device, arena, gf.tensorData(info), dtype, expected_len, false);
}

fn uploadGgufMat(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    gf: *const gguf.GgufFile,
    name: []const u8,
    exp_rows: u32,
    exp_cols: u32,
    unpermute_rope_hd: u32,
) !types.Mat {
    const info = gf.findTensor(name) orelse return error.MissingGgufTensor;
    if (info.n_dims != 2 or info.dims[0] != exp_cols or info.dims[1] != exp_rows) {
        return error.ShapeMismatch;
    }
    if (ggml_quant.GgmlKind.fromGgufType(info.ggml_type) != null) {
        var rep = try ggml_quant.repackFromGgufTensorUnpermuteRope(allocator, gf, info, unpermute_rope_hd);
        defer rep.deinit(allocator);
        const blob = try ggml_quant.buildGgmlBlob(allocator, &.{rep});
        defer allocator.free(blob);
        const blob_sl = try arena.allocUpload(device, blob, 64);
        var descs: [1]abi.Hix2GgmlDesc = undefined;
        _ = try ggml_quant.fillGgmlDescsFromBlob(blob, blob_sl.va, &descs);
        const d_sl = try arena.allocUpload(device, std.mem.asBytes(&descs[0]), 64);
        return .{ .ggml = .{ .desc = descs[0], .desc_va = d_sl.va } };
    }
    return uploadGgufDenseToF16(allocator, device, arena, gf, info, unpermute_rope_hd);
}

fn loadFromGguf(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    arena: *Arena,
    gguf_path: []const u8,
    host_embed_opt: ?bool,
    stage_opt: ?pp_plan.StageSlice,
) !Weights {
    var gf = try gguf.GgufFile.open(allocator, gguf_path);
    var transferred_gf = false;
    errdefer if (!transferred_gf) gf.deinit();
    var keep_gf_in_backing = false;

    const mc = try parseConfigFromGguf(allocator, io, &gf, gguf_path);
    const stage = stage_opt orelse pp_plan.StageSlice.fullModel(mc.num_hidden_layers);
    try stage.validate(mc.num_hidden_layers);
    const H = mc.hidden_size;
    const I = mc.intermediate_size;
    const Q_rows = mc.num_attention_heads * mc.head_dim;
    const KV_rows = mc.num_key_value_heads * mc.head_dim;
    const V = mc.vocab_size;

    var backing = HostBacking{};
    errdefer backing.deinit(allocator);

    const emb_info = gf.findTensor("token_embd.weight") orelse return error.MissingGgufTensor;
    const emb_raw = gf.tensorData(emb_info);
    // Quantized GGUF embeddings default to host_ggml to avoid expanding 0.7 GiB Q4_K -> 2.51 GiB FP16 on 24 GiB cards.
    const use_host_embed = host_embed_opt orelse true;

    const embed: types.EmbedStorage = if (!stage.has_embed)
        .{ .none = {} }
    else if (ggml_quant.GgmlKind.fromGgufType(emb_info.ggml_type)) |kind| blk_qk: {
        if (use_host_embed) {
            keep_gf_in_backing = true;
            break :blk_qk .{ .host_ggml = .{
                .kind = kind,
                .raw = emb_raw,
                .vocab = V,
                .hidden = H,
            } };
        }
        const f16_u16 = try allocator.alloc(u16, @as(usize, V) * H);
        defer allocator.free(f16_u16);
        const row_f32 = try allocator.alloc(f32, H);
        defer allocator.free(row_f32);
        const row_bytes = try kind.rowRawBytes(H);
        for (0..V) |r| {
            try ggml_quant.dequantRow(kind, emb_raw[r * row_bytes ..][0..row_bytes], row_f32);
            const dst = f16_u16[r * H ..][0..H];
            for (row_f32, 0..) |v, c| dst[c] = @bitCast(@as(f16, @floatCast(v)));
        }
        const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(f16_u16), 64);
        break :blk_qk .{ .f16 = sl.va };
    } else blk_dense: {
        if (use_host_embed and (emb_info.ggml_type == .f16 or emb_info.ggml_type == .bf16)) {
            keep_gf_in_backing = true;
            const words: []const u16 = @as([*]const u16, @ptrCast(@alignCast(emb_raw.ptr)))[0 .. emb_raw.len / 2];
            break :blk_dense if (emb_info.ggml_type == .bf16)
                .{ .host_bf16 = .{ .data = words, .vocab = V, .hidden = H } }
            else
                .{ .host_f16 = .{ .data = words, .vocab = V, .hidden = H } };
        }
        const mat = try uploadGgufDenseToF16(allocator, device, arena, &gf, emb_info, 0);
        break :blk_dense .{ .f16 = mat.f16.va };
    };

    const head_name: []const u8 = if (gf.findTensor("output.weight") != null) "output.weight" else "token_embd.weight";
    const lm_head: types.Mat = if (stage.has_head)
        try uploadGgufMat(allocator, device, arena, &gf, head_name, V, H, 0)
    else
        .{ .f16 = .{ .va = 0, .rows = 0, .cols = 0 } };
    const final_norm_va: u64 = if (stage.has_head)
        try uploadGgufNormF32(allocator, device, arena, &gf, "output_norm.weight", H)
    else
        0;

    // GGUF converters permute attn_q / attn_k rows to interleaved RoPE [0, hd/2, 1, ...] unless rope.type == "neox".
    const arch_name = gf.getString("general.architecture") orelse "muse-glimmer";
    var rtk_buf: [160]u8 = undefined;
    const rt_key = std.fmt.bufPrint(&rtk_buf, "{s}.rope.type", .{arch_name}) catch "";
    const rope_type = if (rt_key.len > 0) gf.getString(rt_key) else null;
    const rope_unperm_hd: u32 = if (rope_type != null and std.mem.eql(u8, rope_type.?, "neox")) 0 else mc.head_dim;

    const layers = try allocator.alloc(types.LayerWeights, stage.layerCount());
    errdefer allocator.free(layers);

    var has_ggml = (stage.has_head and lm_head == .ggml);
    for (0..stage.layerCount()) |local_li| {
        const li: usize = @intCast(stage.layer_start + @as(u32, @intCast(local_li)));
        var nb: [256]u8 = undefined;
        const in_norm = try uploadGgufNormF32(allocator, device, arena, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.weight", .{li}), H);
        const pa_norm = try uploadGgufNormF32(allocator, device, arena, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.post_attention_norm.weight", .{li}), H);
        const pre_ffn_norm = try uploadGgufNormF32(allocator, device, arena, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.weight", .{li}), H);
        const post_ffw_name = if (gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.post_ffw_norm.weight", .{li})) != null)
            try std.fmt.bufPrint(&nb, "blk.{d}.post_ffw_norm.weight", .{li})
        else
            try std.fmt.bufPrint(&nb, "blk.{d}.post_ffn_norm.weight", .{li});
        const post_ffn_norm = try uploadGgufNormF32(allocator, device, arena, &gf, post_ffw_name, H);

        var qn_buf: [256]u8 = undefined;
        var kn_buf: [256]u8 = undefined;
        const qn_name = try std.fmt.bufPrint(&qn_buf, "blk.{d}.attn_q_norm.weight", .{li});
        const kn_name = try std.fmt.bufPrint(&kn_buf, "blk.{d}.attn_k_norm.weight", .{li});
        const qn_va: u64 = if (gf.findTensor(qn_name) != null)
            try uploadGgufNormF32(allocator, device, arena, &gf, qn_name, mc.head_dim)
        else
            0;
        const kn_va: u64 = if (gf.findTensor(kn_name) != null)
            try uploadGgufNormF32(allocator, device, arena, &gf, kn_name, mc.head_dim)
        else
            0;

        const q_proj = try uploadGgufMat(allocator, device, arena, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_q.weight", .{li}), Q_rows, H, rope_unperm_hd);
        const k_proj = try uploadGgufMat(allocator, device, arena, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_k.weight", .{li}), KV_rows, H, rope_unperm_hd);
        const v_proj = try uploadGgufMat(allocator, device, arena, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_v.weight", .{li}), KV_rows, H, 0);
        const gate_proj = try uploadGgufMat(allocator, device, arena, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_gate.weight", .{li}), Q_rows, H, 0);
        const o_proj = try uploadGgufMat(allocator, device, arena, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_output.weight", .{li}), H, Q_rows, 0);
        const mlp_gate = try uploadGgufMat(allocator, device, arena, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate.weight", .{li}), I, H, 0);
        const mlp_up = try uploadGgufMat(allocator, device, arena, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up.weight", .{li}), I, H, 0);
        const mlp_down = try uploadGgufMat(allocator, device, arena, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down.weight", .{li}), H, I, 0);

        for ([_]types.Mat{ q_proj, k_proj, v_proj, gate_proj, o_proj, mlp_gate, mlp_up, mlp_down }) |m| {
            if (m == .ggml) has_ggml = true;
        }

        const is_swa = mc.isSlidingLayer(@intCast(li));
        layers[local_li] = .{
            .input_norm_va = in_norm,
            .post_attn_norm_va = pa_norm,
            .pre_ffn_norm_va = pre_ffn_norm,
            .post_ffn_norm_va = post_ffn_norm,
            .q_norm_va = qn_va,
            .k_norm_va = kn_va,
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .gate_proj = gate_proj,
            .o_proj = o_proj,
            .mlp_gate = mlp_gate,
            .mlp_up = mlp_up,
            .mlp_down = mlp_down,
            .is_sliding = is_swa,
            .window_size = if (is_swa) mc.sliding_window_size else 0,
            .kv_ring_slots = if (is_swa) types.slidingRingSlots(mc.sliding_window_size) else 0,
            .rope_theta = mc.glimmerLayerRopeTheta(@intCast(li)),
        };
    }

    if (keep_gf_in_backing) {
        backing.gguf_file = gf;
        transferred_gf = true;
    } else {
        gf.deinit();
        transferred_gf = true;
    }

    return .{
        .allocator = allocator,
        .format = .gguf_file,
        .mc = mc,
        .embed = embed,
        .lm_head = lm_head,
        .final_norm_va = final_norm_va,
        .layers = layers,
        .has_fq4 = false,
        .has_fitq = false,
        .has_ggml = has_ggml,
        .stage = stage,
        .host_backing = backing,
    };
}

test "resolveFitqModelConfig reads embedded meta.model.config when sibling config.json is absent" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var payload: [32]u8 = @splat(0);
    var d_norm: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&payload, &d_norm, .{});
    const tsha_json = try std.fmt.allocPrint(alloc, "{{\"model.layers.0.norm.weight\":\"{s}\"}}", .{std.fmt.bytesToHex(d_norm, .lower)});
    defer alloc.free(tsha_json);
    const tensors_json = "{\"model.layers.0.norm.weight\":{\"dtype\":\"F16\",\"kind\":\"exact\",\"layer\":0,\"parts\":{\"data\":[0,32]},\"role\":\"norms\",\"shape\":[16]}}";
    const extra_meta =
        "\"model\":{\"model_type\":\"muse_glimmer\",\"config\":{\"model_type\":\"muse_glimmer\",\"architectures\":[\"MuseGlimmerForConditionalGeneration\"],\"hidden_size\":4096,\"intermediate_size\":12288,\"num_hidden_layers\":24,\"num_attention_heads\":32,\"num_key_value_heads\":2,\"head_dim\":128,\"vocab_size\":131072,\"sliding_window\":2048}},";
    const fitq_bytes = try fitq.buildSignedTestFitqBytes(alloc, tensors_json, tsha_json, "1.0", extra_meta, &payload);
    defer alloc.free(fitq_bytes);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "standalone.fitq", .data = fitq_bytes });
    const full_path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/standalone.fitq", .{&tmp.sub_path});
    defer alloc.free(full_path);

    const mc = try resolveFitqModelConfig(alloc, io, full_path, null);
    try std.testing.expectEqual(model_config.ModelArch.muse_glimmer, mc.arch);
    try std.testing.expectEqual(@as(u32, 4096), mc.hidden_size);
    try std.testing.expectEqual(@as(u32, 12288), mc.intermediate_size);
    try std.testing.expectEqual(@as(u32, 24), mc.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 131072), mc.vocab_size);
    try std.testing.expectEqual(model_config.QuantFormat.fitq, mc.quant_format);

    const vram = try readVramInfo(alloc, io, full_path);
    try std.testing.expectEqual(@as(u32, 4096), vram.mc.hidden_size);
    try std.testing.expectEqual(@as(u64, 131072) * 4096 * 2, vram.embed_bytes_est);
}

const StDirEst = struct {
    host_embed_bytes: u64,
    dev_embed_bytes: u64,
    embed_bytes: u64,
    has_fq4: bool,
    has_hi2v7: bool = false,
};

fn stHasPrefixKey(sd: *const SafetensorsDir, key: []const u8) bool {
    return sd.key_to_shard.contains(key);
}

fn estimateSafetensorsMatBytes(
    sd: *SafetensorsDir,
    prefix: []const u8,
    rows: u64,
    cols: u64,
    gs: u64,
    has_fq4: *bool,
    has_hi2v7: *bool,
) !u64 {
    var buf: [320]u8 = undefined;
    const v7_key = try std.fmt.bufPrint(&buf, "{s}.hi2v7blob", .{prefix});
    if (stHasPrefixKey(sd, v7_key)) {
        has_hi2v7.* = true;
        var extra_bytes: u64 = 0;
        const sm_key = try std.fmt.bufPrint(&buf, "{s}.hi2v7_scale_mult", .{prefix});
        if (stHasPrefixKey(sd, sm_key)) extra_bytes += rows * 4 + 256;
        const ics_key = try std.fmt.bufPrint(&buf, "{s}.hi2v7_inv_col_scale", .{prefix});
        if (stHasPrefixKey(sd, ics_key)) extra_bytes += cols * 2 + 256;
        const ds_key = try std.fmt.bufPrint(&buf, "{s}.hi2v7_draft_scale", .{prefix});
        var has_draft_overlay = stHasPrefixKey(sd, ds_key);
        if (!has_draft_overlay) {
            const dz_key = try std.fmt.bufPrint(&buf, "{s}.hi2v7_draft_zp", .{prefix});
            has_draft_overlay = stHasPrefixKey(sd, dz_key);
        }
        const draft_groups = std.math.divCeil(u64, cols, hi2_v7.DRAFT_U2_GROUP_SIZE) catch 0;
        const draft_pair_bytes = 2 * rows * draft_groups * 2 + 512;
        const v7_lookup = try std.fmt.bufPrint(&buf, "{s}.hi2v7blob", .{prefix});
        if (sd.getTensor(v7_lookup) catch null) |res| {
            if (!has_draft_overlay and res.bytes.len >= @sizeOf(hi2_v7.Hi2V7BlobHeader)) {
                var hdr: hi2_v7.Hi2V7BlobHeader = undefined;
                @memcpy(std.mem.asBytes(&hdr), res.bytes[0..@sizeOf(hi2_v7.Hi2V7BlobHeader)]);
                if (hi2_v7.validateBlobHeader(&hdr)) |_| {
                    has_draft_overlay = (hdr.uniform_cid == hi2_v7.V7_DRAFT_U2_CODE_ID);
                } else |_| {}
            }
            if (has_draft_overlay) extra_bytes += draft_pair_bytes;
            // Blob + desc (128B) + row_scale/post_unrot_scale headroom + overlays + alignment.
            return res.bytes.len + rows * 4 + extra_bytes + 4096;
        }
        if (has_draft_overlay) extra_bytes += draft_pair_bytes;
        return (rows * cols * 9) / 16 + rows * 8 + extra_bytes + 4096;
    }
    const pk_key = try std.fmt.bufPrint(&buf, "{s}.weight_packed", .{prefix});
    if (stHasPrefixKey(sd, pk_key)) {
        has_fq4.* = true;
        return (rows * cols) / 2 + ((rows * cols) / gs) * 4 + 256;
    }
    return rows * cols * 2 + 64;
}

fn estimateSafetensorsDirVramForTpStage(
    sd: *SafetensorsDir,
    mc: *const model_config.ModelConfig,
    tp: types.GlimmerTpPlan,
    stage: pp_plan.StageSlice,
) !StDirEst {
    const H: u64 = mc.hidden_size;
    const I: u64 = mc.intermediate_size;
    const V: u64 = mc.vocab_size;
    const Q_rows: u64 = @as(u64, mc.num_attention_heads) * mc.head_dim;
    const KV_rows: u64 = @as(u64, mc.num_key_value_heads) * mc.head_dim;
    const gs: u64 = @max(@as(u32, 1), mc.fq4_group_size);

    const layer_prefix: []const u8 = if (stHasPrefixKey(sd, "model.language_model.layers.0.input_layernorm.weight"))
        "model.language_model.layers."
    else
        "model.layers.";
    const emb_prefix: []const u8 = if (stHasPrefixKey(sd, "model.language_model.embed_tokens.weight_packed") or
        stHasPrefixKey(sd, "model.language_model.embed_tokens.weight"))
        "model.language_model.embed_tokens"
    else
        "model.embed_tokens";
    const head_prefix: []const u8 = if (stHasPrefixKey(sd, "lm_head.hi2v7blob") or
        stHasPrefixKey(sd, "lm_head.weight_packed") or
        stHasPrefixKey(sd, "lm_head.weight"))
        "lm_head"
    else if (stHasPrefixKey(sd, "model.language_model.lm_head.hi2v7blob") or
        stHasPrefixKey(sd, "model.language_model.lm_head.weight_packed") or
        stHasPrefixKey(sd, "model.language_model.lm_head.weight"))
        "model.language_model.lm_head"
    else
        emb_prefix;

    var has_fq4 = false;
    var has_hi2v7 = false;
    const embed_bytes: u64 = if (stage.has_embed)
        try estimateSafetensorsMatBytes(sd, emb_prefix, V, H, gs, &has_fq4, &has_hi2v7)
    else
        0;
    const head_full_bytes: u64 = if (stage.has_head)
        try estimateSafetensorsMatBytes(sd, head_prefix, V, H, gs, &has_fq4, &has_hi2v7)
    else
        0;
    const head_bytes: u64 = if (tp.tp_world > 1)
        std.math.divCeil(u64, head_full_bytes, tp.tp_world) catch head_full_bytes
    else
        head_full_bytes;

    const ProjSpec = struct { suffix: []const u8, rows: u64, cols: u64, div_num: u64, div_den: u64 };
    const kv_div_num: u64 = tp.kv_heads_loc;
    const kv_div_den: u64 = mc.num_key_value_heads;
    const projs = [_]ProjSpec{
        .{ .suffix = "self_attn.q_proj", .rows = Q_rows, .cols = H, .div_num = 1, .div_den = tp.tp_world },
        .{ .suffix = "self_attn.k_proj", .rows = KV_rows, .cols = H, .div_num = kv_div_num, .div_den = kv_div_den },
        .{ .suffix = "self_attn.v_proj", .rows = KV_rows, .cols = H, .div_num = kv_div_num, .div_den = kv_div_den },
        .{ .suffix = "self_attn.gate_proj", .rows = Q_rows, .cols = H, .div_num = 1, .div_den = tp.tp_world },
        .{ .suffix = "self_attn.o_proj", .rows = H, .cols = Q_rows, .div_num = 1, .div_den = tp.tp_world },
        .{ .suffix = "mlp.gate_proj", .rows = I, .cols = H, .div_num = 1, .div_den = tp.tp_world },
        .{ .suffix = "mlp.up_proj", .rows = I, .cols = H, .div_num = 1, .div_den = tp.tp_world },
        .{ .suffix = "mlp.down_proj", .rows = H, .cols = I, .div_num = 1, .div_den = tp.tp_world },
    };

    var linear_bytes: u64 = 0;
    var pbuf: [256]u8 = undefined;
    for (stage.layer_start..stage.layer_end) |li| {
        for (projs) |pr| {
            const pfx = try std.fmt.bufPrint(&pbuf, "{s}{d}.{s}", .{ layer_prefix, li, pr.suffix });
            const full_b = try estimateSafetensorsMatBytes(sd, pfx, pr.rows, pr.cols, gs, &has_fq4, &has_hi2v7);
            linear_bytes += (std.math.divCeil(u64, full_b * pr.div_num, pr.div_den) catch full_b) + 4096;
        }
    }

    const L_st: u64 = stage.layerCount();
    const norm_bytes: u64 = L_st * (4 * (H * 4 + 64) + 2 * (@as(u64, mc.head_dim) * 4 + 64)) +
        (if (stage.has_head) H * 4 + 64 else @as(u64, 0));
    const host_embed_bytes = linear_bytes + head_bytes + norm_bytes + 64 * 1024 * 1024;
    return .{
        .host_embed_bytes = host_embed_bytes,
        .dev_embed_bytes = host_embed_bytes + embed_bytes,
        .embed_bytes = embed_bytes,
        .has_fq4 = has_fq4,
        .has_hi2v7 = has_hi2v7,
    };
}

test "readVramInfo prices mixed FQ4 and dense safetensors modules accurately" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg_json =
        \\{"model_type":"muse_glimmer","architectures":["MuseGlimmerForConditionalGeneration"],"hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":128,"vocab_size":64,"sliding_window":2048}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    // Mixed index: q_proj is fractional_q4 (.weight_packed), whereas k_proj, lm_head, embed_tokens are dense (.weight).
    const idx_json =
        \\{"metadata":{},"weight_map":{
        \\  "model.language_model.embed_tokens.weight":"model-00001.safetensors",
        \\  "lm_head.weight":"model-00001.safetensors",
        \\  "model.language_model.layers.0.input_layernorm.weight":"model-00001.safetensors",
        \\  "model.language_model.layers.0.self_attn.q_proj.weight_packed":"model-00001.safetensors",
        \\  "model.language_model.layers.0.self_attn.k_proj.weight":"model-00001.safetensors",
        \\  "model.language_model.layers.0.self_attn.v_proj.weight_packed":"model-00001.safetensors",
        \\  "model.language_model.layers.0.self_attn.gate_proj.weight_packed":"model-00001.safetensors",
        \\  "model.language_model.layers.0.self_attn.o_proj.weight_packed":"model-00001.safetensors",
        \\  "model.language_model.layers.0.mlp.gate_proj.weight_packed":"model-00001.safetensors",
        \\  "model.language_model.layers.0.mlp.up_proj.weight_packed":"model-00001.safetensors",
        \\  "model.language_model.layers.0.mlp.down_proj.weight_packed":"model-00001.safetensors"
        \\}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_json });

    const dir_path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(dir_path);

    const vram = try readVramInfo(alloc, io, dir_path);
    try std.testing.expectEqual(model_config.QuantFormat.fractional_q4, vram.mc.quant_format);
    // embed_tokens is unquantized [64, 256] f16 + 64B align (not fq4!)
    try std.testing.expectEqual(@as(u64, 64 * 256 * 2 + 64), vram.embed_bytes_est);
    // Dense lm_head [64, 256] and dense k_proj [256, 256] must exceed all-fq4 estimate.
    const all_fq4 = types.estimateWeightsVramBytes(&vram.mc, false);
    try std.testing.expect(vram.weights_dev_embed_bytes > all_fq4);
}

test "readVramInfoForStage partitions embed, layers, and lm_head across PP=2 stages" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg_json =
        \\{"model_type":"muse_glimmer","architectures":["MuseGlimmerForConditionalGeneration"],"hidden_size":256,"intermediate_size":512,"num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":128,"vocab_size":64,"sliding_window":2048}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    const idx_json =
        \\{"metadata":{},"weight_map":{
        \\  "model.language_model.embed_tokens.weight":"m.safetensors",
        \\  "lm_head.weight":"m.safetensors",
        \\  "model.language_model.layers.0.input_layernorm.weight":"m.safetensors",
        \\  "model.language_model.layers.1.input_layernorm.weight":"m.safetensors",
        \\  "model.language_model.layers.2.input_layernorm.weight":"m.safetensors",
        \\  "model.language_model.layers.3.input_layernorm.weight":"m.safetensors"
        \\}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_json });

    const dir_path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(dir_path);

    const plan = try pp_plan.planStages(4, 1, 2, 2, .{}, null);
    const full = try readVramInfoForStage(alloc, io, dir_path, null);
    const s0 = try readVramInfoForStage(alloc, io, dir_path, plan.stages[0]);
    const s1 = try readVramInfoForStage(alloc, io, dir_path, plan.stages[1]);

    try std.testing.expectEqual(@as(u64, 64 * 256 * 2 + 64), s0.embed_bytes_est);
    try std.testing.expectEqual(@as(u64, 0), s1.embed_bytes_est);
    try std.testing.expect(s0.weights_host_embed_bytes < full.weights_host_embed_bytes);
    try std.testing.expect(s1.weights_host_embed_bytes < full.weights_host_embed_bytes);
    // Stage 1 includes lm_head + final norm, so its host-embed weight footprint exceeds stage 0.
    try std.testing.expect(s1.weights_host_embed_bytes > s0.weights_host_embed_bytes);
    // Stage 0 has embed_tokens, so dev_embed > host_embed; stage 1 has no embed_tokens, so they match.
    try std.testing.expect(s0.weights_dev_embed_bytes > s0.weights_host_embed_bytes);
    try std.testing.expectEqual(s1.weights_host_embed_bytes, s1.weights_dev_embed_bytes);
}

const GlimmerTestHal = struct {
    allocs: std.ArrayList([]align(4096) u8) = .empty,
    allocator: std.mem.Allocator,

    fn deinit(self: *GlimmerTestHal) void {
        for (self.allocs.items) |buf| self.allocator.free(buf);
        self.allocs.deinit(self.allocator);
    }
    fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
        unreachable;
    }
    fn deinitFn(_: *anyopaque) void {}
    fn allocMem(ctx_p: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        const self: *GlimmerTestHal = @ptrCast(@alignCast(ctx_p));
        const buf = self.allocator.alignedAlloc(u8, .fromByteUnits(4096), @max(bytes, 4096)) catch return error.OutOfMemory;
        @memset(buf, 0);
        self.allocs.append(self.allocator, buf) catch return error.OutOfMemory;
        return .{ .va = @intFromPtr(buf.ptr), .size = buf.len, .handle = self.allocs.items.len, .host_ptr = buf.ptr, .kind = kind, .dev_idx = dev };
    }
    fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
        return error.Unsupported;
    }
    fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
    fn enablePeer(_: *anyopaque, _: u32, _: u32, buf: hal.GpuBuf) hal.Error!u64 {
        return buf.va;
    }
    fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
        return error.Unsupported;
    }
    fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
        return error.Unsupported;
    }
    fn createQueue(_: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
        return .{ .dev_idx = dev, .idx = 1 };
    }
    fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
    fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
    fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
    fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
    fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
    fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
    fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
        return true;
    }
    fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
    fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
    fn copyH2D(_: *anyopaque, buf: hal.GpuBuf, off: usize, src: []const u8) hal.Error!void {
        const dst: [*]u8 = @ptrFromInt(buf.va);
        @memcpy(dst[off .. off + src.len], src);
    }
    fn copyD2H(_: *anyopaque, dst: []u8, buf: hal.GpuBuf, off: usize) hal.Error!void {
        const src: [*]const u8 = @ptrFromInt(buf.va);
        @memcpy(dst, src[off .. off + dst.len]);
    }
    fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
        return .{ .handle_va = 0, .host_ptr = null };
    }
    fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
    fn simdCount(_: *anyopaque, _: u32) u32 {
        return 1;
    }
    fn gfxTarget(_: *anyopaque, _: u32) u32 {
        return 100300;
    }
    fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {
        return error.Unsupported;
    }
    fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {
        return error.Unsupported;
    }
    fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {
        return error.Unsupported;
    }
    const vtable: hal.DeviceHAL.VTable = .{
        .initDevices = initDevices,
        .deinit = deinitFn,
        .allocMem = allocMem,
        .importDmabuf = importDmabuf,
        .freeMem = freeMem,
        .enablePeerAccess = enablePeer,
        .loadHsaco = loadHsaco,
        .getKernel = getKernel,
        .createQueue = createQueue,
        .destroyQueue = destroyQueue,
        .submitKernel = submitKernel,
        .submitKernelEx = submitKernelEx,
        .flushQueue = flushQueue,
        .submitBarrier = submitBarrier,
        .waitSignal = waitSignal,
        .pollSignal = pollSignal,
        .submitCopyAsync = submitCopyAsync,
        .submitCopyBatchAsync = submitCopyBatchAsync,
        .copyH2D = copyH2D,
        .copyD2H = copyD2H,
        .allocSignal = allocSignal,
        .freeSignal = freeSignal,
        .simdCount = simdCount,
        .gfxTarget = gfxTarget,
        .beginGraphCapture = beginGraphCapture,
        .endGraphCapture = endGraphCapture,
        .replayGraph = replayGraph,
    };
    fn device(self: *GlimmerTestHal) hal.DeviceHAL {
        return .{ .ctx = self, .vtable = &vtable };
    }
};

const TestStEntry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
};

fn writeTestSafetensors(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    entries: []const TestStEntry,
) !usize {
    var hdr: std.Io.Writer.Allocating = .init(allocator);
    defer hdr.deinit();
    const w = &hdr.writer;
    try w.writeByte('{');
    var off: usize = 0;
    for (entries, 0..) |e, i| {
        if (i != 0) try w.writeByte(',');
        try w.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, e.dtype });
        for (e.shape, 0..) |d, di| {
            if (di != 0) try w.writeByte(',');
            try w.print("{d}", .{d});
        }
        try w.print("],\"data_offsets\":[{d},{d}]}}", .{ off, off + e.data.len });
        off += e.data.len;
    }
    try w.writeByte('}');
    const hdr_bytes = hdr.written();
    const data_offset = 8 + hdr_bytes.len;
    const total = data_offset + off;
    const file_buf = try allocator.alloc(u8, total);
    defer allocator.free(file_buf);
    std.mem.writeInt(u64, file_buf[0..8], hdr_bytes.len, .little);
    @memcpy(file_buf[8..data_offset], hdr_bytes);
    var cur: usize = data_offset;
    for (entries) |e| {
        @memcpy(file_buf[cur .. cur + e.data.len], e.data);
        cur += e.data.len;
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = file_buf });
    return data_offset;
}

test "estimateFitq2RecordVram prices exact tensors by uploaded runtime dtype" {
    const f8e4m3_mat: fitq2.Record = .{
        .name = "m_fp8",
        .kind = .exact,
        .layer = 0,
        .role = "mlp",
        .rank = 2,
        .shape = .{ 128, 256, 1, 1, 1, 1, 1, 1 },
        .dtype = .F8_E4M3,
    };
    const f8e5m2_mat: fitq2.Record = .{
        .name = "m_fp8e5",
        .kind = .exact,
        .layer = 0,
        .role = "mlp",
        .rank = 2,
        .shape = .{ 64, 128, 1, 1, 1, 1, 1, 1 },
        .dtype = .F8_E5M2,
    };
    const f32_mat: fitq2.Record = .{
        .name = "m_f32",
        .kind = .exact,
        .layer = 0,
        .role = "attn",
        .rank = 2,
        .shape = .{ 64, 128, 1, 1, 1, 1, 1, 1 },
        .dtype = .F32,
    };
    const f16_norm: fitq2.Record = .{
        .name = "n_f16",
        .kind = .exact,
        .layer = 0,
        .role = "norms",
        .rank = 1,
        .shape = .{ 256, 1, 1, 1, 1, 1, 1, 1 },
        .dtype = .F16,
    };
    try std.testing.expectEqual(@as(u64, 128 * 256 * 2 + 256), estimateFitq2RecordVram(&f8e4m3_mat));
    try std.testing.expectEqual(@as(u64, 64 * 128 * 2 + 256), estimateFitq2RecordVram(&f8e5m2_mat));
    try std.testing.expectEqual(@as(u64, 64 * 128 * 2 + 256), estimateFitq2RecordVram(&f32_mat));
    try std.testing.expectEqual(@as(u64, 256 * 4 + 256), estimateFitq2RecordVram(&f16_norm));
}

test "estimateSafetensorsMatBytes includes HI2BLOB7 draft_scale and draft_zp overlays" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    const rows: u32 = 128;
    const cols: u32 = 512;
    const code_spec = try hi2_v7.codeSpecV7(hi2_v7.V7_DRAFT_U2_CODE_ID);
    const n_words_total: usize = (rows / hi2_v7.TILE_H_V7) * (cols / hi2_v7.TILE_W_V7) * @as(usize, code_spec.n_words);
    const codes = try alloc.alloc(u32, n_words_total);
    defer alloc.free(codes);
    @memset(codes, 0);
    const row_sc = try alloc.alloc(f32, rows);
    defer alloc.free(row_sc);
    @memset(row_sc, 0.25);
    const blob = try hi2_v7_loader.buildBlobBytes(alloc, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = hi2_v7.V7_DRAFT_U2_CODE_ID,
        .codes = codes,
        .row_scale = row_sc,
        .rot_in = 128,
        .rot_out = 1,
    });
    defer alloc.free(blob);

    const n_grp = cols / hi2_v7.DRAFT_U2_GROUP_SIZE;
    const draft_ov = try alloc.alloc(u16, @as(usize, rows) * n_grp);
    defer alloc.free(draft_ov);
    @memset(draft_ov, @bitCast(@as(f16, 1.0)));

    const st_path = try std.fs.path.join(alloc, &.{ dir_path, "model.safetensors" });
    defer alloc.free(st_path);
    const entries = [_]TestStEntry{
        .{ .name = "p.hi2v7blob", .dtype = "U8", .shape = &.{blob.len}, .data = blob },
        .{ .name = "p.hi2v7_draft_scale", .dtype = "F16", .shape = &.{ rows, n_grp }, .data = std.mem.sliceAsBytes(draft_ov) },
        .{ .name = "p.hi2v7_draft_zp", .dtype = "F16", .shape = &.{ rows, n_grp }, .data = std.mem.sliceAsBytes(draft_ov) },
    };
    _ = try writeTestSafetensors(alloc, io, st_path, &entries);

    var sd = try SafetensorsDir.open(alloc, dir_path);
    defer sd.deinit();
    var has_fq4 = false;
    var has_hi2v7 = false;
    const est = try estimateSafetensorsMatBytes(&sd, "p", rows, cols, 64, &has_fq4, &has_hi2v7);
    const want_draft_bytes: u64 = 2 * @as(u64, rows) * n_grp * 2;
    try std.testing.expect(has_hi2v7);
    try std.testing.expect(est >= blob.len + @as(u64, rows) * 4 + want_draft_bytes + 4096);

    // Also verify draft_u2 blob header alone accounts for draft_scale + draft_zp even if sibling keys are absent.
    var tmp_no_ov = std.testing.tmpDir(.{});
    defer tmp_no_ov.cleanup();
    const dir_no_ov = try tmp_no_ov.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_no_ov);
    const st_no_ov = try std.fs.path.join(alloc, &.{ dir_no_ov, "model.safetensors" });
    defer alloc.free(st_no_ov);
    const entries_no_ov = [_]TestStEntry{
        .{ .name = "p.hi2v7blob", .dtype = "U8", .shape = &.{blob.len}, .data = blob },
    };
    _ = try writeTestSafetensors(alloc, io, st_no_ov, &entries_no_ov);
    var sd_no_ov = try SafetensorsDir.open(alloc, dir_no_ov);
    defer sd_no_ov.deinit();
    has_hi2v7 = false;
    const est_no_ov = try estimateSafetensorsMatBytes(&sd_no_ov, "p", rows, cols, 64, &has_fq4, &has_hi2v7);
    try std.testing.expect(has_hi2v7);
    try std.testing.expect(est_no_ov >= blob.len + @as(u64, rows) * 4 + want_draft_bytes + 4096);
}

test "glimmer format detection, HI2BLOB7 SafetensorsDir load, and FITQ2 directory load" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expectEqual(SpecFormat.fitq2_dir, detectSpecFormat("fitq_manifest.json"));
    try std.testing.expectEqual(SpecFormat.fitq2_dir, detectSpecFormat("/models/Muse-Glimmer-1.5-30B-FITQ2-K6/fitq_manifest.json"));
    try std.testing.expectEqual(SpecFormat.fitq_file, detectSpecFormat("/models/m.fitq"));
    try std.testing.expectEqual(SpecFormat.gguf_file, detectSpecFormat("/models/m.gguf"));
    try std.testing.expectEqual(SpecFormat.safetensors_dir, detectSpecFormat("/models/glimmer-hf"));
    try std.testing.expectEqualStrings(".", fitq2DirPath("fitq_manifest.json"));
    try std.testing.expectEqualStrings("/models/g", fitq2DirPath("/models/g/fitq_manifest.json"));

    const cfg_json =
        \\{"model_type":"muse_glimmer","architectures":["MuseGlimmerForConditionalGeneration"],"hidden_size":128,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":128,"vocab_size":128,"sliding_window":2048}
    ;

    // 1) Synthetic HI2BLOB7 SafetensorsDir: q_proj has .hi2v7blob + .hi2v7_inv_col_scale.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(dir_path);

        const code_spec = try hi2_v7.codeSpecV7(hi2_v7.V7_W4NL_PERM_CODE_ID);
        const n_words_total: usize = (128 / hi2_v7.TILE_H_V7) * (128 / hi2_v7.TILE_W_V7) * @as(usize, code_spec.n_words);
        const codes = try alloc.alloc(u32, n_words_total);
        defer alloc.free(codes);
        @memset(codes, 0x01020304);
        const row_sc = try alloc.alloc(f32, 128);
        defer alloc.free(row_sc);
        @memset(row_sc, 0.25);
        const v7_blob = try hi2_v7_loader.buildBlobBytes(alloc, .{
            .rows = 128,
            .cols = 128,
            .uniform_cid = hi2_v7.V7_W4NL_PERM_CODE_ID,
            .codes = codes,
            .row_scale = row_sc,
            .rot_in = 128,
            .rot_out = 1,
        });
        defer alloc.free(v7_blob);

        const ics_u16 = try alloc.alloc(u16, 128);
        defer alloc.free(ics_u16);
        @memset(ics_u16, @bitCast(@as(f16, 1.0)));
        const dense_mat = try alloc.alloc(u16, 128 * 128);
        defer alloc.free(dense_mat);
        @memset(dense_mat, @bitCast(@as(f16, 0.125)));
        const norm_vec = try alloc.alloc(f32, 128);
        defer alloc.free(norm_vec);
        @memset(norm_vec, 0.0);

        const entries = [_]TestStEntry{
            .{ .name = "model.language_model.embed_tokens.weight", .dtype = "F16", .shape = &.{ 128, 128 }, .data = std.mem.sliceAsBytes(dense_mat) },
            .{ .name = "lm_head.weight", .dtype = "F16", .shape = &.{ 128, 128 }, .data = std.mem.sliceAsBytes(dense_mat) },
            .{ .name = "model.language_model.norm.weight", .dtype = "F32", .shape = &.{128}, .data = std.mem.sliceAsBytes(norm_vec) },
            .{ .name = "model.language_model.layers.0.input_layernorm.weight", .dtype = "F32", .shape = &.{128}, .data = std.mem.sliceAsBytes(norm_vec) },
            .{ .name = "model.language_model.layers.0.post_attention_layernorm.weight", .dtype = "F32", .shape = &.{128}, .data = std.mem.sliceAsBytes(norm_vec) },
            .{ .name = "model.language_model.layers.0.pre_feedforward_layernorm.weight", .dtype = "F32", .shape = &.{128}, .data = std.mem.sliceAsBytes(norm_vec) },
            .{ .name = "model.language_model.layers.0.post_feedforward_layernorm.weight", .dtype = "F32", .shape = &.{128}, .data = std.mem.sliceAsBytes(norm_vec) },
            .{ .name = "model.language_model.layers.0.self_attn.q_proj.hi2v7blob", .dtype = "U8", .shape = &.{v7_blob.len}, .data = v7_blob },
            .{ .name = "model.language_model.layers.0.self_attn.q_proj.hi2v7_inv_col_scale", .dtype = "F16", .shape = &.{128}, .data = std.mem.sliceAsBytes(ics_u16) },
            .{ .name = "model.language_model.layers.0.self_attn.k_proj.weight", .dtype = "F16", .shape = &.{ 128, 128 }, .data = std.mem.sliceAsBytes(dense_mat) },
            .{ .name = "model.language_model.layers.0.self_attn.v_proj.weight", .dtype = "F16", .shape = &.{ 128, 128 }, .data = std.mem.sliceAsBytes(dense_mat) },
            .{ .name = "model.language_model.layers.0.self_attn.gate_proj.weight", .dtype = "F16", .shape = &.{ 128, 128 }, .data = std.mem.sliceAsBytes(dense_mat) },
            .{ .name = "model.language_model.layers.0.self_attn.o_proj.weight", .dtype = "F16", .shape = &.{ 128, 128 }, .data = std.mem.sliceAsBytes(dense_mat) },
            .{ .name = "model.language_model.layers.0.mlp.gate_proj.weight", .dtype = "F16", .shape = &.{ 128, 128 }, .data = std.mem.sliceAsBytes(dense_mat) },
            .{ .name = "model.language_model.layers.0.mlp.up_proj.weight", .dtype = "F16", .shape = &.{ 128, 128 }, .data = std.mem.sliceAsBytes(dense_mat) },
            .{ .name = "model.language_model.layers.0.mlp.down_proj.weight", .dtype = "F16", .shape = &.{ 128, 128 }, .data = std.mem.sliceAsBytes(dense_mat) },
        };
        const st_path = try std.fs.path.join(alloc, &.{ dir_path, "model.safetensors" });
        defer alloc.free(st_path);
        _ = try writeTestSafetensors(alloc, io, st_path, &entries);

        const vinfo = try readVramInfo(alloc, io, dir_path);
        try std.testing.expectEqual(SpecFormat.safetensors_dir, vinfo.format);
        var mhal = GlimmerTestHal{ .allocator = alloc };
        defer mhal.deinit();
        var arena = try Arena.init(mhal.device(), 0, 16 * 1024 * 1024, .host_pinned);
        defer arena.deinit(mhal.device());
        var w = try Weights.loadFromSpec(alloc, io, mhal.device(), &arena, dir_path, false);
        defer w.deinit();
        try std.testing.expect(w.has_hi2v7);
        try std.testing.expect(!w.has_fitq2);
        try std.testing.expect(w.layers[0].q_proj.isHi2V7());
        try std.testing.expectEqual(hi2_v7.V7_W4NL_PERM_CODE_ID, w.layers[0].q_proj.hi2v7.uniform_cid);
        try std.testing.expect(w.layers[0].q_proj.hi2v7.inv_col_scale_va != 0);
        try std.testing.expectEqual(@as(u32, 128), w.layers[0].q_proj.rows());
        try std.testing.expectEqual(@as(u32, 128), w.layers[0].q_proj.cols());
    }

    // 2) Synthetic canonical signed FITQ 2.0 directory (fq6 input_major + rot_in/rot_out=128 + plain8 + int8row embed).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(dir_path);

        const f2_cfg =
            \\{"model_type":"muse_glimmer","architectures":["MuseGlimmerForConditionalGeneration"],"hidden_size":128,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":128,"vocab_size":128,"sliding_window":2048,"quantization_config":{"quant_method":"fitq","manifest":"fitq_manifest.json","tile_order":"input_major"}}
        ;
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = f2_cfg });

        const fq6_spec = fitq2.Code.fq6.spec();
        const fq6_words = (128 / 16) * (128 / 16) * @as(usize, fq6_spec.W);
        const fq6_streams = try alloc.alloc(u8, fq6_words * 4);
        defer alloc.free(fq6_streams);
        @memset(fq6_streams, 0x11);
        const srow_f32 = try alloc.alloc(u8, 128 * 4);
        defer alloc.free(srow_f32);
        for (0..128) |r| std.mem.writeInt(u32, srow_f32[r * 4 ..][0..4], @bitCast(@as(f32, 0.5)), .little);
        const os_bits = try alloc.alloc(u8, 4 * 4);
        defer alloc.free(os_bits);
        @memset(os_bits, 0xAA);
        const sg_bits = try alloc.alloc(u8, 4 * 4);
        defer alloc.free(sg_bits);
        @memset(sg_bits, 0x55);
        const emb_u8 = try alloc.alloc(u8, 128 * 128);
        defer alloc.free(emb_u8);
        @memset(emb_u8, 130);
        const emb_sc_f32 = try alloc.alloc(u8, 128 * 4);
        defer alloc.free(emb_sc_f32);
        for (0..128) |r| std.mem.writeInt(u32, emb_sc_f32[r * 4 ..][0..4], @bitCast(@as(f32, 0.125)), .little);
        const norm_f32 = try alloc.alloc(u8, 128 * 4);
        defer alloc.free(norm_f32);
        @memset(norm_f32, 0);

        const PartDef = struct { st_name: []const u8, dtype: []const u8, shape: []const usize, data: []const u8 };
        var parts = std.ArrayList(PartDef).empty;
        defer parts.deinit(alloc);
        var tjson: std.Io.Writer.Allocating = .init(alloc);
        defer tjson.deinit();
        var wtjson: std.Io.Writer.Allocating = .init(alloc);
        defer wtjson.deinit();
        var tsjson: std.Io.Writer.Allocating = .init(alloc);
        defer tsjson.deinit();
        const tw = &tjson.writer;
        const wtw = &wtjson.writer;
        const tsw = &tsjson.writer;
        try tw.writeByte('{');
        try wtw.writeByte('{');
        try tsw.writeByte('{');

        const RecEntry = struct {
            name: []const u8,
            kind: enum { exact_norm, int8row_emb, plain8_mat, fq6_mat, signs },
            layer: i64,
            role: []const u8,
        };
        const recs = [_]RecEntry{
            .{ .name = "lm_head.weight", .kind = .plain8_mat, .layer = -1, .role = "head" },
            .{ .name = "model.language_model.embed_tokens.weight", .kind = .int8row_emb, .layer = -1, .role = "embedding" },
            .{ .name = "model.language_model.layers.0.input_layernorm.weight", .kind = .exact_norm, .layer = 0, .role = "norms" },
            .{ .name = "model.language_model.layers.0.mlp.down_proj.weight", .kind = .fq6_mat, .layer = 0, .role = "mlp" },
            .{ .name = "model.language_model.layers.0.mlp.gate_proj.weight", .kind = .fq6_mat, .layer = 0, .role = "mlp" },
            .{ .name = "model.language_model.layers.0.mlp.up_proj.weight", .kind = .fq6_mat, .layer = 0, .role = "mlp" },
            .{ .name = "model.language_model.layers.0.post_attention_layernorm.weight", .kind = .exact_norm, .layer = 0, .role = "norms" },
            .{ .name = "model.language_model.layers.0.post_feedforward_layernorm.weight", .kind = .exact_norm, .layer = 0, .role = "norms" },
            .{ .name = "model.language_model.layers.0.pre_feedforward_layernorm.weight", .kind = .exact_norm, .layer = 0, .role = "norms" },
            .{ .name = "model.language_model.layers.0.self_attn.gate_proj.weight", .kind = .fq6_mat, .layer = 0, .role = "attn" },
            .{ .name = "model.language_model.layers.0.self_attn.k_proj.weight", .kind = .fq6_mat, .layer = 0, .role = "attn" },
            .{ .name = "model.language_model.layers.0.self_attn.o_proj.weight", .kind = .fq6_mat, .layer = 0, .role = "attn" },
            .{ .name = "model.language_model.layers.0.self_attn.q_proj.weight", .kind = .fq6_mat, .layer = 0, .role = "attn" },
            .{ .name = "model.language_model.layers.0.self_attn.v_proj.weight", .kind = .fq6_mat, .layer = 0, .role = "attn" },
            .{ .name = "model.language_model.norm.weight", .kind = .exact_norm, .layer = -1, .role = "norms" },
            .{ .name = "sign_in.128", .kind = .signs, .layer = -1, .role = "signs" },
        };
        var owned_names = std.ArrayList([]u8).empty;
        defer {
            for (owned_names.items) |nm| alloc.free(nm);
            owned_names.deinit(alloc);
        }
        var t_sha_hexes: [recs.len][64]u8 = undefined;
        for (recs, 0..) |r, ri| {
            if (ri != 0) {
                try tw.writeByte(',');
                try wtw.writeByte(',');
                try tsw.writeByte(',');
            }
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            try tw.print("\"{s}\":", .{r.name});
            try wtw.print("\"{s}\":", .{r.name});
            switch (r.kind) {
                .exact_norm => {
                    const pn = try std.fmt.allocPrint(alloc, "{s}::data", .{r.name});
                    try owned_names.append(alloc, pn);
                    h.update(norm_f32);
                    try parts.append(alloc, .{ .st_name = pn, .dtype = "F32", .shape = &.{128}, .data = norm_f32 });
                    try tw.print("{{\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":{d},\"parts\":{{\"data\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[128],\"shard\":0}}", .{ r.layer, pn, r.role });
                    try wtw.print("{{\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":{d},\"role\":\"{s}\",\"shape\":[128]}}", .{ r.layer, r.role });
                },
                .int8row_emb => {
                    const ps = try std.fmt.allocPrint(alloc, "{s}::scale", .{r.name});
                    const pu = try std.fmt.allocPrint(alloc, "{s}::u8", .{r.name});
                    try owned_names.append(alloc, ps);
                    try owned_names.append(alloc, pu);
                    h.update(emb_sc_f32);
                    h.update(emb_u8);
                    try parts.append(alloc, .{ .st_name = ps, .dtype = "F32", .shape = &.{128}, .data = emb_sc_f32 });
                    try parts.append(alloc, .{ .st_name = pu, .dtype = "U8", .shape = &.{ 128, 128 }, .data = emb_u8 });
                    try tw.print("{{\"kind\":\"int8row\",\"layer\":{d},\"parts\":{{\"scale\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[128,128],\"shard\":0}}", .{ r.layer, ps, pu, r.role });
                    try wtw.print("{{\"kind\":\"int8row\",\"layer\":{d},\"role\":\"{s}\",\"shape\":[128,128]}}", .{ r.layer, r.role });
                },
                .plain8_mat => {
                    const ps = try std.fmt.allocPrint(alloc, "{s}::s_row", .{r.name});
                    const pu = try std.fmt.allocPrint(alloc, "{s}::u8", .{r.name});
                    try owned_names.append(alloc, ps);
                    try owned_names.append(alloc, pu);
                    h.update(srow_f32);
                    h.update(emb_u8);
                    try parts.append(alloc, .{ .st_name = ps, .dtype = "F32", .shape = &.{128}, .data = srow_f32 });
                    try parts.append(alloc, .{ .st_name = pu, .dtype = "U8", .shape = &.{ 128, 128 }, .data = emb_u8 });
                    try tw.print("{{\"kind\":\"plain8\",\"layer\":{d},\"parts\":{{\"s_row\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":1,\"rot_out\":1,\"shape\":[128,128],\"shard\":0}}", .{ r.layer, ps, pu, r.role });
                    try wtw.print("{{\"kind\":\"plain8\",\"layer\":{d},\"role\":\"{s}\",\"rot_in\":1,\"rot_out\":1,\"shape\":[128,128]}}", .{ r.layer, r.role });
                },
                .fq6_mat => {
                    const po = try std.fmt.allocPrint(alloc, "{s}::out_signs", .{r.name});
                    const ps = try std.fmt.allocPrint(alloc, "{s}::s_row", .{r.name});
                    const pst = try std.fmt.allocPrint(alloc, "{s}::streams", .{r.name});
                    try owned_names.append(alloc, po);
                    try owned_names.append(alloc, ps);
                    try owned_names.append(alloc, pst);
                    h.update(os_bits);
                    h.update(srow_f32);
                    h.update(fq6_streams);
                    try parts.append(alloc, .{ .st_name = po, .dtype = "U32", .shape = &.{4}, .data = os_bits });
                    try parts.append(alloc, .{ .st_name = ps, .dtype = "F32", .shape = &.{128}, .data = srow_f32 });
                    try parts.append(alloc, .{ .st_name = pst, .dtype = "U32", .shape = &.{ 8, 8, fq6_spec.W }, .data = fq6_streams });
                    const unit_f32: f32 = 0.25;
                    const unit_bits: u32 = @bitCast(unit_f32);
                    try tw.print(
                        "{{\"code\":\"fq6\",\"kind\":\"packed\",\"layer\":{d},\"parts\":{{\"out_signs\":\"{s}\",\"s_row\":\"{s}\",\"streams\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":128,\"rot_out\":128,\"shape\":[128,128],\"shard\":0,\"sign_in\":\"sign_in.128\",\"unit\":{d}}}",
                        .{ r.layer, po, ps, pst, r.role, unit_f32 },
                    );
                    try wtw.print(
                        "{{\"code\":\"fq6\",\"kind\":\"packed\",\"layer\":{d},\"role\":\"{s}\",\"rot_in\":128,\"rot_out\":128,\"shape\":[128,128],\"sign_in\":\"sign_in.128\",\"unit\":\"{x:0>8}\"}}",
                        .{ r.layer, r.role, unit_bits },
                    );
                },
                .signs => {
                    const pb = try std.fmt.allocPrint(alloc, "{s}::bits", .{r.name});
                    try owned_names.append(alloc, pb);
                    h.update(sg_bits);
                    try parts.append(alloc, .{ .st_name = pb, .dtype = "U32", .shape = &.{4}, .data = sg_bits });
                    try tw.print("{{\"block\":128,\"kind\":\"signs\",\"layer\":{d},\"n\":128,\"parts\":{{\"bits\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[128],\"shard\":0}}", .{ r.layer, pb, r.role });
                    try wtw.print("{{\"block\":128,\"kind\":\"signs\",\"layer\":{d},\"n\":128,\"role\":\"{s}\",\"shape\":[128]}}", .{ r.layer, r.role });
                },
            }
            var dig: [32]u8 = undefined;
            h.final(&dig);
            t_sha_hexes[ri] = std.fmt.bytesToHex(dig, .lower);
            try tsw.print("\"{s}\":\"{s}\"", .{ r.name, &t_sha_hexes[ri] });
        }
        try tw.writeByte('}');
        try wtw.writeByte('}');
        try tsw.writeByte('}');

        const st_entries = try alloc.alloc(TestStEntry, parts.items.len);
        defer alloc.free(st_entries);
        for (parts.items, 0..) |p, pi| {
            st_entries[pi] = .{ .name = p.st_name, .dtype = p.dtype, .shape = p.shape, .data = p.data };
        }
        const shard_path = try std.fs.path.join(alloc, &.{ dir_path, "shard-00000.safetensors" });
        defer alloc.free(shard_path);
        const data_offset = try writeTestSafetensors(alloc, io, shard_path, st_entries);
        const shard_bytes = try std.Io.Dir.cwd().readFileAlloc(io, shard_path, alloc, .limited(16 * 1024 * 1024));
        defer alloc.free(shard_bytes);
        var shard_dig: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(shard_bytes, &shard_dig, .{});
        const shard_hex = std.fmt.bytesToHex(shard_dig, .lower);

        const w_canon = try std.fmt.allocPrint(alloc, "{{\"tensor_sha256\":{s},\"tensors\":{s}}}", .{ tsjson.written(), wtjson.written() });
        defer alloc.free(w_canon);
        var w_dig: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(w_canon, &w_dig, .{});
        const w_hex = std.fmt.bytesToHex(w_dig, .lower);

        const zero_sig: [64]u8 = @splat('0');
        const build_man = struct {
            fn make(a: std.mem.Allocator, sh_bytes: usize, sh_doff: usize, sh_hex: []const u8, t_sha: []const u8, w_h: []const u8, sig_h: []const u8, tens: []const u8) ![]u8 {
                return std.fmt.allocPrint(
                    a,
                    "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{{\"embedding\":\"model.language_model.embed_tokens.weight\",\"experts\":\"\",\"head\":\"lm_head.weight\",\"layers\":\"model.language_model.layers.\"}},\"shards\":[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"shard-00000.safetensors\",\"group\":\"all\",\"sha256\":\"{s}\"}}],\"signature\":\"{s}\",\"snapshot\":\"2.0\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{s},\"tile_order\":\"input_major\",\"version\":2}}",
                    .{ sh_bytes, sh_doff, sh_hex, sig_h, t_sha, w_h, tens },
                );
            }
        }.make;
        const placeholder = try build_man(alloc, shard_bytes.len, data_offset, &shard_hex, tsjson.written(), &w_hex, &zero_sig, tjson.written());
        defer alloc.free(placeholder);
        var sig_dig: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(placeholder, &sig_dig, .{});
        const sig_hex = std.fmt.bytesToHex(sig_dig, .lower);
        const manifest = try build_man(alloc, shard_bytes.len, data_offset, &shard_hex, tsjson.written(), &w_hex, &sig_hex, tjson.written());
        defer alloc.free(manifest);
        try tmp.dir.writeFile(io, .{ .sub_path = fitq2.manifest_filename, .data = manifest });

        try std.testing.expectEqual(SpecFormat.fitq2_dir, detectSpecFormatInIo(io, dir_path));
        const vinfo = try readVramInfo(alloc, io, dir_path);
        try std.testing.expectEqual(SpecFormat.fitq2_dir, vinfo.format);
        try std.testing.expectEqual(@as(u32, 2), vinfo.mc.quant_version);
        try std.testing.expectEqual(model_config.QuantFormat.fitq, vinfo.mc.quant_format);

        var mhal = GlimmerTestHal{ .allocator = alloc };
        defer mhal.deinit();
        var arena = try Arena.init(mhal.device(), 0, 16 * 1024 * 1024, .host_pinned);
        defer arena.deinit(mhal.device());
        var w = try Weights.loadFromSpec(alloc, io, mhal.device(), &arena, dir_path, true);
        defer w.deinit();

        try std.testing.expect(w.has_fitq2);
        try std.testing.expect(!w.has_fitq);
        try std.testing.expect(!w.has_hi2v7);
        try std.testing.expect(w.embed == .host_int8row);
        try std.testing.expectEqual(@as(i8, 2), w.embed.host_int8row.q[0]);
        try std.testing.expectApproxEqAbs(@as(f32, 0.125), w.embed.host_int8row.scales[0], 1e-6);
        try std.testing.expect(w.lm_head.isFitq2());
        try std.testing.expectEqual(abi.HIX2_FITQ_CODE_V2_PLAIN8, w.lm_head.fitq.desc.code);
        try std.testing.expect(w.layers[0].q_proj.isFitq2());
        const qd = w.layers[0].q_proj.fitq.desc;
        try std.testing.expectEqual(abi.HIX2_FITQ_CODE_FQ6, qd.code);
        try std.testing.expectEqual(abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_INPUT_MAJOR | abi.HIX2_FITQ_FLAG_OUT_ROT, qd.flags);
        try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 0.25))), qd.pad[0]);
        try std.testing.expectEqual(@as(u32, 128), qd.rot_in);
        try std.testing.expectEqual(@as(u32, 128), qd.rot_out);
        try std.testing.expect(qd.sign_in_va != 0);
        // Shared sign_in.128 must be uploaded once and reused across q/k/v/o/gate/mlp projections.
        try std.testing.expectEqual(qd.sign_in_va, w.layers[0].k_proj.fitq.desc.sign_in_va);
        try std.testing.expectEqual(qd.sign_in_va, w.layers[0].mlp_down.fitq.desc.sign_in_va);
        // FITQ 2.0 s_row stays FP32 verbatim (0.5, NOT multiplied by unit).
        const srow_ptr: [*]const f32 = @ptrFromInt(qd.eff_scale_va);
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), srow_ptr[0], 1e-6);
    }
}
