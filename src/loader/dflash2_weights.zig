const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const arena_mod = @import("../mem/arena.zig");
const st = @import("safetensors.zig");
const st_dir = @import("safetensors_dir.zig");
const fitq = @import("fitq.zig");
const gguf = @import("gguf.zig");
const ggml_quant = @import("ggml_quant.zig");
const fq4_layout = @import("fq4_layout.zig");

pub const MAX_TARGET_LAYERS: usize = 8;

pub const DFlash2Config = struct {
    hidden_size: u32 = 2048,
    intermediate_size: u32 = 6144,
    num_hidden_layers: u32 = 5,
    num_attention_heads: u32 = 16,
    num_key_value_heads: u32 = 2,
    head_dim: u32 = 128,
    sliding_window: u32 = 2048,
    vocab_size: u32 = 248320,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10_000_000.0,
    is_causal: bool = true,
    block_size: u32 = 8,
    mask_token_id: u32 = 248077,
    conv_kernel_size: u32 = 2,
    conv_group_size: u32 = 16,
    selector_rank: u32 = 256,
    selector_top_k: u32 = 16,
    output_multiplier: f32 = 1.0,
    final_logit_softcapping: f32 = 0.0,
    input_embedding_scale: f32 = 1.0,
    target_layer_ids: [MAX_TARGET_LAYERS]u32 = .{ 19, 23, 27, 31, 35, 0, 0, 0 },
    num_target_layers: u32 = 5,

    pub fn numDraftTokens(self: DFlash2Config) u32 {
        return if (self.block_size > 1) self.block_size - 1 else 0;
    }

    pub fn convNumGroups(self: DFlash2Config) u32 {
        return self.hidden_size / self.conv_group_size;
    }

    pub fn convProjOutDim(self: DFlash2Config) u32 {
        return 2 * self.conv_kernel_size * self.convNumGroups();
    }

    pub fn loadFromFile(allocator: std.mem.Allocator, config_path: []const u8) !DFlash2Config {
        const bytes = try util.common.readFileMalloc(allocator, config_path, 4 * 1024 * 1024);
        defer allocator.free(bytes);
        return parseJson(allocator, bytes);
    }

    pub fn parseJson(allocator: std.mem.Allocator, json_bytes: []const u8) !DFlash2Config {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
        defer parsed.deinit();
        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidConfig,
        };

        var cfg = DFlash2Config{};
        if (getJsonU32(root, "hidden_size")) |v| cfg.hidden_size = v;
        if (getJsonU32(root, "intermediate_size")) |v| cfg.intermediate_size = v;
        if (getJsonU32(root, "num_hidden_layers")) |v| cfg.num_hidden_layers = v;
        if (getJsonU32(root, "num_attention_heads")) |v| cfg.num_attention_heads = v;
        if (getJsonU32(root, "num_key_value_heads")) |v| cfg.num_key_value_heads = v;
        if (getJsonU32(root, "head_dim")) |v| cfg.head_dim = v;
        if (getJsonU32(root, "sliding_window")) |v| cfg.sliding_window = v;
        if (getJsonU32(root, "draft_vocab_size") orelse getJsonU32(root, "vocab_size")) |v| cfg.vocab_size = v;
        if (getJsonF32(root, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
        if (getJsonF32(root, "rope_theta")) |v| cfg.rope_theta = v;
        if (getJsonBool(root, "is_causal")) |v| cfg.is_causal = v;
        if (getJsonU32(root, "block_size")) |v| cfg.block_size = v;

        if (root.get("rope_parameters")) |rp_val| {
            if (rp_val == .object) {
                if (getJsonF32(rp_val.object, "rope_theta")) |v| cfg.rope_theta = v;
            }
        }

        if (root.get("dflash_config")) |dc_val| {
            if (dc_val == .object) {
                const dc = dc_val.object;
                if (getJsonU32(dc, "block_size")) |v| cfg.block_size = v;
                if (getJsonU32(dc, "mask_token_id")) |v| cfg.mask_token_id = v;
                if (getJsonU32(dc, "conv_kernel_size")) |v| cfg.conv_kernel_size = v;
                if (getJsonU32(dc, "conv_group_size")) |v| cfg.conv_group_size = v;
                if (getJsonU32(dc, "selector_rank")) |v| cfg.selector_rank = v;
                if (getJsonU32(dc, "selector_top_k")) |v| cfg.selector_top_k = v;
                if (getJsonF32(dc, "output_multiplier")) |v| cfg.output_multiplier = v;
                if (getJsonF32(dc, "final_logit_softcapping")) |v| cfg.final_logit_softcapping = v;
                if (getJsonF32(dc, "input_embedding_scale")) |v| cfg.input_embedding_scale = v;
                if (getJsonBool(dc, "causal")) |v| cfg.is_causal = v;
                if (dc.get("target_layer_ids")) |tids_val| {
                    if (tids_val == .array) {
                        const arr = tids_val.array.items;
                        if (arr.len == 0 or arr.len > MAX_TARGET_LAYERS) return error.InvalidConfig;
                        for (arr, 0..) |item, i| {
                            cfg.target_layer_ids[i] = switch (item) {
                                .integer => |iv| @intCast(iv),
                                .float => |fv| @intFromFloat(fv),
                                else => return error.InvalidConfig,
                            };
                        }
                        cfg.num_target_layers = @intCast(arr.len);
                    }
                }
            }
        }

        return cfg.validate();
    }

    pub fn validate(cfg: DFlash2Config) !DFlash2Config {
        if (cfg.block_size < 2 or cfg.hidden_size == 0 or cfg.conv_group_size == 0 or
            (cfg.hidden_size % cfg.conv_group_size) != 0 or cfg.conv_kernel_size != 2 or
            cfg.head_dim != 128 or cfg.selector_top_k == 0 or cfg.selector_top_k > 16 or
            cfg.selector_rank == 0 or cfg.selector_rank > 256)
        {
            return error.InvalidConfig;
        }
        return cfg;
    }

    pub fn parseFromGguf(gf: *const gguf.GgufFile, target_vocab_size: u32) !DFlash2Config {
        var cfg = DFlash2Config{};
        if (gfU32(gf, "dflash.embedding_length")) |v| cfg.hidden_size = v;
        if (gfU32(gf, "dflash.feed_forward_length")) |v| cfg.intermediate_size = v;
        if (gfU32(gf, "dflash.block_count")) |v| cfg.num_hidden_layers = v;
        if (gfU32(gf, "dflash.attention.head_count")) |v| cfg.num_attention_heads = v;
        if (gfU32(gf, "dflash.attention.head_count_kv")) |v| cfg.num_key_value_heads = v;
        if (gfU32(gf, "dflash.attention.key_length")) |v| cfg.head_dim = v;
        if (gfU32(gf, "dflash.attention.sliding_window")) |v| cfg.sliding_window = v;
        cfg.vocab_size = target_vocab_size;
        if (gf.findTensor("selector_predecessor.weight")) |sp| {
            if (sp.n_dims >= 2) cfg.vocab_size = @intCast(sp.dims[1]);
        }
        if (gfF32(gf, "dflash.attention.layer_norm_rms_epsilon")) |v| cfg.rms_norm_eps = v;
        if (gfF32(gf, "dflash.rope.freq_base")) |v| cfg.rope_theta = v;
        if (gf.getValue("dflash.attention.causal")) |cv| {
            cfg.is_causal = switch (cv.*) {
                .bool_t => |b| b,
                .u8_t => |u| u != 0,
                .u32_t => |u| u != 0,
                .i32_t => |i| i != 0,
                else => cfg.is_causal,
            };
        }
        if (gfU32(gf, "dflash.block_size")) |v| cfg.block_size = v;
        if (gfU32(gf, "dflash.mask_token_id")) |v| cfg.mask_token_id = v;
        if (gfU32(gf, "dflash.conv_kernel_size")) |v| cfg.conv_kernel_size = v;
        if (gfU32(gf, "dflash.conv_group_size")) |v| cfg.conv_group_size = v;
        if (gfU32(gf, "dflash.selector_rank")) |v| cfg.selector_rank = v;
        if (gfU32(gf, "dflash.selector_top_k")) |v| cfg.selector_top_k = v;
        if (gf.getValue("dflash.target_layers")) |tlv| {
            if (tlv.* == .array_t) {
                const arr = tlv.array_t.items;
                if (arr.len == 0 or arr.len > MAX_TARGET_LAYERS) return error.InvalidConfig;
                for (arr, 0..) |item, i| {
                    const raw_u: u32 = switch (item) {
                        .u32_t => |u| u,
                        .i32_t => |iv| @intCast(@max(iv, 0)),
                        .u64_t => |u| @intCast(u),
                        .i64_t => |iv| @intCast(@max(iv, 0)),
                        else => return error.InvalidConfig,
                    };
                    // GGUF DFlash metadata stores 1-based layer indices [2, 14, ...]; HF uses 0-based [1, 13, ...].
                    cfg.target_layer_ids[i] = if (raw_u > 0) raw_u - 1 else 0;
                }
                cfg.num_target_layers = @intCast(arr.len);
            }
        }
        return cfg.validate();
    }
};

fn gfU32(gf: *const gguf.GgufFile, key: []const u8) ?u32 {
    const v = gf.getValue(key) orelse return null;
    return switch (v.*) {
        .u8_t => |u| u,
        .u16_t => |u| u,
        .u32_t => |u| u,
        .u64_t => |u| if (u <= std.math.maxInt(u32)) @intCast(u) else null,
        .i32_t => |i| if (i >= 0) @intCast(i) else null,
        .i64_t => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn gfF32(gf: *const gguf.GgufFile, key: []const u8) ?f32 {
    const v = gf.getValue(key) orelse return null;
    return switch (v.*) {
        .f32_t => |f| f,
        .f64_t => |f| @floatCast(f),
        .u32_t => |u| @floatFromInt(u),
        .i32_t => |i| @floatFromInt(i),
        else => null,
    };
}

fn getJsonU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .integer => |iv| if (iv >= 0) @intCast(iv) else null,
        .float => |fv| if (fv >= 0) @intFromFloat(fv) else null,
        else => null,
    };
}

fn getJsonF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .integer => |iv| @floatFromInt(iv),
        .float => |fv| @floatCast(fv),
        else => null,
    };
}

fn getJsonBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .bool => |b| b,
        else => null,
    };
}

pub const DFlash2MatrixWeight = union(enum) {
    w8: struct {
        q_u8: arena_mod.VramSlice,
        row_scale: arena_mod.VramSlice,
    },
    f16: arena_mod.VramSlice,
    fq4: abi.Hix2Fq4Desc,
    fitq: abi.Hix2FitqDesc,
    ggml: abi.Hix2GgmlDesc,
};

pub const DFlash2Matrix = struct {
    data: DFlash2MatrixWeight,
    rows: u32,
    cols: u32,

    pub fn w8Parts(self: DFlash2Matrix) !struct { data_va: u64, scale_va: u64 } {
        return switch (self.data) {
            .w8 => |w8| .{ .data_va = w8.q_u8.va, .scale_va = w8.row_scale.va },
            .f16 => |f| .{ .data_va = f.va, .scale_va = 0 },
            .fq4, .fitq, .ggml => error.UnsupportedDFlash2QuantFormat,
        };
    }
};

pub const DFlash2LayerWeights = struct {
    input_layernorm: arena_mod.VramSlice,
    post_attention_layernorm: arena_mod.VramSlice,
    attn_conv_base: arena_mod.VramSlice,
    attn_conv_proj: DFlash2Matrix,
    q_proj: DFlash2Matrix,
    k_proj: DFlash2Matrix,
    v_proj: DFlash2Matrix,
    o_proj: DFlash2Matrix,
    q_norm: arena_mod.VramSlice,
    k_norm: arena_mod.VramSlice,
    mlp_conv_base: arena_mod.VramSlice,
    mlp_conv_proj: DFlash2Matrix,
    gate_proj: DFlash2Matrix,
    up_proj: DFlash2Matrix,
    down_proj: DFlash2Matrix,
};

pub const DFlash2Weights = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: DFlash2Config,
    use_w8a16: bool,
    arena: arena_mod.VramArena,
    fc: DFlash2Matrix,
    hidden_norm: arena_mod.VramSlice,
    norm: arena_mod.VramSlice,
    layers: []DFlash2LayerWeights,
    selector_hidden_proj: DFlash2Matrix,
    selector_pred_cb: DFlash2Matrix,
    selector_succ_cb: DFlash2Matrix,

    fn matBytes(rows: u64, cols: u64, use_w8: bool) u64 {
        if (use_w8) {
            return std.mem.alignForward(u64, rows * cols, 256) + 256 +
                std.mem.alignForward(u64, rows * 4, 256) + 256;
        }
        return std.mem.alignForward(u64, rows * cols * 2, 256) + 256;
    }

    fn fq4MatBytes(rows: u64, cols: u64) u64 {
        const r_pad = std.mem.alignForward(u64, rows, 32);
        const ng = cols / abi.HIX2_FQ4_GROUP_SIZE;
        return std.mem.alignForward(u64, r_pad * (cols / 2), 256) + 256 +
            2 * (std.mem.alignForward(u64, r_pad * ng * 2, 256) + 256);
    }

    fn stAutoMatBytes(sf: *const st.SafetensorsFile, base: []const u8, rows: u64, cols: u64, use_w8: bool) u64 {
        var nb: [192]u8 = undefined;
        const pk_name = std.fmt.bufPrint(&nb, "{s}.weight_packed", .{base}) catch return matBytes(rows, cols, use_w8);
        if (sf.getTensor(pk_name) != null) return fq4MatBytes(rows, cols);
        return matBytes(rows, cols, use_w8);
    }

    fn computeSafetensorsWeightVramBytes(sf: *const st.SafetensorsFile, cfg: DFlash2Config, use_w8: bool) u64 {
        const H: u64 = cfg.hidden_size;
        const I: u64 = cfg.intermediate_size;
        const L: u64 = cfg.num_hidden_layers;
        const q_rows: u64 = @as(u64, cfg.num_attention_heads) * cfg.head_dim;
        const kv_rows: u64 = @as(u64, cfg.num_key_value_heads) * cfg.head_dim;
        const conv_proj_rows: u64 = cfg.convProjOutDim();
        const conv_base_elems: u64 = 2 * @as(u64, cfg.conv_kernel_size) * H;
        const R: u64 = cfg.selector_rank;
        const V: u64 = cfg.vocab_size;

        var total: u64 = 64 * 1024;
        total += 2 * (std.mem.alignForward(u64, H * 2, 256) + 256);
        total += L * (2 * (std.mem.alignForward(u64, H * 2, 256) + 256) +
            2 * (std.mem.alignForward(u64, @as(u64, cfg.head_dim) * 2, 256) + 256) +
            2 * (std.mem.alignForward(u64, conv_base_elems * 2, 256) + 256));

        total += stAutoMatBytes(sf, "fc", H, @as(u64, cfg.num_target_layers) * H, use_w8);
        total += matBytes(R, H, use_w8);
        total += 2 * matBytes(V, R, use_w8);

        var nb: [192]u8 = undefined;
        for (0..L) |l| {
            total += 2 * matBytes(conv_proj_rows, H, use_w8);
            const qp = std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj", .{l}) catch "";
            total += stAutoMatBytes(sf, qp, q_rows, H, use_w8);
            const kp = std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj", .{l}) catch "";
            total += stAutoMatBytes(sf, kp, kv_rows, H, use_w8);
            const vp = std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj", .{l}) catch "";
            total += stAutoMatBytes(sf, vp, kv_rows, H, use_w8);
            const op = std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj", .{l}) catch "";
            total += stAutoMatBytes(sf, op, H, q_rows, use_w8);
            const gp = std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj", .{l}) catch "";
            total += stAutoMatBytes(sf, gp, I, H, use_w8);
            const up = std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj", .{l}) catch "";
            total += stAutoMatBytes(sf, up, I, H, use_w8);
            const dp = std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj", .{l}) catch "";
            total += stAutoMatBytes(sf, dp, H, I, use_w8);
        }
        return total + 16 * 1024 * 1024;
    }

    pub fn computeWeightVramBytes(cfg: DFlash2Config, use_w8: bool) u64 {
        const H: u64 = cfg.hidden_size;
        const I: u64 = cfg.intermediate_size;
        const L: u64 = cfg.num_hidden_layers;
        const q_rows: u64 = @as(u64, cfg.num_attention_heads) * cfg.head_dim;
        const kv_rows: u64 = @as(u64, cfg.num_key_value_heads) * cfg.head_dim;
        const conv_proj_rows: u64 = cfg.convProjOutDim();
        const conv_base_elems: u64 = 2 * @as(u64, cfg.conv_kernel_size) * H;
        const R: u64 = cfg.selector_rank;
        const V: u64 = cfg.vocab_size;

        var total: u64 = 64 * 1024;
        total += 2 * (std.mem.alignForward(u64, H * 2, 256) + 256);
        total += L * (2 * (std.mem.alignForward(u64, H * 2, 256) + 256) +
            2 * (std.mem.alignForward(u64, @as(u64, cfg.head_dim) * 2, 256) + 256) +
            2 * (std.mem.alignForward(u64, conv_base_elems * 2, 256) + 256));

        total += @max(matBytes(H, @as(u64, cfg.num_target_layers) * H, use_w8), fq4MatBytes(H, @as(u64, cfg.num_target_layers) * H));
        total += matBytes(R, H, use_w8);
        total += 2 * matBytes(V, R, use_w8);

        const per_layer_mats =
            2 * matBytes(conv_proj_rows, H, use_w8) +
            matBytes(q_rows, H, use_w8) +
            matBytes(kv_rows, H, use_w8) +
            matBytes(kv_rows, H, use_w8) +
            matBytes(H, q_rows, use_w8) +
            2 * matBytes(I, H, use_w8) +
            matBytes(H, I, use_w8);
        total += L * per_layer_mats;
        return total;
    }

    pub fn resolveUseW8A16() bool {
        return !util.env.getDFlash2Fp16();
    }

    fn computeGgufArenaBytes(gf: *const gguf.GgufFile, cfg: DFlash2Config, use_w8: bool) usize {
        var gguf_tensor_bytes: usize = 0;
        for (gf.tensors) |t| {
            if (ggml_quant.GgmlKind.fromGgufType(t.ggml_type)) |kind| {
                const k_cols: usize = @intCast(t.dims[0]);
                const r_rows: usize = if (t.n_dims >= 2) @intCast(t.dims[1]) else 1;
                const r_pad = ((r_rows + 63) / 64) * 64;
                const row_b = kind.rowRawBytes(@intCast(k_cols)) catch t.byte_len;
                gguf_tensor_bytes += r_pad * row_b + 4096;
            } else {
                const n_el: usize = if (t.n_dims >= 2) @as(usize, @intCast(t.dims[0])) * @as(usize, @intCast(t.dims[1])) else @intCast(t.dims[0]);
                gguf_tensor_bytes += n_el * 2 + 256;
            }
        }
        return @max(computeWeightVramBytes(cfg, use_w8), gguf_tensor_bytes + 16 * 1024 * 1024);
    }

    fn sidecarConfigPath(allocator: std.mem.Allocator, fitq_path: []const u8) !?[]u8 {
        const dir = std.fs.path.dirname(fitq_path) orelse return null;
        const cfg_cand = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir});
        if (fileExists(allocator, cfg_cand)) return cfg_cand;
        allocator.free(cfg_cand);
        return null;
    }

    pub fn estimateTotalVramBytes(
        allocator: std.mem.Allocator,
        io: std.Io,
        model_spec: []const u8,
        target_hidden_size: u32,
        target_intermediate_size: u32,
        target_vocab_size: u32,
        max_chunk: u32,
        max_active_seqs: usize,
    ) u64 {
        const use_w8 = resolveUseW8A16();
        var cfg = DFlash2Config{
            .hidden_size = target_hidden_size,
            .intermediate_size = target_intermediate_size,
            .num_attention_heads = 32,
            .num_key_value_heads = 8,
            .head_dim = 128,
            .sliding_window = 2048,
            .vocab_size = target_vocab_size,
            .block_size = 16,
            .is_causal = false,
            .num_target_layers = 5,
        };
        var weights_bytes: u64 = computeWeightVramBytes(cfg, use_w8);
        const trimmed = std.mem.trim(u8, model_spec, " \t\r\n");

        if (std.mem.endsWith(u8, trimmed, ".fitq")) {
            if (fitq.FitqFile.open(allocator, io, trimmed, .{
                .verify_signature = false,
                .verify_weights_sha256 = false,
                .verify_part_gaps = false,
                .verify_tensor_sha256 = false,
                .verify_pad_and_sign_bits = false,
            })) |ff_val| {
                var ff = ff_val;
                defer ff.deinit();
                if (sidecarConfigPath(allocator, trimmed) catch null) |cp| {
                    defer allocator.free(cp);
                    if (DFlash2Config.loadFromFile(allocator, cp)) |c| cfg = c else |_| {}
                } else if (ff.model_config_json) |mj| {
                    if (DFlash2Config.parseJson(allocator, mj)) |c| cfg = c else |_| {}
                }
                weights_bytes = computeWeightVramBytes(cfg, use_w8);
            } else |_| {}
        } else if (std.mem.endsWith(u8, trimmed, ".gguf")) {
            if (gguf.GgufFile.open(allocator, trimmed)) |gf_val| {
                var gf = gf_val;
                defer gf.deinit();
                if (DFlash2Config.parseFromGguf(&gf, target_vocab_size)) |c| cfg = c else |_| {}
                weights_bytes = computeGgufArenaBytes(&gf, cfg, use_w8);
            } else |_| {}
        } else if (fitq.findUniqueFitqFile(allocator, io, trimmed) catch null) |fp| {
            defer allocator.free(fp);
            const cp_cand = std.fmt.allocPrint(allocator, "{s}/config.json", .{trimmed}) catch null;
            defer if (cp_cand) |c| allocator.free(c);
            if (cp_cand) |cp| {
                if (DFlash2Config.loadFromFile(allocator, cp)) |c| cfg = c else |_| {}
            }
            weights_bytes = computeWeightVramBytes(cfg, use_w8);
        } else if (gguf.findPreferredGgufFile(allocator, io, trimmed) catch null) |gp| {
            defer allocator.free(gp);
            if (gguf.GgufFile.open(allocator, gp)) |gf_val| {
                var gf = gf_val;
                defer gf.deinit();
                if (DFlash2Config.parseFromGguf(&gf, target_vocab_size)) |c| cfg = c else |_| {}
                weights_bytes = computeGgufArenaBytes(&gf, cfg, use_w8);
            } else |_| {}
        } else {
            const paths_opt = resolveSpecPaths(allocator, trimmed) catch null;
            defer if (paths_opt) |p| p.deinit(allocator);
            if (paths_opt) |paths| {
                if (paths.config_path) |cp| {
                    if (DFlash2Config.loadFromFile(allocator, cp)) |c| cfg = c else |_| {}
                }
                if (st.SafetensorsFile.open(allocator, paths.safetensors_path)) |sf_val| {
                    var sf = sf_val;
                    defer sf.deinit();
                    weights_bytes = computeSafetensorsWeightVramBytes(&sf, cfg, use_w8);
                } else |_| {
                    weights_bytes = computeWeightVramBytes(cfg, use_w8);
                }
            } else {
                weights_bytes = computeWeightVramBytes(cfg, use_w8);
            }
        }

        const H: u64 = cfg.hidden_size;
        const I: u64 = cfg.intermediate_size;
        const Q: u64 = @as(u64, cfg.num_attention_heads) * cfg.head_dim;
        const KV: u64 = @as(u64, cfg.num_key_value_heads) * cfg.head_dim;
        const num_aux: u64 = cfg.num_target_layers;
        const verify_max: u64 = @max(@as(u64, 16), cfg.block_size);
        const draft_max: u64 = if (verify_max > 1) verify_max - 1 else 15;
        const mc: u64 = @max(verify_max, max_chunk);
        const scratch_bytes: u64 =
            num_aux * mc * H * 2 +
            mc * num_aux * H * 2 +
            mc * H * 4 +
            mc * KV * 4 +
            verify_max * (H * 14 + Q * 4 + KV * 4 + I * 6 + @as(u64, cfg.convProjOutDim()) * 2 + 64) +
            mc * num_aux * H + mc * @max(@as(u64, 1), (num_aux * H) / 32) * 8 +
            draft_max * target_vocab_size * 4 +
            16 * 1024 * 1024;
        const win_blks: u64 = std.math.divCeil(u64, if (cfg.sliding_window > 0) cfg.sliding_window else 2048, 16) catch 128;
        const df_total_blks: u64 = win_blks * max_active_seqs + 16;
        const kv_blk_bytes: u64 = 2 * @as(u64, cfg.num_key_value_heads) * cfg.head_dim * 16 * 2;
        const kv_bytes: u64 = @as(u64, cfg.num_hidden_layers) * df_total_blks * kv_blk_bytes + 8 * 1024 * 1024;
        return weights_bytes + scratch_bytes + kv_bytes;
    }

    pub fn load(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        model_spec: []const u8,
        target_hidden_size: u32,
        target_vocab_size: u32,
    ) !DFlash2Weights {
        const trimmed = std.mem.trimEnd(u8, model_spec, "/");
        if (std.mem.endsWith(u8, trimmed, ".gguf")) {
            return loadGguf(allocator, device, dev_idx, mem_kind, trimmed, target_hidden_size, target_vocab_size);
        }
        if (std.mem.endsWith(u8, trimmed, ".fitq")) {
            const cfg_opt = try sidecarConfigPath(allocator, trimmed);
            defer if (cfg_opt) |cp| allocator.free(cp);
            return loadFitq(allocator, device, dev_idx, mem_kind, trimmed, cfg_opt, target_hidden_size, target_vocab_size);
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        if (fitq.findUniqueFitqFile(allocator, io, trimmed) catch null) |fitq_path| {
            defer allocator.free(fitq_path);
            const cfg_cand = try std.fmt.allocPrint(allocator, "{s}/config.json", .{trimmed});
            defer allocator.free(cfg_cand);
            const cfg_opt: ?[]const u8 = if (fileExists(allocator, cfg_cand)) cfg_cand else null;
            return loadFitq(allocator, device, dev_idx, mem_kind, fitq_path, cfg_opt, target_hidden_size, target_vocab_size);
        }
        if (gguf.findPreferredGgufFile(allocator, io, trimmed) catch null) |gguf_path| {
            defer allocator.free(gguf_path);
            return loadGguf(allocator, device, dev_idx, mem_kind, gguf_path, target_hidden_size, target_vocab_size);
        }
        return loadSafetensors(allocator, device, dev_idx, mem_kind, trimmed, target_hidden_size, target_vocab_size);
    }

    fn loadSafetensors(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        model_spec: []const u8,
        target_hidden_size: u32,
        target_vocab_size: u32,
    ) !DFlash2Weights {
        const paths = try resolveSpecPaths(allocator, model_spec);
        defer paths.deinit(allocator);

        var cfg = if (paths.config_path) |cp|
            try DFlash2Config.loadFromFile(allocator, cp)
        else
            DFlash2Config{};

        if (cfg.hidden_size != target_hidden_size) return error.ShapeMismatch;
        if (cfg.vocab_size > target_vocab_size) return error.ShapeMismatch;

        var sf = try st.SafetensorsFile.open(allocator, paths.safetensors_path);
        defer sf.deinit();

        const use_w8 = resolveUseW8A16();
        const vram_bytes = computeSafetensorsWeightVramBytes(&sf, cfg, use_w8);
        var arena = try arena_mod.VramArena.init(device, dev_idx, vram_bytes, mem_kind);
        errdefer arena.deinit(device);

        const H: usize = cfg.hidden_size;
        const I: usize = cfg.intermediate_size;
        const L: usize = cfg.num_hidden_layers;
        const q_rows: usize = @as(usize, cfg.num_attention_heads) * cfg.head_dim;
        const kv_rows: usize = @as(usize, cfg.num_key_value_heads) * cfg.head_dim;
        const conv_proj_rows: usize = cfg.convProjOutDim();
        const conv_base_elems: usize = 2 * @as(usize, cfg.conv_kernel_size) * H;
        const fc_in_cols: usize = @as(usize, cfg.num_target_layers) * H;
        const R: usize = cfg.selector_rank;
        const V: usize = cfg.vocab_size;

        const layers = try allocator.alloc(DFlash2LayerWeights, L);
        errdefer allocator.free(layers);

        const fc = try uploadStMatrixAuto(allocator, device, &arena, &sf, "fc", H, fc_in_cols, use_w8);
        const hidden_norm = try uploadF16Vec(allocator, device, &arena, &sf, "hidden_norm.weight", H);
        const norm = try uploadF16Vec(allocator, device, &arena, &sf, "norm.weight", H);

        var nbuf: [128]u8 = undefined;
        for (0..L) |l| {
            layers[l] = .{
                .input_layernorm = try uploadF16Vec(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.input_layernorm.weight", .{l}), H),
                .post_attention_layernorm = try uploadF16Vec(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l}), H),
                .attn_conv_base = try uploadF16Vec(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_conv.base_kernel", .{l}), conv_base_elems),
                .attn_conv_proj = try uploadMatrix(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_conv.kernel_projection.weight", .{l}), conv_proj_rows, H, use_w8),
                .q_proj = try uploadStMatrixAuto(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj", .{l}), q_rows, H, use_w8),
                .k_proj = try uploadStMatrixAuto(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj", .{l}), kv_rows, H, use_w8),
                .v_proj = try uploadStMatrixAuto(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj", .{l}), kv_rows, H, use_w8),
                .o_proj = try uploadStMatrixAuto(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj", .{l}), H, q_rows, use_w8),
                .q_norm = try uploadF16Vec(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_norm.weight", .{l}), cfg.head_dim),
                .k_norm = try uploadF16Vec(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_norm.weight", .{l}), cfg.head_dim),
                .mlp_conv_base = try uploadF16Vec(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_conv.base_kernel", .{l}), conv_base_elems),
                .mlp_conv_proj = try uploadMatrix(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}), conv_proj_rows, H, use_w8),
                .gate_proj = try uploadStMatrixAuto(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate_proj", .{l}), I, H, use_w8),
                .up_proj = try uploadStMatrixAuto(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.up_proj", .{l}), I, H, use_w8),
                .down_proj = try uploadStMatrixAuto(allocator, device, &arena, &sf, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.down_proj", .{l}), H, I, use_w8),
            };
        }

        const selector_hidden_proj = try uploadMatrix(allocator, device, &arena, &sf, "candidate_selector.hidden_projection.weight", R, H, use_w8);
        const selector_pred_cb = try uploadMatrix(allocator, device, &arena, &sf, "candidate_selector.predecessor_codebook", V, R, use_w8);
        const selector_succ_cb = try uploadMatrix(allocator, device, &arena, &sf, "candidate_selector.successor_codebook", V, R, use_w8);

        return .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .use_w8a16 = use_w8,
            .arena = arena,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .layers = layers,
            .selector_hidden_proj = selector_hidden_proj,
            .selector_pred_cb = selector_pred_cb,
            .selector_succ_cb = selector_succ_cb,
        };
    }

    fn loadFitq(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        fitq_path: []const u8,
        config_path_opt: ?[]const u8,
        target_hidden_size: u32,
        target_vocab_size: u32,
    ) !DFlash2Weights {
        const io = std.Io.Threaded.global_single_threaded.io();
        var ff = try fitq.FitqFile.open(allocator, io, fitq_path, .{
            .verify_signature = false,
            .verify_weights_sha256 = false,
            .verify_part_gaps = false,
            .verify_tensor_sha256 = false,
            .verify_pad_and_sign_bits = false,
        });
        defer ff.deinit();

        const cfg = if (config_path_opt) |cp|
            try DFlash2Config.loadFromFile(allocator, cp)
        else if (ff.model_config_json) |mj|
            try DFlash2Config.parseJson(allocator, mj)
        else
            return error.InvalidConfig;

        if (cfg.hidden_size != target_hidden_size) return error.ShapeMismatch;
        if (cfg.vocab_size > target_vocab_size) return error.ShapeMismatch;

        const use_w8 = resolveUseW8A16();
        const vram_bytes = computeWeightVramBytes(cfg, use_w8);
        var arena = try arena_mod.VramArena.init(device, dev_idx, vram_bytes, mem_kind);
        errdefer arena.deinit(device);

        const H: usize = cfg.hidden_size;
        const I: usize = cfg.intermediate_size;
        const L: usize = cfg.num_hidden_layers;
        const q_rows: usize = @as(usize, cfg.num_attention_heads) * cfg.head_dim;
        const kv_rows: usize = @as(usize, cfg.num_key_value_heads) * cfg.head_dim;
        const conv_proj_rows: usize = cfg.convProjOutDim();
        const conv_base_elems: usize = 2 * @as(usize, cfg.conv_kernel_size) * H;
        const fc_in_cols: usize = @as(usize, cfg.num_target_layers) * H;
        const R: usize = cfg.selector_rank;
        const V: usize = cfg.vocab_size;

        const layers = try allocator.alloc(DFlash2LayerWeights, L);
        errdefer allocator.free(layers);

        var sign_cache = std.StringHashMap(arena_mod.VramSlice).init(allocator);
        defer sign_cache.deinit();

        const fc = try uploadFitqLinear(allocator, device, &arena, &ff, &sign_cache, "fc.weight", H, fc_in_cols);
        const hidden_norm = try uploadFitqF16Vec(allocator, device, &arena, &ff, "hidden_norm.weight", H);
        const norm = try uploadFitqF16Vec(allocator, device, &arena, &ff, "norm.weight", H);

        var nbuf: [128]u8 = undefined;
        for (0..L) |l| {
            layers[l] = .{
                .input_layernorm = try uploadFitqF16Vec(allocator, device, &arena, &ff, try std.fmt.bufPrint(&nbuf, "layers.{d}.input_layernorm.weight", .{l}), H),
                .post_attention_layernorm = try uploadFitqF16Vec(allocator, device, &arena, &ff, try std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l}), H),
                .attn_conv_base = try uploadFitqF16Vec(allocator, device, &arena, &ff, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_conv.base_kernel", .{l}), conv_base_elems),
                .attn_conv_proj = try uploadFitqPlainOrDenseW8(allocator, device, &arena, &ff, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_conv.kernel_projection.weight", .{l}), conv_proj_rows, H),
                .q_proj = try uploadFitqLinear(allocator, device, &arena, &ff, &sign_cache, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj.weight", .{l}), q_rows, H),
                .k_proj = try uploadFitqLinear(allocator, device, &arena, &ff, &sign_cache, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj.weight", .{l}), kv_rows, H),
                .v_proj = try uploadFitqLinear(allocator, device, &arena, &ff, &sign_cache, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj.weight", .{l}), kv_rows, H),
                .o_proj = try uploadFitqLinear(allocator, device, &arena, &ff, &sign_cache, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj.weight", .{l}), H, q_rows),
                .q_norm = try uploadFitqF16Vec(allocator, device, &arena, &ff, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_norm.weight", .{l}), cfg.head_dim),
                .k_norm = try uploadFitqF16Vec(allocator, device, &arena, &ff, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_norm.weight", .{l}), cfg.head_dim),
                .mlp_conv_base = try uploadFitqF16Vec(allocator, device, &arena, &ff, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_conv.base_kernel", .{l}), conv_base_elems),
                .mlp_conv_proj = try uploadFitqPlainOrDenseW8(allocator, device, &arena, &ff, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}), conv_proj_rows, H),
                .gate_proj = try uploadFitqLinear(allocator, device, &arena, &ff, &sign_cache, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate_proj.weight", .{l}), I, H),
                .up_proj = try uploadFitqLinear(allocator, device, &arena, &ff, &sign_cache, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.up_proj.weight", .{l}), I, H),
                .down_proj = try uploadFitqLinear(allocator, device, &arena, &ff, &sign_cache, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.down_proj.weight", .{l}), H, I),
            };
        }

        const selector_hidden_proj = try uploadFitqPlainOrDenseW8(allocator, device, &arena, &ff, "candidate_selector.hidden_projection.weight", R, H);
        const selector_pred_cb = try uploadFitqPlainOrDenseW8(allocator, device, &arena, &ff, "candidate_selector.predecessor_codebook", V, R);
        const selector_succ_cb = try uploadFitqPlainOrDenseW8(allocator, device, &arena, &ff, "candidate_selector.successor_codebook", V, R);

        return .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .use_w8a16 = use_w8,
            .arena = arena,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .layers = layers,
            .selector_hidden_proj = selector_hidden_proj,
            .selector_pred_cb = selector_pred_cb,
            .selector_succ_cb = selector_succ_cb,
        };
    }

    fn loadGguf(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        gguf_path: []const u8,
        target_hidden_size: u32,
        target_vocab_size: u32,
    ) !DFlash2Weights {
        var gf = try gguf.GgufFile.open(allocator, gguf_path);
        defer gf.deinit();

        const cfg = try DFlash2Config.parseFromGguf(&gf, target_vocab_size);
        if (cfg.hidden_size != target_hidden_size) return error.ShapeMismatch;
        if (cfg.vocab_size > target_vocab_size) return error.ShapeMismatch;

        const use_w8 = resolveUseW8A16();
        const vram_bytes = computeGgufArenaBytes(&gf, cfg, use_w8);
        var arena = try arena_mod.VramArena.init(device, dev_idx, vram_bytes, mem_kind);
        errdefer arena.deinit(device);

        const H: usize = cfg.hidden_size;
        const I: usize = cfg.intermediate_size;
        const L: usize = cfg.num_hidden_layers;
        const q_rows: usize = @as(usize, cfg.num_attention_heads) * cfg.head_dim;
        const kv_rows: usize = @as(usize, cfg.num_key_value_heads) * cfg.head_dim;
        const conv_proj_rows: usize = cfg.convProjOutDim();
        const conv_base_elems: usize = 2 * @as(usize, cfg.conv_kernel_size) * H;
        const fc_in_cols: usize = @as(usize, cfg.num_target_layers) * H;
        const R: usize = cfg.selector_rank;
        const V: usize = cfg.vocab_size;

        const layers = try allocator.alloc(DFlash2LayerWeights, L);
        errdefer allocator.free(layers);

        const fc = try uploadGgufLinear(allocator, device, &arena, &gf, "fc.weight", H, fc_in_cols, use_w8);
        const hidden_norm = try uploadGgufF16Vec(allocator, device, &arena, &gf, "enc.output_norm.weight", H);
        const norm = try uploadGgufF16Vec(allocator, device, &arena, &gf, "output_norm.weight", H);

        var nbuf: [128]u8 = undefined;
        for (0..L) |l| {
            layers[l] = .{
                .input_layernorm = try uploadGgufF16Vec(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_norm.weight", .{l}), H),
                .post_attention_layernorm = try uploadGgufF16Vec(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_norm.weight", .{l}), H),
                .attn_conv_base = try uploadGgufF16Vec(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_conv_base", .{l}), conv_base_elems),
                .attn_conv_proj = try uploadGgufDense(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_conv_proj.weight", .{l}), conv_proj_rows, H, use_w8),
                .q_proj = try uploadGgufLinear(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_q.weight", .{l}), q_rows, H, use_w8),
                .k_proj = try uploadGgufLinear(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_k.weight", .{l}), kv_rows, H, use_w8),
                .v_proj = try uploadGgufLinear(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_v.weight", .{l}), kv_rows, H, use_w8),
                .o_proj = try uploadGgufLinear(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_output.weight", .{l}), H, q_rows, use_w8),
                .q_norm = try uploadGgufF16Vec(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_q_norm.weight", .{l}), cfg.head_dim),
                .k_norm = try uploadGgufF16Vec(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_k_norm.weight", .{l}), cfg.head_dim),
                .mlp_conv_base = try uploadGgufF16Vec(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_conv_base", .{l}), conv_base_elems),
                .mlp_conv_proj = try uploadGgufDense(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_conv_proj.weight", .{l}), conv_proj_rows, H, use_w8),
                .gate_proj = try uploadGgufLinear(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_gate.weight", .{l}), I, H, use_w8),
                .up_proj = try uploadGgufLinear(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_up.weight", .{l}), I, H, use_w8),
                .down_proj = try uploadGgufLinear(allocator, device, &arena, &gf, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_down.weight", .{l}), H, I, use_w8),
            };
        }

        const selector_hidden_proj = try uploadGgufDense(allocator, device, &arena, &gf, "selector_hidden.weight", R, H, use_w8);
        const selector_pred_cb = try uploadGgufDense(allocator, device, &arena, &gf, "selector_predecessor.weight", V, R, use_w8);
        const selector_succ_cb = try uploadGgufDense(allocator, device, &arena, &gf, "selector_successor.weight", V, R, use_w8);

        return .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .use_w8a16 = use_w8,
            .arena = arena,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .layers = layers,
            .selector_hidden_proj = selector_hidden_proj,
            .selector_pred_cb = selector_pred_cb,
            .selector_succ_cb = selector_succ_cb,
        };
    }

    pub fn deinit(self: *DFlash2Weights) void {
        self.allocator.free(self.layers);
        self.arena.deinit(self.device);
    }
};

pub const ResolvedPaths = struct {
    safetensors_path: []u8,
    config_path: ?[]u8,

    pub fn deinit(self: ResolvedPaths, allocator: std.mem.Allocator) void {
        allocator.free(self.safetensors_path);
        if (self.config_path) |cp| allocator.free(cp);
    }
};

fn fileExists(allocator: std.mem.Allocator, path: []const u8) bool {
    const z = allocator.alloc(u8, path.len + 1) catch return false;
    defer allocator.free(z);
    @memcpy(z[0..path.len], path);
    z[path.len] = 0;
    const z_ptr: [*:0]const u8 = @ptrCast(z.ptr);
    if (std.c.fopen(z_ptr, "rb")) |fp| {
        _ = std.c.fclose(fp);
        return true;
    }
    return false;
}

pub fn resolveSpecPaths(allocator: std.mem.Allocator, model_spec: []const u8) !ResolvedPaths {
    const trimmed = std.mem.trimEnd(u8, model_spec, "/");
    if (std.mem.endsWith(u8, trimmed, ".safetensors")) {
        const st_dup = try allocator.dupe(u8, trimmed);
        errdefer allocator.free(st_dup);
        var cfg_opt: ?[]u8 = null;
        if (std.mem.lastIndexOfScalar(u8, trimmed, '/')) |slash| {
            const dir = if (slash == 0) "/" else trimmed[0..slash];
            const cand = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir});
            if (fileExists(allocator, cand)) {
                cfg_opt = cand;
            } else {
                allocator.free(cand);
            }
        }
        return .{ .safetensors_path = st_dup, .config_path = cfg_opt };
    }

    const st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{trimmed});
    errdefer allocator.free(st_path);
    const cfg_cand = try std.fmt.allocPrint(allocator, "{s}/config.json", .{trimmed});
    errdefer allocator.free(cfg_cand);
    const has_cfg = fileExists(allocator, cfg_cand);
    if (!has_cfg) allocator.free(cfg_cand);
    return .{
        .safetensors_path = st_path,
        .config_path = if (has_cfg) cfg_cand else null,
    };
}

fn lookupTensorReq(sf: *const st.SafetensorsFile, name: []const u8) !struct { meta: *const st.TensorMeta, bytes: []const u8 } {
    const tm = sf.getTensor(name) orelse {
        std.debug.print("Missing DFlash2 tensor '{s}'\n", .{name});
        return error.MissingTensor;
    };
    return .{ .meta = tm, .bytes = sf.tensorBytes(tm) };
}

fn uploadF16Vec(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    sf: *const st.SafetensorsFile,
    name: []const u8,
    expected_elems: usize,
) !arena_mod.VramSlice {
    const res = try lookupTensorReq(sf, name);
    if (res.meta.numel() != expected_elems) return error.ShapeMismatch;
    const f16_bytes = try st_dir.tensorBytesConverted(allocator, .{ .meta = res.meta, .bytes = res.bytes }, .f16);
    defer allocator.free(f16_bytes);
    const sl = try arena.alloc(@max(f16_bytes.len, 64), 256);
    try arena.copyIn(device, sl, f16_bytes);
    return sl;
}

fn readElemAsF32(dtype: st.DType, raw: []const u8, idx: usize) !f32 {
    return switch (dtype) {
        .bf16 => util.common.bf16BitsToF32(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)))),
        .f32 => @bitCast(std.mem.readInt(u32, raw[idx * 4 ..][0..4], .little)),
        else => error.UnsupportedDTypeConversion,
    };
}

fn uploadMatrix(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    sf: *const st.SafetensorsFile,
    name: []const u8,
    rows: usize,
    cols: usize,
    use_w8: bool,
) !DFlash2Matrix {
    const res = try lookupTensorReq(sf, name);
    if (res.meta.ndim != 2 or res.meta.shape[0] != rows or res.meta.shape[1] != cols) {
        std.debug.print("DFlash2 shape mismatch on '{s}': expected [{d}, {d}], got [{d}, {d}]\n", .{
            name, rows, cols, res.meta.shape[0], res.meta.shape[1],
        });
        return error.ShapeMismatch;
    }

    if (!use_w8) {
        const f16_bytes = try st_dir.tensorBytesConverted(allocator, .{ .meta = res.meta, .bytes = res.bytes }, .f16);
        defer allocator.free(f16_bytes);
        const sl = try arena.alloc(@max(f16_bytes.len, 64), 256);
        try arena.copyIn(device, sl, f16_bytes);
        return .{
            .data = .{ .f16 = sl },
            .rows = @intCast(rows),
            .cols = @intCast(cols),
        };
    }

    const q_u8 = try allocator.alignedAlloc(u8, .fromByteUnits(64), rows * cols);
    defer allocator.free(q_u8);
    const scales = try allocator.alignedAlloc(f32, .fromByteUnits(64), rows);
    defer allocator.free(scales);

    for (0..rows) |r| {
        const row_off = r * cols;
        var max_abs: f32 = 0.0;
        for (0..cols) |c| {
            const v = try readElemAsF32(res.meta.dtype, res.bytes, row_off + c);
            const av = @abs(v);
            if (av > max_abs) max_abs = av;
        }
        const scale: f32 = if (max_abs > 0.0) max_abs / 127.0 else 1.0;
        const inv_scale: f32 = 1.0 / scale;
        scales[r] = scale;
        for (0..cols) |c| {
            const v = try readElemAsF32(res.meta.dtype, res.bytes, row_off + c);
            const q_i = @as(i32, @intFromFloat(@round(v * inv_scale)));
            const q_clamped = @max(@as(i32, -127), @min(@as(i32, 127), q_i));
            q_u8[row_off + c] = @intCast(q_clamped + 128);
        }
    }

    const q_sl = try arena.alloc(@max(q_u8.len, 64), 256);
    try arena.copyIn(device, q_sl, q_u8);
    const sc_bytes = std.mem.sliceAsBytes(scales);
    const sc_sl = try arena.alloc(@max(sc_bytes.len, 64), 256);
    try arena.copyIn(device, sc_sl, sc_bytes);

    return .{
        .data = .{ .w8 = .{ .q_u8 = q_sl, .row_scale = sc_sl } },
        .rows = @intCast(rows),
        .cols = @intCast(cols),
    };
}

fn uploadStMatrixAuto(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    sf: *const st.SafetensorsFile,
    base: []const u8,
    rows: usize,
    cols: usize,
    use_w8: bool,
) !DFlash2Matrix {
    var nb: [192]u8 = undefined;
    const pk_name = try std.fmt.bufPrint(&nb, "{s}.weight_packed", .{base});
    if (sf.getTensor(pk_name)) |pk_tm| {
        if (pk_tm.dtype != .u8 or pk_tm.ndim != 2 or pk_tm.shape[0] != rows or pk_tm.shape[1] * 2 != cols) {
            return error.ShapeMismatch;
        }
        if ((cols % abi.HIX2_FQ4_GROUP_SIZE) != 0) return error.ShapeMismatch;
        const ng = cols / abi.HIX2_FQ4_GROUP_SIZE;
        var nb_s: [192]u8 = undefined;
        var nb_o: [192]u8 = undefined;
        const sc_res = try lookupTensorReq(sf, try std.fmt.bufPrint(&nb_s, "{s}.weight_scale", .{base}));
        const off_res = try lookupTensorReq(sf, try std.fmt.bufPrint(&nb_o, "{s}.weight_offset", .{base}));
        if (sc_res.meta.ndim != 2 or sc_res.meta.shape[0] != rows or sc_res.meta.shape[1] != ng) return error.ShapeMismatch;
        if (off_res.meta.ndim != 2 or off_res.meta.shape[0] != rows or off_res.meta.shape[1] != ng) return error.ShapeMismatch;

        const sc_f16 = try st_dir.tensorBytesConverted(allocator, .{ .meta = sc_res.meta, .bytes = sc_res.bytes }, .f16);
        defer allocator.free(sc_f16);
        const off_f16 = try st_dir.tensorBytesConverted(allocator, .{ .meta = off_res.meta, .bytes = off_res.bytes }, .f16);
        defer allocator.free(off_f16);
        const desc = try fq4_layout.allocUploadKTile32(
            allocator,
            device,
            arena,
            sf.tensorBytes(pk_tm),
            sc_f16,
            off_f16,
            @intCast(rows),
            @intCast(cols),
            abi.HIX2_FQ4_GROUP_SIZE,
            256,
        );

        return .{
            .data = .{ .fq4 = desc },
            .rows = @intCast(rows),
            .cols = @intCast(cols),
        };
    }
    const w_name = try std.fmt.bufPrint(&nb, "{s}.weight", .{base});
    return uploadMatrix(allocator, device, arena, sf, w_name, rows, cols, use_w8);
}

fn uploadFitqF16Vec(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    ff: *const fitq.FitqFile,
    name: []const u8,
    expected_elems: usize,
) !arena_mod.VramSlice {
    const rec = try ff.requireRecord(name);
    if (rec.payload != .exact) return error.UnexpectedFitqKind;
    const ex = rec.payload.exact;
    if (rec.numel() != expected_elems) return error.ShapeMismatch;
    const raw = ff.partBytes(ex.data);
    const f16_buf = try allocator.alloc(u16, expected_elems);
    defer allocator.free(f16_buf);
    switch (ex.dtype) {
        .F16 => @memcpy(std.mem.sliceAsBytes(f16_buf), raw),
        .BF16 => for (0..expected_elems) |i| {
            const b = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            f16_buf[i] = @bitCast(@as(f16, @floatCast(fitq.bf16ToF32(b))));
        },
        .F32 => for (0..expected_elems) |i| {
            const f: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            f16_buf[i] = @bitCast(@as(f16, @floatCast(f)));
        },
        else => return error.UnsupportedDTypeConversion,
    }
    return arena.allocUpload(device, std.mem.sliceAsBytes(f16_buf), 256);
}

fn uploadFitqPlainOrDenseW8(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    ff: *const fitq.FitqFile,
    name: []const u8,
    rows: usize,
    cols: usize,
) !DFlash2Matrix {
    const rec = try ff.requireRecord(name);
    if (rec.shape.len != 2 or rec.shape[0] != rows or rec.shape[1] != cols) return error.ShapeMismatch;
    switch (rec.payload) {
        .plain8 => |p8| {
            if (p8.rot_in != 1 or p8.rot_out != 1) return error.UnsupportedFitqMatrixKind;
            const srow_u16 = try ff.partU16Slice(p8.s_row);
            const scales = try allocator.alloc(f32, rows);
            defer allocator.free(scales);
            for (0..rows) |r| scales[r] = fitq.f16ToF32(srow_u16[r]);
            const q_sl = try arena.allocUpload(device, ff.partBytes(p8.u8_part), 256);
            const sc_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(scales), 256);
            return .{
                .data = .{ .w8 = .{ .q_u8 = q_sl, .row_scale = sc_sl } },
                .rows = @intCast(rows),
                .cols = @intCast(cols),
            };
        },
        .exact => |ex| {
            const raw = ff.partBytes(ex.data);
            const dt: st.DType = switch (ex.dtype) {
                .F16 => .f16,
                .BF16 => .bf16,
                .F32 => .f32,
                else => return error.UnsupportedDTypeConversion,
            };
            return uploadDenseFromRaw(allocator, device, arena, dt, raw, rows, cols, true);
        },
        else => return error.UnsupportedFitqMatrixKind,
    }
}

fn uploadFitqLinear(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    ff: *const fitq.FitqFile,
    sign_cache: *std.StringHashMap(arena_mod.VramSlice),
    name: []const u8,
    rows: usize,
    cols: usize,
) !DFlash2Matrix {
    const rec = try ff.requireRecord(name);
    if (rec.shape.len != 2 or rec.shape[0] != rows or rec.shape[1] != cols) return error.ShapeMismatch;
    switch (rec.payload) {
        .@"packed" => |pk| {
            const code_id: u32 = switch (pk.code) {
                .t2 => abi.HIX2_FITQ_CODE_T2,
                .t2p5 => abi.HIX2_FITQ_CODE_T2P5,
                .t3 => abi.HIX2_FITQ_CODE_T3,
                .t3p5 => abi.HIX2_FITQ_CODE_T3P5,
                .t4 => abi.HIX2_FITQ_CODE_T4,
                .t5 => abi.HIX2_FITQ_CODE_T5,
                .t6 => abi.HIX2_FITQ_CODE_T6,
            };
            const qdata_sl = try arena.allocUpload(device, ff.partBytes(pk.streams), 256);
            const srow_u16 = try ff.partU16Slice(pk.s_row);
            const eff_sc = try allocator.alloc(f32, rows);
            defer allocator.free(eff_sc);
            for (0..rows) |r| eff_sc[r] = pk.unit * fitq.f16ToF32(srow_u16[r]);
            const eff_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(eff_sc), 256);

            var sign_in_va: u64 = 0;
            if (pk.rot_in > 1) {
                const sname = pk.sign_in orelse return error.MissingFitqSignIn;
                if (sign_cache.get(sname)) |cached| {
                    sign_in_va = cached.va;
                } else {
                    const srec = try ff.requireRecord(sname);
                    if (srec.payload != .signs) return error.InvalidFitqSigns;
                    const sl = try arena.allocUpload(device, ff.partBytes(srec.payload.signs.bits), 64);
                    try sign_cache.put(sname, sl);
                    sign_in_va = sl.va;
                }
            }
            var out_signs_va: u64 = 0;
            if (pk.rot_out > 1) {
                const osp = pk.out_signs orelse return error.MissingFitqOutSigns;
                out_signs_va = (try arena.allocUpload(device, ff.partBytes(osp), 64)).va;
            }
            return .{
                .data = .{ .fitq = .{
                    .qdata_va = qdata_sl.va,
                    .eff_scale_va = eff_sl.va,
                    .sign_in_va = sign_in_va,
                    .out_signs_va = out_signs_va,
                    .r_total = @intCast(rows),
                    .k_cols = @intCast(cols),
                    .code = code_id,
                    .rot_in = pk.rot_in,
                    .rot_out = pk.rot_out,
                    .flags = if (pk.rot_out > 1) abi.HIX2_FITQ_FLAG_OUT_ROT else 0,
                    .pad = .{ 0, 0 },
                } },
                .rows = @intCast(rows),
                .cols = @intCast(cols),
            };
        },
        .plain8 => |p8| {
            const qdata_sl = try arena.allocUpload(device, ff.partBytes(p8.u8_part), 256);
            const srow_u16 = try ff.partU16Slice(p8.s_row);
            const eff_sc = try allocator.alloc(f32, rows);
            defer allocator.free(eff_sc);
            for (0..rows) |r| eff_sc[r] = fitq.f16ToF32(srow_u16[r]);
            const eff_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(eff_sc), 256);
            var sign_in_va: u64 = 0;
            if (p8.rot_in > 1) {
                const sname = p8.sign_in orelse return error.MissingFitqSignIn;
                if (sign_cache.get(sname)) |cached| {
                    sign_in_va = cached.va;
                } else {
                    const srec = try ff.requireRecord(sname);
                    if (srec.payload != .signs) return error.InvalidFitqSigns;
                    const sl = try arena.allocUpload(device, ff.partBytes(srec.payload.signs.bits), 64);
                    try sign_cache.put(sname, sl);
                    sign_in_va = sl.va;
                }
            }
            var out_signs_va: u64 = 0;
            if (p8.rot_out > 1) {
                const osp = p8.out_signs orelse return error.MissingFitqOutSigns;
                out_signs_va = (try arena.allocUpload(device, ff.partBytes(osp), 64)).va;
            }
            return .{
                .data = .{ .fitq = .{
                    .qdata_va = qdata_sl.va,
                    .eff_scale_va = eff_sl.va,
                    .sign_in_va = sign_in_va,
                    .out_signs_va = out_signs_va,
                    .r_total = @intCast(rows),
                    .k_cols = @intCast(cols),
                    .code = abi.HIX2_FITQ_CODE_PLAIN8,
                    .rot_in = p8.rot_in,
                    .rot_out = p8.rot_out,
                    .flags = if (p8.rot_out > 1) abi.HIX2_FITQ_FLAG_OUT_ROT else 0,
                    .pad = .{ 0, 0 },
                } },
                .rows = @intCast(rows),
                .cols = @intCast(cols),
            };
        },
        else => return error.UnsupportedFitqMatrixKind,
    }
}

fn uploadGgufF16Vec(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    gf: *const gguf.GgufFile,
    name: []const u8,
    expected_elems: usize,
) !arena_mod.VramSlice {
    const info = gf.findTensor(name) orelse return error.MissingTensor;
    var numel: usize = 1;
    for (info.shapeSlice()) |d| numel *= @intCast(d);
    if (numel != expected_elems) return error.ShapeMismatch;
    const raw = gf.tensorData(info);
    const f16_buf = try allocator.alloc(u16, expected_elems);
    defer allocator.free(f16_buf);
    switch (info.ggml_type) {
        .f16 => @memcpy(std.mem.sliceAsBytes(f16_buf), raw),
        .bf16 => for (0..expected_elems) |i| {
            const b = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            f16_buf[i] = @bitCast(@as(f16, @floatCast(fitq.bf16ToF32(b))));
        },
        .f32 => for (0..expected_elems) |i| {
            const f: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            f16_buf[i] = @bitCast(@as(f16, @floatCast(f)));
        },
        else => return error.UnsupportedDTypeConversion,
    }
    return arena.allocUpload(device, std.mem.sliceAsBytes(f16_buf), 256);
}

fn uploadGgufDense(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    gf: *const gguf.GgufFile,
    name: []const u8,
    rows: usize,
    cols: usize,
    use_w8: bool,
) !DFlash2Matrix {
    const info = gf.findTensor(name) orelse return error.MissingTensor;
    if (info.n_dims != 2 or info.dims[0] != cols or info.dims[1] != rows) return error.ShapeMismatch;
    const raw = gf.tensorData(info);
    const dt: st.DType = switch (info.ggml_type) {
        .f16 => .f16,
        .bf16 => .bf16,
        .f32 => .f32,
        else => return error.UnsupportedDTypeConversion,
    };
    return uploadDenseFromRaw(allocator, device, arena, dt, raw, rows, cols, use_w8);
}

fn uploadGgufLinear(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    gf: *const gguf.GgufFile,
    name: []const u8,
    rows: usize,
    cols: usize,
    use_w8: bool,
) !DFlash2Matrix {
    const info = gf.findTensor(name) orelse return error.MissingTensor;
    if (info.n_dims != 2 or info.dims[0] != cols or info.dims[1] != rows) return error.ShapeMismatch;
    if (ggml_quant.GgmlKind.fromGgufType(info.ggml_type) != null) {
        var rep = try ggml_quant.repackFromGgufTensor(allocator, gf, info);
        defer rep.deinit(allocator);
        const blob = try ggml_quant.buildGgmlBlob(allocator, &.{rep});
        defer allocator.free(blob);
        const sl = try arena.allocUpload(device, blob, 256);
        var descs: [1]abi.Hix2GgmlDesc = undefined;
        _ = try ggml_quant.fillGgmlDescsFromBlob(blob, sl.va, &descs);
        return .{
            .data = .{ .ggml = descs[0] },
            .rows = @intCast(rows),
            .cols = @intCast(cols),
        };
    }
    return uploadGgufDense(allocator, device, arena, gf, name, rows, cols, use_w8);
}

fn uploadDenseFromRaw(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    dtype: st.DType,
    raw: []const u8,
    rows: usize,
    cols: usize,
    use_w8: bool,
) !DFlash2Matrix {
    if (!use_w8) {
        const f16_buf = try allocator.alloc(u16, rows * cols);
        defer allocator.free(f16_buf);
        for (0..rows * cols) |i| {
            const v = try readElemAsF32(dtype, raw, i);
            f16_buf[i] = @bitCast(@as(f16, @floatCast(v)));
        }
        const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(f16_buf), 256);
        return .{ .data = .{ .f16 = sl }, .rows = @intCast(rows), .cols = @intCast(cols) };
    }
    const q_u8 = try allocator.alignedAlloc(u8, .fromByteUnits(64), rows * cols);
    defer allocator.free(q_u8);
    const scales = try allocator.alignedAlloc(f32, .fromByteUnits(64), rows);
    defer allocator.free(scales);
    for (0..rows) |r| {
        const row_off = r * cols;
        var max_abs: f32 = 0.0;
        for (0..cols) |c| {
            max_abs = @max(max_abs, @abs(try readElemAsF32(dtype, raw, row_off + c)));
        }
        const scale: f32 = if (max_abs > 0.0) max_abs / 127.0 else 1.0;
        const inv_scale: f32 = 1.0 / scale;
        scales[r] = scale;
        for (0..cols) |c| {
            const v = try readElemAsF32(dtype, raw, row_off + c);
            const q_i = @as(i32, @intFromFloat(@round(v * inv_scale)));
            const q_clamped = @max(@as(i32, -127), @min(@as(i32, 127), q_i));
            q_u8[row_off + c] = @intCast(q_clamped + 128);
        }
    }
    const q_sl = try arena.allocUpload(device, q_u8, 256);
    const sc_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(scales), 256);
    return .{
        .data = .{ .w8 = .{ .q_u8 = q_sl, .row_scale = sc_sl } },
        .rows = @intCast(rows),
        .cols = @intCast(cols),
    };
}

test "DFlash2Config parses Muse-Glimmer-1.5 block_size=16 schema" {
    const sample =
        \\{
        \\  "hidden_size": 6656,
        \\  "intermediate_size": 19968,
        \\  "num_hidden_layers": 5,
        \\  "num_attention_heads": 32,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "rms_norm_eps": 1e-5,
        \\  "vocab_size": 202048,
        \\  "is_causal": false,
        \\  "sliding_window": 2048,
        \\  "rope_parameters": {"rope_theta": 500000.0},
        \\  "dflash_config": {
        \\    "block_size": 16,
        \\    "mask_token_id": 201818,
        \\    "target_layer_ids": [1, 13, 25, 37, 49],
        \\    "conv_kernel_size": 2,
        \\    "conv_group_size": 16,
        \\    "selector_rank": 256,
        \\    "selector_top_k": 16
        \\  }
        \\}
    ;
    const cfg = try DFlash2Config.parseJson(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(u32, 6656), cfg.hidden_size);
    try std.testing.expectEqual(@as(u32, 16), cfg.block_size);
    try std.testing.expectEqual(@as(u32, 15), cfg.numDraftTokens());
    try std.testing.expectEqual(false, cfg.is_causal);
    try std.testing.expectEqual(@as(u32, 201818), cfg.mask_token_id);
    try std.testing.expectEqual(@as(f32, 500_000.0), cfg.rope_theta);
    try std.testing.expectEqualSlices(u32, &.{ 1, 13, 25, 37, 49 }, cfg.target_layer_ids[0..cfg.num_target_layers]);
}

test "DFlash2Config parses RadixArk Qwen4-35B-A3B-Dflash2 schema" {
    const sample =
        \\{
        \\  "hidden_size": 2048,
        \\  "vocab_size": 248320,
        \\  "draft_vocab_size": 248320,
        \\  "num_hidden_layers": 5,
        \\  "intermediate_size": 6144,
        \\  "rms_norm_eps": 1e-6,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 128,
        \\  "is_causal": true,
        \\  "sliding_window": 2048,
        \\  "rope_theta": 10000000,
        \\  "dflash_config": {
        \\    "block_size": 8,
        \\    "target_layer_ids": [19, 23, 27, 31, 35],
        \\    "mask_token_id": 248077,
        \\    "conv_kernel_size": 2,
        \\    "conv_group_size": 16,
        \\    "selector_rank": 256,
        \\    "selector_top_k": 16,
        \\    "output_multiplier": 1.0,
        \\    "final_logit_softcapping": null
        \\  }
        \\}
    ;
    const cfg = try DFlash2Config.parseJson(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(u32, 8), cfg.block_size);
    try std.testing.expectEqual(@as(u32, 7), cfg.numDraftTokens());
    try std.testing.expectEqual(@as(u32, 5), cfg.num_target_layers);
    try std.testing.expectEqualSlices(u32, &.{ 19, 23, 27, 31, 35 }, cfg.target_layer_ids[0..cfg.num_target_layers]);
    try std.testing.expectEqual(@as(u32, 512), cfg.convProjOutDim());
    try std.testing.expectEqual(@as(u32, 248077), cfg.mask_token_id);
    try std.testing.expectEqual(true, cfg.is_causal);
}
