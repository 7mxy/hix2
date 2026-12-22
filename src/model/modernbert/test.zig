const std = @import("std");
const cfg_mod = @import("config.zig");
const loader_mod = @import("loader.zig");
const engine_mod = @import("engine.zig");
const tokenizer_mod = @import("../../loader/tokenizer.zig");
const spotlight_types = @import("../spotlight_types.zig");
const cpu_pool = @import("../../cpu/pool.zig");

fn detF32(seed: *u32, scale: f32) f32 {
    var s = seed.*;
    if (s == 0) s = 1;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    seed.* = s;
    const v: i32 = @as(i32, @intCast(s % 201)) - 100;
    return @as(f32, @floatFromInt(v)) * scale;
}

fn fillDet(slice: []f32, seed: *u32, scale: f32) void {
    for (slice) |*x| x.* = detF32(seed, scale);
}

fn makeSyntheticWeights(
    allocator: std.mem.Allocator,
    cfg: *const cfg_mod.ModernBertConfig,
    seed_init: u32,
) !loader_mod.ModernBertWeights {
    var seed = seed_init;
    const h: usize = cfg.hidden_size;
    const inter: usize = cfg.intermediate_size;
    const vocab: usize = cfg.vocab_size;
    const labels: usize = cfg.num_labels;

    var w = loader_mod.ModernBertWeights{ .allocator = allocator };
    errdefer w.deinit();

    w.tok_embeddings = try allocator.alloc(f32, vocab * h);
    fillDet(w.tok_embeddings, &seed, 0.02);

    w.emb_norm_w = try allocator.alloc(f32, h);
    @memset(w.emb_norm_w, 1.0);

    w.layers = try allocator.alloc(loader_mod.LayerWeights, cfg.num_hidden_layers);
    @memset(w.layers, .{});

    for (0..cfg.num_hidden_layers) |li| {
        const lw = &w.layers[li];
        if (li > 0) {
            const an = try allocator.alloc(f32, h);
            @memset(an, 1.0);
            lw.attn_norm_w = an;
        }
        lw.wqkv_w = try allocator.alloc(f32, 3 * h * h);
        fillDet(lw.wqkv_w, &seed, 0.015);

        lw.wo_w = try allocator.alloc(f32, h * h);
        fillDet(lw.wo_w, &seed, 0.015);

        lw.mlp_norm_w = try allocator.alloc(f32, h);
        @memset(lw.mlp_norm_w, 1.0);

        lw.wi_w = try allocator.alloc(f32, 2 * inter * h);
        fillDet(lw.wi_w, &seed, 0.015);

        lw.wo_mlp_w = try allocator.alloc(f32, h * inter);
        fillDet(lw.wo_mlp_w, &seed, 0.015);
    }

    w.final_norm_w = try allocator.alloc(f32, h);
    @memset(w.final_norm_w, 1.0);

    w.head_dense_w = try allocator.alloc(f32, h * h);
    fillDet(w.head_dense_w, &seed, 0.02);

    w.head_norm_w = try allocator.alloc(f32, h);
    @memset(w.head_norm_w, 1.0);

    w.classifier_w = try allocator.alloc(f32, labels * h);
    fillDet(w.classifier_w, &seed, 0.03);

    const cb = try allocator.alloc(f32, labels);
    cb[0] = 0.05;
    cb[1] = -0.02;
    w.classifier_b = cb;

    return w;
}

test "ModernBertConfig parses ctxprune-small config.json accurately" {
    const a = std.testing.allocator;
    const json =
        \\{
        \\  "architectures": ["ModernBertForTokenClassification"],
        \\  "model_type": "modernbert",
        \\  "hidden_size": 384,
        \\  "intermediate_size": 1152,
        \\  "num_hidden_layers": 22,
        \\  "num_attention_heads": 6,
        \\  "vocab_size": 256000,
        \\  "max_position_embeddings": 8192,
        \\  "global_attn_every_n_layers": 3,
        \\  "local_attention": 128,
        \\  "norm_eps": 1e-5,
        \\  "norm_bias": false,
        \\  "mlp_bias": false,
        \\  "attention_bias": false,
        \\  "classifier_bias": false,
        \\  "id2label": {"0": "drop", "1": "keep"},
        \\  "bos_token_id": 2,
        \\  "eos_token_id": 1,
        \\  "pad_token_id": 0,
        \\  "mask_token_id": 4,
        \\  "rope_parameters": {
        \\    "full_attention": {"rope_theta": 160000, "rope_type": "default"},
        \\    "sliding_attention": {"rope_theta": 160000, "rope_type": "default"}
        \\  }
        \\}
    ;
    const cfg = try cfg_mod.ModernBertConfig.parseFromJson(a, json);
    try std.testing.expectEqual(@as(u32, 384), cfg.hidden_size);
    try std.testing.expectEqual(@as(u32, 64), cfg.head_dim);
    try std.testing.expectEqual(@as(u32, 64), cfg.slidingWindowHalf());
    try std.testing.expectEqual(@as(u32, 1), cfg.keep_label_id);
    try std.testing.expectEqual(@as(f64, 160000.0), cfg.ropeThetaForLayer(0));
    try std.testing.expect(cfg.isFullLayer(0));
    try std.testing.expect(!cfg.isFullLayer(1));
    try std.testing.expect(!cfg.isFullLayer(2));
    try std.testing.expect(cfg.isFullLayer(3));
    try std.testing.expect(cfg.isFullLayer(21));
}

test "ModernBert kernels: LayerNorm, GEMM, and rotate_half RoPE match FP64 reference" {
    const a = std.testing.allocator;
    const pool = try cpu_pool.ThreadPool.init(a, 2);
    defer pool.deinit();

    // 1. LayerNorm
    var x = [_]f32{ 1.0, -2.0, 3.5, 0.5, -1.0, 2.0, 0.0, 4.0 };
    const w = [_]f32{ 1.2, 0.8, 1.0, 1.5, 0.9, 1.1, 1.0, 0.7 };
    var out: [8]f32 = undefined;
    engine_mod.layerNormRows(pool, &x, &w, null, &out, 1, 8, 1e-5);

    var mean: f64 = 0.0;
    for (x) |v| mean += v;
    mean /= 8.0;
    var var_sum: f64 = 0.0;
    for (x) |v| var_sum += (v - mean) * (v - mean);
    const inv_std = 1.0 / @sqrt(var_sum / 8.0 + 1e-5);
    for (0..8) |i| {
        const ref: f32 = @floatCast((@as(f64, x[i]) - mean) * inv_std * @as(f64, w[i]));
        try std.testing.expectApproxEqAbs(ref, out[i], 1e-5);
    }

    // 2. GEMM [5, 11] x [7, 11]^T + bias
    var seed: u32 = 77;
    var gx: [5 * 11]f32 = undefined;
    var gw: [7 * 11]f32 = undefined;
    var gb: [7]f32 = undefined;
    var go: [5 * 7]f32 = undefined;
    fillDet(&gx, &seed, 0.1);
    fillDet(&gw, &seed, 0.1);
    fillDet(&gb, &seed, 0.05);
    engine_mod.gemmF32(pool, &gx, &gw, &gb, &go, 5, 7, 11);
    for (0..5) |m| {
        for (0..7) |n| {
            var ref: f64 = gb[n];
            for (0..11) |k| {
                ref += @as(f64, gx[m * 11 + k]) * @as(f64, gw[n * 11 + k]);
            }
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), go[m * 7 + n], 1e-4);
        }
    }

    // 3. rotate_half RoPE sign convention
    var rv = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0 };
    const cos_r = [_]f32{ 0.5, 0.6, 0.7, 0.8, 0.9, 0.1, 0.2, 0.3 };
    const sin_r = [_]f32{ 0.8, 0.6, 0.5, 0.4, 0.3, 0.9, 0.7, 0.2 };
    const rv_orig = rv;
    engine_mod.applyRopeRotateHalf(&rv, &cos_r, &sin_r);
    for (0..8) |d| {
        try std.testing.expectApproxEqAbs(rv_orig[d] * cos_r[d] - rv_orig[d + 8] * sin_r[d], rv[d], 1e-6);
        try std.testing.expectApproxEqAbs(rv_orig[d + 8] * cos_r[d] + rv_orig[d] * sin_r[d], rv[d + 8], 1e-6);
    }
}

test "ModernBertEngine is bidirectional, respects sliding window, and handles >8K chunking" {
    const a = std.testing.allocator;
    const cfg = cfg_mod.ModernBertConfig{
        .vocab_size = 64,
        .hidden_size = 16,
        .intermediate_size = 32,
        .num_hidden_layers = 4,
        .num_attention_heads = 2,
        .head_dim = 8,
        .max_position_embeddings = 16,
        .global_attn_every_n_layers = 3,
        .local_attention = 4, // half-window = 2 => |i - j| <= 2
    };
    const w = try makeSyntheticWeights(a, &cfg, 1234);
    const eng = try engine_mod.ModernBertEngine.init(a, cfg, w, 2);
    defer eng.deinit();

    // Bidirectional check: changing last token must alter token 0 probability!
    const seq_a = [_]u32{ 2, 10, 11, 12, 1 };
    const seq_b = [_]u32{ 2, 10, 11, 25, 1 };
    var p_a: [5]f32 = undefined;
    var p_b: [5]f32 = undefined;
    _ = try eng.scoreTokens(a, &seq_a, &p_a, .{ .max_window = 16, .overlap = 4 });
    _ = try eng.scoreTokens(a, &seq_b, &p_b, .{ .max_window = 16, .overlap = 4 });
    for (p_a) |p| try std.testing.expect(p >= 0.0 and p <= 1.0);
    try std.testing.expect(@abs(p_a[0] - p_b[0]) > 1e-6);

    // Sliding-window isolation check on a pure sliding-only config (local_attention = 2 => |i-j| <= 1, 1 layer):
    var sw_cfg = cfg;
    sw_cfg.num_hidden_layers = 1;
    sw_cfg.has_layer_types = true;
    sw_cfg.full_layer_mask = 0; // layer 0 is sliding_attention
    sw_cfg.local_attention = 2; // half-window = 1 => token 0 only sees {0, 1}, NOT token 3!
    const sw_w = try makeSyntheticWeights(a, &sw_cfg, 5678);
    const sw_eng = try engine_mod.ModernBertEngine.init(a, sw_cfg, sw_w, 1);
    defer sw_eng.deinit();
    var sw_a: [5]f32 = undefined;
    var sw_b: [5]f32 = undefined;
    _ = try sw_eng.scoreTokens(a, &seq_a, &sw_a, .{ .max_window = 16, .overlap = 4 });
    _ = try sw_eng.scoreTokens(a, &seq_b, &sw_b, .{ .max_window = 16, .overlap = 4 });
    try std.testing.expectApproxEqAbs(sw_a[0], sw_b[0], 1e-6);
    try std.testing.expect(@abs(sw_a[2] - sw_b[2]) > 1e-6);

    // Overlapping chunking for input > max_position_embeddings (37 > 16):
    var long_toks: [37]u32 = undefined;
    for (&long_toks, 0..) |*t, i| t.* = @intCast((i % 50) + 5);
    var long_probs: [37]f32 = undefined;
    const chunks = try eng.scoreTokens(a, &long_toks, &long_probs, .{
        .max_window = 16,
        .overlap = 4,
        .wrap_bos_eos = true,
    });
    try std.testing.expect(chunks >= 3);
    for (long_probs) |p| try std.testing.expect(std.math.isFinite(p) and p >= 0.0 and p <= 1.0);
}

test "ModernBertEngine safetensors loader handles F16/BF16/F32 and scoreStencilItems + EngineBackend" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg_json =
        \\{
        \\  "architectures": ["ModernBertForTokenClassification"],
        \\  "model_type": "modernbert",
        \\  "vocab_size": 32,
        \\  "hidden_size": 16,
        \\  "intermediate_size": 32,
        \\  "num_hidden_layers": 2,
        \\  "num_attention_heads": 2,
        \\  "max_position_embeddings": 64,
        \\  "global_attn_every_n_layers": 3,
        \\  "local_attention": 8,
        \\  "id2label": {"0": "drop", "1": "keep"}
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    const cfg = try cfg_mod.ModernBertConfig.parseFromJson(a, cfg_json);
    var syn = try makeSyntheticWeights(a, &cfg, 999);
    defer syn.deinit();

    // Serialize a valid safetensors file (mixing F32, F16, and BF16 tensors to exercise all dtype paths!)
    const TensorRec = struct {
        name: []const u8,
        dtype: []const u8,
        shape: []const usize,
        data_f32: []const f32,
    };
    const recs = [_]TensorRec{
        .{ .name = "model.embeddings.tok_embeddings.weight", .dtype = "F16", .shape = &.{ 32, 16 }, .data_f32 = syn.tok_embeddings },
        .{ .name = "model.embeddings.norm.weight", .dtype = "F32", .shape = &.{16}, .data_f32 = syn.emb_norm_w },
        .{ .name = "model.layers.0.attn.Wqkv.weight", .dtype = "BF16", .shape = &.{ 48, 16 }, .data_f32 = syn.layers[0].wqkv_w },
        .{ .name = "model.layers.0.attn.Wo.weight", .dtype = "F32", .shape = &.{ 16, 16 }, .data_f32 = syn.layers[0].wo_w },
        .{ .name = "model.layers.0.mlp_norm.weight", .dtype = "F32", .shape = &.{16}, .data_f32 = syn.layers[0].mlp_norm_w },
        .{ .name = "model.layers.0.mlp.Wi.weight", .dtype = "F32", .shape = &.{ 64, 16 }, .data_f32 = syn.layers[0].wi_w },
        .{ .name = "model.layers.0.mlp.Wo.weight", .dtype = "F32", .shape = &.{ 16, 32 }, .data_f32 = syn.layers[0].wo_mlp_w },
        .{ .name = "model.layers.1.attn_norm.weight", .dtype = "F32", .shape = &.{16}, .data_f32 = syn.layers[1].attn_norm_w.? },
        .{ .name = "model.layers.1.attn.Wqkv.weight", .dtype = "F32", .shape = &.{ 48, 16 }, .data_f32 = syn.layers[1].wqkv_w },
        .{ .name = "model.layers.1.attn.Wo.weight", .dtype = "F32", .shape = &.{ 16, 16 }, .data_f32 = syn.layers[1].wo_w },
        .{ .name = "model.layers.1.mlp_norm.weight", .dtype = "F32", .shape = &.{16}, .data_f32 = syn.layers[1].mlp_norm_w },
        .{ .name = "model.layers.1.mlp.Wi.weight", .dtype = "F32", .shape = &.{ 64, 16 }, .data_f32 = syn.layers[1].wi_w },
        .{ .name = "model.layers.1.mlp.Wo.weight", .dtype = "F32", .shape = &.{ 16, 32 }, .data_f32 = syn.layers[1].wo_mlp_w },
        .{ .name = "model.final_norm.weight", .dtype = "F32", .shape = &.{16}, .data_f32 = syn.final_norm_w },
        .{ .name = "head.dense.weight", .dtype = "F32", .shape = &.{ 16, 16 }, .data_f32 = syn.head_dense_w },
        .{ .name = "head.norm.weight", .dtype = "F32", .shape = &.{16}, .data_f32 = syn.head_norm_w },
        .{ .name = "classifier.weight", .dtype = "F32", .shape = &.{ 2, 16 }, .data_f32 = syn.classifier_w },
        .{ .name = "classifier.bias", .dtype = "F32", .shape = &.{2}, .data_f32 = syn.classifier_b.? },
    };

    var payload = std.ArrayList(u8).empty;
    defer payload.deinit(a);
    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');

    for (recs, 0..) |rec, ri| {
        if (ri > 0) try hdr.append(a, ',');
        const off_s = payload.items.len;
        for (rec.data_f32) |fv| {
            if (std.mem.eql(u8, rec.dtype, "F32")) {
                var b4: [4]u8 = undefined;
                std.mem.writeInt(u32, &b4, @bitCast(fv), .little);
                try payload.appendSlice(a, &b4);
            } else if (std.mem.eql(u8, rec.dtype, "F16")) {
                var b2: [2]u8 = undefined;
                std.mem.writeInt(u16, &b2, @bitCast(@as(f16, @floatCast(fv))), .little);
                try payload.appendSlice(a, &b2);
            } else {
                const u32_bits: u32 = @bitCast(fv);
                const bf16_bits: u16 = @intCast(u32_bits >> 16);
                var b2: [2]u8 = undefined;
                std.mem.writeInt(u16, &b2, bf16_bits, .little);
                try payload.appendSlice(a, &b2);
            }
        }
        const off_e = payload.items.len;
        if (rec.shape.len == 2) {
            const ent = try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{
                rec.name, rec.dtype, rec.shape[0], rec.shape[1], off_s, off_e,
            });
            defer a.free(ent);
            try hdr.appendSlice(a, ent);
        } else {
            const ent = try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{
                rec.name, rec.dtype, rec.shape[0], off_s, off_e,
            });
            defer a.free(ent);
            try hdr.appendSlice(a, ent);
        }
    }
    try hdr.append(a, '}');

    var st_file_bytes = std.ArrayList(u8).empty;
    defer st_file_bytes.deinit(a);
    var len8: [8]u8 = undefined;
    std.mem.writeInt(u64, &len8, hdr.items.len, .little);
    try st_file_bytes.appendSlice(a, &len8);
    try st_file_bytes.appendSlice(a, hdr.items);
    try st_file_bytes.appendSlice(a, payload.items);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = st_file_bytes.items });

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_path);

    const eng = try engine_mod.ModernBertEngine.initFromDir(a, io, dir_path, 2);
    defer eng.deinit();

    const tok_json =
        \\{
        \\  "added_tokens": [
        \\    {"id": 0, "content": "<pad>", "special": true},
        \\    {"id": 1, "content": "<eos>", "special": true},
        \\    {"id": 2, "content": "<bos>", "special": true},
        \\    {"id": 5, "content": "\n", "special": false}
        \\  ],
        \\  "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        \\  "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        \\  "model": {
        \\    "type": "BPE",
        \\    "byte_fallback": true,
        \\    "vocab": {
        \\      "<pad>": 0, "<eos>": 1, "<bos>": 2, "\n": 5,
        \\      "▁": 6, "o": 7, "r": 8, "d": 9, "_": 10, "8": 11,
        \\      "f": 12, "a": 13, "i": 14, "l": 15, "p": 16, "s": 17
        \\    },
        \\    "merges": []
        \\  }
        \\}
    ;
    var tok = try tokenizer_mod.BpeTokenizer.loadFromSlice(a, tok_json);
    defer tok.deinit();

    const items = [_][]const u8{ "ord_8", "fail", "pass" };
    const req_joint = engine_mod.StencilRequest{
        .state = "s",
        .source = "src",
        .probe = "p",
        .items = &items,
        .mode = .joint_context,
        .aggregation = .mean,
        .threshold = 0.0,
    };
    var res_joint = try eng.scoreStencilItems(a, &tok, req_joint);
    defer res_joint.deinit(a);
    try std.testing.expectEqual(@as(usize, 3), res_joint.scores.len);
    for (res_joint.scores) |sc| {
        try std.testing.expect(sc.token_count > 0);
        try std.testing.expect(sc.score >= 0.0 and sc.score <= 1.0);
    }

    var res_probe = try eng.scoreStencilItems(a, &tok, .{
        .probe = "p",
        .items = &items,
        .mode = .per_item_probe,
        .aggregation = .max,
        .threshold = 0.5,
    });
    defer res_probe.deinit(a);
    try std.testing.expectEqual(@as(usize, 3), res_probe.scores.len);

    const json_out = try engine_mod.formatStencilScoresJson(a, "ctxprune-small", &req_joint, &res_joint);
    defer a.free(json_out);
    try std.testing.expect(std.mem.indexOf(u8, json_out, "\"object\":\"stencil.spotlight\"") != null);

    // Spotlight scoring interface (matches Option A SpotlightRequest/SpotlightResult)
    const q_slices = [_]spotlight_types.SpotlightQuerySlice{
        .{ .tokens = &.{ 12, 13, 1 }, .probe_start = 0, .probe_end = 2 },
    };
    var sp_res: spotlight_types.SpotlightResult = try eng.spotlightScore(a, .{
        .prefix_tokens = &.{ 2, 7, 8, 9 },
        .ctx_tok_start = 1,
        .ctx_tok_end = 4,
        .queries = &q_slices,
    });
    defer sp_res.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), sp_res.query_scores.len);
    try std.testing.expectEqual(@as(usize, 3), sp_res.query_scores[0].token_scores.len);

    // Multi-window chunked spotlightScore (> max_position_embeddings=64): verify earlier chunks
    // remain conditioned on the active query suffix.
    var long_prefix: [74]u32 = undefined;
    for (&long_prefix, 0..) |*t, idx| t.* = @intCast(5 + (idx % 12));
    const q_a = [_]spotlight_types.SpotlightQuerySlice{.{ .tokens = &.{ 6, 7, 8 } }};
    const q_b = [_]spotlight_types.SpotlightQuerySlice{.{ .tokens = &.{ 16, 17, 15 } }};
    var res_a = try eng.spotlightScore(a, .{
        .prefix_tokens = &long_prefix,
        .ctx_tok_start = 4,
        .ctx_tok_end = long_prefix.len,
        .queries = &q_a,
    });
    defer res_a.deinit(a);
    var res_b = try eng.spotlightScore(a, .{
        .prefix_tokens = &long_prefix,
        .ctx_tok_start = 4,
        .ctx_tok_end = long_prefix.len,
        .queries = &q_b,
    });
    defer res_b.deinit(a);
    try std.testing.expectEqual(long_prefix.len - 4, res_a.query_scores[0].token_scores.len);
    // Token 0 sits in the first window (far from end) — must still differ between q_a and q_b.
    var any_diff = false;
    for (0..20) |k| {
        if (@abs(res_a.query_scores[0].token_scores[k] - res_b.query_scores[0].token_scores[k]) > 1e-6) {
            any_diff = true;
            break;
        }
    }
    try std.testing.expect(any_diff);
}
