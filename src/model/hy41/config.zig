//! Hy4.1-Flash-INT4 + DFly2.1 architecture & quantization config parser.
//!
//! Matches `tencent/Hy4.1-flash-INT4/config.json` and verified upstream
//! `vllm-project/vllm` `vllm/models/hy_v4_flash/configs.py` + `dfly_config.py`.
//! Zero new `HIX2_*` environment variables.

const std = @import("std");

pub const MAX_LAYERS: usize = 64;
pub const MAX_ENGRAM_LAYERS: usize = 8;
pub const MAX_ENGRAM_ORDERS: usize = 4;
pub const MAX_ENGRAM_HEADS_PER_ORDER: usize = 16;
pub const MAX_DFLY_LAYERS: usize = 8;

pub const AttentionKind = enum(u8) {
    sparse_mla = 0,
    sliding_mla = 1,
};

pub const MlpKind = enum(u8) {
    dense = 0,
    latent_moe = 1,
};

pub const EngramLayerSpec = struct {
    /// 1-based decoder layer id in `config.json` (`2, 12, 22, 32`).
    layer_id_1based: u32 = 0,
    /// 0-based backbone layer index (`1, 11, 21, 31`).
    backbone_layer_idx: u32 = 0,
    /// Per-order prime vocabulary sizes (`[order_idx][head_idx]`).
    primes: [MAX_ENGRAM_ORDERS][MAX_ENGRAM_HEADS_PER_ORDER]u32 = @splat(@splat(0)),
    num_orders: u32 = 0,
    heads_per_order: u32 = 0,
    total_rows: u64 = 0,

    pub fn flatHeadCount(self: *const EngramLayerSpec) usize {
        return @as(usize, self.num_orders) * @as(usize, self.heads_per_order);
    }

    pub fn primeAtFlat(self: *const EngramLayerSpec, flat_idx: usize) u32 {
        const hpo: usize = self.heads_per_order;
        return self.primes[flat_idx / hpo][flat_idx % hpo];
    }

    pub fn computeHeadOffsets(self: *const EngramLayerSpec, out: []u64) usize {
        const n = self.flatHeadCount();
        var acc: u64 = 0;
        for (0..n) |i| {
            out[i] = acc;
            acc += self.primeAtFlat(i);
        }
        return n;
    }
};

pub const Dfly21Config = struct {
    num_hidden_layers: u32 = 5,
    intermediate_size: u32 = 9216,
    block_size: u32 = 8,
    mask_token_id: u32 = 120_009,
    rms_norm_eps: f32 = 1.0e-5,
    attn_causal: bool = true,
    attn_post_proj_norm: bool = true,
    enable_ihc: bool = false,
    enable_lm_head_fp32: bool = false,
    has_own_lm_head: bool = true,
    enable_hidden_correction: bool = false,
    enable_logit_correction: bool = true,
    logit_correction_rank: u32 = 128,
    logit_correction_intermediate_size: u32 = 3072,
    logit_correction_num_slots: u32 = 7,
    enable_confidence_head: bool = true,
    confidence_head_with_lc: bool = true,
    sample_from_anchor: bool = true,
    use_mtp_fuse012: bool = true,
    target_index_topk: u32 = 2048,
    target_kv_layers: [MAX_DFLY_LAYERS]u32 = .{ 25, 29, 33, 37, 41, 0, 0, 0 },
    target_index_layers: [MAX_DFLY_LAYERS]u32 = .{ 25, 29, 33, 37, 41, 0, 0, 0 },
    rope_theta: f32 = 10_000_000.0,

    pub fn specTokensPerStep(self: *const Dfly21Config) u32 {
        return self.logit_correction_num_slots;
    }

    pub fn keyListCapacity(self: *const Dfly21Config) u32 {
        const raw = self.target_index_topk + self.block_size;
        return (raw + 127) & ~@as(u32, 127);
    }
};

pub const Hy41Config = struct {
    hidden_size: u32 = 3072,
    vocab_size: u32 = 120_832,
    num_hidden_layers: u32 = 42,
    max_position_embeddings: u32 = 1_048_576,
    rms_norm_eps: f32 = 1.0e-5,
    enable_lm_head_fp32: bool = true,
    tie_word_embeddings: bool = false,

    // Hybrid MLA geometry
    sparse_num_heads: u32 = 32,
    swa_num_heads: u32 = 64,
    q_lora_rank: u32 = 1024,
    kv_lora_rank: u32 = 512,
    qk_nope_head_dim: u32 = 192,
    qk_rope_head_dim: u32 = 64,
    v_head_dim: u32 = 256,
    gated_mla: bool = true,
    learnable_sink: bool = true,
    sandwich_norm: bool = true,
    dsa_skip_attn_post_norm: bool = false,
    sliding_window: u32 = 512,
    sparse_rope_theta: f32 = 10_000_000.0,
    swa_rope_theta: f32 = 10_000.0,
    mrope_section: [3]u32 = .{ 12, 10, 10 },
    mrope_interleaved: bool = true,

    // Compressed Indexer
    compress_ratio: u32 = 4,
    group_topk: u32 = 512,
    candidate_topk: u32 = 2048,
    index_n_heads: u32 = 16,
    index_head_dim: u32 = 128,

    // iHC (identity Hyper-Connections, no Sinkhorn)
    enable_ihc: bool = true,
    hc_mult: u32 = 4,
    hc_eps: f32 = 1.0e-6,
    hc_magnitude: f32 = 2.0,

    // FFN / LatentMoE
    first_k_dense_replace: u32 = 1,
    dense_intermediate_size: u32 = 13_824,
    n_routed_experts: u32 = 512,
    n_shared_experts: u32 = 1,
    num_experts_per_tok: u32 = 16,
    routed_expert_hidden_size: u32 = 1536,
    moe_intermediate_size: u32 = 1536,
    moe_router_use_sigmoid: bool = true,
    moe_router_enable_expert_bias: bool = true,
    norm_topk_prob: bool = true,
    routed_scaling_factor: f32 = 3.998,
    swiglu_limit: f32 = 10.0,

    // Quantization constants (verified compressed-tensors metadata)
    moe_int4_group_size: u32 = 128,
    moe_int4_zero_point: i32 = 8,
    fp8_block_m: u32 = 128,
    fp8_block_k: u32 = 128,

    // Engram / PLE (disk-backed BF16, eps = f32 machine epsilon per vLLM engram_ops.py)
    engram_max_ngram_size: u32 = 3,
    engram_n_embed_per_ngram: u32 = 768,
    engram_n_head_per_ngram: u32 = 8,
    engram_pad_id: u32 = 120_002,
    engram_seed: i64 = 0,
    engram_fp8_embedding: bool = false,
    engram_norm_eps: f32 = std.math.floatEps(f32),
    image_token_id: u32 = 120_120,
    video_token_id: u32 = 120_124,
    bos_token_id: u32 = 120_000,
    eos_token_id: u32 = 120_025,
    pad_token_id: u32 = 120_002,

    num_engram_layers: u32 = 0,
    engram_layers: [MAX_ENGRAM_LAYERS]EngramLayerSpec = @splat(.{}),

    // Per-layer schedule
    layer_attn: [MAX_LAYERS]AttentionKind = @splat(.sliding_mla),
    layer_mlp: [MAX_LAYERS]MlpKind = @splat(.latent_moe),

    dfly: Dfly21Config = .{},

    pub fn initDefault() Hy41Config {
        var cfg = Hy41Config{};
        // 2 x Sparse -> 10 x (3 x SWA -> Sparse)
        for (0..42) |i| {
            cfg.layer_attn[i] = if (i == 0 or i == 1 or (i >= 5 and (i - 1) % 4 == 0))
                .sparse_mla
            else
                .sliding_mla;
            cfg.layer_mlp[i] = if (i == 0) .dense else .latent_moe;
        }
        return cfg;
    }

    pub fn isSparseLayer(self: *const Hy41Config, layer_idx: usize) bool {
        return layer_idx < self.num_hidden_layers and self.layer_attn[layer_idx] == .sparse_mla;
    }

    pub fn numHeads(self: *const Hy41Config, layer_idx: usize) u32 {
        return if (self.isSparseLayer(layer_idx)) self.sparse_num_heads else self.swa_num_heads;
    }

    pub fn qkHeadDim(self: *const Hy41Config) u32 {
        return self.qk_nope_head_dim + self.qk_rope_head_dim;
    }

    pub fn kvCacheDim(self: *const Hy41Config) u32 {
        return self.kv_lora_rank + self.qk_rope_head_dim;
    }

    pub fn engramHeadDim(self: *const Hy41Config) u32 {
        return self.engram_n_embed_per_ngram / self.engram_n_head_per_ngram;
    }

    pub fn engramRowBytes(self: *const Hy41Config) u64 {
        const elem: u64 = if (self.engram_fp8_embedding) 1 else 2;
        return @as(u64, self.engramHeadDim()) * elem;
    }

    pub fn engramSlotForLayer(self: *const Hy41Config, backbone_layer_idx: usize) ?usize {
        for (0..self.num_engram_layers) |slot| {
            if (self.engram_layers[slot].backbone_layer_idx == backbone_layer_idx) return slot;
        }
        return null;
    }

    pub fn isMaskedEngramToken(self: *const Hy41Config, token_id: u32) bool {
        return token_id == self.engram_pad_id or
            token_id == self.image_token_id or
            token_id == self.video_token_id;
    }

    pub fn sparseLayerCount(self: *const Hy41Config) u32 {
        var n: u32 = 0;
        for (0..self.num_hidden_layers) |i| {
            if (self.layer_attn[i] == .sparse_mla) n += 1;
        }
        return n;
    }

    pub fn kvBytesPerToken(self: *const Hy41Config, kv_elem_bytes: u64, idx_elem_bytes: u64) u64 {
        const sparse_n: u64 = self.sparseLayerCount();
        return sparse_n * @as(u64, self.kvCacheDim()) * kv_elem_bytes +
            (sparse_n * @as(u64, self.index_head_dim) * idx_elem_bytes) / @as(u64, self.compress_ratio);
    }

    pub fn swaRingBytes(self: *const Hy41Config, kv_elem_bytes: u64) u64 {
        const swa_n: u64 = self.num_hidden_layers - self.sparseLayerCount();
        return swa_n * @as(u64, self.sliding_window) * @as(u64, self.kvCacheDim()) * kv_elem_bytes;
    }

    pub fn validate(self: *const Hy41Config) !void {
        if (self.num_hidden_layers == 0 or self.num_hidden_layers > MAX_LAYERS) return error.InvalidLayerCount;
        if (self.hidden_size == 0 or self.vocab_size == 0) return error.InvalidModelDims;
        if (self.qk_rope_head_dim != 64) return error.UnsupportedRopeDim;
        if (self.compress_ratio != 4) {
            return error.InvalidCompressRatio;
        }
        if (self.engram_fp8_embedding) return error.InvalidEngramDtype;
        if (self.group_topk < 2 or self.candidate_topk != self.group_topk * self.compress_ratio) {
            return error.InvalidIndexerTopk;
        }
        if (self.engram_n_head_per_ngram == 0 or self.engram_n_embed_per_ngram % self.engram_n_head_per_ngram != 0) {
            return error.InvalidEngramDims;
        }
        if (self.moe_int4_group_size == 0 or self.routed_expert_hidden_size % self.moe_int4_group_size != 0) {
            return error.InvalidMoeGroupSize;
        }
        if (self.dfly.num_hidden_layers > MAX_DFLY_LAYERS) return error.InvalidDflyLayerCount;
        for (0..self.dfly.num_hidden_layers) |i| {
            if (!self.isSparseLayer(self.dfly.target_kv_layers[i])) return error.DflyTargetNotSparse;
            if (!self.isSparseLayer(self.dfly.target_index_layers[i])) return error.DflyIndexNotSparse;
        }
    }
};

fn getU32(obj: std.json.ObjectMap, key: []const u8, default_val: u32) u32 {
    const v = obj.get(key) orelse return default_val;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else default_val,
        else => default_val,
    };
}

fn getI64(obj: std.json.ObjectMap, key: []const u8, default_val: i64) i64 {
    const v = obj.get(key) orelse return default_val;
    return switch (v) {
        .integer => |i| i,
        else => default_val,
    };
}

fn getF32(obj: std.json.ObjectMap, key: []const u8, default_val: f32) f32 {
    const v = obj.get(key) orelse return default_val;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => default_val,
    };
}

fn getBool(obj: std.json.ObjectMap, key: []const u8, default_val: bool) bool {
    const v = obj.get(key) orelse return default_val;
    return switch (v) {
        .bool => |b| b,
        else => default_val,
    };
}

pub fn parseConfigJson(allocator: std.mem.Allocator, json_bytes: []const u8) !Hy41Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();

    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidConfigJson,
    };
    const tc = if (root.get("text_config")) |tv| switch (tv) {
        .object => |o| o,
        else => root,
    } else root;

    var cfg = Hy41Config.initDefault();
    cfg.image_token_id = getU32(root, "image_token_id", cfg.image_token_id);
    cfg.video_token_id = getU32(root, "video_token_id", cfg.video_token_id);

    cfg.hidden_size = getU32(tc, "hidden_size", cfg.hidden_size);
    cfg.vocab_size = getU32(tc, "vocab_size", cfg.vocab_size);
    cfg.num_hidden_layers = getU32(tc, "num_hidden_layers", cfg.num_hidden_layers);
    cfg.max_position_embeddings = getU32(tc, "max_position_embeddings", cfg.max_position_embeddings);
    cfg.rms_norm_eps = getF32(tc, "rms_norm_eps", cfg.rms_norm_eps);
    cfg.enable_lm_head_fp32 = getBool(tc, "enable_lm_head_fp32", cfg.enable_lm_head_fp32);
    cfg.tie_word_embeddings = getBool(tc, "tie_word_embeddings", cfg.tie_word_embeddings);
    cfg.sparse_num_heads = getU32(tc, "num_attention_heads", cfg.sparse_num_heads);
    cfg.swa_num_heads = getU32(tc, "swa_num_attention_heads", cfg.swa_num_heads);
    cfg.q_lora_rank = getU32(tc, "q_lora_rank", cfg.q_lora_rank);
    cfg.kv_lora_rank = getU32(tc, "kv_lora_rank", cfg.kv_lora_rank);
    cfg.qk_nope_head_dim = getU32(tc, "qk_nope_head_dim", cfg.qk_nope_head_dim);
    cfg.qk_rope_head_dim = getU32(tc, "qk_rope_head_dim", cfg.qk_rope_head_dim);
    cfg.v_head_dim = getU32(tc, "v_head_dim", cfg.v_head_dim);
    cfg.gated_mla = getBool(tc, "gated_mla", cfg.gated_mla);
    cfg.learnable_sink = getBool(tc, "learnable_sink", cfg.learnable_sink);
    cfg.sandwich_norm = getBool(tc, "sandwich_norm", cfg.sandwich_norm);
    cfg.dsa_skip_attn_post_norm = getBool(tc, "dsa_skip_attn_post_norm", cfg.dsa_skip_attn_post_norm);
    cfg.sliding_window = getU32(tc, "sliding_window", cfg.sliding_window);
    cfg.compress_ratio = getU32(tc, "compressed_indexer_compress_ratio", cfg.compress_ratio);
    cfg.group_topk = getU32(tc, "compressed_indexer_group_topk", cfg.group_topk);
    cfg.candidate_topk = getU32(tc, "compressed_indexer_candidate_topk", cfg.candidate_topk);
    cfg.index_n_heads = getU32(tc, "compressed_indexer_num_attention_heads", cfg.index_n_heads);
    cfg.index_head_dim = getU32(tc, "compressed_indexer_head_dim", cfg.index_head_dim);
    cfg.enable_ihc = getBool(tc, "enable_ihc", cfg.enable_ihc);
    cfg.hc_mult = getU32(tc, "hc_mult", cfg.hc_mult);
    cfg.hc_eps = getF32(tc, "hc_eps", cfg.hc_eps);
    cfg.hc_magnitude = getF32(tc, "hc_magnitude", cfg.hc_magnitude);
    cfg.first_k_dense_replace = getU32(tc, "first_k_dense_replace", cfg.first_k_dense_replace);
    cfg.dense_intermediate_size = getU32(tc, "intermediate_size", cfg.dense_intermediate_size);
    cfg.n_routed_experts = getU32(tc, "n_routed_experts", cfg.n_routed_experts);
    cfg.n_shared_experts = getU32(tc, "n_shared_experts", cfg.n_shared_experts);
    cfg.num_experts_per_tok = getU32(tc, "num_experts_per_tok", cfg.num_experts_per_tok);
    cfg.routed_expert_hidden_size = getU32(tc, "routed_expert_hidden_size", cfg.routed_expert_hidden_size);
    cfg.moe_intermediate_size = getU32(tc, "moe_intermediate_size", cfg.moe_intermediate_size);
    cfg.moe_router_use_sigmoid = getBool(tc, "moe_router_use_sigmoid", cfg.moe_router_use_sigmoid);
    cfg.moe_router_enable_expert_bias = getBool(tc, "moe_router_enable_expert_bias", cfg.moe_router_enable_expert_bias);
    cfg.norm_topk_prob = getBool(tc, "norm_topk_prob", cfg.norm_topk_prob);
    cfg.routed_scaling_factor = getF32(tc, "routed_scaling_factor", cfg.routed_scaling_factor);
    cfg.swiglu_limit = getF32(tc, "swiglu_limit", cfg.swiglu_limit);
    cfg.engram_max_ngram_size = getU32(tc, "engram_max_ngram_size", cfg.engram_max_ngram_size);
    cfg.engram_n_embed_per_ngram = getU32(tc, "engram_n_embed_per_ngram", cfg.engram_n_embed_per_ngram);
    cfg.engram_n_head_per_ngram = getU32(tc, "engram_n_head_per_ngram", cfg.engram_n_head_per_ngram);
    cfg.engram_pad_id = getU32(tc, "engram_pad_id", cfg.engram_pad_id);
    cfg.engram_seed = getI64(tc, "engram_seed", cfg.engram_seed);
    cfg.engram_fp8_embedding = getBool(tc, "engram_fp8_embedding", cfg.engram_fp8_embedding);
    cfg.bos_token_id = getU32(tc, "bos_token_id", cfg.bos_token_id);
    cfg.eos_token_id = getU32(tc, "eos_token_id", cfg.eos_token_id);
    cfg.pad_token_id = getU32(tc, "pad_token_id", cfg.pad_token_id);

    if (cfg.num_hidden_layers > MAX_LAYERS) return error.InvalidLayerCount;

    if (tc.get("layer_types")) |ltv| {
        if (ltv == .array) {
            const arr = ltv.array.items;
            const n = @min(arr.len, @as(usize, cfg.num_hidden_layers));
            for (0..n) |i| {
                if (arr[i] == .string) {
                    cfg.layer_attn[i] = if (std.mem.eql(u8, arr[i].string, "sliding_attention"))
                        .sliding_mla
                    else
                        .sparse_mla;
                }
            }
        }
    }
    if (tc.get("mlp_layer_types")) |mtv| {
        if (mtv == .array) {
            const arr = mtv.array.items;
            const n = @min(arr.len, @as(usize, cfg.num_hidden_layers));
            for (0..n) |i| {
                if (arr[i] == .string) {
                    cfg.layer_mlp[i] = if (std.mem.eql(u8, arr[i].string, "dense"))
                        .dense
                    else
                        .latent_moe;
                }
            }
        }
    }
    if (tc.get("rope_parameters")) |rpv| {
        if (rpv == .object) {
            if (rpv.object.get("deepseek_sparse_attention")) |sp| {
                if (sp == .object) {
                    cfg.sparse_rope_theta = getF32(sp.object, "rope_theta", cfg.sparse_rope_theta);
                    cfg.mrope_interleaved = getBool(sp.object, "mrope_interleaved", cfg.mrope_interleaved);
                    if (sp.object.get("mrope_section")) |ms| {
                        if (ms == .array and ms.array.items.len == 3) {
                            for (0..3) |d| {
                                if (ms.array.items[d] == .integer) {
                                    cfg.mrope_section[d] = @intCast(ms.array.items[d].integer);
                                }
                            }
                        }
                    }
                }
            }
            if (rpv.object.get("sliding_attention")) |sw| {
                if (sw == .object) cfg.swa_rope_theta = getF32(sw.object, "rope_theta", cfg.swa_rope_theta);
            }
        }
    }

    if (tc.get("engram_layer_ids")) |elv| {
        if (elv == .array) {
            const vocab_map = if (tc.get("engram_layer_head_vocab_sizes")) |vm|
                if (vm == .object) vm.object else null
            else
                null;
            cfg.num_engram_layers = 0;
            for (elv.array.items) |id_val| {
                if (id_val != .integer or id_val.integer < 1) return error.InvalidEngramLayerId;
                if (cfg.num_engram_layers >= MAX_ENGRAM_LAYERS) return error.TooManyEngramLayers;
                const lid: u32 = @intCast(id_val.integer);
                var spec = EngramLayerSpec{
                    .layer_id_1based = lid,
                    .backbone_layer_idx = lid - 1,
                };
                if (vocab_map) |vm| {
                    var key_buf: [16]u8 = undefined;
                    const key = try std.fmt.bufPrint(&key_buf, "{d}", .{lid});
                    if (vm.get(key)) |orders_val| {
                        if (orders_val == .array) {
                            spec.num_orders = @intCast(@min(orders_val.array.items.len, MAX_ENGRAM_ORDERS));
                            var total: u64 = 0;
                            for (0..spec.num_orders) |oi| {
                                const ord = orders_val.array.items[oi];
                                if (ord != .array) return error.InvalidEngramPrimes;
                                spec.heads_per_order = @intCast(@min(ord.array.items.len, MAX_ENGRAM_HEADS_PER_ORDER));
                                for (0..spec.heads_per_order) |hi| {
                                    const pv = ord.array.items[hi];
                                    if (pv != .integer or pv.integer <= 0) return error.InvalidEngramPrimes;
                                    const p: u32 = @intCast(pv.integer);
                                    spec.primes[oi][hi] = p;
                                    total += p;
                                }
                            }
                            spec.total_rows = total;
                        }
                    }
                }
                cfg.engram_layers[cfg.num_engram_layers] = spec;
                cfg.num_engram_layers += 1;
            }
        }
    }

    // DFly2.1 fields sit at top-level of config.json.
    cfg.dfly.num_hidden_layers = getU32(root, "dfly_num_hidden_layers", cfg.dfly.num_hidden_layers);
    cfg.dfly.intermediate_size = getU32(root, "dfly_intermediate_size", cfg.dfly.intermediate_size);
    cfg.dfly.block_size = getU32(root, "dfly_block_size", cfg.dfly.block_size);
    cfg.dfly.mask_token_id = getU32(root, "dfly_mask_token_id", cfg.dfly.mask_token_id);
    cfg.dfly.rms_norm_eps = getF32(root, "dfly_rms_norm_eps", cfg.dfly.rms_norm_eps);
    cfg.dfly.attn_causal = getBool(root, "dfly_attn_causal", cfg.dfly.attn_causal);
    cfg.dfly.attn_post_proj_norm = getBool(root, "dfly_attn_post_proj_norm", cfg.dfly.attn_post_proj_norm);
    cfg.dfly.enable_ihc = getBool(root, "dfly_enable_ihc", cfg.dfly.enable_ihc);
    cfg.dfly.enable_lm_head_fp32 = getBool(root, "dfly_enable_lm_head_fp32", cfg.dfly.enable_lm_head_fp32);
    cfg.dfly.has_own_lm_head = getBool(root, "dfly_has_own_lm_head", cfg.dfly.has_own_lm_head);
    cfg.dfly.enable_hidden_correction = getBool(root, "dfly_enable_hidden_correction", cfg.dfly.enable_hidden_correction);
    cfg.dfly.enable_logit_correction = getBool(root, "dfly_enable_logit_correction", cfg.dfly.enable_logit_correction);
    cfg.dfly.logit_correction_rank = getU32(root, "dfly_logit_correction_rank", cfg.dfly.logit_correction_rank);
    cfg.dfly.logit_correction_intermediate_size = getU32(root, "dfly_logit_correction_intermediate_size", cfg.dfly.logit_correction_intermediate_size);
    cfg.dfly.logit_correction_num_slots = getU32(root, "dfly_logit_correction_num_slots", cfg.dfly.logit_correction_num_slots);
    cfg.dfly.enable_confidence_head = getBool(root, "dfly_enable_confidence_head", cfg.dfly.enable_confidence_head);
    cfg.dfly.confidence_head_with_lc = getBool(root, "dfly_confidence_head_with_lc", cfg.dfly.confidence_head_with_lc);
    cfg.dfly.sample_from_anchor = getBool(root, "dfly_sample_from_anchor", cfg.dfly.sample_from_anchor);
    cfg.dfly.use_mtp_fuse012 = getBool(root, "dfly_use_mtp_fuse012", cfg.dfly.use_mtp_fuse012);
    cfg.dfly.target_index_topk = getU32(root, "dfly_target_index_topk", cfg.dfly.target_index_topk);
    cfg.dfly.rope_theta = cfg.sparse_rope_theta;

    if (root.get("dfly_target_kv_layers")) |kvv| {
        if (kvv == .array) {
            const n = @min(kvv.array.items.len, MAX_DFLY_LAYERS);
            for (0..n) |i| {
                if (kvv.array.items[i] == .integer) cfg.dfly.target_kv_layers[i] = @intCast(kvv.array.items[i].integer);
            }
        }
    }
    if (root.get("dfly_target_index_layer")) |idxv| {
        if (idxv == .array) {
            const n = @min(idxv.array.items.len, MAX_DFLY_LAYERS);
            for (0..n) |i| {
                if (idxv.array.items[i] == .integer) cfg.dfly.target_index_layers[i] = @intCast(idxv.array.items[i].integer);
            }
        }
    }

    try cfg.validate();
    return cfg;
}
