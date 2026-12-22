const std = @import("std");

pub const ModernBertConfig = struct {
    vocab_size: u32 = 256_000,
    hidden_size: u32 = 384,
    intermediate_size: u32 = 1152,
    num_hidden_layers: u32 = 22,
    num_attention_heads: u32 = 6,
    head_dim: u32 = 64,
    max_position_embeddings: u32 = 8192,
    global_attn_every_n_layers: u32 = 3,
    local_attention: u32 = 128,
    rope_theta_full: f64 = 160_000.0,
    rope_theta_sliding: f64 = 160_000.0,
    norm_eps: f32 = 1.0e-5,
    norm_bias: bool = false,
    mlp_bias: bool = false,
    attention_bias: bool = false,
    classifier_bias: bool = false,
    num_labels: u32 = 2,
    keep_label_id: u32 = 1,
    pad_token_id: u32 = 0,
    bos_token_id: u32 = 2,
    eos_token_id: u32 = 1,
    cls_token_id: u32 = 1,
    sep_token_id: u32 = 1,
    mask_token_id: u32 = 4,
    full_layer_mask: u64 = 0,
    full_layer_mask_hi: u64 = 0,
    has_layer_types: bool = false,

    pub fn isFullLayer(self: *const ModernBertConfig, layer: u32) bool {
        if (self.has_layer_types) {
            if (layer < 64) return (self.full_layer_mask & (@as(u64, 1) << @intCast(layer))) != 0;
            if (layer < 128) return (self.full_layer_mask_hi & (@as(u64, 1) << @intCast(layer - 64))) != 0;
            return false;
        }
        if (self.global_attn_every_n_layers == 0) return true;
        return (layer % self.global_attn_every_n_layers) == 0;
    }

    pub fn slidingWindowHalf(self: *const ModernBertConfig) u32 {
        return self.local_attention / 2;
    }

    pub fn ropeThetaForLayer(self: *const ModernBertConfig, layer: u32) f64 {
        return if (self.isFullLayer(layer)) self.rope_theta_full else self.rope_theta_sliding;
    }

    pub fn validate(self: *const ModernBertConfig) !void {
        if (self.vocab_size == 0 or
            self.hidden_size == 0 or
            self.intermediate_size == 0 or
            self.num_hidden_layers == 0 or
            self.num_hidden_layers > 128 or
            self.num_attention_heads == 0 or
            self.head_dim == 0 or
            (self.head_dim % 2) != 0 or
            self.hidden_size != self.num_attention_heads * self.head_dim or
            self.max_position_embeddings == 0 or
            self.num_labels < 2 or
            self.keep_label_id >= self.num_labels)
        {
            return error.InvalidModernBertConfig;
        }
    }

    pub fn parseFromJson(allocator: std.mem.Allocator, json_bytes: []const u8) !ModernBertConfig {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidConfigJson;
        const obj = parsed.value.object;

        if (obj.get("model_type")) |mt| {
            if (mt == .string and !std.mem.eql(u8, mt.string, "modernbert")) {
                return error.UnsupportedModelArchitecture;
            }
        }

        var cfg = ModernBertConfig{};
        if (obj.get("vocab_size")) |v| if (jsonU32(v)) |x| {
            cfg.vocab_size = x;
        };
        if (obj.get("hidden_size")) |v| if (jsonU32(v)) |x| {
            cfg.hidden_size = x;
        };
        if (obj.get("intermediate_size")) |v| if (jsonU32(v)) |x| {
            cfg.intermediate_size = x;
        };
        if (obj.get("num_hidden_layers")) |v| if (jsonU32(v)) |x| {
            cfg.num_hidden_layers = x;
        };
        if (obj.get("num_attention_heads")) |v| if (jsonU32(v)) |x| {
            cfg.num_attention_heads = x;
        };
        if (obj.get("head_dim")) |v| if (jsonU32(v)) |x| {
            cfg.head_dim = x;
        } else {} else if (cfg.num_attention_heads > 0) {
            cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
        }
        if (obj.get("max_position_embeddings")) |v| if (jsonU32(v)) |x| {
            cfg.max_position_embeddings = x;
        };
        if (obj.get("global_attn_every_n_layers")) |v| if (jsonU32(v)) |x| {
            cfg.global_attn_every_n_layers = x;
        };
        if (obj.get("local_attention")) |v| if (jsonU32(v)) |x| {
            cfg.local_attention = x;
        };
        if (obj.get("norm_eps") orelse obj.get("layer_norm_eps")) |v| if (jsonF32(v)) |x| {
            cfg.norm_eps = x;
        };
        if (obj.get("norm_bias")) |v| if (v == .bool) {
            cfg.norm_bias = v.bool;
        };
        if (obj.get("mlp_bias")) |v| if (v == .bool) {
            cfg.mlp_bias = v.bool;
        };
        if (obj.get("attention_bias")) |v| if (v == .bool) {
            cfg.attention_bias = v.bool;
        };
        if (obj.get("classifier_bias")) |v| if (v == .bool) {
            cfg.classifier_bias = v.bool;
        };
        if (obj.get("num_labels")) |v| if (jsonU32(v)) |x| {
            cfg.num_labels = x;
        };
        if (obj.get("pad_token_id")) |v| if (jsonU32(v)) |x| {
            cfg.pad_token_id = x;
        };
        if (obj.get("bos_token_id")) |v| if (jsonU32(v)) |x| {
            cfg.bos_token_id = x;
        };
        if (obj.get("eos_token_id")) |v| if (jsonU32(v)) |x| {
            cfg.eos_token_id = x;
        };
        if (obj.get("cls_token_id")) |v| if (jsonU32(v)) |x| {
            cfg.cls_token_id = x;
        };
        if (obj.get("sep_token_id")) |v| if (jsonU32(v)) |x| {
            cfg.sep_token_id = x;
        };
        if (obj.get("mask_token_id")) |v| if (jsonU32(v)) |x| {
            cfg.mask_token_id = x;
        };

        if (obj.get("id2label")) |ilv| {
            if (ilv == .object) {
                var n_labels: u32 = 0;
                var it = ilv.object.iterator();
                while (it.next()) |e| {
                    n_labels += 1;
                    if (e.value_ptr.* == .string and std.mem.eql(u8, e.value_ptr.*.string, "keep")) {
                        if (std.fmt.parseInt(u32, e.key_ptr.*, 10)) |lid| {
                            cfg.keep_label_id = lid;
                        } else |_| {}
                    }
                }
                if (n_labels >= 2) cfg.num_labels = n_labels;
            }
        }

        if (obj.get("global_rope_theta")) |v| if (jsonF64(v)) |x| {
            cfg.rope_theta_full = x;
        };
        if (obj.get("local_rope_theta")) |v| if (jsonF64(v)) |x| {
            cfg.rope_theta_sliding = x;
        };
        if (obj.get("rope_theta")) |v| if (jsonF64(v)) |x| {
            cfg.rope_theta_full = x;
            cfg.rope_theta_sliding = x;
        };
        if (obj.get("rope_parameters")) |rpv| {
            if (rpv == .object) {
                const rpo = rpv.object;
                if (rpo.get("rope_theta")) |v| if (jsonF64(v)) |x| {
                    cfg.rope_theta_full = x;
                    cfg.rope_theta_sliding = x;
                };
                if (rpo.get("full_attention")) |fa| {
                    if (fa == .object) {
                        if (fa.object.get("rope_theta")) |v| if (jsonF64(v)) |x| {
                            cfg.rope_theta_full = x;
                        };
                    }
                }
                if (rpo.get("sliding_attention")) |sa| {
                    if (sa == .object) {
                        if (sa.object.get("rope_theta")) |v| if (jsonF64(v)) |x| {
                            cfg.rope_theta_sliding = x;
                        };
                    }
                }
            }
        }

        if (obj.get("layer_types")) |ltv| {
            if (ltv == .array) {
                cfg.has_layer_types = true;
                cfg.full_layer_mask = 0;
                cfg.full_layer_mask_hi = 0;
                for (ltv.array.items, 0..) |it, idx| {
                    if (it == .string and std.mem.eql(u8, it.string, "full_attention")) {
                        if (idx < 64) {
                            cfg.full_layer_mask |= (@as(u64, 1) << @intCast(idx));
                        } else if (idx < 128) {
                            cfg.full_layer_mask_hi |= (@as(u64, 1) << @intCast(idx - 64));
                        }
                    }
                }
            }
        }

        try cfg.validate();
        return cfg;
    }

    pub fn loadFromDir(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !ModernBertConfig {
        const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{std.mem.trimEnd(u8, dir_path, "/")});
        defer allocator.free(cfg_path);
        const bytes = if (std.fs.path.isAbsolute(cfg_path))
            try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(4 * 1024 * 1024))
        else
            try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(bytes);
        return parseFromJson(allocator, bytes);
    }
};

fn jsonU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn jsonF32(v: std.json.Value) ?f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn jsonF64(v: std.json.Value) ?f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}
