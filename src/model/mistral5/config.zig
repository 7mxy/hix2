//! Mistral-5-Nano (`Mistral5ForCausalLM`, `95B-A7B`) defaults, hybrid layer pattern
//! parser (`M`, `-`, `*`, `*E`, `ME`), and TP/EP dimension invariants.

const std = @import("std");
const model_config = @import("../../loader/model_config.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");

pub const Mistral5Defaults = struct {
    pub const vocab_size: u32 = 262_144;
    pub const max_position_embeddings: usize = 1_048_576;
    pub const hidden_size: u32 = 3072;
    pub const dense_intermediate_size: u32 = 12_288;
    pub const moe_expert_hidden_dim: u32 = 4096;
    pub const moe_shared_hidden_dim: u32 = 4096;
    pub const moe_latent_dim: u32 = 768;
    pub const num_populated_layers: u32 = 44;

    pub const wide_residual_streams: u32 = 3;
    pub const wide_residual_max_forget: f32 = 0.1;
    pub const rms_norm_eps: f32 = 1.0e-5;
    pub const squared_relu_clamp_scale: f32 = 16.0;

    // Gated Delta Product (GDP)
    pub const gdp_n_qk_heads: u32 = 24;
    pub const gdp_n_v_heads: u32 = 24;
    pub const gdp_qk_head_dim: u32 = 128;
    pub const gdp_v_head_dim: u32 = 64;
    pub const gdp_conv_kernel: u32 = 4;
    pub const gdp_num_householder: u32 = 3;

    // DSA Sparse MQA (NoPE)
    pub const dsa_n_heads: u32 = 16;
    pub const dsa_n_kv_heads: u32 = 1;
    pub const dsa_head_dim: u32 = 256;
    pub const dsa_idx_n_heads: u32 = 4;
    pub const dsa_idx_head_dim: u32 = 128;
    pub const dsa_idx_topk: u32 = 2048;
    pub const dsa_idx_norm_eps: f32 = 1.0e-6;

    // Shortcut Latent MoE
    pub const moe_num_experts: u32 = 512;
    pub const moe_top_k: u32 = 10;
    pub const moe_routed_scale: f32 = 3.16;

    // Normative HI2 v6.2 QAD transform seeds (explicit in checkpoint config.json)
    pub const default_col_seed: u32 = hi2_v6.SEED_COL;
    pub const default_row_seed: u32 = 2_654_435_769;
};

pub const AttnKind = enum(u8) { none, gdp, dsa };
pub const FfnKind = enum(u8) { none, dense, shortcut_moe };

pub const LayerBlock = struct {
    block_index: u32,
    src_layer_index: u32,
    attn_kind: AttnKind,
    ffn_kind: FfnKind,
    gdp_idx: u32,
    dsa_idx: u32,
    moe_idx: u32,
};

pub fn parsePattern(allocator: std.mem.Allocator, pattern: []const u8) ![]LayerBlock {
    if (pattern.len == 0) return error.InvalidLayerPattern;
    var list = std.ArrayList(LayerBlock).empty;
    errdefer list.deinit(allocator);

    var n_gdp: u32 = 0;
    var n_dsa: u32 = 0;
    var n_moe: u32 = 0;
    var i: usize = 0;
    while (i < pattern.len) {
        const ch = pattern[i];
        const bidx: u32 = @intCast(list.items.len);
        const src_idx: u32 = @intCast(i);
        switch (ch) {
            'M', '*' => {
                const attn: AttnKind = if (ch == 'M') .gdp else .dsa;
                var ffn: FfnKind = .none;
                var step: usize = 1;
                if (i + 1 < pattern.len and pattern[i + 1] == 'E') {
                    ffn = .shortcut_moe;
                    step = 2;
                }
                const g_i = if (attn == .gdp) blk: {
                    const idx = n_gdp;
                    n_gdp += 1;
                    break :blk idx;
                } else 0;
                const d_i = if (attn == .dsa) blk: {
                    const idx = n_dsa;
                    n_dsa += 1;
                    break :blk idx;
                } else 0;
                const m_i = if (ffn == .shortcut_moe) blk: {
                    const idx = n_moe;
                    n_moe += 1;
                    break :blk idx;
                } else 0;
                try list.append(allocator, .{
                    .block_index = bidx,
                    .src_layer_index = src_idx,
                    .attn_kind = attn,
                    .ffn_kind = ffn,
                    .gdp_idx = g_i,
                    .dsa_idx = d_i,
                    .moe_idx = m_i,
                });
                i += step;
            },
            '-' => {
                try list.append(allocator, .{
                    .block_index = bidx,
                    .src_layer_index = src_idx,
                    .attn_kind = .none,
                    .ffn_kind = .dense,
                    .gdp_idx = 0,
                    .dsa_idx = 0,
                    .moe_idx = 0,
                });
                i += 1;
            },
            'E' => {
                const m_i = n_moe;
                n_moe += 1;
                try list.append(allocator, .{
                    .block_index = bidx,
                    .src_layer_index = src_idx,
                    .attn_kind = .none,
                    .ffn_kind = .shortcut_moe,
                    .gdp_idx = 0,
                    .dsa_idx = 0,
                    .moe_idx = m_i,
                });
                i += 1;
            },
            else => return error.InvalidLayerPattern,
        }
    }
    return try list.toOwnedSlice(allocator);
}

pub fn defaultModelConfig() model_config.ModelConfig {
    return model_config.defaultsForArch(.mistral5);
}

test "parsePattern decodes Mistral-5-Nano 72-slot pattern into 44 populated blocks" {
    const allocator = std.testing.allocator;
    const pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    const blocks = try parsePattern(allocator, pat);
    defer allocator.free(blocks);

    try std.testing.expectEqual(@as(usize, 44), blocks.len);
    var gdp_cnt: usize = 0;
    var dsa_cnt: usize = 0;
    var dense_cnt: usize = 0;
    var moe_cnt: usize = 0;
    for (blocks) |b| {
        if (b.attn_kind == .gdp) gdp_cnt += 1;
        if (b.attn_kind == .dsa) dsa_cnt += 1;
        if (b.ffn_kind == .dense) dense_cnt += 1;
        if (b.ffn_kind == .shortcut_moe) moe_cnt += 1;
    }
    try std.testing.expectEqual(@as(usize, 32), gdp_cnt);
    try std.testing.expectEqual(@as(usize, 8), dsa_cnt);
    try std.testing.expectEqual(@as(usize, 4), dense_cnt);
    try std.testing.expectEqual(@as(usize, 28), moe_cnt);
    try std.testing.expectEqual(@as(u32, 5), blocks[5].src_layer_index);
    try std.testing.expectEqual(AttnKind.dsa, blocks[5].attn_kind);
    try std.testing.expectEqual(FfnKind.shortcut_moe, blocks[5].ffn_kind);
    try std.testing.expectEqual(@as(u32, 7), blocks[6].src_layer_index);
}
