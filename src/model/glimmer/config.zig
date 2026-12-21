//! Muse-Glimmer-1.5 (30B) architectural constants, WMMA arch/toggle resolution,
//! and SWA-2048 vs Global-NoPE layer policy helpers.

const std = @import("std");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const model_config = @import("../../loader/model_config.zig");

pub const GlimmerDefaults = struct {
    pub const vocab_size: u32 = 202_048;
    pub const max_position_embeddings: usize = 1_048_576;
    pub const hidden_size: u32 = 6656;
    pub const intermediate_size: u32 = 19_968;
    pub const num_hidden_layers: u32 = 52;
    pub const num_attention_heads: u32 = 32;
    pub const num_key_value_heads: u32 = 2;
    pub const head_dim: u32 = 128;
    pub const sliding_window_size: u32 = 2048;
    pub const full_attention_interval: u32 = 4;
    pub const rope_theta: f32 = 500_000.0;
    pub const rms_norm_eps: f32 = 1.0e-5;
    pub const post_norm_eps: f32 = 1.0e-8;
    pub const qk_scale_factor: f32 = 3.87;
    pub const output_multiplier: f32 = 0.19611613513818404;
    pub const final_logit_softcapping: f32 = 20.0;
    pub const fq4_group_size: u32 = 256;
    pub const bos_token_id: u32 = 200_000;
    pub const eos_token_id_0: u32 = 200_001;
    pub const eos_token_id_1: u32 = 200_008;
    pub const pad_token_id: u32 = 200_018;
    pub const dflash2_block_size: u32 = 16;
    pub const dflash2_mask_token_id: u32 = 201_818;
};

pub fn targetSupportsWmma(gfx_target: u32) bool {
    if (gfx_target == hal.CPU_GFX_TARGET) return false;
    var buf: [16]u8 = undefined;
    const arch_name = hal.formatGfxArch(gfx_target, &buf);
    if (arch_spec.parseArchName(arch_name)) |aid| {
        return arch_spec.specFor(aid).has_wmma_i8;
    }
    return gfx_target >= 110000;
}

pub fn targetArchSupportsSlc(gfx_target: u32) bool {
    return targetSupportsWmma(gfx_target);
}

pub fn resolveWmmaEnabled(gfx_target: u32, mode: util.env.GlimmerWmmaMode) !bool {
    const hw_wmma = targetSupportsWmma(gfx_target);
    return switch (mode) {
        .auto => hw_wmma,
        .off => false,
        .on => if (hw_wmma) true else error.UnsupportedWmmaTarget,
    };
}

pub fn isGlimmerConfigCompatible(mc: *const model_config.ModelConfig) bool {
    return mc.arch == .muse_glimmer and
        mc.head_dim == 128 and
        mc.num_attention_heads >= mc.num_key_value_heads and
        mc.num_key_value_heads > 0 and
        (mc.num_attention_heads % mc.num_key_value_heads) == 0 and
        (mc.num_attention_heads / mc.num_key_value_heads) <= 16 and
        (mc.hidden_size % 256) == 0 and
        (mc.intermediate_size % 256) == 0;
}

test "resolveWmmaEnabled enforces hardware capability for auto/on/off" {
    const gfx1030_t: u32 = 100300;
    const gfx1100_t: u32 = 110000;

    try std.testing.expectEqual(false, try resolveWmmaEnabled(gfx1030_t, .auto));
    try std.testing.expectEqual(false, try resolveWmmaEnabled(gfx1030_t, .off));
    try std.testing.expectError(error.UnsupportedWmmaTarget, resolveWmmaEnabled(gfx1030_t, .on));

    try std.testing.expectEqual(true, try resolveWmmaEnabled(gfx1100_t, .auto));
    try std.testing.expectEqual(false, try resolveWmmaEnabled(gfx1100_t, .off));
    try std.testing.expectEqual(true, try resolveWmmaEnabled(gfx1100_t, .on));
}
