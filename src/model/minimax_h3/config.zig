//! JSON configuration parser and validator for `MiniMax-H3` video DiT (`§10F`).
//! Note: paired with the converted `hix2` flat-key safetensors schema (see `tensor_map.zig`);
//! raw released `diffusers` `MiniMaxAI/MiniMax-H3` checkpoint adaptation lands in a follow-up wave.

const std = @import("std");
const dit = @import("../dit/mod.zig");

pub const Error = error{
    InvalidConfigJson,
    UnsupportedModelArchitecture,
    InvalidMiniMaxH3Config,
};

pub const MiniMaxH3Config = struct {
    width: u32 = 512,
    height: u32 = 512,
    num_frames: u32 = 17,
    fps_num: u32 = 24,
    fps_den: u32 = 1,
    latent_channels: u32 = 16,
    temporal_compression: u32 = 4,
    spatial_compression: u32 = 8,
    patch_t: u32 = 1,
    patch_h: u32 = 2,
    patch_w: u32 = 2,
    hidden_size: u32 = 1_536,
    num_hidden_layers: u32 = 32,
    num_attention_heads: u32 = 16,
    head_dim: u32 = 96,
    intermediate_size: u32 = 6_144,
    text_embed_dim: u32 = 1_536,
    rope_t_dim: u32 = 16,
    rope_h_dim: u32 = 40,
    rope_w_dim: u32 = 40,
    rope_theta: f32 = 10_000.0,
    norm_eps: f32 = 1e-6,
    guidance_scale: f32 = 4.0,
    num_inference_steps: u32 = 16,
    flow_shift: f32 = 3.0,
    qk_norm: bool = true,
    mlp_swiglu: bool = true,

    pub fn latentShape(self: *const MiniMaxH3Config) Error!struct { t: usize, h: usize, w: usize } {
        try self.validate();
        const lt = 1 + (@as(usize, self.num_frames - 1) / @as(usize, self.temporal_compression));
        const lh = @as(usize, self.height) / @as(usize, self.spatial_compression);
        const lw = @as(usize, self.width) / @as(usize, self.spatial_compression);
        return .{ .t = lt, .h = lh, .w = lw };
    }

    pub fn video3dShape(self: *const MiniMaxH3Config) Error!dit.patchify.Video3dShape {
        const ls = try self.latentShape();
        return .{
            .channels = self.latent_channels,
            .t = ls.t,
            .h = ls.h,
            .w = ls.w,
            .pt = self.patch_t,
            .ph = self.patch_h,
            .pw = self.patch_w,
        };
    }

    pub fn patchDim(self: *const MiniMaxH3Config) Error!usize {
        const s = try self.video3dShape();
        return s.patchDim() catch Error.InvalidMiniMaxH3Config;
    }

    pub fn validate(self: *const MiniMaxH3Config) Error!void {
        if (self.width == 0 or self.height == 0 or (self.width % 2) != 0 or (self.height % 2) != 0) {
            return Error.InvalidMiniMaxH3Config;
        }
        if (self.num_frames == 0 or self.fps_num == 0 or self.fps_den == 0) return Error.InvalidMiniMaxH3Config;
        if (self.latent_channels == 0 or self.temporal_compression == 0 or self.spatial_compression == 0) {
            return Error.InvalidMiniMaxH3Config;
        }
        if ((self.height % self.spatial_compression) != 0 or (self.width % self.spatial_compression) != 0) {
            return Error.InvalidMiniMaxH3Config;
        }
        if (((self.num_frames - 1) % self.temporal_compression) != 0) {
            return Error.InvalidMiniMaxH3Config;
        }
        const lt = 1 + (@as(usize, self.num_frames - 1) / @as(usize, self.temporal_compression));
        const lh = @as(usize, self.height) / @as(usize, self.spatial_compression);
        const lw = @as(usize, self.width) / @as(usize, self.spatial_compression);
        if (self.patch_t == 0 or self.patch_h == 0 or self.patch_w == 0) return Error.InvalidMiniMaxH3Config;
        if (lt % self.patch_t != 0 or lh % self.patch_h != 0 or lw % self.patch_w != 0) {
            return Error.InvalidMiniMaxH3Config;
        }
        if (self.hidden_size == 0 or self.num_hidden_layers == 0 or self.num_hidden_layers > 256) {
            return Error.InvalidMiniMaxH3Config;
        }
        if (self.num_attention_heads == 0 or self.head_dim == 0 or (self.head_dim % 2) != 0) {
            return Error.InvalidMiniMaxH3Config;
        }
        const expected_h = std.math.mul(u32, self.num_attention_heads, self.head_dim) catch {
            return Error.InvalidMiniMaxH3Config;
        };
        if (self.hidden_size != expected_h) return Error.InvalidMiniMaxH3Config;
        if (self.rope_t_dim == 0 or self.rope_h_dim == 0 or self.rope_w_dim == 0) {
            return Error.InvalidMiniMaxH3Config;
        }
        if ((self.rope_t_dim % 2) != 0 or (self.rope_h_dim % 2) != 0 or (self.rope_w_dim % 2) != 0) {
            return Error.InvalidMiniMaxH3Config;
        }
        const rope_th = std.math.add(u32, self.rope_t_dim, self.rope_h_dim) catch return Error.InvalidMiniMaxH3Config;
        const rope_sum = std.math.add(u32, rope_th, self.rope_w_dim) catch return Error.InvalidMiniMaxH3Config;
        if (rope_sum != self.head_dim) {
            return Error.InvalidMiniMaxH3Config;
        }
        if (self.intermediate_size == 0 or self.text_embed_dim == 0) return Error.InvalidMiniMaxH3Config;
        if (!std.math.isFinite(self.rope_theta) or !(self.rope_theta > 1.0)) return Error.InvalidMiniMaxH3Config;
        if (!std.math.isFinite(self.norm_eps) or !(self.norm_eps > 0.0)) return Error.InvalidMiniMaxH3Config;
        if (!std.math.isFinite(self.guidance_scale) or self.guidance_scale < 0.0) return Error.InvalidMiniMaxH3Config;
        if (self.num_inference_steps == 0) return Error.InvalidMiniMaxH3Config;
        if (!std.math.isFinite(self.flow_shift) or !(self.flow_shift > 0.0)) return Error.InvalidMiniMaxH3Config;
    }

    pub fn parseFromJson(allocator: std.mem.Allocator, json_bytes: []const u8) !MiniMaxH3Config {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch {
            return Error.InvalidConfigJson;
        };
        defer parsed.deinit();
        if (parsed.value != .object) return Error.InvalidConfigJson;
        const obj = parsed.value.object;

        if (obj.get("model_type")) |mt| {
            if (mt == .string) {
                const ok = std.mem.eql(u8, mt.string, "minimax_h3") or
                    std.mem.eql(u8, mt.string, "minimax_video") or
                    std.mem.eql(u8, mt.string, "h3_video");
                if (!ok) return Error.UnsupportedModelArchitecture;
            } else return Error.InvalidConfigJson;
        }

        var cfg = MiniMaxH3Config{};
        if (obj.get("width")) |v| cfg.width = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("height")) |v| cfg.height = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("num_frames")) |v| cfg.num_frames = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("fps_num")) |v| cfg.fps_num = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("fps_den")) |v| cfg.fps_den = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("latent_channels")) |v| cfg.latent_channels = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("temporal_compression")) |v| cfg.temporal_compression = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("spatial_compression")) |v| cfg.spatial_compression = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("patch_t")) |v| cfg.patch_t = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("patch_h")) |v| cfg.patch_h = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("patch_w")) |v| cfg.patch_w = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("hidden_size")) |v| cfg.hidden_size = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("num_hidden_layers")) |v| cfg.num_hidden_layers = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("num_attention_heads")) |v| cfg.num_attention_heads = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("head_dim")) |v| cfg.head_dim = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("intermediate_size")) |v| cfg.intermediate_size = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("text_embed_dim")) |v| cfg.text_embed_dim = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("rope_t_dim")) |v| cfg.rope_t_dim = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("rope_h_dim")) |v| cfg.rope_h_dim = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("rope_w_dim")) |v| cfg.rope_w_dim = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("rope_theta")) |v| cfg.rope_theta = jsonF32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("norm_eps")) |v| cfg.norm_eps = jsonF32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("guidance_scale")) |v| cfg.guidance_scale = jsonF32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("num_inference_steps")) |v| cfg.num_inference_steps = jsonU32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("flow_shift")) |v| cfg.flow_shift = jsonF32(v) orelse return Error.InvalidMiniMaxH3Config;
        if (obj.get("qk_norm")) |v| {
            if (v != .bool) return Error.InvalidMiniMaxH3Config;
            cfg.qk_norm = v.bool;
        }
        if (obj.get("mlp_swiglu")) |v| {
            if (v != .bool) return Error.InvalidMiniMaxH3Config;
            cfg.mlp_swiglu = v.bool;
        }

        try cfg.validate();
        return cfg;
    }
};

fn jsonU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn jsonF32(v: std.json.Value) ?f32 {
    const f: f32 = switch (v) {
        .float => |x| @floatCast(x),
        .integer => |x| @floatFromInt(x),
        else => return null,
    };
    if (!std.math.isFinite(f)) return null;
    return f;
}

test "MiniMaxH3Config default, JSON parse, and rejection cases" {
    const allocator = std.testing.allocator;
    const def = MiniMaxH3Config{};
    try def.validate();
    const ls = try def.latentShape();
    try std.testing.expectEqual(@as(usize, 5), ls.t);
    try std.testing.expectEqual(@as(usize, 64), ls.h);
    try std.testing.expectEqual(@as(usize, 64), ls.w);

    const single_frame = MiniMaxH3Config{ .num_frames = 1 };
    try std.testing.expectEqual(@as(usize, 1), (try single_frame.latentShape()).t);

    const non_causal = MiniMaxH3Config{ .num_frames = 4, .temporal_compression = 2 };
    try std.testing.expectError(Error.InvalidMiniMaxH3Config, non_causal.validate());

    const json =
        \\{"model_type":"minimax_h3","width":8,"height":8,"num_frames":5,"fps_num":24,"fps_den":1,"latent_channels":2,"temporal_compression":2,"spatial_compression":2,"patch_t":1,"patch_h":2,"patch_w":2,"hidden_size":12,"num_hidden_layers":1,"num_attention_heads":2,"head_dim":6,"intermediate_size":12,"text_embed_dim":4,"rope_t_dim":2,"rope_h_dim":2,"rope_w_dim":2,"num_inference_steps":2}
    ;
    const cfg = try MiniMaxH3Config.parseFromJson(allocator, json);
    try std.testing.expectEqual(@as(usize, 3), (try cfg.latentShape()).t);
    try std.testing.expectEqual(@as(usize, 8), try cfg.patchDim());

    try std.testing.expectError(
        Error.UnsupportedModelArchitecture,
        MiniMaxH3Config.parseFromJson(allocator, "{\"model_type\":\"wan\"}"),
    );
    try std.testing.expectError(
        Error.InvalidMiniMaxH3Config,
        MiniMaxH3Config.parseFromJson(allocator, "{\"width\":3}"),
    );
    try std.testing.expectError(
        Error.InvalidMiniMaxH3Config,
        MiniMaxH3Config.parseFromJson(allocator, "{\"rope_t_dim\":2,\"rope_h_dim\":2,\"rope_w_dim\":2,\"head_dim\":8,\"hidden_size\":128}"),
    );
    const ovf = MiniMaxH3Config{ .rope_t_dim = std.math.maxInt(u32) - 1, .rope_h_dim = 4, .rope_w_dim = 2 };
    try std.testing.expectError(Error.InvalidMiniMaxH3Config, ovf.validate());
}
