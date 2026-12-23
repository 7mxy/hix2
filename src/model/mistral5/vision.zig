//! Mistral-5-Nano Pixtral Vision Encoder + VCN HW JPEG DMA-BUF Pipeline.
//!
//! Matches Mistral native `vision_encoder` + `pre_mm_projector_norm` + `patch_merger`
//! + `vision_language_adapter`:
//! - Keys bicubic resize (a=-0.75, matching cv2.INTER_CUBIC) + Pixtral CLIP normalization
//!   + [C=3, 14, 14] patchify (zero-padded to K%8==0 for Wave32 tiled GEMM).
//! - Patch conv (`2048 x 592`) -> `ln_pre` RMSNorm (eps=1e-5).
//! - `30` bidirectional ViT blocks (`RMSNorm` -> stacked `wqkv` -> interleaved-pair 2D axial
//!   RoPE (`head_dim=128`) -> Wave32 `vit_attn_f16` -> `wo`+resid -> `RMSNorm` -> SwiGLU `w13/w2`+resid).
//! - `pre_mm_projector_norm` -> 2x2 channel-major `[D, 2, 2]` `patch_merger` -> `gelu_tanh` adapter (`2048 -> 3072 -> 3072`).
//! - AQL graph capture + DMA-BUF `y_va`/`uv_va` in-place packet patching for VCN zero-host-bounce execution.
const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const model_config = @import("../../loader/model_config.zig");
const types = @import("types.zig");

const pipe: hal.DispatchOpts = .{ .flush_doorbell = false };

pub const MAX_STAGE_DIM: u32 = 16_384;
pub const MAX_STAGE_PIXELS: u64 = 64 * 1024 * 1024;

pub fn validateStageDims(width: u32, height: u32) !void {
    if (width == 0 or height == 0) return error.InvalidImageDimensions;
    if (width > MAX_STAGE_DIM or height > MAX_STAGE_DIM or
        @as(u64, width) * @as(u64, height) > MAX_STAGE_PIXELS)
    {
        return error.ImageTooLarge;
    }
}

pub const PIXTRAL_MEAN: [3]f32 = .{ 0.48145466, 0.4578275, 0.40821073 };
pub const PIXTRAL_INV_STD: [3]f32 = .{
    1.0 / 0.26862954,
    1.0 / 0.26130258,
    1.0 / 0.27577711,
};

pub const Mistral5VisionConfig = struct {
    hidden_size: u32 = 2048,
    intermediate_size: u32 = 6144,
    num_layers: u32 = 30,
    num_heads: u32 = 16,
    head_dim: u32 = 128,
    out_hidden_size: u32 = 3072,
    patch_size: u32 = 14,
    spatial_merge_size: u32 = 2,
    max_image_size: u32 = 1540,
    layer_norm_eps: f32 = 1.0e-5,
    rope_theta: f32 = 10_000.0,
    projector_gelu_tanh: bool = true,
    has_pre_mm_norm: bool = true,
    image_token_id: u32 = 10,
    image_break_token_id: u32 = 12,
    image_end_token_id: u32 = 13,

    pub fn fromModelConfig(mc: model_config.ModelConfig) Mistral5VisionConfig {
        const heads = @max(mc.vis_num_attention_heads, 1);
        return .{
            .hidden_size = mc.vis_hidden_size,
            .intermediate_size = mc.vis_intermediate_size,
            .num_layers = mc.vis_num_hidden_layers,
            .num_heads = heads,
            .head_dim = mc.vis_hidden_size / heads,
            .out_hidden_size = if (mc.vis_out_hidden_size > 0) mc.vis_out_hidden_size else mc.hidden_size,
            .patch_size = mc.vis_patch_size,
            .spatial_merge_size = mc.vis_spatial_merge_size,
            .max_image_size = mc.vis_image_size,
            .layer_norm_eps = mc.vis_layer_norm_eps,
            .rope_theta = mc.vis_rope_theta,
            .projector_gelu_tanh = mc.vis_projector_gelu_tanh,
            .has_pre_mm_norm = mc.vis_pre_mm_norm,
            .image_token_id = mc.image_token_id orelse 10,
            .image_break_token_id = mc.vis_image_break_token_id orelse 12,
            .image_end_token_id = mc.vis_image_end_token_id orelse 13,
        };
    }

    pub fn fromWeights(vw: *const types.VisionWeights, out_hidden_size: u32) Mistral5VisionConfig {
        return .{
            .hidden_size = vw.hidden_size,
            .intermediate_size = vw.intermediate_size,
            .num_layers = @intCast(vw.blocks.len),
            .num_heads = vw.num_heads,
            .head_dim = vw.head_dim,
            .out_hidden_size = out_hidden_size,
            .patch_size = vw.patch_size,
            .spatial_merge_size = vw.spatial_merge_size,
            .max_image_size = vw.max_image_size,
            .layer_norm_eps = vw.layer_norm_eps,
            .rope_theta = vw.rope_theta,
            .projector_gelu_tanh = vw.projector_gelu_tanh,
            .has_pre_mm_norm = vw.pre_mm_norm_va != 0,
            .image_token_id = vw.image_token_id,
            .image_break_token_id = vw.image_break_token_id,
            .image_end_token_id = vw.image_end_token_id,
        };
    }

    pub fn patchKRaw(self: Mistral5VisionConfig) u32 {
        return 3 * self.patch_size * self.patch_size;
    }

    pub fn patchKPad(self: Mistral5VisionConfig) u32 {
        return std.mem.alignForward(u32, self.patchKRaw(), 8);
    }

    pub fn mergerInDim(self: Mistral5VisionConfig) u32 {
        return self.hidden_size * self.spatial_merge_size * self.spatial_merge_size;
    }

    pub fn maxPatches(self: Mistral5VisionConfig) u32 {
        const factor = self.patch_size * self.spatial_merge_size;
        const max_tok_side = (self.max_image_size - 1) / factor + 1;
        const max_grid_side = max_tok_side * self.spatial_merge_size;
        return max_grid_side * max_grid_side;
    }
};

pub const ImageGrid = struct {
    dst_w: u32,
    dst_h: u32,
    grid_w: u32,
    grid_h: u32,
    tok_w: u32,
    tok_h: u32,
    n_patches: u32,
    n_merged: u32,
    n_expanded_tokens: u32,
};

pub fn computeImageGrid(cfg: Mistral5VisionConfig, width: u32, height: u32) !ImageGrid {
    if (width == 0 or height == 0) return error.InvalidImageDimensions;
    const max_sz: f64 = @floatFromInt(cfg.max_image_size);
    const wf: f64 = @floatFromInt(width);
    const hf: f64 = @floatFromInt(height);
    const ratio: f64 = @max(hf / max_sz, wf / max_sz);
    var w_eff: u32 = width;
    var h_eff: u32 = height;
    if (ratio > 1.0) {
        const rw: u32 = @intFromFloat(@round(wf / ratio));
        const rh: u32 = @intFromFloat(@round(hf / ratio));
        w_eff = @max(rw, 1);
        h_eff = @max(rh, 1);
    }
    const factor = cfg.patch_size * cfg.spatial_merge_size;
    const tok_w = (w_eff - 1) / factor + 1;
    const tok_h = (h_eff - 1) / factor + 1;
    const dst_w = tok_w * factor;
    const dst_h = tok_h * factor;
    const grid_w = dst_w / cfg.patch_size;
    const grid_h = dst_h / cfg.patch_size;
    return .{
        .dst_w = dst_w,
        .dst_h = dst_h,
        .grid_w = grid_w,
        .grid_h = grid_h,
        .tok_w = tok_w,
        .tok_h = tok_h,
        .n_patches = grid_w * grid_h,
        .n_merged = tok_w * tok_h,
        .n_expanded_tokens = tok_h * (tok_w + 1),
    };
}

/// Emit `([IMG] * tok_w + [IMG_BREAK]) * tok_h` with final `[IMG_BREAK]` replaced by `[IMG_END]`.
pub fn appendExpandedImageTokens(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u32),
    cfg: Mistral5VisionConfig,
    grid: ImageGrid,
) !void {
    try out.ensureUnusedCapacity(allocator, grid.n_expanded_tokens);
    for (0..grid.tok_h) |row| {
        for (0..grid.tok_w) |_| {
            out.appendAssumeCapacity(cfg.image_token_id);
        }
        const term = if (row + 1 == grid.tok_h) cfg.image_end_token_id else cfg.image_break_token_id;
        out.appendAssumeCapacity(term);
    }
}

pub const VisionKernels = struct {
    nv12_to_rgb: hal.KernelDesc,
    resize_h: hal.KernelDesc,
    resize_v_patchify: hal.KernelDesc,
    vit_rmsnorm: hal.KernelDesc,
    vit_gemm: hal.KernelDesc,
    vit_qkv_rope: hal.KernelDesc,
    vit_attn: hal.KernelDesc,
    vit_swiglu: hal.KernelDesc,
    vit_patch_merge: hal.KernelDesc,

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
    ) !VisionKernels {
        const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "mistral5_vision.hsaco");
        return .{
            .nv12_to_rgb = try device.getKernel(mod, "hix2_mistral5_nv12_to_rgb"),
            .resize_h = try device.getKernel(mod, "hix2_mistral5_resize_h"),
            .resize_v_patchify = try device.getKernel(mod, "hix2_mistral5_resize_v_patchify"),
            .vit_rmsnorm = try device.getKernel(mod, "hix2_mistral5_vit_rmsnorm_f16"),
            .vit_gemm = try device.getKernel(mod, "hix2_mistral5_vit_gemm_f16"),
            .vit_qkv_rope = try device.getKernel(mod, "hix2_mistral5_vit_qkv_rope_f16"),
            .vit_attn = try device.getKernel(mod, "hix2_mistral5_vit_attn_f16"),
            .vit_swiglu = try device.getKernel(mod, "hix2_mistral5_vit_swiglu_f16"),
            .vit_patch_merge = try device.getKernel(mod, "hix2_mistral5_vit_patch_merge_f16"),
        };
    }
};

pub const BlockVAs = struct {
    attn_norm: u64,
    wqkv: u64,
    wo: u64,
    ffn_norm: u64,
    w13: u64,
    w2: u64,
};

pub const Observer = struct {
    ctx: ?*anyopaque = null,
    after_patch_conv: ?*const fn (?*anyopaque, u64, u32) anyerror!void = null,
    after_block0: ?*const fn (?*anyopaque, u64, u32) anyerror!void = null,
    after_blocks: ?*const fn (?*anyopaque, u64, u32) anyerror!void = null,
    after_merger: ?*const fn (?*anyopaque, u64, u32) anyerror!void = null,
};

pub const Source = union(enum) {
    rgb_u8: []const u8,
    nv12_va: struct { y: u64, uv: u64, y_pitch: u32, uv_pitch: u32, is_gray: bool = false },
};

pub const Mistral5VitGraphKey = struct {
    width: u32,
    height: u32,
    y_pitch: u32,
    uv_pitch: u32,
    is_gray: u8,
    grid_h: u32,
    grid_w: u32,
    raw_va: u64,
    tmp_va: u64,
};

const Mistral5VitGraphCache = aql_graph.AqlGraphCache(Mistral5VitGraphKey, 16, 128 * 1024);

pub const Mistral5Vision = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    cfg: Mistral5VisionConfig,
    k: VisionKernels,
    max_patches: u32,
    arena: arena_mod.VramArena,

    patch_conv_va: u64,
    ln_pre_va: u64,
    blocks: []BlockVAs,
    pre_mm_norm_va: u64,
    patch_merger_va: u64,
    adapter_w_in_va: u64,
    adapter_w_out_va: u64,

    // Scratch buffers inside `arena`
    px_va: u64,
    h_va: u64,
    norm_va: u64,
    wide_va: u64, // max(N * 3*V_H, N * 2*V_I)
    mid_va: u64, // max(N * V_H, N * V_I)
    adp_hid_va: u64,
    out_emb_va: u64,
    out_slice: arena_mod.VramSlice,

    raw_buf: ?hal.GpuBuf = null,
    resize_tmp_buf: ?hal.GpuBuf = null,
    vit_graph_cache: Mistral5VitGraphCache = .{},
    vit_graph_hits: u64 = 0,
    vit_graph_misses: u64 = 0,
    active_capture: ?*aql_graph.AqlGraph = null,

    pub fn actBytes(cfg: Mistral5VisionConfig, max_patches: u32) usize {
        const n: usize = max_patches;
        const vh: usize = cfg.hidden_size;
        const vi: usize = cfg.intermediate_size;
        const merge_u: usize = @as(usize, cfg.spatial_merge_size) * cfg.spatial_merge_size;
        const n_merged: usize = (n + merge_u - 1) / merge_u;
        const px_b = n * cfg.patchKPad() * 2;
        const h_b = n * vh * 4; // FP32 residual stream (Pixtral ViT activations reach >65504 in deeper blocks)
        const norm_b = @max(n * vh, n_merged * cfg.mergerInDim()) * 2;
        const wide_b = @max(n * 3 * vh, n * 2 * vi) * 2;
        const mid_b = @max(n * vh, n * vi) * 2;
        const adp_b = n_merged * cfg.out_hidden_size * 2;
        const out_b = n_merged * cfg.out_hidden_size * 2;
        return px_b + h_b + norm_b + wide_b + mid_b + adp_b + out_b + 8 * 1024;
    }

    pub fn weightBytes(cfg: Mistral5VisionConfig) usize {
        const vh: usize = cfg.hidden_size;
        const vi: usize = cfg.intermediate_size;
        const hl: usize = cfg.out_hidden_size;
        const patch_b = vh * cfg.patchKPad() * 2;
        const ln_pre_b = vh * 2;
        const per_blk = (2 * vh + 4 * vh * vh + 3 * vh * vi) * 2;
        const proj_b = (vh + vh * cfg.mergerInDim() + hl * vh + hl * hl) * 2;
        return patch_b + ln_pre_b + cfg.num_layers * per_blk + proj_b + 16 * 1024;
    }

    fn allocScratch(
        allocator: std.mem.Allocator,
        arena: *arena_mod.VramArena,
        cfg: Mistral5VisionConfig,
        max_patches: u32,
    ) !struct {
        blocks: []BlockVAs,
        px: u64,
        h: u64,
        norm: u64,
        wide: u64,
        mid: u64,
        adp_hid: u64,
        out_emb: u64,
        out_slice: arena_mod.VramSlice,
    } {
        const blocks = try allocator.alloc(BlockVAs, cfg.num_layers);
        errdefer allocator.free(blocks);
        const n: usize = max_patches;
        const vh: usize = cfg.hidden_size;
        const vi: usize = cfg.intermediate_size;
        const merge_u: usize = @as(usize, cfg.spatial_merge_size) * cfg.spatial_merge_size;
        const n_merged: usize = (n + merge_u - 1) / merge_u;

        const px_sl = try arena.alloc(n * cfg.patchKPad() * 2, 128);
        const h_sl = try arena.alloc(n * vh * 4, 128);
        const norm_sl = try arena.alloc(@max(n * vh, n_merged * cfg.mergerInDim()) * 2, 128);
        const wide_sl = try arena.alloc(@max(n * 3 * vh, n * 2 * vi) * 2, 128);
        const mid_sl = try arena.alloc(@max(n * vh, n * vi) * 2, 128);
        const adp_sl = try arena.alloc(n_merged * cfg.out_hidden_size * 2, 128);
        const out_sl = try arena.alloc(n_merged * cfg.out_hidden_size * 2, 128);

        return .{
            .blocks = blocks,
            .px = px_sl.va,
            .h = h_sl.va,
            .norm = norm_sl.va,
            .wide = wide_sl.va,
            .mid = mid_sl.va,
            .adp_hid = adp_sl.va,
            .out_emb = out_sl.va,
            .out_slice = out_sl,
        };
    }

    pub fn initFromWeights(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        vw: *const types.VisionWeights,
        out_hidden_size: u32,
        max_patches_override: ?u32,
    ) !Mistral5Vision {
        const cfg = Mistral5VisionConfig.fromWeights(vw, out_hidden_size);
        if (cfg.head_dim != 64 and cfg.head_dim != 128) return error.UnsupportedVisionHeadDim;
        const max_p = max_patches_override orelse cfg.maxPatches();
        const k = try VisionKernels.load(allocator, io, device, dev_idx, hsaco_dir);
        var arena = try arena_mod.VramArena.init(device, dev_idx, actBytes(cfg, max_p), mem_kind);
        errdefer arena.deinit(device);

        const st = try allocScratch(allocator, &arena, cfg, max_p);
        errdefer allocator.free(st.blocks);
        for (vw.blocks, 0..) |b, i| {
            st.blocks[i] = .{
                .attn_norm = b.attn_norm_va,
                .wqkv = b.wqkv.va,
                .wo = b.wo.va,
                .ffn_norm = b.ffn_norm_va,
                .w13 = b.w13.va,
                .w2 = b.w2.va,
            };
        }

        return .{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_idx,
            .mem_kind = mem_kind,
            .q = q,
            .sig = sig,
            .cfg = cfg,
            .k = k,
            .max_patches = max_p,
            .arena = arena,
            .patch_conv_va = vw.patch_conv.va,
            .ln_pre_va = vw.ln_pre_va,
            .blocks = st.blocks,
            .pre_mm_norm_va = vw.pre_mm_norm_va,
            .patch_merger_va = vw.patch_merger.va,
            .adapter_w_in_va = vw.adapter_w_in.va,
            .adapter_w_out_va = vw.adapter_w_out.va,
            .px_va = st.px,
            .h_va = st.h,
            .norm_va = st.norm,
            .wide_va = st.wide,
            .mid_va = st.mid,
            .adp_hid_va = st.adp_hid,
            .out_emb_va = st.out_emb,
            .out_slice = st.out_slice,
        };
    }

    pub const SyntheticBlockHostWeights = struct {
        attn_norm: []const u16,
        wqkv: []const u16,
        wo: []const u16,
        ffn_norm: []const u16,
        w13: []const u16,
        w2: []const u16,
    };

    pub const SyntheticHostWeights = struct {
        patch_conv: []const u16,
        ln_pre: []const u16,
        blocks: []const SyntheticBlockHostWeights,
        pre_mm_norm: ?[]const u16,
        patch_merger: []const u16,
        adapter_w_in: []const u16,
        adapter_w_out: []const u16,
    };

    pub fn initSyntheticHost(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        cfg: Mistral5VisionConfig,
        max_patches: u32,
        hw: SyntheticHostWeights,
    ) !Mistral5Vision {
        if (hw.blocks.len != cfg.num_layers) return error.InvalidVisionConfig;
        if (cfg.head_dim != 64 and cfg.head_dim != 128) return error.UnsupportedVisionHeadDim;
        const k = try VisionKernels.load(allocator, io, device, dev_idx, hsaco_dir);
        var arena = try arena_mod.VramArena.init(device, dev_idx, weightBytes(cfg) + actBytes(cfg, max_patches), mem_kind);
        errdefer arena.deinit(device);

        const st = try allocScratch(allocator, &arena, cfg, max_patches);
        errdefer allocator.free(st.blocks);

        const patch_conv_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(hw.patch_conv), 128)).va;
        const ln_pre_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(hw.ln_pre), 128)).va;
        for (hw.blocks, 0..) |b, i| {
            st.blocks[i] = .{
                .attn_norm = (try arena.allocUpload(device, std.mem.sliceAsBytes(b.attn_norm), 128)).va,
                .wqkv = (try arena.allocUpload(device, std.mem.sliceAsBytes(b.wqkv), 128)).va,
                .wo = (try arena.allocUpload(device, std.mem.sliceAsBytes(b.wo), 128)).va,
                .ffn_norm = (try arena.allocUpload(device, std.mem.sliceAsBytes(b.ffn_norm), 128)).va,
                .w13 = (try arena.allocUpload(device, std.mem.sliceAsBytes(b.w13), 128)).va,
                .w2 = (try arena.allocUpload(device, std.mem.sliceAsBytes(b.w2), 128)).va,
            };
        }
        const pre_mm_norm_va: u64 = if (hw.pre_mm_norm) |p|
            (try arena.allocUpload(device, std.mem.sliceAsBytes(p), 128)).va
        else
            0;
        const patch_merger_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(hw.patch_merger), 128)).va;
        const adapter_w_in_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(hw.adapter_w_in), 128)).va;
        const adapter_w_out_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(hw.adapter_w_out), 128)).va;

        return .{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_idx,
            .mem_kind = mem_kind,
            .q = q,
            .sig = sig,
            .cfg = cfg,
            .k = k,
            .max_patches = max_patches,
            .arena = arena,
            .patch_conv_va = patch_conv_va,
            .ln_pre_va = ln_pre_va,
            .blocks = st.blocks,
            .pre_mm_norm_va = pre_mm_norm_va,
            .patch_merger_va = patch_merger_va,
            .adapter_w_in_va = adapter_w_in_va,
            .adapter_w_out_va = adapter_w_out_va,
            .px_va = st.px,
            .h_va = st.h,
            .norm_va = st.norm,
            .wide_va = st.wide,
            .mid_va = st.mid,
            .adp_hid_va = st.adp_hid,
            .out_emb_va = st.out_emb,
            .out_slice = st.out_slice,
        };
    }

    pub fn deinit(self: *Mistral5Vision) void {
        const drained = if (self.sync()) |_| true else |_| false;
        if (drained) {
            self.vit_graph_cache.deinit();
            if (self.raw_buf) |b| self.device.freeMem(b);
            if (self.resize_tmp_buf) |b| self.device.freeMem(b);
        }
        self.allocator.free(self.blocks);
        if (drained) self.arena.deinit(self.device);
    }

    fn ensureBuf(self: *Mistral5Vision, buf_opt: *?hal.GpuBuf, need_bytes: usize) !u64 {
        const bytes = @max(need_bytes, 64);
        if (buf_opt.*) |b| {
            if (b.size >= bytes) return b.va;
            self.device.freeMem(b);
            buf_opt.* = null;
        }
        const nb = try self.device.allocMem(self.dev_idx, bytes, self.mem_kind);
        buf_opt.* = nb;
        return nb.va;
    }

    pub fn sync(self: *const Mistral5Vision) !void {
        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 30_000_000_000);
    }

    fn submitRmsNorm(self: *const Mistral5Vision, x_va: u64, w_va: u64, out_va: u64, m: u32, dim: u32, flags: u32) !void {
        const args = abi.Hix2Mistral5VitRmsNormArgs{
            .x_va = x_va,
            .w_va = w_va,
            .out_va = out_va,
            .m_tokens = m,
            .dim = dim,
            .eps = self.cfg.layer_norm_eps,
            .flags = flags,
        };
        try self.device.submitKernelEx(self.q, self.k.vit_rmsnorm, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, pipe);
    }

    fn submitGemm(
        self: *const Mistral5Vision,
        a_va: u64,
        w_va: u64,
        c_va: u64,
        res_va: u64,
        m: u32,
        n: u32,
        k: u32,
        epilogue_kind: u32,
    ) !void {
        const args = abi.Hix2Mistral5VitGemmArgs{
            .a_va = a_va,
            .w_va = w_va,
            .c_va = c_va,
            .res_va = res_va,
            .m = m,
            .n = n,
            .k = k,
            .lda = k,
            .ldw = k,
            .ldc = n,
            .epilogue_kind = epilogue_kind,
            .pad = 0,
        };
        const ntm = (m + 63) / 64;
        const ntn = (n + 127) / 128;
        try self.device.submitKernelEx(self.q, self.k.vit_gemm, .{ ntm * ntn, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, pipe);
    }

    pub fn stageImage(self: *Mistral5Vision, src: Source, width: u32, height: u32, grid: ImageGrid) !void {
        try validateStageDims(width, height);
        if (grid.n_patches == 0 or grid.n_patches > self.max_patches) return error.TooManyVisionPatches;
        const raw_bytes = @as(usize, width) * height * 3;
        const tmp_bytes = @as(usize, height) * grid.dst_w * 3 * @sizeOf(f32);
        const raw_va = try self.ensureBuf(&self.raw_buf, raw_bytes);
        const tmp_va = try self.ensureBuf(&self.resize_tmp_buf, tmp_bytes);

        switch (src) {
            .rgb_u8 => |rgb| {
                if (rgb.len != raw_bytes) return error.LengthMismatch;
                try self.device.copyH2D(self.raw_buf.?, 0, rgb);
            },
            .nv12_va => |nv| {
                const nv_args = abi.Hix2Mistral5Nv12ToRgbArgs{
                    .y_va = nv.y,
                    .uv_va = nv.uv,
                    .rgb_va = raw_va,
                    .width = width,
                    .height = height,
                    .y_pitch = nv.y_pitch,
                    .uv_pitch = nv.uv_pitch,
                    .is_gray = if (nv.is_gray) 1 else 0,
                    .pad = 0,
                };
                try self.device.submitKernelEx(
                    self.q,
                    self.k.nv12_to_rgb,
                    .{ (width * height + 255) / 256, 1, 1 },
                    .{ 256, 1, 1 },
                    0,
                    std.mem.asBytes(&nv_args),
                    null,
                    pipe,
                );
                if (self.active_capture) |g| {
                    try g.recordPatch(0, @offsetOf(abi.Hix2Mistral5Nv12ToRgbArgs, "y_va"), .y_va_u64);
                    try g.recordPatch(0, @offsetOf(abi.Hix2Mistral5Nv12ToRgbArgs, "uv_va"), .uv_va_u64);
                }
            },
        }

        const rh_args = abi.Hix2Mistral5ResizeHArgs{
            .rgb_va = raw_va,
            .tmp_va = tmp_va,
            .src_w = width,
            .src_h = height,
            .dst_w = grid.dst_w,
            .pad = 0,
        };
        try self.device.submitKernelEx(
            self.q,
            self.k.resize_h,
            .{ (grid.dst_w + 31) / 32, (height + 7) / 8, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&rh_args),
            null,
            pipe,
        );

        const rv_args = abi.Hix2Mistral5ResizeVPatchifyArgs{
            .tmp_va = tmp_va,
            .out_patches_va = self.px_va,
            .src_w = width,
            .src_h = height,
            .dst_w = grid.dst_w,
            .dst_h = grid.dst_h,
            .patch_size = self.cfg.patch_size,
            .patch_k_pad = self.cfg.patchKPad(),
            .mean = PIXTRAL_MEAN,
            .inv_std = PIXTRAL_INV_STD,
        };
        try self.device.submitKernelEx(
            self.q,
            self.k.resize_v_patchify,
            .{ grid.n_patches, 1, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&rv_args),
            null,
            pipe,
        );
    }

    pub fn encodePatchesAsync(
        self: *const Mistral5Vision,
        px_va_opt: ?u64,
        grid_h: u32,
        grid_w: u32,
        obs: Observer,
    ) !u64 {
        const n_patches = grid_h * grid_w;
        if (n_patches == 0 or n_patches > self.max_patches) return error.TooManyVisionPatches;
        const ms = self.cfg.spatial_merge_size;
        const unit = ms * ms;
        if ((grid_h % ms) != 0 or (grid_w % ms) != 0 or (n_patches % unit) != 0) {
            return error.InvalidVisionGrid;
        }
        const n_merged = n_patches / unit;
        const vh = self.cfg.hidden_size;
        const vi = self.cfg.intermediate_size;
        const hl = self.cfg.out_hidden_size;
        const px_va = px_va_opt orelse self.px_va;

        // 1. patch_conv (FP32 out) + ln_pre (FP32 -> FP32)
        try self.submitGemm(px_va, self.patch_conv_va, self.h_va, 0, n_patches, vh, self.cfg.patchKPad(), 5);
        try self.submitRmsNorm(self.h_va, self.ln_pre_va, self.h_va, n_patches, vh, 3);
        if (obs.after_patch_conv) |cb| {
            try self.sync();
            try cb(obs.ctx, self.h_va, n_patches);
        }

        // 2. ViT transformer blocks (FP32 residual stream h_va, FP16 normalized/FFN/attn activations)
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
        const attn_bq: u32 = 64;
        for (self.blocks, 0..) |blk, li| {
            try self.submitRmsNorm(self.h_va, blk.attn_norm, self.norm_va, n_patches, vh, 1);
            try self.submitGemm(self.norm_va, blk.wqkv, self.wide_va, 0, n_patches, 3 * vh, vh, 0);

            const rope_args = abi.Hix2Mistral5VitQkvRopeArgs{
                .qkv_va = self.wide_va,
                .m_patches = n_patches,
                .grid_w = grid_w,
                .n_heads = self.cfg.num_heads,
                .head_dim = self.cfg.head_dim,
                .qkv_stride = 3 * vh,
                .rope_theta = self.cfg.rope_theta,
            };
            try self.device.submitKernelEx(self.q, self.k.vit_qkv_rope, .{ n_patches, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rope_args), null, pipe);

            const attn_args = abi.Hix2Mistral5VitAttnArgs{
                .qkv_va = self.wide_va,
                .out_va = self.mid_va,
                .m_patches = n_patches,
                .n_heads = self.cfg.num_heads,
                .head_dim = self.cfg.head_dim,
                .qkv_stride = 3 * vh,
                .scale = scale,
                .pad = 0,
            };
            // On RDNA2 BQ=16, on RDNA3 BQ=64; launching with BQ=16 safely covers both (extra RDNA3 blocks early-return q0>=M)
            const n_attn_q_blocks = (n_patches + 15) / 16;
            _ = attn_bq;
            try self.device.submitKernelEx(self.q, self.k.vit_attn, .{ self.cfg.num_heads, n_attn_q_blocks, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&attn_args), null, pipe);

            // wo + FP32 residual add directly into h_va
            try self.submitGemm(self.mid_va, blk.wo, self.h_va, self.h_va, n_patches, vh, vh, 4);

            // FFN: norm -> w13 -> swiglu -> w2 + FP32 residual add
            try self.submitRmsNorm(self.h_va, blk.ffn_norm, self.norm_va, n_patches, vh, 1);
            try self.submitGemm(self.norm_va, blk.w13, self.wide_va, 0, n_patches, 2 * vi, vh, 0);

            const sg_args = abi.Hix2Mistral5VitSwigluArgs{
                .gate_up_va = self.wide_va,
                .out_va = self.mid_va,
                .m_tokens = n_patches,
                .inter_dim = vi,
            };
            try self.device.submitKernelEx(self.q, self.k.vit_swiglu, .{ n_patches, ((vi / 2) + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sg_args), null, pipe);

            try self.submitGemm(self.mid_va, blk.w2, self.h_va, self.h_va, n_patches, vh, vi, 4);

            if (li == 0) if (obs.after_block0) |cb| {
                try self.sync();
                try cb(obs.ctx, self.h_va, n_patches);
            };
        }
        if (obs.after_blocks) |cb| {
            try self.sync();
            try cb(obs.ctx, self.h_va, n_patches);
        }

        // 3. pre_mm_projector_norm (FP32 -> FP16 mid_va) -> 2x2 channel-major gather -> patch_merger -> adapter (w_in + gelu -> w_out)
        if (self.pre_mm_norm_va != 0) {
            try self.submitRmsNorm(self.h_va, self.pre_mm_norm_va, self.mid_va, n_patches, vh, 1);
        } else {
            try self.submitRmsNorm(self.h_va, 0, self.mid_va, n_patches, vh, 4);
        }

        const pm_args = abi.Hix2Mistral5VitPatchMergeArgs{
            .x_va = self.mid_va,
            .out_va = self.norm_va,
            .grid_h = grid_h,
            .grid_w = grid_w,
            .merge_size = ms,
            .hidden_size = vh,
        };
        try self.device.submitKernelEx(self.q, self.k.vit_patch_merge, .{ n_merged, (vh + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pm_args), null, pipe);

        try self.submitGemm(self.norm_va, self.patch_merger_va, self.mid_va, 0, n_merged, vh, self.cfg.mergerInDim(), 0);
        const epi_act: u32 = if (self.cfg.projector_gelu_tanh) 2 else 3;
        try self.submitGemm(self.mid_va, self.adapter_w_in_va, self.adp_hid_va, 0, n_merged, hl, vh, epi_act);
        try self.submitGemm(self.adp_hid_va, self.adapter_w_out_va, self.out_emb_va, 0, n_merged, hl, hl, 0);

        if (obs.after_merger) |cb| {
            try self.sync();
            try cb(obs.ctx, self.out_emb_va, n_merged);
        }
        return self.out_emb_va;
    }

    pub fn encodeImageAsync(self: *Mistral5Vision, src: Source, width: u32, height: u32, grid: ImageGrid) !u64 {
        switch (src) {
            .nv12_va => |nv| {
                try validateStageDims(width, height);
                if (grid.n_patches == 0 or grid.n_patches > self.max_patches) return error.TooManyVisionPatches;
                const ms = self.cfg.spatial_merge_size;
                if ((grid.grid_h % ms) != 0 or (grid.grid_w % ms) != 0) return error.InvalidVisionGrid;

                const raw_bytes = @as(usize, width) * height * 3;
                const tmp_bytes = @as(usize, height) * grid.dst_w * 3 * @sizeOf(f32);
                const raw_va = try self.ensureBuf(&self.raw_buf, raw_bytes);
                const tmp_va = try self.ensureBuf(&self.resize_tmp_buf, tmp_bytes);
                const key = Mistral5VitGraphKey{
                    .width = width,
                    .height = height,
                    .y_pitch = nv.y_pitch,
                    .uv_pitch = nv.uv_pitch,
                    .is_gray = @intFromBool(nv.is_gray),
                    .grid_h = grid.grid_h,
                    .grid_w = grid.grid_w,
                    .raw_va = raw_va,
                    .tmp_va = tmp_va,
                };
                var hit = false;
                const ent = try self.vit_graph_cache.acquire(self.allocator, self.device, self.dev_idx, key, &hit);
                if (hit) {
                    self.vit_graph_hits += 1;
                    ent.graph.applyVisionPatches(&.{.{ .y_va = nv.y, .uv_va = nv.uv }});
                    try self.device.replayGraph(self.q, &ent.graph, null);
                    return self.out_emb_va;
                }
                self.vit_graph_misses += 1;

                var capture_started = false;
                var capture_finished = false;
                errdefer {
                    self.active_capture = null;
                    if (capture_started) self.device.endGraphCapture(self.q) catch {};
                    if (!capture_finished) self.vit_graph_cache.invalidate(ent);
                }
                try self.device.beginGraphCapture(self.q, &ent.graph);
                capture_started = true;
                self.active_capture = &ent.graph;
                try self.stageImage(src, width, height, grid);
                _ = try self.encodePatchesAsync(null, grid.grid_h, grid.grid_w, .{});
                self.active_capture = null;
                try self.device.endGraphCapture(self.q);
                capture_started = false;
                capture_finished = true;
                ent.graph.applyVisionPatches(&.{.{ .y_va = nv.y, .uv_va = nv.uv }});
                try self.device.replayGraph(self.q, &ent.graph, null);
                return self.out_emb_va;
            },
            .rgb_u8 => {
                try self.stageImage(src, width, height, grid);
                return self.encodePatchesAsync(null, grid.grid_h, grid.grid_w, .{});
            },
        }
    }

    pub fn encodeImage(self: *Mistral5Vision, src: Source, width: u32, height: u32, grid: ImageGrid) !u64 {
        const va = try self.encodeImageAsync(src, width, height, grid);
        try self.sync();
        return va;
    }

    pub fn readOutEmbeddings(self: *const Mistral5Vision, n_merged: u32, dst_bytes: []u8) !void {
        const need = @as(usize, n_merged) * self.cfg.out_hidden_size * 2;
        if (dst_bytes.len < need) return error.BufferTooSmall;
        try self.device.copyD2H(dst_bytes[0..need], self.arena.buf, self.out_slice.offset);
    }
};
