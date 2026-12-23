//! Apple Silicon Hardware Media Engine wrapper (`ImageIO` + `VideoToolbox` + `IOSurface` +
//! `CVMetalTextureCache` zero-copy + Metal TMU preprocess) for `hix2-kir-metal`.
//! Compiles to no-op stubs on non-macOS or `-Dbuild-metal=false` builds.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const abi = @import("abi");
const hal = @import("hal.zig");
const metal_hal = @import("metal_hal.zig");

pub const has_metal_media = builtin.os.tag == .macos and build_options.build_metal;

pub const PixelFormat = enum(u32) {
    nv12_full_601 = abi.HIX2_METAL_PIXEL_NV12_FULL_601,
    nv12_video_709 = abi.HIX2_METAL_PIXEL_NV12_VIDEO_709,
    bgra8 = abi.HIX2_METAL_PIXEL_BGRA8,
    nv12_full_709 = abi.HIX2_METAL_PIXEL_NV12_FULL_709,
    nv12_video_601 = abi.HIX2_METAL_PIXEL_NV12_VIDEO_601,
};

pub const Codec = enum(u32) {
    h264 = 0,
    hevc = 1,
    av1 = 2,
    jpeg = 3,
};

pub const FilterMode = enum(u32) {
    bilinear = abi.HIX2_METAL_FILTER_BILINEAR,
    area_3x3 = abi.HIX2_METAL_FILTER_AREA_3X3,
};

pub const FLAG_HW_REQUIRED: u32 = 1 << 0;
pub const FLAG_ALLOW_VT_JPEG: u32 = 1 << 1;

const c = struct {
    pub const Hix2MetalMediaCtx = opaque {};
    pub const Hix2MetalSurface = opaque {};

    pub const Hix2MetalSurfaceInfo = extern struct {
        mtl_tex0: ?*const anyopaque,
        mtl_tex1: ?*const anyopaque,
        retain_ref0: ?*const anyopaque,
        retain_ref1: ?*const anyopaque,
        width: u32,
        height: u32,
        pixel_format: u32,
        num_textures: u32,
        pts_ns: i64,
        hw_decoded: u32,
        reserved: u32,
    };

    pub const Hix2MetalVideoPacket = extern struct {
        data: [*]const u8,
        size: usize,
        pts_ns: i64,
        is_keyframe: u8,
        keep_output: u8,
        reserved: [6]u8 = @splat(0),
    };

    extern "c" fn hix2_metal_media_create(mtl_device_ref: ?*anyopaque) ?*Hix2MetalMediaCtx;
    extern "c" fn hix2_metal_media_destroy(ctx: *Hix2MetalMediaCtx) void;
    extern "c" fn hix2_metal_media_flush_cache(ctx: *Hix2MetalMediaCtx) void;
    extern "c" fn hix2_metal_media_decode_image(
        ctx: *Hix2MetalMediaCtx,
        data: [*]const u8,
        len: usize,
        flags: u32,
        out_surface: *?*Hix2MetalSurface,
    ) i32;
    extern "c" fn hix2_metal_media_decode_video_packets(
        ctx: *Hix2MetalMediaCtx,
        codec: u32,
        width: u32,
        height: u32,
        extradata: ?[*]const u8,
        extradata_len: usize,
        extradata_is_annexb: u8,
        packets: [*]const Hix2MetalVideoPacket,
        num_packets: usize,
        flags: u32,
        sort_by_pts: u8,
        out_surfaces: [*]?*Hix2MetalSurface,
        out_hw_used: *u32,
    ) i32;
    extern "c" fn hix2_metal_media_transfer_surface(
        ctx: *Hix2MetalMediaCtx,
        src: *const Hix2MetalSurface,
        dst_w: u32,
        dst_h: u32,
        target_fmt: u32,
        out_surface: *?*Hix2MetalSurface,
    ) i32;
    extern "c" fn hix2_metal_media_encode_intra(
        ctx: *Hix2MetalMediaCtx,
        src: *const Hix2MetalSurface,
        codec: u32,
        dst: [*]u8,
        dst_cap: usize,
        out_len: *usize,
    ) i32;
    extern "c" fn hix2_metal_surface_info(surf: *const Hix2MetalSurface, out_info: *Hix2MetalSurfaceInfo) i32;
    extern "c" fn hix2_metal_surface_to_rgb(ctx: ?*Hix2MetalMediaCtx, surf: *const Hix2MetalSurface, dst_rgb: [*]u8, dst_cap: usize) i32;
    extern "c" fn hix2_metal_surface_from_rgb(ctx: *Hix2MetalMediaCtx, src_rgb: [*]const u8, width: u32, height: u32, out_surface: *?*Hix2MetalSurface) i32;
    extern "c" fn hix2_metal_surface_encode_image(ctx: *Hix2MetalMediaCtx, src: *const Hix2MetalSurface, uti_cstr: [*:0]const u8, quality: f32, out_bytes: *?[*]u8, out_len: *usize) i32;
    extern "c" fn hix2_metal_media_free_bytes(p: ?*anyopaque) void;
    extern "c" fn hix2_metal_surface_release(surf: *Hix2MetalSurface) void;
};

pub const SurfaceInfo = c.Hix2MetalSurfaceInfo;
pub const VideoPacket = c.Hix2MetalVideoPacket;

/// Runtime switch (`HIX2_METAL_MEDIA=1|0|auto`), default enabled on macOS Metal builds.
pub fn isEnabled() bool {
    if (comptime !has_metal_media) return false;
    const val = std.c.getenv("HIX2_METAL_MEDIA") orelse return true;
    const s = std.mem.sliceTo(val, 0);
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "off")) return false;
    return true;
}

/// Thread-safe singleton media context for decode fallback / container decode without a HAL handle.
var shared_ctx_atomic: std.atomic.Value(usize) = .init(0);

pub fn getSharedContext() !*MediaContext {
    if (comptime !has_metal_media) return error.Unsupported;
    const cur = shared_ctx_atomic.load(.acquire);
    if (cur != 0) return @ptrFromInt(cur);
    const ctx_ptr = try std.heap.c_allocator.create(MediaContext);
    ctx_ptr.* = MediaContext.init(null) catch |err| {
        std.heap.c_allocator.destroy(ctx_ptr);
        return err;
    };
    const addr = @intFromPtr(ctx_ptr);
    if (shared_ctx_atomic.cmpxchgStrong(0, addr, .acq_rel, .acquire)) |existing| {
        ctx_ptr.deinit();
        std.heap.c_allocator.destroy(ctx_ptr);
        return @ptrFromInt(existing);
    }
    return ctx_ptr;
}

pub const Surface = struct {
    ptr: *anyopaque,

    pub fn deinit(self: Surface) void {
        if (comptime !has_metal_media) return;
        const raw: *c.Hix2MetalSurface = @ptrCast(@alignCast(self.ptr));
        c.hix2_metal_surface_release(raw);
    }

    pub fn info(self: Surface) !SurfaceInfo {
        if (comptime !has_metal_media) return error.Unsupported;
        const raw: *const c.Hix2MetalSurface = @ptrCast(@alignCast(self.ptr));
        var out: SurfaceInfo = undefined;
        if (c.hix2_metal_surface_info(raw, &out) != 0) return error.MetalMediaError;
        return out;
    }

    pub fn toRgbAlloc(self: Surface, allocator: std.mem.Allocator, ctx_opt: ?*MediaContext) ![]u8 {
        if (comptime !has_metal_media) return error.Unsupported;
        const si = try self.info();
        const nbytes = @as(usize, si.width) * @as(usize, si.height) * 3;
        const buf = try allocator.alloc(u8, nbytes);
        errdefer allocator.free(buf);
        const raw: *const c.Hix2MetalSurface = @ptrCast(@alignCast(self.ptr));
        const raw_ctx: ?*c.Hix2MetalMediaCtx = if (ctx_opt) |mc| @ptrCast(@alignCast(mc.ptr)) else null;
        if (c.hix2_metal_surface_to_rgb(raw_ctx, raw, buf.ptr, buf.len) != 0) return error.MetalMediaError;
        return buf;
    }
};

pub fn releaseRawSurface(ptr: ?*anyopaque) void {
    if (ptr) |p| Surface.deinit(.{ .ptr = p });
}

pub fn rawSurfaceToRgbAlloc(allocator: std.mem.Allocator, ptr: *anyopaque) ![]u8 {
    const mc = getSharedContext() catch null;
    return (Surface{ .ptr = ptr }).toRgbAlloc(allocator, mc);
}

pub fn rawSurfaceInfo(ptr: *anyopaque) !SurfaceInfo {
    return (Surface{ .ptr = ptr }).info();
}

pub const MediaContext = struct {
    ptr: *anyopaque,

    pub fn init(metal_hal_opt: ?*const metal_hal.MetalHal) !MediaContext {
        if (comptime !has_metal_media) return error.Unsupported;
        const dev_ref: ?*anyopaque = if (metal_hal_opt) |mh| mh.metalDeviceRef() else null;
        const raw = c.hix2_metal_media_create(dev_ref) orelse return error.MetalMediaInitFailed;
        return .{ .ptr = raw };
    }

    pub fn deinit(self: *MediaContext) void {
        if (comptime !has_metal_media) return;
        const raw: *c.Hix2MetalMediaCtx = @ptrCast(@alignCast(self.ptr));
        c.hix2_metal_media_destroy(raw);
    }

    pub fn flushCache(self: *const MediaContext) void {
        if (comptime !has_metal_media) return;
        const raw: *c.Hix2MetalMediaCtx = @ptrCast(@alignCast(self.ptr));
        c.hix2_metal_media_flush_cache(raw);
    }

    pub fn decodeImage(self: *MediaContext, data: []const u8, allow_vt_jpeg: bool) !Surface {
        if (comptime !has_metal_media) return error.Unsupported;
        if (data.len == 0) return error.InvalidImage;
        const raw: *c.Hix2MetalMediaCtx = @ptrCast(@alignCast(self.ptr));
        var surf: ?*c.Hix2MetalSurface = null;
        const flags: u32 = if (allow_vt_jpeg) FLAG_ALLOW_VT_JPEG else 0;
        if (c.hix2_metal_media_decode_image(raw, data.ptr, data.len, flags, &surf) != 0 or surf == null) {
            return error.MetalMediaDecodeFailed;
        }
        return .{ .ptr = surf.? };
    }

    pub fn decodeVideoPackets(
        self: *MediaContext,
        allocator: std.mem.Allocator,
        codec: Codec,
        width: u32,
        height: u32,
        extradata: ?[]const u8,
        extradata_is_annexb: bool,
        packets: []const VideoPacket,
        sort_by_pts: bool,
        hw_required: bool,
    ) !struct { surfaces: []?Surface, hw_used: bool } {
        if (comptime !has_metal_media) return error.Unsupported;
        const raw: *c.Hix2MetalMediaCtx = @ptrCast(@alignCast(self.ptr));
        const raw_out = try allocator.alloc(?*c.Hix2MetalSurface, packets.len);
        defer allocator.free(raw_out);
        @memset(raw_out, null);

        var hw_used: u32 = 0;
        const rc = c.hix2_metal_media_decode_video_packets(
            raw,
            @intFromEnum(codec),
            width,
            height,
            if (extradata) |ed| ed.ptr else null,
            if (extradata) |ed| ed.len else 0,
            if (extradata_is_annexb) 1 else 0,
            packets.ptr,
            packets.len,
            if (hw_required) FLAG_HW_REQUIRED else 0,
            if (sort_by_pts) 1 else 0,
            raw_out.ptr,
            &hw_used,
        );
        errdefer for (raw_out) |ms| {
            if (ms) |s| c.hix2_metal_surface_release(s);
        };
        if (rc != 0) return error.MetalMediaDecodeFailed;

        const out = try allocator.alloc(?Surface, packets.len);
        for (raw_out, 0..) |ms, i| {
            out[i] = if (ms) |s| Surface{ .ptr = s } else null;
        }
        return .{ .surfaces = out, .hw_used = hw_used != 0 };
    }

    pub fn transferSurface(
        self: *MediaContext,
        src: Surface,
        dst_w: u32,
        dst_h: u32,
        target_fmt: PixelFormat,
    ) !Surface {
        if (comptime !has_metal_media) return error.Unsupported;
        const raw: *c.Hix2MetalMediaCtx = @ptrCast(@alignCast(self.ptr));
        const raw_src: *const c.Hix2MetalSurface = @ptrCast(@alignCast(src.ptr));
        var dst: ?*c.Hix2MetalSurface = null;
        if (c.hix2_metal_media_transfer_surface(raw, raw_src, dst_w, dst_h, @intFromEnum(target_fmt), &dst) != 0 or dst == null) {
            return error.MetalMediaError;
        }
        return .{ .ptr = dst.? };
    }

    pub fn encodeIntra(
        self: *MediaContext,
        allocator: std.mem.Allocator,
        src: Surface,
        codec: Codec,
        max_bytes: usize,
    ) ![]u8 {
        if (comptime !has_metal_media) return error.Unsupported;
        const raw: *c.Hix2MetalMediaCtx = @ptrCast(@alignCast(self.ptr));
        const raw_src: *const c.Hix2MetalSurface = @ptrCast(@alignCast(src.ptr));
        const tmp = try allocator.alloc(u8, max_bytes);
        defer allocator.free(tmp);
        var out_len: usize = 0;
        if (c.hix2_metal_media_encode_intra(raw, raw_src, @intFromEnum(codec), tmp.ptr, tmp.len, &out_len) != 0) {
            return error.MetalMediaEncodeFailed;
        }
        return allocator.dupe(u8, tmp[0..out_len]);
    }

    pub fn surfaceFromRgb(self: *MediaContext, rgb: []const u8, width: u32, height: u32) !Surface {
        if (comptime !has_metal_media) return error.Unsupported;
        const need = @as(usize, width) * @as(usize, height) * 3;
        if (rgb.len < need) return error.InvalidImage;
        const raw: *c.Hix2MetalMediaCtx = @ptrCast(@alignCast(self.ptr));
        var dst: ?*c.Hix2MetalSurface = null;
        if (c.hix2_metal_surface_from_rgb(raw, rgb.ptr, width, height, &dst) != 0 or dst == null) {
            return error.MetalMediaError;
        }
        return .{ .ptr = dst.? };
    }

    pub fn encodeImageAlloc(self: *MediaContext, allocator: std.mem.Allocator, src: Surface, uti_cstr: [:0]const u8, quality: f32) ![]u8 {
        if (comptime !has_metal_media) return error.Unsupported;
        const raw: *c.Hix2MetalMediaCtx = @ptrCast(@alignCast(self.ptr));
        const raw_src: *const c.Hix2MetalSurface = @ptrCast(@alignCast(src.ptr));
        var ptr_opt: ?[*]u8 = null;
        var out_len: usize = 0;
        if (c.hix2_metal_surface_encode_image(raw, raw_src, uti_cstr.ptr, quality, &ptr_opt, &out_len) != 0 or ptr_opt == null) {
            return error.MetalMediaEncodeFailed;
        }
        defer c.hix2_metal_media_free_bytes(ptr_opt.?);
        return allocator.dupe(u8, ptr_opt.?[0..out_len]);
    }
};

pub const VisionMediaKernels = struct {
    to_lfm3_patches: hal.KernelDesc,
    to_rgb_u8: hal.KernelDesc,

    pub fn load(hal_dev: hal.DeviceHAL, library_bytes: []const u8) !VisionMediaKernels {
        const mod = try hal_dev.loadHsaco(0, library_bytes);
        return .{
            .to_lfm3_patches = try hal_dev.getKernel(mod, "hix2_metal_media_to_lfm3_patches"),
            .to_rgb_u8 = try hal_dev.getKernel(mod, "hix2_metal_media_to_rgb_u8"),
        };
    }

    pub fn loadFromDir(allocator: std.mem.Allocator, io: std.Io, hal_dev: hal.DeviceHAL, hsaco_dir: []const u8) !VisionMediaKernels {
        if (comptime !has_metal_media) return error.Unsupported;
        const mod = try hal_dev.loadHsacoFile(allocator, io, 0, hsaco_dir, "vision_media.hsaco");
        return .{
            .to_lfm3_patches = try hal_dev.getKernel(mod, "hix2_metal_media_to_lfm3_patches"),
            .to_rgb_u8 = try hal_dev.getKernel(mod, "hix2_metal_media_to_rgb_u8"),
        };
    }
};

/// Submit zero-copy TMU patchify + normalization from an IOSurface-backed `Surface`
/// directly into `dst_va` on `MetalHal` queue `q`.
pub fn dispatchLfm3Patchify(
    mh: *metal_hal.MetalHal,
    q: hal.QueueHandle,
    k: VisionMediaKernels,
    surf: Surface,
    dst_va: u64,
    dst_w: u32,
    dst_h: u32,
    t_mode: u32,
    filter_mode: FilterMode,
    mean: [3]f32,
    inv_std: [3]f32,
    signal: ?*hal.Signal,
) !void {
    if (comptime !has_metal_media) return error.Unsupported;
    const si = try surf.info();
    if (dst_w == 0 or dst_h == 0 or (dst_w % 32) != 0 or (dst_h % 32) != 0) return error.InvalidShape;

    const args = abi.Hix2MetalVisionPrepArgs{
        .dst_va = dst_va,
        .src_w = si.width,
        .src_h = si.height,
        .dst_w = dst_w,
        .dst_h = dst_h,
        .pixel_format = si.pixel_format,
        .t_mode = t_mode,
        .filter_mode = @intFromEnum(filter_mode),
        .pad0 = 0,
        .mean = mean,
        .inv_std = inv_std,
    };

    const tex_refs = [_]?*const anyopaque{ si.mtl_tex0, si.mtl_tex1 };
    const ret_refs = [_]?*const anyopaque{ si.retain_ref0, si.retain_ref1 };
    const n_tex: usize = if (si.num_textures >= 2 and si.mtl_tex1 != null) 2 else 1;
    const n_ret: usize = if (si.retain_ref1 != null) 2 else 1;

    try mh.submitKernelWithTextures(
        q,
        k.to_lfm3_patches,
        .{ dst_w / 16, dst_h / 16, 1 },
        .{ 16, 16, 1 },
        0,
        std.mem.asBytes(&args),
        tex_refs[0..n_tex],
        ret_refs[0..n_ret],
        signal,
    );
}

pub fn dispatchToRgbU8(
    mh: *metal_hal.MetalHal,
    q: hal.QueueHandle,
    k: VisionMediaKernels,
    surf: Surface,
    dst_va: u64,
    dst_w: u32,
    dst_h: u32,
    filter_mode: FilterMode,
    signal: ?*hal.Signal,
) !void {
    if (comptime !has_metal_media) return error.Unsupported;
    const si = try surf.info();
    const args = abi.Hix2MetalVisionPrepArgs{
        .dst_va = dst_va,
        .src_w = si.width,
        .src_h = si.height,
        .dst_w = dst_w,
        .dst_h = dst_h,
        .pixel_format = si.pixel_format,
        .t_mode = 0,
        .filter_mode = @intFromEnum(filter_mode),
        .pad0 = 0,
        .mean = .{ 0, 0, 0 },
        .inv_std = .{ 1, 1, 1 },
    };
    const tex_refs = [_]?*const anyopaque{ si.mtl_tex0, si.mtl_tex1 };
    const ret_refs = [_]?*const anyopaque{ si.retain_ref0, si.retain_ref1 };
    const n_tex: usize = if (si.num_textures >= 2 and si.mtl_tex1 != null) 2 else 1;
    const n_ret: usize = if (si.retain_ref1 != null) 2 else 1;

    try mh.submitKernelWithTextures(
        q,
        k.to_rgb_u8,
        .{ (dst_w + 15) / 16, (dst_h + 15) / 16, 1 },
        .{ 16, 16, 1 },
        0,
        std.mem.asBytes(&args),
        tex_refs[0..n_tex],
        ret_refs[0..n_ret],
        signal,
    );
}

test "metal_media BGRA surface roundtrip, TMU patchify, VTPixelTransfer and VT intra encode/decode" {
    if (comptime !has_metal_media) return error.SkipZigTest;
    const alloc = std.testing.allocator;

    const mh = try metal_hal.MetalHal.create(alloc);
    const dev = mh.halHandle();
    defer dev.deinit();
    _ = try dev.initDevices(&.{0});
    const q = try dev.createQueue(0, .high);
    defer dev.destroyQueue(q);
    var sig = try dev.allocSignal(0);
    defer dev.freeSignal(0, sig);

    var mctx = try MediaContext.init(mh);
    defer mctx.deinit();
    var threaded = std.Io.Threaded.init(alloc, .{ .environ = std.process.Environ.empty });
    defer threaded.deinit();
    const kernels = VisionMediaKernels.loadFromDir(alloc, threaded.io(), dev, "zig-out/metallib") catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };

    // 1. Solid color + gradient RGB -> IOSurface BGRA -> TMU patchify & RGB readback
    const w: u32 = 64;
    const h: u32 = 64;
    const rgb = try alloc.alloc(u8, w * h * 3);
    defer alloc.free(rgb);
    for (0..h) |y| {
        for (0..w) |x| {
            const p = (y * w + x) * 3;
            rgb[p + 0] = @intCast((x * 4) & 0xff);
            rgb[p + 1] = @intCast((y * 4) & 0xff);
            rgb[p + 2] = 180;
        }
    }

    const surf = try mctx.surfaceFromRgb(rgb, w, h);
    defer surf.deinit();

    const si = try surf.info();
    try std.testing.expectEqual(w, si.width);
    try std.testing.expectEqual(h, si.height);

    const out_rgb_buf = try dev.allocMem(0, w * h * 3, .device_cached);
    defer dev.freeMem(out_rgb_buf);
    try dispatchToRgbU8(mh, q, kernels, surf, out_rgb_buf.va, w, h, .bilinear, &sig);
    try dev.waitSignal(q, &sig, hal.DEFAULT_WAIT_TIMEOUT_NS);

    const got_rgb = try alloc.alloc(u8, w * h * 3);
    defer alloc.free(got_rgb);
    try dev.copyD2H(got_rgb, out_rgb_buf, 0);
    var max_err: u8 = 0;
    for (rgb, got_rgb) |a, b| {
        const d: u8 = if (a > b) a - b else b - a;
        if (d > max_err) max_err = d;
    }
    try std.testing.expect(max_err <= 2);

    // 2. Patchify 64x64 -> 64x64 (4 merge-block patches = 16 patches total) and check RGB->norm value
    const n_patches: usize = (w / 16) * (h / 16);
    const patch_buf = try dev.allocMem(0, n_patches * 1536 * @sizeOf(u16), .device_cached);
    defer dev.freeMem(patch_buf);
    try dispatchLfm3Patchify(
        mh,
        q,
        kernels,
        surf,
        patch_buf.va,
        w,
        h,
        0,
        .bilinear,
        .{ 0.5, 0.5, 0.5 },
        .{ 2.0, 2.0, 2.0 },
        &sig,
    );
    try dev.waitSignal(q, &sig, hal.DEFAULT_WAIT_TIMEOUT_NS);

    const patch_u16 = try alloc.alloc(u16, n_patches * 1536);
    defer alloc.free(patch_u16);
    try dev.copyD2H(std.mem.sliceAsBytes(patch_u16), patch_buf, 0);
    // Patch 0 pixel (0,0): R=0 => -1.0, G=0 => -1.0, B=180 => 180/127.5 - 1 ≈ +0.4118
    const b0: f16 = @bitCast(patch_u16[1024]);
    try std.testing.expectApproxEqAbs(@as(f32, 180.0 / 127.5 - 1.0), @as(f32, b0), 0.02);

    // 3. Hardware VTPixelTransferSession convert BGRA -> NV12 + resize 64x64 -> 32x32
    const nv12_surf = try mctx.transferSurface(surf, 32, 32, .nv12_full_601);
    defer nv12_surf.deinit();
    const nv_info = try nv12_surf.info();
    try std.testing.expectEqual(@as(u32, 2), nv_info.num_textures);

    // 4. Hardware VTCompressionSession encode -> VideoToolbox H264 Annex-B decode -> TMU readback
    const h264_annexb = try mctx.encodeIntra(alloc, nv12_surf, .h264, 128 * 1024);
    defer alloc.free(h264_annexb);
    try std.testing.expect(h264_annexb.len > 16);

    const pkt = VideoPacket{
        .data = h264_annexb.ptr,
        .size = h264_annexb.len,
        .pts_ns = 0,
        .is_keyframe = 1,
        .keep_output = 1,
    };
    const dec_res = try mctx.decodeVideoPackets(alloc, .h264, 32, 32, null, true, &.{pkt}, false, false);
    defer alloc.free(dec_res.surfaces);
    try std.testing.expect(dec_res.surfaces[0] != null);
    defer dec_res.surfaces[0].?.deinit();
    const dec_rgb = try dec_res.surfaces[0].?.toRgbAlloc(alloc, &mctx);
    defer alloc.free(dec_rgb);
    try std.testing.expectEqual(@as(usize, 32 * 32 * 3), dec_rgb.len);

    // 5. Hardware JPEG + HEIC encode -> decodeImage (VT JPEG + ImageIO HEIC) roundtrip
    const jpeg_bytes = try mctx.encodeImageAlloc(alloc, surf, "public.jpeg", 0.90);
    defer alloc.free(jpeg_bytes);
    const jpeg_surf = try mctx.decodeImage(jpeg_bytes, true);
    defer jpeg_surf.deinit();
    try std.testing.expectEqual(w, (try jpeg_surf.info()).width);

    const heic_bytes = try mctx.encodeImageAlloc(alloc, surf, "public.heic", 0.90);
    defer alloc.free(heic_bytes);
    const heic_surf = try mctx.decodeImage(heic_bytes, false);
    defer heic_surf.deinit();
    try std.testing.expectEqual(w, (try heic_surf.info()).width);

    // 6. Transparent RGBA PNG decoded via ImageIO composites onto 8x8 204/153 checkerboard and reports hw_decoded=0
    const png_bytes = try buildTestRgbaPng16x16(alloc);
    defer alloc.free(png_bytes);
    const png_surf = try mctx.decodeImage(png_bytes, false);
    defer png_surf.deinit();
    try std.testing.expectEqual(@as(u32, 0), (try png_surf.info()).hw_decoded);
    const png_rgb = try png_surf.toRgbAlloc(alloc, &mctx);
    defer alloc.free(png_rgb);
    // Pixel (0,0) transparent -> 204; pixel (8,0) transparent -> 153; pixel (0,8) opaque (10,20,30) -> (10,20,30)
    try std.testing.expect(@abs(@as(i32, png_rgb[0]) - 204) <= 1);
    try std.testing.expect(@abs(@as(i32, png_rgb[8 * 3]) - 153) <= 1);
    try std.testing.expect(@abs(@as(i32, png_rgb[(8 * 16) * 3 + 0]) - 10) <= 1);
    try std.testing.expect(@abs(@as(i32, png_rgb[(8 * 16) * 3 + 1]) - 20) <= 1);
    try std.testing.expect(@abs(@as(i32, png_rgb[(8 * 16) * 3 + 2]) - 30) <= 1);

    // 7. sort_by_pts=true with keep_output=[0, 1] preserves NULL in slot 0 and places surface in slot 1
    const sort_pkts = [_]VideoPacket{
        .{ .data = h264_annexb.ptr, .size = h264_annexb.len, .pts_ns = 0, .is_keyframe = 1, .keep_output = 0 },
        .{ .data = h264_annexb.ptr, .size = h264_annexb.len, .pts_ns = 33_333_333, .is_keyframe = 1, .keep_output = 1 },
    };
    const sort_res = try mctx.decodeVideoPackets(alloc, .h264, 32, 32, null, true, &sort_pkts, true, false);
    defer alloc.free(sort_res.surfaces);
    try std.testing.expect(sort_res.surfaces[0] == null);
    try std.testing.expect(sort_res.surfaces[1] != null);
    sort_res.surfaces[1].?.deinit();

    // 8. Strong downscale antialiasing (>32x ratio: 2048x16 1px vertical stripes -> 32x16 via area_3x3 => ~128 gray)
    const cw: u32 = 2048;
    const ch: u32 = 16;
    const chk_rgb = try alloc.alloc(u8, cw * ch * 3);
    defer alloc.free(chk_rgb);
    for (0..ch) |y| {
        for (0..cw) |x| {
            const v: u8 = if (((x + y) & 1) == 0) 255 else 0;
            const p = (y * cw + x) * 3;
            chk_rgb[p + 0] = v;
            chk_rgb[p + 1] = v;
            chk_rgb[p + 2] = v;
        }
    }
    const chk_surf = try mctx.surfaceFromRgb(chk_rgb, cw, ch);
    defer chk_surf.deinit();
    const ds_buf = try dev.allocMem(0, 32 * 16 * 3, .device_cached);
    defer dev.freeMem(ds_buf);
    try dispatchToRgbU8(mh, q, kernels, chk_surf, ds_buf.va, 32, 16, .area_3x3, &sig);
    try dev.waitSignal(q, &sig, hal.DEFAULT_WAIT_TIMEOUT_NS);
    var ds_got: [32 * 16 * 3]u8 = undefined;
    try dev.copyD2H(&ds_got, ds_buf, 0);
    for (ds_got) |b| {
        try std.testing.expect(@abs(@as(i32, b) - 128) <= 6);
    }
}

fn appendPngChunk(buf: *std.ArrayList(u8), alloc: std.mem.Allocator, tag: *const [4]u8, payload: []const u8) !void {
    var len_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_be, @intCast(payload.len), .big);
    try buf.appendSlice(alloc, &len_be);
    try buf.appendSlice(alloc, tag);
    try buf.appendSlice(alloc, payload);
    var crc = std.hash.Crc32.init();
    crc.update(tag);
    crc.update(payload);
    var crc_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &crc_be, crc.final(), .big);
    try buf.appendSlice(alloc, &crc_be);
}

fn buildTestRgbaPng16x16(alloc: std.mem.Allocator) ![]u8 {
    // 16x16 RGBA scanlines: 16 rows * (1 filter byte + 16*4 RGBA bytes) = 1040 bytes raw
    var raw: [16 * 65]u8 = undefined;
    for (0..16) |y| {
        const ro = y * 65;
        raw[ro] = 0; // filter None
        for (0..16) |x| {
            const p = ro + 1 + x * 4;
            if (y < 8) {
                raw[p + 0] = 255;
                raw[p + 1] = 0;
                raw[p + 2] = 0;
                raw[p + 3] = 0; // fully transparent
            } else {
                raw[p + 0] = 10;
                raw[p + 1] = 20;
                raw[p + 2] = 30;
                raw[p + 3] = 255; // fully opaque
            }
        }
    }
    var zlib_buf: [2 + 5 + raw.len + 4]u8 = undefined;
    zlib_buf[0] = 0x78;
    zlib_buf[1] = 0x01;
    zlib_buf[2] = 0x01; // BFINAL=1, BTYPE=00 (stored)
    std.mem.writeInt(u16, zlib_buf[3..5], raw.len, .little);
    std.mem.writeInt(u16, zlib_buf[5..7], ~@as(u16, raw.len), .little);
    @memcpy(zlib_buf[7..][0..raw.len], &raw);
    const adler = std.hash.Adler32.hash(&raw);
    std.mem.writeInt(u32, zlib_buf[7 + raw.len ..][0..4], adler, .big);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc, "\x89PNG\r\n\x1a\n");
    var ihdr: [13]u8 = @splat(0);
    std.mem.writeInt(u32, ihdr[0..4], 16, .big);
    std.mem.writeInt(u32, ihdr[4..8], 16, .big);
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA
    try appendPngChunk(&out, alloc, "IHDR", &ihdr);
    try appendPngChunk(&out, alloc, "IDAT", &zlib_buf);
    try appendPngChunk(&out, alloc, "IEND", &.{});
    return out.toOwnedSlice(alloc);
}
