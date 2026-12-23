//! Per-layer parity of the hix2 LFM3 vision tower + projector against `tools/lfm3/golden_vision.py` (fp32 HF, CPU).
//! Run: `hix2 --gpu N --pack-file P --vision-golden-dir D --test-lfm3`.
const std = @import("std");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const metal_hal = @import("../../hal/metal_hal.zig");
const metal_media = @import("../../hal/metal_media.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const golden = @import("golden_test.zig");
const vision = @import("vision.zig");
const prep = @import("image_prep.zig");
const mm = @import("../../server/multimodal_decode.zig");
const vc = @import("../../server/video_container.zig");

const Ctx = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    base: hal.GpuBuf,
    dir: []const u8,
    io: std.Io,
    out: *std.Io.Writer,
    worst: f64 = 0,
};

fn compare(c: *Ctx, name: []const u8, va: u64, ref: []const f32) !f64 {
    const got = try c.allocator.alloc(u16, ref.len);
    defer c.allocator.free(got);
    const ref64 = try c.allocator.alloc(f64, ref.len);
    defer c.allocator.free(ref64);
    try c.device.copyD2H(std.mem.sliceAsBytes(got), c.base, @intCast(va - c.base.va));
    for (ref, ref64) |r, *o| o.* = r;
    const s = util.common.compareF16VsF64(got, ref64);
    try c.out.print("  {s}: rel_l2={e:.3} max_abs={e:.3}\n", .{ name, s.rel_l2, s.max_abs });
    return s.rel_l2;
}

fn onLayer(ctx: *anyopaque, layer: u32, h_va: u64, n: u32) anyerror!void {
    const c: *Ctx = @ptrCast(@alignCast(ctx));
    var pb: [512]u8 = undefined;
    const path = if (layer == 0)
        try std.fmt.bufPrint(&pb, "{s}/v_embed.npy", .{c.dir})
    else
        try std.fmt.bufPrint(&pb, "{s}/v_layer{d:0>2}.npy", .{ c.dir, layer - 1 });
    const ref = try golden.readNpy(f32, c.allocator, c.io, path);
    defer c.allocator.free(ref);
    if (ref.len != @as(usize, n) * vision.hidden) return error.BadGoldenShape;
    var nb: [32]u8 = undefined;
    const r = try compare(c, try std.fmt.bufPrint(&nb, "layer {d:0>2}", .{layer}), h_va, ref);
    c.worst = @max(c.worst, r);
}

pub fn runVisionGolden(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    dir: []const u8,
    out: *std.Io.Writer,
) !void {
    var pb: [512]u8 = undefined;
    const pix = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/pixel_values.npy", .{dir}));
    defer allocator.free(pix);
    const grid = try golden.readNpy(i64, allocator, io, try std.fmt.bufPrint(&pb, "{s}/grid_thw.npy", .{dir}));
    defer allocator.free(grid);
    const gh: u32 = @intCast(grid[1]);
    const gw: u32 = @intCast(grid[2]);
    const N = gh * gw;
    if (pix.len != @as(usize, N) * vision.patch_dim) return error.BadGoldenShape;
    const px16 = try allocator.alloc(u16, pix.len);
    defer allocator.free(px16);
    for (pix, px16) |f, *o| o.* = @bitCast(@as(f16, @floatCast(f)));

    // CPU preprocessing parity (resize within 1 level, patch layout) against the HF processor output.
    {
        const ppm = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&pb, "{s}/image.ppm", .{dir}), allocator, .limited(1 << 28));
        defer allocator.free(ppm);
        var img = try mm.decodeImageBytes(allocator, ppm);
        defer img.deinit();
        const want = try golden.readNpy(u8, allocator, io, try std.fmt.bufPrint(&pb, "{s}/resized_rgb_u8.npy", .{dir}));
        defer allocator.free(want);
        const sz = try prep.smartResize(img.height, img.width);
        const rs = try prep.resizeBicubic(allocator, img.rgb, img.width, img.height, sz.w, sz.h);
        defer allocator.free(rs);
        if (rs.len != want.len) return error.BadGoldenShape;
        var maxd: u32 = 0;
        var sumd: u64 = 0;
        for (rs, want) |a, b| {
            const d: u32 = if (a > b) a - b else b - a;
            maxd = @max(maxd, d);
            sumd += d;
        }
        const pat = try prep.patchify(allocator, want, sz.w, sz.h);
        defer allocator.free(pat.pixels);
        var bad: usize = 0;
        for (pat.pixels, px16) |a, b| bad += @intFromBool(a != b);
        try out.print("[lfm3-prep] resize {d}x{d} -> {d}x{d}: max diff {d}, mean {d:.4}; patchify of golden resize: {d} of {d} values differ\n", .{ img.width, img.height, sz.w, sz.h, maxd, @as(f64, @floatFromInt(sumd)) / @as(f64, @floatFromInt(rs.len)), bad, px16.len });
        if (maxd > 2 or bad != 0) return error.PrepParityFailed;
    }

    var arena = try arena_mod.VramArena.init(device, 0, vision.Vision.weights_bytes + vision.Vision.bytes(N) + 64 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer pack.deinit();
    var v = try vision.Vision.init(allocator, io, device, q, sig, hsaco_dir, &arena, &pack, N);
    defer v.deinit();
    try out.print("[lfm3-vision] grid {d}x{d} ({d} patches), arena {d:.2} GiB\n", .{ gh, gw, N, @as(f64, @floatFromInt(arena.usedBytes())) / (1024.0 * 1024.0 * 1024.0) });
    var ctx = Ctx{ .allocator = allocator, .device = device, .base = arena.buf, .dir = dir, .io = io, .out = out };
    const out_va = try v.encode(px16, gh, gw, 1, .{ .ctx = &ctx, .on_layer = onLayer });
    const ref = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/v_proj.npy", .{dir}));
    defer allocator.free(ref);
    const r = try compare(&ctx, "projector", out_va, ref);
    // bf16 reference floor is ~4e-2 at the last layer / projector; fp16 should be well inside it.
    // GPU preprocessing (resize + patchify kernels) from the raw RGB image must land inside the same floor.
    {
        const ppm = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&pb, "{s}/image.ppm", .{dir}), allocator, .limited(1 << 28));
        defer allocator.free(ppm);
        var img = try mm.decodeImageBytes(allocator, ppm);
        defer img.deinit();
        const sz = try prep.smartResize(img.height, img.width);
        const gva = try v.encodeImage(.{ .rgb = img.rgb }, img.width, img.height, sz);
        const got = try allocator.alloc(u16, px16.len);
        defer allocator.free(got);
        try device.copyD2H(std.mem.sliceAsBytes(got), arena.buf, @intCast(v.px - arena.buf.va));
        var nbad: usize = 0;
        var maxd: f32 = 0;
        for (got, px16) |a, b| {
            const d = @abs(@as(f32, @floatCast(@as(f16, @bitCast(a)))) - @as(f32, @floatCast(@as(f16, @bitCast(b)))));
            if (d > 0) nbad += 1;
            maxd = @max(maxd, d);
        }
        try out.print("  GPU patches vs golden pixel_values: {d} of {d} differ, max |diff| {d:.4} (1 u8 level = 0.0078)\n", .{ nbad, px16.len, maxd });
        const rg = try compare(&ctx, "projector (GPU preprocess)", gva, ref);
        if (rg >= 0.04) return error.VisionParityFailed;
    }
    if (ctx.worst < 0.04 and r < 0.04) {
        try out.print("[PASS] lfm3_vision: worst layer rel_l2={e:.3}, projector rel_l2={e:.3}\n", .{ ctx.worst, r });
    } else {
        try out.print("[FAIL] lfm3_vision: worst layer rel_l2={e:.3}, projector rel_l2={e:.3}\n", .{ ctx.worst, r });
        return error.VisionParityFailed;
    }
}

/// Video parity against `hf_video.py` output (HF fp32 processor + `get_video_features`): the tower on HF's own patches
/// (temporal slot layout) and the GPU pair path (two source frames per group) must both land inside the bf16 floor.
pub fn runVideoGolden(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    dir: []const u8,
    out: *std.Io.Writer,
) !void {
    var pb: [512]u8 = undefined;
    const pix = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/pixel_values_videos.npy", .{dir}));
    defer allocator.free(pix);
    const grid = try golden.readNpy(i64, allocator, io, try std.fmt.bufPrint(&pb, "{s}/video_grid_thw.npy", .{dir}));
    defer allocator.free(grid);
    const ref = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/video_embed.npy", .{dir}));
    defer allocator.free(ref);
    const src = try golden.readNpy(u8, allocator, io, try std.fmt.bufPrint(&pb, "{s}/src_frames_u8.npy", .{dir}));
    defer allocator.free(src);
    const hw = try golden.readNpy(i64, allocator, io, try std.fmt.bufPrint(&pb, "{s}/src_hw.npy", .{dir}));
    defer allocator.free(hw);
    const sh: u32 = @intCast(hw[0]);
    const sw: u32 = @intCast(hw[1]);
    const gt: u32 = @intCast(grid[0]);
    const gh: u32 = @intCast(grid[1]);
    const gw: u32 = @intCast(grid[2]);
    const N = gh * gw;
    const M = N / 4;
    if (pix.len != @as(usize, gt) * N * vision.patch_dim or ref.len != @as(usize, gt) * M * vision.out_dim) return error.BadGoldenShape;
    const frame_bytes = src.len / (2 * gt);
    if (frame_bytes != @as(usize, sh) * sw * 3) return error.BadGoldenShape;
    const px16 = try allocator.alloc(u16, pix.len);
    defer allocator.free(px16);
    for (pix, px16) |f, *o| o.* = @bitCast(@as(f16, @floatCast(f)));

    var arena = try arena_mod.VramArena.init(device, 0, vision.Vision.weights_bytes + vision.Vision.bytes(N) + 64 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer pack.deinit();
    var v = try vision.Vision.init(allocator, io, device, q, sig, hsaco_dir, &arena, &pack, N);
    defer v.deinit();
    var ctx = Ctx{ .allocator = allocator, .device = device, .base = arena.buf, .dir = dir, .io = io, .out = out };
    var worst_a: f64 = 0;
    var worst_b: f64 = 0;
    for (0..gt) |g| {
        const rows = ref[g * M * vision.out_dim .. (g + 1) * M * vision.out_dim];
        var nb: [48]u8 = undefined;
        const va = try v.encode(px16[g * N * vision.patch_dim .. (g + 1) * N * vision.patch_dim], gh, gw, 1, null);
        worst_a = @max(worst_a, try compare(&ctx, try std.fmt.bufPrint(&nb, "group {d} tower (HF patches)", .{g}), va, rows));

        // pair path: sampled source frames 2g and 2g+1 through the GPU resize into temporal slots 0 and 1
        const fa = src[(2 * g) * frame_bytes .. (2 * g + 1) * frame_bytes];
        const fb = src[(2 * g + 1) * frame_bytes .. (2 * g + 2) * frame_bytes];
        const B = struct {
            frame: vision.Vision.Frame,
            fn next(p: *anyopaque) anyerror!vision.Vision.Frame {
                const s: *@This() = @ptrCast(@alignCast(p));
                return s.frame;
            }
        };
        var bctx = B{ .frame = .{ .src = .{ .rgb = fb }, .width = sw, .height = sh } };
        const sz = try prep.smartResize(sh, sw);
        if (sz.h / 16 != gh or sz.w / 16 != gw) return error.BadGoldenShape;
        const pv = try v.encodePair(.{ .src = .{ .rgb = fa }, .width = sw, .height = sh }, sz, &bctx, B.next);
        {
            const got = try allocator.alloc(u16, N * vision.patch_dim);
            defer allocator.free(got);
            try device.copyD2H(std.mem.sliceAsBytes(got), arena.buf, @intCast(v.px - arena.buf.va));
            const want = px16[g * N * vision.patch_dim .. (g + 1) * N * vision.patch_dim];
            var slot_bad = [_]usize{ 0, 0 };
            var maxd: f32 = 0;
            for (got, want, 0..) |a, b, i| {
                const d = @abs(@as(f32, @floatCast(@as(f16, @bitCast(a)))) - @as(f32, @floatCast(@as(f16, @bitCast(b)))));
                if (d > 0.02) slot_bad[(i / 256) & 1] += 1;
                maxd = @max(maxd, d);
            }
            try out.print("  group {d} patches vs HF: slot0 {d}, slot1 {d} values differ >0.02 (of {d}), max {d:.3}\n", .{ g, slot_bad[0], slot_bad[1], got.len / 2, maxd });
        }
        worst_b = @max(worst_b, try compare(&ctx, try std.fmt.bufPrint(&nb, "group {d} pair (GPU preprocess)", .{g}), pv, rows));
    }
    if (worst_a < 0.04 and worst_b < 0.04) {
        try out.print("[PASS] lfm3_video: tower rel_l2={e:.3}, GPU pair path rel_l2={e:.3}\n", .{ worst_a, worst_b });
    } else {
        try out.print("[FAIL] lfm3_video: tower rel_l2={e:.3}, GPU pair path rel_l2={e:.3}\n", .{ worst_a, worst_b });
        return error.VideoParityFailed;
    }
}

fn cosineF16VsF64(got: []const u16, ref: []const f64) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (got, ref) |g_u16, r| {
        const g: f64 = @floatCast(@as(f16, @bitCast(g_u16)));
        dot += g * r;
        na += g * g;
        nb += r * r;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return if (denom > 0) dot / denom else 0;
}

pub fn runBenchMetalMedia(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    iters: u32,
    out: *std.Io.Writer,
) !void {
    if (comptime !metal_media.has_metal_media) return error.Unsupported;
    if (device.gfxTarget(0) != hal.METAL_GFX_TARGET) return error.Unsupported;
    const mh: *metal_hal.MetalHal = @ptrCast(@alignCast(device.ctx));
    var mctx = try metal_media.MediaContext.init(mh);
    defer mctx.deinit();
    const mk = try metal_media.VisionMediaKernels.loadFromDir(allocator, io, device, hsaco_dir);

    const n_iters = @max(@as(u32, 3), @min(iters, 30));
    const max_patches: usize = 8192;
    const px_buf = try device.allocMem(0, max_patches * prep.patch_dim * @sizeOf(u16), mem_kind);
    defer device.freeMem(px_buf);

    try out.print("\n=== Apple Silicon Hardware Media Engine Benchmark (n_iters={d}) ===\n", .{n_iters});
    const sizes = [_][2]u32{
        .{ 640, 640 },
        .{ 1920, 1080 },
        .{ 3840, 2160 },
    };

    for (sizes) |sz| {
        const w = sz[0];
        const h = sz[1];
        const grid = try prep.smartResize(h, w);
        const n_patch: usize = @as(usize, grid.h / prep.patch) * (grid.w / prep.patch);
        if (n_patch > max_patches) return error.TooManyPatches;
        const elem_cnt = n_patch * prep.patch_dim;

        // Smooth natural-like gradient + checker/bars pattern.
        const rgb = try allocator.alloc(u8, @as(usize, w) * h * 3);
        defer allocator.free(rgb);
        for (0..h) |y| {
            for (0..w) |x| {
                const p = (y * w + x) * 3;
                const fx = @as(f32, @floatFromInt(x)) / @as(f32, @floatFromInt(w));
                const fy = @as(f32, @floatFromInt(y)) / @as(f32, @floatFromInt(h));
                const stripe: u8 = if (((x / 32) ^ (y / 32)) & 1 == 0) 30 else 0;
                rgb[p + 0] = @intFromFloat(@min(255.0, fx * 210.0 + @as(f32, @floatFromInt(stripe))));
                rgb[p + 1] = @intFromFloat(@min(255.0, fy * 210.0 + @as(f32, @floatFromInt(stripe))));
                rgb[p + 2] = @intFromFloat(@min(255.0, (1.0 - 0.5 * (fx + fy)) * 220.0));
            }
        }

        const src_surf = try mctx.surfaceFromRgb(rgb, w, h);
        defer src_surf.deinit();
        const jpeg_bytes = try mctx.encodeImageAlloc(allocator, src_surf, "public.jpeg", 0.90);
        defer allocator.free(jpeg_bytes);
        const heic_bytes = try mctx.encodeImageAlloc(allocator, src_surf, "public.heic", 0.90);
        defer allocator.free(heic_bytes);
        const h264_bytes = try mctx.encodeIntra(allocator, src_surf, .h264, 4 * 1024 * 1024);
        defer allocator.free(h264_bytes);
        const hevc_bytes = try mctx.encodeIntra(allocator, src_surf, .hevc, 4 * 1024 * 1024);
        defer allocator.free(hevc_bytes);

        // Reference CPU pipeline timing + f64 patch baseline.
        const ref64 = try allocator.alloc(f64, elem_cnt);
        defer allocator.free(ref64);
        const got_u16 = try allocator.alloc(u16, elem_cnt);
        defer allocator.free(got_u16);

        var cpu_min_ns: u64 = std.math.maxInt(u64);
        var cpu_sum_ns: u64 = 0;
        const cpu_iters = @min(n_iters, 5);
        for (0..cpu_iters) |it| {
            var dec = try mm.decodeBaselineJpegRgb(allocator, jpeg_bytes);
            defer dec.deinit();
            const t0 = std.Io.Clock.awake.now(io);
            var dec2 = try mm.decodeBaselineJpegRgb(allocator, jpeg_bytes);
            defer dec2.deinit();
            const patches = try prep.prepare(allocator, dec2.rgb, dec2.width, dec2.height);
            defer allocator.free(patches.pixels);
            try device.copyH2D(px_buf, 0, std.mem.sliceAsBytes(patches.pixels));
            const dt: u64 = @intCast(@max(@as(i128, 1), t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds));
            if (dt < cpu_min_ns) cpu_min_ns = dt;
            cpu_sum_ns += dt;
            if (it == 0) {
                for (patches.pixels, 0..) |u, idx| {
                    ref64[idx] = @floatCast(@as(f16, @bitCast(u)));
                }
            }
        }
        const cpu_avg_ms = @as(f64, @floatFromInt(cpu_sum_ns)) / (@as(f64, @floatFromInt(cpu_iters)) * 1e6);

        try out.print("\n--- {d}x{d} -> {d}x{d} ({d} patches, jpeg={d}KB heic={d}KB h264={d}KB hevc={d}KB) ---\n", .{
            w, h, grid.w, grid.h, n_patch, jpeg_bytes.len / 1024, heic_bytes.len / 1024, h264_bytes.len / 1024, hevc_bytes.len / 1024,
        });
        try out.flush();
        try out.print("  CPU baseline (sw JPEG + resizeBicubic + patchify + H2D): avg={d:.2} ms  min={d:.2} ms\n", .{
            cpu_avg_ms, @as(f64, @floatFromInt(cpu_min_ns)) / 1e6,
        });

        const Case = struct {
            name: []const u8,
            kind: enum { img_imageio, img_vt_jpeg, heic, h264, hevc },
            filter: metal_media.FilterMode,
        };
        const cases = [_]Case{
            .{ .name = "ImageIO JPEG + TMU bilinear", .kind = .img_imageio, .filter = .bilinear },
            .{ .name = "ImageIO JPEG + TMU area_3x3", .kind = .img_imageio, .filter = .area_3x3 },
            .{ .name = "VT JPEG HW   + TMU bilinear", .kind = .img_vt_jpeg, .filter = .bilinear },
            .{ .name = "VT JPEG HW   + TMU area_3x3", .kind = .img_vt_jpeg, .filter = .area_3x3 },
            .{ .name = "ImageIO HEIC + TMU area_3x3", .kind = .heic, .filter = .area_3x3 },
            .{ .name = "VT H.264 HW  + TMU area_3x3", .kind = .h264, .filter = .area_3x3 },
            .{ .name = "VT HEVC  HW  + TMU area_3x3", .kind = .hevc, .filter = .area_3x3 },
        };

        for (cases) |cs| {
            // Warmup 1 iteration
            {
                const surf_w = switch (cs.kind) {
                    .img_imageio => try mctx.decodeImage(jpeg_bytes, false),
                    .img_vt_jpeg => try mctx.decodeImage(jpeg_bytes, true),
                    .heic => try mctx.decodeImage(heic_bytes, false),
                    .h264 => blk_v: {
                        const pkt = metal_media.VideoPacket{ .data = h264_bytes.ptr, .size = h264_bytes.len, .pts_ns = 0, .is_keyframe = 1, .keep_output = 1 };
                        const dr = try mctx.decodeVideoPackets(allocator, .h264, w, h, null, true, &.{pkt}, false, false);
                        defer allocator.free(dr.surfaces);
                        break :blk_v dr.surfaces[0].?;
                    },
                    .hevc => blk_v: {
                        const pkt = metal_media.VideoPacket{ .data = hevc_bytes.ptr, .size = hevc_bytes.len, .pts_ns = 0, .is_keyframe = 1, .keep_output = 1 };
                        const dr = try mctx.decodeVideoPackets(allocator, .hevc, w, h, null, true, &.{pkt}, false, false);
                        defer allocator.free(dr.surfaces);
                        break :blk_v dr.surfaces[0].?;
                    },
                };
                defer surf_w.deinit();
                try metal_media.dispatchLfm3Patchify(mh, q, mk, surf_w, px_buf.va, grid.w, grid.h, 0, cs.filter, .{ 0.5, 0.5, 0.5 }, .{ 2.0, 2.0, 2.0 }, sig);
                try device.waitSignal(q, sig, hal.DEFAULT_WAIT_TIMEOUT_NS);
            }

            var min_ns: u64 = std.math.maxInt(u64);
            var sum_ns: u64 = 0;
            var hw_flag: u32 = 0;
            for (0..n_iters) |_| {
                const t0 = std.Io.Clock.awake.now(io);
                const surf = switch (cs.kind) {
                    .img_imageio => try mctx.decodeImage(jpeg_bytes, false),
                    .img_vt_jpeg => try mctx.decodeImage(jpeg_bytes, true),
                    .heic => try mctx.decodeImage(heic_bytes, false),
                    .h264 => blk_v: {
                        const pkt = metal_media.VideoPacket{ .data = h264_bytes.ptr, .size = h264_bytes.len, .pts_ns = 0, .is_keyframe = 1, .keep_output = 1 };
                        const dr = try mctx.decodeVideoPackets(allocator, .h264, w, h, null, true, &.{pkt}, false, false);
                        defer allocator.free(dr.surfaces);
                        hw_flag = if (dr.hw_used) 1 else 0;
                        break :blk_v dr.surfaces[0].?;
                    },
                    .hevc => blk_v: {
                        const pkt = metal_media.VideoPacket{ .data = hevc_bytes.ptr, .size = hevc_bytes.len, .pts_ns = 0, .is_keyframe = 1, .keep_output = 1 };
                        const dr = try mctx.decodeVideoPackets(allocator, .hevc, w, h, null, true, &.{pkt}, false, false);
                        defer allocator.free(dr.surfaces);
                        hw_flag = if (dr.hw_used) 1 else 0;
                        break :blk_v dr.surfaces[0].?;
                    },
                };
                defer surf.deinit();
                const si = try surf.info();
                if (si.hw_decoded != 0) hw_flag = 1;
                try metal_media.dispatchLfm3Patchify(mh, q, mk, surf, px_buf.va, grid.w, grid.h, 0, cs.filter, .{ 0.5, 0.5, 0.5 }, .{ 2.0, 2.0, 2.0 }, sig);
                try device.waitSignal(q, sig, hal.DEFAULT_WAIT_TIMEOUT_NS);
                const dt: u64 = @intCast(@max(@as(i128, 1), t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds));
                if (dt < min_ns) min_ns = dt;
                sum_ns += dt;
            }
            try device.copyD2H(std.mem.sliceAsBytes(got_u16), px_buf, 0);
            const stats = util.common.compareF16VsF64(got_u16, ref64);
            const cos = cosineF16VsF64(got_u16, ref64);
            const avg_ms = @as(f64, @floatFromInt(sum_ns)) / (@as(f64, @floatFromInt(n_iters)) * 1e6);
            try out.print("  {s:<28}: avg={d:6.2} ms  min={d:6.2} ms  ({d:5.2}x vs CPU)  hw={}  cos={d:.5} rel_l2={e:.3}\n", .{
                cs.name,
                avg_ms,
                @as(f64, @floatFromInt(min_ns)) / 1e6,
                cpu_avg_ms / avg_ms,
                hw_flag,
                cos,
                stats.rel_l2,
            });
            try out.flush();
        }
    }

    // Batch 16-frame 1080p HEVC decode + TMU patchify throughput test + real MP4 container E2E check
    {
        const w: u32 = 1920;
        const h: u32 = 1080;
        const grid = try prep.smartResize(h, w);
        const rgb = try allocator.alloc(u8, @as(usize, w) * h * 3);
        defer allocator.free(rgb);
        @memset(rgb, 128);
        const surf = try mctx.surfaceFromRgb(rgb, w, h);
        defer surf.deinit();
        const hevc_bytes = try mctx.encodeIntra(allocator, surf, .hevc, 4 * 1024 * 1024);
        defer allocator.free(hevc_bytes);

        const n_batch: usize = 16;
        var pkts: [n_batch]metal_media.VideoPacket = undefined;
        for (0..n_batch) |i| {
            pkts[i] = .{
                .data = hevc_bytes.ptr,
                .size = hevc_bytes.len,
                .pts_ns = @intCast(i * 33_333_333),
                .is_keyframe = 1,
                .keep_output = 1,
            };
        }
        const t0 = std.Io.Clock.awake.now(io);
        const dr = try mctx.decodeVideoPackets(allocator, .hevc, w, h, null, true, &pkts, false, false);
        defer {
            for (dr.surfaces) |ms| if (ms) |s| s.deinit();
            allocator.free(dr.surfaces);
        }
        for (dr.surfaces) |ms| {
            if (ms) |s| try metal_media.dispatchLfm3Patchify(mh, q, mk, s, px_buf.va, grid.w, grid.h, 0, .area_3x3, .{ 0.5, 0.5, 0.5 }, .{ 2.0, 2.0, 2.0 }, null);
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, hal.DEFAULT_WAIT_TIMEOUT_NS);
        const batch_ms = @as(f64, @floatFromInt(@max(@as(i128, 1), t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds))) / 1e6;
        try out.print("\n--- Batch 16x 1080p HEVC + TMU: {d:.2} ms total ({d:.2} ms/frame, {d:.1} fps, hw={}) ---\n", .{
            batch_ms, batch_ms / @as(f64, @floatFromInt(n_batch)), 1000.0 * @as(f64, @floatFromInt(n_batch)) / batch_ms, dr.hw_used,
        });
    }

    if (std.Io.Dir.cwd().readFileAlloc(io, "src/media/testdata/mp4_h264_aac.mp4", allocator, .limited(8 * 1024 * 1024))) |mp4_bytes| {
        defer allocator.free(mp4_bytes);
        var p_hw = std.ArrayList(u8).empty;
        defer p_hw.deinit(allocator);
        var imgs_hw = std.ArrayList(mm.DecodedImage).empty;
        defer {
            for (imgs_hw.items) |*im| im.deinit();
            imgs_hw.deinit(allocator);
        }
        try vc.append(allocator, mp4_bytes, .{ .fps = 4, .audio = false, .allow_vcn_defer = true }, &p_hw, &imgs_hw);

        var p_cpu = std.ArrayList(u8).empty;
        defer p_cpu.deinit(allocator);
        var imgs_cpu = std.ArrayList(mm.DecodedImage).empty;
        defer {
            for (imgs_cpu.items) |*im| im.deinit();
            imgs_cpu.deinit(allocator);
        }
        try vc.append(allocator, mp4_bytes, .{ .fps = 4, .audio = false, .allow_vcn_defer = false }, &p_cpu, &imgs_cpu);

        try out.print("  mp4_h264_aac.mp4 E2E check: frames={d}, deferred_hw_surface={}, rgb_fallback_len={d}\n", .{
            imgs_hw.items.len, imgs_hw.items[0].hw_surface != null, imgs_cpu.items[0].rgb.len,
        });
        if (imgs_hw.items.len == 0 or imgs_hw.items.len != imgs_cpu.items.len or imgs_hw.items[0].hw_surface == null or imgs_cpu.items[0].rgb.len == 0) {
            return error.VerificationFailed;
        }
    } else |_| {}
    try out.flush();
}
