//! Patchify / unpatchify transforms shared across audio (1D/2D mel) and video (3D spatiotemporal) DiTs.
//! All layouts are contiguous row-major channel-first on the unpatched side and token-major on the patched side.

const std = @import("std");

pub const Error = error{
    InvalidShape,
    BufferSizeMismatch,
};

pub const Audio1dShape = struct {
    channels: usize,
    frames: usize,
    patch_frames: usize,

    pub fn numPatches(self: Audio1dShape) Error!usize {
        if (self.channels == 0 or self.frames == 0 or self.patch_frames == 0) return Error.InvalidShape;
        if (self.frames % self.patch_frames != 0) return Error.InvalidShape;
        return self.frames / self.patch_frames;
    }

    pub fn patchDim(self: Audio1dShape) Error!usize {
        if (self.channels == 0 or self.patch_frames == 0) return Error.InvalidShape;
        return std.math.mul(usize, self.channels, self.patch_frames) catch Error.InvalidShape;
    }

    pub fn totalElems(self: Audio1dShape) Error!usize {
        return std.math.mul(usize, self.channels, self.frames) catch Error.InvalidShape;
    }
};

/// `[channels, frames]` -> `[frames/pf, channels * pf]`.
pub fn patchifyAudio1d(src: []const f32, dst: []f32, shape: Audio1dShape) Error!void {
    const np = try shape.numPatches();
    const pd = try shape.patchDim();
    const total = try shape.totalElems();
    if (src.len != total or dst.len != total) return Error.BufferSizeMismatch;

    for (0..np) |pt_idx| {
        for (0..shape.channels) |c| {
            const c_off = c * shape.frames + pt_idx * shape.patch_frames;
            const d_off = pt_idx * pd + c * shape.patch_frames;
            @memcpy(dst[d_off .. d_off + shape.patch_frames], src[c_off .. c_off + shape.patch_frames]);
        }
    }
}

/// `[frames/pf, channels * pf]` -> `[channels, frames]`.
pub fn unpatchifyAudio1d(src: []const f32, dst: []f32, shape: Audio1dShape) Error!void {
    const np = try shape.numPatches();
    const pd = try shape.patchDim();
    const total = try shape.totalElems();
    if (src.len != total or dst.len != total) return Error.BufferSizeMismatch;

    for (0..np) |pt_idx| {
        for (0..shape.channels) |c| {
            const s_off = pt_idx * pd + c * shape.patch_frames;
            const d_off = c * shape.frames + pt_idx * shape.patch_frames;
            @memcpy(dst[d_off .. d_off + shape.patch_frames], src[s_off .. s_off + shape.patch_frames]);
        }
    }
}

pub const Audio2dShape = struct {
    channels: usize,
    mel_bins: usize,
    frames: usize,
    patch_mel: usize,
    patch_frames: usize,

    pub fn grid(self: Audio2dShape) Error!struct { gm: usize, gf: usize } {
        if (self.channels == 0 or self.mel_bins == 0 or self.frames == 0 or self.patch_mel == 0 or self.patch_frames == 0) {
            return Error.InvalidShape;
        }
        if (self.mel_bins % self.patch_mel != 0 or self.frames % self.patch_frames != 0) {
            return Error.InvalidShape;
        }
        return .{ .gm = self.mel_bins / self.patch_mel, .gf = self.frames / self.patch_frames };
    }

    pub fn numPatches(self: Audio2dShape) Error!usize {
        const g = try self.grid();
        return std.math.mul(usize, g.gm, g.gf) catch Error.InvalidShape;
    }

    pub fn patchDim(self: Audio2dShape) Error!usize {
        if (self.channels == 0 or self.patch_mel == 0 or self.patch_frames == 0) return Error.InvalidShape;
        const pf = std.math.mul(usize, self.patch_mel, self.patch_frames) catch return Error.InvalidShape;
        return std.math.mul(usize, self.channels, pf) catch Error.InvalidShape;
    }

    pub fn totalElems(self: Audio2dShape) Error!usize {
        const mf = std.math.mul(usize, self.mel_bins, self.frames) catch return Error.InvalidShape;
        return std.math.mul(usize, self.channels, mf) catch Error.InvalidShape;
    }
};

/// `[channels, mel_bins, frames]` -> `[gm * gf, channels * patch_mel * patch_frames]`.
pub fn patchifyAudio2d(src: []const f32, dst: []f32, shape: Audio2dShape) Error!void {
    const g = try shape.grid();
    const pd = try shape.patchDim();
    const total = try shape.totalElems();
    if (src.len != total or dst.len != total) return Error.BufferSizeMismatch;

    for (0..g.gm) |pm| {
        for (0..g.gf) |pf| {
            const tok = pm * g.gf + pf;
            var d_idx = tok * pd;
            for (0..shape.channels) |c| {
                for (0..shape.patch_mel) |dm| {
                    const m = pm * shape.patch_mel + dm;
                    const s_off = (c * shape.mel_bins + m) * shape.frames + pf * shape.patch_frames;
                    @memcpy(dst[d_idx .. d_idx + shape.patch_frames], src[s_off .. s_off + shape.patch_frames]);
                    d_idx += shape.patch_frames;
                }
            }
        }
    }
}

/// `[gm * gf, channels * patch_mel * patch_frames]` -> `[channels, mel_bins, frames]`.
pub fn unpatchifyAudio2d(src: []const f32, dst: []f32, shape: Audio2dShape) Error!void {
    const g = try shape.grid();
    const pd = try shape.patchDim();
    const total = try shape.totalElems();
    if (src.len != total or dst.len != total) return Error.BufferSizeMismatch;

    for (0..g.gm) |pm| {
        for (0..g.gf) |pf| {
            const tok = pm * g.gf + pf;
            var s_idx = tok * pd;
            for (0..shape.channels) |c| {
                for (0..shape.patch_mel) |dm| {
                    const m = pm * shape.patch_mel + dm;
                    const d_off = (c * shape.mel_bins + m) * shape.frames + pf * shape.patch_frames;
                    @memcpy(dst[d_off .. d_off + shape.patch_frames], src[s_idx .. s_idx + shape.patch_frames]);
                    s_idx += shape.patch_frames;
                }
            }
        }
    }
}

pub const Video3dShape = struct {
    channels: usize,
    t: usize,
    h: usize,
    w: usize,
    pt: usize,
    ph: usize,
    pw: usize,

    pub fn grid(self: Video3dShape) Error!struct { gt: usize, gh: usize, gw: usize } {
        if (self.channels == 0 or self.t == 0 or self.h == 0 or self.w == 0 or
            self.pt == 0 or self.ph == 0 or self.pw == 0)
        {
            return Error.InvalidShape;
        }
        if (self.t % self.pt != 0 or self.h % self.ph != 0 or self.w % self.pw != 0) {
            return Error.InvalidShape;
        }
        return .{ .gt = self.t / self.pt, .gh = self.h / self.ph, .gw = self.w / self.pw };
    }

    pub fn numPatches(self: Video3dShape) Error!usize {
        const g = try self.grid();
        const gh_gw = std.math.mul(usize, g.gh, g.gw) catch return Error.InvalidShape;
        return std.math.mul(usize, g.gt, gh_gw) catch Error.InvalidShape;
    }

    pub fn patchDim(self: Video3dShape) Error!usize {
        if (self.channels == 0 or self.pt == 0 or self.ph == 0 or self.pw == 0) return Error.InvalidShape;
        const hw = std.math.mul(usize, self.ph, self.pw) catch return Error.InvalidShape;
        const thw = std.math.mul(usize, self.pt, hw) catch return Error.InvalidShape;
        return std.math.mul(usize, self.channels, thw) catch Error.InvalidShape;
    }

    pub fn totalElems(self: Video3dShape) Error!usize {
        const hw = std.math.mul(usize, self.h, self.w) catch return Error.InvalidShape;
        const thw = std.math.mul(usize, self.t, hw) catch return Error.InvalidShape;
        return std.math.mul(usize, self.channels, thw) catch Error.InvalidShape;
    }
};

/// `[channels, t, h, w]` -> `[gt * gh * gw, channels * pt * ph * pw]`.
pub fn patchifyVideo3d(src: []const f32, dst: []f32, shape: Video3dShape) Error!void {
    const g = try shape.grid();
    const pd = try shape.patchDim();
    const total = try shape.totalElems();
    if (src.len != total or dst.len != total) return Error.BufferSizeMismatch;

    for (0..g.gt) |it| {
        for (0..g.gh) |ih| {
            for (0..g.gw) |iw| {
                const tok = (it * g.gh + ih) * g.gw + iw;
                var d_idx = tok * pd;
                for (0..shape.channels) |c| {
                    for (0..shape.pt) |dt| {
                        const tt = it * shape.pt + dt;
                        for (0..shape.ph) |dh| {
                            const hh = ih * shape.ph + dh;
                            const s_off = ((c * shape.t + tt) * shape.h + hh) * shape.w + iw * shape.pw;
                            @memcpy(dst[d_idx .. d_idx + shape.pw], src[s_off .. s_off + shape.pw]);
                            d_idx += shape.pw;
                        }
                    }
                }
            }
        }
    }
}

/// `[gt * gh * gw, channels * pt * ph * pw]` -> `[channels, t, h, w]`.
pub fn unpatchifyVideo3d(src: []const f32, dst: []f32, shape: Video3dShape) Error!void {
    const g = try shape.grid();
    const pd = try shape.patchDim();
    const total = try shape.totalElems();
    if (src.len != total or dst.len != total) return Error.BufferSizeMismatch;

    for (0..g.gt) |it| {
        for (0..g.gh) |ih| {
            for (0..g.gw) |iw| {
                const tok = (it * g.gh + ih) * g.gw + iw;
                var s_idx = tok * pd;
                for (0..shape.channels) |c| {
                    for (0..shape.pt) |dt| {
                        const tt = it * shape.pt + dt;
                        for (0..shape.ph) |dh| {
                            const hh = ih * shape.ph + dh;
                            const d_off = ((c * shape.t + tt) * shape.h + hh) * shape.w + iw * shape.pw;
                            @memcpy(dst[d_off .. d_off + shape.pw], src[s_idx .. s_idx + shape.pw]);
                            s_idx += shape.pw;
                        }
                    }
                }
            }
        }
    }
}

test "audio 1D patchify/unpatchify exact round-trip" {
    const shape = Audio1dShape{ .channels = 3, .frames = 12, .patch_frames = 4 };
    var src: [36]f32 = undefined;
    for (&src, 0..) |*v, i| v.* = @floatFromInt(i + 1);
    var patched: [36]f32 = undefined;
    var recovered: [36]f32 = undefined;

    try patchifyAudio1d(&src, &patched, shape);
    // Token 1, channel 0 starts at frame 4 (value 5).
    try std.testing.expectEqual(@as(f32, 5.0), patched[12]);
    // Token 1, channel 1 starts at channel 1 frame 4 (value 17).
    try std.testing.expectEqual(@as(f32, 17.0), patched[16]);

    try unpatchifyAudio1d(&patched, &recovered, shape);
    try std.testing.expectEqualSlices(f32, &src, &recovered);

    const bad = Audio1dShape{ .channels = 3, .frames = 10, .patch_frames = 4 };
    try std.testing.expectError(Error.InvalidShape, patchifyAudio1d(&src, &patched, bad));
}

test "audio 2D mel patchify/unpatchify exact round-trip" {
    const shape = Audio2dShape{ .channels = 2, .mel_bins = 6, .frames = 8, .patch_mel = 2, .patch_frames = 4 };
    var src: [96]f32 = undefined;
    for (&src, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.25;
    var patched: [96]f32 = undefined;
    var recovered: [96]f32 = undefined;

    try patchifyAudio2d(&src, &patched, shape);
    try unpatchifyAudio2d(&patched, &recovered, shape);
    try std.testing.expectEqualSlices(f32, &src, &recovered);

    var short_buf: [10]f32 = undefined;
    try std.testing.expectError(Error.BufferSizeMismatch, patchifyAudio2d(&src, &short_buf, shape));
}

test "video 3D spatiotemporal patchify/unpatchify exact round-trip" {
    const shape = Video3dShape{ .channels = 2, .t = 4, .h = 6, .w = 4, .pt = 2, .ph = 2, .pw = 2 };
    const total = 2 * 4 * 6 * 4;
    var src: [total]f32 = undefined;
    for (&src, 0..) |*v, i| v.* = @floatFromInt(i);
    var patched: [total]f32 = undefined;
    var recovered: [total]f32 = undefined;

    try patchifyVideo3d(&src, &patched, shape);
    try std.testing.expectEqual(@as(usize, 12), try shape.numPatches());
    try std.testing.expectEqual(@as(usize, 16), try shape.patchDim());
    try unpatchifyVideo3d(&patched, &recovered, shape);
    try std.testing.expectEqualSlices(f32, &src, &recovered);

    const bad = Video3dShape{ .channels = 2, .t = 5, .h = 6, .w = 4, .pt = 2, .ph = 2, .pw = 2 };
    try std.testing.expectError(Error.InvalidShape, patchifyVideo3d(&src, &patched, bad));
}
