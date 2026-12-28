//! Cross-platform hardware video/audio encode interface & capability probe (`§10C.5`).
//!
//! Backends:
//!   - `vcn_enc`: AMD RDNA VCN hardware video encoder (Linux, mapped from `src/hal/vcn.zig:VcnProbeInfo`).
//!   - `videotoolbox`: Apple Silicon Media Engine `VTCompressionSession` (macOS, paired with `src/hal/metal_media.zig`).
//!   - `builtin_y4m_wav`: Zero-dependency fallback encoder (`YUV4MPEG2` 4:2:0 video — lossless for `yuv420p`/`nv12`, lossy BT.601 4:2:0 subsampling for `rgb24` — + lossless `RIFF/WAVE` audio).
//!
//! Guarantees fail-closed semantics: explicitly requesting an unavailable hardware backend or
//! unsupported codec returns an explicit error instead of silently downgrading.

const std = @import("std");
const builtin = @import("builtin");

pub const Error = error{
    BackendUnavailable,
    UnsupportedCodec,
    UnsupportedPixelFormat,
    InvalidDimensions,
    InvalidFrameRate,
    InvalidAudioFormat,
    InvalidHeader,
    BufferSizeMismatch,
    NonFiniteSample,
    OutOfMemory,
};

pub const EncodeBackend = enum {
    vcn_enc,
    videotoolbox,
    builtin_y4m_wav,

    pub fn name(self: EncodeBackend) []const u8 {
        return switch (self) {
            .vcn_enc => "vcn_enc",
            .videotoolbox => "videotoolbox",
            .builtin_y4m_wav => "builtin_y4m_wav",
        };
    }

    pub fn isHardware(self: EncodeBackend) bool {
        return switch (self) {
            .vcn_enc, .videotoolbox => true,
            .builtin_y4m_wav => false,
        };
    }
};

pub const VideoCodec = enum(u8) {
    raw_y4m = 0,
    h264 = 1,
    hevc = 2,
    av1 = 3,
    prores = 4,

    pub fn bit(self: VideoCodec) u16 {
        return @as(u16, 1) << @intCast(@intFromEnum(self));
    }
};

pub const AudioCodec = enum(u8) {
    pcm_s16le_wav = 0,
    pcm_f32le_wav = 1,

    pub fn bit(self: AudioCodec) u16 {
        return @as(u16, 1) << @intCast(@intFromEnum(self));
    }
};

pub const PixelFormat = enum {
    yuv420p,
    nv12,
    rgb24,
};

/// Platform-neutral snapshot matching the relevant fields of `src/hal/vcn.zig:VcnProbeInfo`.
pub const VcnEncProbeSnapshot = struct {
    vcn_enc_major: u32 = 0,
    vcn_enc_minor: u32 = 0,
    vcn_enc_rings: u32 = 0,
    vcn_dec_rings: u32 = 0,
    ip_discovery_version: u32 = 0,

    pub fn hasEncode(self: VcnEncProbeSnapshot) bool {
        return self.vcn_enc_rings != 0 and self.vcn_enc_major >= 2;
    }

    /// VCN 4.0+ (RDNA3+) supports AV1 hardware encode in addition to H.264/HEVC.
    pub fn hasAv1Encode(self: VcnEncProbeSnapshot) bool {
        return self.hasEncode() and self.vcn_enc_major >= 4;
    }
};

pub const BackendCapabilities = struct {
    backend: EncodeBackend,
    platform_supported: bool,
    available: bool,
    max_width: u32,
    max_height: u32,
    video_codec_mask: u16,
    audio_codec_mask: u16,
    zero_copy_dmabuf: bool = false,
    zero_copy_iosurface: bool = false,
    unavailable_reason: ?[]const u8 = null,

    pub fn supportsVideo(self: BackendCapabilities, codec: VideoCodec) bool {
        return (self.video_codec_mask & codec.bit()) != 0;
    }

    pub fn supportsAudio(self: BackendCapabilities, codec: AudioCodec) bool {
        return (self.audio_codec_mask & codec.bit()) != 0;
    }
};

pub const ProbeOptions = struct {
    os_tag: std.Target.Os.Tag = builtin.os.tag,
    /// Optional VCN hardware probe snapshot injected by caller (`src/hal/vcn.zig:probe`).
    vcn_probe: ?VcnEncProbeSnapshot = null,
    /// Whether Apple VideoToolbox (`VTCompressionSession`) is compiled & available.
    videotoolbox_available: bool = false,
    /// Whether the Apple Silicon SoC reports hardware AV1 encode support.
    videotoolbox_av1: bool = false,
};

/// Returns capability descriptors for all 3 known encode backends:
/// `[0] = vcn_enc`, `[1] = videotoolbox`, `[2] = builtin_y4m_wav`.
pub fn probeCapabilities(opts: ProbeOptions) [3]BackendCapabilities {
    const is_linux = opts.os_tag == .linux;
    const is_macos = opts.os_tag == .macos;

    var vcn = BackendCapabilities{
        .backend = .vcn_enc,
        .platform_supported = is_linux,
        .available = false,
        .max_width = 0,
        .max_height = 0,
        .video_codec_mask = 0,
        .audio_codec_mask = 0,
        .zero_copy_dmabuf = false,
        .unavailable_reason = if (!is_linux) "VCN_ENC requires Linux amdgpu DRM render node" else "no VCN probe snapshot / ring available",
    };
    if (is_linux) {
        if (opts.vcn_probe) |snap| {
            if (snap.hasEncode()) {
                var mask = VideoCodec.h264.bit() | VideoCodec.hevc.bit();
                if (snap.hasAv1Encode()) mask |= VideoCodec.av1.bit();
                vcn.available = true;
                vcn.max_width = if (snap.vcn_enc_major >= 4) 8_192 else 4_096;
                vcn.max_height = if (snap.vcn_enc_major >= 4) 4_352 else 4_096;
                vcn.video_codec_mask = mask;
                vcn.zero_copy_dmabuf = true;
                vcn.unavailable_reason = null;
            }
        }
    }

    var vt = BackendCapabilities{
        .backend = .videotoolbox,
        .platform_supported = is_macos,
        .available = false,
        .max_width = 0,
        .max_height = 0,
        .video_codec_mask = 0,
        .audio_codec_mask = 0,
        .zero_copy_iosurface = false,
        .unavailable_reason = if (!is_macos) "VideoToolbox requires macOS" else "VideoToolbox encode session not enabled",
    };
    if (is_macos and opts.videotoolbox_available) {
        var mask = VideoCodec.h264.bit() | VideoCodec.hevc.bit() | VideoCodec.prores.bit();
        if (opts.videotoolbox_av1) mask |= VideoCodec.av1.bit();
        vt.available = true;
        vt.max_width = 8_192;
        vt.max_height = 4_320;
        vt.video_codec_mask = mask;
        vt.zero_copy_iosurface = true;
        vt.unavailable_reason = null;
    }

    const fallback = BackendCapabilities{
        .backend = .builtin_y4m_wav,
        .platform_supported = true,
        .available = true,
        .max_width = 16_384,
        .max_height = 16_384,
        .video_codec_mask = VideoCodec.raw_y4m.bit(),
        .audio_codec_mask = AudioCodec.pcm_s16le_wav.bit() | AudioCodec.pcm_f32le_wav.bit(),
    };

    return .{ vcn, vt, fallback };
}

pub fn findCapabilities(caps: []const BackendCapabilities, backend: EncodeBackend) ?BackendCapabilities {
    for (caps) |c| {
        if (c.backend == backend) return c;
    }
    return null;
}

/// Selects an encode backend matching optional video/audio codecs.
/// Fail-closed: if `requested` is non-null and unavailable or incompatible, returns an error.
pub fn selectBackend(
    requested: ?EncodeBackend,
    video_codec: ?VideoCodec,
    audio_codec: ?AudioCodec,
    caps: []const BackendCapabilities,
) Error!EncodeBackend {
    if (requested) |req| {
        const c = findCapabilities(caps, req) orelse return Error.BackendUnavailable;
        if (!c.available) return Error.BackendUnavailable;
        if (video_codec) |vc| {
            if (!c.supportsVideo(vc)) return Error.UnsupportedCodec;
        }
        if (audio_codec) |ac| {
            if (!c.supportsAudio(ac)) return Error.UnsupportedCodec;
        }
        return req;
    }

    // Auto selection prefers hardware backends for video, falling back to Y4M/WAV (lossy 4:2:0 for rgb24).
    const order = [_]EncodeBackend{ .vcn_enc, .videotoolbox, .builtin_y4m_wav };
    for (order) |cand| {
        const c = findCapabilities(caps, cand) orelse continue;
        if (!c.available) continue;
        if (video_codec) |vc| {
            if (!c.supportsVideo(vc)) continue;
        }
        if (audio_codec) |ac| {
            if (!c.supportsAudio(ac)) continue;
        }
        return cand;
    }
    return Error.BackendUnavailable;
}

// ---------------------------------------------------------------------------
// Zero-dep Y4M (YUV4MPEG2 4:2:0) video encoder & parser (lossless for yuv420p/nv12; lossy 4:2:0 subsampling for rgb24)
// ---------------------------------------------------------------------------

pub const Y4mConfig = struct {
    width: u32,
    height: u32,
    fps_num: u32 = 24,
    fps_den: u32 = 1,
    interlace: u8 = 'p',

    pub fn validate(self: Y4mConfig) Error!void {
        if (self.width == 0 or self.height == 0) return Error.InvalidDimensions;
        if ((self.width % 2) != 0 or (self.height % 2) != 0) return Error.InvalidDimensions;
        if (self.fps_num == 0 or self.fps_den == 0) return Error.InvalidFrameRate;
        if (self.interlace != 'p' and self.interlace != 't' and self.interlace != 'b') {
            return Error.InvalidHeader;
        }
    }

    pub fn yPlaneBytes(self: Y4mConfig) Error!usize {
        return std.math.mul(usize, self.width, self.height) catch Error.InvalidDimensions;
    }

    pub fn uvPlaneBytes(self: Y4mConfig) Error!usize {
        return std.math.mul(usize, self.width / 2, self.height / 2) catch Error.InvalidDimensions;
    }

    pub fn yuv420FrameBytes(self: Y4mConfig) Error!usize {
        const y = try self.yPlaneBytes();
        const uv = try self.uvPlaneBytes();
        const two_uv = std.math.mul(usize, 2, uv) catch return Error.InvalidDimensions;
        return std.math.add(usize, y, two_uv) catch Error.InvalidDimensions;
    }
};

pub const Y4mWriter = struct {
    allocator: std.mem.Allocator,
    cfg: Y4mConfig,
    buf: std.ArrayList(u8),
    frame_count: usize = 0,

    pub fn init(allocator: std.mem.Allocator, cfg: Y4mConfig) Error!Y4mWriter {
        try cfg.validate();
        var buf = std.ArrayList(u8).empty;
        errdefer buf.deinit(allocator);
        var hdr_tmp: [128]u8 = undefined;
        const hdr = std.fmt.bufPrint(
            &hdr_tmp,
            "YUV4MPEG2 W{d} H{d} F{d}:{d} I{c} A0:0 C420jpeg\n",
            .{ cfg.width, cfg.height, cfg.fps_num, cfg.fps_den, cfg.interlace },
        ) catch return Error.InvalidHeader;
        buf.appendSlice(allocator, hdr) catch return Error.OutOfMemory;
        return .{ .allocator = allocator, .cfg = cfg, .buf = buf };
    }

    pub fn deinit(self: *Y4mWriter) void {
        self.buf.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn writeYuv420Frame(self: *Y4mWriter, y: []const u8, u: []const u8, v: []const u8) Error!void {
        const y_sz = try self.cfg.yPlaneBytes();
        const uv_sz = try self.cfg.uvPlaneBytes();
        if (y.len != y_sz or u.len != uv_sz or v.len != uv_sz) return Error.BufferSizeMismatch;
        self.buf.appendSlice(self.allocator, "FRAME\n") catch return Error.OutOfMemory;
        self.buf.appendSlice(self.allocator, y) catch return Error.OutOfMemory;
        self.buf.appendSlice(self.allocator, u) catch return Error.OutOfMemory;
        self.buf.appendSlice(self.allocator, v) catch return Error.OutOfMemory;
        self.frame_count += 1;
    }

    pub fn writePackedYuv420Frame(self: *Y4mWriter, yuv420: []const u8) Error!void {
        const y_sz = try self.cfg.yPlaneBytes();
        const uv_sz = try self.cfg.uvPlaneBytes();
        if (yuv420.len != y_sz + 2 * uv_sz) return Error.BufferSizeMismatch;
        return self.writeYuv420Frame(
            yuv420[0..y_sz],
            yuv420[y_sz .. y_sz + uv_sz],
            yuv420[y_sz + uv_sz ..],
        );
    }

    pub fn writeRgb24Frame(self: *Y4mWriter, rgb: []const u8) Error!void {
        const frame_bytes = try self.cfg.yuv420FrameBytes();
        const packed_yuv = self.allocator.alloc(u8, frame_bytes) catch return Error.OutOfMemory;
        defer self.allocator.free(packed_yuv);
        try rgb24ToYuv420p(rgb, packed_yuv, self.cfg.width, self.cfg.height);
        return self.writePackedYuv420Frame(packed_yuv);
    }

    pub fn writeNv12Frame(self: *Y4mWriter, nv12: []const u8) Error!void {
        const frame_bytes = try self.cfg.yuv420FrameBytes();
        const packed_yuv = self.allocator.alloc(u8, frame_bytes) catch return Error.OutOfMemory;
        defer self.allocator.free(packed_yuv);
        try nv12ToYuv420p(nv12, packed_yuv, self.cfg.width, self.cfg.height);
        return self.writePackedYuv420Frame(packed_yuv);
    }

    pub fn toOwnedSlice(self: *Y4mWriter) Error![]u8 {
        return self.buf.toOwnedSlice(self.allocator) catch Error.OutOfMemory;
    }
};

pub const ParsedY4m = struct {
    cfg: Y4mConfig,
    data_offset: usize,
    frame_count: usize,
};

/// Parses a `YUV4MPEG2` header and validates every `FRAME\n` marker and payload length.
pub fn parseY4m(bytes: []const u8) Error!ParsedY4m {
    const nl = std.mem.indexOfScalar(u8, bytes, '\n') orelse return Error.InvalidHeader;
    const header = bytes[0..nl];
    if (!std.mem.startsWith(u8, header, "YUV4MPEG2 ")) return Error.InvalidHeader;

    var width: u32 = 0;
    var height: u32 = 0;
    var fps_num: u32 = 0;
    var fps_den: u32 = 0;
    var interlace: u8 = 'p';

    var it = std.mem.tokenizeScalar(u8, header["YUV4MPEG2 ".len..], ' ');
    while (it.next()) |tok| {
        if (tok.len < 2) continue;
        switch (tok[0]) {
            'W' => width = std.fmt.parseInt(u32, tok[1..], 10) catch return Error.InvalidHeader,
            'H' => height = std.fmt.parseInt(u32, tok[1..], 10) catch return Error.InvalidHeader,
            'F' => {
                const colon = std.mem.indexOfScalar(u8, tok[1..], ':') orelse return Error.InvalidHeader;
                fps_num = std.fmt.parseInt(u32, tok[1 .. 1 + colon], 10) catch return Error.InvalidHeader;
                fps_den = std.fmt.parseInt(u32, tok[2 + colon ..], 10) catch return Error.InvalidHeader;
            },
            'I' => interlace = tok[1],
            else => {},
        }
    }

    const cfg = Y4mConfig{ .width = width, .height = height, .fps_num = fps_num, .fps_den = fps_den, .interlace = interlace };
    try cfg.validate();
    const frame_bytes = try cfg.yuv420FrameBytes();

    var pos = nl + 1;
    var count: usize = 0;
    while (pos < bytes.len) {
        const frame_nl = std.mem.indexOfScalarPos(u8, bytes, pos, '\n') orelse return Error.InvalidHeader;
        const marker = bytes[pos..frame_nl];
        if (!std.mem.startsWith(u8, marker, "FRAME")) return Error.InvalidHeader;
        pos = frame_nl + 1;
        if (pos + frame_bytes > bytes.len) return Error.BufferSizeMismatch;
        pos += frame_bytes;
        count += 1;
    }

    return .{ .cfg = cfg, .data_offset = nl + 1, .frame_count = count };
}

/// Converts packed `RGB24` (`[H, W, 3]`) to planar `YUV420p` (`Y + U + V`) using BT.601 full-range.
pub fn rgb24ToYuv420p(rgb: []const u8, yuv_out: []u8, width: u32, height: u32) Error!void {
    const cfg = Y4mConfig{ .width = width, .height = height };
    try cfg.validate();
    const y_sz = try cfg.yPlaneBytes();
    const uv_sz = try cfg.uvPlaneBytes();
    const expected_rgb = std.math.mul(usize, y_sz, 3) catch return Error.InvalidDimensions;
    if (rgb.len != expected_rgb or yuv_out.len != y_sz + 2 * uv_sz) return Error.BufferSizeMismatch;

    const w: usize = width;
    const h: usize = height;
    const cw: usize = w / 2;
    const y_plane = yuv_out[0..y_sz];
    const u_plane = yuv_out[y_sz .. y_sz + uv_sz];
    const v_plane = yuv_out[y_sz + uv_sz ..];

    for (0..h) |row| {
        for (0..w) |col| {
            const p = (row * w + col) * 3;
            const r: f32 = @floatFromInt(rgb[p]);
            const g: f32 = @floatFromInt(rgb[p + 1]);
            const b: f32 = @floatFromInt(rgb[p + 2]);
            const y_val = 0.299 * r + 0.587 * g + 0.114 * b;
            y_plane[row * w + col] = @intFromFloat(std.math.clamp(@round(y_val), 0.0, 255.0));
        }
    }

    for (0..h / 2) |crow| {
        for (0..cw) |ccol| {
            var r_sum: f32 = 0.0;
            var g_sum: f32 = 0.0;
            var b_sum: f32 = 0.0;
            for (0..2) |dy| {
                for (0..2) |dx| {
                    const p = ((crow * 2 + dy) * w + (ccol * 2 + dx)) * 3;
                    r_sum += @floatFromInt(rgb[p]);
                    g_sum += @floatFromInt(rgb[p + 1]);
                    b_sum += @floatFromInt(rgb[p + 2]);
                }
            }
            const r = r_sum * 0.25;
            const g = g_sum * 0.25;
            const b = b_sum * 0.25;
            const u_val = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
            const v_val = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
            u_plane[crow * cw + ccol] = @intFromFloat(std.math.clamp(@round(u_val), 0.0, 255.0));
            v_plane[crow * cw + ccol] = @intFromFloat(std.math.clamp(@round(v_val), 0.0, 255.0));
        }
    }
}

/// Deinterleaves `NV12` (`Y` plane followed by interleaved `UVUV...`) into planar `YUV420p`.
pub fn nv12ToYuv420p(nv12: []const u8, yuv_out: []u8, width: u32, height: u32) Error!void {
    const cfg = Y4mConfig{ .width = width, .height = height };
    try cfg.validate();
    const y_sz = try cfg.yPlaneBytes();
    const uv_sz = try cfg.uvPlaneBytes();
    const total = y_sz + 2 * uv_sz;
    if (nv12.len != total or yuv_out.len != total) return Error.BufferSizeMismatch;

    @memcpy(yuv_out[0..y_sz], nv12[0..y_sz]);
    const uv_src = nv12[y_sz..];
    const u_dst = yuv_out[y_sz .. y_sz + uv_sz];
    const v_dst = yuv_out[y_sz + uv_sz ..];
    for (0..uv_sz) |i| {
        u_dst[i] = uv_src[i * 2];
        v_dst[i] = uv_src[i * 2 + 1];
    }
}

// ---------------------------------------------------------------------------
// Zero-dep lossless WAV audio encoder (self-contained for clean commit isolation)
// ---------------------------------------------------------------------------

pub fn encodeAudioWavAlloc(
    allocator: std.mem.Allocator,
    samples: []const f32,
    sample_rate: u32,
    channels: u16,
    codec: AudioCodec,
) Error![]u8 {
    if (sample_rate == 0 or channels == 0) return Error.InvalidAudioFormat;
    if (samples.len % channels != 0) return Error.BufferSizeMismatch;

    const bps: usize = switch (codec) {
        .pcm_s16le_wav => 2,
        .pcm_f32le_wav => 4,
    };
    const fmt_tag: u16 = switch (codec) {
        .pcm_s16le_wav => 1,
        .pcm_f32le_wav => 3,
    };
    const bits: u16 = @intCast(bps * 8);
    const block_align_usize: usize = @as(usize, channels) * bps;
    if (block_align_usize > std.math.maxInt(u16)) return Error.InvalidAudioFormat;
    const block_align: u16 = @intCast(block_align_usize);
    const byte_rate: u32 = std.math.mul(u32, sample_rate, block_align) catch return Error.InvalidAudioFormat;
    const data_len: usize = std.math.mul(usize, samples.len, bps) catch return Error.InvalidAudioFormat;
    if (data_len > std.math.maxInt(u32) - 36) return Error.InvalidAudioFormat;

    const out = allocator.alloc(u8, 44 + data_len) catch return Error.OutOfMemory;
    errdefer allocator.free(out);

    @memcpy(out[0..4], "RIFF");
    std.mem.writeInt(u32, out[4..8], @intCast(36 + data_len), .little);
    @memcpy(out[8..12], "WAVE");
    @memcpy(out[12..16], "fmt ");
    std.mem.writeInt(u32, out[16..20], 16, .little);
    std.mem.writeInt(u16, out[20..22], fmt_tag, .little);
    std.mem.writeInt(u16, out[22..24], channels, .little);
    std.mem.writeInt(u32, out[24..28], sample_rate, .little);
    std.mem.writeInt(u32, out[28..32], byte_rate, .little);
    std.mem.writeInt(u16, out[32..34], block_align, .little);
    std.mem.writeInt(u16, out[34..36], bits, .little);
    @memcpy(out[36..40], "data");
    std.mem.writeInt(u32, out[40..44], @intCast(data_len), .little);

    switch (codec) {
        .pcm_s16le_wav => {
            for (samples, 0..) |s, i| {
                if (!std.math.isFinite(s)) return Error.NonFiniteSample;
                const clamped = std.math.clamp(s, -1.0, 1.0);
                const q: i16 = @intFromFloat(@round(clamped * 32767.0));
                std.mem.writeInt(i16, out[44 + i * 2 ..][0..2], q, .little);
            }
        },
        .pcm_f32le_wav => {
            for (samples, 0..) |s, i| {
                if (!std.math.isFinite(s)) return Error.NonFiniteSample;
                std.mem.writeInt(u32, out[44 + i * 4 ..][0..4], @bitCast(s), .little);
            }
        },
    }
    return out;
}

// ---------------------------------------------------------------------------
// Unified VideoEncoder session (fail-closed for unimplemented HW backends)
// ---------------------------------------------------------------------------

pub const VideoEncoderConfig = struct {
    width: u32,
    height: u32,
    fps_num: u32 = 24,
    fps_den: u32 = 1,
    codec: VideoCodec = .raw_y4m,
    pixel_format: PixelFormat = .yuv420p,
    requested_backend: ?EncodeBackend = null,
};

pub const VideoEncoder = struct {
    backend: EncodeBackend,
    cfg: VideoEncoderConfig,
    y4m: ?Y4mWriter = null,

    pub fn init(allocator: std.mem.Allocator, cfg: VideoEncoderConfig, caps: []const BackendCapabilities) Error!VideoEncoder {
        const y4m_cfg = Y4mConfig{ .width = cfg.width, .height = cfg.height, .fps_num = cfg.fps_num, .fps_den = cfg.fps_den };
        try y4m_cfg.validate();

        const backend = try selectBackend(cfg.requested_backend, cfg.codec, null, caps);
        const bc = findCapabilities(caps, backend).?;
        if (cfg.width > bc.max_width or cfg.height > bc.max_height) return Error.InvalidDimensions;

        return switch (backend) {
            .builtin_y4m_wav => .{
                .backend = .builtin_y4m_wav,
                .cfg = cfg,
                .y4m = try Y4mWriter.init(allocator, y4m_cfg),
            },
            // Hardware VCN_ENC / VideoToolbox session bindings wire in during GPU/Media-Engine integration.
            .vcn_enc, .videotoolbox => Error.BackendUnavailable,
        };
    }

    pub fn deinit(self: *VideoEncoder) void {
        if (self.y4m) |*w| w.deinit();
        self.y4m = null;
    }

    pub fn pushFrame(self: *VideoEncoder, frame: []const u8) Error!void {
        if (self.y4m) |*w| {
            return switch (self.cfg.pixel_format) {
                .yuv420p => w.writePackedYuv420Frame(frame),
                .nv12 => w.writeNv12Frame(frame),
                .rgb24 => w.writeRgb24Frame(frame),
            };
        }
        return Error.BackendUnavailable;
    }

    pub fn finishOwned(self: *VideoEncoder) Error![]u8 {
        if (self.y4m) |*w| {
            const bytes = try w.toOwnedSlice();
            self.y4m = null;
            return bytes;
        }
        return Error.BackendUnavailable;
    }
};

test "probeCapabilities and fail-closed selectBackend" {
    const linux_vcn3 = probeCapabilities(.{
        .os_tag = .linux,
        .vcn_probe = .{ .vcn_enc_major = 3, .vcn_enc_rings = 1, .vcn_dec_rings = 1 },
    });
    try std.testing.expect(linux_vcn3[0].available);
    try std.testing.expect(linux_vcn3[0].supportsVideo(.hevc));
    try std.testing.expect(!linux_vcn3[0].supportsVideo(.av1));
    try std.testing.expect(!linux_vcn3[1].available);
    try std.testing.expect(linux_vcn3[2].available);
    try std.testing.expectEqual(EncodeBackend.vcn_enc, try selectBackend(null, .hevc, null, &linux_vcn3));
    try std.testing.expectEqual(EncodeBackend.builtin_y4m_wav, try selectBackend(null, .raw_y4m, null, &linux_vcn3));
    try std.testing.expectError(Error.BackendUnavailable, selectBackend(.videotoolbox, .hevc, null, &linux_vcn3));
    try std.testing.expectError(Error.UnsupportedCodec, selectBackend(.vcn_enc, .av1, null, &linux_vcn3));

    const linux_vcn4 = probeCapabilities(.{
        .os_tag = .linux,
        .vcn_probe = .{ .vcn_enc_major = 4, .vcn_enc_rings = 1, .vcn_dec_rings = 0 },
    });
    try std.testing.expect(linux_vcn4[0].supportsVideo(.av1));
    try std.testing.expectEqual(EncodeBackend.vcn_enc, try selectBackend(.vcn_enc, .av1, null, &linux_vcn4));

    const mac_vt = probeCapabilities(.{
        .os_tag = .macos,
        .videotoolbox_available = true,
        .videotoolbox_av1 = false,
    });
    try std.testing.expect(!mac_vt[0].available);
    try std.testing.expect(mac_vt[1].available);
    try std.testing.expect(mac_vt[1].zero_copy_iosurface);
    try std.testing.expect(mac_vt[1].supportsVideo(.prores));
    try std.testing.expectError(Error.BackendUnavailable, selectBackend(.vcn_enc, .h264, null, &mac_vt));
    try std.testing.expectError(Error.UnsupportedCodec, selectBackend(.videotoolbox, .av1, null, &mac_vt));

    // Requesting unavailable HW backend fails closed even via VideoEncoder.init.
    const no_hw = probeCapabilities(.{ .os_tag = .linux });
    try std.testing.expectError(Error.BackendUnavailable, VideoEncoder.init(std.testing.allocator, .{
        .width = 4,
        .height = 4,
        .codec = .hevc,
        .requested_backend = .vcn_enc,
    }, &no_hw));
}

test "Y4M encoder header, multi-frame layout, RGB24/NV12 conversion, and validation" {
    const allocator = std.testing.allocator;
    const caps = probeCapabilities(.{ .os_tag = .macos });

    var enc = try VideoEncoder.init(allocator, .{
        .width = 4,
        .height = 2,
        .fps_num = 30,
        .fps_den = 1,
        .codec = .raw_y4m,
        .pixel_format = .rgb24,
    }, &caps);
    defer enc.deinit();

    // Frame 0: black, Frame 1: white
    const black: [4 * 2 * 3]u8 = @splat(0);
    const white: [4 * 2 * 3]u8 = @splat(255);
    try enc.pushFrame(&black);
    try enc.pushFrame(&white);

    const y4m_bytes = try enc.finishOwned();
    defer allocator.free(y4m_bytes);

    try std.testing.expect(std.mem.startsWith(u8, y4m_bytes, "YUV4MPEG2 W4 H2 F30:1 Ip A0:0 C420jpeg\nFRAME\n"));
    const parsed = try parseY4m(y4m_bytes);
    try std.testing.expectEqual(@as(u32, 4), parsed.cfg.width);
    try std.testing.expectEqual(@as(u32, 2), parsed.cfg.height);
    try std.testing.expectEqual(@as(usize, 2), parsed.frame_count);

    // Frame 0 Y=0, U=128, V=128; Frame 1 Y=255, U=128, V=128.
    const f0 = y4m_bytes[parsed.data_offset + 6 ..][0..12];
    for (f0[0..8]) |y| try std.testing.expectEqual(@as(u8, 0), y);
    for (f0[8..12]) |uv| try std.testing.expectEqual(@as(u8, 128), uv);
    const f1 = y4m_bytes[parsed.data_offset + 6 + 12 + 6 ..][0..12];
    for (f1[0..8]) |y| try std.testing.expectEqual(@as(u8, 255), y);
    for (f1[8..12]) |uv| try std.testing.expectEqual(@as(u8, 128), uv);

    // NV12 deinterleave exactness.
    const nv12 = [_]u8{ 10, 20, 30, 40, 50, 60, 70, 80, 100, 200, 110, 210 };
    var yuv: [12]u8 = undefined;
    try nv12ToYuv420p(&nv12, &yuv, 4, 2);
    try std.testing.expectEqualSlices(u8, &.{ 10, 20, 30, 40, 50, 60, 70, 80, 100, 110, 200, 210 }, &yuv);

    // Odd dimensions rejected.
    try std.testing.expectError(Error.InvalidDimensions, Y4mWriter.init(allocator, .{ .width = 3, .height = 2 }));
    // Truncated Y4M payload rejected.
    try std.testing.expectError(Error.BufferSizeMismatch, parseY4m(y4m_bytes[0 .. y4m_bytes.len - 2]));
}

test "encodeAudioWavAlloc PCM16 and IEEE-F32 header and NaN guard" {
    const allocator = std.testing.allocator;
    const samples = [_]f32{ 0.0, 0.5, -0.5, 1.0 };

    const wav16 = try encodeAudioWavAlloc(allocator, &samples, 48_000, 2, .pcm_s16le_wav);
    defer allocator.free(wav16);
    try std.testing.expectEqualStrings("RIFF", wav16[0..4]);
    try std.testing.expectEqualStrings("WAVE", wav16[8..12]);
    try std.testing.expectEqual(@as(usize, 44 + 8), wav16.len);
    try std.testing.expectEqual(@as(u16, 1), std.mem.readInt(u16, wav16[20..22], .little));
    try std.testing.expectEqual(@as(u16, 16), std.mem.readInt(u16, wav16[34..36], .little));

    const wav32 = try encodeAudioWavAlloc(allocator, &samples, 44_100, 2, .pcm_f32le_wav);
    defer allocator.free(wav32);
    try std.testing.expectEqual(@as(usize, 44 + 16), wav32.len);
    try std.testing.expectEqual(@as(u16, 3), std.mem.readInt(u16, wav32[20..22], .little));
    try std.testing.expectEqual(@as(u16, 32), std.mem.readInt(u16, wav32[34..36], .little));

    const bad = [_]f32{ 0.0, std.math.inf(f32) };
    try std.testing.expectError(Error.NonFiniteSample, encodeAudioWavAlloc(allocator, &bad, 48_000, 2, .pcm_s16le_wav));
    try std.testing.expectError(Error.InvalidAudioFormat, encodeAudioWavAlloc(allocator, &.{}, 48_000, 40_000, .pcm_s16le_wav));
    try std.testing.expectError(Error.InvalidAudioFormat, encodeAudioWavAlloc(allocator, &.{}, 48_000, 20_000, .pcm_f32le_wav));
}
