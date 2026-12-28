//! Canonical zero-dependency RIFF/WAVE writer and header parser (PCM16 & IEEE-F32).

const std = @import("std");

pub const Error = error{
    InvalidWavFormat,
    InvalidWavHeader,
    BufferSizeMismatch,
    NonFiniteSample,
    OutOfMemory,
};

pub const WAVE_FORMAT_PCM: u16 = 1;
pub const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;

pub const SampleFormat = enum {
    pcm16,
    f32,

    pub fn formatTag(self: SampleFormat) u16 {
        return switch (self) {
            .pcm16 => WAVE_FORMAT_PCM,
            .f32 => WAVE_FORMAT_IEEE_FLOAT,
        };
    }

    pub fn bitsPerSample(self: SampleFormat) u16 {
        return switch (self) {
            .pcm16 => 16,
            .f32 => 32,
        };
    }

    pub fn bytesPerSample(self: SampleFormat) usize {
        return switch (self) {
            .pcm16 => 2,
            .f32 => 4,
        };
    }
};

pub const WavInfo = struct {
    format: SampleFormat,
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    num_frames: usize,
    data_offset: usize,
    data_len: usize,

    pub fn dataSlice(self: WavInfo, wav_bytes: []const u8) []const u8 {
        return wav_bytes[self.data_offset .. self.data_offset + self.data_len];
    }
};

/// Writes interleaved `samples` (`[num_frames * channels]`, nominally in `[-1.0, 1.0]`)
/// into a canonical 44-byte-header RIFF/WAVE buffer.
pub fn writeWavAlloc(
    allocator: std.mem.Allocator,
    samples: []const f32,
    sample_rate: u32,
    channels: u16,
    format: SampleFormat,
) Error![]u8 {
    if (sample_rate == 0 or channels == 0) return Error.InvalidWavFormat;
    if (samples.len % channels != 0) return Error.BufferSizeMismatch;

    const bps = format.bytesPerSample();
    const block_align_usize: usize = @as(usize, channels) * bps;
    if (block_align_usize > std.math.maxInt(u16)) return Error.InvalidWavFormat;
    const block_align: u16 = @intCast(block_align_usize);
    const byte_rate: u32 = std.math.mul(u32, sample_rate, block_align) catch return Error.InvalidWavFormat;
    const data_len: usize = std.math.mul(usize, samples.len, bps) catch return Error.InvalidWavFormat;
    if (data_len > std.math.maxInt(u32) - 36) return Error.InvalidWavFormat;

    const total_len = 44 + data_len;
    const out = allocator.alloc(u8, total_len) catch return Error.OutOfMemory;
    errdefer allocator.free(out);

    @memcpy(out[0..4], "RIFF");
    std.mem.writeInt(u32, out[4..8], @intCast(36 + data_len), .little);
    @memcpy(out[8..12], "WAVE");
    @memcpy(out[12..16], "fmt ");
    std.mem.writeInt(u32, out[16..20], 16, .little);
    std.mem.writeInt(u16, out[20..22], format.formatTag(), .little);
    std.mem.writeInt(u16, out[22..24], channels, .little);
    std.mem.writeInt(u32, out[24..28], sample_rate, .little);
    std.mem.writeInt(u32, out[28..32], byte_rate, .little);
    std.mem.writeInt(u16, out[32..34], block_align, .little);
    std.mem.writeInt(u16, out[34..36], format.bitsPerSample(), .little);
    @memcpy(out[36..40], "data");
    std.mem.writeInt(u32, out[40..44], @intCast(data_len), .little);

    switch (format) {
        .pcm16 => {
            for (samples, 0..) |s, i| {
                if (!std.math.isFinite(s)) return Error.NonFiniteSample;
                const clamped = std.math.clamp(s, -1.0, 1.0);
                const q: i16 = @intFromFloat(@round(clamped * 32767.0));
                std.mem.writeInt(i16, out[44 + i * 2 ..][0..2], q, .little);
            }
        },
        .f32 => {
            for (samples, 0..) |s, i| {
                if (!std.math.isFinite(s)) return Error.NonFiniteSample;
                std.mem.writeInt(u32, out[44 + i * 4 ..][0..4], @bitCast(s), .little);
            }
        },
    }

    return out;
}

/// Parses and validates a RIFF/WAVE header, skipping any non-`fmt `/non-`data` metadata chunks.
pub fn parseWav(wav_bytes: []const u8) Error!WavInfo {
    if (wav_bytes.len < 44) return Error.InvalidWavHeader;
    if (!std.mem.eql(u8, wav_bytes[0..4], "RIFF") or !std.mem.eql(u8, wav_bytes[8..12], "WAVE")) {
        return Error.InvalidWavHeader;
    }

    const riff_size = std.mem.readInt(u32, wav_bytes[4..8], .little);
    if (@as(usize, riff_size) + 8 > wav_bytes.len) return Error.InvalidWavHeader;

    var pos: usize = 12;
    const end: usize = @as(usize, riff_size) + 8;

    var fmt_seen = false;
    var format: SampleFormat = .pcm16;
    var sample_rate: u32 = 0;
    var channels: u16 = 0;
    var bits_per_sample: u16 = 0;
    var block_align: u16 = 0;

    var data_offset: usize = 0;
    var data_len: usize = 0;
    var data_seen = false;

    while (pos + 8 <= end) {
        const chunk_id = wav_bytes[pos .. pos + 4];
        const chunk_size: usize = std.mem.readInt(u32, wav_bytes[pos + 4 ..][0..4], .little);
        const payload_start = pos + 8;
        if (payload_start + chunk_size > end) return Error.InvalidWavHeader;

        if (std.mem.eql(u8, chunk_id, "fmt ")) {
            if (chunk_size < 16) return Error.InvalidWavHeader;
            const fmt_tag = std.mem.readInt(u16, wav_bytes[payload_start..][0..2], .little);
            channels = std.mem.readInt(u16, wav_bytes[payload_start + 2 ..][0..2], .little);
            sample_rate = std.mem.readInt(u32, wav_bytes[payload_start + 4 ..][0..4], .little);
            block_align = std.mem.readInt(u16, wav_bytes[payload_start + 12 ..][0..2], .little);
            bits_per_sample = std.mem.readInt(u16, wav_bytes[payload_start + 14 ..][0..2], .little);

            if (channels == 0 or sample_rate == 0 or block_align == 0) return Error.InvalidWavHeader;
            if (fmt_tag == WAVE_FORMAT_PCM and bits_per_sample == 16) {
                format = .pcm16;
            } else if (fmt_tag == WAVE_FORMAT_IEEE_FLOAT and bits_per_sample == 32) {
                format = .f32;
            } else {
                return Error.InvalidWavFormat;
            }
            const expected_align: usize = @as(usize, channels) * format.bytesPerSample();
            if (expected_align > std.math.maxInt(u16) or block_align != expected_align) {
                return Error.InvalidWavHeader;
            }
            fmt_seen = true;
        } else if (std.mem.eql(u8, chunk_id, "data")) {
            data_offset = payload_start;
            data_len = chunk_size;
            data_seen = true;
            if (fmt_seen) break;
        }

        // Chunks are padded to even byte boundaries in RIFF.
        const padded = chunk_size + (chunk_size & 1);
        if (payload_start + padded > end) break;
        pos = payload_start + padded;
    }

    if (!fmt_seen or !data_seen) return Error.InvalidWavHeader;
    if (data_len % block_align != 0) return Error.InvalidWavHeader;

    return .{
        .format = format,
        .sample_rate = sample_rate,
        .channels = channels,
        .bits_per_sample = bits_per_sample,
        .num_frames = data_len / block_align,
        .data_offset = data_offset,
        .data_len = data_len,
    };
}

/// Decodes PCM16 or IEEE-F32 WAV payload bytes into interleaved `f32` samples in `[-1.0, 1.0]`.
pub fn decodeSamplesAlloc(allocator: std.mem.Allocator, wav_bytes: []const u8, info: WavInfo) Error![]f32 {
    const total_samples = std.math.mul(usize, info.num_frames, info.channels) catch return Error.InvalidWavHeader;
    const out = allocator.alloc(f32, total_samples) catch return Error.OutOfMemory;
    const data = info.dataSlice(wav_bytes);
    switch (info.format) {
        .pcm16 => {
            for (0..total_samples) |i| {
                const s = std.mem.readInt(i16, data[i * 2 ..][0..2], .little);
                out[i] = if (s < 0) @as(f32, @floatFromInt(s)) / 32768.0 else @as(f32, @floatFromInt(s)) / 32767.0;
            }
        },
        .f32 => {
            for (0..total_samples) |i| {
                const bits = std.mem.readInt(u32, data[i * 4 ..][0..4], .little);
                out[i] = @bitCast(bits);
            }
        },
    }
    return out;
}

test "PCM16 WAV write and parse round-trip with clipping and NaN guard" {
    const allocator = std.testing.allocator;
    const src = [_]f32{ -1.5, 0.0, 0.5, 1.5, -0.25, 0.25 };
    const wav_bytes = try writeWavAlloc(allocator, &src, 44_100, 2, .pcm16);
    defer allocator.free(wav_bytes);

    const info = try parseWav(wav_bytes);
    try std.testing.expectEqual(SampleFormat.pcm16, info.format);
    try std.testing.expectEqual(@as(u32, 44_100), info.sample_rate);
    try std.testing.expectEqual(@as(u16, 2), info.channels);
    try std.testing.expectEqual(@as(usize, 3), info.num_frames);

    const dec = try decodeSamplesAlloc(allocator, wav_bytes, info);
    defer allocator.free(dec);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), dec[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), dec[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), dec[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), dec[3], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, -0.25), dec[4], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), dec[5], 1e-4);

    const bad_nan = [_]f32{ 0.0, std.math.nan(f32) };
    try std.testing.expectError(Error.NonFiniteSample, writeWavAlloc(allocator, &bad_nan, 44_100, 2, .pcm16));
}

test "IEEE-F32 WAV exact bit round-trip and metadata chunk skipping" {
    const allocator = std.testing.allocator;
    const src = [_]f32{ 0.1234567, -0.7654321, 0.0, 0.99999 };
    const wav_bytes = try writeWavAlloc(allocator, &src, 48_000, 1, .f32);
    defer allocator.free(wav_bytes);

    const info = try parseWav(wav_bytes);
    try std.testing.expectEqual(SampleFormat.f32, info.format);
    try std.testing.expectEqual(@as(usize, 4), info.num_frames);

    const dec = try decodeSamplesAlloc(allocator, wav_bytes, info);
    defer allocator.free(dec);
    try std.testing.expectEqualSlices(f32, &src, dec);

    // Insert an odd-sized JUNK chunk between `fmt ` and `data` to test RIFF padding skip.
    var with_junk = std.ArrayList(u8).empty;
    defer with_junk.deinit(allocator);
    try with_junk.appendSlice(allocator, wav_bytes[0..36]);
    try with_junk.appendSlice(allocator, "JUNK");
    var jsz: [4]u8 = undefined;
    std.mem.writeInt(u32, &jsz, 3, .little);
    try with_junk.appendSlice(allocator, &jsz);
    try with_junk.appendSlice(allocator, "abc\x00");
    try with_junk.appendSlice(allocator, wav_bytes[36..]);
    std.mem.writeInt(u32, with_junk.items[4..8], @intCast(with_junk.items.len - 8), .little);

    const info_j = try parseWav(with_junk.items);
    try std.testing.expectEqual(@as(usize, 4), info_j.num_frames);
    try std.testing.expectEqual(SampleFormat.f32, info_j.format);

    // Reject truncated and bad magic headers.
    try std.testing.expectError(Error.InvalidWavHeader, parseWav(wav_bytes[0..10]));
    var bad_magic: [44]u8 = @splat(0);
    try std.testing.expectError(Error.InvalidWavHeader, parseWav(&bad_magic));
}

test "PCM16 full-scale negative sample (-32768) decodes strictly to -1.0" {
    const allocator = std.testing.allocator;
    const src = [_]f32{0.0};
    const wav_bytes = try writeWavAlloc(allocator, &src, 16_000, 1, .pcm16);
    defer allocator.free(wav_bytes);
    std.mem.writeInt(i16, wav_bytes[44..46], -32768, .little);
    const info = try parseWav(wav_bytes);
    const dec = try decodeSamplesAlloc(allocator, wav_bytes, info);
    defer allocator.free(dec);
    try std.testing.expectEqual(@as(f32, -1.0), dec[0]);
}

test "parseWav rejects overflowing block_align for >32767 PCM16 / >16383 F32 channels" {
    const allocator = std.testing.allocator;
    const src = [_]f32{0.0};
    const pcm = try writeWavAlloc(allocator, &src, 16_000, 1, .pcm16);
    defer allocator.free(pcm);
    std.mem.writeInt(u16, pcm[22..24], 40_000, .little);
    try std.testing.expectError(Error.InvalidWavHeader, parseWav(pcm));

    const f32w = try writeWavAlloc(allocator, &src, 16_000, 1, .f32);
    defer allocator.free(f32w);
    std.mem.writeInt(u16, f32w[22..24], 20_000, .little);
    try std.testing.expectError(Error.InvalidWavHeader, parseWav(f32w));

    try std.testing.expectError(Error.InvalidWavFormat, writeWavAlloc(allocator, &.{}, 16_000, 40_000, .pcm16));
    try std.testing.expectError(Error.InvalidWavFormat, writeWavAlloc(allocator, &.{}, 16_000, 20_000, .f32));
}
