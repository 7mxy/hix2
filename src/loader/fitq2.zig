// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// FITQ 2.0 (sharded safetensors container, `fitq_manifest.json`, `version: 2`,
// `tile_order: "input_major"`, FP32 `s_row`, 15 packed codes `fq0p5..fq6` + `plain8`).
// Reuses `FITQ_K0`/`FITQ_K1`, `ExactDType`, and hex/pow2 helpers from `fitq.zig`.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const abi = @import("abi");
const fitq = @import("fitq.zig");
const fwht_host = @import("fwht_host.zig");
const common = @import("util").common;

const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else struct {};

pub const manifest_filename = "fitq_manifest.json";
pub const expected_tile_order = "input_major";
pub const max_manifest_bytes: usize = 128 << 20;
const max_config_bytes: usize = 64 << 20;
const max_json_depth: usize = 64;
const max_rot_in: u64 = 16384;
const max_rot_out: u64 = 128;

/// Shared odd value-function multipliers (identical to FITQ 1.x).
pub const K0: [4]u32 = fitq.FITQ_K0;
pub const K1: [4]u32 = fitq.FITQ_K1;

pub const Code = enum(u8) {
    fq0p5,
    fq0p75,
    fq1,
    fq1p25,
    fq1p5,
    fq1p75,
    fq2,
    fq2p5,
    fq3,
    fq3p5,
    fq4,
    fq4p5,
    fq5,
    fq5p5,
    fq6,

    /// Parses a FITQ 2.0 packed code name (`fq0p5`..`fq6`); returns null for v1 names or `plain8`.
    pub fn parse(text: []const u8) ?Code {
        return std.meta.stringToEnum(Code, text);
    }

    pub fn name(c: Code) []const u8 {
        return @tagName(c);
    }

    pub fn spec(c: Code) Spec {
        return specs[@backingInt(c)];
    }

    /// True iff `q_max > 127`, requiring `^ 0x80808080` for signed `sdot4` / `WMMA_i8`.
    pub fn xor80ForSdot4(c: Code) bool {
        return c == .fq5 or c == .fq5p5 or c == .fq6;
    }

    pub fn abiCode(c: Code) u32 {
        return abi.HIX2_FITQ_CODE_V2_BASE + @as(u32, @backingInt(c));
    }
};

pub fn abiCodeFor(c: ?Code) u32 {
    return if (c) |code| code.abiCode() else abi.HIX2_FITQ_CODE_V2_PLAIN8;
}

pub const Fam = enum(u8) {
    v16_lin,
    v16_tern,
    u4_v8,
    q2_v8,
    q2,
    q3,
    q4,

    pub fn cmax(f: Fam) u8 {
        return switch (f) {
            .v16_lin => 3,
            .v16_tern => 2,
            .u4_v8 => 15,
            .q2_v8, .q2 => 30,
            .q3 => 45,
            .q4 => 60,
        };
    }
};

/// Constants for one FITQ 2.0 packed trellis code (`quarter_bits = 4 * bpw`, `centre = centre256 / 256`).
pub const Spec = struct {
    quarter_bits: u8,
    V: u8,
    L: u8,
    kS: u8,
    f_bits: u8,
    fam: Fam,
    sc: u8,
    delta: u8,
    centre256: i32,
    unit_bits: u32,
    W: u8,

    pub fn steps(s: Spec) usize {
        return 256 / @as(usize, s.V);
    }

    pub fn coarseWords(s: Spec) usize {
        return (s.steps() * @as(usize, s.kS)) / 32;
    }

    pub fn fineWords(s: Spec) usize {
        return 8 * @as(usize, s.f_bits);
    }

    pub fn centre(s: Spec) f64 {
        return @as(f64, @floatFromInt(s.centre256)) / 256.0;
    }

    pub fn centre32(s: Spec) f32 {
        return @floatCast(s.centre());
    }

    pub fn unit32(s: Spec) f32 {
        return @bitCast(s.unit_bits);
    }

    pub fn unit64(s: Spec) f64 {
        return @floatCast(s.unit32());
    }

    pub fn sdot4ShiftCF32(s: Spec, xor80: bool) f32 {
        if (xor80) {
            return @as(f32, @floatFromInt(32768 - s.centre256)) / 256.0;
        }
        return -@as(f32, @floatFromInt(s.centre256)) / 256.0;
    }
};

const specs = [_]Spec{
    .{ .quarter_bits = 2, .V = 16, .L = 32, .kS = 8, .f_bits = 0, .fam = .v16_lin, .sc = 1, .delta = 0, .centre256 = 384, .unit_bits = 0x3F40BFF2, .W = 4 },
    .{ .quarter_bits = 3, .V = 16, .L = 32, .kS = 12, .f_bits = 0, .fam = .v16_tern, .sc = 1, .delta = 0, .centre256 = 256, .unit_bits = 0x3FA43882, .W = 6 },
    .{ .quarter_bits = 4, .V = 8, .L = 32, .kS = 8, .f_bits = 0, .fam = .u4_v8, .sc = 1, .delta = 0, .centre256 = 1920, .unit_bits = 0x3E56958A, .W = 8 },
    .{ .quarter_bits = 5, .V = 8, .L = 32, .kS = 10, .f_bits = 0, .fam = .q2_v8, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E18AD25, .W = 10 },
    .{ .quarter_bits = 6, .V = 8, .L = 32, .kS = 12, .f_bits = 0, .fam = .q2_v8, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E19EED5, .W = 12 },
    .{ .quarter_bits = 7, .V = 4, .L = 32, .kS = 7, .f_bits = 0, .fam = .q2, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E24ED9B, .W = 14 },
    .{ .quarter_bits = 8, .V = 4, .L = 32, .kS = 8, .f_bits = 0, .fam = .q3, .sc = 1, .delta = 0, .centre256 = 5760, .unit_bits = 0x3E004030, .W = 16 },
    .{ .quarter_bits = 10, .V = 4, .L = 32, .kS = 10, .f_bits = 0, .fam = .q3, .sc = 1, .delta = 0, .centre256 = 5760, .unit_bits = 0x3E05617A, .W = 20 },
    .{ .quarter_bits = 12, .V = 4, .L = 32, .kS = 8, .f_bits = 1, .fam = .q2, .sc = 1, .delta = 8, .centre256 = 4864, .unit_bits = 0x3E18A01C, .W = 24 },
    .{ .quarter_bits = 14, .V = 4, .L = 24, .kS = 6, .f_bits = 2, .fam = .q2, .sc = 1, .delta = 4, .centre256 = 5376, .unit_bits = 0x3E14F4B8, .W = 28 },
    .{ .quarter_bits = 16, .V = 4, .L = 32, .kS = 8, .f_bits = 2, .fam = .q3, .sc = 1, .delta = 4, .centre256 = 7296, .unit_bits = 0x3DF62ACF, .W = 32 },
    .{ .quarter_bits = 18, .V = 4, .L = 32, .kS = 10, .f_bits = 2, .fam = .q3, .sc = 1, .delta = 4, .centre256 = 7296, .unit_bits = 0x3DFCE181, .W = 36 },
    .{ .quarter_bits = 20, .V = 4, .L = 32, .kS = 8, .f_bits = 3, .fam = .q3, .sc = 4, .delta = 7, .centre256 = 29312, .unit_bits = 0x3D073D59, .W = 40 },
    .{ .quarter_bits = 22, .V = 4, .L = 24, .kS = 6, .f_bits = 4, .fam = .q3, .sc = 3, .delta = 4, .centre256 = 24960, .unit_bits = 0x3D1DDC2B, .W = 44 },
    .{ .quarter_bits = 24, .V = 4, .L = 32, .kS = 8, .f_bits = 4, .fam = .q4, .sc = 3, .delta = 4, .centre256 = 30720, .unit_bits = 0x3D116618, .W = 48 },
};

/// True if `text` is a FITQ 1.0 code name (`t2`..`t6`), unconditionally illegal in FITQ 2.0.
pub fn isV1ForbiddenName(text: []const u8) bool {
    const forbidden = [_][]const u8{ "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6" };
    for (forbidden) |f| if (std.mem.eql(u8, text, f)) return true;
    return false;
}

/// True iff `bits` is an IEEE 754 binary32 finite normal positive value (`>= 2^-126`).
pub fn isNormalPositiveF32(bits: u32) bool {
    return bits >= 0x0080_0000 and bits < 0x7F80_0000;
}

inline fn wordAt(bytes: []const u8, i: usize) u32 {
    return std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
}

inline fn nib(u: u32) u32 {
    return (u & 0x0F0F0F0F) +% ((u >> 4) & 0x0F0F0F0F);
}

inline fn fineWord(wf: []const u8, t: usize, comptime f_bits: u8) u32 {
    return switch (f_bits) {
        0 => 0,
        1 => (wordAt(wf, t >> 3) >> @intCast(t & 7)) & 0x01010101,
        2 => (wordAt(wf, t >> 2) >> @intCast(2 * (t & 3))) & 0x03030303,
        3 => blk: {
            const g = t >> 3;
            const s = t & 7;
            const w0 = wordAt(wf, 3 * g);
            const w1 = wordAt(wf, 3 * g + 1);
            const w2 = if (s >= 4) wordAt(wf, 3 * g + 2) else 0;
            break :blk switch (s) {
                0 => w0 & 0x07070707,
                1 => (w0 >> 3) & 0x07070707,
                2 => w1 & 0x07070707,
                3 => (w1 >> 3) & 0x07070707,
                4 => w2 & 0x07070707,
                5 => (w2 >> 3) & 0x07070707,
                6 => ((w0 >> 6) & 0x03030303) | ((w1 >> 4) & 0x04040404),
                else => ((w1 >> 7) & 0x01010101) | ((w2 >> 5) & 0x06060606),
            };
        },
        4 => (wordAt(wf, t >> 1) >> @intCast(4 * (t & 1))) & 0x0F0F0F0F,
        else => unreachable,
    };
}

/// Decodes one 16x16 FITQ 2.0 tile (`4 * W` little-endian bytes) to 256 u8 codes in row-major tile order.
pub fn decodeTile(c: Code, tile_bytes: []const u8, q: *[256]u8) void {
    switch (c) {
        inline else => |code| decodeTileComptime(code, tile_bytes, q),
    }
}

fn decodeTileComptime(comptime c: Code, tile_bytes: []const u8, q: *[256]u8) void {
    decodeRingComptime(c, 256, tile_bytes, q);
}

inline fn decodeRingComptime(comptime c: Code, n_values: usize, bytes: []const u8, q: []u8) void {
    const s = comptime c.spec();
    const n_steps = n_values / s.V;
    const coarse_bits = n_steps * s.kS;
    const w_c = (coarse_bits + 31) / 32;
    const mask_l: u64 = if (s.L == 32) 0xFFFF_FFFF else (@as(u64, 1) << s.L) - 1;
    const wf = bytes[4 * w_c ..];
    var coarse: [32]u32 = undefined;
    if (coarse_bits % 32 != 0) {
        for (coarse[0..w_c], 0..) |*word, i| word.* = wordAt(bytes, i);
    }

    for (0..n_steps) |t| {
        const e = (t + 1) * @as(usize, s.kS);
        const x: u32 = if (coarse_bits % 32 == 0) blk: {
            const w = (e - 1) >> 5;
            const p_w = wordAt(bytes, (w + w_c - 1) % w_c);
            const c_w = wordAt(bytes, w);
            const shift: u6 = @intCast(32 * (w + 1) - e);
            break :blk @intCast((((@as(u64, p_w) << 32) | @as(u64, c_w)) >> shift) & mask_l);
        } else fitq.window(coarse[0..w_c], coarse_bits, @intCast(e), s.L);
        const phase = t & 3;
        const a = x *% K0[phase];
        const b = x *% K1[phase];

        switch (comptime s.fam) {
            .q2, .q3, .q4 => {
                const cv: u32 = switch (comptime s.fam) {
                    .q2 => nib(a),
                    .q3 => nib(a) +% (b & 0x0F0F0F0F),
                    .q4 => nib(a) +% nib(b),
                    else => unreachable,
                };
                const fv = fineWord(wf, t, s.f_bits);
                const r = @as(u32, s.sc) *% cv +% @as(u32, s.delta) *% fv;
                inline for (0..4) |ei| q[4 * t + ei] = @truncate(r >> (8 * ei));
            },
            .u4_v8, .q2_v8 => {
                const ws = if (comptime s.fam == .u4_v8)
                    [2]u32{ a & 0x0F0F0F0F, (a >> 4) & 0x0F0F0F0F }
                else
                    [2]u32{ nib(a), nib(b) };
                inline for (0..2) |qi| {
                    const r = @as(u32, s.sc) *% ws[qi];
                    inline for (0..4) |ei| q[8 * t + 4 * qi + ei] = @truncate(r >> (8 * ei));
                }
            },
            .v16_lin, .v16_tern => {
                const src = if (comptime s.fam == .v16_tern) a -% ((a >> 1) & 0x55555555) else a;
                inline for (0..4) |qi| {
                    const r = @as(u32, s.sc) *% ((src >> (2 * qi)) & 0x03030303);
                    inline for (0..4) |ei| q[16 * t + 4 * qi + ei] = @truncate(r >> (8 * ei));
                }
            },
        }
    }
}

pub fn packedRowWords(s: Spec, width: usize) Refusal!usize {
    if (width == 0 or width % (if (s.V == 16) @as(usize, 64) else 32) != 0) return error.BadShape;
    const tail_steps = (width % 256) / s.V;
    if (tail_steps != 0 and (tail_steps % 4 != 0 or tail_steps * s.kS < s.L)) return error.BadShape;
    // The supported split codes all have V=4, so a 32-value multiple fills their fine-word groups.
    const tail_words = (tail_steps * s.kS + 31) / 32 + tail_steps * s.f_bits / 8;
    return (width / 256) * s.W + tail_words;
}

fn packedRowPaddingIsZero(s: Spec, width: usize, bytes: []const u8) bool {
    const tail_bits = (width % 256) / s.V * s.kS;
    const pad = (32 - tail_bits % 32) % 32;
    if (pad == 0) return true;
    const last_coarse_word = (width / 256) * s.W + tail_bits / 32;
    return wordAt(bytes, last_coarse_word) & ((@as(u32, 1) << @intCast(pad)) - 1) == 0;
}

fn isPositiveF16(bits: u16) bool {
    return bits != 0 and bits < 0x7c00;
}

/// Decode a table row from its little-endian stream and FP16 scale, without rotation.
pub fn decodePackedRow(code: Code, unit: f32, bytes: []const u8, scale_bits: u16, out: []f32) Refusal!void {
    const s = code.spec();
    if (bytes.len != 4 * try packedRowWords(s, out.len)) return error.BadPartSize;
    if (!isPositiveF16(scale_bits)) return error.BadRowScale;
    if (!packedRowPaddingIsZero(s, out.len, bytes)) return error.BadPadBits;
    const scale: f32 = @as(f16, @bitCast(scale_bits));
    const piece_bytes = 4 * @as(usize, s.W);
    var q: [256]u8 = undefined;
    const full_pieces = out.len / 256;
    for (0..full_pieces) |piece| {
        decodeTile(code, bytes[piece * piece_bytes ..][0..piece_bytes], &q);
        for (out[piece * 256 ..][0..256], q) |*dst, value| dst.* = weight(s, value, unit, scale);
    }
    const tail = out[full_pieces * 256 ..];
    if (tail.len != 0) {
        switch (code) {
            inline else => |c| decodeRingComptime(c, tail.len, bytes[full_pieces * piece_bytes ..], q[0..tail.len]),
        }
        for (tail, q[0..tail.len]) |*dst, value| dst.* = weight(s, value, unit, scale);
    }
}

test "FITQ 2.0 packedrow Engram record and row selection" {
    const t = std.testing;
    const text =
        \\{"code":"fq6","effort":"1x","kind":"packedrow","layer":1,"parts":{"scale":"engram.scales","streams":"engram.streams"},"role":"table","shape":[2,256],"shard":0,"unit":0.0354977548122406}
    ;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const node = try parseJson(a, text);
    const parsed = try parseRecordV2(a, "engram", node, node, 1, null);
    var rec = parsed.rec;
    try t.expectEqual(Kind.packedrow, rec.kind);
    const spec = rec.code2.?.spec();
    try t.expectEqual(@as(usize, 48), try packedRowWords(spec, rec.shape[1]));
    var scale = ShardEntry{ .dtype = .F16, .rank = 1, .shape = .{ 2, 0, 0, 0, 0, 0, 0, 0 }, .begin = 0, .end = 4 };
    try checkPartEntry(&rec, "scale", scale, null);
    scale.dtype = .F32;
    try t.expectError(error.BadPartSize, checkPartEntry(&rec, "scale", scale, null));
    var streams = ShardEntry{ .dtype = .U32, .rank = 2, .shape = .{ 2, 48, 0, 0, 0, 0, 0, 0 }, .begin = 4, .end = 388 };
    try checkPartEntry(&rec, "streams", streams, null);
    streams.shape[1] = 47;
    try t.expectError(error.BadPartSize, checkPartEntry(&rec, "streams", streams, null));
    var data: [384]u8 = @splat(0);
    for (data[0..192], 0..) |*b, i| b.* = @intCast((i * 13 + 7) & 0xff);
    for (data[192..384], 0..) |*b, i| b.* = @intCast((i * 37 + 91) & 0xff);
    rec.parts = .{ .streams = &data, .scale = &.{ 0x00, 0x3c, 0x00, 0x40 } };
    var out0: [256]f32 = undefined;
    var ref0: [256]f32 = undefined;
    try rec.decodeTableRow(0, &out0);
    try decodePackedRow(.fq6, rec.unit32(), data[0..192], 0x3c00, &ref0);
    try t.expectEqualSlices(f32, &ref0, &out0);
    var out1: [256]f32 = undefined;
    var ref1: [256]f32 = undefined;
    try rec.decodeTableRow(1, &out1);
    try decodePackedRow(.fq6, rec.unit32(), data[192..384], 0x4000, &ref1);
    try t.expectEqualSlices(f32, &ref1, &out1);
    try t.expect(!std.mem.eql(f32, &out0, &out1));
    try t.expectError(error.BadShape, rec.decodeTableRow(2, &out1));
    try t.expectError(error.BadRowScale, decodePackedRow(.fq6, rec.unit32(), data[0..192], 0, &out1));
}

test "FITQ 2.0 packedrow tail wraps around the unpadded coarse ring" {
    const t = std.testing;
    const pattern = [_]u8{ 0x61, 0x43, 0x97, 0xd5, 0xba };
    var full: [40]u8 = undefined;
    for (0..8) |repeat| {
        // Words are serialized little-endian, bits inside a word run from MSB to LSB.
        for (pattern, 0..) |byte, i| full[(repeat * pattern.len + i) ^ 3] = byte;
    }
    var tail = [_]u8{ 0xd5, 0x97, 0x43, 0x61, 0, 0, 0, 0xba };
    var codes: [256]u8 = undefined;
    decodeTile(.fq1p25, &full, &codes);
    var row: [32]f32 = undefined;
    const spec = Code.fq1p25.spec();
    try decodePackedRow(.fq1p25, spec.unit32(), &tail, 0x3c00, &row);
    for (row, codes[0..32]) |value, code| try t.expectEqual(weight(spec, code, spec.unit32(), 1), value);
    tail[4] = 1;
    try t.expectError(error.BadPadBits, decodePackedRow(.fq1p25, spec.unit32(), &tail, 0x3c00, &row));
    try t.expectError(error.BadShape, packedRowWords(Code.fq0p5.spec(), 32));
}

test "decodeMatrixOriginalFastF32 matches decodeMatrixOriginal within FP32 tolerance" {
    const t = std.testing;
    const alloc = t.allocator;
    const n: usize = 128;
    const k: usize = 128;
    const s = Code.fq6.spec();
    const tile_bytes = @as(usize, s.W) * 4;
    const streams = try alloc.alloc(u8, (k / 16) * (n / 16) * tile_bytes);
    defer alloc.free(streams);
    var seed: u32 = 0x12345678;
    for (streams) |*b| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        b.* = @truncate(seed);
    }
    const s_row = try alloc.alloc(u8, n * 4);
    defer alloc.free(s_row);
    for (0..n) |r| {
        const sr: f32 = 0.05 + @as(f32, @floatFromInt(r % 7)) * 0.01;
        std.mem.writeInt(u32, s_row[r * 4 ..][0..4], @bitCast(sr), .little);
    }
    const sign_in: [k / 8]u8 = @splat(0x5a);
    const sign_out: [n / 8]u8 = @splat(0xa5);

    const ref = try alloc.alloc(f32, n * k);
    defer alloc.free(ref);
    const scr = try alloc.alloc(f64, n * k);
    defer alloc.free(scr);
    const fast = try alloc.alloc(f32, n * k);
    defer alloc.free(fast);

    decodeMatrixOriginal(.fq6, streams, s_row, &sign_in, &sign_out, n, k, 128, 128, s.unit32(), ref, scr);
    decodeMatrixOriginalFastF32(.fq6, streams, s_row, &sign_in, &sign_out, n, k, 128, 128, s.unit32(), fast);

    var max_err: f32 = 0.0;
    for (ref, fast) |a, b| max_err = @max(max_err, @abs(a - b));
    try t.expect(max_err < 1e-5);
}

test "decodeMatrixOriginalFastF32 avoids overflow before FWHT normalization" {
    const t = std.testing;
    const alloc = t.allocator;
    const s_row_val: f32 = std.math.ldexp(@as(f32, 1.0), 120);

    // Input rotation: plain8 [1, 256], byte=129 (+1), s_row=2^120, rot_in=256, rot_out=1.
    {
        const n: usize = 1;
        const k: usize = 256;
        const plain: [n * k]u8 = @splat(129);
        var s_row: [n * 4]u8 = undefined;
        std.mem.writeInt(u32, s_row[0..4], @bitCast(s_row_val), .little);
        const sign_in: [k / 8]u8 = @splat(0);
        const sign_out: [1]u8 = @splat(0);

        const ref = try alloc.alloc(f32, n * k);
        defer alloc.free(ref);
        const scr = try alloc.alloc(f64, n * k);
        defer alloc.free(scr);
        const fast = try alloc.alloc(f32, n * k);
        defer alloc.free(fast);

        decodeMatrixOriginal(null, &plain, &s_row, &sign_in, &sign_out, n, k, 256, 1, 1.0, ref, scr);
        decodeMatrixOriginalFastF32(null, &plain, &s_row, &sign_in, &sign_out, n, k, 256, 1, 1.0, fast);

        for (ref, fast) |a, b| {
            try t.expect(std.math.isFinite(a));
            try t.expect(std.math.isFinite(b));
            try t.expectEqual(a, b);
        }
    }

    // Output rotation: plain8 [256, 1], byte=129 (+1), s_row=2^120, rot_in=1, rot_out=256.
    {
        const n: usize = 256;
        const k: usize = 1;
        const plain: [n * k]u8 = @splat(129);
        var s_row: [n * 4]u8 = undefined;
        for (0..n) |r| std.mem.writeInt(u32, s_row[r * 4 ..][0..4], @bitCast(s_row_val), .little);
        const sign_in: [1]u8 = @splat(0);
        const sign_out: [n / 8]u8 = @splat(0);

        const ref = try alloc.alloc(f32, n * k);
        defer alloc.free(ref);
        const scr = try alloc.alloc(f64, n * k);
        defer alloc.free(scr);
        const fast = try alloc.alloc(f32, n * k);
        defer alloc.free(fast);

        decodeMatrixOriginal(null, &plain, &s_row, &sign_in, &sign_out, n, k, 1, 256, 1.0, ref, scr);
        decodeMatrixOriginalFastF32(null, &plain, &s_row, &sign_in, &sign_out, n, k, 1, 256, 1.0, fast);

        for (ref, fast) |a, b| {
            try t.expect(std.math.isFinite(a));
            try t.expect(std.math.isFinite(b));
            try t.expectEqual(a, b);
        }
    }
}

/// Centered integer times FP32 unit, left-to-right FP32 arithmetic.
pub fn unitValue(s: Spec, q: u8, unit: f32) f32 {
    return (@as(f32, @floatFromInt(q)) - s.centre32()) * unit;
}

/// Rotated-basis FP32 weight: `(((f32(q) - centre) * unit) * s_row)`.
pub fn weight(s: Spec, q: u8, unit: f32, s_row: f32) f32 {
    return unitValue(s, q, unit) * s_row;
}

/// Rotated-basis FP32 weight for `plain8`: `s_row * (f32(u) - 128.0)`.
pub fn plain8Weight(u: u8, s_row: f32) f32 {
    return s_row * (@as(f32, @floatFromInt(u)) - 128.0);
}

/// Sign bit `i` from an LSB-first u32 sign stream: `1` means multiply by `-1`.
pub const signBit = fwht_host.signBitFromBytes;

/// Decodes a FITQ 2.0 matrix (non-null `c`: input-major `[K/16, N/16, W]`; null: `plain8` `[N, K]`) to `[N, K]`.
pub fn decodeMatrixRotated(
    c: ?Code,
    streams_or_u8: []const u8,
    s_row_f32: []const u8,
    n: usize,
    k: usize,
    unit: f32,
    out_nk: []f32,
) void {
    std.debug.assert(s_row_f32.len >= n * 4 and out_nk.len >= n * k);
    if (c) |code| {
        std.debug.assert(n % 16 == 0 and k % 16 == 0);
        const s = code.spec();
        const tn = n / 16;
        const tk = k / 16;
        const tile_bytes = @as(usize, s.W) * 4;
        std.debug.assert(streams_or_u8.len >= tk * tn * tile_bytes);
        var tile: [256]u8 = undefined;
        for (0..tk) |tki| {
            for (0..tn) |tni| {
                const off = (tki * tn + tni) * tile_bytes;
                decodeTile(code, streams_or_u8[off..][0..tile_bytes], &tile);
                for (0..16) |r| {
                    const row = 16 * tni + r;
                    const sr: f32 = @bitCast(wordAt(s_row_f32, row));
                    const dst = out_nk[row * k + 16 * tki ..][0..16];
                    const src = tile[16 * r ..][0..16];
                    for (dst, src) |*o, qv| o.* = weight(s, qv, unit, sr);
                }
            }
        }
    } else {
        std.debug.assert(streams_or_u8.len >= n * k);
        for (0..n) |row| {
            const sr: f32 = @bitCast(wordAt(s_row_f32, row));
            const dst = out_nk[row * k ..][0..k];
            const src = streams_or_u8[row * k ..][0..k];
            for (dst, src) |*o, uv| o.* = plain8Weight(uv, sr);
        }
    }
}

/// Orthonormal Sylvester FWHT on one block of length `b` at element `stride`, in FP64.
pub const hadamardF64 = fwht_host.fwhtStridedDivInplaceF64;

/// Decodes a FITQ 2.0 matrix to original basis `[N, K]`: rotated FP32, FP64 FWHT + signs, single FP32 round.
pub fn decodeMatrixOriginal(
    c: ?Code,
    streams_or_u8: []const u8,
    s_row_f32: []const u8,
    sign_in_bits: []const u8,
    out_signs_bits: []const u8,
    n: usize,
    k: usize,
    rot_in: usize,
    rot_out: usize,
    unit: f32,
    out_nk: []f32,
    scratch_f64: []f64,
) void {
    std.debug.assert(scratch_f64.len >= n * k);
    decodeMatrixRotated(c, streams_or_u8, s_row_f32, n, k, unit, out_nk);
    const x = scratch_f64[0 .. n * k];
    for (x, out_nk[0 .. n * k]) |*d, s| d.* = s;
    if (rot_in > 1) {
        for (0..n) |i| {
            const row = x[i * k ..][0..k];
            var j: usize = 0;
            while (j < k) : (j += rot_in) hadamardF64(row[j..], rot_in, 1);
            for (row, 0..) |*v, col| if (signBit(sign_in_bits, col) == 1) {
                v.* *= -1.0;
            };
        }
    }
    if (rot_out > 1) {
        var i: usize = 0;
        while (i < n) : (i += rot_out) {
            for (0..k) |col| hadamardF64(x[i * k + col ..], rot_out, k);
        }
        for (0..n) |row| if (signBit(out_signs_bits, row) == 1) {
            for (x[row * k ..][0..k]) |*v| v.* *= -1.0;
        };
    }
    for (out_nk[0 .. n * k], x) |*o, v| o.* = @floatCast(v);
}

fn fwhtNeedsSafeRange(x: []const f32, b: usize) bool {
    const limit: f32 = std.math.floatMax(f32) / (@as(f32, @floatFromInt(b)) * 2.0);
    for (x) |v| {
        if (!(@abs(v) <= limit)) return true;
    }
    return false;
}

fn fwhtInplaceF64(x: []f64) void {
    const b = x.len;
    var h: usize = 1;
    while (h < b) : (h <<= 1) {
        var i: usize = 0;
        while (i < b) : (i += h << 1) {
            for (0..h) |j| {
                const a = x[i + j];
                const c = x[i + j + h];
                x[i + j] = a + c;
                x[i + j + h] = a - c;
            }
        }
    }
    const inv: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(b)));
    for (x) |*v| v.* *= inv;
}

fn fwhtInplaceF32(x: []f32) void {
    const b = x.len;
    if (fwhtNeedsSafeRange(x, b)) {
        if (b <= 512) {
            var d: [512]f64 = undefined;
            for (x, 0..) |v, idx| d[idx] = @floatCast(v);
            fwhtInplaceF64(d[0..b]);
            for (x, 0..) |*v, idx| v.* = @floatCast(d[idx]);
            return;
        }
        const scale_down: f32 = 1.0 / @as(f32, @floatFromInt(b));
        const scale_up: f32 = @sqrt(@as(f32, @floatFromInt(b)));
        for (x) |*v| v.* *= scale_down;
        var h: usize = 1;
        while (h < b) : (h <<= 1) {
            var i: usize = 0;
            while (i < b) : (i += h << 1) {
                for (0..h) |j| {
                    const a = x[i + j];
                    const c = x[i + j + h];
                    x[i + j] = a + c;
                    x[i + j + h] = a - c;
                }
            }
        }
        for (x) |*v| v.* *= scale_up;
        return;
    }
    var h: usize = 1;
    while (h < b) : (h <<= 1) {
        var i: usize = 0;
        while (i < b) : (i += h << 1) {
            for (0..h) |j| {
                const a = x[i + j];
                const c = x[i + j + h];
                x[i + j] = a + c;
                x[i + j + h] = a - c;
            }
        }
    }
    const inv: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(b)));
    for (x) |*v| v.* *= inv;
}

/// Decodes rows `[row_start .. row_start + row_count)` of a row-independent
/// (`rot_out <= 1`) FITQ 2.0 matrix into original-basis FP32 `[row_count, k]`.
/// For packed matrices `row_start` and `row_count` must be multiples of 16.
pub fn decodeMatrixRowsOriginalF32(
    c: ?Code,
    streams_or_u8: []const u8,
    s_row_f32: []const u8,
    sign_in_bits: []const u8,
    n: usize,
    k: usize,
    rot_in: usize,
    unit: f32,
    row_start: usize,
    row_count: usize,
    out_rk: []f32,
) void {
    std.debug.assert(row_start + row_count <= n);
    std.debug.assert(s_row_f32.len >= n * 4 and out_rk.len >= row_count * k);
    if (c) |code| {
        std.debug.assert(n % 16 == 0 and k % 16 == 0 and row_start % 16 == 0 and row_count % 16 == 0);
        const s = code.spec();
        const tn = n / 16;
        const tk = k / 16;
        const tni_start = row_start / 16;
        const tni_cnt = row_count / 16;
        const tile_bytes = @as(usize, s.W) * 4;
        std.debug.assert(streams_or_u8.len >= tk * tn * tile_bytes);
        var tile: [256]u8 = undefined;
        for (0..tk) |tki| {
            for (0..tni_cnt) |dr| {
                const tni = tni_start + dr;
                const off = (tki * tn + tni) * tile_bytes;
                decodeTile(code, streams_or_u8[off..][0..tile_bytes], &tile);
                for (0..16) |r| {
                    const row_abs = 16 * tni + r;
                    const row_loc = 16 * dr + r;
                    const sr: f32 = @bitCast(wordAt(s_row_f32, row_abs));
                    const dst = out_rk[row_loc * k + 16 * tki ..][0..16];
                    const src = tile[16 * r ..][0..16];
                    for (dst, src) |*o, qv| o.* = weight(s, qv, unit, sr);
                }
            }
        }
    } else {
        std.debug.assert(streams_or_u8.len >= n * k);
        for (0..row_count) |dr| {
            const row_abs = row_start + dr;
            const sr: f32 = @bitCast(wordAt(s_row_f32, row_abs));
            const dst = out_rk[dr * k ..][0..k];
            const src = streams_or_u8[row_abs * k ..][0..k];
            for (dst, src) |*o, uv| o.* = plain8Weight(uv, sr);
        }
    }
    if (rot_in > 1) {
        for (0..row_count) |i| {
            const row = out_rk[i * k ..][0..k];
            var j: usize = 0;
            while (j < k) : (j += rot_in) fwhtInplaceF32(row[j..][0..rot_in]);
            for (row, 0..) |*v, col| {
                if (signBit(sign_in_bits, col) == 1) v.* = -v.*;
            }
        }
    }
}

/// Fast L1-friendly FP32 inverse-rotation decoder for load-time requantization (e.g. MTP W8).
/// Avoids allocating an `n * k * 8` byte FP64 scratch buffer and blocks column-wise `rot_out`
/// FWHT into contiguous 16-column tiles to prevent cache/TLB thrashing.
pub fn decodeMatrixOriginalFastF32(
    c: ?Code,
    streams_or_u8: []const u8,
    s_row_f32: []const u8,
    sign_in_bits: []const u8,
    out_signs_bits: []const u8,
    n: usize,
    k: usize,
    rot_in: usize,
    rot_out: usize,
    unit: f32,
    out_nk: []f32,
) void {
    decodeMatrixRotated(c, streams_or_u8, s_row_f32, n, k, unit, out_nk);
    const x = out_nk[0 .. n * k];
    if (rot_in > 1) {
        for (0..n) |i| {
            const row = x[i * k ..][0..k];
            var j: usize = 0;
            while (j < k) : (j += rot_in) fwhtInplaceF32(row[j..][0..rot_in]);
            for (row, 0..) |*v, col| {
                if (signBit(sign_in_bits, col) == 1) v.* = -v.*;
            }
        }
    }
    if (rot_out > 1) {
        const TILE_C: usize = 16;
        const inv_out: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(rot_out)));
        const out_limit: f32 = std.math.floatMax(f32) / (@as(f32, @floatFromInt(rot_out)) * 2.0);
        if (rot_out <= 512) {
            var tmp: [512 * TILE_C]f32 = undefined;
            var i: usize = 0;
            while (i < n) : (i += rot_out) {
                var c0: usize = 0;
                while (c0 < k) : (c0 += TILE_C) {
                    const cw = @min(TILE_C, k - c0);
                    var extreme = false;
                    for (0..rot_out) |r| {
                        const src = x[(i + r) * k + c0 ..][0..cw];
                        const dst = tmp[r * TILE_C ..][0..cw];
                        @memcpy(dst, src);
                        if (!extreme) {
                            for (src) |v| {
                                if (!(@abs(v) <= out_limit)) {
                                    extreme = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (extreme) {
                        var d_col: [512]f64 = undefined;
                        for (0..cw) |cc| {
                            for (0..rot_out) |r| d_col[r] = @floatCast(tmp[r * TILE_C + cc]);
                            fwhtInplaceF64(d_col[0..rot_out]);
                            for (0..rot_out) |r| {
                                const neg = (signBit(out_signs_bits, i + r) == 1);
                                const val: f32 = @floatCast(d_col[r]);
                                x[(i + r) * k + c0 + cc] = if (neg) -val else val;
                            }
                        }
                        continue;
                    }
                    var h: usize = 1;
                    while (h < rot_out) : (h <<= 1) {
                        var bi: usize = 0;
                        while (bi < rot_out) : (bi += h << 1) {
                            for (0..h) |bj| {
                                const p0 = tmp[(bi + bj) * TILE_C ..][0..cw];
                                const p1 = tmp[(bi + bj + h) * TILE_C ..][0..cw];
                                for (0..cw) |cc| {
                                    const a = p0[cc];
                                    const b = p1[cc];
                                    p0[cc] = a + b;
                                    p1[cc] = a - b;
                                }
                            }
                        }
                    }
                    for (0..rot_out) |r| {
                        const dst = x[(i + r) * k + c0 ..][0..cw];
                        const src = tmp[r * TILE_C ..][0..cw];
                        const neg = (signBit(out_signs_bits, i + r) == 1);
                        const sc: f32 = if (neg) -inv_out else inv_out;
                        for (dst, src) |*d, s| d.* = s * sc;
                    }
                }
            }
        } else {
            const scale_down: f32 = 1.0 / @as(f32, @floatFromInt(rot_out));
            const scale_up: f32 = @sqrt(@as(f32, @floatFromInt(rot_out)));
            var i: usize = 0;
            while (i < n) : (i += rot_out) {
                for (0..k) |col| {
                    var extreme = false;
                    for (0..rot_out) |r| {
                        if (!(@abs(x[(i + r) * k + col]) <= out_limit)) {
                            extreme = true;
                            break;
                        }
                    }
                    if (extreme) {
                        for (0..rot_out) |r| x[(i + r) * k + col] *= scale_down;
                    }
                    var h: usize = 1;
                    while (h < rot_out) : (h <<= 1) {
                        var bi: usize = 0;
                        while (bi < rot_out) : (bi += h << 1) {
                            for (0..h) |bj| {
                                const ia = (i + bi + bj) * k + col;
                                const ib = (i + bi + bj + h) * k + col;
                                const a = x[ia];
                                const b = x[ib];
                                x[ia] = a + b;
                                x[ib] = a - b;
                            }
                        }
                    }
                    const sc = if (extreme) scale_up else inv_out;
                    for (0..rot_out) |r| x[(i + r) * k + col] *= sc;
                }
            }
            for (0..n) |row| {
                if (signBit(out_signs_bits, row) == 1) {
                    for (x[row * k ..][0..k]) |*v| v.* = -v.*;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Canonical JSON parser (exact byte spans + duplicate-key rejection)
// ---------------------------------------------------------------------------

pub const Why = struct {
    buf: [512]u8 = undefined,
    len: usize = 0,

    pub fn text(self: *const Why) []const u8 {
        return self.buf[0..self.len];
    }
};

pub const Refusal = error{
    BadJson,
    BadTopLevel,
    BadFormatName,
    BadVersion,
    BadSnapshot,
    BadTileOrder,
    BadShards,
    BadFieldType,
    BadRecordKeys,
    UnknownRecordKey,
    BadShape,
    BadParts,
    UnknownPart,
    BadPartSize,
    BadCode,
    UnknownCode,
    BadCodeConstant,
    BadUnit,
    BadRotation,
    BadSignRef,
    BadDType,
    UnknownKind,
    BadPadBits,
    EmptyTensors,
    MissingIntegrity,
    BadTensorHashes,
    SignatureMismatch,
    WeightsMismatch,
    ShardHashMismatch,
    TensorHashMismatch,
    BadRowScale,
    BadSignBits,
    BadBool,
    BadQuantConfig,
    UnsupportedFeature,
    AmbiguousFolder,
    NotRegularFile,
    MissingManifest,
    BadHeaderLength,
    BadNames,
    KeyOrder,
};

fn refuse(why: ?*Why, err: Refusal, comptime fmt: []const u8, args: anytype) Refusal {
    if (why) |w| {
        w.len = if (std.fmt.bufPrint(&w.buf, fmt, args)) |s| s.len else |_| w.buf.len;
    }
    return err;
}

const JsonMember = struct {
    at: usize,
    key: []const u8,
    node: JsonNode,
};

const JsonValue = union(enum) {
    null,
    bool: bool,
    int: []const u8,
    real: f64,
    string: []const u8,
    array: []const JsonNode,
    object: []const JsonMember,
};

pub const JsonNode = struct {
    begin: usize,
    end: usize,
    v: JsonValue,

    pub fn object(self: JsonNode) ?[]const JsonMember {
        return switch (self.v) {
            .object => |m| m,
            else => null,
        };
    }

    pub fn array(self: JsonNode) ?[]const JsonNode {
        return switch (self.v) {
            .array => |a| a,
            else => null,
        };
    }

    pub fn string(self: JsonNode) ?[]const u8 {
        return switch (self.v) {
            .string => |s| s,
            else => null,
        };
    }

    pub fn uint(self: JsonNode) ?u64 {
        return switch (self.v) {
            .int => |raw| if (raw.len == 0 or raw[0] == '-') null else std.fmt.parseInt(u64, raw, 10) catch null,
            else => null,
        };
    }

    pub fn int(self: JsonNode) ?i64 {
        return switch (self.v) {
            .int => |raw| std.fmt.parseInt(i64, raw, 10) catch null,
            else => null,
        };
    }

    pub fn real(self: JsonNode) ?f64 {
        return switch (self.v) {
            .real => |r| r,
            .int => |raw| std.fmt.parseFloat(f64, raw) catch null,
            else => null,
        };
    }

    pub fn get(self: JsonNode, key: []const u8) ?JsonNode {
        const members = self.object() orelse return null;
        for (members) |m| {
            if (std.mem.eql(u8, m.key, key)) return m.node;
        }
        return null;
    }
};

const JsonParser = struct {
    a: Allocator,
    src: []const u8,
    pos: usize = 0,
    depth: usize = 0,

    fn skipWs(self: *JsonParser) void {
        while (self.pos < self.src.len) : (self.pos += 1) {
            switch (self.src[self.pos]) {
                ' ', '\t', '\r', '\n' => {},
                else => return,
            }
        }
    }

    fn parseString(self: *JsonParser) ![]const u8 {
        if (self.pos >= self.src.len or self.src[self.pos] != '"') return error.BadJson;
        self.pos += 1;
        const start = self.pos;
        var has_escape = false;
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == '"') {
                const raw = self.src[start..self.pos];
                self.pos += 1;
                if (!has_escape) return raw;
                return self.unescapeString(raw);
            }
            if (c < 0x20) return error.BadJson;
            if (c == '\\') {
                has_escape = true;
                self.pos += 1;
                if (self.pos >= self.src.len) return error.BadJson;
                const e = self.src[self.pos];
                switch (e) {
                    '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => self.pos += 1,
                    'u' => {
                        if (self.pos + 5 > self.src.len) return error.BadJson;
                        self.pos += 5;
                    },
                    else => return error.BadJson,
                }
            } else {
                self.pos += 1;
            }
        }
        return error.BadJson;
    }

    fn unescapeString(self: *JsonParser, raw: []const u8) ![]const u8 {
        const quoted = try std.fmt.allocPrint(self.a, "\"{s}\"", .{raw});
        return std.json.parseFromSliceLeaky([]const u8, self.a, quoted, .{}) catch return error.BadJson;
    }

    fn parseNumber(self: *JsonParser) !JsonValue {
        const start = self.pos;
        if (self.pos < self.src.len and self.src[self.pos] == '-') self.pos += 1;
        if (self.pos >= self.src.len) return error.BadJson;
        if (self.src[self.pos] == '0') {
            self.pos += 1;
            if (self.pos < self.src.len and std.ascii.isDigit(self.src[self.pos])) return error.BadJson;
        } else if (std.ascii.isDigit(self.src[self.pos])) {
            while (self.pos < self.src.len and std.ascii.isDigit(self.src[self.pos])) : (self.pos += 1) {}
        } else {
            return error.BadJson;
        }
        var is_real = false;
        if (self.pos < self.src.len and self.src[self.pos] == '.') {
            is_real = true;
            self.pos += 1;
            if (self.pos >= self.src.len or !std.ascii.isDigit(self.src[self.pos])) return error.BadJson;
            while (self.pos < self.src.len and std.ascii.isDigit(self.src[self.pos])) : (self.pos += 1) {}
        }
        if (self.pos < self.src.len and (self.src[self.pos] == 'e' or self.src[self.pos] == 'E')) {
            is_real = true;
            self.pos += 1;
            if (self.pos < self.src.len and (self.src[self.pos] == '+' or self.src[self.pos] == '-')) self.pos += 1;
            if (self.pos >= self.src.len or !std.ascii.isDigit(self.src[self.pos])) return error.BadJson;
            while (self.pos < self.src.len and std.ascii.isDigit(self.src[self.pos])) : (self.pos += 1) {}
        }
        const raw = self.src[start..self.pos];
        if (!is_real) return .{ .int = raw };
        const fv = std.fmt.parseFloat(f64, raw) catch return error.BadJson;
        if (!std.math.isFinite(fv)) return error.BadJson;
        return .{ .real = fv };
    }

    fn parseValue(self: *JsonParser) (Refusal || error{OutOfMemory})!JsonNode {
        self.skipWs();
        if (self.pos >= self.src.len) return error.BadJson;
        const begin = self.pos;
        const c = self.src[self.pos];
        const v: JsonValue = switch (c) {
            '{' => blk: {
                self.depth += 1;
                if (self.depth > max_json_depth) return error.BadJson;
                defer self.depth -= 1;
                self.pos += 1;
                var list: std.ArrayList(JsonMember) = .empty;
                var seen: std.StringHashMapUnmanaged(void) = .empty;
                self.skipWs();
                if (self.pos < self.src.len and self.src[self.pos] == '}') {
                    self.pos += 1;
                    break :blk .{ .object = &.{} };
                }
                while (true) {
                    self.skipWs();
                    const at = self.pos;
                    const key = try self.parseString();
                    if ((try seen.fetchPut(self.a, key, {})) != null) return error.BadJson;
                    self.skipWs();
                    if (self.pos >= self.src.len or self.src[self.pos] != ':') return error.BadJson;
                    self.pos += 1;
                    const val = try self.parseValue();
                    try list.append(self.a, .{ .at = at, .key = key, .node = val });
                    self.skipWs();
                    if (self.pos >= self.src.len) return error.BadJson;
                    if (self.src[self.pos] == ',') {
                        self.pos += 1;
                        continue;
                    }
                    if (self.src[self.pos] == '}') {
                        self.pos += 1;
                        break;
                    }
                    return error.BadJson;
                }
                break :blk .{ .object = list.items };
            },
            '[' => blk: {
                self.depth += 1;
                if (self.depth > max_json_depth) return error.BadJson;
                defer self.depth -= 1;
                self.pos += 1;
                var list: std.ArrayList(JsonNode) = .empty;
                self.skipWs();
                if (self.pos < self.src.len and self.src[self.pos] == ']') {
                    self.pos += 1;
                    break :blk .{ .array = &.{} };
                }
                while (true) {
                    const elem = try self.parseValue();
                    try list.append(self.a, elem);
                    self.skipWs();
                    if (self.pos >= self.src.len) return error.BadJson;
                    if (self.src[self.pos] == ',') {
                        self.pos += 1;
                        continue;
                    }
                    if (self.src[self.pos] == ']') {
                        self.pos += 1;
                        break;
                    }
                    return error.BadJson;
                }
                break :blk .{ .array = list.items };
            },
            '"' => .{ .string = try self.parseString() },
            't' => blk: {
                if (!std.mem.startsWith(u8, self.src[self.pos..], "true")) return error.BadJson;
                self.pos += 4;
                break :blk .{ .bool = true };
            },
            'f' => blk: {
                if (!std.mem.startsWith(u8, self.src[self.pos..], "false")) return error.BadJson;
                self.pos += 5;
                break :blk .{ .bool = false };
            },
            'n' => blk: {
                if (!std.mem.startsWith(u8, self.src[self.pos..], "null")) return error.BadJson;
                self.pos += 4;
                break :blk .null;
            },
            '-', '0'...'9' => try self.parseNumber(),
            else => return error.BadJson,
        };
        return .{ .begin = begin, .end = self.pos, .v = v };
    }
};

fn parseJson(a: Allocator, text: []const u8) !JsonNode {
    var p: JsonParser = .{ .a = a, .src = text };
    const root = try p.parseValue();
    p.skipWs();
    if (p.pos != text.len) return error.BadJson;
    return root;
}

fn checkStrictlySortedKeys(members: []const JsonMember) bool {
    if (members.len <= 1) return true;
    for (members[0 .. members.len - 1], members[1..]) |a, b| {
        if (std.mem.order(u8, a.key, b.key) != .lt) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Container types, safetensors shard reader, and integrity verifier
// ---------------------------------------------------------------------------

pub const Kind = enum {
    @"packed",
    plain8,
    int8row,
    packedrow,
    exact,
    signs,

    pub fn parse(text: []const u8) ?Kind {
        if (std.mem.eql(u8, text, "packed")) return .@"packed";
        if (std.mem.eql(u8, text, "plain8")) return .plain8;
        if (std.mem.eql(u8, text, "int8row")) return .int8row;
        if (std.mem.eql(u8, text, "packedrow")) return .packedrow;
        if (std.mem.eql(u8, text, "exact")) return .exact;
        if (std.mem.eql(u8, text, "signs")) return .signs;
        return null;
    }
};

pub const PartRef = struct {
    name: []const u8,
    shard_idx: usize = 0,
    offset: u64 = 0,
    nbytes: u64 = 0,
};

pub const Parts = struct {
    streams: []const u8 = &.{},
    s_row: []const u8 = &.{},
    out_signs: []const u8 = &.{},
    u8: []const u8 = &.{},
    scale: []const u8 = &.{},
    data: []const u8 = &.{},
    bits: []const u8 = &.{},
};

pub const Record = struct {
    name: []const u8,
    kind: Kind,
    layer: i64,
    role: []const u8,
    rank: u8,
    shape: [8]usize,
    code2: ?Code = null,
    effort: ?[]const u8 = null,
    rot_in: usize = 1,
    rot_out: usize = 1,
    sign_in: ?[]const u8 = null,
    dtype: ?fitq.ExactDType = null,
    block: usize = 0,
    unit: f64 = 0.0,
    s_row_f32: bool = false,
    input_major: bool = false,
    parts: Parts = .{},
    refs: []const PartRef = &.{},

    pub fn unit32(self: *const Record) f32 {
        return @floatCast(self.unit);
    }

    pub fn shapeSlice(self: *const Record) []const usize {
        return self.shape[0..self.rank];
    }

    /// Read one row from an open container without expanding the table into host RAM.
    pub fn decodeTableRow(self: *const Record, row: usize, out: []f32) Refusal!void {
        if (self.kind != .packedrow) return error.BadFieldType;
        if (row >= self.shape[0] or out.len != self.shape[1]) return error.BadShape;
        const code = self.code2 orelse return error.BadCode;
        const row_bytes = 4 * try packedRowWords(code.spec(), out.len);
        if (row >= self.parts.scale.len / 2 or row >= self.parts.streams.len / row_bytes) return error.BadPartSize;
        const scale = std.mem.readInt(u16, self.parts.scale[row * 2 ..][0..2], .little);
        try decodePackedRow(code, self.unit32(), self.parts.streams[row * row_bytes ..][0..row_bytes], scale, out);
    }

    /// Builds a 64-byte `Hix2FitqDesc` for a FITQ 2.0 `packed` or `plain8` record.
    /// Stores per-tensor `unit` bit-cast in `pad[0]` and sets `HIX2_FITQ_FLAG_V2`.
    pub fn makeDesc(
        self: *const Record,
        qdata_va: u64,
        s_row_va: u64,
        sign_in_va: u64,
        out_signs_va: u64,
    ) error{BadFieldType}!abi.Hix2FitqDesc {
        if (self.kind != .@"packed" and self.kind != .plain8) return error.BadFieldType;
        var flags: u32 = abi.HIX2_FITQ_FLAG_V2;
        if (self.input_major) flags |= abi.HIX2_FITQ_FLAG_INPUT_MAJOR;
        if (self.rot_out > 1) flags |= abi.HIX2_FITQ_FLAG_OUT_ROT;
        const unit_bits: u32 = if (self.kind == .@"packed") @bitCast(self.unit32()) else 0;
        return .{
            .qdata_va = qdata_va,
            .eff_scale_va = s_row_va,
            .sign_in_va = if (self.rot_in > 1) sign_in_va else 0,
            .out_signs_va = if (self.rot_out > 1) out_signs_va else 0,
            .r_total = @intCast(self.shape[0]),
            .k_cols = @intCast(self.shape[1]),
            .code = abiCodeFor(self.code2),
            .rot_in = @intCast(self.rot_in),
            .rot_out = @intCast(self.rot_out),
            .flags = flags,
            .pad = .{ unit_bits, 0 },
        };
    }
};

pub const Skipped = struct {
    name: []const u8,
    err: Refusal,
    why: []const u8,
    role: []const u8,
};

pub const Index = struct {
    records: []const Record,
    skipped: []const Skipped,

    pub fn find(self: Index, name: []const u8) ?*const Record {
        for (self.records) |*r| {
            if (std.mem.eql(u8, r.name, name)) return r;
        }
        return null;
    }

    pub fn lookup(self: Index, name: []const u8, why: ?*Why) Refusal!*const Record {
        if (self.find(name)) |r| return r;
        for (self.skipped) |sk| {
            if (std.mem.eql(u8, sk.name, name)) return refuse(why, sk.err, "{s}", .{sk.why});
        }
        return refuse(why, error.BadParts, "record '{s}' not found", .{name});
    }
};

pub const ShardMeta = struct {
    file: []const u8,
    bytes: u64,
    data_offset: u64,
    sha256: [32]u8,
    group: []const u8,
};

pub const Options = struct {
    threads: ?usize = null,
    why: ?*Why = null,
    every: bool = false,
    check_config: bool = true,
    verify_payload: bool = true,
    reuse_verified: bool = false,
};

const VerifiedContainer = struct {
    weights_sha256: [32]u8 = @splat(0),
    manifest_sha256: [32]u8 = @splat(0),
    shards_digest: [32]u8 = @splat(0),
    total_shard_bytes: u64 = 0,
    shard_count: usize = 0,
    every: bool = false,
    valid: bool = false,
};
var verify_flight_mu: common.FutexMutex = .{};
var verified_containers_mu: common.FutexMutex = .{};
var verified_containers: [16]VerifiedContainer = @splat(.{});
var verified_containers_next: usize = 0;

fn isContainerVerified(
    weights_sha256: [32]u8,
    manifest_sha256: [32]u8,
    shards_digest: [32]u8,
    total_shard_bytes: u64,
    shard_count: usize,
    every: bool,
) bool {
    verified_containers_mu.lock();
    defer verified_containers_mu.unlock();
    for (verified_containers) |entry| {
        if (entry.valid and
            entry.total_shard_bytes == total_shard_bytes and
            entry.shard_count == shard_count and
            entry.every == every and
            std.mem.eql(u8, &entry.weights_sha256, &weights_sha256) and
            std.mem.eql(u8, &entry.manifest_sha256, &manifest_sha256) and
            std.mem.eql(u8, &entry.shards_digest, &shards_digest))
        {
            return true;
        }
    }
    return false;
}

fn markContainerVerified(
    weights_sha256: [32]u8,
    manifest_sha256: [32]u8,
    shards_digest: [32]u8,
    total_shard_bytes: u64,
    shard_count: usize,
    every: bool,
) void {
    verified_containers_mu.lock();
    defer verified_containers_mu.unlock();
    for (verified_containers) |entry| {
        if (entry.valid and
            entry.total_shard_bytes == total_shard_bytes and
            entry.shard_count == shard_count and
            entry.every == every and
            std.mem.eql(u8, &entry.weights_sha256, &weights_sha256) and
            std.mem.eql(u8, &entry.manifest_sha256, &manifest_sha256) and
            std.mem.eql(u8, &entry.shards_digest, &shards_digest))
        {
            return;
        }
    }
    verified_containers[verified_containers_next] = .{
        .weights_sha256 = weights_sha256,
        .manifest_sha256 = manifest_sha256,
        .shards_digest = shards_digest,
        .total_shard_bytes = total_shard_bytes,
        .shard_count = shard_count,
        .every = every,
        .valid = true,
    };
    verified_containers_next = (verified_containers_next + 1) % verified_containers.len;
}

fn computeShardsDigest(shards: []const ShardFile) ?[32]u8 {
    var hasher = Sha256.init(.{});
    for (shards, 0..) |sf, si| {
        if (!sf.identity.valid) return null;
        const id = sf.identity;
        var si_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &si_buf, si, .little);
        hasher.update(&si_buf);
        hasher.update(std.mem.asBytes(&id.dev));
        hasher.update(std.mem.asBytes(&id.ino));
        hasher.update(std.mem.asBytes(&id.size));
        hasher.update(std.mem.asBytes(&id.mtime_ns));
        hasher.update(std.mem.asBytes(&id.ctime_ns));
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return digest;
}

pub const Head = struct {
    text: []const u8,
    root: JsonNode,
    meta: JsonNode,
    tensors: JsonNode,
    snapshot: []const u8,
    shards: []const ShardMeta,
    records: []const Record,
    skipped: []const Skipped,
    weights_sha256: [32]u8,
    total_shard_bytes: u64,

    pub fn index(h: Head) Index {
        return .{ .records = h.records, .skipped = h.skipped };
    }
};

pub const Header = struct {
    arena: std.heap.ArenaAllocator,
    head: Head,

    pub fn deinit(self: *Header) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn index(self: *const Header) Index {
        return self.head.index();
    }
};

pub const ShardEntry = struct {
    dtype: fitq.ExactDType,
    rank: u8,
    shape: [8]usize,
    begin: u64,
    end: u64,
};

pub const ShardHeader = struct {
    arena: std.heap.ArenaAllocator,
    names: std.StringHashMapUnmanaged(ShardEntry) = .empty,
    file_size: u64 = 0,
    data_offset: u64 = 0,

    fn deinit(self: *ShardHeader) void {
        self.arena.deinit();
        self.* = undefined;
    }

    fn get(self: *const ShardHeader, name: []const u8) ?ShardEntry {
        return self.names.get(name);
    }

    fn readFromFile(gpa: Allocator, io: Io, path: []const u8) !ShardHeader {
        const file = try openFilePath(io, path);
        defer file.close(io);
        const fst = try file.stat(io);
        if (fst.size < 8) return error.BadShards;
        var len_buf: [8]u8 = undefined;
        try preadExact(file.handle, &len_buf, 0);
        const hdr_len = std.mem.readInt(u64, &len_buf, .little);
        if (hdr_len > fst.size - 8 or hdr_len > max_manifest_bytes) return error.BadShards;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const hdr_bytes = try arena.allocator().alloc(u8, @intCast(hdr_len));
        try preadExact(file.handle, hdr_bytes, 8);
        return parseShardHeaderInArena(arena, hdr_bytes, fst.size, 8 + hdr_len);
    }
};

const ShardFileIdentity = struct {
    dev: u64 = 0,
    ino: u64 = 0,
    size: u64 = 0,
    mtime_ns: i128 = 0,
    ctime_ns: i128 = 0,
    valid: bool = false,
};

pub const ShardFile = struct {
    header: ShardHeader,
    mapped: []align(std.heap.page_size_min) const u8,
    identity: ShardFileIdentity = .{},

    fn open(gpa: Allocator, io: Io, path: []const u8) !ShardFile {
        const file = try openFilePath(io, path);
        defer file.close(io);
        const fst = try file.stat(io);
        if (fst.size < 8) return error.BadShards;
        const identity: ShardFileIdentity = if (is_linux) blk: {
            var stx: linux.Statx = undefined;
            const want: linux.STATX = .{ .INO = true, .SIZE = true, .MTIME = true, .CTIME = true };
            if (linux.errno(linux.statx(file.handle, "", linux.AT.EMPTY_PATH, want, &stx)) != .SUCCESS) break :blk .{};
            if (!stx.mask.INO or !stx.mask.SIZE or !stx.mask.MTIME or !stx.mask.CTIME) break :blk .{};
            break :blk .{
                .dev = (@as(u64, stx.dev_major) << 32) | stx.dev_minor,
                .ino = stx.ino,
                .size = stx.size,
                .mtime_ns = @as(i128, stx.mtime.sec) * std.time.ns_per_s + stx.mtime.nsec,
                .ctime_ns = @as(i128, stx.ctime.sec) * std.time.ns_per_s + stx.ctime.nsec,
                .valid = true,
            };
        } else if (builtin.os.tag != .windows) blk: {
            var info: std.c.Stat = undefined;
            if (std.c.fstat(file.handle, &info) != 0) break :blk .{};
            const dev_bits: u64 = switch (@typeInfo(@TypeOf(info.dev)).int.signedness) {
                .signed => @bitCast(@as(i64, info.dev)),
                .unsigned => @intCast(info.dev),
            };
            break :blk .{
                .dev = dev_bits,
                .ino = @intCast(fst.inode),
                .size = fst.size,
                .mtime_ns = fst.mtime.nanoseconds,
                .ctime_ns = fst.ctime.nanoseconds,
                .valid = true,
            };
        } else .{};
        const fsize = std.math.cast(usize, fst.size) orelse return error.BadShards;
        const mapped = try common.mmapReadPrivate(file.handle, fsize);
        errdefer common.munmapSlice(mapped);
        const hdr_len = std.mem.readInt(u64, mapped[0..8], .little);
        if (hdr_len > fst.size - 8 or hdr_len > max_manifest_bytes) return error.BadShards;
        const hdr_end: usize = @intCast(8 + hdr_len);
        const header = try parseShardHeader(gpa, mapped[8..hdr_end], fst.size, 8 + hdr_len);
        return .{ .header = header, .mapped = mapped, .identity = identity };
    }

    fn close(self: *ShardFile) void {
        self.header.deinit();
        common.munmapSlice(self.mapped);
        self.* = undefined;
    }
};

pub const ExactTensor = struct {
    dtype: fitq.ExactDType,
    shape: []const usize,
    bytes: []const u8,
};

pub const Container = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    shards: []ShardFile,
    head: Head,

    pub fn close(self: *Container) void {
        for (self.shards) |*sh| sh.close();
        self.gpa.free(self.shards);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn index(self: *const Container) Index {
        return self.head.index();
    }

    pub fn record(self: *const Container, name: []const u8) ?*const Record {
        return self.head.index().find(name);
    }

    pub fn records(self: *const Container) []const Record {
        return self.head.records;
    }

    pub fn exactTensor(self: *const Container, name: []const u8) ?ExactTensor {
        const r = self.record(name) orelse return null;
        if (r.kind != .exact) return null;
        return .{
            .dtype = r.dtype orelse return null,
            .shape = r.shapeSlice(),
            .bytes = r.parts.data,
        };
    }
};

fn openDirPath(io: Io, path: []const u8, flags: Io.Dir.OpenOptions) !Io.Dir {
    return if (std.fs.path.isAbsolute(path))
        Io.Dir.openDirAbsolute(io, path, flags)
    else
        Io.Dir.cwd().openDir(io, path, flags);
}

fn openFilePath(io: Io, path: []const u8) !Io.File {
    return if (std.fs.path.isAbsolute(path))
        Io.Dir.openFileAbsolute(io, path, .{})
    else
        Io.Dir.cwd().openFile(io, path, .{});
}

fn preadExact(fd: std.posix.fd_t, dst: []u8, off: u64) !void {
    common.preadExactFd(fd, dst, off) catch return error.BadShards;
}

fn parseShardHeader(gpa: Allocator, hdr_bytes: []const u8, file_size: u64, data_offset: u64) !ShardHeader {
    const arena: std.heap.ArenaAllocator = .init(gpa);
    return parseShardHeaderInArena(arena, hdr_bytes, file_size, data_offset);
}

fn parseShardHeaderInArena(init_arena: std.heap.ArenaAllocator, hdr_bytes: []const u8, file_size: u64, data_offset: u64) !ShardHeader {
    var arena = init_arena;
    errdefer arena.deinit();
    const a = arena.allocator();
    const root = parseJson(a, hdr_bytes) catch return error.BadShards;
    const members = root.object() orelse return error.BadShards;
    const payload_len = file_size - data_offset;
    var names: std.StringHashMapUnmanaged(ShardEntry) = .empty;
    for (members) |m| {
        if (std.mem.eql(u8, m.key, "__metadata__")) continue;
        const dt_str = (m.node.get("dtype") orelse return error.BadShards).string() orelse return error.BadShards;
        const dt = fitq.ExactDType.fromStr(dt_str) orelse return error.BadShards;
        const sh_arr = (m.node.get("shape") orelse return error.BadShards).array() orelse return error.BadShards;
        if (sh_arr.len > 8) return error.BadShards;
        var shape: [8]usize = @splat(1);
        var numel: u64 = 1;
        for (sh_arr, 0..) |dn, i| {
            const dv = dn.uint() orelse return error.BadShards;
            shape[i] = std.math.cast(usize, dv) orelse return error.BadShards;
            numel = std.math.mul(u64, numel, dv) catch return error.BadShards;
        }
        const off_arr = (m.node.get("data_offsets") orelse return error.BadShards).array() orelse return error.BadShards;
        if (off_arr.len != 2) return error.BadShards;
        const b = off_arr[0].uint() orelse return error.BadShards;
        const e = off_arr[1].uint() orelse return error.BadShards;
        const expect_bytes = std.math.mul(u64, numel, dt.byteSize()) catch return error.BadShards;
        if (e < b or e > payload_len or (e - b) != expect_bytes) return error.BadShards;
        try names.put(a, m.key, .{
            .dtype = dt,
            .rank = @intCast(sh_arr.len),
            .shape = shape,
            .begin = b,
            .end = e,
        });
    }
    return .{
        .arena = arena,
        .names = names,
        .file_size = file_size,
        .data_offset = data_offset,
    };
}

fn digestOf(hex: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, hex) catch unreachable;
    return out;
}

fn signatureStored(text: []const u8, sig_node: JsonNode) [32]u8 {
    const zeros: [64]u8 = @splat('0');
    var h = Sha256.init(.{});
    h.update(text[0 .. sig_node.begin + 1]);
    h.update(&zeros);
    h.update(text[sig_node.end - 1 ..]);
    return h.finalResult();
}

/// True when `dir` holds `fitq_manifest.json` (refuses competing `model.fitq` with `error.AmbiguousFolder`).
pub fn isDir(io: Io, dir: []const u8) !bool {
    var d = openDirPath(io, dir, .{}) catch |err| {
        return if (err == error.FileNotFound or err == error.NotDir) false else err;
    };
    defer d.close(io);
    const mst = d.statFile(io, manifest_filename, .{}) catch |err| {
        return if (err == error.FileNotFound) false else err;
    };
    if (d.statFile(io, "model.fitq", .{})) |_| {
        return error.AmbiguousFolder;
    } else |err| if (err != error.FileNotFound) {
        return err;
    }
    return if (mst.kind == .file) true else error.NotRegularFile;
}

fn isSafeShardFile(name: []const u8) bool {
    if (name.len == 0 or name[0] == '.' or !std.mem.endsWith(u8, name, ".safetensors") or std.mem.indexOf(u8, name, "..") != null) return false;
    for (name) |c| if (c == '/' or c == '\\' or c < 0x20 or c == 0x7F) return false;
    return true;
}

/// Validates `config.json`'s `quantization_config` object for FITQ 2.0 (`quant_method` and `manifest`).
pub fn checkConfigObject(obj: std.json.ObjectMap, why: ?*Why) Refusal!void {
    const qc_val = obj.get("quantization_config") orelse (if (obj.get("text_config")) |tc| if (tc == .object) tc.object.get("quantization_config") else null else null) orelse
        return refuse(why, error.BadQuantConfig, "config.json: missing quantization_config", .{});
    if (qc_val != .object) return refuse(why, error.BadQuantConfig, "config.json: quantization_config not object", .{});
    const qc = qc_val.object;
    const qm = qc.get("quant_method") orelse return refuse(why, error.BadQuantConfig, "config.json: missing quant_method", .{});
    const mf = qc.get("manifest") orelse return refuse(why, error.BadQuantConfig, "config.json: missing manifest", .{});
    if (qm != .string or !std.mem.eql(u8, qm.string, "fitq") or mf != .string or !std.mem.eql(u8, mf.string, manifest_filename)) {
        return refuse(why, error.BadQuantConfig, "config.json: bad quant_method or manifest", .{});
    }
    if (qc.get("tile_order")) |to| {
        if (to != .string or !std.mem.eql(u8, to.string, expected_tile_order)) {
            return refuse(why, error.BadQuantConfig, "config.json: tile_order != '{s}'", .{expected_tile_order});
        }
    }
}

/// Reads and validates `dir/config.json` for FITQ 2.0 `quantization_config`.
pub fn checkConfig(gpa: Allocator, io: Io, dir: []const u8, why: ?*Why) !void {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_config_bytes)) catch |err| return switch (err) {
        error.FileNotFound, error.StreamTooLong => refuse(why, error.BadQuantConfig, "config.json: missing or oversized", .{}),
        else => err,
    };
    defer gpa.free(bytes);
    if (bytes.len == 0) return refuse(why, error.BadQuantConfig, "config.json: empty", .{});
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch {
        return refuse(why, error.BadQuantConfig, "config.json: invalid JSON", .{});
    };
    defer parsed.deinit();
    if (parsed.value != .object) return refuse(why, error.BadQuantConfig, "config.json: root not object", .{});
    try checkConfigObject(parsed.value.object, why);
}

/// Refuses competing weight files (`.fitq` other than `drafter.fitq`, `.gguf`, unlisted shards) in a 2.0 folder.
pub fn checkNoCompetingFiles(io: Io, dir: Io.Dir, shards: []const ShardMeta, why: ?*Why) !void {
    var it = dir.iterate();
    while (try it.next(io)) |e| {
        if (e.name.len == 0 or e.name[0] == '.' or (e.kind != .file and e.kind != .sym_link)) continue;
        if ((std.mem.endsWith(u8, e.name, ".fitq") and !std.mem.eql(u8, e.name, "drafter.fitq")) or
            std.ascii.endsWithIgnoreCase(e.name, ".gguf") or
            std.mem.endsWith(u8, e.name, ".tffpw") or
            std.mem.eql(u8, e.name, "pw_v3_tables.bin"))
        {
            return refuse(why, error.AmbiguousFolder, "folder mixes fitq_manifest.json with {s}", .{e.name});
        }
        if (std.mem.startsWith(u8, e.name, "model") and std.mem.endsWith(u8, e.name, ".safetensors")) {
            for (shards) |s| {
                if (std.mem.eql(u8, s.file, e.name)) break;
            } else {
                return refuse(why, error.AmbiguousFolder, "folder has unlisted shard {s}", .{e.name});
            }
        }
    }
}

/// Normative FITQ 2.0 float-free, layout-invariant `weights_sha256` over canonical manifest JSON text.
pub fn weightsSha256(text: []const u8, tensor_sha256: JsonNode, tensors: JsonNode) Refusal![32]u8 {
    const members = tensors.object() orelse return error.BadFieldType;
    var h = Sha256.init(.{});
    h.update("{\"tensor_sha256\":");
    h.update(text[tensor_sha256.begin..tensor_sha256.end]);
    h.update(",\"tensors\":{");
    for (members, 0..) |tm, ti| {
        if (ti > 0) h.update(",");
        h.update(text[tm.at..tm.node.begin]);
        h.update("{");
        var first = true;
        for (tm.node.object() orelse return error.BadFieldType) |rm| {
            if (std.mem.eql(u8, rm.key, "parts") or std.mem.eql(u8, rm.key, "shard")) continue;
            if (!first) h.update(",");
            first = false;
            if (std.mem.eql(u8, rm.key, "unit") and (rm.node.v == .real or rm.node.v == .int)) {
                const fv = rm.node.real() orelse return error.BadUnit;
                if (!std.math.isFinite(fv)) return error.BadUnit;
                var ubuf: [17]u8 = undefined;
                h.update(std.fmt.bufPrint(&ubuf, "\"unit\":\"{x:0>8}\"", .{@as(u32, @bitCast(@as(f32, @floatCast(fv))))}) catch unreachable);
            } else {
                h.update(text[rm.at..rm.node.end]);
            }
        }
        h.update("}");
    }
    h.update("}}");
    return h.finalResult();
}

const PartBinding = struct { logical: []const u8, st_name: []const u8 };
const Entry2 = struct {
    name: []const u8,
    shard: ?usize,
    parts: []const PartBinding,
    part_slices: [][]const u8,
    digest: [32]u8,
    record: ?*Record,
};
const ParsedManifest = struct { head: Head, entries: []Entry2 };

fn reqField(node: JsonNode, key: []const u8, name: []const u8, why: ?*Why) Refusal!JsonNode {
    return node.get(key) orelse refuse(why, error.BadRecordKeys, "tensors['{s}']: key {s} missing", .{ name, key });
}

fn reqStr(node: JsonNode, key: []const u8, name: []const u8, why: ?*Why) Refusal![]const u8 {
    return (try reqField(node, key, name, why)).string() orelse refuse(why, error.BadFieldType, "tensors['{s}'].{s}: not string", .{ name, key });
}

fn checkNames(meta: JsonNode, why: ?*Why) Refusal!void {
    const names = meta.get("names") orelse return refuse(why, error.BadNames, "meta.names: missing", .{});
    const members = names.object() orelse return refuse(why, error.BadNames, "meta.names: not object", .{});
    for (members) |m| {
        if (m.node.string() == null) return refuse(why, error.BadNames, "meta.names.{s}: not string", .{m.key});
    }
    for ([_][]const u8{ "embedding", "experts", "head", "layers" }) |rk| {
        if (names.get(rk) == null) return refuse(why, error.BadNames, "meta.names.{s}: missing", .{rk});
    }
}

fn parseShards(a: Allocator, meta: JsonNode, why: ?*Why) !struct { list: []ShardMeta, total: u64 } {
    const sn = meta.get("shards") orelse return refuse(why, error.BadShards, "meta.shards: missing", .{});
    const arr = sn.array() orelse return refuse(why, error.BadShards, "meta.shards: not array", .{});
    if (arr.len == 0) return refuse(why, error.BadShards, "meta.shards: empty", .{});
    const list = try a.alloc(ShardMeta, arr.len);
    var total: u64 = 0;
    for (arr, list, 0..) |item, *dst, idx| {
        if (item.object() == null) return refuse(why, error.BadShards, "meta.shards[{d}]: not object", .{idx});
        const file = (item.get("file") orelse return refuse(why, error.BadShards, "meta.shards[{d}].file: missing", .{idx})).string() orelse "";
        if (!isSafeShardFile(file)) return refuse(why, error.BadShards, "meta.shards[{d}].file: unsafe '{s}'", .{ idx, file });
        for (list[0..idx]) |prev| {
            if (std.mem.eql(u8, prev.file, file)) return refuse(why, error.BadShards, "meta.shards[{d}]: duplicate '{s}'", .{ idx, file });
        }
        const bytes = (item.get("bytes") orelse return refuse(why, error.BadShards, "meta.shards[{d}].bytes: missing", .{idx})).uint() orelse 0;
        const doff = (item.get("data_offset") orelse return refuse(why, error.BadShards, "meta.shards[{d}].data_offset: missing", .{idx})).uint() orelse 0;
        const hex = (item.get("sha256") orelse return refuse(why, error.BadShards, "meta.shards[{d}].sha256: missing", .{idx})).string() orelse "";
        const grp = (item.get("group") orelse return refuse(why, error.BadShards, "meta.shards[{d}].group: missing", .{idx})).string() orelse "";
        if (bytes < 8 or doff < 8 or doff > bytes or !fitq.isLowerHex64(hex) or grp.len == 0) {
            return refuse(why, error.BadShards, "meta.shards[{d}]: invalid shard metadata", .{idx});
        }
        total = std.math.add(u64, total, bytes) catch return refuse(why, error.BadShards, "meta.shards: bytes overflow", .{});
        dst.* = .{ .file = file, .bytes = bytes, .data_offset = doff, .sha256 = digestOf(hex), .group = grp };
    }
    return .{ .list = list, .total = total };
}

fn allowedKeyV2(k: Kind, key: []const u8) bool {
    for ([_][]const u8{ "kind", "layer", "parts", "role", "shape", "shard" }) |c| {
        if (std.mem.eql(u8, c, key)) return true;
    }
    const extra: []const []const u8 = switch (k) {
        .@"packed" => &.{ "L", "V", "centre", "code", "effort", "kS", "rot_in", "rot_out", "sign_in", "tile_order", "unit" },
        .plain8 => &.{ "effort", "rot_in", "rot_out", "sign_in" },
        .int8row => &.{},
        .packedrow => &.{ "L", "V", "centre", "code", "effort", "kS", "unit" },
        .exact => &.{"dtype"},
        .signs => &.{ "block", "n" },
    };
    for (extra) |c| if (std.mem.eql(u8, c, key)) return true;
    return false;
}

fn parseShardIdx(node: JsonNode, name: []const u8, n_shards: usize, why: ?*Why) Refusal!?usize {
    const sn = node.get("shard") orelse return null;
    const u = sn.uint() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].shard: not uint", .{name});
    if (u >= n_shards) return refuse(why, error.BadShards, "tensors['{s}'].shard: {d} >= {d}", .{ name, u, n_shards });
    return @intCast(u);
}

fn parsePartsMap(a: Allocator, name: []const u8, node: JsonNode, why: ?*Why) ![]PartBinding {
    const pm = (try reqField(node, "parts", name, why)).object() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].parts: not object", .{name});
    if (pm.len == 0) return refuse(why, error.BadParts, "tensors['{s}'].parts: empty", .{name});
    if (!checkStrictlySortedKeys(pm)) return refuse(why, error.KeyOrder, "tensors['{s}'].parts: keys not sorted", .{name});
    const out = try a.alloc(PartBinding, pm.len);
    for (pm, out) |m, *b| {
        const s = m.node.string() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].parts['{s}']: not string", .{ name, m.key });
        if (s.len == 0) return refuse(why, error.BadParts, "tensors['{s}'].parts['{s}']: empty", .{ name, m.key });
        b.* = .{ .logical = m.key, .st_name = s };
    }
    return out;
}

fn parseShape(r: *Record, node: JsonNode, why: ?*Why) Refusal!void {
    const arr = (try reqField(node, "shape", r.name, why)).array() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].shape: not array", .{r.name});
    if (arr.len > 8) return refuse(why, error.BadShape, "tensors['{s}'].shape: rank > 8", .{r.name});
    r.rank = @intCast(arr.len);
    r.shape = @splat(1);
    for (arr, 0..) |dn, i| {
        const dv = dn.uint() orelse return refuse(why, error.BadShape, "tensors['{s}'].shape[{d}]: not uint", .{ r.name, i });
        if (dv == 0) return refuse(why, error.BadShape, "tensors['{s}'].shape[{d}]: zero dim", .{ r.name, i });
        r.shape[i] = std.math.cast(usize, dv) orelse return refuse(why, error.BadShape, "tensors['{s}'].shape[{d}]: overflow", .{ r.name, i });
    }
}

fn checkMatrix(r: *Record, node: JsonNode, tensors: JsonNode, why: ?*Why) Refusal!void {
    if (r.rank != 2) return refuse(why, error.BadShape, "tensors['{s}'].shape: matrix rank != 2", .{r.name});
    const n = r.shape[0];
    const k = r.shape[1];
    if (r.kind == .@"packed" and (n % 16 != 0 or k % 16 != 0)) {
        return refuse(why, error.BadShape, "tensors['{s}'].shape: packed dims must be multiples of 16", .{r.name});
    }
    const rot_in_u64 = (try reqField(node, "rot_in", r.name, why)).uint() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].rot_in: not uint", .{r.name});
    const rot_out_u64 = (try reqField(node, "rot_out", r.name, why)).uint() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].rot_out: not uint", .{r.name});
    const rot_in_u32 = std.math.cast(u32, rot_in_u64) orelse return refuse(why, error.BadRotation, "tensors['{s}'].rot_in: overflow", .{r.name});
    const rot_out_u32 = std.math.cast(u32, rot_out_u64) orelse return refuse(why, error.BadRotation, "tensors['{s}'].rot_out: overflow", .{r.name});
    if (!fitq.isPowerOfTwoU32(rot_in_u32) or rot_in_u64 > max_rot_in or k % rot_in_u32 != 0) {
        return refuse(why, error.BadRotation, "tensors['{s}'].rot_in: invalid {d}", .{ r.name, rot_in_u64 });
    }
    if (!fitq.isPowerOfTwoU32(rot_out_u32) or rot_out_u64 > max_rot_out or n % rot_out_u32 != 0) {
        return refuse(why, error.BadRotation, "tensors['{s}'].rot_out: invalid {d}", .{ r.name, rot_out_u64 });
    }
    r.rot_in = rot_in_u32;
    r.rot_out = rot_out_u32;
    if (rot_in_u32 > 1) {
        const sname = try reqStr(node, "sign_in", r.name, why);
        const srec = tensors.get(sname) orelse return refuse(why, error.BadSignRef, "tensors['{s}'].sign_in: '{s}' missing", .{ r.name, sname });
        const skind = (srec.get("kind") orelse return refuse(why, error.BadSignRef, "tensors['{s}'].sign_in: '{s}' missing kind", .{ r.name, sname })).string() orelse "";
        const sn = (srec.get("n") orelse return refuse(why, error.BadSignRef, "tensors['{s}'].sign_in: '{s}' missing n", .{ r.name, sname })).uint() orelse 0;
        const sb = (srec.get("block") orelse return refuse(why, error.BadSignRef, "tensors['{s}'].sign_in: '{s}' missing block", .{ r.name, sname })).uint() orelse 0;
        if (!std.mem.eql(u8, skind, "signs") or sn != k or sb != rot_in_u64) {
            return refuse(why, error.BadSignRef, "tensors['{s}'].sign_in: '{s}' mismatch", .{ r.name, sname });
        }
        r.sign_in = sname;
    } else if (node.get("sign_in") != null) {
        return refuse(why, error.BadSignRef, "tensors['{s}'].sign_in: forbidden when rot_in == 1", .{r.name});
    }
}

fn parsePackedCodeV2(r: *Record, node: JsonNode, why: ?*Why) Refusal!void {
    const name = r.name;
    const ct = try reqStr(node, "code", name, why);
    if (isV1ForbiddenName(ct)) return refuse(why, error.BadCode, "tensors['{s}'].code: FITQ 1.0 code '{s}' illegal in 2.0", .{ name, ct });
    const c = Code.parse(ct) orelse return refuse(why, error.UnknownCode, "tensors['{s}'].code: unknown '{s}'", .{ name, ct });
    const s = c.spec();
    r.code2 = c;
    if (node.get("effort")) |ef| r.effort = ef.string() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].effort: not string", .{name});
    if (node.get("tile_order")) |to| {
        if (!std.mem.eql(u8, to.string() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].tile_order: not string", .{name}), expected_tile_order)) {
            return refuse(why, error.BadTileOrder, "tensors['{s}'].tile_order: not '{s}'", .{ name, expected_tile_order });
        }
    }
    for ([_]struct { []const u8, u64 }{ .{ "L", s.L }, .{ "V", s.V }, .{ "kS", s.kS } }) |kv| {
        if (node.get(kv[0])) |kn| {
            if ((kn.uint() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].{s}: not uint", .{ name, kv[0] })) != kv[1]) {
                return refuse(why, error.BadCodeConstant, "tensors['{s}'].{s}: mismatch", .{ name, kv[0] });
            }
        }
    }
    if (node.get("centre")) |cn| {
        if ((cn.real() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].centre: not numeric", .{name})) != s.centre()) {
            return refuse(why, error.BadCodeConstant, "tensors['{s}'].centre: mismatch", .{name});
        }
    }
    const uv = (try reqField(node, "unit", name, why)).real() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].unit: not numeric", .{name});
    const u32v: f32 = if (std.math.isFinite(uv) and uv > 0) @floatCast(uv) else return refuse(why, error.BadUnit, "tensors['{s}'].unit: not finite positive", .{name});
    if (@as(f64, u32v) != uv or !isNormalPositiveF32(@bitCast(u32v))) {
        return refuse(why, error.BadUnit, "tensors['{s}'].unit: not exact normal positive FP32", .{name});
    }
    r.unit = uv;
}

fn checkExact(r: *Record, node: JsonNode, why: ?*Why) Refusal!void {
    const dt_str = try reqStr(node, "dtype", r.name, why);
    r.dtype = fitq.ExactDType.fromStr(dt_str) orelse return refuse(why, error.BadDType, "tensors['{s}'].dtype: unknown '{s}'", .{ r.name, dt_str });
}

fn checkSigns(r: *Record, node: JsonNode, why: ?*Why) Refusal!void {
    if (r.rank != 1) return refuse(why, error.BadShape, "tensors['{s}'].shape: signs rank != 1", .{r.name});
    const n_val = (try reqField(node, "n", r.name, why)).uint() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].n: not uint", .{r.name});
    const blk_val = (try reqField(node, "block", r.name, why)).uint() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].block: not uint", .{r.name});
    const blk_u32 = std.math.cast(u32, blk_val) orelse return refuse(why, error.BadRotation, "tensors['{s}'].block: overflow", .{r.name});
    if (n_val != r.shape[0]) return refuse(why, error.BadShape, "tensors['{s}'].n != shape[0]", .{r.name});
    if (!fitq.isPowerOfTwoU32(blk_u32) or r.shape[0] % blk_u32 != 0) {
        return refuse(why, error.BadRotation, "tensors['{s}'].block: invalid {d}", .{ r.name, blk_val });
    }
    r.block = blk_u32;
}

fn expectedParts(r: *const Record, buf: *[3][]const u8) []const []const u8 {
    return switch (r.kind) {
        .@"packed" => blk: {
            if (r.rot_out > 1) {
                buf.* = .{ "out_signs", "s_row", "streams" };
                break :blk buf[0..3];
            }
            buf[0] = "s_row";
            buf[1] = "streams";
            break :blk buf[0..2];
        },
        .plain8 => blk: {
            if (r.rot_out > 1) {
                buf.* = .{ "out_signs", "s_row", "u8" };
                break :blk buf[0..3];
            }
            buf[0] = "s_row";
            buf[1] = "u8";
            break :blk buf[0..2];
        },
        .int8row => blk: {
            buf[0] = "scale";
            buf[1] = "u8";
            break :blk buf[0..2];
        },
        .packedrow => blk: {
            buf[0] = "scale";
            buf[1] = "streams";
            break :blk buf[0..2];
        },
        .exact => blk: {
            buf[0] = "data";
            break :blk buf[0..1];
        },
        .signs => blk: {
            buf[0] = "bits";
            break :blk buf[0..1];
        },
    };
}

fn skippable(err: Refusal) bool {
    return err == error.UnknownKind;
}

fn parseRecordV2(
    a: Allocator,
    name: []const u8,
    node: JsonNode,
    tensors: JsonNode,
    n_shards: usize,
    why: ?*Why,
) !struct { rec: Record, shard: ?usize, parts: []PartBinding } {
    const members = node.object() orelse return refuse(why, error.BadFieldType, "tensors['{s}']: not object", .{name});
    const kt = try reqStr(node, "kind", name, why);
    const kind = Kind.parse(kt) orelse return refuse(why, error.UnknownKind, "tensors['{s}'].kind: unknown '{s}'", .{ name, kt });
    for (members) |m| {
        if (!allowedKeyV2(kind, m.key)) {
            return refuse(why, error.UnknownRecordKey, "tensors['{s}']: unknown key '{s}'", .{ name, m.key });
        }
    }
    var r: Record = .{
        .name = name,
        .kind = kind,
        .layer = (try reqField(node, "layer", name, why)).int() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].layer: not int", .{name}),
        .role = try reqStr(node, "role", name, why),
        .rank = 0,
        .shape = @splat(1),
    };
    try parseShape(&r, node, why);
    const shard_idx = try parseShardIdx(node, name, n_shards, why);
    const bindings = try parsePartsMap(a, name, node, why);
    switch (kind) {
        .@"packed" => {
            try checkMatrix(&r, node, tensors, why);
            try parsePackedCodeV2(&r, node, why);
            r.s_row_f32 = true;
            r.input_major = true;
        },
        .plain8 => {
            try checkMatrix(&r, node, tensors, why);
            r.s_row_f32 = true;
            if (node.get("effort")) |ef| r.effort = ef.string() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].effort: not string", .{name});
        },
        .int8row => {
            if (r.rank != 2) return refuse(why, error.BadShape, "tensors['{s}'].shape: int8row rank != 2", .{name});
        },
        .packedrow => {
            if (r.rank != 2) return refuse(why, error.BadShape, "tensors['{s}'].shape: packedrow rank != 2", .{name});
            try parsePackedCodeV2(&r, node, why);
            _ = packedRowWords(r.code2.?.spec(), r.shape[1]) catch
                return refuse(why, error.BadShape, "tensors['{s}'].shape: invalid packedrow width {d} for {s}", .{ name, r.shape[1], r.code2.?.name() });
        },
        .exact => try checkExact(&r, node, why),
        .signs => try checkSigns(&r, node, why),
    }
    var pbuf: [3][]const u8 = undefined;
    const want = expectedParts(&r, &pbuf);
    for (want) |w| {
        for (bindings) |b| {
            if (std.mem.eql(u8, b.logical, w)) break;
        } else {
            return refuse(why, error.BadParts, "tensors['{s}'].parts: missing '{s}'", .{ name, w });
        }
    }
    if (bindings.len != want.len) {
        for (bindings) |b| {
            for (want) |w| {
                if (std.mem.eql(u8, w, b.logical)) break;
            } else {
                return refuse(why, error.UnknownPart, "tensors['{s}'].parts: unexpected '{s}'", .{ name, b.logical });
            }
        }
    }
    return .{ .rec = r, .shard = shard_idx, .parts = bindings };
}

fn parseManifest(a: Allocator, text: []const u8, every: bool, why: ?*Why) !ParsedManifest {
    const root = parseJson(a, text) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return refuse(why, error.BadJson, "manifest: invalid or duplicate-key JSON", .{}),
    };
    const top = root.object() orelse return refuse(why, error.BadTopLevel, "manifest: not JSON object", .{});
    const keys = [_][]const u8{ "format", "meta", "tensors", "tile_order", "version" };
    if (top.len != keys.len) return refuse(why, error.BadTopLevel, "manifest: wrong top-level keys", .{});
    for (top, keys) |m, k| {
        if (!std.mem.eql(u8, m.key, k)) return refuse(why, error.BadTopLevel, "manifest: wrong top-level keys", .{});
    }
    if (!std.mem.eql(u8, root.get("format").?.string() orelse "", "FITQ")) {
        return refuse(why, error.BadFormatName, "manifest.format != 'FITQ'", .{});
    }
    if (root.get("version").?.uint() != 2) {
        return refuse(why, error.BadVersion, "manifest.version != 2", .{});
    }
    if (!std.mem.eql(u8, root.get("tile_order").?.string() orelse "", expected_tile_order)) {
        return refuse(why, error.BadTileOrder, "manifest.tile_order != '{s}'", .{expected_tile_order});
    }
    const meta = root.get("meta").?;
    if (meta.object() == null) return refuse(why, error.BadFieldType, "manifest.meta: not object", .{});
    const snap_node = meta.get("snapshot") orelse return refuse(why, error.BadSnapshot, "meta.snapshot: missing", .{});
    const snap = snap_node.string() orelse return refuse(why, error.BadSnapshot, "meta.snapshot: not string", .{});
    if (!std.mem.eql(u8, snap, "2.0-dev") and !std.mem.eql(u8, snap, "2.0")) {
        return refuse(why, error.BadSnapshot, "meta.snapshot: unsupported '{s}'", .{snap});
    }
    try checkNames(meta, why);
    if (meta.get("required_features")) |rf| {
        if (rf.v != .null) {
            const rarr = rf.array() orelse return refuse(why, error.BadFieldType, "meta.required_features: not array", .{});
            for (rarr) |item| {
                const feat = item.string() orelse return refuse(why, error.BadFieldType, "meta.required_features: non-string", .{});
                if (feat.len == 0) return refuse(why, error.BadFieldType, "meta.required_features: empty", .{});
                return refuse(why, error.UnsupportedFeature, "meta.required_features: unsupported '{s}'", .{feat});
            }
        }
    }
    if (meta.get("partial")) |pn| {
        if (pn.v != .null and pn.object() == null) {
            return refuse(why, error.BadFieldType, "meta.partial: not object or null", .{});
        }
    }
    const shards = try parseShards(a, meta, why);
    const tensors = root.get("tensors").?;
    const tmembers = tensors.object() orelse return refuse(why, error.BadFieldType, "tensors: not object", .{});
    if (tmembers.len == 0) return refuse(why, error.EmptyTensors, "tensors: empty", .{});
    if (!checkStrictlySortedKeys(tmembers)) return refuse(why, error.KeyOrder, "tensors: keys not sorted", .{});
    const ts = meta.get("tensor_sha256") orelse return refuse(why, error.MissingIntegrity, "meta.tensor_sha256: missing", .{});
    const sig = meta.get("signature") orelse return refuse(why, error.MissingIntegrity, "meta.signature: missing", .{});
    const ws = meta.get("weights_sha256") orelse return refuse(why, error.MissingIntegrity, "meta.weights_sha256: missing", .{});
    const tsm = ts.object() orelse return refuse(why, error.BadTensorHashes, "meta.tensor_sha256: not object", .{});
    if (tsm.len != tmembers.len) return refuse(why, error.BadTensorHashes, "meta.tensor_sha256: count mismatch", .{});
    const sig_hex = sig.string() orelse "";
    if (!fitq.isLowerHex64(sig_hex) or sig.end - sig.begin != 66 or !std.mem.eql(u8, &signatureStored(text, sig), &digestOf(sig_hex))) {
        return refuse(why, error.SignatureMismatch, "meta.signature: mismatch", .{});
    }

    const entries = try a.alloc(Entry2, tmembers.len);
    var known: std.ArrayList(Record) = try .initCapacity(a, tmembers.len);
    var skips: std.ArrayList(Skipped) = .empty;
    for (tmembers, tsm, entries) |tm, hm, *ent| {
        if (!std.mem.eql(u8, tm.key, hm.key)) return refuse(why, error.BadTensorHashes, "meta.tensor_sha256: keys != tensors", .{});
        const hhex = hm.node.string() orelse "";
        if (!fitq.isLowerHex64(hhex)) return refuse(why, error.BadTensorHashes, "meta.tensor_sha256['{s}']: bad hex", .{hm.key});
        var local: Why = .{};
        if (parseRecordV2(a, tm.key, tm.node, tensors, shards.list.len, &local)) |res| {
            known.appendAssumeCapacity(res.rec);
            ent.* = .{
                .name = tm.key,
                .shard = res.shard,
                .parts = res.parts,
                .part_slices = try a.alloc([]const u8, res.parts.len),
                .digest = digestOf(hhex),
                .record = &known.items[known.items.len - 1],
            };
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => |re| {
                if (!skippable(re)) return refuse(why, re, "{s}", .{local.text()});
                if (every) return refuse(why, re, "{s} (needed: every record)", .{local.text()});
                const sh_i = try parseShardIdx(tm.node, tm.key, shards.list.len, why);
                const bindings = try parsePartsMap(a, tm.key, tm.node, why);
                const role = try reqStr(tm.node, "role", tm.key, why);
                if ((try reqField(tm.node, "layer", tm.key, why)).int() == null or (try reqField(tm.node, "shape", tm.key, why)).array() == null) {
                    return refuse(why, error.BadFieldType, "tensors['{s}']: bad layer/shape", .{tm.key});
                }
                try skips.append(a, .{
                    .name = tm.key,
                    .err = @errorCast(re),
                    .why = try a.dupe(u8, local.text()),
                    .role = role,
                });
                ent.* = .{
                    .name = tm.key,
                    .shard = sh_i,
                    .parts = bindings,
                    .part_slices = try a.alloc([]const u8, bindings.len),
                    .digest = digestOf(hhex),
                    .record = null,
                };
            },
        }
    }
    const computed_w = weightsSha256(text, ts, tensors) catch |err| return refuse(why, err, "meta.weights_sha256: invalid", .{});
    const w_hex = ws.string() orelse "";
    if (!fitq.isLowerHex64(w_hex) or !std.mem.eql(u8, &computed_w, &digestOf(w_hex))) {
        return refuse(why, error.WeightsMismatch, "meta.weights_sha256: mismatch", .{});
    }
    return .{
        .head = .{
            .text = text,
            .root = root,
            .meta = meta,
            .tensors = tensors,
            .snapshot = snap,
            .shards = shards.list,
            .records = known.items,
            .skipped = skips.items,
            .weights_sha256 = computed_w,
            .total_shard_bytes = shards.total,
        },
        .entries = entries,
    };
}

fn checkPartEntry(r: *const Record, logical: []const u8, e: ShardEntry, why: ?*Why) Refusal!void {
    const n = r.shape[0];
    const k = r.shape[1];
    const sw = (std.math.add(u64, n, 31) catch return error.BadShape) / 32;
    const ok: bool = switch (r.kind) {
        .@"packed" => if (std.mem.eql(u8, logical, "streams"))
            e.dtype == .U32 and e.rank == 3 and e.shape[0] == k / 16 and e.shape[1] == n / 16 and e.shape[2] == r.code2.?.spec().W
        else if (std.mem.eql(u8, logical, "s_row"))
            e.dtype == .F32 and e.rank == 1 and e.shape[0] == n
        else
            std.mem.eql(u8, logical, "out_signs") and e.dtype == .U32 and e.rank == 1 and e.shape[0] == sw,
        .plain8 => if (std.mem.eql(u8, logical, "u8"))
            e.dtype == .U8 and e.rank == 2 and e.shape[0] == n and e.shape[1] == k
        else if (std.mem.eql(u8, logical, "s_row"))
            e.dtype == .F32 and e.rank == 1 and e.shape[0] == n
        else
            std.mem.eql(u8, logical, "out_signs") and e.dtype == .U32 and e.rank == 1 and e.shape[0] == sw,
        .int8row => if (std.mem.eql(u8, logical, "u8"))
            e.dtype == .U8 and e.rank == 2 and e.shape[0] == n and e.shape[1] == k
        else
            std.mem.eql(u8, logical, "scale") and (e.dtype == .F16 or e.dtype == .F32) and e.rank == 1 and e.shape[0] == n,
        .packedrow => if (std.mem.eql(u8, logical, "streams"))
            e.dtype == .U32 and e.rank == 2 and e.shape[0] == n and e.shape[1] == try packedRowWords(r.code2.?.spec(), k)
        else
            std.mem.eql(u8, logical, "scale") and e.dtype == .F16 and e.rank == 1 and e.shape[0] == n,
        .signs => std.mem.eql(u8, logical, "bits") and e.dtype == .U32 and e.rank == 1 and e.shape[0] == sw,
        .exact => std.mem.eql(u8, logical, "data") and e.dtype == r.dtype.? and e.rank == r.rank and std.mem.eql(usize, e.shape[0..e.rank], r.shape[0..r.rank]),
    };
    if (!ok) return refuse(why, error.BadPartSize, "tensors['{s}'].parts['{s}']: safetensors dtype/shape mismatch", .{ r.name, logical });
}

const PartLoc = struct { si: usize, entry: ShardEntry };

fn findPartInHeaders(headers: []const ShardHeader, shard_hint: ?usize, st_name: []const u8, rec_name: []const u8, why: ?*Why) Refusal!PartLoc {
    if (shard_hint) |si| {
        return .{ .si = si, .entry = headers[si].get(st_name) orelse return refuse(why, error.BadParts, "tensors['{s}']: part '{s}' missing in shard {d}", .{ rec_name, st_name, si }) };
    }
    var found: ?PartLoc = null;
    for (headers, 0..) |h, si| {
        if (h.get(st_name)) |e| {
            if (found != null) return refuse(why, error.BadShards, "tensors['{s}']: part '{s}' ambiguous across shards", .{ rec_name, st_name });
            found = .{ .si = si, .entry = e };
        }
    }
    return found orelse refuse(why, error.BadParts, "tensors['{s}']: part '{s}' missing from shards", .{ rec_name, st_name });
}

fn readManifestFile(gpa: Allocator, io: Io, dir: []const u8, why: ?*Why) ![]u8 {
    const is_v2 = isDir(io, dir) catch |err| return switch (err) {
        error.AmbiguousFolder => refuse(why, error.AmbiguousFolder, "folder mixes model.fitq with fitq_manifest.json", .{}),
        error.NotRegularFile => refuse(why, error.NotRegularFile, "fitq_manifest.json: not a regular file", .{}),
        else => err,
    };
    if (!is_v2) return refuse(why, error.MissingManifest, "fitq_manifest.json: missing", .{});
    const path = try std.fs.path.join(gpa, &.{ dir, manifest_filename });
    defer gpa.free(path);
    const buf = Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_manifest_bytes)) catch |err| return switch (err) {
        error.StreamTooLong => refuse(why, error.BadHeaderLength, "fitq_manifest.json: exceeds size limit", .{}),
        else => err,
    };
    if (buf.len == 0) {
        gpa.free(buf);
        return refuse(why, error.BadHeaderLength, "fitq_manifest.json: empty", .{});
    }
    return buf;
}

/// Header-only FITQ 2.0 check: manifest canonicality, signature, `weights_sha256`,
/// competing-file refusal, and shard safetensors header geometry.
pub fn readHeader(gpa: Allocator, io: Io, dir: []const u8, why: ?*Why) !Header {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const raw = try readManifestFile(gpa, io, dir, why);
    defer gpa.free(raw);
    const pm = try parseManifest(a, try a.dupe(u8, raw), false, why);
    var d = try openDirPath(io, dir, .{ .iterate = true });
    defer d.close(io);
    try checkNoCompetingFiles(io, d, pm.head.shards, why);
    const hdrs = try gpa.alloc(ShardHeader, pm.head.shards.len);
    defer gpa.free(hdrs);
    var opened: usize = 0;
    defer for (hdrs[0..opened]) |*h| h.deinit();
    for (pm.head.shards, 0..) |sh, si| {
        const sp = try std.fs.path.join(gpa, &.{ dir, sh.file });
        defer gpa.free(sp);
        hdrs[si] = ShardHeader.readFromFile(gpa, io, sp) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else refuse(why, error.BadShards, "meta.shards[{d}] '{s}': bad safetensors header", .{ si, sh.file });
        };
        opened += 1;
        if (hdrs[si].file_size != sh.bytes or hdrs[si].data_offset != sh.data_offset) {
            return refuse(why, error.BadShards, "meta.shards[{d}] '{s}': bytes/data_offset mismatch", .{ si, sh.file });
        }
    }
    for (pm.entries) |ent| {
        for (ent.parts) |pb| {
            const loc = try findPartInHeaders(hdrs, ent.shard, pb.st_name, ent.name, why);
            if (ent.record) |r| try checkPartEntry(r, pb.logical, loc.entry, why);
        }
    }
    return .{ .arena = arena, .head = pm.head };
}

fn hashBytes(h: *Sha256, bytes: []const u8) void {
    var i: usize = 0;
    while (i < bytes.len) : (i += 1 << 24) h.update(bytes[i..@min(bytes.len, i + (1 << 24))]);
}

fn checkEntryValues(ent: *const Entry2, why: *Why) ?Refusal {
    var h = Sha256.init(.{});
    for (ent.part_slices) |s| hashBytes(&h, s);
    if (!std.mem.eql(u8, &h.finalResult(), &ent.digest)) {
        return refuse(why, error.TensorHashMismatch, "meta.tensor_sha256['{s}']: part hash mismatch", .{ent.name});
    }
    const r = ent.record orelse return null;
    if (r.kind == .@"packed" or r.kind == .plain8) {
        var i: usize = 0;
        while (i < r.parts.s_row.len) : (i += 4) {
            if (!isNormalPositiveF32(std.mem.readInt(u32, r.parts.s_row[i..][0..4], .little))) {
                return refuse(why, error.BadRowScale, "tensors['{s}'].parts['s_row']: row {d} not normal positive FP32", .{ r.name, i / 4 });
            }
        }
    }
    if (r.kind == .packedrow) {
        const s = r.code2.?.spec();
        const width = r.shape[1];
        const row_bytes = 4 * (packedRowWords(s, width) catch unreachable);
        for (0..r.shape[0]) |row| {
            if (!isPositiveF16(std.mem.readInt(u16, r.parts.scale[row * 2 ..][0..2], .little))) {
                return refuse(why, error.BadRowScale, "tensors['{s}'].parts['scale']: row {d} not finite positive FP16", .{ r.name, row });
            }
            if (!packedRowPaddingIsZero(s, width, r.parts.streams[row * row_bytes ..][0..row_bytes])) {
                return refuse(why, error.BadPadBits, "tensors['{s}'].parts['streams']: row {d} has non-zero tail padding", .{ r.name, row });
            }
        }
    }
    if (r.parts.out_signs.len > 0 and r.shape[0] % 32 != 0) {
        const last = std.mem.readInt(u32, r.parts.out_signs[r.parts.out_signs.len - 4 ..][0..4], .little);
        if ((last >> @intCast(r.shape[0] % 32)) != 0) {
            return refuse(why, error.BadSignBits, "tensors['{s}'].parts['out_signs']: non-zero unused sign bits", .{r.name});
        }
    }
    if (r.parts.bits.len > 0 and r.shape[0] % 32 != 0) {
        const last = std.mem.readInt(u32, r.parts.bits[r.parts.bits.len - 4 ..][0..4], .little);
        if ((last >> @intCast(r.shape[0] % 32)) != 0) {
            return refuse(why, error.BadSignBits, "tensors['{s}'].parts['bits']: non-zero unused sign bits", .{r.name});
        }
    }
    if (r.kind == .exact and r.dtype.? == .BOOL) {
        for (r.parts.data, 0..) |b, i| {
            if (b > 1) return refuse(why, error.BadBool, "tensors['{s}'].parts['data']: BOOL byte {d} is {d}", .{ r.name, i, b });
        }
    }
    return null;
}

const VerifyJob = struct {
    entries: []const Entry2,
    next: std.atomic.Value(usize) = .init(0),
    results: []?Refusal,
    whys: []Why,

    fn run(job: *VerifyJob) void {
        while (true) {
            const idx = job.next.fetchAdd(1, .monotonic);
            if (idx >= job.entries.len) return;
            job.results[idx] = checkEntryValues(&job.entries[idx], &job.whys[idx]);
        }
    }
};

const ShardVerifyJob = struct {
    shards: []const ShardFile,
    meta: []const ShardMeta,
    next: std.atomic.Value(usize) = .init(0),
    results: []?Refusal,
    whys: []Why,

    fn run(job: *ShardVerifyJob) void {
        while (true) {
            const si = job.next.fetchAdd(1, .monotonic);
            if (si >= job.shards.len) return;
            var h = Sha256.init(.{});
            hashBytes(&h, job.shards[si].mapped);
            if (!std.mem.eql(u8, &h.finalResult(), &job.meta[si].sha256)) {
                job.results[si] = refuse(&job.whys[si], error.ShardHashMismatch, "meta.shards[{d}] '{s}': sha256 mismatch", .{ si, job.meta[si].file });
            } else {
                job.results[si] = null;
            }
        }
    }
};

fn defaultVerifyThreads() usize {
    const cpu_n = std.Thread.getCpuCount() catch 4;
    return @min(@max(cpu_n, 4), 16);
}

fn verifyShardsAndEntries(gpa: Allocator, shards: []const ShardFile, meta: []const ShardMeta, entries: []const Entry2, threads: usize, why: ?*Why) !void {
    if (shards.len > 0) {
        const s_results = try gpa.alloc(?Refusal, shards.len);
        defer gpa.free(s_results);
        const s_whys = try gpa.alloc(Why, shards.len);
        defer gpa.free(s_whys);
        var sjob: ShardVerifyJob = .{ .shards = shards, .meta = meta, .results = s_results, .whys = s_whys };
        const n_s_workers = @min(@max(threads, 1), shards.len) - 1;
        const s_pool = try gpa.alloc(?std.Thread, n_s_workers);
        defer gpa.free(s_pool);
        for (s_pool) |*t| t.* = std.Thread.spawn(.{}, ShardVerifyJob.run, .{&sjob}) catch null;
        sjob.run();
        for (s_pool) |t| {
            if (t) |th| th.join();
        }
        for (s_results, s_whys) |res, *w| {
            if (res) |err| return refuse(why, err, "{s}", .{w.text()});
        }
    }
    const results = try gpa.alloc(?Refusal, entries.len);
    defer gpa.free(results);
    const whys = try gpa.alloc(Why, entries.len);
    defer gpa.free(whys);
    var job: VerifyJob = .{ .entries = entries, .results = results, .whys = whys };
    const n_workers = @min(@max(threads, 1), @max(entries.len, 1)) - 1;
    const pool = try gpa.alloc(?std.Thread, n_workers);
    defer gpa.free(pool);
    for (pool) |*t| t.* = std.Thread.spawn(.{}, VerifyJob.run, .{&job}) catch null;
    job.run();
    for (pool) |t| {
        if (t) |th| th.join();
    }
    for (results, whys) |res, *w| {
        if (res) |err| return refuse(why, err, "{s}", .{w.text()});
    }
}

/// Opens a FITQ 2.0 folder, mmaps all shards, binds `Record.parts` slices, and runs integrity/value checks.
pub fn open(gpa: Allocator, io: Io, dir: []const u8, options: Options) !Container {
    const why = options.why;
    const raw = try readManifestFile(gpa, io, dir, why);
    defer gpa.free(raw);
    if (options.check_config) try checkConfig(gpa, io, dir, why);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const pm = try parseManifest(a, try a.dupe(u8, raw), options.every, why);
    var d = try openDirPath(io, dir, .{ .iterate = true });
    defer d.close(io);
    try checkNoCompetingFiles(io, d, pm.head.shards, why);

    const shards = try gpa.alloc(ShardFile, pm.head.shards.len);
    errdefer gpa.free(shards);
    var opened: usize = 0;
    errdefer for (shards[0..opened]) |*sf| sf.close();
    for (pm.head.shards, 0..) |sh, si| {
        const sp = try std.fs.path.join(gpa, &.{ dir, sh.file });
        defer gpa.free(sp);
        shards[si] = ShardFile.open(gpa, io, sp) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else refuse(why, error.BadShards, "meta.shards[{d}] '{s}': failed to open shard", .{ si, sh.file });
        };
        opened += 1;
        if (shards[si].header.file_size != sh.bytes or shards[si].header.data_offset != sh.data_offset) {
            return refuse(why, error.BadShards, "meta.shards[{d}] '{s}': bytes/data_offset mismatch", .{ si, sh.file });
        }
    }

    const hdrs = try gpa.alloc(ShardHeader, shards.len);
    defer gpa.free(hdrs);
    for (shards, hdrs) |sf, *h| h.* = sf.header;
    for (pm.entries) |*ent| {
        const refs = try a.alloc(PartRef, ent.parts.len);
        for (ent.parts, refs, 0..) |pb, *ref, pi| {
            const loc = try findPartInHeaders(hdrs, ent.shard, pb.st_name, ent.name, why);
            if (ent.record) |r| try checkPartEntry(r, pb.logical, loc.entry, why);
            const sf = &shards[loc.si];
            const start: usize = @intCast(sf.header.data_offset + loc.entry.begin);
            const end: usize = @intCast(sf.header.data_offset + loc.entry.end);
            const bytes = sf.mapped[start..end];
            ent.part_slices[pi] = bytes;
            ref.* = .{ .name = pb.logical, .shard_idx = loc.si, .offset = loc.entry.begin, .nbytes = loc.entry.end - loc.entry.begin };
            if (ent.record) |r| {
                inline for (.{ "streams", "s_row", "out_signs", "u8", "scale", "data", "bits" }) |fnm| {
                    if (std.mem.eql(u8, pb.logical, fnm)) {
                        @field(r.parts, fnm) = bytes;
                    }
                }
            }
        }
        if (ent.record) |r| r.refs = refs;
    }

    if (options.verify_payload) {
        var manifest_sha256: [32]u8 = undefined;
        Sha256.hash(raw, &manifest_sha256, .{});
        const shards_digest = computeShardsDigest(shards);
        verify_flight_mu.lock();
        defer verify_flight_mu.unlock();
        const already_verified = options.reuse_verified and if (shards_digest) |sd|
            isContainerVerified(pm.head.weights_sha256, manifest_sha256, sd, pm.head.total_shard_bytes, shards.len, options.every)
        else
            false;
        if (!already_verified) {
            try verifyShardsAndEntries(gpa, shards, pm.head.shards, pm.entries, options.threads orelse defaultVerifyThreads(), why);
            if (shards_digest) |sd| {
                markContainerVerified(pm.head.weights_sha256, manifest_sha256, sd, pm.head.total_shard_bytes, shards.len, options.every);
            }
        }
    }
    return .{
        .gpa = gpa,
        .arena = arena,
        .shards = shards,
        .head = pm.head,
    };
}
