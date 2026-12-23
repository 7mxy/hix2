// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
//! FITQ 2.0 host conformance tests: 15-code + `plain8` decode, golden vectors,
//! `input_major` tile order, ABI descriptor checks, `"2.0-dev"` vs `"2.0"` snapshots,
//! calibrated per-tensor `unit`, sharded manifest open, and negative validation refusals.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const abi = @import("abi");
const fitq2 = @import("../loader/fitq2.zig");
const t = std.testing;

fn xorshiftWords(comptime n: usize) [n * 4]u8 {
    var out: [n * 4]u8 = undefined;
    var x: u32 = 0x12345678;
    for (0..n) |i| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        std.mem.writeInt(u32, out[4 * i ..][0..4], x, .little);
    }
    return out;
}

const TileVec = struct { code: fitq2.Code, q16: [16]u8, sum: u32, check: u32, sr0: u32, w8: [8]u32 };

const tile_vectors = [_]TileVec{
    .{ .code = .fq0p5, .q16 = .{ 1, 3, 2, 3, 1, 1, 1, 3, 0, 1, 2, 0, 1, 0, 1, 1 }, .sum = 360, .check = 0x0000B4AD, .sr0 = 0x3EAAAAAB, .w8 = .{ 0xBE007FF7, 0x3EC0BFF3, 0x3E007FF7, 0x3EC0BFF3, 0xBE007FF7, 0xBE007FF7, 0xBE007FF7, 0x3EC0BFF3 } },
    .{ .code = .fq0p75, .q16 = .{ 2, 2, 1, 1, 1, 1, 1, 1, 2, 0, 1, 0, 1, 0, 2, 1 }, .sum = 268, .check = 0x0000862D, .sr0 = 0x3EAAAAAB, .w8 = .{ 0x3EDAF603, 0x3EDAF603, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000 } },
    .{ .code = .fq1, .q16 = .{ 5, 10, 0, 5, 4, 9, 9, 0, 8, 10, 15, 5, 0, 7, 1, 15 }, .sum = 1871, .check = 0x0003C452, .sr0 = 0x3EAAAAAB, .w8 = .{ 0xBE32D1F3, 0x3E32D1F3, 0xBF061D76, 0xBE32D1F3, 0xBE7A5922, 0x3DD6958B, 0x3DD6958B, 0xBF061D76 } },
    .{ .code = .fq1p25, .q16 = .{ 21, 18, 15, 20, 28, 5, 3, 9, 13, 17, 19, 25, 3, 13, 15, 10 }, .sum = 3997, .check = 0x0007DD02, .sr0 = 0x3EAAAAAB, .w8 = .{ 0x3E98AD26, 0x3E18AD26, 0x00000000, 0x3E7E75E8, 0x3F25663E, 0xBEFE75E8, 0xBF18AD26, 0xBE98AD26 } },
    .{ .code = .fq1p5, .q16 = .{ 22, 12, 12, 14, 6, 9, 16, 21, 17, 17, 24, 17, 9, 26, 14, 16 }, .sum = 3803, .check = 0x00077919, .sr0 = 0x3EAAAAAB, .w8 = .{ 0x3EB396A3, 0xBE19EED6, 0xBE19EED6, 0xBD4D3E72, 0xBEE6E640, 0xBE99EED6, 0x3D4D3E72, 0x3E99EED6 } },
    .{ .code = .fq1p75, .q16 = .{ 20, 25, 13, 23, 10, 27, 6, 8, 29, 18, 19, 20, 17, 20, 8, 8 }, .sum = 3891, .check = 0x00079329, .sr0 = 0x3EAAAAAB, .w8 = .{ 0x3E8970AC, 0x3F0970AC, 0xBDDBE77A, 0x3EDBE77A, 0xBE8970AC, 0x3F24ED9B, 0xBEF76468, 0xBEC06A8B } },
    .{ .code = .fq2, .q16 = .{ 24, 23, 20, 32, 16, 27, 33, 31, 17, 28, 22, 14, 26, 22, 23, 27 }, .sum = 5812, .check = 0x000B6203, .sr0 = 0x3D0BF8FA, .w8 = .{ 0x3BD25EC0, 0x3B0C3F2B, 0xBC2F4EF6, 0x3D268B03, 0xBCE3E6A6, 0x3C9DC710, 0x3D3812E8, 0x3D15031E } },
    .{ .code = .fq2p5, .q16 = .{ 35, 21, 6, 31, 16, 26, 35, 15, 29, 31, 26, 10, 31, 16, 27, 20 }, .sum = 5853, .check = 0x000B6044, .sr0 = 0x3C94C189, .w8 = .{ 0x3CF233B8, 0xBB688391, 0xBD1FDA74, 0x3CA4B287, 0xBC7BE3DD, 0x3C07A215, 0x3CF233B8, 0xBC91523B } },
    .{ .code = .fq3, .q16 = .{ 9, 15, 13, 25, 16, 25, 28, 19, 15, 26, 23, 16, 23, 11, 30, 26 }, .sum = 4949, .check = 0x0009DB57, .sr0 = 0x3D0D7932, .w8 = .{ 0xBD52DD1A, 0xBCA8B0E2, 0xBCFD0953, 0x3CFD0953, 0xBC7D0953, 0x3CFD0953, 0x3D3DC6FF, 0x00000000 } },
    .{ .code = .fq3p5, .q16 = .{ 6, 14, 24, 21, 13, 13, 39, 31, 21, 26, 26, 18, 26, 27, 29, 20 }, .sum = 5395, .check = 0x000A6906, .sr0 = 0x3C9C1286, .w8 = .{ 0xBD2A45D1, 0xBC9EEBD5, 0x3C0837DB, 0x00000000, 0xBCB59FCF, 0xBCB59FCF, 0x3D4C53C8, 0x3CE307C2 } },
    .{ .code = .fq4, .q16 = .{ 32, 31, 20, 36, 16, 31, 45, 43, 21, 28, 22, 14, 34, 26, 31, 39 }, .sum = 7444, .check = 0x000E8E63, .sr0 = 0x3EAAAAAB, .w8 = .{ 0x3E0F98F9, 0x3DCD23AC, 0xBEAE5E53, 0x3E99DAC2, 0xBF00364C, 0x3DCD23AC, 0x3F293D6E, 0x3F14B9DE } },
    .{ .code = .fq4p5, .q16 = .{ 47, 29, 6, 35, 28, 38, 39, 27, 41, 43, 30, 18, 39, 24, 31, 20 }, .sum = 7437, .check = 0x000E4E68, .sr0 = 0x3CE93179, .w8 = .{ 0x3D852C19, 0x3AE65A1D, 0xBDA1F75D, 0x3CBB2938, 0xBAE65A1D, 0x3D08C582, 0x3D172B23, 0xBBACC396 } },
    .{ .code = .fq5, .q16 = .{ 110, 134, 108, 163, 78, 108, 139, 131, 103, 133, 102, 98, 125, 116, 113, 143 }, .sum = 29464, .check = 0x00395CEA, .sr0 = 0x3D4FA646, .w8 = .{ 0xBBF6D180, 0x3D05B17A, 0xBC3241F9, 0x3DA64274, 0xBD7A3F14, 0xBC3241F9, 0x3D27F93E, 0x3CE2400B } },
    .{ .code = .fq5p5, .q16 = .{ 45, 64, 104, 123, 124, 96, 146, 129, 74, 94, 74, 50, 76, 170, 102, 39 }, .sum = 25405, .check = 0x0030E86D, .sr0 = 0x3CA53B5C, .w8 = .{ 0xBD272941, 0xBCD55459, 0x3BA591B4, 0x3CA26298, 0x3CA8C0D0, 0xBA98D543, 0x3D1A6CD1, 0x3CC897E8 } },
    .{ .code = .fq6, .q16 = .{ 110, 120, 111, 172, 90, 133, 155, 162, 103, 96, 133, 131, 135, 106, 123, 140 }, .sum = 31042, .check = 0x003C9528, .sr0 = 0x3B165AD1, .w8 = .{ 0xBA557D81, 0x00000000, 0xBA402427, 0x3B8AC4C7, 0xBB201E20, 0x3A8AC4C7, 0x3B3ACDD0, 0x3B602A2E } },
};

const sha256_vectors = [_]struct { code: fitq2.Code, sha: []const u8 }{
    .{ .code = .fq0p5, .sha = "c5a9922f5feafe38da74f9b912735f837dc8a1525357e64a6cf4b3e1e698f161" },
    .{ .code = .fq0p75, .sha = "372e7d4abcb125ae53b9cc2e85a4945d91f59f1610f487ba39f40c5ca3b234c6" },
    .{ .code = .fq1, .sha = "02aa98b573a890c9c8fffa293a70e58f90108b92872a88ab3bf3d83e1e7b7e28" },
    .{ .code = .fq1p25, .sha = "992e9c5793df2bc41eae9c911e2d31acd41c494500257b2f2ac14098f9d4f6f6" },
    .{ .code = .fq1p5, .sha = "be686f918013246574560c189031a01c0e4bf990038c4ef17f5f8c8f701b1701" },
    .{ .code = .fq1p75, .sha = "ed3fd012903dd76d55031ba3a2da410ba3d7d26383442902e52024067baf999c" },
    .{ .code = .fq2, .sha = "07ac8c524bb544d8a4cef7c885c2636e80e932ce19a1f0749135fb40cdc6a184" },
    .{ .code = .fq2p5, .sha = "f9e668e159228a7c4d40eb6f8b91bd162d63ba3287af559b852038a37a12121b" },
    .{ .code = .fq3, .sha = "00aa0d66258d3b65020de98fef1c3773b72e4ab8afd867a2397cd0f2b05c76dd" },
    .{ .code = .fq3p5, .sha = "34fbdf441716b3c82c141cd6d9e84a7d311984729bdf569d5b9cb09007153374" },
    .{ .code = .fq4, .sha = "4eea9e7590868ffb827f4916e0fc214755cc938d8fc71e42ea2afde267236d99" },
    .{ .code = .fq4p5, .sha = "96fa36f4a473060752f4c24fea1a7bd6e5e1806b1366e85ff4aec5dcfb88b1f7" },
    .{ .code = .fq5, .sha = "7c6e451f62e23c4c25d4af4d51cebb0322a25122b18f75ce440932d8bfd4bfba" },
    .{ .code = .fq5p5, .sha = "3b02281d00a0df2552d8f16f109230ffd433ebf8d8afa8f1ee3d96e1a1d9e706" },
    .{ .code = .fq6, .sha = "be7c335ae67f6174274b5279b96172dbd51c64435f5eea4ae46796c92b6bf938" },
};

test "FITQ 2.0 codes: 15-code invariants, golden vectors, 256-tile SHA-256, and ABI" {
    try t.expectEqual(@as(usize, 64), @sizeOf(abi.Hix2FitqDesc));
    try t.expectEqual(@as(usize, 64), @sizeOf(abi.Hix2FitqQuantA8Blk128Args));
    try t.expectEqual(@as(u32, 0), abi.HIX2_FITQ_CODE_T2);
    try t.expectEqual(@as(u32, 7), abi.HIX2_FITQ_CODE_PLAIN8);
    try t.expectEqual(@as(u32, 16), abi.HIX2_FITQ_CODE_FQ0P5);
    try t.expectEqual(@as(u32, 30), abi.HIX2_FITQ_CODE_FQ6);
    try t.expectEqual(@as(u32, 31), abi.HIX2_FITQ_CODE_V2_PLAIN8);
    try t.expectEqual(@as(u32, 31), fitq2.abiCodeFor(null));

    const words = xorshiftWords(48);
    try t.expectEqual(@as(usize, 15), std.enums.values(fitq2.Code).len);
    for (tile_vectors, sha256_vectors) |v, sv| {
        try t.expectEqual(v.code, sv.code);
        try t.expectEqual(v.code, fitq2.Code.parse(v.code.name()).?);
        try t.expect(!fitq2.isV1ForbiddenName(v.code.name()));
        try t.expectEqual(v.code == .fq5 or v.code == .fq5p5 or v.code == .fq6, v.code.xor80ForSdot4());
        try t.expectEqual(abi.HIX2_FITQ_CODE_V2_BASE + @as(u32, @backingInt(v.code)), fitq2.abiCodeFor(v.code));
        const s = v.code.spec();
        try t.expectEqual(@as(usize, s.W), s.coarseWords() + s.fineWords());
        try t.expectEqual(@as(usize, 0), (s.steps() * s.kS) % 32);
        try t.expect(fitq2.isNormalPositiveF32(s.unit_bits));
        const max_q: usize = @as(usize, s.sc) * s.fam.cmax() + @as(usize, s.delta) * ((@as(usize, 1) << @intCast(s.f_bits)) - 1);
        try t.expectEqual(@as(f64, @floatFromInt(max_q)) / 2.0, s.centre());
        try t.expectEqual(max_q > 127, v.code.xor80ForSdot4());

        var q: [256]u8 = undefined;
        fitq2.decodeTile(v.code, words[0 .. @as(usize, s.W) * 4], &q);
        try t.expectEqualSlices(u8, &v.q16, q[0..16]);
        var sum: u32 = 0;
        var chk: u32 = 0;
        for (q, 1..) |xv, p| {
            sum += xv;
            chk +%= @as(u32, @intCast(p)) *% xv;
        }
        try t.expectEqual(v.sum, sum);
        try t.expectEqual(v.check, chk);
        const sr0: f32 = @bitCast(v.sr0);
        for (v.w8, q[0..8]) |want, qv| {
            try t.expectEqual(want, @as(u32, @bitCast(fitq2.weight(s, qv, s.unit32(), sr0))));
        }

        const zero: [48 * 4]u8 = @splat(0);
        fitq2.decodeTile(v.code, zero[0 .. @as(usize, s.W) * 4], &q);
        try t.expect(std.mem.allEqual(u8, &q, 0));

        var x: u32 = 0x12345678;
        var h = Sha256.init(.{});
        var tbuf: [48 * 4]u8 = undefined;
        for (0..256) |_| {
            for (0..s.W) |i| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                std.mem.writeInt(u32, tbuf[4 * i ..][0..4], x, .little);
            }
            fitq2.decodeTile(v.code, tbuf[0 .. @as(usize, s.W) * 4], &q);
            h.update(&q);
        }
        var hex: [64]u8 = undefined;
        _ = std.fmt.bufPrint(&hex, "{x}", .{h.finalResult()}) catch unreachable;
        try t.expectEqualStrings(sv.sha, &hex);
    }

    for ([_][]const u8{ "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6" }) |v1| {
        try t.expect(fitq2.Code.parse(v1) == null);
        try t.expect(fitq2.isV1ForbiddenName(v1));
    }
    try t.expect(fitq2.Code.parse("plain8") == null);
}

test "FITQ 2.0 decode: input-major tile order, plain8, and FP64 Hadamard original unrotation" {
    const n: usize = 32;
    const k: usize = 32;
    const s = fitq2.Code.fq4.spec();
    const tb = @as(usize, s.W) * 4;
    var streams: [4 * 32 * 4]u8 = @splat(0);
    const tile_words = xorshiftWords(32);
    // Place non-zero tile at [tk=1, tn=0] (cols 16..31, rows 0..15) to verify input-major indexing.
    @memcpy(streams[(1 * 2 + 0) * tb ..][0..tb], tile_words[0..tb]);
    var srow_bytes: [n * 4]u8 = undefined;
    for (0..n) |i| {
        std.mem.writeInt(u32, srow_bytes[4 * i ..][0..4], @bitCast(@as(f32, 0.25 + @as(f32, @floatFromInt(i)) * 0.01)), .little);
    }
    var rot: [n * k]f32 = undefined;
    fitq2.decodeMatrixRotated(.fq4, &streams, &srow_bytes, n, k, s.unit32(), &rot);
    var q0: [256]u8 = undefined;
    fitq2.decodeTile(.fq4, &tile_words, &q0);
    const sr0: f32 = @bitCast(std.mem.readInt(u32, srow_bytes[0..4], .little));
    try t.expectEqual(fitq2.weight(s, q0[0], s.unit32(), sr0), rot[0 * k + 16]);
    try t.expectEqual(fitq2.weight(s, 0, s.unit32(), sr0), rot[0 * k + 0]);

    var p8: [n * k]u8 = undefined;
    for (&p8, 0..) |*b, i| b.* = @intCast(120 + (i % 17));
    var sign_in_b: [4]u8 = undefined;
    var out_signs_b: [4]u8 = undefined;
    std.mem.writeInt(u32, &sign_in_b, 0xAAAA_5555, .little);
    std.mem.writeInt(u32, &out_signs_b, 0x0F0F_F0F0, .little);
    var orig: [n * k]f32 = undefined;
    var scratch: [n * k]f64 = undefined;
    fitq2.decodeMatrixOriginal(null, &p8, &srow_bytes, &sign_in_b, &out_signs_b, n, k, 16, 16, 0, &orig, &scratch);

    var check_rot: [n * k]f32 = undefined;
    fitq2.decodeMatrixRotated(null, &p8, &srow_bytes, n, k, 0, &check_rot);
    var back: [n * k]f64 = undefined;
    for (&back, orig) |*d, v| d.* = v;
    for (0..n) |r| {
        if (fitq2.signBit(&out_signs_b, r) == 1) {
            for (back[r * k ..][0..k]) |*v| v.* *= -1.0;
        }
    }
    var ri: usize = 0;
    while (ri < n) : (ri += 16) {
        for (0..k) |c| fitq2.hadamardF64(back[ri * k + c ..], 16, k);
    }
    for (0..n) |r| {
        for (0..k) |c| {
            if (fitq2.signBit(&sign_in_b, c) == 1) back[r * k + c] *= -1.0;
        }
        var ci: usize = 0;
        while (ci < k) : (ci += 16) fitq2.hadamardF64(back[r * k + ci ..], 16, 1);
    }
    for (check_rot, back) |want, got| try t.expectApproxEqAbs(want, @as(f32, @floatCast(got)), 1e-5);
}

const StPart = struct { st_name: []const u8, dtype: []const u8, shape: []const usize, data: []const u8 };

fn buildShard(a: std.mem.Allocator, parts: []const StPart) !struct { bytes: []u8, data_offset: u64, sha_hex: [64]u8 } {
    var hdr: std.ArrayList(u8) = .empty;
    try hdr.append(a, '{');
    var off: usize = 0;
    for (parts, 0..) |p, i| {
        if (i > 0) try hdr.append(a, ',');
        try hdr.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ p.st_name, p.dtype });
        for (p.shape, 0..) |d, di| {
            if (di > 0) try hdr.append(a, ',');
            try hdr.print(a, "{d}", .{d});
        }
        try hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + p.data.len });
        off += p.data.len;
    }
    try hdr.append(a, '}');
    const pad_total = std.mem.alignForward(usize, 8 + hdr.items.len, 256);
    const hlen = pad_total - 8;
    const out = try a.alloc(u8, pad_total + off);
    std.mem.writeInt(u64, out[0..8], hlen, .little);
    @memcpy(out[8..][0..hdr.items.len], hdr.items);
    @memset(out[8 + hdr.items.len .. pad_total], ' ');
    var cur = pad_total;
    for (parts) |p| {
        @memcpy(out[cur..][0..p.data.len], p.data);
        cur += p.data.len;
    }
    var dig: [32]u8 = undefined;
    Sha256.hash(out, &dig, .{});
    var hex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&hex, "{x}", .{dig}) catch unreachable;
    return .{ .bytes = out, .data_offset = pad_total, .sha_hex = hex };
}

fn shaHexSlices(slices: []const []const u8) [64]u8 {
    var h = Sha256.init(.{});
    for (slices) |s| h.update(s);
    var hex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&hex, "{x}", .{h.finalResult()}) catch unreachable;
    return hex;
}

const zeros64 = "0000000000000000000000000000000000000000000000000000000000000000";

fn signManifest(a: std.mem.Allocator, unsigned_with_zero_sig: []const u8) ![]u8 {
    var dig: [32]u8 = undefined;
    Sha256.hash(unsigned_with_zero_sig, &dig, .{});
    var hex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&hex, "{x}", .{dig}) catch unreachable;
    const needle = "\"signature\":\"" ++ zeros64 ++ "\"";
    const at = std.mem.indexOf(u8, unsigned_with_zero_sig, needle) orelse return error.TestUnexpectedResult;
    const out = try a.dupe(u8, unsigned_with_zero_sig);
    @memcpy(out[at + "\"signature\":\"".len ..][0..64], &hex);
    return out;
}

const SynthOpts = struct {
    snapshot: []const u8 = "2.0-dev",
    two_shards: bool = false,
    packed_code: []const u8 = "fq4",
    unit_f32_bits: u32 = 0x3DF62ACF,
    tile_order: []const u8 = "input_major",
    bad_srow_bits: ?u32 = null,
    bad_out_sign_bits: ?u32 = null,
    bad_in_sign_bits: ?u32 = null,
    shard_file_override: ?[]const u8 = null,
    extra_unknown_kind: bool = false,
    override_plain8_kind: ?[]const u8 = null,
    extra_meta_provenance: bool = false,
    required_feature: ?[]const u8 = null,
    tamper_sig: bool = false,
    tamper_weights_sha: bool = false,
    tamper_shard_byte: bool = false,
    tamper_tensor_sha: bool = false,
    bad_config_qc: bool = false,
    write_competing_v1: bool = false,
    write_unlisted_shard: bool = false,
};

const BuiltDir = struct { dir: []const u8, weights_sha: [32]u8, exact_bytes: []const u8, streams_bytes: []const u8 };

fn writeSynthV2(a: std.mem.Allocator, io: std.Io, tmp: std.testing.TmpDir, sub: []const u8, opt: SynthOpts) !BuiltDir {
    try tmp.dir.createDirPath(io, sub);
    var d = try tmp.dir.openDir(io, sub, .{});
    defer d.close(io);
    const cfg_text = if (opt.bad_config_qc)
        "{\"model_type\":\"test_v2\",\"quantization_config\":{\"quant_method\":\"mlx\",\"manifest\":\"fitq_manifest.json\"}}"
    else
        "{\"model_type\":\"test_v2\",\"quantization_config\":{\"manifest\":\"fitq_manifest.json\",\"quant_method\":\"fitq\",\"tile_order\":\"input_major\",\"version\":\"2.0-dev\"}}";
    try d.writeFile(io, .{ .sub_path = "config.json", .data = cfg_text });
    try d.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"version\":\"1.0\"}" });
    if (opt.write_competing_v1) try d.writeFile(io, .{ .sub_path = "model.fitq", .data = "FITQ" });
    if (opt.write_unlisted_shard) try d.writeFile(io, .{ .sub_path = "model-extra.safetensors", .data = "EXTRA" });

    var s_in: [4]u8 = undefined;
    std.mem.writeInt(u32, &s_in, opt.bad_in_sign_bits orelse 0x0000_A5A5, .little);
    const exact_data = try a.dupe(u8, &[_]u8{ 0x00, 0x3F, 0x80, 0x3F, 0x00, 0x40, 0x40, 0x40, 0x80, 0x40, 0xA0, 0x40, 0xC0, 0x40, 0xE0, 0x40 });
    const streams_data = try a.dupe(u8, &xorshiftWords(32));
    var srow_p: [16 * 4]u8 = undefined;
    for (0..16) |i| {
        std.mem.writeInt(u32, srow_p[4 * i ..][0..4], if (i == 3 and opt.bad_srow_bits != null) opt.bad_srow_bits.? else @bitCast(@as(f32, 0.5)), .little);
    }
    var out_s: [4]u8 = undefined;
    std.mem.writeInt(u32, &out_s, opt.bad_out_sign_bits orelse 0x0000_5A5A, .little);
    var p8_u8: [256]u8 = undefined;
    for (&p8_u8, 0..) |*b, i| b.* = @intCast(i);
    var srow_p8: [16 * 4]u8 = undefined;
    for (0..16) |i| std.mem.writeInt(u32, srow_p8[4 * i ..][0..4], @bitCast(@as(f32, 0.25)), .little);
    const fut_bytes = [_]u8{ 1, 2, 3, 4 };

    var s0_parts: std.ArrayList(StPart) = .empty;
    var s1_parts: std.ArrayList(StPart) = .empty;
    try s0_parts.append(a, .{ .st_name = "L0.in.core.k16.signs", .dtype = "U32", .shape = &.{1}, .data = &s_in });
    try s0_parts.append(a, .{ .st_name = "a.exact", .dtype = "BF16", .shape = &.{ 2, 4 }, .data = exact_data });
    try s0_parts.append(a, .{ .st_name = "b.packed.out_signs", .dtype = "U32", .shape = &.{1}, .data = &out_s });
    try s0_parts.append(a, .{ .st_name = "b.packed.s_row", .dtype = "F32", .shape = &.{16}, .data = &srow_p });
    try s0_parts.append(a, .{ .st_name = "b.packed.streams", .dtype = "U32", .shape = &.{ 1, 1, 32 }, .data = streams_data });
    const dst_p8 = if (opt.two_shards) &s1_parts else &s0_parts;
    try dst_p8.append(a, .{ .st_name = "c.plain8.s_row", .dtype = "F32", .shape = &.{16}, .data = &srow_p8 });
    try dst_p8.append(a, .{ .st_name = "c.plain8.q", .dtype = "U8", .shape = &.{ 16, 16 }, .data = &p8_u8 });
    if (opt.extra_unknown_kind) try dst_p8.append(a, .{ .st_name = "z.future.blob", .dtype = "U8", .shape = &.{4}, .data = &fut_bytes });

    const sh0 = try buildShard(a, s0_parts.items);
    const sh0_name = opt.shard_file_override orelse if (opt.two_shards) "model-00001-of-00002.safetensors" else "model.safetensors";
    var sh0_write = try a.dupe(u8, sh0.bytes);
    if (opt.tamper_shard_byte) sh0_write[sh0_write.len - 1] ^= 1;
    if (opt.shard_file_override == null) try d.writeFile(io, .{ .sub_path = sh0_name, .data = sh0_write });

    var shards_json: std.ArrayList(u8) = .empty;
    try shards_json.print(a, "[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"{s}\",\"group\":\"core\",\"sha256\":\"{s}\"}}", .{ sh0.bytes.len, sh0.data_offset, sh0_name, sh0.sha_hex });
    if (opt.two_shards) {
        const sh1 = try buildShard(a, s1_parts.items);
        try d.writeFile(io, .{ .sub_path = "model-00002-of-00002.safetensors", .data = sh1.bytes });
        try shards_json.print(a, ",{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"model-00002-of-00002.safetensors\",\"group\":\"core\",\"sha256\":\"{s}\"}}", .{ sh1.bytes.len, sh1.data_offset, sh1.sha_hex });
    }
    try shards_json.append(a, ']');

    const h_sign = shaHexSlices(&.{&s_in});
    var h_exact = shaHexSlices(&.{exact_data});
    if (opt.tamper_tensor_sha) h_exact[0] = if (h_exact[0] == 'a') 'b' else 'a';
    const h_packed = shaHexSlices(&.{ &out_s, &srow_p, streams_data });
    const h_plain8 = shaHexSlices(&.{ &srow_p8, &p8_u8 });
    const h_fut = shaHexSlices(&.{&fut_bytes});

    var tsha: std.ArrayList(u8) = .empty;
    try tsha.print(a, "{{\"L0.in.core.k16\":\"{s}\",\"a.exact\":\"{s}\",\"b.packed\":\"{s}\",\"c.plain8\":\"{s}\"", .{ h_sign, h_exact, h_packed, h_plain8 });
    if (opt.extra_unknown_kind) try tsha.print(a, ",\"z.future\":\"{s}\"", .{h_fut});
    try tsha.append(a, '}');

    const p8_sh: usize = if (opt.two_shards) 1 else 0;
    const unit_f32: f32 = @bitCast(opt.unit_f32_bits);
    const unit_str = try std.fmt.allocPrint(a, "{d}", .{@as(f64, unit_f32)});
    const unit_hex = try std.fmt.allocPrint(a, "{x:0>8}", .{opt.unit_f32_bits});
    const p8_kind = opt.override_plain8_kind orelse "plain8";

    var tensors: std.ArrayList(u8) = .empty;
    try tensors.print(a, "{{\"L0.in.core.k16\":{{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":16,\"parts\":{{\"bits\":\"L0.in.core.k16.signs\"}},\"role\":\"signs\",\"shape\":[16],\"shard\":0}}", .{});
    try tensors.print(a, ",\"a.exact\":{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{{\"data\":\"a.exact\"}},\"role\":\"native\",\"shape\":[2,4],\"shard\":0}}", .{});
    try tensors.print(a, ",\"b.packed\":{{\"L\":32,\"V\":4,\"centre\":28.5,\"code\":\"{s}\",\"effort\":\"default\",\"kS\":8,\"kind\":\"packed\",\"layer\":0,\"parts\":{{\"out_signs\":\"b.packed.out_signs\",\"s_row\":\"b.packed.s_row\",\"streams\":\"b.packed.streams\"}},\"role\":\"core\",\"rot_in\":16,\"rot_out\":16,\"shape\":[16,16],\"shard\":0,\"sign_in\":\"L0.in.core.k16\",\"tile_order\":\"{s}\",\"unit\":{s}}}", .{ opt.packed_code, opt.tile_order, unit_str });
    try tensors.print(a, ",\"c.plain8\":{{\"kind\":\"{s}\",\"layer\":0,\"parts\":{{\"s_row\":\"c.plain8.s_row\",\"u8\":\"c.plain8.q\"}},\"role\":\"core\",\"rot_in\":16,\"rot_out\":1,\"shape\":[16,16],\"shard\":{d},\"sign_in\":\"L0.in.core.k16\"}}", .{ p8_kind, p8_sh });
    if (opt.extra_unknown_kind) try tensors.print(a, ",\"z.future\":{{\"kind\":\"future_v3\",\"layer\":0,\"parts\":{{\"blob\":\"z.future.blob\"}},\"role\":\"future\",\"shape\":[4],\"shard\":{d}}}", .{p8_sh});
    try tensors.append(a, '}');

    var logical: std.ArrayList(u8) = .empty;
    try logical.print(a, "{{\"tensor_sha256\":{s},\"tensors\":{{\"L0.in.core.k16\":{{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":16,\"role\":\"signs\",\"shape\":[16]}},\"a.exact\":{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"native\",\"shape\":[2,4]}},\"b.packed\":{{\"L\":32,\"V\":4,\"centre\":28.5,\"code\":\"{s}\",\"effort\":\"default\",\"kS\":8,\"kind\":\"packed\",\"layer\":0,\"role\":\"core\",\"rot_in\":16,\"rot_out\":16,\"shape\":[16,16],\"sign_in\":\"L0.in.core.k16\",\"tile_order\":\"{s}\",\"unit\":\"{s}\"}},\"c.plain8\":{{\"kind\":\"{s}\",\"layer\":0,\"role\":\"core\",\"rot_in\":16,\"rot_out\":1,\"shape\":[16,16],\"sign_in\":\"L0.in.core.k16\"}}", .{ tsha.items, opt.packed_code, opt.tile_order, unit_hex, p8_kind });
    if (opt.extra_unknown_kind) try logical.appendSlice(a, ",\"z.future\":{\"kind\":\"future_v3\",\"layer\":0,\"role\":\"future\",\"shape\":[4]}");
    try logical.appendSlice(a, "}}");
    var wdig: [32]u8 = undefined;
    Sha256.hash(logical.items, &wdig, .{});
    var whex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&whex, "{x}", .{wdig}) catch unreachable;
    if (opt.tamper_weights_sha) whex[0] = if (whex[0] == 'a') 'b' else 'a';

    const extra_prov = if (opt.extra_meta_provenance)
        "\"code\":{\"name\":\"fq4\"},\"hout\":\"H128\",\"recipe\":\"calibrated\",\"rotation\":\"H128\",\"source_files\":[\"orig.safetensors\"],"
    else
        "";
    const req_feat = if (opt.required_feature) |rf|
        try std.fmt.allocPrint(a, "\"required_features\":[\"{s}\"],", .{rf})
    else
        "";

    const unsigned = try std.fmt.allocPrint(
        a,
        "{{\"format\":\"FITQ\",\"meta\":{{{s}\"names\":{{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"}},\"partial\":null,{s}\"shards\":{s},\"signature\":\"{s}\",\"snapshot\":\"{s}\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{s},\"tile_order\":\"{s}\",\"version\":2}}",
        .{ extra_prov, req_feat, shards_json.items, zeros64, opt.snapshot, tsha.items, whex, tensors.items, opt.tile_order },
    );
    const signed = try signManifest(a, unsigned);
    if (opt.tamper_sig) {
        const at = std.mem.indexOf(u8, signed, "\"signature\":\"") orelse return error.TestUnexpectedResult;
        const p = at + "\"signature\":\"".len;
        signed[p] = if (signed[p] == 'a') 'b' else 'a';
    }
    try d.writeFile(io, .{ .sub_path = fitq2.manifest_filename, .data = signed });
    return .{ .dir = try d.realPathFileAlloc(io, ".", a), .weights_sha = wdig, .exact_bytes = exact_data, .streams_bytes = streams_data };
}

test "FITQ 2.0 container: 1-shard vs 2-shard, 2.0-dev and 2.0 snapshots, calibrated unit, and makeDesc" {
    const io = t.io;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const one = try writeSynthV2(a, io, tmp, "one", .{});
    const two = try writeSynthV2(a, io, tmp, "two", .{ .two_shards = true });
    try t.expectEqualSlices(u8, &one.weights_sha, &two.weights_sha);
    try t.expect(try fitq2.isDir(io, one.dir));

    var why: fitq2.Why = .{};
    var hdr = try fitq2.readHeader(t.allocator, io, two.dir, &why);
    defer hdr.deinit();
    try t.expectEqualSlices(u8, &one.weights_sha, &hdr.head.weights_sha256);
    try t.expectEqualStrings("2.0-dev", hdr.head.snapshot);
    try t.expectEqual(@as(usize, 2), hdr.head.shards.len);
    try t.expectEqual(@as(usize, 4), hdr.head.records.len);

    var c2 = try fitq2.open(t.allocator, io, two.dir, .{ .why = &why });
    defer c2.close();
    const ex = c2.exactTensor("a.exact") orelse return error.TestUnexpectedResult;
    try t.expectEqualSlices(usize, &.{ 2, 4 }, ex.shape);
    try t.expectEqualSlices(u8, two.exact_bytes, ex.bytes);
    const pk = c2.record("b.packed") orelse return error.TestUnexpectedResult;
    try t.expectEqual(fitq2.Code.fq4, pk.code2.?);
    try t.expect(pk.s_row_f32 and pk.input_major);
    try t.expectEqualSlices(u8, two.streams_bytes, pk.parts.streams);

    const desc = try pk.makeDesc(0x1000, 0x2000, 0x3000, 0x4000);
    try t.expectEqual(abi.HIX2_FITQ_CODE_FQ4, desc.code);
    try t.expectEqual(abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_INPUT_MAJOR | abi.HIX2_FITQ_FLAG_OUT_ROT, desc.flags);
    try t.expectEqual(@as(u32, 0x3DF62ACF), desc.pad[0]);
    try t.expectEqual(@as(u32, 0), desc.pad[1]);

    // Live NemoChonk-style snapshot "2.0" with extra meta provenance keys and calibrated non-canonical unit.
    const cal_unit_bits: u32 = 0x3DF01234;
    const v20 = try writeSynthV2(a, io, tmp, "v20_cal", .{
        .snapshot = "2.0",
        .unit_f32_bits = cal_unit_bits,
        .extra_meta_provenance = true,
    });
    var cv20 = try fitq2.open(t.allocator, io, v20.dir, .{ .why = &why });
    defer cv20.close();
    try t.expectEqualStrings("2.0", cv20.head.snapshot);
    const pk_cal = cv20.record("b.packed") orelse return error.TestUnexpectedResult;
    const cal_desc = try pk_cal.makeDesc(0x10, 0x20, 0x30, 0x40);
    try t.expectEqual(cal_unit_bits, cal_desc.pad[0]);
    const p8 = cv20.record("c.plain8") orelse return error.TestUnexpectedResult;
    const p8_desc = try p8.makeDesc(0x10, 0x20, 0x30, 0x40);
    try t.expectEqual(abi.HIX2_FITQ_CODE_V2_PLAIN8, p8_desc.code);
    try t.expectEqual(abi.HIX2_FITQ_FLAG_V2, p8_desc.flags);
    try t.expectEqual(@as(u64, 0), p8_desc.out_signs_va);
}

test "FITQ 2.0 refusals: snapshot, tamper, bad scales/signs, v1 codes/kinds, competing files, skip" {
    const io = t.io;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var why: fitq2.Why = .{};

    // Unsupported snapshots rejected.
    for ([_][]const u8{ "1.0", "2.1" }, 0..) |bad_snap, idx| {
        const sub = try std.fmt.allocPrint(a, "snap_{d}", .{idx});
        const built = try writeSynthV2(a, io, tmp, sub, .{ .snapshot = bad_snap });
        try t.expectError(error.BadSnapshot, fitq2.open(t.allocator, io, built.dir, .{ .why = &why }));
    }

    // Tamper checks.
    const bad_sig = try writeSynthV2(a, io, tmp, "sig", .{ .tamper_sig = true });
    try t.expectError(error.SignatureMismatch, fitq2.open(t.allocator, io, bad_sig.dir, .{ .why = &why }));
    const bad_w = try writeSynthV2(a, io, tmp, "wsha", .{ .tamper_weights_sha = true });
    try t.expectError(error.WeightsMismatch, fitq2.open(t.allocator, io, bad_w.dir, .{ .why = &why }));
    const bad_sh = try writeSynthV2(a, io, tmp, "shb", .{ .tamper_shard_byte = true });
    try t.expectError(error.ShardHashMismatch, fitq2.open(t.allocator, io, bad_sh.dir, .{ .why = &why }));
    const bad_ts = try writeSynthV2(a, io, tmp, "tsha", .{ .tamper_tensor_sha = true });
    try t.expectError(error.TensorHashMismatch, fitq2.open(t.allocator, io, bad_ts.dir, .{ .why = &why }));

    // Subnormal, zero, negative, +Inf, NaN FP32 row scales refused.
    for ([_]u32{ 0x007F_FFFF, 0x0000_0000, 0xBF80_0000, 0x7F80_0000, 0x7FC0_0000 }, 0..) |bits, idx| {
        const sub = try std.fmt.allocPrint(a, "srow_{d}", .{idx});
        const built = try writeSynthV2(a, io, tmp, sub, .{ .bad_srow_bits = bits });
        try t.expectError(error.BadRowScale, fitq2.open(t.allocator, io, built.dir, .{ .why = &why }));
    }

    // Dirty unused sign pad bits refused on both out_signs and signs.bits.
    const bad_os = try writeSynthV2(a, io, tmp, "osign", .{ .bad_out_sign_bits = 0x0001_5A5A });
    try t.expectError(error.BadSignBits, fitq2.open(t.allocator, io, bad_os.dir, .{ .why = &why }));
    const bad_is = try writeSynthV2(a, io, tmp, "isign", .{ .bad_in_sign_bits = 0x8000_A5A5 });
    try t.expectError(error.BadSignBits, fitq2.open(t.allocator, io, bad_is.dir, .{ .why = &why }));

    // FITQ 1.0 codes t2..t6 and kinds int8row/packedrow unconditionally refused even when every == false.
    for ([_][]const u8{ "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6" }, 0..) |v1, idx| {
        const sub = try std.fmt.allocPrint(a, "v1_{d}", .{idx});
        const built = try writeSynthV2(a, io, tmp, sub, .{ .packed_code = v1 });
        try t.expectError(error.BadCode, fitq2.open(t.allocator, io, built.dir, .{ .every = false, .why = &why }));
    }
    for ([_][]const u8{ "int8row", "packedrow" }, 0..) |bad_k, idx| {
        const sub = try std.fmt.allocPrint(a, "badk_{d}", .{idx});
        const built = try writeSynthV2(a, io, tmp, sub, .{ .override_plain8_kind = bad_k });
        try t.expectError(error.ForbiddenKind, fitq2.open(t.allocator, io, built.dir, .{ .every = false, .why = &why }));
    }

    // Path traversal, bad tile_order, bad config.json, competing model.fitq, unlisted shard, required_features.
    for ([_][]const u8{ "../evil.safetensors", "sub/model.safetensors" }, 0..) |bad_f, idx| {
        const sub = try std.fmt.allocPrint(a, "trav_{d}", .{idx});
        const built = try writeSynthV2(a, io, tmp, sub, .{ .shard_file_override = bad_f });
        try t.expectError(error.BadShards, fitq2.open(t.allocator, io, built.dir, .{ .why = &why }));
    }
    const bad_to = try writeSynthV2(a, io, tmp, "tileord", .{ .tile_order = "row_major" });
    try t.expectError(error.BadTileOrder, fitq2.open(t.allocator, io, bad_to.dir, .{ .why = &why }));
    const bad_qc = try writeSynthV2(a, io, tmp, "badqc", .{ .bad_config_qc = true });
    try t.expectError(error.BadQuantConfig, fitq2.open(t.allocator, io, bad_qc.dir, .{ .why = &why }));
    const ambig = try writeSynthV2(a, io, tmp, "ambig", .{ .write_competing_v1 = true });
    try t.expectError(error.AmbiguousFolder, fitq2.isDir(io, ambig.dir));
    try t.expectError(error.AmbiguousFolder, fitq2.readHeader(t.allocator, io, ambig.dir, &why));
    const unlisted = try writeSynthV2(a, io, tmp, "unlisted", .{ .write_unlisted_shard = true });
    try t.expectError(error.AmbiguousFolder, fitq2.readHeader(t.allocator, io, unlisted.dir, &why));
    const req_f = try writeSynthV2(a, io, tmp, "reqf", .{ .required_feature = "future_op" });
    try t.expectError(error.UnsupportedFeature, fitq2.open(t.allocator, io, req_f.dir, .{ .why = &why }));

    // Unknown future kind: skipped when every == false (refused on lookup), refused when every == true.
    const fut = try writeSynthV2(a, io, tmp, "future", .{ .extra_unknown_kind = true });
    try t.expectError(error.UnknownKind, fitq2.open(t.allocator, io, fut.dir, .{ .every = true, .why = &why }));
    var cf = try fitq2.open(t.allocator, io, fut.dir, .{ .every = false, .why = &why });
    defer cf.close();
    try t.expectEqual(@as(usize, 1), cf.head.skipped.len);
    try t.expectError(error.UnknownKind, cf.index().lookup("z.future", &why));
}
