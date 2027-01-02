// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
//! FITQ 2.0 host conformance tests: 15-code + `plain8` decode, golden vectors,
//! `input_major` tile order, ABI descriptor checks, `"2.0-dev"` vs `"2.0"` snapshots,
//! calibrated per-tensor `unit`, sharded manifest open, and negative validation refusals.

const std = @import("std");
const builtin = @import("builtin");
const Sha256 = std.crypto.hash.sha2.Sha256;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const arena_mod = @import("../mem/arena.zig");
const expert_pager = @import("../mem/expert_pager.zig");
const fitq = @import("../loader/fitq.zig");
const fitq2 = @import("../loader/fitq2.zig");
const fitq2_loader = @import("qwen4/fitq2_loader.zig");
const fitq_common = @import("../loader/fitq_loader_common.zig");
const ds41_weights = @import("deepseek41/weights.zig");
const ds41_projection = @import("deepseek41/fitq2_projection.zig");
const ds41_experts = @import("deepseek41/fitq2_experts.zig");
const fitq2_twopass = @import("fitq2_twopass.zig");
const types = @import("qwen4/types.zig");
const ebpf_monitor = @import("../sched/ebpf_monitor.zig");
const t = std.testing;

test {
    _ = fitq2_twopass;
}

const xs32 = util.common.xs32;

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

    // FITQ 1.0 codes t2..t6 and malformed records are refused even when every == false.
    for ([_][]const u8{ "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6" }, 0..) |v1, idx| {
        const sub = try std.fmt.allocPrint(a, "v1_{d}", .{idx});
        const built = try writeSynthV2(a, io, tmp, sub, .{ .packed_code = v1 });
        try t.expectError(error.BadCode, fitq2.open(t.allocator, io, built.dir, .{ .every = false, .why = &why }));
    }
    const bad_pr = try writeSynthV2(a, io, tmp, "badk_packedrow", .{ .override_plain8_kind = "packedrow" });
    try t.expectError(error.UnknownRecordKey, fitq2.open(t.allocator, io, bad_pr.dir, .{ .every = false, .why = &why }));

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

test "FITQ 2.0 int8row embedding round-trip (F16 and F32 scales)" {
    const io = t.io;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "int8row_ok");
    var d = try tmp.dir.openDir(io, "int8row_ok", .{});
    defer d.close(io);
    try d.writeFile(io, .{
        .sub_path = "config.json",
        .data = "{\"model_type\":\"test_v2\",\"quantization_config\":{\"manifest\":\"fitq_manifest.json\",\"quant_method\":\"fitq\",\"tile_order\":\"input_major\",\"version\":\"2.0\"}}",
    });

    const rows: usize = 3;
    const cols: usize = 4;
    const u8_f16 = [_]u8{
        128, 129, 127, 255,
        0,   128, 130, 126,
        140, 116, 128, 132,
    };
    const sc_f16_vals = [_]f16{ 0.5, 0.25, 0.0 };
    var sc_f16_bytes: [rows * 2]u8 = undefined;
    for (sc_f16_vals, 0..) |v, i| std.mem.writeInt(u16, sc_f16_bytes[i * 2 ..][0..2], @bitCast(v), .little);

    const u8_f32 = [_]u8{
        130, 126, 128, 129,
        120, 136, 128, 127,
        128, 128, 200, 56,
    };
    const sc_f32_vals = [_]f32{ 0.125, 0.5, 0.0625 };
    var sc_f32_bytes: [rows * 4]u8 = undefined;
    for (sc_f32_vals, 0..) |v, i| std.mem.writeInt(u32, sc_f32_bytes[i * 4 ..][0..4], @bitCast(v), .little);

    const parts = [_]StPart{
        .{ .st_name = "emb.q", .dtype = "U8", .shape = &.{ rows, cols }, .data = &u8_f16 },
        .{ .st_name = "emb.scales", .dtype = "F16", .shape = &.{rows}, .data = &sc_f16_bytes },
        .{ .st_name = "extra.q", .dtype = "U8", .shape = &.{ rows, cols }, .data = &u8_f32 },
        .{ .st_name = "extra.scales", .dtype = "F32", .shape = &.{rows}, .data = &sc_f32_bytes },
    };
    const sh0 = try buildShard(a, &parts);
    try d.writeFile(io, .{ .sub_path = "model.safetensors", .data = sh0.bytes });

    // Lexicographical part order for tensor_sha256: ["scale", "u8"].
    const h_emb = shaHexSlices(&.{ &sc_f16_bytes, &u8_f16 });
    const h_ext = shaHexSlices(&.{ &sc_f32_bytes, &u8_f32 });
    const tsha = try std.fmt.allocPrint(a, "{{\"extra.weight\":\"{s}\",\"model.language_model.embed_tokens.weight\":\"{s}\"}}", .{ h_ext, h_emb });
    const logical = try std.fmt.allocPrint(
        a,
        "{{\"tensor_sha256\":{s},\"tensors\":{{\"extra.weight\":{{\"kind\":\"int8row\",\"layer\":0,\"role\":\"misc\",\"shape\":[3,4]}},\"model.language_model.embed_tokens.weight\":{{\"kind\":\"int8row\",\"layer\":-1,\"role\":\"embedding\",\"shape\":[3,4]}}}}}}",
        .{tsha},
    );
    var wdig: [32]u8 = undefined;
    Sha256.hash(logical, &wdig, .{});
    var whex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&whex, "{x}", .{wdig}) catch unreachable;

    const unsigned = try std.fmt.allocPrint(
        a,
        "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{{\"embedding\":\"model.language_model.embed_tokens.weight\",\"experts\":\"mlp.experts\",\"head\":\"lm_head.weight\",\"layers\":\"model.language_model.layers.\"}},\"shards\":[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"model.safetensors\",\"group\":\"core\",\"sha256\":\"{s}\"}}],\"signature\":\"{s}\",\"snapshot\":\"2.0\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{{\"extra.weight\":{{\"kind\":\"int8row\",\"layer\":0,\"parts\":{{\"scale\":\"extra.scales\",\"u8\":\"extra.q\"}},\"role\":\"misc\",\"shape\":[3,4],\"shard\":0}},\"model.language_model.embed_tokens.weight\":{{\"kind\":\"int8row\",\"layer\":-1,\"parts\":{{\"scale\":\"emb.scales\",\"u8\":\"emb.q\"}},\"role\":\"embedding\",\"shape\":[3,4],\"shard\":0}}}},\"tile_order\":\"input_major\",\"version\":2}}",
        .{ sh0.bytes.len, sh0.data_offset, sh0.sha_hex, zeros64, tsha, whex },
    );
    const signed = try signManifest(a, unsigned);
    try d.writeFile(io, .{ .sub_path = fitq2.manifest_filename, .data = signed });

    const dir_path = try d.realPathFileAlloc(io, ".", a);
    var why: fitq2.Why = .{};
    var c = try fitq2.open(t.allocator, io, dir_path, .{ .why = &why });
    defer c.close();

    const src: fitq2_loader.Fitq2Source = .{ .head = &c.head, .c_opt = &c };
    const emb_meta = try src.lookupMeta("model.language_model.embed_tokens.weight");
    try t.expect(emb_meta.direct_u8 != null);
    try t.expect(!emb_meta.direct_u8.?.scale_is_f32);
    try t.expectEqualSlices(u8, &u8_f16, emb_meta.direct_u8.?.u8_bytes);
    try t.expectEqualSlices(u8, &sc_f16_bytes, emb_meta.direct_u8.?.scale_bytes);

    const emb_f32 = try src.decodeToF32Alloc(t.allocator, "model.language_model.embed_tokens.weight");
    defer t.allocator.free(emb_f32);
    for (0..rows) |r| {
        const sc = @as(f32, @floatCast(sc_f16_vals[r]));
        for (0..cols) |col| {
            const exp = @as(f32, @floatFromInt(@as(i32, u8_f16[r * cols + col]) - 128)) * sc;
            try t.expectApproxEqAbs(exp, emb_f32[r * cols + col], 1e-6);
        }
    }

    const ext_meta = try src.lookupMeta("extra.weight");
    try t.expect(ext_meta.direct_u8 != null);
    try t.expect(ext_meta.direct_u8.?.scale_is_f32);
    const ext_f32 = try src.decodeToF32Alloc(t.allocator, "extra.weight");
    defer t.allocator.free(ext_f32);
    for (0..rows) |r| {
        const sc = sc_f32_vals[r];
        for (0..cols) |col| {
            const exp = @as(f32, @floatFromInt(@as(i32, u8_f32[r * cols + col]) - 128)) * sc;
            try t.expectApproxEqAbs(exp, ext_f32[r * cols + col], 1e-6);
        }
    }
}

// ---------------------------------------------------------------------------
// GPU Parity Suite (`hix2 test fitq2`): exercises all 15 packed codes + v2_plain8
// across HIP (`fitq2_quant.hsaco`) and Apple Metal 4/NAX (`fitq2_metal.metallib`).
// ---------------------------------------------------------------------------

const ALL_V2_CODES = [_]fitq2.Code{
    .fq0p5, .fq0p75, .fq1, .fq1p25,
    .fq1p5, .fq1p75, .fq2, .fq2p5,
    .fq3,   .fq3p5,  .fq4, .fq4p5,
    .fq5,   .fq5p5,  .fq6,
};

fn v2F32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn v2FillRandF16(dst: []u16, seed: u32) void {
    var st: u32 = seed;
    for (dst) |*v| {
        _ = xs32(&st);
        const f: f32 = (@as(f32, @floatFromInt(st & 0xFFFF)) / 65535.0 - 0.5) * 2.0;
        v.* = v2F32ToF16Bits(f);
    }
}

fn v2FillRandWords(dst: []u32, seed: u32) void {
    var st: u32 = seed;
    for (dst) |*w| {
        _ = xs32(&st);
        const hi = st;
        _ = xs32(&st);
        w.* = (hi & 0xFFFF0000) | (st >> 16);
    }
}

const V2CosStats = struct {
    cos: f64,
    rel_l2: f64,
    nan_count: usize,
};

fn v2ComputeCosF64(got: []const f64, ref: []const f64) V2CosStats {
    var dot: f64 = 0.0;
    var gn: f64 = 0.0;
    var rn: f64 = 0.0;
    var err2: f64 = 0.0;
    var nans: usize = 0;
    for (got, ref) |g, r| {
        if (!std.math.isFinite(g) or !std.math.isFinite(r)) {
            nans += 1;
            continue;
        }
        dot += g * r;
        gn += g * g;
        rn += r * r;
        const d = g - r;
        err2 += d * d;
    }
    const denom = @sqrt(gn) * @sqrt(rn);
    const cos = if (denom > 0.0) dot / denom else 0.0;
    const rel = if (rn > 0.0) @sqrt(err2 / rn) else @sqrt(err2);
    return .{ .cos = cos, .rel_l2 = rel, .nan_count = nans };
}

fn v2F16BitsToF64Slice(allocator: std.mem.Allocator, bits: []const u16) ![]f64 {
    const out = try allocator.alloc(f64, bits.len);
    for (bits, 0..) |b, i| out[i] = @floatCast(fitq.f16ToF32(b));
    return out;
}

fn v2F32ToF64Slice(allocator: std.mem.Allocator, vals: []const f32) ![]f64 {
    const out = try allocator.alloc(f64, vals.len);
    for (vals, 0..) |v, i| out[i] = @floatCast(v);
    return out;
}

const V2SyntheticMatrix = struct {
    desc_host: abi.Hix2FitqDesc,
    desc_dev: arena_mod.VramSlice,
    w_unrot_f32: []f32,
    qdata_bytes: []align(4) u8,
    eff_scale_f32: []f32,
    sign_in_words: ?[]u32,
    out_signs_words: ?[]u32,

    fn deinit(self: *const V2SyntheticMatrix, allocator: std.mem.Allocator) void {
        allocator.free(self.w_unrot_f32);
        allocator.free(self.qdata_bytes);
        allocator.free(self.eff_scale_f32);
        if (self.sign_in_words) |s| allocator.free(s);
        if (self.out_signs_words) |s| allocator.free(s);
    }

    fn toPagerSpec(self: *const V2SyntheticMatrix) expert_pager.FitqSliceSpec {
        return .{
            .r_total = self.desc_host.r_total,
            .k_cols = self.desc_host.k_cols,
            .code = self.desc_host.code,
            .rot_in = self.desc_host.rot_in,
            .rot_out = self.desc_host.rot_out,
            .flags = self.desc_host.flags,
            .unit_bits = self.desc_host.pad[0],
            .fixed_sign_in_va = if (self.sign_in_words == null) self.desc_host.sign_in_va else 0,
            .qdata = self.qdata_bytes,
            .eff_scale = self.eff_scale_f32,
            .sign_in = self.sign_in_words orelse &.{},
            .out_signs = self.out_signs_words orelse &.{},
        };
    }
};

const FixedSignInRef = struct {
    va: u64,
    words: []const u32,
};

fn buildSyntheticFitq2Matrix(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    code_opt: ?fitq2.Code,
    n_rows: u32,
    k_cols: u32,
    rot_in: u32,
    rot_out: u32,
    seed: u32,
) !V2SyntheticMatrix {
    return buildSyntheticFitq2MatrixEx(allocator, device, arena, code_opt, n_rows, k_cols, rot_in, rot_out, null, seed);
}

fn buildSyntheticFitq2MatrixEx(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    code_opt: ?fitq2.Code,
    n_rows: u32,
    k_cols: u32,
    rot_in: u32,
    rot_out: u32,
    fixed_sign_in: ?FixedSignInRef,
    seed: u32,
) !V2SyntheticMatrix {
    const n_tot: usize = @as(usize, n_rows) * k_cols;

    if (rot_in == 0 or rot_out == 0 or k_cols % rot_in != 0 or n_rows % rot_out != 0)
        return error.InvalidSyntheticRotation;

    var sign_in_words: ?[]u32 = null;
    errdefer if (sign_in_words) |s| allocator.free(s);
    var sign_in_va: u64 = 0;
    if (rot_in > 1) {
        if (fixed_sign_in) |fsi| {
            sign_in_va = fsi.va;
        } else {
            const sw = try allocator.alloc(u32, k_cols / 32);
            v2FillRandWords(sw, seed ^ 0x1111_2222);
            sign_in_words = sw;
            sign_in_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(sw), 64)).va;
        }
    }

    var out_signs_words: ?[]u32 = null;
    errdefer if (out_signs_words) |s| allocator.free(s);
    var out_signs_va: u64 = 0;
    if (rot_out > 1) {
        const ow = try allocator.alloc(u32, (n_rows + 31) / 32);
        v2FillRandWords(ow, seed ^ 0x3333_4444);
        out_signs_words = ow;
        out_signs_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(ow), 64)).va;
    }

    const s_row = try allocator.alloc(f32, n_rows);
    errdefer allocator.free(s_row);
    var st: u32 = seed ^ 0x5555_6666;
    for (0..n_rows) |r| {
        _ = xs32(&st);
        const srow_f: f32 = 0.5 + (@as(f32, @floatFromInt(st & 0x3FF)) / 1024.0);
        s_row[r] = if (code_opt != null) srow_f else (srow_f / 127.0);
    }
    const s_row_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(s_row), 64);

    var qdata_va: u64 = 0;
    var unit: f32 = 1.0;
    var unit_bits: u32 = 0;
    const raw_bytes = if (code_opt) |code| blk: {
        const sp = code.spec();
        unit = sp.unit32();
        unit_bits = sp.unit_bits;
        const nt_n = n_rows / 16;
        const nt_k = k_cols / 16;
        const n_words = @as(usize, nt_k) * nt_n * sp.W;
        const buf = try allocator.alignedAlloc(u8, .fromByteUnits(4), n_words * 4);
        const words: []u32 = @as([*]u32, @ptrCast(buf.ptr))[0..n_words];
        v2FillRandWords(words, seed ^ 0x7777_8888);
        qdata_va = (try arena.allocUpload(device, buf, 64)).va;
        break :blk buf;
    } else blk: {
        const u8_bytes = try allocator.alignedAlloc(u8, .fromByteUnits(4), n_tot);
        var pst: u32 = seed ^ 0x9999_AAAA;
        for (u8_bytes) |*b| {
            _ = xs32(&pst);
            b.* = @intCast((pst >> 16) & 0xFF);
        }
        qdata_va = (try arena.allocUpload(device, u8_bytes, 64)).va;
        break :blk u8_bytes;
    };
    errdefer allocator.free(raw_bytes);

    const w_unrot = try allocator.alloc(f32, n_tot);
    errdefer allocator.free(w_unrot);
    const scratch_f64 = try allocator.alloc(f64, n_tot);
    defer allocator.free(scratch_f64);
    const empty_signs = [_]u8{};
    const s_in_bytes: []const u8 = if (fixed_sign_in) |fsi|
        std.mem.sliceAsBytes(fsi.words)
    else if (sign_in_words) |sw|
        std.mem.sliceAsBytes(sw)
    else
        &empty_signs;
    const s_out_bytes: []const u8 = if (out_signs_words) |ow| std.mem.sliceAsBytes(ow) else &empty_signs;
    fitq2.decodeMatrixOriginal(
        code_opt,
        raw_bytes,
        std.mem.sliceAsBytes(s_row),
        s_in_bytes,
        s_out_bytes,
        n_rows,
        k_cols,
        rot_in,
        rot_out,
        unit,
        w_unrot,
        scratch_f64,
    );

    const desc_host = abi.Hix2FitqDesc{
        .qdata_va = qdata_va,
        .eff_scale_va = s_row_dev.va,
        .sign_in_va = sign_in_va,
        .out_signs_va = out_signs_va,
        .r_total = n_rows,
        .k_cols = k_cols,
        .code = fitq2.abiCodeFor(code_opt),
        .rot_in = rot_in,
        .rot_out = rot_out,
        .flags = abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_INPUT_MAJOR |
            (if (rot_out > 1) abi.HIX2_FITQ_FLAG_OUT_ROT else 0),
        .pad = .{ unit_bits, 0 },
    };
    const desc_dev = try arena.allocUpload(device, std.mem.asBytes(&desc_host), 64);

    return .{
        .desc_host = desc_host,
        .desc_dev = desc_dev,
        .w_unrot_f32 = w_unrot,
        .qdata_bytes = raw_bytes,
        .eff_scale_f32 = s_row,
        .sign_in_words = sign_in_words,
        .out_signs_words = out_signs_words,
    };
}

fn refFitq2MatmulF64(
    allocator: std.mem.Allocator,
    x_f16: []const u16,
    w_f32: []const f32,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
) ![]f64 {
    const out = try allocator.alloc(f64, @as(usize, m_tokens) * n_rows);
    for (0..m_tokens) |m| {
        const xr = x_f16[m * k_cols ..][0..k_cols];
        for (0..n_rows) |r| {
            const wr = w_f32[r * k_cols ..][0..k_cols];
            var acc: f64 = 0.0;
            for (0..k_cols) |c| {
                acc += @as(f64, @floatCast(fitq.f16ToF32(xr[c]))) * @as(f64, @floatCast(wr[c]));
            }
            out[m * n_rows + r] = acc;
        }
    }
    return out;
}

const V2MatmulMode = enum {
    gemv,
    gemv_cta_sk4,
    gemv_m4,
    gemv_m8,
    gemm,
    gemm_splitk,
    gemm_bm16,
    gemm_bm16_splitk,
    gemm_bm64,
    gemm_bm64_splitk,
    gemm_bm64_bn128,
    gemm_bm64_bn128_splitk,
};

fn v2CodeLabel(code_opt: ?fitq2.Code) []const u8 {
    return if (code_opt) |c| c.name() else "v2_plain8";
}

fn testFitq2CodePipelineCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    arena: *arena_mod.VramArena,
    code_opt: ?fitq2.Code,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
    rot_in: u32,
    rot_out: u32,
    out_f32: bool,
    mode: V2MatmulMode,
    seed: u32,
    out: anytype,
) !void {
    return testFitq2CodePipelineCaseEx(allocator, device, q, sig, fk, arena, code_opt, m_tokens, n_rows, k_cols, rot_in, rot_out, out_f32, mode, false, seed, out);
}

fn testFitq2CodePipelineCaseEx(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    arena: *arena_mod.VramArena,
    code_opt: ?fitq2.Code,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
    rot_in: u32,
    rot_out: u32,
    out_f32: bool,
    mode: V2MatmulMode,
    use_v4_any: bool,
    seed: u32,
    out: anytype,
) !void {
    const mat = try buildSyntheticFitq2Matrix(allocator, device, arena, code_opt, n_rows, k_cols, rot_in, rot_out, seed);
    defer mat.deinit(allocator);

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    v2FillRandF16(x_f16, seed ^ 0xDEAD_BEEF);

    const k_blk = (k_cols + 127) / 128;
    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 128);
    const x_i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 128);
    const x_sc_dev = try arena.alloc(@as(usize, m_tokens) * k_blk * @sizeOf(f32), 64);
    const x_sum_dev = try arena.alloc(@as(usize, m_tokens) * k_blk * @sizeOf(i32), 64);

    const q_args = abi.Hix2FitqQuantA8Blk128Args{
        .x_va = x_dev.va,
        .sign_in_va = mat.desc_host.sign_in_va,
        .out_i8_va = x_i8_dev.va,
        .out_sc_va = x_sc_dev.va,
        .out_sum_va = x_sum_dev.va,
        .n_rows = m_tokens,
        .k_cols = k_cols,
        .rot_in = rot_in,
        .x_stride = k_cols,
        .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
        ._pad = 0,
    };
    const q_lds: u32 = if (q_args.rot_in > 1024) 16384 else 0;
    try device.submitKernel(q, fk.quant_a8_blk128, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, q_lds, std.mem.asBytes(&q_args), null);

    const elem_bytes: usize = if (out_f32) @sizeOf(f32) else @sizeOf(u16);
    const out_dev = try arena.alloc(@as(usize, m_tokens) * n_rows * elem_bytes, 256);
    const ck = if (use_v4_any)
        (if (@backingInt(code_opt.?) >= @backingInt(fitq2.Code.fq5)) fk.v4_hi else fk.v4_lo)
    else
        fk.forCode(mat.desc_host.code);
    const g_r: u32 = (n_rows + 63) / 64;

    switch (mode) {
        .gemv, .gemv_cta_sk4 => {
            const d_args = abi.Hix2FitqGemvA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .x_sum_va = x_sum_dev.va,
                .desc_va = mat.desc_dev.va,
                .router_ids_va = 0,
                .out_va = out_dev.va,
                .m_tokens = m_tokens,
                .out_stride = n_rows,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = @intFromBool(out_f32),
                .use_slc = 1,
            };
            const kern = if (mode == .gemv_cta_sk4) ck.gemv_a8_cta_sk4 else ck.gemv_a8;
            const nt: u32 = if (mode == .gemv_cta_sk4) 256 else 64;
            try device.submitKernel(q, kern, .{ g_r, m_tokens, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&d_args), null);
        },
        .gemv_m4, .gemv_m8 => {
            const d_args = abi.Hix2FitqGemvA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .x_sum_va = x_sum_dev.va,
                .desc_va = mat.desc_dev.va,
                .router_ids_va = 0,
                .out_va = out_dev.va,
                .m_tokens = m_tokens,
                .out_stride = n_rows,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = @intFromBool(out_f32),
                .use_slc = 1,
            };
            const m_grp: u32 = if (mode == .gemv_m4) 4 else 8;
            const kern = if (mode == .gemv_m4) ck.gemv_a8_m4 else ck.gemv_a8_m8;
            try device.submitKernel(q, kern, .{ g_r, (m_tokens + m_grp - 1) / m_grp, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), null);
            if (fk.plain8_wave32) |wave32| {
                if (mat.desc_host.code == abi.HIX2_FITQ_CODE_V2_PLAIN8 and
                    types.Fitq2Kernels.canUsePlain8Wave32(1, m_tokens, k_cols, n_rows, n_rows))
                {
                    const bytes = @as(usize, m_tokens) * n_rows * elem_bytes;
                    const scalar_dev = try arena.alloc(bytes, 256);
                    var scalar_args = d_args;
                    scalar_args.out_va = scalar_dev.va;
                    try device.submitKernel(q, ck.gemv_a8, .{ g_r, m_tokens, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&scalar_args), null);
                    const wave_dev = try arena.alloc(bytes, 256);
                    var wave_args = d_args;
                    wave_args.out_va = wave_dev.va;
                    try device.submitKernel(q, wave32, .{ n_rows / 32, (m_tokens + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&wave_args), sig);
                    try device.waitSignal(q, sig, 5_000_000_000);
                    const expected = try allocator.alloc(u8, bytes);
                    defer allocator.free(expected);
                    const got = try allocator.alloc(u8, bytes);
                    defer allocator.free(got);
                    try arena.copyOut(device, expected, scalar_dev);
                    try arena.copyOut(device, got, wave_dev);
                    if (!std.mem.eql(u8, expected, got)) return error.VerificationFailed;
                    try out.print("[FITQ2] Plain8 Wave32 exact M={d} N={d} K={d} f32={any}\n", .{ m_tokens, n_rows, k_cols, out_f32 });
                }
            }
        },
        .gemm, .gemm_bm16, .gemm_bm64, .gemm_bm64_bn128 => {
            const is_bm16 = (mode == .gemm_bm16);
            const is_bn128 = (mode == .gemm_bm64_bn128);
            const is_bm64 = (mode == .gemm_bm64 or is_bn128);
            const gx: u32 = if (is_bm16) (m_tokens + 15) / 16 else if (is_bm64) (m_tokens + 63) / 64 else (m_tokens + 31) / 32;
            const gy: u32 = if (is_bm16 or is_bn128) (n_rows + 127) / 128 else g_r;
            const mm_args = abi.Hix2FitqGemmA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .x_sum_va = x_sum_dev.va,
                .sorted_ids_va = 0,
                .cta_info_va = 0,
                .num_ctas_va = 0,
                .descs_va = mat.desc_dev.va,
                .out_va = out_dev.va,
                .pairs = m_tokens,
                .x_src_div = 1,
                .out_stride = n_rows,
                .expert_mod = 1,
                .out_f32 = @intFromBool(out_f32),
                .split_k = 0,
            };
            const kern = if (is_bm16) ck.gemm_a8_bm16 else if (is_bn128) ck.gemm_a8_bm64_bn128 else if (is_bm64) ck.gemm_a8_bm64 else ck.gemm_a8;
            const nt: u32 = if (is_bm64) 256 else 128;
            try device.submitKernel(q, kern, .{ gx, gy, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&mm_args), null);
        },
        .gemm_splitk, .gemm_bm16_splitk, .gemm_bm64_splitk, .gemm_bm64_bn128_splitk => {
            const is_bm16 = (mode == .gemm_bm16_splitk);
            const is_bn128 = (mode == .gemm_bm64_bn128_splitk);
            const is_bm64 = (mode == .gemm_bm64_splitk or is_bn128);
            const split_k: u32 = 2;
            const gx: u32 = if (is_bm16) (m_tokens + 15) / 16 else if (is_bm64) (m_tokens + 63) / 64 else (m_tokens + 31) / 32;
            const gy: u32 = if (is_bm16 or is_bn128) (n_rows + 127) / 128 else g_r;
            const part_dev = try arena.alloc(@as(usize, split_k) * m_tokens * n_rows * @sizeOf(f32), 256);
            const mm_args = abi.Hix2FitqGemmA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .x_sum_va = x_sum_dev.va,
                .sorted_ids_va = 0,
                .cta_info_va = 0,
                .num_ctas_va = 0,
                .descs_va = mat.desc_dev.va,
                .out_va = part_dev.va,
                .pairs = m_tokens,
                .x_src_div = 1,
                .out_stride = n_rows,
                .expert_mod = 1,
                .out_f32 = 1,
                .split_k = split_k,
            };
            const kern = if (is_bm16) ck.gemm_a8_bm16_splitk else if (is_bn128) ck.gemm_a8_bm64_bn128_splitk else if (is_bm64) ck.gemm_a8_bm64_splitk else ck.gemm_a8_splitk;
            const nt: u32 = if (is_bm64) 256 else 128;
            try device.submitKernel(q, kern, .{ gx, gy, split_k }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&mm_args), null);
            const r_args = abi.Hix2V5SplitKReduceArgs{
                .partial_va = part_dev.va,
                .row_scale_va = mat.desc_host.eff_scale_va,
                .x_sc_va = 0,
                .out_va = out_dev.va,
                .m_tokens = m_tokens,
                .r_total = n_rows,
                .out_stride = n_rows,
                .split_k = split_k,
                .out_f32 = @intFromBool(out_f32),
                .pad = 0,
            };
            try device.submitKernel(q, fk.splitk_reduce, .{ (n_rows + 255) / 256, m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r_args), null);
        },
    }

    if (rot_out > 1) {
        const u_args = abi.Hix2FitqUnrotOutArgs{
            .y_va = out_dev.va,
            .out_signs_va = mat.desc_host.out_signs_va,
            .descs_va = 0,
            .eids_va = 0,
            .n_rows = m_tokens,
            .n_cols = n_rows,
            .rot_out = rot_out,
            .out_stride = n_rows,
            .expert_mod = 0,
            .is_f32 = @intFromBool(out_f32),
        };
        try device.submitKernel(q, fk.unrot_out, .{ (n_rows + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&u_args), sig);
    } else {
        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
    }
    try device.waitSignal(q, sig, 5_000_000_000);

    const ref_f64 = try refFitq2MatmulF64(allocator, x_f16, mat.w_unrot_f32, m_tokens, n_rows, k_cols);
    defer allocator.free(ref_f64);

    const got_f64 = if (out_f32) blk: {
        const got32 = try allocator.alloc(f32, @as(usize, m_tokens) * n_rows);
        defer allocator.free(got32);
        try arena.copyOut(device, std.mem.sliceAsBytes(got32), out_dev);
        break :blk try v2F32ToF64Slice(allocator, got32);
    } else blk: {
        const got16 = try allocator.alloc(u16, @as(usize, m_tokens) * n_rows);
        defer allocator.free(got16);
        try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
        break :blk try v2F16BitsToF64Slice(allocator, got16);
    };
    defer allocator.free(got_f64);

    const stats = v2ComputeCosF64(got_f64, ref_f64);
    const cname = v2CodeLabel(code_opt);
    if (stats.nan_count != 0 or stats.cos < 0.999 or stats.rel_l2 > 0.05) {
        try out.print("[FAIL] fitq2 {s} {s} M={d} N={d} K={d} rot=({d},{d}) f32={any}: cos={d:.6} rel={e:.3} nan={d}\n", .{
            cname, @tagName(mode), m_tokens, n_rows, k_cols, rot_in, rot_out, out_f32, stats.cos, stats.rel_l2, stats.nan_count,
        });
        return error.VerificationFailed;
    }
    try out.print("[PASS] fitq2 {s} {s} (M={d}, N={d}, K={d}, rot={d}/{d}, f32={any}): cos={d:.6} rel={e:.3}\n", .{
        cname, @tagName(mode), m_tokens, n_rows, k_cols, rot_in, rot_out, out_f32, stats.cos, stats.rel_l2,
    });
    try out.flush();
}

fn testFitq2GroupedGemvCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    arena: *arena_mod.VramArena,
    code_opt: ?fitq2.Code,
    use_sk4: bool,
    seed: u32,
    out: anytype,
) !void {
    const n_exp: u32 = 2;
    const m_tokens: u32 = 2;
    const n_rows: u32 = 128;
    const k_cols: u32 = 256;
    const k_blk: u32 = k_cols / 128;

    const m0 = try buildSyntheticFitq2Matrix(allocator, device, arena, code_opt, n_rows, k_cols, 1, 1, seed);
    defer m0.deinit(allocator);
    const m1 = try buildSyntheticFitq2Matrix(allocator, device, arena, code_opt, n_rows, k_cols, 1, 1, seed ^ 0x1020_3040);
    defer m1.deinit(allocator);

    const descs_host = [_]abi.Hix2FitqDesc{ m0.desc_host, m1.desc_host };
    const descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&descs_host), 64);

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    v2FillRandF16(x_f16, seed ^ 0xBEEF_CAFE);
    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 128);
    const x_i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 128);
    const x_sc_dev = try arena.alloc(@as(usize, m_tokens) * k_blk * @sizeOf(f32), 64);
    const x_sum_dev = try arena.alloc(@as(usize, m_tokens) * k_blk * @sizeOf(i32), 64);

    const q_args = abi.Hix2FitqQuantA8Blk128Args{
        .x_va = x_dev.va,
        .sign_in_va = 0,
        .out_i8_va = x_i8_dev.va,
        .out_sc_va = x_sc_dev.va,
        .out_sum_va = x_sum_dev.va,
        .n_rows = m_tokens,
        .k_cols = k_cols,
        .rot_in = 1,
        .x_stride = k_cols,
        .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
        ._pad = 0,
    };
    const q_lds: u32 = if (q_args.rot_in > 128) 16384 else 0;
    try device.submitKernel(q, fk.quant_a8_blk128, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, q_lds, std.mem.asBytes(&q_args), null);

    var groups: [n_exp]abi.Hix2MoeUniqueGroup = undefined;
    for (0..n_exp) |e| {
        groups[e] = .{ .eid = @intCast(e), .count = 1, .xrow = @splat(0), .out_pid = @splat(0) };
        groups[e].xrow[0] = @intCast(e);
        groups[e].out_pid[0] = @intCast(e);
    }
    const n_uniq_host = [_]u32{n_exp};
    const grp_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&groups), 256);
    const n_uniq_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&n_uniq_host), 64);
    const out_dev = try arena.alloc(@as(usize, m_tokens) * n_rows * @sizeOf(u16), 256);

    const ck = fk.forCode(m0.desc_host.code);
    const g_args = abi.Hix2FitqGemvA8GroupedArgs{
        .x_i8_va = x_i8_dev.va,
        .x_sc_va = x_sc_dev.va,
        .x_sum_va = x_sum_dev.va,
        .desc_va = descs_dev.va,
        .groups_va = grp_dev.va,
        .num_uniq_va = n_uniq_dev.va,
        .out_va = out_dev.va,
        .out_stride = n_rows,
        .out_f32 = 0,
        .use_slc = 1,
        .x_is_pid = 0,
    };
    const kern = if (use_sk4) ck.gemv_a8_cta_sk4_grouped else ck.gemv_a8_grouped;
    const nt: u32 = if (use_sk4) 256 else 64;
    try device.submitKernel(q, kern, .{ (n_rows + 63) / 64, n_exp, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&g_args), null);
    try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
    try device.waitSignal(q, sig, 5_000_000_000);

    const got16 = try allocator.alloc(u16, @as(usize, m_tokens) * n_rows);
    defer allocator.free(got16);
    try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
    const got_f64 = try v2F16BitsToF64Slice(allocator, got16);
    defer allocator.free(got_f64);

    const ref0 = try refFitq2MatmulF64(allocator, x_f16[0..k_cols], m0.w_unrot_f32, 1, n_rows, k_cols);
    defer allocator.free(ref0);
    const ref1 = try refFitq2MatmulF64(allocator, x_f16[k_cols .. 2 * k_cols], m1.w_unrot_f32, 1, n_rows, k_cols);
    defer allocator.free(ref1);

    const ref_all = try allocator.alloc(f64, @as(usize, m_tokens) * n_rows);
    defer allocator.free(ref_all);
    @memcpy(ref_all[0..n_rows], ref0);
    @memcpy(ref_all[n_rows .. 2 * n_rows], ref1);

    const st = v2ComputeCosF64(got_f64, ref_all);
    const cname = v2CodeLabel(code_opt);
    const mname = if (use_sk4) "gemv_cta_sk4_grouped" else "gemv_grouped";
    if (st.nan_count != 0 or st.cos < 0.999 or st.rel_l2 > 0.05) {
        try out.print("[FAIL] fitq2 {s} {s}: cos={d:.6} rel={e:.3} nan={d}\n", .{ cname, mname, st.cos, st.rel_l2, st.nan_count });
        return error.VerificationFailed;
    }
    try out.print("[PASS] fitq2 {s} {s} (M={d}, N={d}, K={d}): cos={d:.6} rel={e:.3}\n", .{ cname, mname, m_tokens, n_rows, k_cols, st.cos, st.rel_l2 });
}

fn testFitq2SortedMoeBm64Case(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    arena: *arena_mod.VramArena,
    code_opt: ?fitq2.Code,
    seed: u32,
    out: anytype,
) !void {
    const n_exp: u32 = 2;
    const x_src_div: u32 = 2;
    const m_tokens: u32 = 35;
    const pairs: u32 = m_tokens * x_src_div; // 70 pairs -> tests >64 BM64 tile split
    const n_rows: u32 = 256;
    const k_cols: u32 = 256;
    const k_blk: u32 = k_cols / 128;

    const m0 = try buildSyntheticFitq2Matrix(allocator, device, arena, code_opt, n_rows, k_cols, 128, 128, seed);
    defer m0.deinit(allocator);
    const mat1 = try buildSyntheticFitq2MatrixEx(
        allocator,
        device,
        arena,
        code_opt,
        n_rows,
        k_cols,
        128,
        128,
        .{ .va = m0.desc_host.sign_in_va, .words = m0.sign_in_words.? },
        seed ^ 0x2468_1357,
    );
    defer mat1.deinit(allocator);
    const descs_host = [_]abi.Hix2FitqDesc{ m0.desc_host, mat1.desc_host };
    const descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&descs_host), 64);

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    v2FillRandF16(x_f16, seed ^ 0xA5A5_5A5A);
    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 128);
    const x_i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 128);
    const x_sc_dev = try arena.alloc(@as(usize, m_tokens) * k_blk * @sizeOf(f32), 64);
    const x_sum_dev = try arena.alloc(@as(usize, m_tokens) * k_blk * @sizeOf(i32), 64);

    const q_args = abi.Hix2FitqQuantA8Blk128Args{
        .x_va = x_dev.va,
        .sign_in_va = m0.desc_host.sign_in_va,
        .out_i8_va = x_i8_dev.va,
        .out_sc_va = x_sc_dev.va,
        .out_sum_va = x_sum_dev.va,
        .n_rows = m_tokens,
        .k_cols = k_cols,
        .rot_in = 128,
        .x_stride = k_cols,
        .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
        ._pad = 0,
    };
    const q_lds: u32 = if (q_args.rot_in > 128) 16384 else 0;
    try device.submitKernel(q, fk.quant_a8_blk128, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, q_lds, std.mem.asBytes(&q_args), null);

    // Deterministic mixed expert assignment: 65 pairs for expert 0 (2 BM64 CTAs) and 5 pairs for expert 1 (1 CTA).
    var rids: [pairs]i32 = undefined;
    var srt: [pairs]u32 = undefined;
    var e0_idx: usize = 0;
    var e1_idx: usize = 65;
    for (0..pairs) |pid| {
        const is_e1 = (pid % 14 == 13);
        rids[pid] = if (is_e1) 1 else 0;
        if (is_e1) {
            srt[e1_idx] = @intCast(pid);
            e1_idx += 1;
        } else {
            srt[e0_idx] = @intCast(pid);
            e0_idx += 1;
        }
    }
    const ctas = [_]abi.Hix2MoeCtaInfo{
        .{ .eid = 0, .start = 0, .count = 64 },
        .{ .eid = 0, .start = 64, .count = 1 },
        .{ .eid = 1, .start = 65, .count = 5 },
    };
    const n_ctas_host = [_]u32{ctas.len};
    const rids_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&rids), 64);
    const srt_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&srt), 64);
    const cta_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&ctas), 64);
    const ncta_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&n_ctas_host), 64);
    const out_dev = try arena.alloc(@as(usize, pairs) * n_rows * @sizeOf(u16), 256);

    const ck = fk.forCode(m0.desc_host.code);
    const mm_args = abi.Hix2FitqGemmA8Args{
        .x_i8_va = x_i8_dev.va,
        .x_sc_va = x_sc_dev.va,
        .x_sum_va = x_sum_dev.va,
        .sorted_ids_va = srt_dev.va,
        .cta_info_va = cta_dev.va,
        .num_ctas_va = ncta_dev.va,
        .descs_va = descs_dev.va,
        .out_va = out_dev.va,
        .pairs = pairs,
        .x_src_div = x_src_div,
        .out_stride = n_rows,
        .expert_mod = n_exp,
        .out_f32 = 0,
        .split_k = 0,
    };
    try device.submitKernel(q, ck.gemm_a8_bm64, .{ ctas.len, (n_rows + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm_args), null);
    try device.submitBarrier(q, &.{}, null);
    const ur_args = abi.Hix2FitqUnrotOutArgs{
        .y_va = out_dev.va,
        .out_signs_va = 0,
        .descs_va = descs_dev.va,
        .eids_va = rids_dev.va,
        .n_rows = pairs,
        .n_cols = n_rows,
        .rot_out = 128,
        .out_stride = n_rows,
        .expert_mod = n_exp,
        .is_f32 = 0,
    };
    try device.submitKernelEx(q, fk.unrot_out, .{ (n_rows + 511) / 512, pairs, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ur_args), null, .{ .release = .system });
    try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
    try device.waitSignal(q, sig, 5_000_000_000);

    const got16 = try allocator.alloc(u16, @as(usize, pairs) * n_rows);
    defer allocator.free(got16);
    try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
    const got_f64 = try v2F16BitsToF64Slice(allocator, got16);
    defer allocator.free(got_f64);

    const ref0 = try refFitq2MatmulF64(allocator, x_f16, m0.w_unrot_f32, m_tokens, n_rows, k_cols);
    defer allocator.free(ref0);
    const ref1 = try refFitq2MatmulF64(allocator, x_f16, mat1.w_unrot_f32, m_tokens, n_rows, k_cols);
    defer allocator.free(ref1);

    const ref_all = try allocator.alloc(f64, @as(usize, pairs) * n_rows);
    defer allocator.free(ref_all);
    for (0..pairs) |pid| {
        const tok = pid / x_src_div;
        const src_ref = if (rids[pid] == 1) ref1 else ref0;
        @memcpy(ref_all[pid * n_rows ..][0..n_rows], src_ref[tok * n_rows ..][0..n_rows]);
    }

    const st = v2ComputeCosF64(got_f64, ref_all);
    const cname = v2CodeLabel(code_opt);
    if (st.nan_count != 0 or st.cos < 0.999 or st.rel_l2 > 0.05) {
        try out.print("[FAIL] fitq2 {s} sorted_gemm_bm64: cos={d:.6} rel={e:.3} nan={d}\n", .{ cname, st.cos, st.rel_l2, st.nan_count });
        return error.VerificationFailed;
    }
    try out.print("[PASS] fitq2 {s} sorted_gemm_bm64 (pairs={d}, N={d}, K={d}): cos={d:.6} rel={e:.3}\n", .{ cname, pairs, n_rows, k_cols, st.cos, st.rel_l2 });
}

fn testFitq2SwigluQuantBlk128AndEpMoe(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const pairs: u32 = 4;
    const inter: u32 = 512;
    const k_blk: u32 = inter / 128;
    const w13_rot_out: u32 = 128;
    const w2_rot_in: u32 = 256;
    const n_exp_global: u32 = 4;
    const ep_world: u32 = 2;
    const ep_rank: u32 = 1;
    const n_exp_local: u32 = n_exp_global / ep_world;

    const gu_f16 = try allocator.alloc(u16, @as(usize, pairs) * 2 * inter);
    defer allocator.free(gu_f16);
    v2FillRandF16(gu_f16, 0xFACE_0202);
    const gu_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(gu_f16), 128);

    const rids = [_]i32{ 1, 2, 3, 0 };
    const rids_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&rids), 64);

    var w13_descs_host: [n_exp_local]abi.Hix2FitqDesc = undefined;
    var w2_descs_host: [n_exp_local]abi.Hix2FitqDesc = undefined;
    var osig_list: [n_exp_local][]u32 = undefined;
    var isig_list: [n_exp_local][]u32 = undefined;
    defer for (0..n_exp_local) |e| {
        allocator.free(osig_list[e]);
        allocator.free(isig_list[e]);
    };

    for (0..n_exp_local) |e| {
        osig_list[e] = try allocator.alloc(u32, (2 * inter) / 32);
        v2FillRandWords(osig_list[e], @intCast(0xAA00 + e * 17));
        const os_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(osig_list[e]), 64)).va;

        isig_list[e] = try allocator.alloc(u32, inter / 32);
        v2FillRandWords(isig_list[e], @intCast(0xBB00 + e * 29));
        const is_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(isig_list[e]), 64)).va;

        w13_descs_host[e] = std.mem.zeroes(abi.Hix2FitqDesc);
        w13_descs_host[e].r_total = 2 * inter;
        w13_descs_host[e].k_cols = 256;
        w13_descs_host[e].rot_in = 1;
        w13_descs_host[e].rot_out = w13_rot_out;
        w13_descs_host[e].out_signs_va = os_va;

        w2_descs_host[e] = std.mem.zeroes(abi.Hix2FitqDesc);
        w2_descs_host[e].r_total = 256;
        w2_descs_host[e].k_cols = inter;
        w2_descs_host[e].rot_in = w2_rot_in;
        w2_descs_host[e].rot_out = 1;
        w2_descs_host[e].sign_in_va = is_va;
    }

    const w13_descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&w13_descs_host), 64);
    const w2_descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&w2_descs_host), 64);
    const out_i8_dev = try arena.alloc(@as(usize, pairs) * inter, 128);
    const out_sc_dev = try arena.alloc(@as(usize, pairs) * k_blk * @sizeOf(f32), 64);
    const out_sum_dev = try arena.alloc(@as(usize, pairs) * k_blk * @sizeOf(i32), 64);

    const ep_mod = n_exp_global | (ep_world << 16) | (ep_rank << 24);
    const sw_args = abi.Hix2FitqSwigluQuantA8Args{
        .gate_up_va = gu_dev.va,
        .w13_descs_va = w13_descs_dev.va,
        .w2_descs_va = w2_descs_dev.va,
        .sorted_ids_va = rids_dev.va,
        .out_i8_va = out_i8_dev.va,
        .out_sc_va = out_sc_dev.va,
        .out_sum_va = out_sum_dev.va,
        .n_pairs = pairs,
        .k_cols = inter,
        .expert_mod = ep_mod,
        .gate_up_stride = 2 * inter,
    };
    const sw_lds: u32 = if (w2_rot_in > 128) 16384 else 0;
    try device.submitKernel(q, fk.swiglu_quant_a8_blk128, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, sw_lds, std.mem.asBytes(&sw_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const gpu_i8 = try allocator.alloc(i8, @as(usize, pairs) * inter);
    defer allocator.free(gpu_i8);
    const gpu_sc = try allocator.alloc(f32, @as(usize, pairs) * k_blk);
    defer allocator.free(gpu_sc);
    const gpu_sum = try allocator.alloc(i32, @as(usize, pairs) * k_blk);
    defer allocator.free(gpu_sum);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_i8), out_i8_dev);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_sc), out_sc_dev);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_sum), out_sum_dev);

    for ([_]usize{ 1, 3 }) |skip_p| {
        for (0..k_blk) |kb| {
            if (gpu_sc[skip_p * k_blk + kb] != 0.0 or gpu_sum[skip_p * k_blk + kb] != 0) {
                try out.print("[FAIL] fitq2 swiglu EP skip failed pair={d} kb={d}\n", .{ skip_p, kb });
                return error.VerificationFailed;
            }
        }
    }

    const g_vec = try allocator.alloc(f64, inter);
    defer allocator.free(g_vec);
    const u_vec = try allocator.alloc(f64, inter);
    defer allocator.free(u_vec);
    const sw_vec = try allocator.alloc(f64, inter);
    defer allocator.free(sw_vec);
    const gpu_deq = try allocator.alloc(f64, inter);
    defer allocator.free(gpu_deq);

    for ([_]usize{ 0, 2 }, 0..) |p, local_e| {
        const gp = gu_f16[p * 2 * inter ..][0..inter];
        const up = gu_f16[p * 2 * inter + inter ..][0..inter];
        for (0..inter) |c| {
            g_vec[c] = @floatCast(fitq.f16ToF32(gp[c]));
            u_vec[c] = @floatCast(fitq.f16ToF32(up[c]));
        }
        try fitq.hadamardBlocksInplaceF64(g_vec, w13_rot_out);
        try fitq.hadamardBlocksInplaceF64(u_vec, w13_rot_out);
        for (0..inter) |c| {
            const gbit = (osig_list[local_e][c >> 5] >> @intCast(c & 31)) & 1;
            if (gbit != 0) g_vec[c] = -g_vec[c];
            const uc = inter + c;
            const ubit = (osig_list[local_e][uc >> 5] >> @intCast(uc & 31)) & 1;
            if (ubit != 0) u_vec[c] = -u_vec[c];
            const gv = g_vec[c];
            const sigv = 1.0 / (1.0 + @exp(-gv));
            var v = (gv * sigv) * u_vec[c];
            const ibit = (isig_list[local_e][c >> 5] >> @intCast(c & 31)) & 1;
            if (ibit != 0) v = -v;
            sw_vec[c] = v;
        }
        try fitq.hadamardBlocksInplaceF64(sw_vec, w2_rot_in);

        for (0..k_blk) |kb| {
            var sum_chk: i32 = 0;
            for (0..128) |j| {
                const c = kb * 128 + j;
                const qv = gpu_i8[p * inter + c];
                sum_chk += qv;
                gpu_deq[c] = @as(f64, @floatFromInt(qv)) * @as(f64, @floatCast(gpu_sc[p * k_blk + kb]));
            }
            if (sum_chk != gpu_sum[p * k_blk + kb]) {
                try out.print("[FAIL] fitq2 swiglu sum mismatch pair={d} kb={d}: got={d} want={d}\n", .{
                    p, kb, gpu_sum[p * k_blk + kb], sum_chk,
                });
                return error.VerificationFailed;
            }
        }
        const st = v2ComputeCosF64(gpu_deq, sw_vec);
        if (st.nan_count != 0 or st.cos < 0.999 or st.rel_l2 > 0.05) {
            try out.print("[FAIL] fitq2 swiglu_quant_a8_blk128 pair={d}: cos={d:.6} rel={e:.3}\n", .{ p, st.cos, st.rel_l2 });
            return error.VerificationFailed;
        }
        try out.print("[PASS] fitq2 swiglu_quant_a8_blk128 EP (pair={d}, local_e={d}): cos={d:.6} rel={e:.3}\n", .{ p, local_e, st.cos, st.rel_l2 });
    }
}

fn testFitq2MoeUnrotReduceCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const n_tokens: u32 = 4;
    const top_k: u32 = 4;
    const n_rows: u32 = 256;
    const k_cols: u32 = 256;
    const n_exp: u32 = 2;
    const pairs: u32 = n_tokens * top_k;

    const m0 = try buildSyntheticFitq2Matrix(allocator, device, arena, .fq4, n_rows, k_cols, 128, 128, 0x9201);
    defer m0.deinit(allocator);
    const m1 = try buildSyntheticFitq2MatrixEx(
        allocator,
        device,
        arena,
        null,
        n_rows,
        k_cols,
        128,
        128,
        .{ .va = m0.desc_host.sign_in_va, .words = m0.sign_in_words.? },
        0x9202,
    );
    defer m1.deinit(allocator);

    const descs_host = [_]abi.Hix2FitqDesc{ m0.desc_host, m1.desc_host };
    const descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&descs_host), 64);

    // Pair outputs stored in rotated (pre-unrot) H_128 space with random F16 inputs.
    const y_pairs_f16 = try allocator.alloc(u16, @as(usize, pairs) * n_rows);
    defer allocator.free(y_pairs_f16);
    v2FillRandF16(y_pairs_f16, 0x9203);
    const y_pairs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(y_pairs_f16), 256);

    var sids: [pairs]i32 = undefined;
    var eids: [pairs]i32 = undefined;
    var wts: [pairs]f32 = undefined;
    for (0..n_tokens) |tok| {
        for (0..top_k) |k| {
            const p = tok * top_k + k;
            if (k == 2) {
                sids[p] = -1;
                eids[p] = -1;
                wts[p] = 0.0;
            } else {
                sids[p] = @intCast(p);
                eids[p] = @intCast((tok + k) & 1);
                wts[p] = 0.25 + 0.125 * @as(f32, @floatFromInt(k));
            }
        }
    }
    const sids_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&sids), 64);
    const eids_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&eids), 64);
    const wts_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&wts), 64);
    const out_dev = try arena.alloc(@as(usize, n_tokens) * n_rows * @sizeOf(u16), 256);

    const r_args = abi.Hix2FitqMoeUnrotReduceArgs{
        .y_pairs_va = y_pairs_dev.va,
        .out_va = out_dev.va,
        .sorted_ids_va = sids_dev.va,
        .eids_va = eids_dev.va,
        .weights_va = wts_dev.va,
        .descs_va = descs_dev.va,
        .n_tokens = n_tokens,
        .n_cols = n_rows,
        .top_k = top_k,
        .y_stride = n_rows,
        .out_stride = n_rows,
        .expert_mod = n_exp,
        .y_f32 = 0,
        .out_f32 = 0,
        .accum = 0,
    };
    try device.submitKernel(q, fk.moe_unrot_reduce, .{ (n_rows + 511) / 512, n_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&r_args), null);
    try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
    try device.waitSignal(q, sig, 5_000_000_000);

    const got16 = try allocator.alloc(u16, @as(usize, n_tokens) * n_rows);
    defer allocator.free(got16);
    try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
    const got_f64 = try v2F16BitsToF64Slice(allocator, got16);
    defer allocator.free(got_f64);

    const ref_f64 = try allocator.alloc(f64, @as(usize, n_tokens) * n_rows);
    defer allocator.free(ref_f64);
    @memset(ref_f64, 0.0);
    const pair_vec = try allocator.alloc(f64, n_rows);
    defer allocator.free(pair_vec);

    for (0..n_tokens) |tok| {
        for (0..top_k) |k| {
            const p = tok * top_k + k;
            const pid = sids[p];
            const eid = eids[p];
            if (pid < 0 or eid < 0) continue;
            const src_row = y_pairs_f16[@as(usize, @intCast(pid)) * n_rows ..][0..n_rows];
            for (0..n_rows) |c| pair_vec[c] = @floatCast(fitq.f16ToF32(src_row[c]));
            try fitq.hadamardBlocksInplaceF64(pair_vec, 128);
            const os_words = if (eid == 0) m0.out_signs_words.? else m1.out_signs_words.?;
            const wt: f64 = @floatCast(wts[p]);
            for (0..n_rows) |c| {
                const bit = (os_words[c >> 5] >> @intCast(c & 31)) & 1;
                const sgn: f64 = if (bit != 0) -1.0 else 1.0;
                ref_f64[tok * n_rows + c] += wt * (pair_vec[c] * sgn);
            }
        }
    }

    const st = v2ComputeCosF64(got_f64, ref_f64);
    if (st.nan_count != 0 or st.cos < 0.9999 or st.rel_l2 > 0.01) {
        try out.print("[FAIL] fitq2 moe_unrot_reduce: cos={d:.6} rel={e:.3} nan={d}\n", .{ st.cos, st.rel_l2, st.nan_count });
        return error.VerificationFailed;
    }
    try out.print("[PASS] fitq2 moe_unrot_reduce (tokens={d}, top_k={d}, N={d}): cos={d:.6} rel={e:.3}\n", .{ n_tokens, top_k, n_rows, st.cos, st.rel_l2 });
}

fn runFitq2OffloadMoePass(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    arena: *arena_mod.VramArena,
    pager: *expert_pager.MoeExpertPager,
    res_w13_va: u64,
    res_w2_va: u64,
    paged_w13_va: u64,
    paged_w2_va: u64,
    shared_w13_sign_in_va: u64,
    w13_mask: u32,
    w2_mask: u32,
    m_tokens: u32,
    top_k: u32,
    n_exp: u32,
    H: u32,
    inter: u32,
    allocator: std.mem.Allocator,
    use_paged: bool,
    defer_unrot_reduce: bool,
    seed: u32,
    out_host: []u16,
) !void {
    const pairs = m_tokens * top_k;
    const k_blk_h = H / 128;
    const k_blk_i = inter / 128;

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * H);
    defer allocator.free(x_f16);
    v2FillRandF16(x_f16, seed);
    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 128);
    const x_i8_dev = try arena.alloc(@as(usize, pairs) * @max(H, inter), 128);
    const x_sc_dev = try arena.alloc(@as(usize, pairs) * @max(k_blk_h, k_blk_i) * @sizeOf(f32), 64);
    const x_sum_dev = try arena.alloc(@as(usize, pairs) * @max(k_blk_h, k_blk_i) * @sizeOf(i32), 64);
    const gu_dev = try arena.alloc(@as(usize, pairs) * 2 * inter * @sizeOf(u16), 256);
    const r_out_dev = try arena.alloc(@as(usize, pairs) * H * @sizeOf(u16), 256);

    const rids = try allocator.alloc(u32, pairs);
    defer allocator.free(rids);
    const wave_rids = try allocator.alloc(u32, pairs);
    defer allocator.free(wave_rids);
    for (0..m_tokens) |tok| {
        for (0..top_k) |k| {
            rids[tok * top_k + k] = @intCast((tok * 3 + k) % n_exp);
        }
    }
    const rids_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(rids), 64);
    const rwts = try allocator.alloc(f32, pairs);
    defer allocator.free(rwts);
    for (0..pairs) |pi| rwts[pi] = 0.25 + @as(f32, @floatFromInt(pi % 5)) * 0.15;
    const rwts_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(rwts), 64);
    const red_out_dev = try arena.alloc(@as(usize, m_tokens) * H * @sizeOf(u16), 256);
    const zero_out = try allocator.alloc(u16, @as(usize, pairs) * H);
    defer allocator.free(zero_out);
    @memset(zero_out, 0);
    try device.copyH2D(arena.buf, r_out_dev.offset, std.mem.sliceAsBytes(zero_out));

    const w13_va = if (use_paged) paged_w13_va else res_w13_va;
    const w2_va = if (use_paged) paged_w2_va else res_w2_va;

    const uniq_buf = try allocator.alloc(u32, n_exp);
    defer allocator.free(uniq_buf);
    const n_waves: usize = if (use_paged) blk: {
        const plan = expert_pager.planResidentFirstWaves(pager, 0, rids, n_exp, 1, 0, uniq_buf);
        const sb = pager.layerVramSlots(0);
        break :blk (plan.uniq_n + sb - 1) / sb;
    } else 1;
    const plan_all = expert_pager.planResidentFirstWaves(pager, 0, rids, n_exp, 1, 0, uniq_buf);
    const sb = if (use_paged) pager.layerVramSlots(0) else plan_all.uniq_n;

    var w_start: usize = 0;
    var wave_idx: usize = 0;
    while (wave_idx < n_waves) : (wave_idx += 1) {
        const w_end = @min(plan_all.uniq_n, w_start + sb);
        if (use_paged) {
            _ = expert_pager.buildWaveRids(rids, wave_rids, uniq_buf[w_start..w_end], n_exp, 1, 0);
            try device.copyH2D(arena.buf, rids_dev.offset, std.mem.sliceAsBytes(wave_rids));
            try pager.prepareLayerExpertsEx(0, uniq_buf[w_start..w_end], q, m_tokens > 12);
        } else {
            @memcpy(wave_rids, rids);
        }
        w_start = w_end;

        // Quantize input x for W13
        const q_args = abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_dev.va,
            .sign_in_va = shared_w13_sign_in_va,
            .out_i8_va = x_i8_dev.va,
            .out_sc_va = x_sc_dev.va,
            .out_sum_va = x_sum_dev.va,
            .n_rows = m_tokens,
            .k_cols = H,
            .rot_in = 128,
            .x_stride = H,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
        };
        const q_lds: u32 = if (q_args.rot_in > 128) 16384 else 0;
        try device.submitKernel(q, fk.quant_a8_blk128, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, q_lds, std.mem.asBytes(&q_args), null);
        try device.submitBarrier(q, &.{}, null);

        if (m_tokens <= 8) {
            const groups = try allocator.alloc(abi.Hix2MoeUniqueGroup, n_exp);
            defer allocator.free(groups);
            var n_uniq: u32 = 0;
            for (0..n_exp) |eid| {
                var grp = abi.Hix2MoeUniqueGroup{ .eid = @intCast(eid), .count = 0, .xrow = @splat(0), .out_pid = @splat(0) };
                for (wave_rids, 0..) |raw, pid| {
                    if (raw != abi.HIX2_MOE_SKIP_EID and (raw % n_exp) == eid) {
                        grp.xrow[grp.count] = @intCast(pid / top_k);
                        grp.out_pid[grp.count] = @intCast(pid);
                        grp.count += 1;
                    }
                }
                if (grp.count > 0) {
                    groups[n_uniq] = grp;
                    n_uniq += 1;
                }
            }
            if (n_uniq > 0) {
                const grp_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(groups[0..n_uniq]), 256);
                const nuniq_arr = [_]u32{n_uniq};
                const nuniq_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&nuniq_arr), 64);

                var m13 = w13_mask;
                while (m13 != 0) {
                    const cid: u32 = @ctz(m13);
                    m13 &= m13 - 1;
                    const ck = fk.forCode(cid);
                    const g_args = abi.Hix2FitqGemvA8GroupedArgs{
                        .x_i8_va = x_i8_dev.va,
                        .x_sc_va = x_sc_dev.va,
                        .x_sum_va = x_sum_dev.va,
                        .desc_va = w13_va,
                        .groups_va = grp_dev.va,
                        .num_uniq_va = nuniq_dev.va,
                        .out_va = gu_dev.va,
                        .out_stride = 2 * inter,
                        .out_f32 = 0,
                        .use_slc = 1,
                        .x_is_pid = 0,
                    };
                    try device.submitKernel(q, ck.gemv_a8_grouped, .{ (2 * inter + 63) / 64, n_uniq, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&g_args), null);
                }
                try device.submitBarrier(q, &.{}, null);

                const sw_args = abi.Hix2FitqSwigluQuantA8Args{
                    .gate_up_va = gu_dev.va,
                    .w13_descs_va = w13_va,
                    .w2_descs_va = w2_va,
                    .sorted_ids_va = rids_dev.va,
                    .out_i8_va = x_i8_dev.va,
                    .out_sc_va = x_sc_dev.va,
                    .out_sum_va = x_sum_dev.va,
                    .n_pairs = pairs,
                    .k_cols = inter,
                    .expert_mod = n_exp,
                    .gate_up_stride = 2 * inter,
                };
                try device.submitKernel(q, fk.swiglu_quant_a8_blk128, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), null);
                try device.submitBarrier(q, &.{}, null);

                for (0..n_uniq) |gi| {
                    for (0..groups[gi].count) |mi| {
                        groups[gi].xrow[mi] = groups[gi].out_pid[mi];
                    }
                }
                const grp2_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(groups[0..n_uniq]), 256);

                var m2 = w2_mask;
                while (m2 != 0) {
                    const cid: u32 = @ctz(m2);
                    m2 &= m2 - 1;
                    const ck = fk.forCode(cid);
                    const g2_args = abi.Hix2FitqGemvA8GroupedArgs{
                        .x_i8_va = x_i8_dev.va,
                        .x_sc_va = x_sc_dev.va,
                        .x_sum_va = x_sum_dev.va,
                        .desc_va = w2_va,
                        .groups_va = grp2_dev.va,
                        .num_uniq_va = nuniq_dev.va,
                        .out_va = r_out_dev.va,
                        .out_stride = H,
                        .out_f32 = 0,
                        .use_slc = 1,
                        .x_is_pid = 1,
                    };
                    try device.submitKernel(q, ck.gemv_a8_grouped, .{ (H + 63) / 64, n_uniq, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&g2_args), null);
                }
            }
        } else {
            const tile_bm: u32 = 16;
            const srt = try allocator.alloc(u32, pairs);
            defer allocator.free(srt);
            const ctas = try allocator.alloc(abi.Hix2MoeCtaInfo, pairs + n_exp);
            defer allocator.free(ctas);
            var srt_len: u32 = 0;
            var n_ctas: u32 = 0;
            for (0..n_exp) |eid| {
                const start_e = srt_len;
                for (wave_rids, 0..) |raw, pid| {
                    if (raw != abi.HIX2_MOE_SKIP_EID and (raw % n_exp) == eid) {
                        srt[srt_len] = @intCast(pid);
                        srt_len += 1;
                    }
                }
                var pos = start_e;
                while (pos < srt_len) : (pos += tile_bm) {
                    const cnt = @min(tile_bm, srt_len - pos);
                    ctas[n_ctas] = .{ .eid = @intCast(eid), .start = @intCast(pos), .count = @intCast(cnt) };
                    n_ctas += 1;
                }
            }
            if (n_ctas > 0) {
                const srt_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(srt[0..srt_len]), 64);
                const cta_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(ctas[0..n_ctas]), 64);
                const ncta_arr = [_]u32{n_ctas};
                const ncta_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&ncta_arr), 64);

                var m13 = w13_mask;
                while (m13 != 0) {
                    const cid: u32 = @ctz(m13);
                    m13 &= m13 - 1;
                    const ck = fk.forCode(cid);
                    const mm13 = abi.Hix2FitqGemmA8Args{
                        .x_i8_va = x_i8_dev.va,
                        .x_sc_va = x_sc_dev.va,
                        .x_sum_va = x_sum_dev.va,
                        .sorted_ids_va = srt_dev.va,
                        .cta_info_va = cta_dev.va,
                        .num_ctas_va = ncta_dev.va,
                        .descs_va = w13_va,
                        .out_va = gu_dev.va,
                        .pairs = pairs,
                        .x_src_div = top_k,
                        .out_stride = 2 * inter,
                        .expert_mod = n_exp,
                        .out_f32 = 0,
                        .split_k = 0,
                    };
                    try device.submitKernel(q, ck.gemm_a8_bm16, .{ n_ctas, (2 * inter + 127) / 128, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm13), null);
                }
                try device.submitBarrier(q, &.{}, null);

                const sw_args = abi.Hix2FitqSwigluQuantA8Args{
                    .gate_up_va = gu_dev.va,
                    .w13_descs_va = w13_va,
                    .w2_descs_va = w2_va,
                    .sorted_ids_va = rids_dev.va,
                    .out_i8_va = x_i8_dev.va,
                    .out_sc_va = x_sc_dev.va,
                    .out_sum_va = x_sum_dev.va,
                    .n_pairs = pairs,
                    .k_cols = inter,
                    .expert_mod = n_exp,
                    .gate_up_stride = 2 * inter,
                };
                try device.submitKernel(q, fk.swiglu_quant_a8_blk128, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), null);
                try device.submitBarrier(q, &.{}, null);

                var m2 = w2_mask;
                while (m2 != 0) {
                    const cid: u32 = @ctz(m2);
                    m2 &= m2 - 1;
                    const ck = fk.forCode(cid);
                    const mm2 = abi.Hix2FitqGemmA8Args{
                        .x_i8_va = x_i8_dev.va,
                        .x_sc_va = x_sc_dev.va,
                        .x_sum_va = x_sum_dev.va,
                        .sorted_ids_va = srt_dev.va,
                        .cta_info_va = cta_dev.va,
                        .num_ctas_va = ncta_dev.va,
                        .descs_va = w2_va,
                        .out_va = r_out_dev.va,
                        .pairs = pairs,
                        .x_src_div = 1,
                        .out_stride = H,
                        .expert_mod = n_exp,
                        .out_f32 = 0,
                        .split_k = 0,
                    };
                    try device.submitKernel(q, ck.gemm_a8_bm16, .{ n_ctas, (H + 127) / 128, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm2), null);
                }
            }
        }
        if (!defer_unrot_reduce) {
            const ur_args = abi.Hix2FitqUnrotOutArgs{
                .y_va = r_out_dev.va,
                .out_signs_va = 0,
                .descs_va = w2_va,
                .eids_va = rids_dev.va,
                .n_rows = pairs,
                .n_cols = H,
                .rot_out = 128,
                .out_stride = H,
                .expert_mod = n_exp,
                .is_f32 = 0,
            };
            try device.submitKernel(q, fk.unrot_out, .{ (H + 511) / 512, pairs, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ur_args), null);
        }
        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    if (use_paged) pager.unpinLayer(0);

    if (defer_unrot_reduce) {
        if (use_paged) {
            try device.copyH2D(arena.buf, rids_dev.offset, std.mem.sliceAsBytes(rids));
        }
        const ur_red = abi.Hix2FitqMoeUnrotReduceArgs{
            .y_pairs_va = r_out_dev.va,
            .sorted_ids_va = 0,
            .eids_va = rids_dev.va,
            .weights_va = rwts_dev.va,
            .descs_va = w2_va,
            .out_va = red_out_dev.va,
            .n_tokens = m_tokens,
            .top_k = top_k,
            .n_cols = H,
            .y_stride = H,
            .out_stride = H,
            .expert_mod = n_exp,
            .y_f32 = 0,
            .out_f32 = 0,
            .accum = 0,
        };
        try device.submitKernel(q, fk.moe_unrot_reduce, .{ (H + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ur_red), null);
        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(out_host), red_out_dev);
        return;
    }

    try arena.copyOut(device, std.mem.sliceAsBytes(out_host), r_out_dev);
}

fn testFitq2OffloadPagerCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    arena: *arena_mod.VramArena,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const n_exp: u32 = 6;
    const top_k: u32 = 2;
    const H: u32 = 256;
    const inter: u32 = 256;
    const w13_codes = [_]?fitq2.Code{ .fq4, .fq5, .fq4, .fq3, .fq5, .fq4 };
    const w2_codes = [_]?fitq2.Code{ .fq4, null, .fq3, .fq5, .fq4, null };

    var w13_mats: [n_exp]V2SyntheticMatrix = undefined;
    var w2_mats: [n_exp]V2SyntheticMatrix = undefined;
    var w13_inited: usize = 0;
    var w2_inited: usize = 0;
    defer {
        for (0..w13_inited) |i| w13_mats[i].deinit(allocator);
        for (0..w2_inited) |i| w2_mats[i].deinit(allocator);
    }

    var res_w13_descs: [n_exp]abi.Hix2FitqDesc = undefined;
    var res_w2_descs: [n_exp]abi.Hix2FitqDesc = undefined;
    var specs: [n_exp]expert_pager.FitqExpertSpec = undefined;
    var w13_mask: u32 = 0;
    var w2_mask: u32 = 0;

    w13_mats[0] = try buildSyntheticFitq2Matrix(allocator, device, arena, w13_codes[0], 2 * inter, H, 128, 128, 0xA100);
    w13_inited = 1;
    const shared_sign_in = FixedSignInRef{ .va = w13_mats[0].desc_host.sign_in_va, .words = w13_mats[0].sign_in_words.? };

    for (0..n_exp) |e| {
        if (e > 0) {
            w13_mats[e] = try buildSyntheticFitq2MatrixEx(allocator, device, arena, w13_codes[e], 2 * inter, H, 128, 128, shared_sign_in, @intCast(0xA100 + e * 13));
            w13_inited = e + 1;
        }
        w2_mats[e] = try buildSyntheticFitq2Matrix(allocator, device, arena, w2_codes[e], H, inter, 128, 128, @intCast(0xB200 + e * 17));
        w2_inited = e + 1;

        res_w13_descs[e] = w13_mats[e].desc_host;
        res_w2_descs[e] = w2_mats[e].desc_host;
        w13_mask |= @as(u32, 1) << @intCast(res_w13_descs[e].code);
        w2_mask |= @as(u32, 1) << @intCast(res_w2_descs[e].code);
        var w2_spec = w2_mats[e].toPagerSpec();
        w2_spec.fixed_out_signs_va = w2_mats[e].desc_host.out_signs_va;
        specs[e] = .{
            .w13 = w13_mats[e].toPagerSpec(),
            .w2 = w2_spec,
        };
    }

    const res_w13_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&res_w13_descs), 64);
    const res_w2_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&res_w2_descs), 64);

    var paged_w13_init: [n_exp]abi.Hix2FitqDesc = undefined;
    var paged_w2_init: [n_exp]abi.Hix2FitqDesc = undefined;
    for (0..n_exp) |e| {
        paged_w13_init[e] = res_w13_descs[e];
        paged_w13_init[e].qdata_va = 0;
        paged_w13_init[e].eff_scale_va = 0;
        paged_w13_init[e].out_signs_va = 0;
        paged_w2_init[e] = res_w2_descs[e];
        paged_w2_init[e].qdata_va = 0;
        paged_w2_init[e].eff_scale_va = 0;
        paged_w2_init[e].sign_in_va = 0;
    }
    const paged_w13_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&paged_w13_init), 64);
    const paged_w2_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&paged_w2_init), 64);

    const q_copy = try device.createQueue(0, .normal);
    defer device.destroyQueue(q_copy);
    var pager = try expert_pager.MoeExpertPager.initFromFitqSpecs(
        allocator,
        device,
        q_copy,
        &.{&specs},
        .{
            .dev_idx = 0,
            .vram_kind = mem_kind,
            .vram_slots_per_layer = 2,
            .ram_slots_per_layer = n_exp,
            .min_slots_per_layer = 2,
            .shared_vram_slab = true,
            .non_inclusive = true,
        },
    );
    defer pager.deinit();
    pager.attachLayerDescTables(0, arena.buf, paged_w13_dev.offset, arena.buf, paged_w2_dev.offset);

    for ([_]u32{ 3, 45 }) |m_tokens| {
        const pairs = m_tokens * top_k;
        const res_out = try allocator.alloc(u16, @as(usize, pairs) * H);
        defer allocator.free(res_out);
        const paged_out = try allocator.alloc(u16, @as(usize, pairs) * H);
        defer allocator.free(paged_out);

        try runFitq2OffloadMoePass(device, q, sig, fk, arena, &pager, res_w13_dev.va, res_w2_dev.va, paged_w13_dev.va, paged_w2_dev.va, shared_sign_in.va, w13_mask, w2_mask, m_tokens, top_k, n_exp, H, inter, allocator, false, false, 0xC100 + m_tokens, res_out);
        try runFitq2OffloadMoePass(device, q, sig, fk, arena, &pager, res_w13_dev.va, res_w2_dev.va, paged_w13_dev.va, paged_w2_dev.va, shared_sign_in.va, w13_mask, w2_mask, m_tokens, top_k, n_exp, H, inter, allocator, true, false, 0xC100 + m_tokens, paged_out);

        const st = blk_s: {
            const res_f64 = try v2F16BitsToF64Slice(allocator, res_out);
            defer allocator.free(res_f64);
            const paged_f64 = try v2F16BitsToF64Slice(allocator, paged_out);
            defer allocator.free(paged_f64);
            break :blk_s v2ComputeCosF64(paged_f64, res_f64);
        };
        if (st.nan_count != 0 or st.cos < 0.99999 or st.rel_l2 > 1e-4) {
            try out.print("[FAIL] fitq2 moe_offload M={d} (slots=2/{d}): cos={d:.6} rel={e:.3} nan={d}\n", .{ m_tokens, n_exp, st.cos, st.rel_l2, st.nan_count });
            return error.VerificationFailed;
        }
        try out.print("[PASS] fitq2 moe_offload M={d} (3 waves, mixed w13/w2 codes, rot=128/128): cos={d:.6} rel={e:.3}\n", .{ m_tokens, st.cos, st.rel_l2 });

        const red_len = @as(usize, m_tokens) * H;
        try runFitq2OffloadMoePass(device, q, sig, fk, arena, &pager, res_w13_dev.va, res_w2_dev.va, paged_w13_dev.va, paged_w2_dev.va, shared_sign_in.va, w13_mask, w2_mask, m_tokens, top_k, n_exp, H, inter, allocator, false, true, 0xD100 + m_tokens, res_out[0..red_len]);
        try runFitq2OffloadMoePass(device, q, sig, fk, arena, &pager, res_w13_dev.va, res_w2_dev.va, paged_w13_dev.va, paged_w2_dev.va, shared_sign_in.va, w13_mask, w2_mask, m_tokens, top_k, n_exp, H, inter, allocator, true, true, 0xD100 + m_tokens, paged_out[0..red_len]);
        const st_red = blk_r: {
            const res_f64 = try v2F16BitsToF64Slice(allocator, res_out[0..red_len]);
            defer allocator.free(res_f64);
            const paged_f64 = try v2F16BitsToF64Slice(allocator, paged_out[0..red_len]);
            defer allocator.free(paged_f64);
            break :blk_r v2ComputeCosF64(paged_f64, res_f64);
        };
        if (st_red.nan_count != 0 or st_red.cos < 0.99999 or st_red.rel_l2 > 1e-4) {
            try out.print("[FAIL] fitq2 moe_offload unrot_reduce M={d}: cos={d:.6} rel={e:.3} nan={d}\n", .{ m_tokens, st_red.cos, st_red.rel_l2, st_red.nan_count });
            return error.VerificationFailed;
        }
        try out.print("[PASS] fitq2 moe_offload + moe_unrot_reduce M={d}: cos={d:.6} rel={e:.3}\n", .{ m_tokens, st_red.cos, st_red.rel_l2 });
    }
}

// @min with a comptime cap of 16 produces u5. Widen before converting
// the list index to a byte offset so that 9 and 17 words do not wrap.
fn firstLoanCopyOffset(bank_slots: usize) usize {
    const transient: usize = @min(ds41_experts.DecodeStage.default_single_slots, bank_slots);
    return (1 + transient) * @sizeOf(u32);
}

test "FITQ2 loan copy offset follows the transient entries" {
    try std.testing.expectEqual(@as(usize, 36), firstLoanCopyOffset(8));
    try std.testing.expectEqual(@as(usize, 68), firstLoanCopyOffset(20));
}

/// Run an actual checkpoint expert through the DS4.1 projection path. A fixture
/// may store all other payloads as sparse holes. Only the named expert and its
/// input signs are read by this test.
pub fn runTestDeepSeekFitq2Expert(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    dir: []const u8,
    out: anytype,
) !void {
    if (comptime builtin.os.tag != .linux) return error.UnsupportedPlatform;
    if (device.gfxTarget(0) != hal.parseGfxTarget("gfx1030")) return error.ExpectedGfx1030;
    const ev_start = ebpf_monitor.readKfdEvictedMs();
    var opened = try fitq_common.openFitq2ContainerAndConfig(allocator, io, dir, .deepseek41, false);
    defer opened.c.close();
    const src: fitq_common.Fitq2Source = .{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };
    const expert = try ds41_weights.planFitq2Expert(src, &opened.mc, 0, 0);
    const kernels = try fitq_common.Fitq2Kernels.load(allocator, io, device, 0, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 16 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    var host_arena = try arena_mod.VramArena.init(device, 0, 16 * 1024 * 1024, .host_pinned);
    defer host_arena.deinit(device);
    if (host_arena.buf.host_ptr == null) return error.MissingHostPtr;
    var vram_signs = fitq_common.SignCache.init(allocator);
    defer vram_signs.deinit();
    var host_signs = fitq_common.SignCache.init(allocator);
    defer host_signs.deinit();

    const gate_up_name = "layers.0.ffn.experts.0.gate_up";
    const down_name = "layers.0.ffn.experts.0.down";
    const gate_up = try src.decodeToF32Alloc(allocator, gate_up_name);
    defer allocator.free(gate_up);
    const down = try src.decodeToF32Alloc(allocator, down_name);
    defer allocator.free(down);
    const split = @as(usize, expert.gate.r_out) * expert.gate.k_out;

    for ([_]struct {
        label: []const u8,
        name: []const u8,
        plan: *const fitq_common.ResolvedMatrixPlan,
        reference: []const f32,
    }{
        .{ .label = "gate", .name = gate_up_name, .plan = &expert.gate, .reference = gate_up[0..split] },
        .{ .label = "up", .name = gate_up_name, .plan = &expert.up, .reference = gate_up[split..] },
        .{ .label = "down", .name = down_name, .plan = &expert.down, .reference = down },
    }) |part| {
        const vram_desc = try fitq_common.uploadMatrixPlan(fitq_common.Fitq2Source, allocator, device, &arena, &src, &vram_signs, fitq_common.v2_codec_opts, part.name, part.plan, null);
        const host_desc = try fitq_common.uploadMatrixPlan(fitq_common.Fitq2Source, allocator, device, &host_arena, &src, &host_signs, fitq_common.v2_codec_opts, part.name, part.plan, null);
        const vram_dev = try arena.allocUpload(device, std.mem.asBytes(&vram_desc), 64);
        const host_dev = try arena.allocUpload(device, std.mem.asBytes(&host_desc), 64);
        const projections = [_]ds41_projection.Projection{
            .{ .desc = vram_desc, .desc_va = vram_dev.va },
            .{ .desc = host_desc, .desc_va = host_dev.va },
        };
        const n = part.plan.r_out;
        const k = part.plan.k_out;
        for ([_]u32{ 1, 8, 33 }) |m| {
            const act = try allocator.alloc(u16, @as(usize, m) * k);
            defer allocator.free(act);
            v2FillRandF16(act, 0xD541 + m);
            const input = try arena.allocUpload(device, std.mem.sliceAsBytes(act), 128);
            const scratch = try ds41_projection.Scratch.alloc(&arena, m, k);
            const result_len = @as(usize, m) * n;
            const output = try arena.alloc(result_len * @sizeOf(u16), 256);
            const vram_result = try allocator.alloc(u16, result_len);
            defer allocator.free(vram_result);
            const host_result = try allocator.alloc(u16, result_len);
            defer allocator.free(host_result);

            for (projections, [_][]u16{ vram_result, host_result }) |proj, dest| {
                try proj.submit(device, q, &kernels, scratch, input.va, k, output.va, n, m, .{});
                try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
                try device.waitSignal(q, sig, 5_000_000_000);
                try arena.copyOut(device, std.mem.sliceAsBytes(dest), output);
            }
            const equal = std.mem.eql(u16, vram_result, host_result);
            const ref = try refFitq2MatmulF64(allocator, act, part.reference, m, n, k);
            defer allocator.free(ref);
            const values = try v2F16BitsToF64Slice(allocator, vram_result);
            defer allocator.free(values);
            const stats = v2ComputeCosF64(values, ref);
            const pass = equal and stats.nan_count == 0 and stats.cos >= 0.999 and stats.rel_l2 <= 0.05;
            try out.print("[{s}] DS4.1 FITQ2 {s} M={d} N={d} K={d}: RAM/VRAM exact={any}, CPU cos={d:.6} rel={e:.3}, nan={d}\n", .{
                if (pass) "PASS" else "FAIL", part.label, m, n, k, equal, stats.cos, stats.rel_l2, stats.nan_count,
            });
            try out.flush();
            if (!pass) return error.VerificationFailed;
        }
    }
    if (kernels.clamped_swiglu_quant_a8_blk128 == null) return error.MissingFitq2ClampedSwiglu;
    try testDeepSeekFitq2RoutedExpert(allocator, io, device, q, sig, &arena, hsaco_dir, mem_kind, &opened.mc, src, kernels, gate_up, down, out);
    const ev_delta = ebpf_monitor.readKfdEvictedMs() -| ev_start;
    try out.print("[DS4.1 FITQ2] kfd_evicted_ms_delta={d} ms\n", .{ev_delta});
    try out.flush();
    if (ev_delta != 0) return error.KfdEvictions;
}

fn testDeepSeekFitq2RoutedExpert(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    arena: *arena_mod.VramArena,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    mc: *const @import("../loader/model_config.zig").ModelConfig,
    src: fitq_common.Fitq2Source,
    kernels: fitq_common.Fitq2Kernels,
    gate_up: []const f32,
    down: []const f32,
    out: anytype,
) !void {
    const tp = try ds41_weights.planTpSharding(mc, 4, 0);
    var layer = try ds41_experts.LayerPlan.resolve(allocator, src, mc, tp, 0);
    defer layer.deinit();
    // The ranged fixture carries the verified payload of expert 0.
    var sample = layer;
    sample.experts = layer.experts[0..1];
    const page_bytes = [_]usize{try sample.pageBytes()};
    const q_copy = try device.createQueue(0, .normal);
    defer device.destroyQueue(q_copy);
    const resident = try ds41_experts.initStaticPager(allocator, device, 0, q_copy, mem_kind, 1, 1, &page_bytes, null);
    defer allocator.destroy(resident);
    defer resident.deinit();
    var pinned = try expert_pager.MoeExpertPager.initStaged(allocator, device, q_copy, 1, 1, &page_bytes, .{
        .vram_kind = mem_kind,
        .vram_slots_per_layer = 1,
        .ram_slots_per_layer = 1,
        .min_slots_per_layer = 1,
        .shared_vram_slab = false,
        .non_inclusive = false,
    });
    defer pinned.deinit();
    const vram_bank = try sample.uploadStaticBank(device, arena, resident, 0);
    const host_bank = try sample.uploadStaticBank(device, arena, &pinned, 0);
    if (vram_bank.host_experts != 0 or host_bank.host_experts != 1) return error.InvalidExpertMemoryTier;

    const n: u32 = 8;
    const hidden = mc.hidden_size;
    const inter = mc.intermediate_size;
    const fwd = try ds41_experts.Forward.init(arena, kernels, n, 1, hidden, inter);
    const eids: [n]i32 = @splat(0);
    const routes = try arena.allocUpload(device, std.mem.asBytes(&eids), 64);
    const values = try allocator.alloc(u16, @as(usize, n) * hidden);
    defer allocator.free(values);
    v2FillRandF16(values, 0xD541C);
    for (values) |*bits| {
        const v: f16 = @bitCast(bits.*);
        bits.* = @bitCast(v * 8.0);
    }
    const input = try arena.allocUpload(device, std.mem.sliceAsBytes(values), 128);
    const output = try arena.alloc(values.len * @sizeOf(u16), 128);
    const vram_result = try allocator.alloc(u16, values.len);
    defer allocator.free(vram_result);
    const host_result = try allocator.alloc(u16, values.len);
    defer allocator.free(host_result);
    for ([_]ds41_experts.Bank{ vram_bank, host_bank }, [_][]u16{ vram_result, host_result }) |bank, result| {
        try fwd.submit(device, q, bank, input.va, routes.va, output.va, n, 1, hidden, inter, mc.swiglu_limit, .routed);
        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(result), output);
    }
    const gate_ref = try refFitq2MatmulF64(allocator, values, gate_up, n, 2 * inter, hidden);
    defer allocator.free(gate_ref);
    const activated = try allocator.alloc(u16, @as(usize, n) * inter);
    defer allocator.free(activated);
    const limit: f64 = mc.swiglu_limit;
    var clamp_count: usize = 0;
    for (0..n) |row| {
        for (0..inter) |col| {
            const orig_gate = gate_ref[row * 2 * inter + col];
            const orig_up = gate_ref[row * 2 * inter + inter + col];
            const gate = @min(orig_gate, limit);
            const up = std.math.clamp(orig_up, -limit, limit);
            clamp_count += @intFromBool(gate != orig_gate or up != orig_up);
            const product: f16 = @floatCast((gate / (1.0 + @exp(-gate))) * up);
            activated[row * inter + col] = @bitCast(product);
        }
    }
    const reference = try refFitq2MatmulF64(allocator, activated, down, n, hidden, inter);
    defer allocator.free(reference);
    const actual = try v2F16BitsToF64Slice(allocator, host_result);
    defer allocator.free(actual);
    const equal = std.mem.eql(u16, vram_result, host_result);
    const stats = v2ComputeCosF64(actual, reference);
    const pass = equal and clamp_count > 0 and stats.nan_count == 0 and stats.cos >= 0.999 and stats.rel_l2 <= 0.05;
    try out.print("[{s}] DS4.1 FITQ2 routed expert M={d}: RAM/VRAM exact={any}, CPU cos={d:.6} rel={e:.3}, clamp_count={d}, nan={d}\n", .{
        if (pass) "PASS" else "FAIL", n, equal, stats.cos, stats.rel_l2, clamp_count, stats.nan_count,
    });
    try out.flush();
    if (!pass) return error.VerificationFailed;

    if (ds41_experts.groupedPrefillEnabled(1, false)) {
        const sort = try ds41_experts.loadGroupedSortKernel(allocator, io, device, 0, hsaco_dir);
        var scratch = try arena_mod.VramArena.init(device, 0, 16 * 1024 * 1024, mem_kind);
        defer scratch.deinit(device);
        const m: u32 = 33;
        const tk: u32 = 2;
        const pairs = m * tk;
        const counts = try scratch.alloc(64, 64);
        const groups = try scratch.alloc(pairs * @sizeOf(abi.Hix2MoeCtaInfo), 64);
        const sorted = try scratch.alloc(pairs * @sizeOf(u32), 64);
        const tiles: ds41_experts.GroupedTiles = .{ .sorted_ids_va = sorted.va, .cta_info_va = groups.va, .num_ctas_va = counts.va };
        var local_routes: [pairs]u32 = undefined;
        for (0..m) |i| {
            local_routes[i * tk + i % 2] = 0;
            local_routes[i * tk + (i + 1) % 2] = std.math.maxInt(u32);
        }
        const local_routes_dev = try scratch.allocUpload(device, std.mem.asBytes(&local_routes), 64);
        const inputs = try allocator.alloc(u16, @as(usize, m) * hidden);
        defer allocator.free(inputs);
        v2FillRandF16(inputs, 0xD541D);
        const inputs_dev = try scratch.allocUpload(device, std.mem.sliceAsBytes(inputs), 128);
        const prefill = try ds41_experts.Forward.init(&scratch, kernels, m, tk, hidden, inter);
        const baseline = try allocator.alloc(u16, @as(usize, pairs) * hidden);
        defer allocator.free(baseline);
        const grouped_host = try allocator.alloc(u16, baseline.len);
        defer allocator.free(grouped_host);
        const grouped_vram = try allocator.alloc(u16, baseline.len);
        defer allocator.free(grouped_vram);
        const bytes = baseline.len * @sizeOf(u16);
        for ([_]ds41_experts.Bank{ host_bank, host_bank, vram_bank }, [_][]u16{ baseline, grouped_host, grouped_vram }, [_]?ds41_experts.GroupedTiles{ null, tiles, tiles }) |bank, result, grouping| {
            @memset(result, 0);
            const output_dev = try scratch.allocUpload(device, std.mem.sliceAsBytes(result), 128);
            if (grouping) |g| try g.sort(device, q, sort, local_routes_dev.va, m, tk, bank.n_experts_local);
            try prefill.submit(device, q, bank, inputs_dev.va, local_routes_dev.va, output_dev.va, m, tk, hidden, inter, mc.swiglu_limit, if (grouping) |g| .{ .grouped_prefill = g } else .routed);
            try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
            try device.waitSignal(q, sig, 5_000_000_000);
            try scratch.copyOut(device, std.mem.sliceAsBytes(result)[0..bytes], output_dev);
        }
        const expected = try v2F16BitsToF64Slice(allocator, baseline);
        defer allocator.free(expected);
        const got = try v2F16BitsToF64Slice(allocator, grouped_host);
        defer allocator.free(got);
        const grouped_stats = v2ComputeCosF64(got, expected);
        const tier_exact = std.mem.eql(u16, grouped_host, grouped_vram);
        const grouped_ok = tier_exact and grouped_stats.nan_count == 0 and grouped_stats.rel_l2 <= 0.003;
        try out.print("[{s}] DS4.1 FITQ2 routed group M={d} K={d}: RAM/VRAM exact={any}, GEMV exact={any}, rel={e:.3}, nan={d}\n", .{
            if (grouped_ok) "PASS" else "FAIL", m, tk, tier_exact, std.mem.eql(u16, baseline, grouped_host), grouped_stats.rel_l2, grouped_stats.nan_count,
        });
        try out.flush();
        if (!grouped_ok) return error.VerificationFailed;

        if (util.env.parseBoolTrue(util.env.getSlice(util.env.Names.ds41_fitq2_stage_prefill) orelse "0")) {
            const compact = ds41_experts.compactResidencyEnabled();
            var duplicated: [3]@TypeOf(sample.experts[0]) = @splat(sample.experts[0]);
            duplicated[0].local_id = 1;
            if (compact) duplicated[1].local_id = 2;
            const experts: u32 = if (compact) 3 else 2;
            const resident_count = experts - 1;
            const staged_page = page_bytes[0] + (if (compact) @as(usize, 256) else 0);
            var staged_plan = sample;
            staged_plan.experts = duplicated[0..experts];
            const staged_pages: [3]usize = @splat(staged_page);
            const prefix: []const usize = &.{page_bytes[0]};
            const packed_sizes: [3][]const usize = @splat(prefix);
            const pager = try ds41_experts.initStaticPager(allocator, device, 0, q_copy, mem_kind, experts, resident_count, &staged_pages, if (compact) &packed_sizes else null);
            defer allocator.destroy(pager);
            defer pager.deinit();
            const hot_loan = ds41_experts.hotLoanEnabled();
            const stage_slots = ds41_experts.prefillBankSlots(if (hot_loan) 8 else 1, 3, 0);
            try pager.reserveFixedPrefillStage(stage_slots, stage_slots * staged_page, mem_kind);
            var banks: [3]ds41_experts.Bank = undefined;
            for (&banks, 0..) |*bank, li| {
                bank.* = try staged_plan.uploadStaticBank(device, &scratch, pager, li);
                if (bank.host_experts != 1 or pager.isExpertResidentInVram(li, resident_count)) return error.InvalidExpertMemoryTier;
                if (compact and (!pager.isExpertResidentInVram(li, 0) or !pager.isExpertResidentInVram(li, 1))) return error.InvalidExpertMemoryTier;
            }
            const staged_output = try scratch.alloc(bytes, 128);
            try pager.beginPrefillColdStage(0);
            for (banks, 0..) |bank, li| {
                if (li + 1 < banks.len) try pager.beginPrefillColdStage(li + 1);
                try pager.waitPrefillColdStage(li, q);
                const cold_va = pager.getExpertActiveSlotVa(li, resident_count) orelse return error.InvalidExpertMemoryTier;
                const expected_descs = pager.getExpertMeta(li, resident_count);
                const staged_descs = bank.staged();
                for ([_]u64{ staged_descs.gate_up_descs_va, staged_descs.down_descs_va }, [_]u64{
                    expected_descs.makeDescFitqW13(cold_va).qdata_va,
                    expected_descs.makeDescFitqW2(cold_va).qdata_va,
                }) |va, expected_va| {
                    var desc: abi.Hix2FitqDesc = undefined;
                    try device.copyD2H(std.mem.asBytes(&desc), scratch.buf, @intCast(va - scratch.buf.va));
                    if (desc.qdata_va != expected_va) return error.VerificationFailed;
                }
                @memset(grouped_vram, 0);
                try scratch.copyIn(device, staged_output, std.mem.sliceAsBytes(grouped_vram));
                try tiles.sort(device, q, sort, local_routes_dev.va, m, tk, bank.n_experts_local);
                try prefill.submit(device, q, staged_descs, inputs_dev.va, local_routes_dev.va, staged_output.va, m, tk, hidden, inter, mc.swiglu_limit, .{ .grouped_prefill = tiles });
                try pager.releasePrefillColdStage(li, q);
                try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
                try device.waitSignal(q, sig, 5_000_000_000);
                try scratch.copyOut(device, std.mem.sliceAsBytes(grouped_vram), staged_output);
                if (!std.mem.eql(u16, grouped_host, grouped_vram) or pager.getExpertActiveSlotVa(li, resident_count) != null) return error.VerificationFailed;
            }
            try pager.drainPrefillColdStage(q);
            try out.print("[PASS] DS4.1 FITQ2 staged group M={d} K={d}: swapped IDs mapped to their staged pages and matched pinned RAM\n", .{ m, tk });
            if (compact) try out.print("[PASS] DS4.1 FITQ2 compact resident M={d} K={d}: exact-size and fixed experts survived all three staged layers\n", .{ m, tk });
            try out.flush();

            if (ds41_experts.decodeStageEnabled()) {
                const loan = pager.idlePrefillBank() orelse return error.MissingFitq2ExpertGpuAddress;
                const decode_stage = try ds41_experts.DecodeStage.init(allocator, io, device, 0, hsaco_dir, &scratch, experts, banks.len);
                const overlap = if (ds41_experts.overlapStageEnabled())
                    try ds41_experts.DecodeStageOverlap.init(allocator, device, 0, 2)
                else
                    null;
                defer if (overlap) |state| state.deinit(allocator, device, 0);
                const decode_routes = [_]u32{ 0, 1, 0, 0, 1, 0, 1, 1, 0, std.math.maxInt(u32), 1, 0, 1, 1, 0, 1 };
                const decode_routes_dev = try scratch.allocUpload(device, std.mem.asBytes(&decode_routes), 64);
                const decode_m: u32 = decode_routes.len / tk;
                const decode_len = decode_routes.len * hidden;
                const compare = grouped_host[0..decode_len];
                const staged_result = grouped_vram[0..decode_len];
                const decode_output = try scratch.alloc(decode_len * @sizeOf(u16), 128);
                const sort_verify = if (ds41_experts.groupedVerifyEnabled()) kernel: {
                    const module = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_moe.hsaco");
                    break :kernel try device.getKernel(module, "hix2_qwen4_moe_group_small_m");
                } else null;
                const verify_groups: ds41_experts.VerifyGroups = .{
                    .groups_va = if (sort_verify != null) (try scratch.alloc(decode_routes.len * @sizeOf(abi.Hix2MoeUniqueGroup), 64)).va else 0,
                    .num_uniq_va = counts.va,
                    .tokens = decode_m,
                };
                for (banks[0..2], 0..) |bank, li| {
                    const staged_bank = if (overlap) |state|
                        try state.begin(device, q, li, decode_stage, bank, loan, decode_routes_dev.va, decode_routes.len)
                    else
                        try decode_stage.submit(device, q, bank, loan, decode_routes_dev.va, decode_routes.len);
                    for ([_]ds41_experts.Bank{ bank, staged_bank }, [_][]u16{ compare, staged_result }, 0..) |route_bank, result, variant| {
                        @memset(result, 0);
                        try scratch.copyIn(device, decode_output, std.mem.sliceAsBytes(result));
                        if (variant == 1) {
                            if (overlap) |state| try state.depend(device, q, li);
                        }
                        try prefill.submit(device, q, route_bank, inputs_dev.va, decode_routes_dev.va, decode_output.va, decode_m, tk, hidden, inter, mc.swiglu_limit, .routed);
                        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
                        try device.waitSignal(q, sig, 5_000_000_000);
                        try scratch.copyOut(device, std.mem.sliceAsBytes(result), decode_output);
                    }
                    const meta = pager.getExpertMeta(li, resident_count);
                    var desc: abi.Hix2FitqDesc = undefined;
                    try device.copyD2H(std.mem.asBytes(&desc), scratch.buf, @intCast(staged_bank.gate_up_descs_va - scratch.buf.va));
                    const layer_va = if (hot_loan)
                        loan.va + (@min(ds41_experts.DecodeStage.default_single_slots, loan.slots) + li * ds41_experts.hotLoanSlots(0)) * loan.slot_bytes
                    else
                        loan.va;
                    if (desc.qdata_va != meta.makeDescFitqW13(layer_va).qdata_va) return error.DecodeStagePageMismatch;
                    if (desc.sign_in_va != meta.makeDescFitqW13(layer_va).sign_in_va) return error.DecodeStageSignMismatch;
                    if (!std.mem.eql(u16, compare, staged_result)) return error.DecodeStageResultMismatch;
                    if (sort_verify) |sort_small| {
                        @memset(staged_result, 0);
                        try scratch.copyIn(device, decode_output, std.mem.sliceAsBytes(staged_result));
                        try verify_groups.sort(device, q, sort_small, decode_routes_dev.va, tk, bank.n_experts_local);
                        try prefill.submit(device, q, staged_bank, inputs_dev.va, decode_routes_dev.va, decode_output.va, decode_m, tk, hidden, inter, mc.swiglu_limit, .{ .grouped_verify = verify_groups });
                        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
                        try device.waitSignal(q, sig, 5_000_000_000);
                        try scratch.copyOut(device, std.mem.sliceAsBytes(staged_result), decode_output);
                        if (!std.mem.eql(u16, compare, staged_result)) return error.DecodeGroupedResultMismatch;
                    }
                }
                if (hot_loan) {
                    const copy_id_offset = decode_stage.copy_list_va - scratch.buf.va + firstLoanCopyOffset(loan.slots);
                    _ = try decode_stage.submit(device, q, banks[0], loan, decode_routes_dev.va, decode_routes.len);
                    try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
                    try device.waitSignal(q, sig, 5_000_000_000);
                    var copy_id: u32 = undefined;
                    try device.copyD2H(std.mem.asBytes(&copy_id), scratch.buf, @intCast(copy_id_offset));
                    if (copy_id != abi.HIX2_MOE_SKIP_EID) return error.DecodeCacheHitMismatch;
                    for (0..2) |li| {
                        try pager.beginPrefillColdStage(li);
                        try pager.waitPrefillColdStage(li, q);
                        try pager.releasePrefillColdStage(li, q);
                    }
                    try pager.drainPrefillColdStage(q);
                    const after_prefill = pager.idlePrefillBank() orelse return error.MissingFitq2ExpertGpuAddress;
                    _ = try decode_stage.submit(device, q, banks[0], after_prefill, decode_routes_dev.va, decode_routes.len);
                    try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
                    try device.waitSignal(q, sig, 5_000_000_000);
                    try device.copyD2H(std.mem.asBytes(&copy_id), scratch.buf, @intCast(copy_id_offset));
                    if (copy_id != 0 or after_prefill.generation <= loan.generation) return error.DecodeCacheRefreshMismatch;
                    try out.print("[PASS] DS4.1 FITQ2 hot loan M={d} K={d}: reuses a cold expert between turns and recopies after prefill\n", .{ decode_m, tk });
                }
                try out.print("[PASS] DS4.1 FITQ2 decode stage M={d} K={d}: two layers matched pinned RAM with a shared prefill bank\n", .{ decode_m, tk });
                if (overlap != null) try out.print("[PASS] DS4.1 FITQ2 overlap stage M={d} K={d}: cross-queue staging matched both layers\n", .{ decode_m, tk });
                if (sort_verify != null) try out.print("[PASS] DS4.1 FITQ2 grouped staged verify M={d} K={d}: both layers matched direct pinned-RAM dispatch\n", .{ decode_m, tk });
                try out.flush();
            }
        }

        if (ds41_experts.groupedVerifyEnabled()) {
            const module = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_moe.hsaco");
            const sort_small = try device.getKernel(module, "hix2_qwen4_moe_group_small_m");
            const small_groups = try scratch.alloc(16 * @sizeOf(abi.Hix2MoeUniqueGroup), 64);
            const small_output = try scratch.alloc(16 * hidden * @sizeOf(u16), 128);
            const tail_routes: [12]u32 = @splat(0);
            const routes_verify = [_]u32{ 0, 0, 0, abi.HIX2_MOE_SKIP_EID } ++ tail_routes;
            const routes_dev = try scratch.allocUpload(device, std.mem.asBytes(&routes_verify), 64);
            for ([_]u32{ 2, 4, 5, 8 }) |batch| {
                const n_values = batch * tk * hidden;
                const verify_groups: ds41_experts.VerifyGroups = .{
                    .groups_va = small_groups.va,
                    .num_uniq_va = counts.va,
                    .tokens = batch,
                };
                var elapsed_ms: [2]f64 = undefined;
                for ([_]ds41_experts.Dispatch{ .routed, .{ .grouped_verify = verify_groups } }, [_][]u16{ baseline[0..n_values], grouped_host[0..n_values] }, &elapsed_ms) |dispatch, result, *elapsed| {
                    @memset(result, 0);
                    try scratch.copyIn(device, small_output, std.mem.sliceAsBytes(result));
                    const begin = std.Io.Timestamp.now(io, .awake);
                    for (0..5) |_| {
                        if (dispatch == .grouped_verify) try verify_groups.sort(device, q, sort_small, routes_dev.va, tk, host_bank.n_experts_local);
                        try prefill.submit(device, q, host_bank, inputs_dev.va, routes_dev.va, small_output.va, batch, tk, hidden, inter, mc.swiglu_limit, dispatch);
                        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
                        try device.waitSignal(q, sig, 5_000_000_000);
                    }
                    elapsed.* = @as(f64, @floatFromInt(begin.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 5.0e6;
                    try scratch.copyOut(device, std.mem.sliceAsBytes(result), .{
                        .va = small_output.va,
                        .offset = small_output.offset,
                        .size = std.mem.sliceAsBytes(result).len,
                    });
                }
                const exact = std.mem.eql(u16, baseline[0..n_values], grouped_host[0..n_values]);
                try out.print("[{s}] DS4.1 FITQ2 grouped verify M={d} K={d}: paired pinned-RAM exact={any}, routed={d:.3}ms grouped={d:.3}ms\n", .{
                    if (exact) "PASS" else "FAIL", batch, tk, exact, elapsed_ms[0], elapsed_ms[1],
                });
                try out.flush();
                if (!exact) return error.VerificationFailed;
            }
        }
    }
}

pub fn runTestFitq2(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const ev_start = if (comptime builtin.os.tag == .linux) ebpf_monitor.readKfdEvictedMs() else 0;
    var fk = try types.Fitq2Kernels.load(allocator, io, device, 0, hsaco_dir);
    const fitq_env = @import("util").env;
    if (device.gfxTarget(0) == hal.parseGfxTarget("gfx1030") and
        fitq_env.parseBoolTrue(fitq_env.getSlice(fitq_env.Names.fitq2_plain8_wave32) orelse "0"))
    {
        fk.plain8_wave32 = try types.Fitq2Kernels.loadPlain8Wave32(allocator, io, device, 0, hsaco_dir);
    }
    if (device.gfxTarget(0) == hal.parseGfxTarget("gfx1030") and
        fitq_env.parseBoolTrue(fitq_env.getSlice(fitq_env.Names.fitq2_bm16_wave32) orelse "0"))
    {
        fk.bm16_wave32 = try types.Fitq2Kernels.loadBm16Wave32(allocator, io, device, 0, hsaco_dir);
    }
    var arena = try arena_mod.VramArena.init(device, 0, 256 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    // Exercise all 15 packed FITQ 2.0 codes across GEMV, SK4 GEMV, GEMM BM16/32/64, Split-K, and rotations.
    for (ALL_V2_CODES, 0..) |code, ci| {
        const sbase: u32 = 0x7100 + @as(u32, @intCast(ci)) * 32;
        try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, code, 1, 256, 256, 256, 128, false, .gemv, sbase + 1, out);
        try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, code, 2, 128, 512, 512, 128, false, .gemv_cta_sk4, sbase + 2, out);
        try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, code, 16, 256, 256, 256, 128, false, .gemm_bm16, sbase + 3, out);
        try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, code, 16, 256, 256, 256, 128, false, .gemm_bm16_splitk, sbase + 5, out);
        try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, code, 33, 256, 256, 256, 128, false, .gemm, sbase + 6, out);
        try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, code, 19, 256, 512, 256, 128, true, .gemm_splitk, sbase + 4, out);
        try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, code, 67, 256, 256, 256, 128, false, .gemm_bm64, sbase + 7, out);
        try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, code, 65, 256, 512, 256, 128, true, .gemm_bm64_splitk, sbase + 8, out);
    }

    // Exercise rot_in = 1024 Wave32+cross_lds and rot_in = 16384 Kronecker FWHT quantizer + GEMV + M=5 BM16_SPLITK.
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, .fq4, 1, 128, 2048, 1024, 128, false, .gemv, 0x7900, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, .fq4, 1, 128, 16384, 16384, 128, false, .gemv, 0x7901, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, .fq4, 5, 256, 512, 128, 128, false, .gemm_bm16_splitk, 0x7902, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, .fq6, 5, 256, 512, 128, 128, false, .gemm_bm16_splitk, 0x7903, out);

    // Exercise M=45 (TINY prompt boundary) with rot_in=128/rot_out=128 across fq4, fq5, and v2_plain8.
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, .fq4, 45, 256, 512, 128, 128, false, .gemm_bm16, 0x7A01, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, .fq4, 45, 256, 512, 128, 128, false, .gemm, 0x7A02, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, .fq4, 45, 256, 512, 128, 128, false, .gemm_bm64, 0x7A03, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, .fq5, 45, 256, 512, 128, 128, false, .gemm_bm64, 0x7A04, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, .fq4, 45, 256, 2048, 2048, 1, false, .gemm_bm64_splitk, 0x8005, out);

    // Exercise v2_plain8 (unrotated AND rotated 128/128 across GEMV, SK4, BM16, BM32, BM64, Split-K).
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, null, 1, 256, 2048, 2048, 128, false, .gemv, 0x8001, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, null, 2, 256, 2048, 2048, 128, false, .gemv_cta_sk4, 0x8002, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, null, 1, 256, 512, 128, 128, false, .gemv, 0x8011, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, null, 2, 256, 512, 128, 128, false, .gemv_cta_sk4, 0x8012, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, null, 16, 256, 512, 128, 128, false, .gemm_bm16, 0x8013, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, null, 45, 256, 512, 128, 128, false, .gemm, 0x8014, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, null, 45, 256, 512, 128, 128, false, .gemm_bm64, 0x8015, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, null, 45, 256, 512, 128, 128, false, .gemm_bm64_splitk, 0x8016, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, null, 17, 256, 256, 1, 1, true, .gemm_splitk, 0x8003, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, null, 67, 256, 256, 1, 1, false, .gemm_bm64, 0x8004, out);
    try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, null, 45, 256, 512, 1, 1, false, .gemm_bm64_splitk, 0x8006, out);

    // Exercise grouped GEMV paths (regular & cta_sk4).
    try testFitq2GroupedGemvCase(allocator, device, q, sig, fk, &arena, .fq0p5, false, 0x9001, out);
    try testFitq2GroupedGemvCase(allocator, device, q, sig, fk, &arena, .fq4, true, 0x9002, out);
    try testFitq2GroupedGemvCase(allocator, device, q, sig, fk, &arena, .fq6, true, 0x9003, out);
    try testFitq2GroupedGemvCase(allocator, device, q, sig, fk, &arena, null, false, 0x9004, out);
    try testFitq2GroupedGemvCase(allocator, device, q, sig, fk, &arena, null, true, 0x9005, out);

    // Exercise sorted MoE BM64 + deferred per-expert unrot across multiple CTAs, moe_unrot_reduce, and MoeExpertPager multi-wave offload.
    try testFitq2SortedMoeBm64Case(allocator, device, q, sig, fk, &arena, .fq4, 0x9101, out);
    try testFitq2SortedMoeBm64Case(allocator, device, q, sig, fk, &arena, null, 0x9102, out);
    try testFitq2MoeUnrotReduceCase(allocator, device, q, sig, fk, &arena, out);
    try testFitq2OffloadPagerCase(allocator, device, q, sig, fk, &arena, mem_kind, out);

    if (fk.plain8_wave32 != null) {
        for ([_]u32{ 4, 5, 6, 7, 8 }) |m| {
            for ([_]bool{ false, true }) |fp32| {
                try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, null, m, 288, 2304, 128, 1, fp32, if (m == 4) .gemv_m4 else .gemv_m8, 0x9450 + m, out);
            }
        }
    }

    // Exercise Commit 3 dense multi-M (gemv_a8_m4/m8) and unified v4_any mixed-codec kernels.
    if (fk.by_code[0].has_m4_m8) {
        const m4_m8_codes = [_]?fitq2.Code{ .fq2p5, .fq3, .fq3p5, .fq4, .fq4p5, .fq5, .fq5p5, .fq6, null };
        for (m4_m8_codes, 0..) |mc, mi| {
            const sb: u32 = 0x9300 + @as(u32, @intCast(mi)) * 16;
            try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, mc, 3, 256, 256, 128, 128, false, .gemv_m4, sb + 1, out);
            try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, mc, 4, 256, 512, 1, 1, false, .gemv_m4, sb + 2, out);
            try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, mc, 5, 256, 256, 128, 128, true, .gemv_m8, sb + 3, out);
            try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, mc, 8, 256, 512, 128, 1, false, .gemv_m8, sb + 4, out);
        }
    }
    if (fk.has_v4_split) {
        const wave32 = if (device.gfxTarget(0) == hal.parseGfxTarget("gfx1030") and
            fitq_env.parseBoolTrue(fitq_env.getSlice(fitq_env.Names.fitq2_grouped_wave32) orelse "0"))
            try types.Fitq2Kernels.loadGroupedWave32(allocator, io, device, 0, hsaco_dir)
        else
            null;
        try testFitq2V4AnyMixedMoeSuite(allocator, device, q, sig, fk, wave32, &arena, out);
    }

    // Exercise Commit 4 cooperative-LDS BM=64, BN=128 GEMM (+ split-K) across packed codes + v2_plain8.
    const bn128_codes = [_]?fitq2.Code{ .fq2p5, .fq3p5, .fq4, .fq5p5, .fq6, null };
    for (bn128_codes, 0..) |bc, bi| {
        const sb: u32 = 0x9900 + @as(u32, @intCast(bi)) * 16;
        try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, bc, 65, 256, 512, 128, 128, false, .gemm_bm64_bn128, sb + 1, out);
        try testFitq2CodePipelineCase(allocator, device, q, sig, fk, &arena, bc, 67, 256, 512, 128, 1, true, .gemm_bm64_bn128_splitk, sb + 2, out);
    }

    // Exercise blk128 SwiGLU + FWHT + EP expert resolution.
    try testFitq2SwigluQuantBlk128AndEpMoe(allocator, device, q, sig, fk, &arena, out);

    // Stage A Gate 1 standalone hot-kernel microbench (rotating >96 MiB slabs to prevent false MALL hits).
    try benchFitq2StageAHotKernels(allocator, device, q, sig, fk, &arena, out);

    const ev_end = if (comptime builtin.os.tag == .linux) ebpf_monitor.readKfdEvictedMs() else 0;
    try out.print("[FITQ2] ALL GPU PARITY TESTS PASSED (kfd_evicted_ms_delta={d})\n", .{ev_end -| ev_start});
    try out.flush();
}

fn testFitq2V4AnyMixedMoeSuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    wave32: ?hal.KernelDesc,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const v4_codes = [_]fitq2.Code{
        .fq1p75, .fq2,   .fq2p5, .fq3,   .fq3p5,
        .fq4,    .fq4p5, .fq5,   .fq5p5, .fq6,
    };
    const lo_codes = [_]fitq2.Code{ .fq1p75, .fq2, .fq2p5, .fq3, .fq3p5, .fq4, .fq4p5 };
    const hi_codes = [_]fitq2.Code{ .fq5, .fq5p5, .fq6 };
    for (v4_codes, 0..) |vc, vi| {
        const sb: u32 = 0x9500 + @as(u32, @intCast(vi)) * 16;
        try testFitq2CodePipelineCaseEx(allocator, device, q, sig, fk, arena, vc, 1, 256, 256, 128, 128, false, .gemv, true, sb + 1, out);
        try testFitq2CodePipelineCaseEx(allocator, device, q, sig, fk, arena, vc, 2, 256, 512, 128, 128, false, .gemv_cta_sk4, true, sb + 2, out);
        try testFitq2CodePipelineCaseEx(allocator, device, q, sig, fk, arena, vc, 4, 256, 256, 128, 128, false, .gemv_m4, true, sb + 3, out);
        try testFitq2CodePipelineCaseEx(allocator, device, q, sig, fk, arena, vc, 7, 256, 256, 128, 128, true, .gemv_m8, true, sb + 4, out);
    }
    _ = lo_codes;
    _ = hi_codes;

    // Exercise mixed-code MoE descriptors across v4_lo (fq1p75..fq4p5) and v4_hi (fq5..fq6):
    // 1) EP routed M=1 (ep_world=2, ep_rank=1), 2) grouped_m4 / cta_sk4_grouped_m4 / cta_sk4_grouped (M=5), 3) sorted bm16 / bm64.
    const n_exp_global: usize = v4_codes.len;
    const n_exp_local: usize = 5;
    const n_rows: u32 = 256;
    const k_cols: u32 = 512;
    const k_blk: u32 = k_cols / 128;

    var mats_all: [n_exp_global]V2SyntheticMatrix = undefined;
    var mats_inited: usize = 0;
    defer for (0..mats_inited) |i| mats_all[i].deinit(allocator);
    var lo_descs: [7]abi.Hix2FitqDesc = undefined;
    var hi_descs: [3]abi.Hix2FitqDesc = undefined;
    var odd_descs: [n_exp_local]abi.Hix2FitqDesc = undefined;
    for (v4_codes, 0..) |vc, i| {
        mats_all[i] = try buildSyntheticFitq2Matrix(allocator, device, arena, vc, n_rows, k_cols, 1, 1, 0x9700 + @as(u32, @intCast(i)) * 7);
        mats_inited += 1;
        if (i < 7) lo_descs[i] = mats_all[i].desc_host else hi_descs[i - 7] = mats_all[i].desc_host;
        if ((i & 1) == 1) odd_descs[i / 2] = mats_all[i].desc_host;
    }
    const lo_descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&lo_descs), 64);
    const hi_descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&hi_descs), 64);
    var both_descs: [n_exp_global]abi.Hix2FitqDesc = undefined;
    for (0..n_exp_global) |i| both_descs[i] = mats_all[i].desc_host;
    const all_descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&both_descs), 64);
    _ = lo_descs_dev;
    _ = hi_descs_dev;
    const odd_descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&odd_descs), 64);

    // 1) EP routed M=1 (global eids 0..9 -> rank 1 owns odd global eids -> local 0..4).
    {
        const pairs: u32 = 6;
        const x_f16 = try allocator.alloc(u16, k_cols);
        defer allocator.free(x_f16);
        v2FillRandF16(x_f16, 0x9801);
        const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 128);
        const x_i8_dev = try arena.alloc(k_cols, 128);
        const x_sc_dev = try arena.alloc(@as(usize, k_blk) * @sizeOf(f32), 64);
        const x_sum_dev = try arena.alloc(@as(usize, k_blk) * @sizeOf(i32), 64);
        const qa = abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_dev.va,
            .sign_in_va = 0,
            .out_i8_va = x_i8_dev.va,
            .out_sc_va = x_sc_dev.va,
            .out_sum_va = x_sum_dev.va,
            .n_rows = 1,
            .k_cols = k_cols,
            .rot_in = 1,
            .x_stride = k_cols,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        };
        try device.submitKernel(q, fk.quant_a8_blk128, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qa), null);
        const eids_host = [_]u32{ 0, 1, 4, 5, 7, 9 };
        const eids_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&eids_host), 64);
        const out_dev = try arena.alloc(@as(usize, pairs) * n_rows * @sizeOf(u16), 256);
        const sentinel_host = try allocator.alloc(u16, @as(usize, pairs) * n_rows);
        defer allocator.free(sentinel_host);
        @memset(sentinel_host, 0x3C00); // 1.0f16 sentinel to verify unowned pairs stay untouched
        try device.copyH2D(arena.buf, out_dev.offset, std.mem.sliceAsBytes(sentinel_host));
        const ep_mod: u32 = @as(u32, @intCast(n_exp_global)) | (@as(u32, 2) << 16) | (@as(u32, 1) << 24);
        const ra = abi.Hix2FitqGemvA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .x_sum_va = x_sum_dev.va,
            .desc_va = odd_descs_dev.va,
            .router_ids_va = eids_dev.va,
            .out_va = out_dev.va,
            .m_tokens = pairs,
            .out_stride = n_rows,
            .expert_mod = ep_mod,
            .x_src_div = pairs,
            .out_f32 = 0,
            .use_slc = 1,
        };
        try device.submitKernel(q, fk.v4_lo.gemv_a8_cta_sk4, .{ (n_rows + 63) / 64, pairs, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra), null);
        try device.submitKernel(q, fk.v4_hi.gemv_a8_cta_sk4, .{ (n_rows + 63) / 64, pairs, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra), null);
        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
        try device.waitSignal(q, sig, 5_000_000_000);
        const got16 = try allocator.alloc(u16, @as(usize, pairs) * n_rows);
        defer allocator.free(got16);
        try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
        for (eids_host, 0..) |ge, pi| {
            const row16 = got16[pi * n_rows ..][0..n_rows];
            if ((ge & 1) == 0) {
                for (row16) |hv| if (hv != 0x3C00) return error.VerificationFailed;
            } else {
                const got_f64 = try v2F16BitsToF64Slice(allocator, row16);
                defer allocator.free(got_f64);
                const ref_f64 = try refFitq2MatmulF64(allocator, x_f16, mats_all[ge].w_unrot_f32, 1, n_rows, k_cols);
                defer allocator.free(ref_f64);
                const st = v2ComputeCosF64(got_f64, ref_f64);
                if (st.nan_count != 0 or st.cos < 0.999 or st.rel_l2 > 0.05) return error.VerificationFailed;
            }
        }
        try out.print("[PASS] fitq2 v4_lo/v4_hi EP routed M=1 (ep_rank=1/2, mixed V4)\n", .{});
    }

    // 2) Grouped M=4 & M=5 & Sorted BM16/BM64 across mixed V4_LO & V4_HI codes.
    {
        const m_tokens: u32 = 5;
        const n_uniq: u32 = 2; // group0: eid=0 (fq1p75, cnt=5); group1: eid=8 (fq5p5, cnt=2)
        const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
        defer allocator.free(x_f16);
        v2FillRandF16(x_f16, 0x9802);
        const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 128);
        const x_i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 128);
        const x_sc_dev = try arena.alloc(@as(usize, m_tokens) * k_blk * @sizeOf(f32), 64);
        const x_sum_dev = try arena.alloc(@as(usize, m_tokens) * k_blk * @sizeOf(i32), 64);
        const qa = abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_dev.va,
            .sign_in_va = 0,
            .out_i8_va = x_i8_dev.va,
            .out_sc_va = x_sc_dev.va,
            .out_sum_va = x_sum_dev.va,
            .n_rows = m_tokens,
            .k_cols = k_cols,
            .rot_in = 1,
            .x_stride = k_cols,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        };
        try device.submitKernel(q, fk.quant_a8_blk128, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qa), null);

        var groups: [n_uniq]abi.Hix2MoeUniqueGroup = undefined;
        groups[0] = .{ .eid = 0, .count = 5, .xrow = @splat(0), .out_pid = @splat(0) };
        for (0..5) |mi| {
            groups[0].xrow[mi] = @intCast(mi);
            groups[0].out_pid[mi] = @intCast(mi);
        }
        groups[1] = .{ .eid = 8, .count = 2, .xrow = @splat(0), .out_pid = @splat(0) };
        groups[1].xrow[0] = 1;
        groups[1].xrow[1] = 4;
        groups[1].out_pid[0] = 5;
        groups[1].out_pid[1] = 6;
        const grp_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&groups), 256);
        const nu_host = [_]u32{n_uniq};
        const nu_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&nu_host), 64);
        const out_rows: usize = 7;
        const out_dev = try arena.alloc(out_rows * n_rows * @sizeOf(u16), 256);

        const g_args = abi.Hix2FitqGemvA8GroupedArgs{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .x_sum_va = x_sum_dev.va,
            .desc_va = all_descs_dev.va,
            .groups_va = grp_dev.va,
            .num_uniq_va = nu_dev.va,
            .out_va = out_dev.va,
            .out_stride = n_rows,
            .out_f32 = 0,
            .use_slc = 1,
            .x_is_pid = 0,
        };
        for ([_]struct { kern: hal.KernelDesc, kern_hi: hal.KernelDesc, nt: u32 }{
            .{ .kern = fk.v4_lo.gemv_a8_grouped, .kern_hi = fk.v4_hi.gemv_a8_grouped, .nt = 64 },
            .{ .kern = fk.v4_lo.gemv_a8_cta_sk4_grouped, .kern_hi = fk.v4_hi.gemv_a8_cta_sk4_grouped, .nt = 256 },
            .{ .kern = fk.v4_lo.gemv_a8_grouped_m4, .kern_hi = fk.v4_hi.gemv_a8_grouped_m4, .nt = 64 },
            .{ .kern = fk.v4_lo.gemv_a8_cta_sk4_grouped_m4, .kern_hi = fk.v4_hi.gemv_a8_cta_sk4_grouped_m4, .nt = 256 },
        }) |gk| {
            try device.submitKernel(q, gk.kern, .{ (n_rows + 63) / 64, n_uniq, 1 }, .{ gk.nt, 1, 1 }, 0, std.mem.asBytes(&g_args), null);
            try device.submitKernel(q, gk.kern_hi, .{ (n_rows + 63) / 64, n_uniq, 1 }, .{ gk.nt, 1, 1 }, 0, std.mem.asBytes(&g_args), null);
            try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
            try device.waitSignal(q, sig, 5_000_000_000);
            const got16 = try allocator.alloc(u16, out_rows * n_rows);
            defer allocator.free(got16);
            try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
            const got_f64 = try v2F16BitsToF64Slice(allocator, got16);
            defer allocator.free(got_f64);
            const ref0 = try refFitq2MatmulF64(allocator, x_f16, mats_all[0].w_unrot_f32, 5, n_rows, k_cols);
            defer allocator.free(ref0);
            const x_sub = try allocator.alloc(u16, 2 * k_cols);
            defer allocator.free(x_sub);
            @memcpy(x_sub[0..k_cols], x_f16[1 * k_cols ..][0..k_cols]);
            @memcpy(x_sub[k_cols .. 2 * k_cols], x_f16[4 * k_cols ..][0..k_cols]);
            const ref1 = try refFitq2MatmulF64(allocator, x_sub, mats_all[8].w_unrot_f32, 2, n_rows, k_cols);
            defer allocator.free(ref1);
            const ref_all = try allocator.alloc(f64, out_rows * n_rows);
            defer allocator.free(ref_all);
            @memcpy(ref_all[0 .. 5 * n_rows], ref0);
            @memcpy(ref_all[5 * n_rows .. 7 * n_rows], ref1);
            const st = v2ComputeCosF64(got_f64, ref_all);
            if (st.nan_count != 0 or st.cos < 0.999 or st.rel_l2 > 0.05) return error.VerificationFailed;
        }
        try out.print("[PASS] fitq2 v4_any grouped M=5 & cta_sk4_grouped (mixed fq1p75+fq5p5)\n", .{});

        if (wave32) |kernel| {
            // Reach the second grid-stride iteration, all V4 low codes, and a
            // high-code descriptor whose output must remain untouched.
            const num_groups = 12;
            const rows = 4 * num_groups;
            var mixed: [num_groups]abi.Hix2MoeUniqueGroup = undefined;
            for (&mixed, 0..) |*g, gi| {
                g.* = .{ .eid = @intCast(gi % n_exp_global), .count = @intCast(1 + gi % 4), .xrow = @splat(0), .out_pid = @splat(0) };
                for (0..g.count) |j| {
                    g.xrow[j] = @intCast((j + gi) % 4);
                    g.out_pid[j] = @intCast(gi * 4 + j);
                }
            }
            const num = [_]u32{num_groups};
            const init = try allocator.alloc(u16, rows * n_rows);
            defer allocator.free(init);
            @memset(init, 0x7e00);
            const ref_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(init), 256);
            const got_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(init), 256);
            var args = g_args;
            args.groups_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(&mixed), 256)).va;
            args.num_uniq_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(&num), 64)).va;
            args.out_va = ref_dev.va;
            try device.submitKernel(q, fk.v4_lo.gemv_a8_grouped_m4, .{ n_rows / 64, num_groups, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), null);
            args.out_va = got_dev.va;
            try device.submitKernel(q, kernel, .{ n_rows / 32, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null);
            try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
            try device.waitSignal(q, sig, 5_000_000_000);
            const actual = try allocator.alloc(u16, init.len);
            defer allocator.free(actual);
            try arena.copyOut(device, std.mem.sliceAsBytes(init), ref_dev);
            try arena.copyOut(device, std.mem.sliceAsBytes(actual), got_dev);
            if (!std.mem.eql(u16, init, actual)) return error.VerificationFailed;
            for (mixed) |g| {
                if (g.eid >= 7) continue;
                const oracle = try refFitq2MatmulF64(allocator, x_f16, mats_all[g.eid].w_unrot_f32, m_tokens, n_rows, k_cols);
                defer allocator.free(oracle);
                for (0..g.count) |j| {
                    const base = @as(usize, g.out_pid[j]) * n_rows;
                    const src = @as(usize, g.xrow[j]) * n_rows;
                    var row: [n_rows]f64 = undefined;
                    for (&row, actual[base..][0..n_rows]) |*v, bits| v.* = @floatCast(fitq.f16ToF32(bits));
                    const st = v2ComputeCosF64(&row, oracle[src..][0..n_rows]);
                    if (st.nan_count != 0 or st.cos < 0.999 or st.rel_l2 > 0.05) return error.VerificationFailed;
                }
            }
            try out.print("[PASS] FITQ2 V4 low grouped Wave32 mixed codes match M4 bitwise and FP64 oracle tolerances\n", .{});
        }

        // Also exercise grouped_m4 and cta_sk4_grouped_m4 with max count = 3.
        groups[0].count = 3;
        const grp_m4_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&groups), 256);
        var gm4_args = g_args;
        gm4_args.groups_va = grp_m4_dev.va;
        for ([_]struct { kern: hal.KernelDesc, kern_hi: hal.KernelDesc, nt: u32 }{
            .{ .kern = fk.v4_lo.gemv_a8_grouped_m4, .kern_hi = fk.v4_hi.gemv_a8_grouped_m4, .nt = 64 },
            .{ .kern = fk.v4_lo.gemv_a8_cta_sk4_grouped_m4, .kern_hi = fk.v4_hi.gemv_a8_cta_sk4_grouped_m4, .nt = 256 },
        }) |gk| {
            try device.submitKernel(q, gk.kern, .{ (n_rows + 63) / 64, n_uniq, 1 }, .{ gk.nt, 1, 1 }, 0, std.mem.asBytes(&gm4_args), null);
            try device.submitKernel(q, gk.kern_hi, .{ (n_rows + 63) / 64, n_uniq, 1 }, .{ gk.nt, 1, 1 }, 0, std.mem.asBytes(&gm4_args), null);
            try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
            try device.waitSignal(q, sig, 5_000_000_000);
            const got_all16 = try allocator.alloc(u16, out_rows * n_rows);
            defer allocator.free(got_all16);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_all16), out_dev);
            const got_f64 = try allocator.alloc(f64, 5 * n_rows);
            defer allocator.free(got_f64);
            for (0..3 * n_rows) |idx| got_f64[idx] = @floatCast(fitq.f16ToF32(got_all16[idx]));
            for (0..2 * n_rows) |idx| got_f64[3 * n_rows + idx] = @floatCast(fitq.f16ToF32(got_all16[5 * n_rows + idx]));
            const ref0 = try refFitq2MatmulF64(allocator, x_f16[0 .. 3 * k_cols], mats_all[0].w_unrot_f32, 3, n_rows, k_cols);
            defer allocator.free(ref0);
            const x_sub = try allocator.alloc(u16, 2 * k_cols);
            defer allocator.free(x_sub);
            @memcpy(x_sub[0..k_cols], x_f16[1 * k_cols ..][0..k_cols]);
            @memcpy(x_sub[k_cols .. 2 * k_cols], x_f16[4 * k_cols ..][0..k_cols]);
            const ref1 = try refFitq2MatmulF64(allocator, x_sub, mats_all[8].w_unrot_f32, 2, n_rows, k_cols);
            defer allocator.free(ref1);
            const ref_all = try allocator.alloc(f64, 5 * n_rows);
            defer allocator.free(ref_all);
            @memcpy(ref_all[0 .. 3 * n_rows], ref0);
            @memcpy(ref_all[3 * n_rows .. 5 * n_rows], ref1);
            const st = v2ComputeCosF64(got_f64, ref_all);
            if (st.nan_count != 0 or st.cos < 0.999 or st.rel_l2 > 0.05) return error.VerificationFailed;
        }
        try out.print("[PASS] fitq2 v4_any grouped_m4 & cta_sk4_grouped_m4\n", .{});

        // Exercise M=8 (2-pass MChunk=6 loop for counts > 6) on both grouped and cta_sk4_grouped.
        var grp8: [2]abi.Hix2MoeUniqueGroup = undefined;
        grp8[0] = .{ .eid = 0, .count = 8, .xrow = @splat(0), .out_pid = @splat(0) };
        grp8[1] = .{ .eid = 8, .count = 8, .xrow = @splat(0), .out_pid = @splat(0) };
        for (0..8) |mi| {
            const x_idx: u8 = @intCast(mi % m_tokens);
            grp8[0].xrow[mi] = x_idx;
            grp8[0].out_pid[mi] = @intCast(mi);
            grp8[1].xrow[mi] = x_idx;
            grp8[1].out_pid[mi] = @intCast(8 + mi);
        }
        const grp8_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&grp8), 256);
        const out8_rows: usize = 16;
        const out8_dev = try arena.alloc(out8_rows * n_rows * @sizeOf(u16), 256);
        var g8_args = g_args;
        g8_args.groups_va = grp8_dev.va;
        g8_args.out_va = out8_dev.va;
        const ref8_0 = try refFitq2MatmulF64(allocator, x_f16, mats_all[0].w_unrot_f32, 5, n_rows, k_cols);
        defer allocator.free(ref8_0);
        const ref8_1 = try refFitq2MatmulF64(allocator, x_f16, mats_all[8].w_unrot_f32, 5, n_rows, k_cols);
        defer allocator.free(ref8_1);
        const ref8_all = try allocator.alloc(f64, out8_rows * n_rows);
        defer allocator.free(ref8_all);
        for (0..8) |mi| {
            const src_i = mi % m_tokens;
            @memcpy(ref8_all[mi * n_rows ..][0..n_rows], ref8_0[src_i * n_rows ..][0..n_rows]);
            @memcpy(ref8_all[(8 + mi) * n_rows ..][0..n_rows], ref8_1[src_i * n_rows ..][0..n_rows]);
        }
        for ([_]struct { kern: hal.KernelDesc, kern_hi: hal.KernelDesc, nt: u32 }{
            .{ .kern = fk.v4_lo.gemv_a8_grouped, .kern_hi = fk.v4_hi.gemv_a8_grouped, .nt = 64 },
            .{ .kern = fk.v4_lo.gemv_a8_cta_sk4_grouped, .kern_hi = fk.v4_hi.gemv_a8_cta_sk4_grouped, .nt = 256 },
            .{ .kern = fk.v4_lo.gemv_a8_grouped_m4, .kern_hi = fk.v4_hi.gemv_a8_grouped_m4, .nt = 64 },
            .{ .kern = fk.v4_lo.gemv_a8_cta_sk4_grouped_m4, .kern_hi = fk.v4_hi.gemv_a8_cta_sk4_grouped_m4, .nt = 256 },
        }) |gk| {
            try device.submitKernel(q, gk.kern, .{ (n_rows + 63) / 64, 2, 1 }, .{ gk.nt, 1, 1 }, 0, std.mem.asBytes(&g8_args), null);
            try device.submitKernel(q, gk.kern_hi, .{ (n_rows + 63) / 64, 2, 1 }, .{ gk.nt, 1, 1 }, 0, std.mem.asBytes(&g8_args), null);
            try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
            try device.waitSignal(q, sig, 5_000_000_000);
            const got16 = try allocator.alloc(u16, out8_rows * n_rows);
            defer allocator.free(got16);
            try arena.copyOut(device, std.mem.sliceAsBytes(got16), out8_dev);
            const got_f64 = try v2F16BitsToF64Slice(allocator, got16);
            defer allocator.free(got_f64);
            const st = v2ComputeCosF64(got_f64, ref8_all);
            if (st.nan_count != 0 or st.cos < 0.999 or st.rel_l2 > 0.05) return error.VerificationFailed;
        }
        try out.print("[PASS] fitq2 v4_lo/v4_hi grouped M=8 & cta_sk4_grouped M=8 (2-pass MChunk=6)\n", .{});
    }

    // 3) Sorted MoE bm16 & bm64 across ALL 10 mixed V=4 codes in ONE dispatch!
    {
        const pairs: u32 = @intCast(n_exp_global * 2); // 20 pairs: 2 per expert
        const x_f16 = try allocator.alloc(u16, @as(usize, pairs) * k_cols);
        defer allocator.free(x_f16);
        v2FillRandF16(x_f16, 0x9803);
        const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 128);
        const x_i8_dev = try arena.alloc(@as(usize, pairs) * k_cols, 128);
        const x_sc_dev = try arena.alloc(@as(usize, pairs) * k_blk * @sizeOf(f32), 64);
        const x_sum_dev = try arena.alloc(@as(usize, pairs) * k_blk * @sizeOf(i32), 64);
        const qa = abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_dev.va,
            .sign_in_va = 0,
            .out_i8_va = x_i8_dev.va,
            .out_sc_va = x_sc_dev.va,
            .out_sum_va = x_sum_dev.va,
            .n_rows = pairs,
            .k_cols = k_cols,
            .rot_in = 1,
            .x_stride = k_cols,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        };
        try device.submitKernel(q, fk.quant_a8_blk128, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qa), null);

        var srt: [pairs]u32 = undefined;
        var ctas: [n_exp_global]abi.Hix2MoeCtaInfo = undefined;
        for (0..n_exp_global) |e| {
            srt[e * 2 + 0] = @intCast(e * 2 + 0);
            srt[e * 2 + 1] = @intCast(e * 2 + 1);
            ctas[e] = .{ .eid = @intCast(e), .start = @intCast(e * 2), .count = 2 };
        }
        const n_ctas_arr = [_]u32{n_exp_global};
        const srt_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&srt), 64);
        const cta_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&ctas), 64);
        const ncta_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&n_ctas_arr), 64);
        const out_dev = try arena.alloc(@as(usize, pairs) * n_rows * @sizeOf(u16), 256);

        const ma = abi.Hix2FitqGemmA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .x_sum_va = x_sum_dev.va,
            .sorted_ids_va = srt_dev.va,
            .cta_info_va = cta_dev.va,
            .num_ctas_va = ncta_dev.va,
            .descs_va = all_descs_dev.va,
            .out_va = out_dev.va,
            .pairs = pairs,
            .x_src_div = 1,
            .out_stride = n_rows,
            .expert_mod = @intCast(n_exp_global),
            .out_f32 = 0,
            .split_k = 0,
        };
        const ref_all = try allocator.alloc(f64, @as(usize, pairs) * n_rows);
        defer allocator.free(ref_all);
        for (0..n_exp_global) |e| {
            const r2 = try refFitq2MatmulF64(allocator, x_f16[e * 2 * k_cols ..][0 .. 2 * k_cols], mats_all[e].w_unrot_f32, 2, n_rows, k_cols);
            defer allocator.free(r2);
            @memcpy(ref_all[e * 2 * n_rows ..][0 .. 2 * n_rows], r2);
        }
        for ([_]u8{ 0, 1, 2 }) |kind_id| {
            const is_bm16 = (kind_id == 0);
            const is_bn128 = (kind_id == 2);
            const kern_lo = if (is_bm16) fk.v4_lo.gemm_a8_bm16 else if (is_bn128) fk.v4_lo.gemm_a8_bm64_bn128 else fk.v4_lo.gemm_a8_bm64;
            const kern_hi = if (is_bm16) fk.v4_hi.gemm_a8_bm16 else if (is_bn128) fk.v4_hi.gemm_a8_bm64_bn128 else fk.v4_hi.gemm_a8_bm64;
            const gy: u32 = if (is_bm16 or is_bn128) (n_rows + 127) / 128 else (n_rows + 63) / 64;
            const nt: u32 = if (is_bm16) 128 else 256;
            try device.submitKernel(q, kern_lo, .{ n_exp_global, gy, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&ma), null);
            try device.submitKernel(q, kern_hi, .{ n_exp_global, gy, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&ma), null);
            try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
            try device.waitSignal(q, sig, 5_000_000_000);
            const got16 = try allocator.alloc(u16, @as(usize, pairs) * n_rows);
            defer allocator.free(got16);
            try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
            if (is_bm16) {
                if (fk.bm16_wave32) |kernel| {
                    const alt = try arena.alloc(got16.len * @sizeOf(u16), 256);
                    const result = try allocator.alloc(u16, got16.len);
                    defer allocator.free(result);
                    @memset(result, 0x7e00);
                    try arena.copyIn(device, alt, std.mem.sliceAsBytes(result));
                    var args = ma;
                    args.out_va = alt.va;
                    try device.submitKernel(q, kernel, .{ n_exp_global, gy, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&args), null);
                    try device.submitKernel(q, kern_hi, .{ n_exp_global, gy, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&args), sig);
                    try device.waitSignal(q, sig, 5_000_000_000);
                    try arena.copyOut(device, std.mem.sliceAsBytes(result), alt);
                    if (!std.mem.eql(u16, got16, result)) return error.VerificationFailed;
                    try out.print("[PASS] FITQ2 sorted BM16 Wave32 exact across mixed V4 codes\n", .{});
                }
            }
            const got_f64 = try v2F16BitsToF64Slice(allocator, got16);
            defer allocator.free(got_f64);
            const st = v2ComputeCosF64(got_f64, ref_all);
            if (st.nan_count != 0 or st.cos < 0.999 or st.rel_l2 > 0.05) return error.VerificationFailed;
        }
        try out.print("[PASS] fitq2 v4_lo/v4_hi sorted MoE bm16, bm64 & bm64_bn128 across all 10 V4 codes\n", .{});
    }

    try testFitq2SplitkReduceUnrotCase(allocator, device, q, sig, fk, arena, out);
    try testFitq2SwigluDualUnrotCase(allocator, device, q, sig, fk, arena, out);
    try testFitq2Bm64Bn128FusedUnrotCase(allocator, device, q, sig, fk, arena, out);
    try testFitq2TwoPassParityCase(allocator, device, q, sig, fk, arena, out);
    try testFitq2MetalNaxTwoPassParityCase(allocator, device, q, sig, fk, arena, out);
}

fn testFitq2SplitkReduceUnrotCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const m_tokens: u32 = 3;
    const r_total: u32 = 256;
    const out_stride: u32 = 260;
    const split_k: u32 = 3;
    const rot_out: u32 = 128;

    const part_tmp = try allocator.alloc(u16, @as(usize, split_k) * m_tokens * r_total);
    defer allocator.free(part_tmp);
    v2FillRandF16(part_tmp, 0xCAFE_1101);
    const part_f32 = try allocator.alloc(f32, part_tmp.len);
    defer allocator.free(part_f32);
    for (part_tmp, 0..) |b, idx| part_f32[idx] = fitq.f16ToF32(b);

    const esc_tmp = try allocator.alloc(u16, r_total);
    defer allocator.free(esc_tmp);
    v2FillRandF16(esc_tmp, 0xCAFE_1102);
    const esc_f32 = try allocator.alloc(f32, r_total);
    defer allocator.free(esc_f32);
    for (esc_tmp, 0..) |b, idx| esc_f32[idx] = 0.5 + @abs(fitq.f16ToF32(b));

    const osig = try allocator.alloc(u32, r_total / 32);
    defer allocator.free(osig);
    v2FillRandWords(osig, 0xCAFE_1103);

    const part_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(part_f32), 256);
    const esc_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(esc_f32), 64);
    const osig_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(osig), 64);

    const ref_out = try allocator.alloc(f64, @as(usize, m_tokens) * r_total);
    defer allocator.free(ref_out);
    for (0..m_tokens) |m| {
        const row_ref = ref_out[m * r_total ..][0..r_total];
        for (0..r_total) |c| {
            var sum_p: f64 = 0.0;
            for (0..split_k) |z| {
                sum_p += @floatCast(part_f32[(z * m_tokens + m) * r_total + c]);
            }
            row_ref[c] = sum_p * @as(f64, esc_f32[c]);
        }
        try fitq.hadamardBlocksInplaceF64(row_ref, rot_out);
        for (0..r_total) |c| {
            const bit = (osig[c >> 5] >> @intCast(c & 31)) & 1;
            if (bit != 0) row_ref[c] = -row_ref[c];
        }
    }

    for ([_]bool{ false, true }) |out_f32| {
        const elem_bytes: usize = if (out_f32) @sizeOf(f32) else @sizeOf(u16);
        const out_dev = try arena.alloc(@as(usize, m_tokens) * out_stride * elem_bytes, 256);
        const ur_args = abi.Hix2FitqSplitKReduceUnrotArgs{
            .partial_va = part_dev.va,
            .eff_scale_va = esc_dev.va,
            .out_signs_va = osig_dev.va,
            .out_va = out_dev.va,
            .m_tokens = m_tokens,
            .r_total = r_total,
            .out_stride = out_stride,
            .split_k = split_k,
            .rot_out = rot_out,
            .out_f32 = @intFromBool(out_f32),
        };
        try device.submitKernel(q, fk.splitk_reduce_unrot, .{ (r_total + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ur_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const got_compact = try allocator.alloc(f64, @as(usize, m_tokens) * r_total);
        defer allocator.free(got_compact);
        if (out_f32) {
            const got32 = try allocator.alloc(f32, @as(usize, m_tokens) * out_stride);
            defer allocator.free(got32);
            try arena.copyOut(device, std.mem.sliceAsBytes(got32), out_dev);
            for (0..m_tokens) |m| {
                for (0..r_total) |c| got_compact[m * r_total + c] = @floatCast(got32[m * out_stride + c]);
            }
        } else {
            const got16 = try allocator.alloc(u16, @as(usize, m_tokens) * out_stride);
            defer allocator.free(got16);
            try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
            for (0..m_tokens) |m| {
                for (0..r_total) |c| got_compact[m * r_total + c] = @floatCast(fitq.f16ToF32(got16[m * out_stride + c]));
            }
        }
        const st = v2ComputeCosF64(got_compact, ref_out);
        if (st.nan_count != 0 or st.cos < 0.99995 or st.rel_l2 > (if (out_f32) @as(f64, 1e-4) else 5e-3)) {
            try out.print("[FAIL] fitq2 splitk_reduce_unrot out_f32={any}: cos={d:.6} rel={e:.3} nan={d}\n", .{ out_f32, st.cos, st.rel_l2, st.nan_count });
            return error.VerificationFailed;
        }
    }
    try out.print("[PASS] fitq2 splitk_reduce_unrot (F16 & F32)\n", .{});
}

fn testFitq2SwigluDualUnrotCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const n_pairs: u32 = 2;
    const inter: u32 = 1024;
    const k_blk: u32 = inter / 128;
    const gu_f16 = try allocator.alloc(u16, @as(usize, n_pairs) * 2 * inter);
    defer allocator.free(gu_f16);
    v2FillRandF16(gu_f16, 0xCAFE_2201);
    const gu_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(gu_f16), 128);

    const g_osig = try allocator.alloc(u32, inter / 32);
    defer allocator.free(g_osig);
    v2FillRandWords(g_osig, 0xCAFE_2202);
    const u_osig = try allocator.alloc(u32, inter / 32);
    defer allocator.free(u_osig);
    v2FillRandWords(u_osig, 0xCAFE_2203);
    const w2_isig = try allocator.alloc(u32, inter / 32);
    defer allocator.free(w2_isig);
    v2FillRandWords(w2_isig, 0xCAFE_2204);

    const g_osig_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(g_osig), 64);
    const u_osig_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(u_osig), 64);
    const w2_isig_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(w2_isig), 64);

    var g_desc = std.mem.zeroes(abi.Hix2FitqDesc);
    g_desc.r_total = inter;
    g_desc.k_cols = 256;
    g_desc.rot_in = 1;
    g_desc.rot_out = 128;
    g_desc.out_signs_va = g_osig_dev.va;

    var u_desc = std.mem.zeroes(abi.Hix2FitqDesc);
    u_desc.r_total = inter;
    u_desc.k_cols = 256;
    u_desc.rot_in = 1;
    u_desc.rot_out = 128;
    u_desc.out_signs_va = u_osig_dev.va;

    const g_desc_dev = try arena.allocUpload(device, std.mem.asBytes(&g_desc), 64);
    const u_desc_dev = try arena.allocUpload(device, std.mem.asBytes(&u_desc), 64);
    const out_i8_dev = try arena.alloc(@as(usize, n_pairs) * inter, 128);
    const out_sc_dev = try arena.alloc(@as(usize, n_pairs) * k_blk * @sizeOf(f32), 64);
    const out_sum_dev = try arena.alloc(@as(usize, n_pairs) * k_blk * @sizeOf(i32), 64);

    for ([_]u32{ 128, 256, 512, 1024 }) |w2_rot_in| {
        var w2_desc = std.mem.zeroes(abi.Hix2FitqDesc);
        w2_desc.r_total = 256;
        w2_desc.k_cols = inter;
        w2_desc.rot_in = w2_rot_in;
        w2_desc.rot_out = 1;
        w2_desc.sign_in_va = w2_isig_dev.va;
        const w2_desc_dev = try arena.allocUpload(device, std.mem.asBytes(&w2_desc), 64);

        const dual_args = abi.Hix2FitqSwigluDualQuantA8Args{
            .gate_up_va = gu_dev.va,
            .gate_desc_va = g_desc_dev.va,
            .up_desc_va = u_desc_dev.va,
            .w2_desc_va = w2_desc_dev.va,
            .out_i8_va = out_i8_dev.va,
            .out_sc_va = out_sc_dev.va,
            .out_sum_va = out_sum_dev.va,
            .n_pairs = n_pairs,
            .k_cols = inter,
            .gate_up_stride = 2 * inter,
            ._pad = 0,
        };
        const lds_bytes: u32 = if (w2_rot_in > 1024) 16384 else 0;
        try device.submitKernel(q, fk.swiglu_quant_a8_blk128_dual, .{ n_pairs, 1, 1 }, .{ 256, 1, 1 }, lds_bytes, std.mem.asBytes(&dual_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const gpu_i8 = try allocator.alloc(i8, @as(usize, n_pairs) * inter);
        defer allocator.free(gpu_i8);
        const gpu_sc = try allocator.alloc(f32, @as(usize, n_pairs) * k_blk);
        defer allocator.free(gpu_sc);
        const gpu_sum = try allocator.alloc(i32, @as(usize, n_pairs) * k_blk);
        defer allocator.free(gpu_sum);
        try arena.copyOut(device, std.mem.sliceAsBytes(gpu_i8), out_i8_dev);
        try arena.copyOut(device, std.mem.sliceAsBytes(gpu_sc), out_sc_dev);
        try arena.copyOut(device, std.mem.sliceAsBytes(gpu_sum), out_sum_dev);

        const g_vec = try allocator.alloc(f64, inter);
        defer allocator.free(g_vec);
        const u_vec = try allocator.alloc(f64, inter);
        defer allocator.free(u_vec);
        const sw_vec = try allocator.alloc(f64, inter);
        defer allocator.free(sw_vec);
        const gpu_deq = try allocator.alloc(f64, inter);
        defer allocator.free(gpu_deq);

        for (0..n_pairs) |p| {
            const gp = gu_f16[p * 2 * inter ..][0..inter];
            const up = gu_f16[p * 2 * inter + inter ..][0..inter];
            for (0..inter) |c| {
                g_vec[c] = @floatCast(fitq.f16ToF32(gp[c]));
                u_vec[c] = @floatCast(fitq.f16ToF32(up[c]));
            }
            try fitq.hadamardBlocksInplaceF64(g_vec, 128);
            try fitq.hadamardBlocksInplaceF64(u_vec, 128);
            for (0..inter) |c| {
                if (((g_osig[c >> 5] >> @intCast(c & 31)) & 1) != 0) g_vec[c] = -g_vec[c];
                if (((u_osig[c >> 5] >> @intCast(c & 31)) & 1) != 0) u_vec[c] = -u_vec[c];
                const gv = g_vec[c];
                var v = (gv / (1.0 + @exp(-gv))) * u_vec[c];
                if (((w2_isig[c >> 5] >> @intCast(c & 31)) & 1) != 0) v = -v;
                sw_vec[c] = v;
            }
            try fitq.hadamardBlocksInplaceF64(sw_vec, w2_rot_in);
            for (0..k_blk) |kb| {
                var sum_chk: i32 = 0;
                for (0..128) |j| {
                    const qv = gpu_i8[p * inter + kb * 128 + j];
                    sum_chk += @as(i32, qv);
                    gpu_deq[kb * 128 + j] = @as(f64, @floatFromInt(qv)) * @as(f64, gpu_sc[p * k_blk + kb]);
                }
                if (gpu_sum[p * k_blk + kb] != sum_chk) {
                    try out.print("[FAIL] fitq2 swiglu_dual rot_in={d} sum mismatch p={d} kb={d}\n", .{ w2_rot_in, p, kb });
                    return error.VerificationFailed;
                }
            }
            const st = v2ComputeCosF64(gpu_deq, sw_vec);
            if (st.nan_count != 0 or st.cos < 0.9999) {
                try out.print("[FAIL] fitq2 swiglu_dual rot_in={d} p={d}: cos={d:.6} nan={d}\n", .{ w2_rot_in, p, st.cos, st.nan_count });
                return error.VerificationFailed;
            }
        }
    }
    try out.print("[PASS] fitq2 swiglu_quant_a8_blk128_dual (rot_in=128/256/512/1024)\n", .{});
}

fn testFitq2Bm64Bn128FusedUnrotCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const m_tokens: u32 = 45;
    const n_rows: u32 = 256;
    const k_cols: u32 = 256;
    const k_blk: u32 = (k_cols + 127) / 128;

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    v2FillRandF16(x_f16, 0xCAFE_3301);
    const x_f16_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 128);
    const x_i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 128);
    const x_sc_dev = try arena.alloc(@as(usize, m_tokens) * k_blk * @sizeOf(f32), 64);
    const x_sum_dev = try arena.alloc(@as(usize, m_tokens) * k_blk * @sizeOf(i32), 64);

    for ([_]fitq2.Code{ .fq4, .fq6 }) |code| {
        const mat = try buildSyntheticFitq2Matrix(allocator, device, arena, code, n_rows, k_cols, 128, 128, 0xCAFE_3310 + @as(u32, @backingInt(code)));
        defer mat.deinit(allocator);

        const qa = abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_f16_dev.va,
            .sign_in_va = mat.desc_host.sign_in_va,
            .out_i8_va = x_i8_dev.va,
            .out_sc_va = x_sc_dev.va,
            .out_sum_va = x_sum_dev.va,
            .n_rows = m_tokens,
            .k_cols = k_cols,
            .rot_in = 128,
            .x_stride = k_cols,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        };
        try device.submitKernel(q, fk.quant_a8_blk128, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qa), null);

        const ref = try refFitq2MatmulF64(allocator, x_f16, mat.w_unrot_f32, m_tokens, n_rows, k_cols);
        defer allocator.free(ref);
        const ck = fk.forCode(mat.desc_host.code);

        for ([_]bool{ false, true }) |out_f32| {
            const elem_bytes: usize = if (out_f32) @sizeOf(f32) else @sizeOf(u16);
            const out_dev = try arena.alloc(@as(usize, m_tokens) * n_rows * elem_bytes, 256);
            const ma = abi.Hix2FitqGemmA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .x_sum_va = x_sum_dev.va,
                .sorted_ids_va = 0,
                .cta_info_va = 0,
                .num_ctas_va = 0,
                .descs_va = mat.desc_dev.va,
                .out_va = out_dev.va,
                .pairs = m_tokens,
                .x_src_div = 1,
                .out_stride = n_rows,
                .expert_mod = 1,
                .out_f32 = @intFromBool(out_f32),
                .split_k = abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT,
            };
            try device.submitKernel(q, ck.gemm_a8_bm64_bn128, .{ (m_tokens + 63) / 64, (n_rows + 127) / 128, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ma), sig);
            try device.waitSignal(q, sig, 5_000_000_000);

            const got_f64 = if (out_f32) blk32: {
                const got32 = try allocator.alloc(f32, @as(usize, m_tokens) * n_rows);
                defer allocator.free(got32);
                try arena.copyOut(device, std.mem.sliceAsBytes(got32), out_dev);
                break :blk32 try v2F32ToF64Slice(allocator, got32);
            } else blk16: {
                const got16 = try allocator.alloc(u16, @as(usize, m_tokens) * n_rows);
                defer allocator.free(got16);
                try arena.copyOut(device, std.mem.sliceAsBytes(got16), out_dev);
                break :blk16 try v2F16BitsToF64Slice(allocator, got16);
            };
            defer allocator.free(got_f64);
            const st = v2ComputeCosF64(got_f64, ref);
            if (st.nan_count != 0 or st.cos < 0.9995 or st.rel_l2 > 0.04) {
                try out.print("[FAIL] fitq2 bm64_bn128 fused unrot code={s} out_f32={any}: cos={d:.6} rel={e:.3} nan={d}\n", .{ @tagName(code), out_f32, st.cos, st.rel_l2, st.nan_count });
                return error.VerificationFailed;
            }
        }
    }
    try out.print("[PASS] fitq2 bm64_bn128 fused rot_out=128 epilogue (fq4 & fq6, M=45, F16 & F32)\n", .{});
}

fn testFitq2TwoPassParityCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    if (!fk.has_twopass) return;
    const saved = arena.mark();
    defer arena.reset(saved);

    const m_tokens: u32 = 73;
    const n_rows: u32 = 256;
    const k_cols: u32 = 512;
    const k_blk: u32 = k_cols / 128;

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    v2FillRandF16(x_f16, 0xF270_1234);
    const x_f16_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);
    const x_i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 256);
    const x_sc_dev = try arena.alloc(@as(usize, m_tokens) * k_blk * @sizeOf(f32), 256);
    const x_sum_dev = try arena.alloc(@as(usize, m_tokens) * k_blk * @sizeOf(i32), 256);
    const w_i8_dev = try arena.alloc(@as(usize, n_rows) * k_cols, 256);
    const out_dev = try arena.alloc(@as(usize, m_tokens) * n_rows * @sizeOf(f32), 256);
    const part_dev = try arena.alloc(@as(usize, 2) * m_tokens * n_rows * @sizeOf(f32), 256);

    for (ALL_V2_CODES, 0..) |code, ci| {
        const mat = try buildSyntheticFitq2Matrix(allocator, device, arena, code, n_rows, k_cols, 128, 128, 0xF271_0000 + @as(u32, @intCast(ci)));
        defer mat.deinit(allocator);
        const shift_c = fitq2_twopass.shiftCForCode(mat.desc_host.code) orelse return error.VerificationFailed;
        const unit: f32 = @bitCast(mat.desc_host.pad[0]);
        const dec_kern = fk.forCodeDecodeToI8(mat.desc_host.code) orelse return error.VerificationFailed;

        const qa = abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_f16_dev.va,
            .sign_in_va = mat.desc_host.sign_in_va,
            .out_i8_va = x_i8_dev.va,
            .out_sc_va = x_sc_dev.va,
            .out_sum_va = x_sum_dev.va,
            .n_rows = m_tokens,
            .k_cols = k_cols,
            .rot_in = 128,
            .x_stride = k_cols,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        };
        try device.submitKernel(q, fk.quant_a8_blk128, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qa), null);

        const ref = try refFitq2MatmulF64(allocator, x_f16, mat.w_unrot_f32, m_tokens, n_rows, k_cols);
        defer allocator.free(ref);

        // Exercise both fixed-code decode_to_i8 and v4_lo/v4_hi decode_to_i8 (when applicable).
        const da = abi.Hix2Fitq2DecodeToI8Args{
            .desc_va = mat.desc_dev.va,
            .out_i8_va = w_i8_dev.va,
            .r0 = 0,
            .ns = n_rows,
            .n_kt = k_cols / 16,
            ._pad = 0,
        };
        try device.submitKernel(q, dec_kern, .{ fitq2_twopass.decodeGridX(n_rows, k_cols / 16), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&da), null);

        // Case A: non-splitk + fused unrot128 (F32).
        const ma = abi.Hix2Fitq2I8GemmA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .x_sum_va = x_sum_dev.va,
            .w_i8_va = w_i8_dev.va,
            .eff_scale_va = mat.desc_host.eff_scale_va,
            .out_signs_va = mat.desc_host.out_signs_va,
            .out_va = out_dev.va,
            .M = m_tokens,
            .ns = n_rows,
            .K = k_cols,
            .out_stride = n_rows,
            .shift_c = shift_c,
            .unit = unit,
            .flags = abi.HIX2_FITQ2_I8_GEMM_FLAG_OUT_F32 | abi.HIX2_FITQ2_I8_GEMM_FLAG_UNROT,
            .split_k = 1,
        };
        try device.submitKernel(q, fk.i8_gemm_a8_bm64_bn128, .{ fitq2_twopass.gemmGridX(m_tokens), fitq2_twopass.gemmGridY(n_rows), 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ma), null);
        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
        try device.waitSignal(q, sig, 5_000_000_000);
        const got_f32 = try allocator.alloc(f32, @as(usize, m_tokens) * n_rows);
        defer allocator.free(got_f32);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_f32), .{ .va = out_dev.va, .offset = out_dev.offset, .size = got_f32.len * @sizeOf(f32) });
        const got_f64 = try v2F32ToF64Slice(allocator, got_f32);
        defer allocator.free(got_f64);
        const st = v2ComputeCosF64(got_f64, ref);
        if (st.nan_count != 0 or st.cos < 0.999 or st.rel_l2 > 0.05) {
            try out.print("[FAIL] fitq2 twopass unrot {s}: cos={d:.6} rel={d:.6} nan={d}\n", .{ code.name(), st.cos, st.rel_l2, st.nan_count });
            return error.VerificationFailed;
        }

        // Case B: split_k=2 + splitk_reduce_unrot + v4_lo/v4_hi decode_to_i8 on fq3p5/fq6.
        if (code == .fq3p5 or code == .fq6) {
            const v4_dec = if (code == .fq3p5) fk.v4_lo.decode_to_i8 else fk.v4_hi.decode_to_i8;
            // Chunked decode: r0=0 (128 rows) and r0=128 (128 rows).
            for ([_]u32{ 0, 128 }) |r0| {
                const dc = abi.Hix2Fitq2DecodeToI8Args{
                    .desc_va = mat.desc_dev.va,
                    .out_i8_va = w_i8_dev.va,
                    .r0 = r0,
                    .ns = 128,
                    .n_kt = k_cols / 16,
                    ._pad = 0,
                };
                try device.submitKernel(q, v4_dec, .{ fitq2_twopass.decodeGridX(128, k_cols / 16), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dc), null);
                const ms = abi.Hix2Fitq2I8GemmA8Args{
                    .x_i8_va = x_i8_dev.va,
                    .x_sc_va = x_sc_dev.va,
                    .x_sum_va = x_sum_dev.va,
                    .w_i8_va = w_i8_dev.va,
                    .eff_scale_va = fitq2_twopass.effScaleVa(mat.desc_host.eff_scale_va, r0),
                    .out_signs_va = 0,
                    .out_va = part_dev.va,
                    .M = m_tokens,
                    .ns = 128,
                    .K = k_cols,
                    .out_stride = 128,
                    .shift_c = shift_c,
                    .unit = unit,
                    .flags = abi.HIX2_FITQ2_I8_GEMM_FLAG_OUT_F32,
                    .split_k = 2,
                };
                try device.submitKernel(q, fk.i8_gemm_a8_bm64_bn128_splitk, .{ fitq2_twopass.gemmGridX(m_tokens), 1, 2 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ms), null);
                const ur = abi.Hix2FitqSplitKReduceUnrotArgs{
                    .partial_va = part_dev.va,
                    .eff_scale_va = fitq2_twopass.effScaleVa(mat.desc_host.eff_scale_va, r0),
                    .out_signs_va = fitq2_twopass.outSignsVa(mat.desc_host.out_signs_va, r0),
                    .out_va = fitq2_twopass.outVaOffset(out_dev.va, r0, true),
                    .m_tokens = m_tokens,
                    .r_total = 128,
                    .out_stride = n_rows,
                    .split_k = 2,
                    .rot_out = 128,
                    .out_f32 = 1,
                };
                try device.submitKernel(q, fk.splitk_reduce_unrot, .{ 1, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ur), null);
            }
            try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_f32), .{ .va = out_dev.va, .offset = out_dev.offset, .size = got_f32.len * @sizeOf(f32) });
            const got_sk_f64 = try v2F32ToF64Slice(allocator, got_f32);
            defer allocator.free(got_sk_f64);
            const st_sk = v2ComputeCosF64(got_sk_f64, ref);
            if (st_sk.nan_count != 0 or st_sk.cos < 0.999 or st_sk.rel_l2 > 0.05) {
                try out.print("[FAIL] fitq2 twopass chunked splitk v4 {s}: cos={d:.6} rel={d:.6} nan={d}\n", .{ code.name(), st_sk.cos, st_sk.rel_l2, st_sk.nan_count });
                return error.VerificationFailed;
            }
        }
    }
    try out.print("[PASS] fitq2 twopass decode_to_i8 + i8_gemm_a8_bm64_bn128 (all 15 codes + fused unrot128 + chunked split_k v4)\n", .{});

    // Partial 128-col K tail (e.g. DeepSeek-V4.1 TP=4 shared_w2: K=576, 576 % 128 == 64).
    {
        // Exercise the partial A8 block with a valid FITQ input rotation.
        // A 128-wide FWHT would read 64 values past each 576-column row.
        const k_tail: u32 = 576;
        const tail_rot_in: u32 = 1;
        const k_tail_blk: u32 = (k_tail + 127) / 128;
        const xt_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_tail);
        defer allocator.free(xt_f16);
        v2FillRandF16(xt_f16, 0xF272_5760);
        const xt_f16_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(xt_f16), 256);
        const xt_i8_dev = try arena.alloc(@as(usize, m_tokens) * k_tail, 256);
        const xt_sc_dev = try arena.alloc(@as(usize, m_tokens) * k_tail_blk * @sizeOf(f32), 256);
        const xt_sum_dev = try arena.alloc(@as(usize, m_tokens) * k_tail_blk * @sizeOf(i32), 256);
        const wt_i8_dev = try arena.alloc(@as(usize, n_rows) * k_tail, 256);

        const mat = try buildSyntheticFitq2Matrix(allocator, device, arena, .fq4, n_rows, k_tail, tail_rot_in, 128, 0xF272_0004);
        defer mat.deinit(allocator);
        const shift_c = fitq2_twopass.shiftCForCode(mat.desc_host.code) orelse return error.VerificationFailed;
        const unit: f32 = @bitCast(mat.desc_host.pad[0]);
        const dec_kern = fk.forCodeDecodeToI8(mat.desc_host.code) orelse return error.VerificationFailed;

        const qa = abi.Hix2FitqQuantA8Blk128Args{
            .x_va = xt_f16_dev.va,
            .sign_in_va = mat.desc_host.sign_in_va,
            .out_i8_va = xt_i8_dev.va,
            .out_sc_va = xt_sc_dev.va,
            .out_sum_va = xt_sum_dev.va,
            .n_rows = m_tokens,
            .k_cols = k_tail,
            .rot_in = tail_rot_in,
            .x_stride = k_tail,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        };
        try device.submitKernel(q, fk.quant_a8_blk128, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qa), null);

        const ref = try refFitq2MatmulF64(allocator, xt_f16, mat.w_unrot_f32, m_tokens, n_rows, k_tail);
        defer allocator.free(ref);

        const da = abi.Hix2Fitq2DecodeToI8Args{
            .desc_va = mat.desc_dev.va,
            .out_i8_va = wt_i8_dev.va,
            .r0 = 0,
            .ns = n_rows,
            .n_kt = k_tail / 16,
            ._pad = 0,
        };
        try device.submitKernel(q, dec_kern, .{ fitq2_twopass.decodeGridX(n_rows, k_tail / 16), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&da), null);

        const ma = abi.Hix2Fitq2I8GemmA8Args{
            .x_i8_va = xt_i8_dev.va,
            .x_sc_va = xt_sc_dev.va,
            .x_sum_va = xt_sum_dev.va,
            .w_i8_va = wt_i8_dev.va,
            .eff_scale_va = mat.desc_host.eff_scale_va,
            .out_signs_va = mat.desc_host.out_signs_va,
            .out_va = out_dev.va,
            .M = m_tokens,
            .ns = n_rows,
            .K = k_tail,
            .out_stride = n_rows,
            .shift_c = shift_c,
            .unit = unit,
            .flags = abi.HIX2_FITQ2_I8_GEMM_FLAG_OUT_F32 | abi.HIX2_FITQ2_I8_GEMM_FLAG_UNROT,
            .split_k = 1,
        };
        try device.submitKernel(q, fk.i8_gemm_a8_bm64_bn128, .{ fitq2_twopass.gemmGridX(m_tokens), fitq2_twopass.gemmGridY(n_rows), 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ma), null);
        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
        try device.waitSignal(q, sig, 5_000_000_000);
        const got_f32 = try allocator.alloc(f32, @as(usize, m_tokens) * n_rows);
        defer allocator.free(got_f32);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_f32), .{ .va = out_dev.va, .offset = out_dev.offset, .size = got_f32.len * @sizeOf(f32) });
        const got_f64 = try v2F32ToF64Slice(allocator, got_f32);
        defer allocator.free(got_f64);
        const st = v2ComputeCosF64(got_f64, ref);
        if (st.nan_count != 0 or st.cos < 0.999 or st.rel_l2 > 0.05) {
            try out.print("[FAIL] fitq2 twopass unrot k=576 fq4: cos={d:.6} rel={d:.6} nan={d}\n", .{ st.cos, st.rel_l2, st.nan_count });
            return error.VerificationFailed;
        }

        const ms = abi.Hix2Fitq2I8GemmA8Args{
            .x_i8_va = xt_i8_dev.va,
            .x_sc_va = xt_sc_dev.va,
            .x_sum_va = xt_sum_dev.va,
            .w_i8_va = wt_i8_dev.va,
            .eff_scale_va = mat.desc_host.eff_scale_va,
            .out_signs_va = 0,
            .out_va = part_dev.va,
            .M = m_tokens,
            .ns = n_rows,
            .K = k_tail,
            .out_stride = n_rows,
            .shift_c = shift_c,
            .unit = unit,
            .flags = abi.HIX2_FITQ2_I8_GEMM_FLAG_OUT_F32,
            .split_k = 2,
        };
        try device.submitKernel(q, fk.i8_gemm_a8_bm64_bn128_splitk, .{ fitq2_twopass.gemmGridX(m_tokens), fitq2_twopass.gemmGridY(n_rows), 2 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ms), null);
        const ur = abi.Hix2FitqSplitKReduceUnrotArgs{
            .partial_va = part_dev.va,
            .eff_scale_va = mat.desc_host.eff_scale_va,
            .out_signs_va = mat.desc_host.out_signs_va,
            .out_va = out_dev.va,
            .m_tokens = m_tokens,
            .r_total = n_rows,
            .out_stride = n_rows,
            .split_k = 2,
            .rot_out = 128,
            .out_f32 = 1,
        };
        try device.submitKernel(q, fk.splitk_reduce_unrot, .{ (n_rows + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ur), null);
        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_f32), .{ .va = out_dev.va, .offset = out_dev.offset, .size = got_f32.len * @sizeOf(f32) });
        const got_sk_f64 = try v2F32ToF64Slice(allocator, got_f32);
        defer allocator.free(got_sk_f64);
        const st_sk = v2ComputeCosF64(got_sk_f64, ref);
        if (st_sk.nan_count != 0 or st_sk.cos < 0.999 or st_sk.rel_l2 > 0.05) {
            try out.print("[FAIL] fitq2 twopass splitk=2 k=576 fq4: cos={d:.6} rel={d:.6} nan={d}\n", .{ st_sk.cos, st_sk.rel_l2, st_sk.nan_count });
            return error.VerificationFailed;
        }
        try out.print("[PASS] fitq2 twopass K=576 partial-blk128 tail (fq4, unrot128 + split_k=2)\n", .{});
    }
}

fn testFitq2MetalNaxTwoPassParityCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    if (!fk.has_metal_nax_twopass) return;
    const saved = arena.mark();
    defer arena.reset(saved);

    const m_tokens: u32 = 73;
    const n_rows: u32 = 256;
    const k_cols: u32 = 512;
    const k_blk: u32 = k_cols / 128;

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    v2FillRandF16(x_f16, 0xF280_1234);
    const x_f16_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);
    const x_i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 256);
    const x_sc_dev = try arena.alloc(@as(usize, m_tokens) * k_blk * @sizeOf(f32), 256);
    const x_sum_dev = try arena.alloc(@as(usize, m_tokens) * k_blk * @sizeOf(i32), 256);
    const w_i8_dev = try arena.alloc(@as(usize, n_rows) * k_cols, 256);
    const out_dev = try arena.alloc(@as(usize, m_tokens) * n_rows * @sizeOf(f32), 256);
    const got_f32 = try allocator.alloc(f32, @as(usize, m_tokens) * n_rows);
    defer allocator.free(got_f32);

    for (ALL_V2_CODES, 0..) |code, ci| {
        const mat = try buildSyntheticFitq2Matrix(allocator, device, arena, code, n_rows, k_cols, 128, 128, 0xF281_0000 + @as(u32, @intCast(ci)));
        defer mat.deinit(allocator);
        const dec_kern = fk.forCodeDecodeToI8(mat.desc_host.code) orelse return error.VerificationFailed;
        const qa = abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_f16_dev.va,
            .sign_in_va = mat.desc_host.sign_in_va,
            .out_i8_va = x_i8_dev.va,
            .out_sc_va = x_sc_dev.va,
            .out_sum_va = x_sum_dev.va,
            .n_rows = m_tokens,
            .k_cols = k_cols,
            .rot_in = 128,
            .x_stride = k_cols,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        };
        try device.submitKernel(q, fk.quant_a8_blk128, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qa), null);
        const ref = try refFitq2MatmulF64(allocator, x_f16, mat.w_unrot_f32, m_tokens, n_rows, k_cols);
        defer allocator.free(ref);

        const da = abi.Hix2Fitq2DecodeToI8Args{
            .desc_va = mat.desc_dev.va,
            .out_i8_va = w_i8_dev.va,
            .r0 = 0,
            .ns = n_rows,
            .n_kt = k_cols / 16,
            ._pad = 0,
        };
        try device.submitKernel(q, dec_kern, .{ fitq2_twopass.metalDecodeGridX(k_cols / 16), fitq2_twopass.metalDecodeGridY(n_rows), 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&da), null);

        // bm64_bn128 with fused unrot128
        const ma64 = abi.Hix2FitqGemmA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .x_sum_va = x_sum_dev.va,
            .sorted_ids_va = w_i8_dev.va,
            .cta_info_va = 0,
            .num_ctas_va = 0,
            .descs_va = mat.desc_dev.va,
            .out_va = out_dev.va,
            .pairs = m_tokens,
            .x_src_div = 1,
            .out_stride = n_rows,
            .expert_mod = 1,
            .out_f32 = 1,
            .split_k = abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT,
        };
        try device.submitKernel(q, fk.pf_nax_i8_bm64_bn128, .{ fitq2_twopass.metalGemmGridX(m_tokens), fitq2_twopass.metalGemmGridY(n_rows), 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ma64), null);
        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_f32), .{ .va = out_dev.va, .offset = out_dev.offset, .size = got_f32.len * @sizeOf(f32) });
        const got_f64 = try v2F32ToF64Slice(allocator, got_f32);
        defer allocator.free(got_f64);
        const st64 = v2ComputeCosF64(got_f64, ref);
        if (st64.nan_count != 0 or st64.cos < 0.999 or st64.rel_l2 > 0.05) {
            try out.print("[FAIL] fitq2 metal twopass bm64 {s}: cos={d:.6} rel={d:.6} nan={d}\n", .{ code.name(), st64.cos, st64.rel_l2, st64.nan_count });
            return error.VerificationFailed;
        }

        // bm32_bn128_unrot on M=37 (also test v4_lo/v4_hi decode_to_i8 on fq3p5/fq6)
        if (code == .fq3p5 or code == .fq6) {
            const v4_dec = if (code == .fq3p5) fk.v4_lo.decode_to_i8 else fk.v4_hi.decode_to_i8;
            try device.submitKernel(q, v4_dec, .{ fitq2_twopass.metalDecodeGridX(k_cols / 16), fitq2_twopass.metalDecodeGridY(n_rows), 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&da), null);
        }
        const m32: u32 = 37;
        var ma32 = ma64;
        ma32.pairs = m32;
        try device.submitKernel(q, fk.pf_nax_i8_bm32_bn128_unrot, .{ fitq2_twopass.metalGemmGridX(m32), fitq2_twopass.metalGemmGridY(n_rows), 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ma32), null);
        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
        try device.waitSignal(q, sig, 5_000_000_000);
        const got32_len = @as(usize, m32) * n_rows;
        try arena.copyOut(device, std.mem.sliceAsBytes(got_f32[0..got32_len]), .{ .va = out_dev.va, .offset = out_dev.offset, .size = got32_len * @sizeOf(f32) });
        const got32_f64 = try v2F32ToF64Slice(allocator, got_f32[0..got32_len]);
        defer allocator.free(got32_f64);
        const st32 = v2ComputeCosF64(got32_f64, ref[0..got32_len]);
        if (st32.nan_count != 0 or st32.cos < 0.999 or st32.rel_l2 > 0.05) {
            try out.print("[FAIL] fitq2 metal twopass bm32_unrot {s}: cos={d:.6} rel={d:.6} nan={d}\n", .{ code.name(), st32.cos, st32.rel_l2, st32.nan_count });
            return error.VerificationFailed;
        }
    }
    try out.print("[PASS] fitq2 metal twopass decode_to_i8 + pf_nax_i8_bm{{32,64}}_bn128 (all 15 codes + fused unrot128 + v4_lo/v4_hi)\n", .{});
}

fn benchFitq2StageAHotKernels(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fk: types.Fitq2Kernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);
    arena.reset(0);

    const target_working_bytes: usize = 160 * 1024 * 1024; // > 96 MiB gfx1100 MALL & > 128 MiB gfx1030 IC
    const w_pool_bytes: usize = 224 * 1024 * 1024; // fits inside the 256 MiB arena alongside ~15 MiB activations/outputs
    const max_descs: usize = 192;
    const w_pool = try arena.alloc(w_pool_bytes, 256);

    const slabBytesFor = struct {
        fn calc(code_opt: ?fitq2.Code, n_rows: u32, k_cols: u32) usize {
            const tile_words: usize = if (code_opt) |c| c.spec().W else 64;
            const raw = (@as(usize, n_rows) / 16) * (@as(usize, k_cols) / 16) * tile_words * 4;
            return std.mem.alignForward(usize, raw, 256);
        }
    }.calc;
    const slabsFor = struct {
        fn calc(slab_bytes: usize, target_bytes: usize, pool_bytes: usize, max_count: usize) usize {
            const needed = (target_bytes + slab_bytes - 1) / slab_bytes;
            const fit = pool_bytes / slab_bytes;
            return @min(@min(max_count, fit), @max(@as(usize, 16), needed));
        }
    }.calc;

    const max_m: u32 = 768;
    const max_n: u32 = 4096;
    const max_k: u32 = 2048;
    const max_k_blk: u32 = max_k / 128;

    const x_i8_dev = try arena.alloc(@as(usize, max_m) * max_k, 256);
    const out_dev = try arena.alloc(@as(usize, max_m) * max_n * @sizeOf(f32), 256);
    const part_dev = try arena.alloc(4 * @as(usize, 8) * max_n * @sizeOf(f32), 256);
    const x_f16_dev = try arena.alloc(@as(usize, 64) * 2 * max_k * @sizeOf(u16), 256);
    const q_out_i8_dev = try arena.alloc(@as(usize, 64) * max_k, 256);

    const x_sc_host = try allocator.alloc(f32, @as(usize, max_m) * max_k_blk);
    defer allocator.free(x_sc_host);
    @memset(x_sc_host, 0.01);
    const x_sc_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_sc_host), 64);

    const x_sum_host = try allocator.alloc(i32, @as(usize, max_m) * max_k_blk);
    defer allocator.free(x_sum_host);
    @memset(x_sum_host, 0);
    const x_sum_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_sum_host), 64);

    const eff_host = try allocator.alloc(f32, max_n);
    defer allocator.free(eff_host);
    @memset(eff_host, 1.0);
    const eff_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(eff_host), 64);

    const sign_words = try allocator.alloc(u32, max_n / 32);
    defer allocator.free(sign_words);
    v2FillRandWords(sign_words, 0xB34C_0001);
    const sign_in_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(sign_words), 64);
    const out_signs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(sign_words), 64);

    const fillDesc = struct {
        fn make(
            qdata_va: u64,
            eff_va: u64,
            sin_va: u64,
            sout_va: u64,
            n_rows: u32,
            k_cols: u32,
            code_opt: ?fitq2.Code,
            rot_out: u32,
        ) abi.Hix2FitqDesc {
            const unit_bits: u32 = if (code_opt) |c| c.spec().unit_bits else 0;
            return .{
                .qdata_va = qdata_va,
                .eff_scale_va = eff_va,
                .sign_in_va = sin_va,
                .out_signs_va = if (rot_out > 1) sout_va else 0,
                .r_total = n_rows,
                .k_cols = k_cols,
                .code = fitq2.abiCodeFor(code_opt),
                .rot_in = 128,
                .rot_out = rot_out,
                .flags = abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_INPUT_MAJOR |
                    (if (rot_out > 1) abi.HIX2_FITQ_FLAG_OUT_ROT else 0),
                .pad = .{ unit_bits, 0 },
            };
        }
    }.make;

    // Warm up queue once cleanly.
    try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
    try device.waitSignal(q, sig, 5_000_000_000);

    try out.print("--- [BENCH] FITQ2 Stage A Gate 1 Microbench (>=160 MiB encoded working set in 224 MiB pool) ---\n", .{});

    // 1. Prefill bm64_bn128 (M=768, N=2048, K=2048) dense + fused unrot=128 + splitk=2 + sorted MoE.
    {
        const prefill_cases = [_]struct {
            label: []const u8,
            code: ?fitq2.Code,
            use_v4: bool,
            rot_out: u32,
            split_k: u32,
        }{
            .{ .label = "fq3p5_bm64_bn128_M768", .code = .fq3p5, .use_v4 = false, .rot_out = 1, .split_k = 0 },
            .{ .label = "fq3p5_bm64_bn128_unrot128_M768", .code = .fq3p5, .use_v4 = false, .rot_out = 128, .split_k = abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT },
            .{ .label = "fq4_bm64_bn128_M768", .code = .fq4, .use_v4 = false, .rot_out = 1, .split_k = 0 },
            .{ .label = "fq5p5_bm64_bn128_M768", .code = .fq5p5, .use_v4 = false, .rot_out = 1, .split_k = 0 },
            .{ .label = "fq6_bm64_bn128_M768", .code = .fq6, .use_v4 = false, .rot_out = 1, .split_k = 0 },
            .{ .label = "fq6_bm64_bn128_unrot128_M768", .code = .fq6, .use_v4 = false, .rot_out = 128, .split_k = abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT },
            .{ .label = "fq6_bm64_bn128_sk2_M768", .code = .fq6, .use_v4 = false, .rot_out = 1, .split_k = 2 },
            .{ .label = "v4_lo_bm64_bn128_M768", .code = .fq3p5, .use_v4 = true, .rot_out = 1, .split_k = 0 },
            .{ .label = "v4_hi_bm64_bn128_M768", .code = .fq5p5, .use_v4 = true, .rot_out = 1, .split_k = 0 },
            .{ .label = "v2_plain8_bm64_bn128_M768", .code = null, .use_v4 = false, .rot_out = 1, .split_k = 0 },
        };
        const m_pf: u32 = 768;
        const n_pf: u32 = 2048;
        const k_pf: u32 = 2048;
        const d_mark = arena.mark();
        defer arena.reset(d_mark);
        const descs_pf = try arena.alloc(max_descs * @sizeOf(abi.Hix2FitqDesc), 64);

        for (prefill_cases) |pc| {
            const slab_bytes = slabBytesFor(pc.code, n_pf, k_pf);
            const n_slabs = slabsFor(slab_bytes, target_working_bytes, w_pool_bytes, max_descs);
            var host_descs: [max_descs]abi.Hix2FitqDesc = undefined;
            for (0..n_slabs) |si| {
                host_descs[si] = fillDesc(w_pool.va + si * slab_bytes, eff_dev.va, sign_in_dev.va, out_signs_dev.va, n_pf, k_pf, pc.code, pc.rot_out);
            }
            try arena.copyIn(device, .{ .va = descs_pf.va, .offset = descs_pf.offset, .size = n_slabs * @sizeOf(abi.Hix2FitqDesc) }, std.mem.sliceAsBytes(host_descs[0..n_slabs]));

            const ck = if (pc.use_v4)
                (if (@backingInt(pc.code.?) >= @backingInt(fitq2.Code.fq5)) fk.v4_hi else fk.v4_lo)
            else
                fk.forCode(fitq2.abiCodeFor(pc.code));
            const is_sk = (pc.split_k == 2);
            const kern = if (is_sk) ck.gemm_a8_bm64_bn128_splitk else ck.gemm_a8_bm64_bn128;
            const gz: u32 = if (is_sk) 2 else 1;
            const gx: u32 = (m_pf + 63) / 64;
            const gy: u32 = (n_pf + 127) / 128;

            var args_pf = abi.Hix2FitqGemmA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .x_sum_va = x_sum_dev.va,
                .sorted_ids_va = 0,
                .cta_info_va = 0,
                .num_ctas_va = 0,
                .descs_va = descs_pf.va,
                .out_va = out_dev.va,
                .pairs = m_pf,
                .x_src_div = 1,
                .out_stride = n_pf,
                .expert_mod = 1,
                .out_f32 = @intFromBool(is_sk),
                .split_k = pc.split_k,
            };
            for (0..16) |wi| {
                args_pf.descs_va = descs_pf.va + (wi % n_slabs) * @sizeOf(abi.Hix2FitqDesc);
                try device.submitKernel(q, kern, .{ gx, gy, gz }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args_pf), if (wi == 15) sig else null);
            }
            try device.waitSignal(q, sig, 5_000_000_000);

            var lats: [3]i64 = undefined;
            const batch: usize = 64;
            for (0..3) |ri| {
                const t0 = util.common.nowNs();
                for (0..batch) |bi| {
                    const si = (ri * batch + bi) % n_slabs;
                    args_pf.descs_va = descs_pf.va + si * @sizeOf(abi.Hix2FitqDesc);
                    try device.submitKernel(q, kern, .{ gx, gy, gz }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args_pf), if (bi + 1 == batch) sig else null);
                }
                try device.waitSignal(q, sig, 5_000_000_000);
                lats[ri] = @intCast(util.common.nowNs() - t0);
            }
            std.mem.sort(i64, &lats, {}, std.sort.asc(i64));
            const us = @as(f64, @floatFromInt(lats[1])) / (@as(f64, @floatFromInt(batch)) * 1000.0);
            const tops = (2.0 * @as(f64, m_pf) * @as(f64, n_pf) * @as(f64, k_pf)) / (us * 1.0e6);
            try out.print("[BENCH] fitq2 {s}: us/call={d:.2} tops={d:.2}\n", .{ pc.label, us, tops });
        }

        // MoE sorted bm64_bn128: 16 experts * 48 tokens = 768 pairs, N=1024, K=2048.
        // Rotate 12 sets of 16 experts (180 MiB distinct encoded weights > 128 MiB IC / 96 MiB MALL).
        const n_exp: u32 = 16;
        const m_per_exp: u32 = 48;
        const n_moe: u32 = 1024;
        const k_moe: u32 = 2048;
        const moe_slab_bytes = slabBytesFor(.fq4p5, n_moe, k_moe);
        const moe_sets = slabsFor(moe_slab_bytes * n_exp, target_working_bytes, w_pool_bytes, max_descs / n_exp);
        const moe_descs = moe_sets * n_exp;
        var host_descs: [max_descs]abi.Hix2FitqDesc = undefined;
        var srt: [768]u32 = undefined;
        var ctas: [n_exp]abi.Hix2MoeCtaInfo = undefined;
        for (0..n_exp) |ei| {
            ctas[ei] = .{ .eid = @intCast(ei), .start = @intCast(ei * m_per_exp), .count = m_per_exp };
            for (0..m_per_exp) |ti| {
                srt[ei * m_per_exp + ti] = @intCast(ei * m_per_exp + ti);
            }
        }
        for (0..moe_descs) |si| {
            const c_opt: ?fitq2.Code = switch (si % 4) {
                0 => .fq3,
                1 => .fq3p5,
                2 => .fq4,
                else => .fq4p5,
            };
            host_descs[si] = fillDesc(w_pool.va + si * moe_slab_bytes, eff_dev.va, sign_in_dev.va, out_signs_dev.va, n_moe, k_moe, c_opt, 1);
        }
        try arena.copyIn(device, .{ .va = descs_pf.va, .offset = descs_pf.offset, .size = moe_descs * @sizeOf(abi.Hix2FitqDesc) }, std.mem.sliceAsBytes(host_descs[0..moe_descs]));
        const srt_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&srt), 64);
        const cta_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&ctas), 64);
        const ncta_arr = [_]u32{n_exp};
        const ncta_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&ncta_arr), 64);
        var moe_args = abi.Hix2FitqGemmA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .x_sum_va = x_sum_dev.va,
            .sorted_ids_va = srt_dev.va,
            .cta_info_va = cta_dev.va,
            .num_ctas_va = ncta_dev.va,
            .descs_va = descs_pf.va,
            .out_va = out_dev.va,
            .pairs = 768,
            .x_src_div = 1,
            .out_stride = n_moe,
            .expert_mod = n_exp,
            .out_f32 = 0,
            .split_k = 0,
        };
        const gy_moe: u32 = (n_moe + 127) / 128;
        for (0..4) |wi| {
            moe_args.descs_va = descs_pf.va + (wi % moe_sets) * n_exp * @sizeOf(abi.Hix2FitqDesc);
            try device.submitKernel(q, fk.v4_lo.gemm_a8_bm64_bn128, .{ n_exp, gy_moe, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&moe_args), if (wi == 3) sig else null);
        }
        try device.waitSignal(q, sig, 5_000_000_000);
        var lats_moe: [3]i64 = undefined;
        const batch_moe: usize = 64;
        for (0..3) |ri| {
            const t0 = util.common.nowNs();
            for (0..batch_moe) |bi| {
                moe_args.descs_va = descs_pf.va + ((ri * batch_moe + bi) % moe_sets) * n_exp * @sizeOf(abi.Hix2FitqDesc);
                try device.submitKernel(q, fk.v4_lo.gemm_a8_bm64_bn128, .{ n_exp, gy_moe, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&moe_args), if (bi + 1 == batch_moe) sig else null);
            }
            try device.waitSignal(q, sig, 5_000_000_000);
            lats_moe[ri] = @intCast(util.common.nowNs() - t0);
        }
        std.mem.sort(i64, &lats_moe, {}, std.sort.asc(i64));
        const us_moe = @as(f64, @floatFromInt(lats_moe[1])) / (@as(f64, @floatFromInt(batch_moe)) * 1000.0);
        try out.print("[BENCH] fitq2 v4_lo_bm64_bn128_moe16x48: us/call={d:.2}\n", .{us_moe});
    }

    // 2. Verify bm16_splitk (M=5, N=4096, K=2048, split_k=4).
    {
        const bm16_cases = [_]struct { label: []const u8, code: fitq2.Code }{
            .{ .label = "fq5p5_bm16_sk4_M5", .code = .fq5p5 },
            .{ .label = "fq6_bm16_sk4_M5", .code = .fq6 },
        };
        const d_mark = arena.mark();
        defer arena.reset(d_mark);
        const descs = try arena.alloc(max_descs * @sizeOf(abi.Hix2FitqDesc), 64);
        for (bm16_cases) |bc| {
            const slab_bytes = slabBytesFor(bc.code, max_n, max_k);
            const n_slabs = slabsFor(slab_bytes, target_working_bytes, w_pool_bytes, max_descs);
            var host_descs: [max_descs]abi.Hix2FitqDesc = undefined;
            for (0..n_slabs) |si| {
                host_descs[si] = fillDesc(w_pool.va + si * slab_bytes, eff_dev.va, sign_in_dev.va, 0, max_n, max_k, bc.code, 1);
            }
            try arena.copyIn(device, .{ .va = descs.va, .offset = descs.offset, .size = n_slabs * @sizeOf(abi.Hix2FitqDesc) }, std.mem.sliceAsBytes(host_descs[0..n_slabs]));
            const ck = fk.forCode(fitq2.abiCodeFor(bc.code));
            var ma = abi.Hix2FitqGemmA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .x_sum_va = x_sum_dev.va,
                .sorted_ids_va = 0,
                .cta_info_va = 0,
                .num_ctas_va = 0,
                .descs_va = descs.va,
                .out_va = part_dev.va,
                .pairs = 5,
                .x_src_div = 1,
                .out_stride = max_n,
                .expert_mod = 1,
                .out_f32 = 1,
                .split_k = 4,
            };
            const gy: u32 = (max_n + 127) / 128;
            for (0..4) |wi| {
                ma.descs_va = descs.va + (wi % n_slabs) * @sizeOf(abi.Hix2FitqDesc);
                try device.submitKernel(q, ck.gemm_a8_bm16_splitk, .{ 1, gy, 4 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ma), if (wi == 3) sig else null);
            }
            try device.waitSignal(q, sig, 5_000_000_000);
            var lats: [3]i64 = undefined;
            const batch: usize = 64;
            for (0..3) |ri| {
                const t0 = util.common.nowNs();
                for (0..batch) |bi| {
                    ma.descs_va = descs.va + ((ri * batch + bi) % n_slabs) * @sizeOf(abi.Hix2FitqDesc);
                    try device.submitKernel(q, ck.gemm_a8_bm16_splitk, .{ 1, gy, 4 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ma), if (bi + 1 == batch) sig else null);
                }
                try device.waitSignal(q, sig, 5_000_000_000);
                lats[ri] = @intCast(util.common.nowNs() - t0);
            }
            std.mem.sort(i64, &lats, {}, std.sort.asc(i64));
            const us = @as(f64, @floatFromInt(lats[1])) / (@as(f64, @floatFromInt(batch)) * 1000.0);
            try out.print("[BENCH] fitq2 {s}: us/call={d:.2}\n", .{ bc.label, us });
        }
    }

    // 3. Decode GEMV (M=1,4,8, N=4096, K=2048) comparing cached vs non-temporal across >=160 MiB actual encoded slabs.
    {
        const d_mark = arena.mark();
        defer arena.reset(d_mark);
        const descs = try arena.alloc(max_descs * @sizeOf(abi.Hix2FitqDesc), 64);
        const gemv_cases = [_]struct { label: []const u8, code: ?fitq2.Code, use_v4: bool, m: u32, mode: u8 }{
            .{ .label = "fq5p5_cta_sk4_M1", .code = .fq5p5, .use_v4 = false, .m = 1, .mode = 0 },
            .{ .label = "fq6_cta_sk4_M1", .code = .fq6, .use_v4 = false, .m = 1, .mode = 0 },
            .{ .label = "v4_lo_cta_sk4_M1", .code = .fq3p5, .use_v4 = true, .m = 1, .mode = 0 },
            .{ .label = "v2_plain8_cta_sk4_M1", .code = null, .use_v4 = false, .m = 1, .mode = 0 },
            .{ .label = "fq6_m4_M4", .code = .fq6, .use_v4 = false, .m = 4, .mode = 1 },
            .{ .label = "fq6_m8_M8", .code = .fq6, .use_v4 = false, .m = 8, .mode = 2 },
            .{ .label = "fq5p5_m4_M4", .code = .fq5p5, .use_v4 = false, .m = 4, .mode = 1 },
            .{ .label = "v4_lo_m4_M4", .code = .fq3p5, .use_v4 = true, .m = 4, .mode = 1 },
        };
        const gx: u32 = (max_n + 63) / 64;
        for (gemv_cases) |gc| {
            const slab_bytes = slabBytesFor(gc.code, max_n, max_k);
            const n_slabs = slabsFor(slab_bytes, target_working_bytes, w_pool_bytes, max_descs);
            var host_descs: [max_descs]abi.Hix2FitqDesc = undefined;
            for (0..n_slabs) |si| {
                host_descs[si] = fillDesc(w_pool.va + si * slab_bytes, eff_dev.va, sign_in_dev.va, 0, max_n, max_k, gc.code, 1);
            }
            try arena.copyIn(device, .{ .va = descs.va, .offset = descs.offset, .size = n_slabs * @sizeOf(abi.Hix2FitqDesc) }, std.mem.sliceAsBytes(host_descs[0..n_slabs]));
            const ck = if (gc.use_v4) fk.v4_lo else fk.forCode(fitq2.abiCodeFor(gc.code));
            const kern = switch (gc.mode) {
                0 => ck.gemv_a8_cta_sk4,
                1 => ck.gemv_a8_m4,
                else => ck.gemv_a8_m8,
            };
            const nt: u32 = if (gc.mode == 0) 256 else 64;
            // Single-token GEMV consumes bit 0 (`use_slc != 0`); multi-token GEMV consumes bit 1 (`use_slc & 2`).
            const slc_arms: [2]u32 = if (gc.mode == 0) .{ 0, 1 } else .{ 0, 2 };
            for (slc_arms) |slc| {
                var da = abi.Hix2FitqGemvA8Args{
                    .x_i8_va = x_i8_dev.va,
                    .x_sc_va = x_sc_dev.va,
                    .x_sum_va = x_sum_dev.va,
                    .desc_va = descs.va,
                    .router_ids_va = 0,
                    .out_va = out_dev.va,
                    .m_tokens = gc.m,
                    .out_stride = max_n,
                    .expert_mod = 1,
                    .x_src_div = 1,
                    .out_f32 = 0,
                    .use_slc = slc,
                };
                for (0..4) |wi| {
                    da.desc_va = descs.va + (wi % n_slabs) * @sizeOf(abi.Hix2FitqDesc);
                    try device.submitKernel(q, kern, .{ gx, 1, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&da), if (wi == 3) sig else null);
                }
                try device.waitSignal(q, sig, 5_000_000_000);
                var lats: [3]i64 = undefined;
                const batch: usize = 64;
                for (0..3) |ri| {
                    const t0 = util.common.nowNs();
                    for (0..batch) |bi| {
                        da.desc_va = descs.va + ((ri * batch + bi) % n_slabs) * @sizeOf(abi.Hix2FitqDesc);
                        try device.submitKernel(q, kern, .{ gx, 1, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&da), if (bi + 1 == batch) sig else null);
                    }
                    try device.waitSignal(q, sig, 5_000_000_000);
                    lats[ri] = @intCast(util.common.nowNs() - t0);
                }
                std.mem.sort(i64, &lats, {}, std.sort.asc(i64));
                const us = @as(f64, @floatFromInt(lats[1])) / (@as(f64, @floatFromInt(batch)) * 1000.0);
                try out.print("[BENCH] fitq2 {s}_slc{d}: us/call={d:.2}\n", .{ gc.label, slc, us });
            }
        }
    }

    // 4. Grouped MoE decode/verify (G=16, N=1024, K=2048) rotating >=160 MiB actual encoded sets (>128 MiB IC / 96 MiB MALL).
    {
        const d_mark = arena.mark();
        defer arena.reset(d_mark);
        const n_grp: u32 = 16;
        const descs = try arena.alloc(max_descs * @sizeOf(abi.Hix2FitqDesc), 64);
        const n_moe: u32 = 1024;
        const grps_dev = try arena.alloc(max_descs * @sizeOf(abi.Hix2MoeUniqueGroup), 256);
        const nu_arr = [_]u32{n_grp};
        const nu_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&nu_arr), 64);
        const gx: u32 = (n_moe + 63) / 64;

        const grp_cases = [_]struct { label: []const u8, code: fitq2.Code, use_v4: bool, cnt: u32, m4: bool }{
            .{ .label = "v4_lo_cta_sk4_grouped_G16M6", .code = .fq3p5, .use_v4 = true, .cnt = 6, .m4 = false },
            .{ .label = "v4_lo_cta_sk4_grouped_m4_G16M4", .code = .fq3p5, .use_v4 = true, .cnt = 4, .m4 = true },
            .{ .label = "fq4_cta_sk4_grouped_G16M6", .code = .fq4, .use_v4 = false, .cnt = 6, .m4 = false },
            .{ .label = "fq6_cta_sk4_grouped_G16M6", .code = .fq6, .use_v4 = false, .cnt = 6, .m4 = false },
        };
        for (grp_cases) |gc| {
            const avg_code: fitq2.Code = if (gc.use_v4) .fq3 else gc.code;
            const grp_slab_bytes = slabBytesFor(if (gc.use_v4) .fq4p5 else gc.code, n_moe, max_k);
            const set_actual_bytes = slabBytesFor(avg_code, n_moe, max_k) * n_grp;
            const n_sets_needed = (target_working_bytes + set_actual_bytes - 1) / set_actual_bytes;
            const n_sets_fit = (w_pool_bytes / (grp_slab_bytes * n_grp));
            const n_sets = @min(@min(max_descs / n_grp, n_sets_fit), @max(@as(usize, 4), n_sets_needed));
            const n_descs = n_sets * n_grp;
            var host_descs: [max_descs]abi.Hix2FitqDesc = undefined;
            var groups_all: [max_descs]abi.Hix2MoeUniqueGroup = undefined;
            for (0..n_descs) |si| {
                const c_use: fitq2.Code = if (gc.use_v4) switch (si % 4) {
                    0 => .fq3,
                    1 => .fq3p5,
                    2 => .fq4,
                    else => .fq4p5,
                } else gc.code;
                host_descs[si] = fillDesc(w_pool.va + si * grp_slab_bytes, eff_dev.va, sign_in_dev.va, 0, n_moe, max_k, c_use, 1);
                groups_all[si] = .{ .eid = @intCast(si), .count = gc.cnt, .xrow = @splat(0), .out_pid = @splat(0) };
                for (0..gc.cnt) |mi| {
                    groups_all[si].xrow[mi] = @intCast(mi);
                    groups_all[si].out_pid[mi] = @intCast((si % n_grp) * gc.cnt + mi);
                }
            }
            try arena.copyIn(device, .{ .va = descs.va, .offset = descs.offset, .size = n_descs * @sizeOf(abi.Hix2FitqDesc) }, std.mem.sliceAsBytes(host_descs[0..n_descs]));
            try arena.copyIn(device, .{ .va = grps_dev.va, .offset = grps_dev.offset, .size = n_descs * @sizeOf(abi.Hix2MoeUniqueGroup) }, std.mem.sliceAsBytes(groups_all[0..n_descs]));
            const ck = if (gc.use_v4) fk.v4_lo else fk.forCode(fitq2.abiCodeFor(gc.code));
            const kern = if (gc.m4) ck.gemv_a8_cta_sk4_grouped_m4 else ck.gemv_a8_cta_sk4_grouped;
            // Grouped GEMV consumes bit 1 (`use_slc & 2`) to opt in to non-temporal loads.
            for ([_]u32{ 0, 2 }) |slc| {
                var ga = abi.Hix2FitqGemvA8GroupedArgs{
                    .x_i8_va = x_i8_dev.va,
                    .x_sc_va = x_sc_dev.va,
                    .x_sum_va = x_sum_dev.va,
                    .desc_va = descs.va,
                    .groups_va = grps_dev.va,
                    .num_uniq_va = nu_dev.va,
                    .out_va = out_dev.va,
                    .out_stride = n_moe,
                    .out_f32 = 0,
                    .use_slc = slc,
                    .x_is_pid = 0,
                };
                for (0..4) |wi| {
                    ga.groups_va = grps_dev.va + (wi % n_sets) * n_grp * @sizeOf(abi.Hix2MoeUniqueGroup);
                    try device.submitKernel(q, kern, .{ gx, n_grp, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ga), if (wi == 3) sig else null);
                }
                try device.waitSignal(q, sig, 5_000_000_000);
                var lats: [3]i64 = undefined;
                const batch: usize = 64;
                for (0..3) |ri| {
                    const t0 = util.common.nowNs();
                    for (0..batch) |bi| {
                        ga.groups_va = grps_dev.va + ((ri * batch + bi) % n_sets) * n_grp * @sizeOf(abi.Hix2MoeUniqueGroup);
                        try device.submitKernel(q, kern, .{ gx, n_grp, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ga), if (bi + 1 == batch) sig else null);
                    }
                    try device.waitSignal(q, sig, 5_000_000_000);
                    lats[ri] = @intCast(util.common.nowNs() - t0);
                }
                std.mem.sort(i64, &lats, {}, std.sort.asc(i64));
                const us = @as(f64, @floatFromInt(lats[1])) / (@as(f64, @floatFromInt(batch)) * 1000.0);
                try out.print("[BENCH] fitq2 {s}_slc{d}: us/call={d:.2}\n", .{ gc.label, slc, us });
            }
        }
    }

    // 5. Quant / SwiGLU hot kernels (M=8 & M=64, K=2048, rot=128).
    {
        const d_mark = arena.mark();
        defer arena.reset(d_mark);
        const descs = try arena.alloc(2 * @sizeOf(abi.Hix2FitqDesc), 64);
        var ds: [2]abi.Hix2FitqDesc = undefined;
        ds[0] = fillDesc(w_pool.va, eff_dev.va, sign_in_dev.va, out_signs_dev.va, 2048, max_k, .fq4, 128);
        ds[1] = fillDesc(w_pool.va, eff_dev.va, sign_in_dev.va, out_signs_dev.va, 2048, max_k, .fq4, 128);
        try arena.copyIn(device, descs, std.mem.sliceAsBytes(&ds));

        for ([_]u32{ 8, 64 }) |m_q| {
            const qa = abi.Hix2FitqQuantA8Blk128Args{
                .x_va = x_f16_dev.va,
                .sign_in_va = sign_in_dev.va,
                .out_i8_va = q_out_i8_dev.va,
                .out_sc_va = x_sc_dev.va,
                .out_sum_va = x_sum_dev.va,
                .n_rows = m_q,
                .k_cols = max_k,
                .rot_in = 128,
                .x_stride = max_k,
                .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
                ._pad = 0,
            };
            for (0..4) |wi| {
                try device.submitKernel(q, fk.quant_a8_blk128, .{ m_q, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qa), if (wi == 3) sig else null);
            }
            try device.waitSignal(q, sig, 5_000_000_000);
            var lats_q: [3]i64 = undefined;
            for (0..3) |ri| {
                const t0 = util.common.nowNs();
                for (0..64) |bi| {
                    try device.submitKernel(q, fk.quant_a8_blk128, .{ m_q, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qa), if (bi == 63) sig else null);
                }
                try device.waitSignal(q, sig, 5_000_000_000);
                lats_q[ri] = @intCast(util.common.nowNs() - t0);
            }
            std.mem.sort(i64, &lats_q, {}, std.sort.asc(i64));
            try out.print("[BENCH] fitq2 quant_a8_blk128_M{d}: us/call={d:.2}\n", .{ m_q, @as(f64, @floatFromInt(lats_q[1])) / 64000.0 });

            const sa_dual = abi.Hix2FitqSwigluDualQuantA8Args{
                .gate_up_va = x_f16_dev.va,
                .gate_desc_va = descs.va,
                .up_desc_va = descs.va + @sizeOf(abi.Hix2FitqDesc),
                .w2_desc_va = descs.va,
                .out_i8_va = q_out_i8_dev.va,
                .out_sc_va = x_sc_dev.va,
                .out_sum_va = x_sum_dev.va,
                .n_pairs = m_q,
                .k_cols = max_k,
                .gate_up_stride = 2 * max_k,
                ._pad = 0,
            };
            for (0..4) |wi| {
                try device.submitKernel(q, fk.swiglu_quant_a8_blk128_dual, .{ m_q, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa_dual), if (wi == 3) sig else null);
            }
            try device.waitSignal(q, sig, 5_000_000_000);
            var lats_sd: [3]i64 = undefined;
            for (0..3) |ri| {
                const t0 = util.common.nowNs();
                for (0..64) |bi| {
                    try device.submitKernel(q, fk.swiglu_quant_a8_blk128_dual, .{ m_q, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa_dual), if (bi == 63) sig else null);
                }
                try device.waitSignal(q, sig, 5_000_000_000);
                lats_sd[ri] = @intCast(util.common.nowNs() - t0);
            }
            std.mem.sort(i64, &lats_sd, {}, std.sort.asc(i64));
            try out.print("[BENCH] fitq2 swiglu_dual_rot128_M{d}: us/call={d:.2}\n", .{ m_q, @as(f64, @floatFromInt(lats_sd[1])) / 64000.0 });
        }
    }
}
