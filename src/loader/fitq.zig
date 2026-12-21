// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Attribution:
//   Includes or derived from FITQ (Fewest-Instruction Trellis Quantization)
//   by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0:
//     - Binary format specification (FORMAT.md) and conformance test vectors
//       (vectors/): Creative Commons Attribution 4.0 International (CC-BY-4.0),
//       Copyright 2026 Morrowmake.
//     - Codebooks, reference C99 decoder, and reader/tooling architecture:
//       Apache License 2.0, Copyright 2026 Morrowmake (incorporating Apache-2.0
//       contributions noted in Morrowmake/fitq NOTICE, including mattbelli).
//   Also references Apache-2.0 vLLM RDNA2 FITQ reader patterns.
//! Decoupled, forward-compatible FITQ v1.x container parser, integrity verifier,
//! Annex A role resolver, and normative CPU reference decoder.
//!
//! Specification: Morrowmake FITQ v1 (`FORMAT.md` §1-§13, Annex A).
//! - Container magic: `FITQ\x01\x00\x00\x00` (version 1; dispatch hook for future v2)
//! - Code types: `t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`
//! - Storage kinds: `packed`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`
//! - Forward compatibility: add-only `1.x` snapshots (§12); unknown records are
//!   layout/sha256-checked, recorded as skipped, and refused by name if requested.

const std = @import("std");
const builtin = @import("builtin");

pub const FORMAT_MAGIC: [4]u8 = "FITQ".*;
pub const CONTAINER_VERSION_1: u32 = 1;
pub const FILE_EXTENSION: []const u8 = ".fitq";
pub const HEADER_PREAMBLE_BYTES: usize = 16;
pub const PAYLOAD_ALIGN: usize = 64;

pub const FITQ_SYAV_K: [4]u32 = .{ 0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED };
pub const FITQ_K0: [4]u32 = .{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
pub const FITQ_K1: [4]u32 = .{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };

pub inline fn align64(x: usize) usize {
    return (x + 63) & ~@as(usize, 63);
}

pub inline fn align64U64(x: u64) u64 {
    return (x + 63) & ~@as(u64, 63);
}

fn checkedMulU64(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b) catch return error.InvalidFitqShape;
}

pub fn isPowerOfTwoU32(v: u32) bool {
    return v > 0 and (v & (v - 1)) == 0;
}

pub fn isLowerHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        const ok = (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f');
        if (!ok) return false;
    }
    return true;
}

pub const CodeType = enum(u8) {
    t2 = 0,
    t2p5 = 1,
    t3 = 2,
    t3p5 = 3,
    t4 = 4,
    t5 = 5,
    t6 = 6,

    pub fn fromStr(s: []const u8) ?CodeType {
        if (std.mem.eql(u8, s, "t2")) return .t2;
        if (std.mem.eql(u8, s, "t2p5")) return .t2p5;
        if (std.mem.eql(u8, s, "t3")) return .t3;
        if (std.mem.eql(u8, s, "t3p5")) return .t3p5;
        if (std.mem.eql(u8, s, "t4")) return .t4;
        if (std.mem.eql(u8, s, "t5")) return .t5;
        if (std.mem.eql(u8, s, "t6")) return .t6;
        return null;
    }

    pub fn spec(self: CodeType) CodeSpec {
        return CODE_SPECS[@intFromEnum(self)];
    }

    pub fn name(self: CodeType) []const u8 {
        return self.spec().name;
    }
};

pub const CodeSpec = struct {
    id: CodeType,
    name: []const u8,
    bits_x2: u8,
    v: u8,
    l: u8,
    ks: u8,
    w: u8,
    centre256: i32,
    is_split: bool,
    ks_c: u8,
    f_bits: u8,
    is_q2: bool,
    sc: u32,
    delta: u32,
    xor80_for_sdot4: bool,

    pub fn centreF64(self: CodeSpec) f64 {
        return @as(f64, @floatFromInt(self.centre256)) / 256.0;
    }

    pub fn centreF32(self: CodeSpec) f32 {
        return @floatCast(self.centreF64());
    }

    /// Shift constant `shift_c` applied as `(acc_i8 + shift_c * x_sum) * x_sc * eff_scale`
    /// when `t2, t2p5, t3, t5, t6` are XORed with `0x80` and `t3p5, t4` stay unsigned in `[0, 57]`.
    pub fn sdot4ShiftCF32(self: CodeSpec) f32 {
        if (self.xor80_for_sdot4) {
            return @as(f32, @floatFromInt(32768 - self.centre256)) / 256.0;
        }
        return -@as(f32, @floatFromInt(self.centre256)) / 256.0;
    }

    pub fn ringWords(self: CodeSpec, n_vals: usize) !usize {
        if (n_vals == 0 or (n_vals & 31) != 0) return error.InvalidRingLength;
        const n_steps = n_vals / self.v;
        if (self.is_split) {
            const wc = (n_steps * self.ks_c + 31) / 32;
            const wf = (n_steps * 4 * self.f_bits) / 32;
            return wc + wf;
        }
        return (n_steps * self.ks + 31) / 32;
    }

    pub fn packedRowStrideWords(self: CodeSpec, d: usize) !usize {
        if (d == 0 or (d & 31) != 0) return error.InvalidPackedRowWidth;
        const full = d / 256;
        const rem = d % 256;
        const wt: usize = if (rem > 0) try self.ringWords(rem) else 0;
        return full * self.w + wt;
    }
};

pub const CODE_SPECS: [7]CodeSpec = .{
    .{ .id = .t2, .name = "t2", .bits_x2 = 4, .v = 4, .l = 32, .ks = 8, .w = 16, .centre256 = 32347, .is_split = false, .ks_c = 8, .f_bits = 0, .is_q2 = false, .sc = 0, .delta = 0, .xor80_for_sdot4 = true },
    .{ .id = .t2p5, .name = "t2p5", .bits_x2 = 5, .v = 4, .l = 32, .ks = 10, .w = 20, .centre256 = 32347, .is_split = false, .ks_c = 10, .f_bits = 0, .is_q2 = false, .sc = 0, .delta = 0, .xor80_for_sdot4 = true },
    .{ .id = .t3, .name = "t3", .bits_x2 = 6, .v = 4, .l = 32, .ks = 12, .w = 24, .centre256 = 32347, .is_split = false, .ks_c = 12, .f_bits = 0, .is_q2 = false, .sc = 0, .delta = 0, .xor80_for_sdot4 = true },
    .{ .id = .t3p5, .name = "t3p5", .bits_x2 = 7, .v = 4, .l = 24, .ks = 14, .w = 28, .centre256 = 5376, .is_split = true, .ks_c = 6, .f_bits = 2, .is_q2 = true, .sc = 1, .delta = 4, .xor80_for_sdot4 = false },
    .{ .id = .t4, .name = "t4", .bits_x2 = 8, .v = 4, .l = 32, .ks = 16, .w = 32, .centre256 = 7296, .is_split = true, .ks_c = 8, .f_bits = 2, .is_q2 = false, .sc = 1, .delta = 4, .xor80_for_sdot4 = false },
    .{ .id = .t5, .name = "t5", .bits_x2 = 10, .v = 4, .l = 32, .ks = 20, .w = 40, .centre256 = 29312, .is_split = true, .ks_c = 8, .f_bits = 3, .is_q2 = false, .sc = 4, .delta = 7, .xor80_for_sdot4 = true },
    .{ .id = .t6, .name = "t6", .bits_x2 = 12, .v = 4, .l = 32, .ks = 24, .w = 48, .centre256 = 28800, .is_split = true, .ks_c = 8, .f_bits = 4, .is_q2 = false, .sc = 4, .delta = 3, .xor80_for_sdot4 = true },
};

pub const StorageKind = enum {
    @"packed",
    plain8,
    int8row,
    packedrow,
    exact,
    signs,

    pub fn fromStr(s: []const u8) ?StorageKind {
        if (std.mem.eql(u8, s, "packed")) return .@"packed";
        if (std.mem.eql(u8, s, "plain8")) return .plain8;
        if (std.mem.eql(u8, s, "int8row")) return .int8row;
        if (std.mem.eql(u8, s, "packedrow")) return .packedrow;
        if (std.mem.eql(u8, s, "exact")) return .exact;
        if (std.mem.eql(u8, s, "signs")) return .signs;
        return null;
    }
};

pub const ExactDType = enum {
    BOOL,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    F64,
    F8_E4M3,
    F8_E5M2,

    pub fn fromStr(s: []const u8) ?ExactDType {
        if (std.mem.eql(u8, s, "BOOL")) return .BOOL;
        if (std.mem.eql(u8, s, "U8")) return .U8;
        if (std.mem.eql(u8, s, "I8")) return .I8;
        if (std.mem.eql(u8, s, "U16")) return .U16;
        if (std.mem.eql(u8, s, "I16")) return .I16;
        if (std.mem.eql(u8, s, "U32")) return .U32;
        if (std.mem.eql(u8, s, "I32")) return .I32;
        if (std.mem.eql(u8, s, "U64")) return .U64;
        if (std.mem.eql(u8, s, "I64")) return .I64;
        if (std.mem.eql(u8, s, "F16")) return .F16;
        if (std.mem.eql(u8, s, "BF16")) return .BF16;
        if (std.mem.eql(u8, s, "F32")) return .F32;
        if (std.mem.eql(u8, s, "F64")) return .F64;
        if (std.mem.eql(u8, s, "F8_E4M3")) return .F8_E4M3;
        if (std.mem.eql(u8, s, "F8_E5M2")) return .F8_E5M2;
        return null;
    }

    pub fn byteSize(self: ExactDType) usize {
        return switch (self) {
            .BOOL, .U8, .I8, .F8_E4M3, .F8_E5M2 => 1,
            .U16, .I16, .F16, .BF16 => 2,
            .U32, .I32, .F32 => 4,
            .U64, .I64, .F64 => 8,
        };
    }
};

pub const Role = enum {
    attn,
    indexer,
    linear_attn,
    linear_gate,
    mlp,
    shared,
    experts,
    router,
    mixer,
    mixer_inject,
    mixer_final,
    ple_proj,
    norms,
    exact_misc,
    embedding,
    head,
    mtp,
    vision,
    table,
    table_const,
    drafter,
    signs,
    other,

    pub fn fromStr(s: []const u8) Role {
        if (std.mem.eql(u8, s, "attn")) return .attn;
        if (std.mem.eql(u8, s, "indexer")) return .indexer;
        if (std.mem.eql(u8, s, "linear_attn")) return .linear_attn;
        if (std.mem.eql(u8, s, "linear_gate")) return .linear_gate;
        if (std.mem.eql(u8, s, "mlp")) return .mlp;
        if (std.mem.eql(u8, s, "shared")) return .shared;
        if (std.mem.eql(u8, s, "experts")) return .experts;
        if (std.mem.eql(u8, s, "router")) return .router;
        if (std.mem.eql(u8, s, "mixer")) return .mixer;
        if (std.mem.eql(u8, s, "mixer_inject")) return .mixer_inject;
        if (std.mem.eql(u8, s, "mixer_final")) return .mixer_final;
        if (std.mem.eql(u8, s, "ple_proj")) return .ple_proj;
        if (std.mem.eql(u8, s, "norms")) return .norms;
        if (std.mem.eql(u8, s, "exact_misc")) return .exact_misc;
        if (std.mem.eql(u8, s, "embedding")) return .embedding;
        if (std.mem.eql(u8, s, "head")) return .head;
        if (std.mem.eql(u8, s, "mtp")) return .mtp;
        if (std.mem.eql(u8, s, "vision")) return .vision;
        if (std.mem.eql(u8, s, "table")) return .table;
        if (std.mem.eql(u8, s, "table_const")) return .table_const;
        if (std.mem.eql(u8, s, "drafter")) return .drafter;
        if (std.mem.eql(u8, s, "signs")) return .signs;
        return .other;
    }
};

// ---------------------------------------------------------------------------
// Normative CPU Reference Decoder (§6.1-§6.7)
// ---------------------------------------------------------------------------

pub inline fn streamBit(w: []const u32, total_bits: usize, pos: isize) u32 {
    const b_isize: isize = @intCast(total_bits);
    const idx: usize = @intCast(@mod(pos, b_isize));
    return (w[idx >> 5] >> @intCast(31 - (idx & 31))) & 1;
}

pub inline fn window(w: []const u32, total_bits: usize, end_bit: isize, l_bits: u8) u32 {
    var s: u32 = 0;
    const l_isize: isize = @intCast(l_bits);
    for (0..l_bits) |i| {
        s = (s << 1) | streamBit(w, total_bits, end_bit - l_isize + @as(isize, @intCast(i)));
    }
    return s;
}

pub inline fn wordSyav(x: u32, t: usize) u32 {
    const r1 = x *% FITQ_SYAV_K[t & 3];
    return (r1 & 0x87878787) *% 0x11 +% r1;
}

pub inline fn fitqCoarseQ2(x: u32, phase: usize) u32 {
    const a = x *% FITQ_K0[phase & 3];
    return (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F);
}

pub inline fn fitqCoarseQ3(x: u32, phase: usize) u32 {
    const a = x *% FITQ_K0[phase & 3];
    const b = x *% FITQ_K1[phase & 3];
    return (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F) +% (b & 0x0F0F0F0F);
}

pub inline fn fitqFineWord(wf: []const u32, t: usize, f_bits: u8) u32 {
    switch (f_bits) {
        2 => return (wf[t >> 2] >> @intCast(2 * (t & 3))) & 0x03030303,
        3 => {
            const g = t >> 3;
            const s = t & 7;
            return switch (s) {
                0 => wf[3 * g + 0] & 0x07070707,
                1 => (wf[3 * g + 0] >> 3) & 0x07070707,
                2 => wf[3 * g + 1] & 0x07070707,
                3 => (wf[3 * g + 1] >> 3) & 0x07070707,
                4 => wf[3 * g + 2] & 0x07070707,
                5 => (wf[3 * g + 2] >> 3) & 0x07070707,
                6 => ((wf[3 * g + 0] >> 6) & 0x03030303) | ((wf[3 * g + 1] >> 4) & 0x04040404),
                else => ((wf[3 * g + 1] >> 7) & 0x01010101) | ((wf[3 * g + 2] >> 5) & 0x06060606),
            };
        },
        4 => {
            const u = wf[t >> 1];
            return if ((t & 1) != 0) ((u >> 4) & 0x0F0F0F0F) else (u & 0x0F0F0F0F);
        },
        else => return 0,
    }
}

/// Returns true iff `nvals` is a positive multiple of 32 and all ring pad bits are zero (§5.6, §6.3).
pub fn checkPadBits(code: CodeType, w: []const u32, nvals: usize) bool {
    if (nvals == 0 or (nvals & 31) != 0) return false;
    const spec = code.spec();
    const n_steps = nvals / spec.v;
    const need_words = spec.ringWords(nvals) catch return false;
    if (w.len < need_words) return false;
    if (spec.is_split) {
        const b_c = n_steps * spec.ks_c;
        const w_c = (b_c + 31) / 32;
        const cpad: u5 = @intCast(32 * w_c - b_c);
        if (cpad != 0 and (w[w_c - 1] & ((@as(u32, 1) << cpad) - 1)) != 0) return false;
        return true;
    }
    const b = n_steps * spec.ks;
    const nw = (b + 31) / 32;
    const pad: u5 = @intCast(32 * nw - b);
    if (pad != 0 and (w[nw - 1] & ((@as(u32, 1) << pad) - 1)) != 0) return false;
    return true;
}

/// Normative decoder for one ring of `q_out.len` values (`nvals = 32 * m`; 256 for a 16x16 tile).
pub fn decodeRing(code: CodeType, w: []const u32, q_out: []u8) !void {
    const nvals = q_out.len;
    if (nvals == 0 or (nvals & 31) != 0) return error.InvalidRingLength;
    const spec = code.spec();
    const need_words = try spec.ringWords(nvals);
    if (w.len < need_words) return error.TruncatedStream;
    const n_steps = nvals / spec.v;

    if (spec.is_split) {
        const b_c = n_steps * spec.ks_c;
        const w_c = (b_c + 31) / 32;
        const wf = w[w_c..];
        for (0..n_steps) |t| {
            const x = window(w[0..w_c], b_c, @as(isize, @intCast((t + 1) * spec.ks_c)), spec.l);
            const cv = if (spec.is_q2) fitqCoarseQ2(x, t) else fitqCoarseQ3(x, t);
            const fv = fitqFineWord(wf, t, spec.f_bits);
            const r = spec.sc *% cv +% spec.delta *% fv;
            inline for (0..4) |v| {
                q_out[4 * t + v] = @truncate(r >> @intCast(8 * v));
            }
        }
        return;
    }

    const b = n_steps * spec.ks;
    for (0..n_steps) |t| {
        const x = window(w[0..need_words], b, @as(isize, @intCast((t + 1) * spec.ks)), spec.l);
        const r = wordSyav(x, t);
        inline for (0..4) |v| {
            q_out[4 * t + v] = @truncate(r >> @intCast(8 * v));
        }
    }
}

pub fn decodeTile(code: CodeType, w: []const u32, q_out: *[256]u8) !void {
    try decodeRing(code, w, q_out[0..]);
}

/// Exact IEEE-754 binary16 -> binary32 conversion (matches §6.6 `f16_to_f32`).
pub inline fn f16ToF32(h: u16) f32 {
    const s: u32 = @as(u32, h >> 15) << 31;
    var e: u32 = (h >> 10) & 31;
    var m: u32 = h & 1023;
    var f: u32 = undefined;
    if (e == 31) {
        f = s | 0x7F800000 | (m << 13);
    } else if (e != 0) {
        f = s | ((e + 112) << 23) | (m << 13);
    } else if (m == 0) {
        f = s;
    } else {
        e = 113;
        while ((m & 1024) == 0) {
            m <<= 1;
            e -= 1;
        }
        f = s | (e << 23) | ((m & 1023) << 13);
    }
    return @bitCast(f);
}

pub inline fn isFiniteNonZeroF16(h: u16) bool {
    return (h & 0x7FFF) != 0 and (h & 0x7C00) != 0x7C00;
}

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// OCP FP8 E4M3 (no infinities, S.1111.111 is NaN) -> f32.
pub fn f8E4M3ToF32(b: u8) f32 {
    const s: u32 = @as(u32, b >> 7) << 31;
    const e: u32 = (b >> 3) & 0xF;
    var m: u32 = b & 0x7;
    if (e == 0xF and m == 0x7) {
        return @bitCast(s | 0x7FC00000);
    }
    if (e == 0) {
        if (m == 0) return @bitCast(s);
        var exp: i32 = 127 - 6;
        while ((m & 0x8) == 0) {
            m <<= 1;
            exp -= 1;
        }
        return @bitCast(s | (@as(u32, @intCast(exp)) << 23) | ((m & 0x7) << 20));
    }
    const exp_u: u32 = e + (127 - 7);
    return @bitCast(s | (exp_u << 23) | (m << 20));
}

/// OCP FP8 E5M2 (IEEE-style) -> f32.
pub fn f8E5M2ToF32(b: u8) f32 {
    const h: u16 = @as(u16, b) << 8;
    return f16ToF32(h);
}

/// Normative rotated-basis weight (§6.7): `((float)q - (float)c) * (float)unit * s_row`.
pub inline fn packedWeightF32(code: CodeType, q: u8, unit: f32, s_row_f16: u16) f32 {
    const c = code.spec().centreF32();
    const v = (@as(f32, @floatFromInt(q)) - c) * unit;
    return v * f16ToF32(s_row_f16);
}

/// In-place Sylvester Hadamard transform in fp64 on blocks of size `b` (§7.1).
pub fn hadamardBlocksInplaceF64(vec: []f64, b: u32) !void {
    if (b <= 1) return;
    if (!isPowerOfTwoU32(b) or (vec.len % b) != 0) return error.InvalidHadamardBlock;
    const bs: usize = @intCast(b);
    const inv_sqrt_b: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(bs)));
    var blk0: usize = 0;
    while (blk0 < vec.len) : (blk0 += bs) {
        const sl = vec[blk0 .. blk0 + bs];
        var h: usize = 1;
        while (h < bs) : (h <<= 1) {
            var i: usize = 0;
            while (i < bs) : (i += h * 2) {
                for (0..h) |j| {
                    const a = sl[i + j];
                    const c = sl[i + j + h];
                    sl[i + j] = a + c;
                    sl[i + j + h] = a - c;
                }
            }
        }
        for (sl) |*v| v.* *= inv_sqrt_b;
    }
}

pub fn applySignBitsInplaceF64(vec: []f64, sign_words: []const u32) void {
    for (vec, 0..) |*v, idx| {
        const bit = (sign_words[idx >> 5] >> @intCast(idx & 31)) & 1;
        if (bit != 0) v.* = -v.*;
    }
}

/// Unrotates rotated matrix `w_rot` (`[n_rows, k_cols]`) into `w_out` per §7.2 & §7.4 in fp64,
/// rounding once to fp32.
pub fn unrotateMatrixF32(
    allocator: std.mem.Allocator,
    w_rot: []const f32,
    n_rows: usize,
    k_cols: usize,
    rot_in: u32,
    sign_in_words: ?[]const u32,
    rot_out: u32,
    out_signs_words: ?[]const u32,
    w_out: []f32,
) !void {
    if (w_rot.len != n_rows * k_cols or w_out.len != n_rows * k_cols) return error.LengthMismatch;
    if (!isPowerOfTwoU32(rot_in) or (k_cols % rot_in) != 0) return error.InvalidRotationBlock;
    if (!isPowerOfTwoU32(rot_out) or (n_rows % rot_out) != 0) return error.InvalidRotationBlock;

    const tmp = try allocator.alloc(f64, n_rows * k_cols);
    defer allocator.free(tmp);

    for (0..n_rows) |r| {
        const row_f64 = tmp[r * k_cols .. (r + 1) * k_cols];
        const row_src = w_rot[r * k_cols .. (r + 1) * k_cols];
        for (0..k_cols) |c| row_f64[c] = @floatCast(row_src[c]);
        if (rot_in > 1) {
            try hadamardBlocksInplaceF64(row_f64, rot_in);
            if (sign_in_words) |sw| applySignBitsInplaceF64(row_f64, sw);
        }
    }

    if (rot_out > 1) {
        const col_buf = try allocator.alloc(f64, n_rows);
        defer allocator.free(col_buf);
        for (0..k_cols) |c| {
            for (0..n_rows) |r| col_buf[r] = tmp[r * k_cols + c];
            try hadamardBlocksInplaceF64(col_buf, rot_out);
            if (out_signs_words) |sw| applySignBitsInplaceF64(col_buf, sw);
            for (0..n_rows) |r| tmp[r * k_cols + c] = col_buf[r];
        }
    }

    for (tmp, 0..) |v, i| w_out[i] = @floatCast(v);
}

// ---------------------------------------------------------------------------
// Header / Container Parsing, Validation & Version Dispatch (§3, §4, §5, §11, §12)
// ---------------------------------------------------------------------------

pub const PartSpan = struct {
    offset: u64,
    nbytes: u64,
};

pub const NamedPart = struct {
    name: []const u8,
    span: PartSpan,
};

pub const ModelNames = struct {
    layers: []const u8,
    experts: []const u8,
    embedding: []const u8,
    head: []const u8,
};

pub const SourceFileEntry = struct {
    name: []const u8,
    bytes: u64,
    sha256: [64]u8,
};

pub const DrafterTargetInfo = struct {
    model_type: []const u8,
    config_sha256: [64]u8,
    weights_sha256: ?[64]u8 = null,
};

pub const DrafterMeta = struct {
    target: DrafterTargetInfo,
    linear: ?[]const u8 = null,
    linear_re: ?[]const u8 = null,
    source_prefix: ?[]const u8 = null,
};

pub const PackedSpec = struct {
    code: CodeType,
    effort: []const u8,
    unit: f32,
    centre: f64,
    rot_in: u32,
    rot_out: u32,
    sign_in: ?[]const u8,
    streams: PartSpan,
    s_row: PartSpan,
    out_signs: ?PartSpan,
};

pub const Plain8Spec = struct {
    rot_in: u32,
    rot_out: u32,
    sign_in: ?[]const u8,
    u8_part: PartSpan,
    s_row: PartSpan,
    out_signs: ?PartSpan,
};

pub const Int8RowSpec = struct {
    scale: PartSpan,
    u8_part: PartSpan,
};

pub const PackedRowSpec = struct {
    code: CodeType,
    effort: []const u8,
    unit: f32,
    centre: f64,
    stride_words: usize,
    scale: PartSpan,
    streams: PartSpan,
};

pub const ExactSpec = struct {
    dtype: ExactDType,
    data: PartSpan,
};

pub const SignsSpec = struct {
    n: u32,
    block: u32,
    bits: PartSpan,
};

pub const TensorPayload = union(enum) {
    @"packed": PackedSpec,
    plain8: Plain8Spec,
    int8row: Int8RowSpec,
    packedrow: PackedRowSpec,
    exact: ExactSpec,
    signs: SignsSpec,
    unknown: void,
};

pub const TensorRecord = struct {
    name: []const u8,
    kind_str: []const u8,
    kind: ?StorageKind,
    layer: i64,
    role_str: []const u8,
    role: Role,
    shape: []u64,
    parts: []NamedPart,
    sha256: [64]u8,
    is_unknown: bool = false,
    unknown_reason: ?[]const u8 = null,
    payload: TensorPayload,

    pub fn checkedNumel(self: *const TensorRecord) !u64 {
        var n: u64 = 1;
        for (self.shape) |d| n = try checkedMulU64(n, d);
        return n;
    }

    pub fn numel(self: *const TensorRecord) u64 {
        var n: u64 = 1;
        for (self.shape) |d| n *= d;
        return n;
    }

    pub fn part(self: *const TensorRecord, pname: []const u8) ?PartSpan {
        for (self.parts) |p| {
            if (std.mem.eql(u8, p.name, pname)) return p.span;
        }
        return null;
    }
};

pub const OpenOptions = struct {
    verify_signature: bool = true,
    verify_weights_sha256: bool = true,
    verify_part_gaps: bool = false,
    verify_tensor_sha256: bool = false,
    verify_pad_and_sign_bits: bool = false,
    allow_partial: bool = true,
    max_rot_in: u32 = 16384,
    max_rot_out: u32 = 128,
};

pub const VersionHandler = struct {
    version: u32,
    open_fn: *const fn (
        allocator: std.mem.Allocator,
        mapped: []align(std.heap.page_size_min) const u8,
        path: []const u8,
        opts: OpenOptions,
    ) anyerror!FitqFile,
};

/// Registry hook for container version dispatch (`v1` implemented; future `v2` slots here
/// without altering `FitqFile`, `TensorRecord`, or KIR kernel descriptors).
pub const VERSION_HANDLERS = [_]VersionHandler{
    .{ .version = CONTAINER_VERSION_1, .open_fn = openV1Mapped },
};

pub const FitqFile = struct {
    allocator: std.mem.Allocator,
    path: []u8,
    mapped: []align(std.heap.page_size_min) const u8,
    container_version: u32,
    header_len: usize,
    payload0: usize,
    snapshot: []const u8,
    names: ModelNames,
    weights_sha256: [64]u8,
    signature: [64]u8,
    is_partial: bool,
    model_type: ?[]const u8,
    model_config_sha256: ?[64]u8,
    model_config_json: ?[]const u8,
    carry_width: ?u32,
    ple_layers: []u32,
    num_hidden_layers: ?u32,
    drafter: ?DrafterMeta,
    source_files: []SourceFileEntry,
    records: []TensorRecord,
    record_map: std.StringHashMap(usize),
    parsed_json: std.json.Parsed(std.json.Value),

    pub fn open(allocator: std.mem.Allocator, io: std.Io, path: []const u8, opts: OpenOptions) !FitqFile {
        const file = if (std.fs.path.isAbsolute(path))
            try std.Io.Dir.openFileAbsolute(io, path, .{})
        else
            try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);

        const st = try file.stat(io);
        if (st.size < HEADER_PREAMBLE_BYTES) return error.InvalidFitqHeader;
        const file_size: usize = @intCast(st.size);
        const mapped = try std.posix.mmap(
            null,
            file_size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        errdefer std.posix.munmap(mapped);

        if (!std.mem.eql(u8, mapped[0..4], &FORMAT_MAGIC)) return error.InvalidFitqMagic;
        const version = std.mem.readInt(u32, mapped[4..8], .little);
        for (VERSION_HANDLERS) |vh| {
            if (vh.version == version) {
                return try vh.open_fn(allocator, mapped, path, opts);
            }
        }
        return error.UnsupportedFitqVersion;
    }

    fn deinitOwnedWithoutUnmap(self: *FitqFile) void {
        self.record_map.deinit();
        for (self.records) |rec| {
            self.allocator.free(rec.shape);
            self.allocator.free(rec.parts);
            if (rec.unknown_reason) |r| self.allocator.free(r);
        }
        self.allocator.free(self.records);
        self.allocator.free(self.source_files);
        self.allocator.free(self.ple_layers);
        self.parsed_json.deinit();
        self.allocator.free(self.path);
    }

    pub fn deinit(self: *FitqFile) void {
        self.deinitOwnedWithoutUnmap();
        std.posix.munmap(self.mapped);
    }

    pub fn getRecord(self: *const FitqFile, name: []const u8) ?*const TensorRecord {
        const idx = self.record_map.get(name) orelse return null;
        return &self.records[idx];
    }

    /// Look up a required record; refuses unknown records by name and reason (§11.1, §12).
    pub fn requireRecord(self: *const FitqFile, name: []const u8) !*const TensorRecord {
        const rec = self.getRecord(name) orelse return error.MissingFitqTensor;
        if (rec.is_unknown) {
            if (!builtin.is_test) {
                std.log.warn("Refusing unknown FITQ tensor '{s}': {s}", .{ rec.name, rec.unknown_reason orelse "unknown" });
            }
            return error.UnknownFitqRecord;
        }
        return rec;
    }

    pub fn partBytes(self: *const FitqFile, span: PartSpan) []const u8 {
        const start = self.payload0 + @as(usize, @intCast(span.offset));
        const end = start + @as(usize, @intCast(span.nbytes));
        return self.mapped[start..end];
    }

    pub fn partU32Words(self: *const FitqFile, span: PartSpan) ![]align(4) const u32 {
        const bytes = self.partBytes(span);
        if ((bytes.len & 3) != 0) return error.InvalidFitqPartAlignment;
        if ((@intFromPtr(bytes.ptr) & 3) != 0) return error.InvalidFitqPartAlignment;
        return @as([*]align(4) const u32, @ptrCast(@alignCast(bytes.ptr)))[0 .. bytes.len / 4];
    }

    pub fn partU16Slice(self: *const FitqFile, span: PartSpan) ![]align(2) const u16 {
        const bytes = self.partBytes(span);
        if ((bytes.len & 1) != 0) return error.InvalidFitqPartAlignment;
        if ((@intFromPtr(bytes.ptr) & 1) != 0) return error.InvalidFitqPartAlignment;
        return @as([*]align(2) const u16, @ptrCast(@alignCast(bytes.ptr)))[0 .. bytes.len / 2];
    }

    pub fn headerJsonBytes(self: *const FitqFile) []const u8 {
        return std.mem.trimEnd(u8, self.mapped[HEADER_PREAMBLE_BYTES .. HEADER_PREAMBLE_BYTES + self.header_len], " ");
    }

    pub fn verifyTensorSha256(self: *const FitqFile, rec: *const TensorRecord) !void {
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        for (rec.parts) |p| {
            hasher.update(self.partBytes(p.span));
        }
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        const hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, &hex, &rec.sha256)) {
            return error.FitqTensorSha256Mismatch;
        }
    }

    pub fn verifyAllTensorSha256(self: *const FitqFile) !void {
        if (self.records.len < 64) {
            for (self.records) |*rec| {
                try self.verifyTensorSha256(rec);
            }
            return;
        }
        const n_cpu = std.Thread.getCpuCount() catch 1;
        const n_threads: usize = @min(@as(usize, 8), @min(n_cpu, self.records.len));
        if (n_threads <= 1) {
            for (self.records) |*rec| {
                try self.verifyTensorSha256(rec);
            }
            return;
        }
        const Shared = struct {
            ff: *const FitqFile,
            next: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
            failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

            fn worker(s: *@This()) void {
                while (!s.failed.load(.acquire)) {
                    const idx = s.next.fetchAdd(1, .monotonic);
                    if (idx >= s.ff.records.len) break;
                    s.ff.verifyTensorSha256(&s.ff.records[idx]) catch {
                        s.failed.store(true, .release);
                        break;
                    };
                }
            }
        };
        var shared = Shared{ .ff = self };
        var handles: [8]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..n_threads - 1) |_| {
            handles[spawned] = std.Thread.spawn(.{}, Shared.worker, .{&shared}) catch break;
            spawned += 1;
        }
        Shared.worker(&shared);
        for (handles[0..spawned]) |h| h.join();
        if (shared.failed.load(.acquire)) return error.FitqTensorSha256Mismatch;
    }

    pub fn verifyAllPadAndSignBits(self: *const FitqFile) !void {
        for (self.records) |rec| {
            if (rec.is_unknown) continue;
            switch (rec.payload) {
                .signs => |sg| {
                    const words = try self.partU32Words(sg.bits);
                    const rem: u5 = @intCast(sg.n & 31);
                    if (rem != 0) {
                        const mask: u32 = ~((@as(u32, 1) << rem) - 1);
                        if ((words[words.len - 1] & mask) != 0) return error.FitqNonZeroSignPadBits;
                    }
                },
                .@"packed" => |pk| {
                    if (pk.out_signs) |os| {
                        const words = try self.partU32Words(os);
                        const rem: u5 = @intCast(rec.shape[0] & 31);
                        if (rem != 0) {
                            const mask: u32 = ~((@as(u32, 1) << rem) - 1);
                            if ((words[words.len - 1] & mask) != 0) return error.FitqNonZeroSignPadBits;
                        }
                    }
                    const srow = try self.partU16Slice(pk.s_row);
                    for (srow) |h| if (!isFiniteNonZeroF16(h)) return error.InvalidFitqRowScale;
                },
                .plain8 => |p8| {
                    if (p8.out_signs) |os| {
                        const words = try self.partU32Words(os);
                        const rem: u5 = @intCast(rec.shape[0] & 31);
                        if (rem != 0) {
                            const mask: u32 = ~((@as(u32, 1) << rem) - 1);
                            if ((words[words.len - 1] & mask) != 0) return error.FitqNonZeroSignPadBits;
                        }
                    }
                    const srow = try self.partU16Slice(p8.s_row);
                    for (srow) |h| if (!isFiniteNonZeroF16(h)) return error.InvalidFitqRowScale;
                },
                .int8row => |i8r| {
                    const scales = try self.partU16Slice(i8r.scale);
                    for (scales) |h| if (!isFiniteNonZeroF16(h)) return error.InvalidFitqRowScale;
                },
                .packedrow => |pr| {
                    const scales = try self.partU16Slice(pr.scale);
                    for (scales) |h| if (!isFiniteNonZeroF16(h)) return error.InvalidFitqRowScale;
                    const words = try self.partU32Words(pr.streams);
                    const d: usize = @intCast(rec.shape[1]);
                    const rem = d % 256;
                    if (rem > 0) {
                        const full_words = (d / 256) * pr.code.spec().w;
                        const rows: usize = @intCast(rec.shape[0]);
                        for (0..rows) |r| {
                            const row_words = words[r * pr.stride_words .. (r + 1) * pr.stride_words];
                            if (!checkPadBits(pr.code, row_words[full_words..], rem)) {
                                return error.FitqNonZeroPackedRowPadBits;
                            }
                        }
                    }
                },
                .exact => |ex| {
                    if (ex.dtype == .BOOL) {
                        for (self.partBytes(ex.data)) |b| {
                            if (b > 1) return error.InvalidFitqBoolByte;
                        }
                    }
                },
                .unknown => {},
            }
        }
    }

    /// Verifies `meta.source_files` entries for files present in `dir_path` (or required files).
    pub fn verifySourceFiles(self: *const FitqFile, io: std.Io, dir_path: []const u8, check_names: []const []const u8) !void {
        if (self.source_files.len == 0) return;
        for (check_names) |want_name| {
            const entry = self.findSourceFile(want_name) orelse continue;
            const full_path = try std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ std.mem.trimEnd(u8, dir_path, "/"), entry.name });
            defer self.allocator.free(full_path);

            const f = if (std.fs.path.isAbsolute(full_path))
                std.Io.Dir.openFileAbsolute(io, full_path, .{}) catch return error.MissingFitqSourceFile
            else
                std.Io.Dir.cwd().openFile(io, full_path, .{}) catch return error.MissingFitqSourceFile;
            defer f.close(io);

            const st = try f.stat(io);
            if (st.size != entry.bytes) return error.FitqSourceFileSizeMismatch;

            var hasher = std.crypto.hash.sha2.Sha256.init(.{});
            var buf: [65536]u8 = undefined;
            var off: u64 = 0;
            while (off < st.size) {
                const n = try f.readPositionalAll(io, &buf, off);
                if (n == 0) break;
                hasher.update(buf[0..n]);
                off += n;
            }
            var digest: [32]u8 = undefined;
            hasher.final(&digest);
            const hex = std.fmt.bytesToHex(digest, .lower);
            if (!std.mem.eql(u8, &hex, &entry.sha256)) return error.FitqSourceFileSha256Mismatch;
        }
    }

    pub fn findSourceFile(self: *const FitqFile, fname: []const u8) ?SourceFileEntry {
        for (self.source_files) |sf| {
            if (std.mem.eql(u8, sf.name, fname)) return sf;
        }
        return null;
    }

    /// Validates that a drafter `.fitq` file matches its target `.fitq` file per §4.2.4.
    pub fn validateDrafterForTarget(drafter_file: *const FitqFile, target_file: *const FitqFile) !void {
        const dm = drafter_file.drafter orelse return error.NotAFitqDrafter;
        const t_mt = target_file.model_type orelse return error.MissingTargetModelType;
        const t_cs = target_file.model_config_sha256 orelse return error.MissingTargetConfigSha256;
        if (!std.mem.eql(u8, dm.target.model_type, t_mt)) return error.DrafterTargetModelTypeMismatch;
        if (!std.mem.eql(u8, &dm.target.config_sha256, &t_cs)) return error.DrafterTargetConfigSha256Mismatch;
        if (dm.target.weights_sha256) |pinned_ws| {
            if (!std.mem.eql(u8, &pinned_ws, &target_file.weights_sha256)) return error.DrafterTargetWeightsSha256Mismatch;
        }
    }

    // -----------------------------------------------------------------------
    // Annex A Role & Layer Name Helpers
    // -----------------------------------------------------------------------

    pub fn layerTensorName(self: *const FitqFile, allocator: std.mem.Allocator, layer_idx: u32, suffix: []const u8) ![]u8 {
        return std.fmt.allocPrint(allocator, "{s}{d}.{s}", .{ self.names.layers, layer_idx, suffix });
    }

    pub fn expertGateUpName(self: *const FitqFile, allocator: std.mem.Allocator, layer_idx: u32, expert_idx: u32) ![]u8 {
        return std.fmt.allocPrint(allocator, "{s}{d}.{s}.{d}.gate_up", .{ self.names.layers, layer_idx, self.names.experts, expert_idx });
    }

    pub fn expertDownName(self: *const FitqFile, allocator: std.mem.Allocator, layer_idx: u32, expert_idx: u32) ![]u8 {
        return std.fmt.allocPrint(allocator, "{s}{d}.{s}.{d}.down", .{ self.names.layers, layer_idx, self.names.experts, expert_idx });
    }

    pub fn isMtpRecord(self: *const FitqFile, rec: *const TensorRecord) bool {
        if (rec.role == .mtp) return true;
        if (self.num_hidden_layers) |nhl| {
            if (rec.layer >= @as(i64, @intCast(nhl))) return true;
        }
        return false;
    }

    /// Decodes any `packed` or `plain8` matrix to original-basis row-major f32 (§6.7, §7.2, §7.4).
    pub fn decodeMatrixToF32(self: *const FitqFile, allocator: std.mem.Allocator, name: []const u8) ![]f32 {
        const rec = try self.requireRecord(name);
        if (rec.shape.len != 2) return error.InvalidFitqShape;
        const n_rows: usize = @intCast(rec.shape[0]);
        const k_cols: usize = @intCast(rec.shape[1]);
        const w_rot = try allocator.alloc(f32, n_rows * k_cols);
        defer allocator.free(w_rot);

        var rot_in: u32 = 1;
        var rot_out: u32 = 1;
        var sign_in_words: ?[]const u32 = null;
        var out_signs_words: ?[]const u32 = null;

        switch (rec.payload) {
            .@"packed" => |pk| {
                rot_in = pk.rot_in;
                rot_out = pk.rot_out;
                if (pk.sign_in) |sname| {
                    const srec = try self.requireRecord(sname);
                    sign_in_words = try self.partU32Words(srec.payload.signs.bits);
                }
                if (pk.out_signs) |os| out_signs_words = try self.partU32Words(os);
                const s_row = try self.partU16Slice(pk.s_row);
                const streams = try self.partU32Words(pk.streams);
                const nt_n = n_rows / 16;
                const nt_k = k_cols / 16;
                const w_words: usize = pk.code.spec().w;
                var q_buf: [256]u8 = undefined;
                for (0..nt_n) |ti| {
                    for (0..nt_k) |tj| {
                        const t_idx = ti * nt_k + tj;
                        try decodeTile(pk.code, streams[t_idx * w_words .. (t_idx + 1) * w_words], &q_buf);
                        for (0..16) |lr| {
                            const r = ti * 16 + lr;
                            const sr_bits = s_row[r];
                            for (0..16) |lc| {
                                const c = tj * 16 + lc;
                                w_rot[r * k_cols + c] = packedWeightF32(pk.code, q_buf[lr * 16 + lc], pk.unit, sr_bits);
                            }
                        }
                    }
                }
            },
            .plain8 => |p8| {
                rot_in = p8.rot_in;
                rot_out = p8.rot_out;
                if (p8.sign_in) |sname| {
                    const srec = try self.requireRecord(sname);
                    sign_in_words = try self.partU32Words(srec.payload.signs.bits);
                }
                if (p8.out_signs) |os| out_signs_words = try self.partU32Words(os);
                const s_row = try self.partU16Slice(p8.s_row);
                const u8_bytes = self.partBytes(p8.u8_part);
                for (0..n_rows) |r| {
                    const sc = f16ToF32(s_row[r]);
                    for (0..k_cols) |c| {
                        const q: f32 = @floatFromInt(@as(i32, u8_bytes[r * k_cols + c]) - 128);
                        w_rot[r * k_cols + c] = sc * q;
                    }
                }
            },
            .exact => {
                return try self.decodeExactToF32(allocator, name);
            },
            else => return error.UnsupportedFitqMatrixKind,
        }

        const out = try allocator.alloc(f32, n_rows * k_cols);
        errdefer allocator.free(out);
        try unrotateMatrixF32(allocator, w_rot, n_rows, k_cols, rot_in, sign_in_words, rot_out, out_signs_words, out);
        return out;
    }

    pub fn decodeExactToF32(self: *const FitqFile, allocator: std.mem.Allocator, name: []const u8) ![]f32 {
        const rec = try self.requireRecord(name);
        if (rec.payload != .exact) return error.UnexpectedFitqKind;
        const ex = rec.payload.exact;
        const n: usize = @intCast(rec.numel());
        const bytes = self.partBytes(ex.data);
        const out = try allocator.alloc(f32, n);
        errdefer allocator.free(out);
        for (0..n) |i| {
            out[i] = switch (ex.dtype) {
                .BOOL => if (bytes[i] == 0) 0.0 else if (bytes[i] == 1) 1.0 else return error.InvalidFitqBoolByte,
                .U8 => @floatFromInt(bytes[i]),
                .I8 => @floatFromInt(@as(i8, @bitCast(bytes[i]))),
                .U16 => @floatFromInt(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)),
                .I16 => @floatFromInt(std.mem.readInt(i16, bytes[i * 2 ..][0..2], .little)),
                .U32 => @floatFromInt(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little)),
                .I32 => @floatFromInt(std.mem.readInt(i32, bytes[i * 4 ..][0..4], .little)),
                .U64 => @floatFromInt(std.mem.readInt(u64, bytes[i * 8 ..][0..8], .little)),
                .I64 => @floatFromInt(std.mem.readInt(i64, bytes[i * 8 ..][0..8], .little)),
                .F16 => f16ToF32(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)),
                .BF16 => bf16ToF32(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)),
                .F32 => @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little)),
                .F64 => @floatCast(@as(f64, @bitCast(std.mem.readInt(u64, bytes[i * 8 ..][0..8], .little)))),
                .F8_E4M3 => f8E4M3ToF32(bytes[i]),
                .F8_E5M2 => f8E5M2ToF32(bytes[i]),
            };
        }
        return out;
    }

    /// Decodes rows `[row_start, row_end)` of an `int8row` or `packedrow` lookup table to f32.
    pub fn decodeTableRowsToF32(
        self: *const FitqFile,
        allocator: std.mem.Allocator,
        name: []const u8,
        row_start: usize,
        row_end: usize,
    ) ![]f32 {
        const rec = try self.requireRecord(name);
        if (rec.shape.len != 2) return error.InvalidFitqShape;
        const nrows: usize = @intCast(rec.shape[0]);
        const d: usize = @intCast(rec.shape[1]);
        if (row_start > row_end or row_end > nrows) return error.InvalidFitqRowRange;
        const count = row_end - row_start;
        const out = try allocator.alloc(f32, count * d);
        errdefer allocator.free(out);

        switch (rec.payload) {
            .int8row => |ir| {
                const scales = try self.partU16Slice(ir.scale);
                const u8_bytes = self.partBytes(ir.u8_part);
                for (0..count) |ri| {
                    const r = row_start + ri;
                    const sc = f16ToF32(scales[r]);
                    for (0..d) |c| {
                        const q: f32 = @floatFromInt(@as(i32, u8_bytes[r * d + c]) - 128);
                        out[ri * d + c] = sc * q;
                    }
                }
            },
            .packedrow => |pr| {
                const scales = try self.partU16Slice(pr.scale);
                const words = try self.partU32Words(pr.streams);
                const spec = pr.code.spec();
                const full_pieces = d / 256;
                const rem = d % 256;
                var q_buf: [256]u8 = undefined;
                for (0..count) |ri| {
                    const r = row_start + ri;
                    const row_words = words[r * pr.stride_words .. (r + 1) * pr.stride_words];
                    const sr = scales[r];
                    for (0..full_pieces) |p| {
                        try decodeTile(pr.code, row_words[p * spec.w .. (p + 1) * spec.w], &q_buf);
                        for (0..256) |j| {
                            out[ri * d + p * 256 + j] = packedWeightF32(pr.code, q_buf[j], pr.unit, sr);
                        }
                    }
                    if (rem > 0) {
                        const tail_slice = q_buf[0..rem];
                        try decodeRing(pr.code, row_words[full_pieces * spec.w ..], tail_slice);
                        for (0..rem) |j| {
                            out[ri * d + full_pieces * 256 + j] = packedWeightF32(pr.code, tail_slice[j], pr.unit, sr);
                        }
                    }
                }
            },
            .exact => {
                const all = try self.decodeExactToF32(allocator, name);
                defer allocator.free(all);
                @memcpy(out, all[row_start * d .. row_end * d]);
            },
            else => return error.UnsupportedFitqTableKind,
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
// Folder Discovery (§2, §11.1)
// ---------------------------------------------------------------------------

/// Scans `dir_or_file` for `*.fitq`.
/// - If `dir_or_file` is a `.fitq` file path, returns a duped copy of it.
/// - If `dir_or_file` is a directory containing 1 `*.fitq` file, returns its full path.
/// - If 0 `*.fitq` files exist, returns `null`.
/// - If 2+ `*.fitq` files exist, returns `error.AmbiguousFitqFolder` (§2, §11.1).
pub fn findUniqueFitqFile(allocator: std.mem.Allocator, io: std.Io, dir_or_file: []const u8) !?[]u8 {
    if (std.mem.endsWith(u8, dir_or_file, FILE_EXTENSION)) {
        const f = if (std.fs.path.isAbsolute(dir_or_file))
            std.Io.Dir.openFileAbsolute(io, dir_or_file, .{}) catch return null
        else
            std.Io.Dir.cwd().openFile(io, dir_or_file, .{}) catch return null;
        f.close(io);
        return try allocator.dupe(u8, dir_or_file);
    }

    var dir = (if (std.fs.path.isAbsolute(dir_or_file))
        std.Io.Dir.openDirAbsolute(io, dir_or_file, .{ .iterate = true })
    else
        std.Io.Dir.cwd().openDir(io, dir_or_file, .{ .iterate = true })) catch return null;
    defer dir.close(io);

    var found: ?[]u8 = null;
    errdefer if (found) |f| allocator.free(f);

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, FILE_EXTENSION)) continue;
        if (found != null) return error.AmbiguousFitqFolder;
        found = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ std.mem.trimEnd(u8, dir_or_file, "/"), entry.name });
    }
    return found;
}

// ---------------------------------------------------------------------------
// JSON Header Duplicate-Key Scanner & Exact Raw Span Extractor (§3.2, §4.2.1)
// ---------------------------------------------------------------------------

const MAX_JSON_DEPTH: usize = 64;

const JsonSpan = struct {
    start: usize,
    end: usize,
};

const HeaderRawSpans = struct {
    tensors_span: JsonSpan,
    tensor_sha256_span: JsonSpan,
    sig_val_span: JsonSpan,
    model_config_span: ?JsonSpan = null,
    drafter_config_span: ?JsonSpan = null,
};

const ScanCtx = enum { none, meta, meta_model, meta_drafter, meta_drafter_source };

const JsonScanner = struct {
    allocator: std.mem.Allocator,
    src: []const u8,
    pos: usize = 0,
    tensors_span: ?JsonSpan = null,
    tensor_sha256_span: ?JsonSpan = null,
    sig_val_span: ?JsonSpan = null,
    model_config_span: ?JsonSpan = null,
    drafter_config_span: ?JsonSpan = null,

    fn skipWs(self: *JsonScanner) void {
        while (self.pos < self.src.len) {
            switch (self.src[self.pos]) {
                ' ', '\t', '\n', '\r' => self.pos += 1,
                else => break,
            }
        }
    }

    fn parseString(self: *JsonScanner, allocator: std.mem.Allocator) ![]u8 {
        if (self.pos >= self.src.len or self.src[self.pos] != '"') return error.InvalidFitqJson;
        self.pos += 1;
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            self.pos += 1;
            if (c == '"') return try out.toOwnedSlice(allocator);
            if (c == '\\') {
                if (self.pos >= self.src.len) return error.InvalidFitqJson;
                const esc = self.src[self.pos];
                self.pos += 1;
                switch (esc) {
                    '"', '\\', '/' => try out.append(allocator, esc),
                    'b' => try out.append(allocator, 0x08),
                    'f' => try out.append(allocator, 0x0C),
                    'n' => try out.append(allocator, '\n'),
                    'r' => try out.append(allocator, '\r'),
                    't' => try out.append(allocator, '\t'),
                    'u' => {
                        if (self.pos + 4 > self.src.len) return error.InvalidFitqJson;
                        const cp = std.fmt.parseInt(u21, self.src[self.pos .. self.pos + 4], 16) catch return error.InvalidFitqJson;
                        self.pos += 4;
                        if (cp >= 0xD800 and cp <= 0xDBFF) {
                            if (self.pos + 6 > self.src.len or self.src[self.pos] != '\\' or self.src[self.pos + 1] != 'u') {
                                return error.InvalidFitqJson;
                            }
                            const lo = std.fmt.parseInt(u21, self.src[self.pos + 2 .. self.pos + 6], 16) catch return error.InvalidFitqJson;
                            if (lo < 0xDC00 or lo > 0xDFFF) return error.InvalidFitqJson;
                            self.pos += 6;
                            const full: u21 = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            var utf8_buf: [4]u8 = undefined;
                            const n = std.unicode.utf8Encode(full, &utf8_buf) catch return error.InvalidFitqJson;
                            try out.appendSlice(allocator, utf8_buf[0..n]);
                        } else {
                            var utf8_buf: [4]u8 = undefined;
                            const n = std.unicode.utf8Encode(cp, &utf8_buf) catch return error.InvalidFitqJson;
                            try out.appendSlice(allocator, utf8_buf[0..n]);
                        }
                    },
                    else => return error.InvalidFitqJson,
                }
            } else {
                if (c < 0x20) return error.InvalidFitqJson;
                try out.append(allocator, c);
            }
        }
        return error.InvalidFitqJson;
    }

    fn scanValue(self: *JsonScanner, depth: usize, ctx: ScanCtx) anyerror!void {
        if (depth > MAX_JSON_DEPTH) return error.InvalidFitqJson;
        self.skipWs();
        if (self.pos >= self.src.len) return error.InvalidFitqJson;
        switch (self.src[self.pos]) {
            '{' => {
                self.pos += 1;
                self.skipWs();
                var seen = std.StringHashMap(void).init(self.allocator);
                defer {
                    var it = seen.keyIterator();
                    while (it.next()) |kp| self.allocator.free(kp.*);
                    seen.deinit();
                }
                if (self.pos < self.src.len and self.src[self.pos] == '}') {
                    self.pos += 1;
                    return;
                }
                while (true) {
                    self.skipWs();
                    const key = try self.parseString(self.allocator);
                    var owns_key = true;
                    errdefer if (owns_key) self.allocator.free(key);
                    if (seen.contains(key)) return error.DuplicateFitqJsonKey;
                    try seen.put(key, {});
                    owns_key = false;

                    self.skipWs();
                    if (self.pos >= self.src.len or self.src[self.pos] != ':') return error.InvalidFitqJson;
                    self.pos += 1;
                    self.skipWs();
                    const val_start = self.pos;
                    const child_ctx: ScanCtx = if (depth == 0 and std.mem.eql(u8, key, "meta"))
                        .meta
                    else if (depth == 1 and ctx == .meta and std.mem.eql(u8, key, "model"))
                        .meta_model
                    else if (depth == 1 and ctx == .meta and std.mem.eql(u8, key, "drafter"))
                        .meta_drafter
                    else if (depth == 2 and ctx == .meta_drafter and std.mem.eql(u8, key, "source"))
                        .meta_drafter_source
                    else
                        .none;
                    try self.scanValue(depth + 1, child_ctx);
                    const val_end = self.pos;

                    if (depth == 0 and std.mem.eql(u8, key, "tensors")) {
                        self.tensors_span = .{ .start = val_start, .end = val_end };
                    } else if (depth == 1 and ctx == .meta and std.mem.eql(u8, key, "tensor_sha256")) {
                        self.tensor_sha256_span = .{ .start = val_start, .end = val_end };
                    } else if (depth == 1 and ctx == .meta and std.mem.eql(u8, key, "signature")) {
                        if (val_end - val_start < 2 or self.src[val_start] != '"' or self.src[val_end - 1] != '"') {
                            return error.InvalidFitqSignature;
                        }
                        self.sig_val_span = .{ .start = val_start + 1, .end = val_end - 1 };
                    } else if (depth == 2 and ctx == .meta_model and std.mem.eql(u8, key, "config")) {
                        if (val_end > val_start and self.src[val_start] == '{') {
                            self.model_config_span = .{ .start = val_start, .end = val_end };
                        }
                    } else if (depth == 3 and ctx == .meta_drafter_source and std.mem.eql(u8, key, "config")) {
                        if (val_end > val_start and self.src[val_start] == '{') {
                            self.drafter_config_span = .{ .start = val_start, .end = val_end };
                        }
                    }

                    self.skipWs();
                    if (self.pos >= self.src.len) return error.InvalidFitqJson;
                    if (self.src[self.pos] == '}') {
                        self.pos += 1;
                        break;
                    }
                    if (self.src[self.pos] != ',') return error.InvalidFitqJson;
                    self.pos += 1;
                }
            },
            '[' => {
                self.pos += 1;
                self.skipWs();
                if (self.pos < self.src.len and self.src[self.pos] == ']') {
                    self.pos += 1;
                    return;
                }
                while (true) {
                    try self.scanValue(depth + 1, .none);
                    self.skipWs();
                    if (self.pos >= self.src.len) return error.InvalidFitqJson;
                    if (self.src[self.pos] == ']') {
                        self.pos += 1;
                        break;
                    }
                    if (self.src[self.pos] != ',') return error.InvalidFitqJson;
                    self.pos += 1;
                }
            },
            '"' => {
                const s = try self.parseString(self.allocator);
                self.allocator.free(s);
            },
            't' => {
                if (self.pos + 4 > self.src.len or !std.mem.eql(u8, self.src[self.pos .. self.pos + 4], "true")) return error.InvalidFitqJson;
                self.pos += 4;
            },
            'f' => {
                if (self.pos + 5 > self.src.len or !std.mem.eql(u8, self.src[self.pos .. self.pos + 5], "false")) return error.InvalidFitqJson;
                self.pos += 5;
            },
            'n' => {
                if (self.pos + 4 > self.src.len or !std.mem.eql(u8, self.src[self.pos .. self.pos + 4], "null")) return error.InvalidFitqJson;
                self.pos += 4;
            },
            '-', '0'...'9' => {
                if (self.src[self.pos] == '-') self.pos += 1;
                if (self.pos >= self.src.len) return error.InvalidFitqJson;
                if (self.src[self.pos] == '0') {
                    self.pos += 1;
                } else if (self.src[self.pos] >= '1' and self.src[self.pos] <= '9') {
                    while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') self.pos += 1;
                } else {
                    return error.InvalidFitqJson;
                }
                if (self.pos < self.src.len and self.src[self.pos] == '.') {
                    self.pos += 1;
                    if (self.pos >= self.src.len or self.src[self.pos] < '0' or self.src[self.pos] > '9') return error.InvalidFitqJson;
                    while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') self.pos += 1;
                }
                if (self.pos < self.src.len and (self.src[self.pos] == 'e' or self.src[self.pos] == 'E')) {
                    self.pos += 1;
                    if (self.pos < self.src.len and (self.src[self.pos] == '+' or self.src[self.pos] == '-')) self.pos += 1;
                    if (self.pos >= self.src.len or self.src[self.pos] < '0' or self.src[self.pos] > '9') return error.InvalidFitqJson;
                    while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') self.pos += 1;
                }
            },
            else => return error.InvalidFitqJson,
        }
    }
};

fn scanHeaderAndExtractSpans(allocator: std.mem.Allocator, json_bytes: []const u8) !HeaderRawSpans {
    if (!std.unicode.utf8ValidateSlice(json_bytes)) return error.InvalidFitqJson;
    if (json_bytes.len < 2 or json_bytes[0] != '{' or json_bytes[json_bytes.len - 1] != '}') {
        return error.InvalidFitqJson;
    }
    // Check `"signature":"` appears once in the header text (§3.2).
    const sig_needle = "\"signature\":\"";
    const first_sig = std.mem.indexOf(u8, json_bytes, sig_needle) orelse return error.MissingFitqSignature;
    if (std.mem.indexOfPos(u8, json_bytes, first_sig + sig_needle.len, sig_needle) != null) {
        return error.InvalidFitqSignature;
    }

    var sc = JsonScanner{ .allocator = allocator, .src = json_bytes };
    try sc.scanValue(0, .none);
    sc.skipWs();
    if (sc.pos != json_bytes.len) return error.InvalidFitqJson;

    return .{
        .tensors_span = sc.tensors_span orelse return error.MissingFitqTensors,
        .tensor_sha256_span = sc.tensor_sha256_span orelse return error.MissingFitqTensorSha256,
        .sig_val_span = sc.sig_val_span orelse return error.MissingFitqSignature,
        .model_config_span = sc.model_config_span,
        .drafter_config_span = sc.drafter_config_span,
    };
}

// ---------------------------------------------------------------------------
// JSON Value Helpers
// ---------------------------------------------------------------------------

fn jsonExactInt(v: std.json.Value) ?i64 {
    return switch (v) {
        .integer => |i| i,
        else => null,
    };
}

fn jsonExactU64(v: std.json.Value) ?u64 {
    const i = jsonExactInt(v) orelse return null;
    if (i < 0) return null;
    return @intCast(i);
}

fn jsonExactU32(v: std.json.Value) ?u32 {
    const u = jsonExactU64(v) orelse return null;
    if (u > std.math.maxInt(u32)) return null;
    return @intCast(u);
}

fn jsonRealF64(v: std.json.Value) ?f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn parseHex64(v: std.json.Value) ?[64]u8 {
    if (v != .string) return null;
    if (!isLowerHex64(v.string)) return null;
    var out: [64]u8 = undefined;
    @memcpy(&out, v.string);
    return out;
}

fn isValidSourceFilename(s: []const u8) bool {
    if (s.len == 0 or std.mem.eql(u8, s, ".") or std.mem.eql(u8, s, "..")) return false;
    if (std.mem.endsWith(u8, s, FILE_EXTENSION)) return false;
    for (s) |c| {
        const ok = std.ascii.isAlphanumeric(c) or c == '_' or c == '.' or c == '-';
        if (!ok) return false;
    }
    return true;
}

fn isValidSnapshot1x(s: []const u8) bool {
    if (!std.mem.startsWith(u8, s, "1.")) return false;
    const rest = s[2..];
    if (rest.len == 0) return false;
    for (rest) |c| {
        if (c < '0' or c > '9') return false;
    }
    return true;
}

fn objHasOnlyKeys(obj: std.json.ObjectMap, allowed: []const []const u8) bool {
    var it = obj.iterator();
    while (it.next()) |e| {
        var found = false;
        for (allowed) |ak| {
            if (std.mem.eql(u8, e.key_ptr.*, ak)) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

fn parsePartsObject(allocator: std.mem.Allocator, val: std.json.Value) ![]NamedPart {
    if (val != .object) return error.InvalidFitqParts;
    const obj = val.object;
    if (obj.count() == 0) return error.InvalidFitqParts;
    var list: std.ArrayList(NamedPart) = .empty;
    errdefer list.deinit(allocator);
    var it = obj.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* != .array or e.value_ptr.*.array.items.len != 2) return error.InvalidFitqParts;
        const off = jsonExactU64(e.value_ptr.*.array.items[0]) orelse return error.InvalidFitqParts;
        const nbytes = jsonExactU64(e.value_ptr.*.array.items[1]) orelse return error.InvalidFitqParts;
        if (nbytes == 0) return error.InvalidFitqParts;
        try list.append(allocator, .{ .name = e.key_ptr.*, .span = .{ .offset = off, .nbytes = nbytes } });
    }
    std.mem.sort(NamedPart, list.items, {}, struct {
        fn lt(_: void, a: NamedPart, b: NamedPart) bool {
            return std.mem.lessThan(u8, a.name, b.name);
        }
    }.lt);
    return try list.toOwnedSlice(allocator);
}

fn findNamedPart(parts: []const NamedPart, name: []const u8) ?PartSpan {
    for (parts) |p| {
        if (std.mem.eql(u8, p.name, name)) return p.span;
    }
    return null;
}

fn openV1Mapped(
    allocator: std.mem.Allocator,
    mapped: []align(std.heap.page_size_min) const u8,
    path: []const u8,
    opts: OpenOptions,
) !FitqFile {
    const file_size = mapped.len;
    if (file_size < HEADER_PREAMBLE_BYTES) return error.InvalidFitqHeader;
    const hlen_u64 = std.mem.readInt(u64, mapped[8..16], .little);
    if (hlen_u64 > file_size - HEADER_PREAMBLE_BYTES) return error.InvalidFitqHeader;
    const hlen: usize = @intCast(hlen_u64);
    const payload0 = HEADER_PREAMBLE_BYTES + hlen;
    if ((payload0 % PAYLOAD_ALIGN) != 0) return error.InvalidFitqHeaderPadding;

    const hdr_raw = mapped[HEADER_PREAMBLE_BYTES..payload0];
    const json_bytes = std.mem.trimEnd(u8, hdr_raw, " ");
    const pad_bytes = hdr_raw.len - json_bytes.len;
    if (pad_bytes >= PAYLOAD_ALIGN or json_bytes.len == 0) return error.InvalidFitqHeaderPadding;

    const raw_spans = try scanHeaderAndExtractSpans(allocator, json_bytes);

    var transferred_to_out = false;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    errdefer if (!transferred_to_out) parsed.deinit();
    if (parsed.value != .object) return error.InvalidFitqJson;
    const root = parsed.value.object;

    // §4.1, §11.1: top-level keys must be exact set {format, meta, tensors, version}.
    if (root.count() != 4 or !objHasOnlyKeys(root, &.{ "format", "meta", "tensors", "version" })) {
        return error.InvalidFitqTopLevelKeys;
    }
    const fmt_v = root.get("format") orelse return error.InvalidFitqHeader;
    if (fmt_v != .string or !std.mem.eql(u8, fmt_v.string, "FITQ")) return error.InvalidFitqFormat;
    const ver_v = root.get("version") orelse return error.InvalidFitqHeader;
    if ((jsonExactInt(ver_v) orelse -1) != 1) return error.InvalidFitqVersionField;

    const meta_v = root.get("meta") orelse return error.MissingFitqMeta;
    if (meta_v != .object) return error.InvalidFitqMeta;
    const meta = meta_v.object;

    const tensors_v = root.get("tensors") orelse return error.MissingFitqTensors;
    if (tensors_v != .object or tensors_v.object.count() == 0) return error.InvalidFitqTensors;
    const tensors_obj = tensors_v.object;

    // Snapshot & 1.0 forbids meta.sizes / meta.stats (§4.2.1, §11.1, §12).
    const snap_v = meta.get("snapshot") orelse return error.MissingFitqSnapshot;
    if (snap_v != .string or !isValidSnapshot1x(snap_v.string)) return error.InvalidFitqSnapshot;
    const snapshot = snap_v.string;
    if (std.mem.eql(u8, snapshot, "1.0")) {
        if (meta.get("sizes") != null or meta.get("stats") != null) return error.ForbiddenFitq10MetaKey;
    }

    // Integrity keys (§4.2.1)
    const tsha_v = meta.get("tensor_sha256") orelse return error.MissingFitqTensorSha256;
    if (tsha_v != .object or tsha_v.object.count() != tensors_obj.count()) return error.InvalidFitqTensorSha256;

    const wsha_v = meta.get("weights_sha256") orelse return error.MissingFitqWeightsSha256;
    const weights_sha256 = parseHex64(wsha_v) orelse return error.InvalidFitqWeightsSha256;

    const sig_v = meta.get("signature") orelse return error.MissingFitqSignature;
    const signature = parseHex64(sig_v) orelse return error.InvalidFitqSignature;
    if (raw_spans.sig_val_span.end - raw_spans.sig_val_span.start != 64) return error.InvalidFitqSignature;

    if (opts.verify_signature) {
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update(json_bytes[0..raw_spans.sig_val_span.start]);
        hasher.update("0000000000000000000000000000000000000000000000000000000000000000");
        hasher.update(json_bytes[raw_spans.sig_val_span.end..]);
        var dig: [32]u8 = undefined;
        hasher.final(&dig);
        const got_sig = std.fmt.bytesToHex(dig, .lower);
        if (!std.mem.eql(u8, &got_sig, &signature)) return error.FitqSignatureMismatch;
    }

    if (opts.verify_weights_sha256) {
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update("{\"tensor_sha256\":");
        hasher.update(json_bytes[raw_spans.tensor_sha256_span.start..raw_spans.tensor_sha256_span.end]);
        hasher.update(",\"tensors\":");
        hasher.update(json_bytes[raw_spans.tensors_span.start..raw_spans.tensors_span.end]);
        hasher.update("}");
        var dig: [32]u8 = undefined;
        hasher.final(&dig);
        const got_wsha = std.fmt.bytesToHex(dig, .lower);
        if (!std.mem.eql(u8, &got_wsha, &weights_sha256)) return error.FitqWeightsSha256Mismatch;
    }

    // meta.names (§4.2.3)
    const names_v = meta.get("names") orelse return error.MissingFitqNames;
    if (names_v != .object or names_v.object.count() != 4 or
        !objHasOnlyKeys(names_v.object, &.{ "embedding", "experts", "head", "layers" }))
    {
        return error.InvalidFitqNames;
    }
    const nm_emb = names_v.object.get("embedding").?;
    const nm_exp = names_v.object.get("experts").?;
    const nm_head = names_v.object.get("head").?;
    const nm_layers = names_v.object.get("layers").?;
    if (nm_emb != .string or nm_emb.string.len == 0 or
        nm_exp != .string or nm_exp.string.len == 0 or
        nm_head != .string or nm_head.string.len == 0 or
        nm_layers != .string or nm_layers.string.len == 0)
    {
        return error.InvalidFitqNames;
    }
    const names = ModelNames{
        .layers = nm_layers.string,
        .experts = nm_exp.string,
        .embedding = nm_emb.string,
        .head = nm_head.string,
    };

    // meta.partial (§4.2.2)
    const is_partial = if (meta.get("partial")) |pv| pv != .null else false;
    if (is_partial and !opts.allow_partial) return error.PartialFitqFileRefused;

    // meta.model (§4.2.2, Annex A.5)
    var model_type: ?[]const u8 = null;
    var model_config_sha256: ?[64]u8 = null;
    var model_config_json: ?[]const u8 = null;
    var carry_width: ?u32 = null;
    var num_hidden_layers: ?u32 = null;
    var ple_layers_list: std.ArrayList(u32) = .empty;
    errdefer if (!transferred_to_out) ple_layers_list.deinit(allocator);

    if (meta.get("model")) |mv| {
        if (mv == .object) {
            if (mv.object.get("model_type")) |mt| {
                if (mt == .string) model_type = mt.string;
            }
            if (mv.object.get("config_sha256")) |cs| {
                model_config_sha256 = parseHex64(cs);
            }
            if (mv.object.get("num_hidden_layers")) |nhl| {
                num_hidden_layers = jsonExactU32(nhl);
            }
            if (mv.object.get("carry_width")) |cw| {
                carry_width = jsonExactU32(cw);
            }
            if (mv.object.get("ple_layers")) |plv| {
                if (plv == .array) {
                    for (plv.array.items) |it| {
                        if (jsonExactU32(it)) |li| try ple_layers_list.append(allocator, li);
                    }
                }
            }
        }
    }
    // Extract raw JSON slice of validated `meta.model.config` (or `meta.drafter.source.config` for standalone drafter.fitq) if present.
    if (raw_spans.model_config_span) |mcs| {
        model_config_json = json_bytes[mcs.start..mcs.end];
    } else if (raw_spans.drafter_config_span) |dcs| {
        model_config_json = json_bytes[dcs.start..dcs.end];
    }

    // meta.source_files (§4.2.1, §11.1)
    var sf_list: std.ArrayList(SourceFileEntry) = .empty;
    errdefer if (!transferred_to_out) sf_list.deinit(allocator);
    if (meta.get("source_files")) |sfv| {
        if (sfv != .object) return error.InvalidFitqSourceFiles;
        var sfit = sfv.object.iterator();
        while (sfit.next()) |e| {
            if (!isValidSourceFilename(e.key_ptr.*)) return error.InvalidFitqSourceFilename;
            if (e.value_ptr.* != .object or e.value_ptr.*.object.count() != 2 or
                !objHasOnlyKeys(e.value_ptr.*.object, &.{ "bytes", "sha256" }))
            {
                return error.InvalidFitqSourceFiles;
            }
            const b_v = e.value_ptr.*.object.get("bytes").?;
            const s_v = e.value_ptr.*.object.get("sha256").?;
            const nb = jsonExactU64(b_v) orelse return error.InvalidFitqSourceFiles;
            const sh = parseHex64(s_v) orelse return error.InvalidFitqSourceFiles;
            try sf_list.append(allocator, .{ .name = e.key_ptr.*, .bytes = nb, .sha256 = sh });
        }
    }

    // meta.drafter (§4.2.4)
    var drafter_meta: ?DrafterMeta = null;
    if (meta.get("drafter")) |dv| {
        if (dv != .object) return error.InvalidFitqDrafter;
        const tv = dv.object.get("target") orelse return error.InvalidFitqDrafter;
        if (tv != .object) return error.InvalidFitqDrafter;
        const t_mt_v = tv.object.get("model_type") orelse return error.InvalidFitqDrafter;
        if (t_mt_v != .string or t_mt_v.string.len == 0) return error.InvalidFitqDrafter;
        const t_cs_v = tv.object.get("config_sha256") orelse return error.InvalidFitqDrafter;
        const t_cs = parseHex64(t_cs_v) orelse return error.InvalidFitqDrafter;
        var t_ws: ?[64]u8 = null;
        if (tv.object.get("weights_sha256")) |wsv| {
            if (wsv != .null) t_ws = parseHex64(wsv) orelse return error.InvalidFitqDrafter;
        }
        var lin_str: ?[]const u8 = null;
        if (dv.object.get("linear")) |lv| {
            if (lv == .string) lin_str = lv.string;
        }
        var lin_re: ?[]const u8 = null;
        if (dv.object.get("linear_re")) |lrv| {
            if (lrv == .string) lin_re = lrv.string;
        }
        var src_pfx: ?[]const u8 = null;
        if (dv.object.get("source")) |sv| {
            if (sv == .object) {
                if (sv.object.get("prefix")) |pv| {
                    if (pv == .string) src_pfx = pv.string;
                }
            }
        }
        drafter_meta = .{
            .target = .{ .model_type = t_mt_v.string, .config_sha256 = t_cs, .weights_sha256 = t_ws },
            .linear = lin_str,
            .linear_re = lin_re,
            .source_prefix = src_pfx,
        };
    }

    // Parse tensor records & collect part spans for §3.3 layout check.
    var rec_list: std.ArrayList(TensorRecord) = .empty;
    errdefer if (!transferred_to_out) {
        for (rec_list.items) |r| {
            allocator.free(r.shape);
            allocator.free(r.parts);
            if (r.unknown_reason) |ur| allocator.free(ur);
        }
        rec_list.deinit(allocator);
    };

    var all_parts: std.ArrayList(PartSpan) = .empty;
    defer all_parts.deinit(allocator);

    var rec_map = std.StringHashMap(usize).init(allocator);
    errdefer if (!transferred_to_out) rec_map.deinit();

    var tit = tensors_obj.iterator();
    while (tit.next()) |te| {
        const tname = te.key_ptr.*;
        if (te.value_ptr.* != .object) return error.InvalidFitqTensorRecord;
        const robj = te.value_ptr.*.object;

        const tsha_hex_v = tsha_v.object.get(tname) orelse return error.MissingFitqTensorSha256;
        const tsha_hex = parseHex64(tsha_hex_v) orelse return error.InvalidFitqTensorSha256;

        const kind_v = robj.get("kind") orelse return error.InvalidFitqTensorRecord;
        const layer_v = robj.get("layer") orelse return error.InvalidFitqTensorRecord;
        const role_v = robj.get("role") orelse return error.InvalidFitqTensorRecord;
        const shape_v = robj.get("shape") orelse return error.InvalidFitqTensorRecord;
        const parts_v = robj.get("parts") orelse return error.InvalidFitqTensorRecord;

        if (kind_v != .string or role_v != .string or shape_v != .array) return error.InvalidFitqTensorRecord;
        const layer_i = jsonExactInt(layer_v) orelse return error.InvalidFitqTensorRecord;
        var rec_committed = false;
        const shape_arr = try allocator.alloc(u64, shape_v.array.items.len);
        errdefer if (!rec_committed) allocator.free(shape_arr);
        for (shape_v.array.items, 0..) |sv, si| {
            shape_arr[si] = jsonExactU64(sv) orelse return error.InvalidFitqTensorRecord;
        }
        const parts_arr = try parsePartsObject(allocator, parts_v);
        errdefer if (!rec_committed) allocator.free(parts_arr);
        for (parts_arr) |p| try all_parts.append(allocator, p.span);

        const kind_opt = StorageKind.fromStr(kind_v.string);
        var rec = TensorRecord{
            .name = tname,
            .kind_str = kind_v.string,
            .kind = kind_opt,
            .layer = layer_i,
            .role_str = role_v.string,
            .role = Role.fromStr(role_v.string),
            .shape = shape_arr,
            .parts = parts_arr,
            .sha256 = tsha_hex,
            .payload = .{ .unknown = {} },
        };
        errdefer if (!rec_committed) {
            if (rec.unknown_reason) |ur| allocator.free(ur);
        };

        if (kind_opt == null) {
            rec.is_unknown = true;
            rec.unknown_reason = try std.fmt.allocPrint(allocator, "unknown kind '{s}'", .{kind_v.string});
        } else switch (kind_opt.?) {
            .@"packed" => {
                if (!objHasOnlyKeys(robj, &.{ "kind", "layer", "role", "shape", "parts", "code", "effort", "unit", "centre", "L", "kS", "V", "rot_in", "rot_out", "sign_in" })) {
                    rec.is_unknown = true;
                    rec.unknown_reason = try allocator.dupe(u8, "unknown key on packed record");
                } else {
                    const code_v = robj.get("code") orelse return error.InvalidFitqTensorRecord;
                    if (code_v != .string) return error.InvalidFitqTensorRecord;
                    if (CodeType.fromStr(code_v.string)) |code| {
                        const spec = code.spec();
                        if (rec.shape.len != 2 or rec.shape[0] == 0 or rec.shape[1] == 0 or (rec.shape[0] % 16) != 0 or (rec.shape[1] % 16) != 0) {
                            return error.InvalidFitqShape;
                        }
                        const eff_v = robj.get("effort") orelse return error.InvalidFitqTensorRecord;
                        const unit_v = robj.get("unit") orelse return error.InvalidFitqTensorRecord;
                        const cen_v = robj.get("centre") orelse return error.InvalidFitqTensorRecord;
                        const l_v = robj.get("L") orelse return error.InvalidFitqTensorRecord;
                        const ks_v = robj.get("kS") orelse return error.InvalidFitqTensorRecord;
                        const vv = robj.get("V") orelse return error.InvalidFitqTensorRecord;
                        const rin_v = robj.get("rot_in") orelse return error.InvalidFitqTensorRecord;
                        const rout_v = robj.get("rot_out") orelse return error.InvalidFitqTensorRecord;
                        const sin_v = robj.get("sign_in") orelse return error.InvalidFitqTensorRecord;
                        if (eff_v != .string) return error.InvalidFitqTensorRecord;
                        const unit_f64 = jsonRealF64(unit_v) orelse return error.InvalidFitqTensorRecord;
                        const unit_f32: f32 = @floatCast(unit_f64);
                        if (!std.math.isFinite(unit_f32) or unit_f32 <= 0.0 or @as(f64, unit_f32) != unit_f64) {
                            return error.InvalidFitqUnit;
                        }
                        const cen_f64 = jsonRealF64(cen_v) orelse return error.InvalidFitqTensorRecord;
                        if (cen_f64 != spec.centreF64()) return error.InvalidFitqRedundantField;
                        if ((jsonExactU32(l_v) orelse 0) != spec.l or
                            (jsonExactU32(ks_v) orelse 0) != spec.ks or
                            (jsonExactU32(vv) orelse 0) != spec.v)
                        {
                            return error.InvalidFitqRedundantField;
                        }
                        const rot_in = jsonExactU32(rin_v) orelse return error.InvalidFitqRotation;
                        const rot_out = jsonExactU32(rout_v) orelse return error.InvalidFitqRotation;
                        const n_rows = rec.shape[0];
                        const k_cols = rec.shape[1];
                        if (!isPowerOfTwoU32(rot_in) or (k_cols % rot_in) != 0) return error.InvalidFitqRotation;
                        if (!isPowerOfTwoU32(rot_out) or (n_rows % rot_out) != 0) return error.InvalidFitqRotation;
                        if (rot_in > opts.max_rot_in or rot_out > opts.max_rot_out) return error.UnsupportedFitqRotationBlock;
                        const sign_in: ?[]const u8 = switch (sin_v) {
                            .null => null,
                            .string => |s| s,
                            else => return error.InvalidFitqRotation,
                        };
                        if ((rot_in == 1) != (sign_in == null)) return error.InvalidFitqRotation;
                        const n_blocks = try checkedMulU64(n_rows / 16, k_cols / 16);
                        const exp_streams_bytes = try checkedMulU64(try checkedMulU64(n_blocks, @as(u64, spec.w)), 4);
                        const exp_srow_bytes = try checkedMulU64(2, n_rows);
                        const exp_parts_cnt: usize = if (rot_out > 1) 3 else 2;
                        if (parts_arr.len != exp_parts_cnt) return error.InvalidFitqParts;
                        const streams_p = findNamedPart(parts_arr, "streams") orelse return error.InvalidFitqParts;
                        const srow_p = findNamedPart(parts_arr, "s_row") orelse return error.InvalidFitqParts;
                        if (streams_p.nbytes != exp_streams_bytes or srow_p.nbytes != exp_srow_bytes) return error.InvalidFitqParts;
                        var out_signs_p: ?PartSpan = null;
                        if (rot_out > 1) {
                            const os_p = findNamedPart(parts_arr, "out_signs") orelse return error.InvalidFitqParts;
                            if (os_p.nbytes != 4 * ((n_rows + 31) / 32)) return error.InvalidFitqParts;
                            out_signs_p = os_p;
                        }
                        rec.payload = .{ .@"packed" = .{
                            .code = code,
                            .effort = eff_v.string,
                            .unit = unit_f32,
                            .centre = cen_f64,
                            .rot_in = rot_in,
                            .rot_out = rot_out,
                            .sign_in = sign_in,
                            .streams = streams_p,
                            .s_row = srow_p,
                            .out_signs = out_signs_p,
                        } };
                    } else {
                        rec.is_unknown = true;
                        rec.unknown_reason = try std.fmt.allocPrint(allocator, "unknown code '{s}'", .{code_v.string});
                    }
                }
            },
            .plain8 => {
                if (!objHasOnlyKeys(robj, &.{ "kind", "layer", "role", "shape", "parts", "rot_in", "rot_out", "sign_in" })) {
                    rec.is_unknown = true;
                    rec.unknown_reason = try allocator.dupe(u8, "unknown key on plain8 record");
                } else {
                    if (rec.shape.len != 2 or rec.shape[0] == 0 or rec.shape[1] == 0 or (rec.shape[0] % 16) != 0 or (rec.shape[1] % 16) != 0) {
                        return error.InvalidFitqShape;
                    }
                    const rin_v = robj.get("rot_in") orelse return error.InvalidFitqTensorRecord;
                    const rout_v = robj.get("rot_out") orelse return error.InvalidFitqTensorRecord;
                    const sin_v = robj.get("sign_in") orelse return error.InvalidFitqTensorRecord;
                    const rot_in = jsonExactU32(rin_v) orelse return error.InvalidFitqRotation;
                    const rot_out = jsonExactU32(rout_v) orelse return error.InvalidFitqRotation;
                    const n_rows = rec.shape[0];
                    const k_cols = rec.shape[1];
                    if (!isPowerOfTwoU32(rot_in) or (k_cols % rot_in) != 0) return error.InvalidFitqRotation;
                    if (!isPowerOfTwoU32(rot_out) or (n_rows % rot_out) != 0) return error.InvalidFitqRotation;
                    if (rot_in > opts.max_rot_in or rot_out > opts.max_rot_out) return error.UnsupportedFitqRotationBlock;
                    const sign_in: ?[]const u8 = switch (sin_v) {
                        .null => null,
                        .string => |s| s,
                        else => return error.InvalidFitqRotation,
                    };
                    if ((rot_in == 1) != (sign_in == null)) return error.InvalidFitqRotation;
                    const exp_parts_cnt: usize = if (rot_out > 1) 3 else 2;
                    if (parts_arr.len != exp_parts_cnt) return error.InvalidFitqParts;
                    const u8_p = findNamedPart(parts_arr, "u8") orelse return error.InvalidFitqParts;
                    const srow_p = findNamedPart(parts_arr, "s_row") orelse return error.InvalidFitqParts;
                    const exp_u8_bytes = try checkedMulU64(n_rows, k_cols);
                    const exp_srow_bytes = try checkedMulU64(2, n_rows);
                    if (u8_p.nbytes != exp_u8_bytes or srow_p.nbytes != exp_srow_bytes) return error.InvalidFitqParts;
                    var out_signs_p: ?PartSpan = null;
                    if (rot_out > 1) {
                        const os_p = findNamedPart(parts_arr, "out_signs") orelse return error.InvalidFitqParts;
                        if (os_p.nbytes != 4 * ((n_rows + 31) / 32)) return error.InvalidFitqParts;
                        out_signs_p = os_p;
                    }
                    rec.payload = .{ .plain8 = .{
                        .rot_in = rot_in,
                        .rot_out = rot_out,
                        .sign_in = sign_in,
                        .u8_part = u8_p,
                        .s_row = srow_p,
                        .out_signs = out_signs_p,
                    } };
                }
            },
            .int8row => {
                if (!objHasOnlyKeys(robj, &.{ "kind", "layer", "role", "shape", "parts" })) {
                    rec.is_unknown = true;
                    rec.unknown_reason = try allocator.dupe(u8, "unknown key on int8row record");
                } else {
                    if (rec.shape.len != 2 or rec.shape[0] == 0 or rec.shape[1] == 0) return error.InvalidFitqShape;
                    if (parts_arr.len != 2) return error.InvalidFitqParts;
                    const sc_p = findNamedPart(parts_arr, "scale") orelse return error.InvalidFitqParts;
                    const u8_p = findNamedPart(parts_arr, "u8") orelse return error.InvalidFitqParts;
                    const exp_sc_bytes = try checkedMulU64(2, rec.shape[0]);
                    const exp_u8_bytes = try checkedMulU64(rec.shape[0], rec.shape[1]);
                    if (sc_p.nbytes != exp_sc_bytes or u8_p.nbytes != exp_u8_bytes) return error.InvalidFitqParts;
                    rec.payload = .{ .int8row = .{ .scale = sc_p, .u8_part = u8_p } };
                }
            },
            .packedrow => {
                if (!objHasOnlyKeys(robj, &.{ "kind", "layer", "role", "shape", "parts", "code", "effort", "unit", "centre", "L", "kS", "V" })) {
                    rec.is_unknown = true;
                    rec.unknown_reason = try allocator.dupe(u8, "unknown key on packedrow record");
                } else {
                    const code_v = robj.get("code") orelse return error.InvalidFitqTensorRecord;
                    if (code_v != .string) return error.InvalidFitqTensorRecord;
                    if (CodeType.fromStr(code_v.string)) |code| {
                        const spec = code.spec();
                        if (rec.shape.len != 2 or rec.shape[0] == 0 or rec.shape[1] == 0 or (rec.shape[1] % 32) != 0) {
                            return error.InvalidFitqShape;
                        }
                        const eff_v = robj.get("effort") orelse return error.InvalidFitqTensorRecord;
                        const unit_v = robj.get("unit") orelse return error.InvalidFitqTensorRecord;
                        const cen_v = robj.get("centre") orelse return error.InvalidFitqTensorRecord;
                        const l_v = robj.get("L") orelse return error.InvalidFitqTensorRecord;
                        const ks_v = robj.get("kS") orelse return error.InvalidFitqTensorRecord;
                        const vv = robj.get("V") orelse return error.InvalidFitqTensorRecord;
                        if (eff_v != .string) return error.InvalidFitqTensorRecord;
                        const unit_f64 = jsonRealF64(unit_v) orelse return error.InvalidFitqTensorRecord;
                        const unit_f32: f32 = @floatCast(unit_f64);
                        if (!std.math.isFinite(unit_f32) or unit_f32 <= 0.0 or @as(f64, unit_f32) != unit_f64) {
                            return error.InvalidFitqUnit;
                        }
                        const cen_f64 = jsonRealF64(cen_v) orelse return error.InvalidFitqTensorRecord;
                        if (cen_f64 != spec.centreF64()) return error.InvalidFitqRedundantField;
                        if ((jsonExactU32(l_v) orelse 0) != spec.l or
                            (jsonExactU32(ks_v) orelse 0) != spec.ks or
                            (jsonExactU32(vv) orelse 0) != spec.v)
                        {
                            return error.InvalidFitqRedundantField;
                        }
                        if (rec.shape[1] > std.math.maxInt(usize)) return error.InvalidFitqShape;
                        const stride_words = try spec.packedRowStrideWords(@intCast(rec.shape[1]));
                        if (parts_arr.len != 2) return error.InvalidFitqParts;
                        const sc_p = findNamedPart(parts_arr, "scale") orelse return error.InvalidFitqParts;
                        const st_p = findNamedPart(parts_arr, "streams") orelse return error.InvalidFitqParts;
                        const exp_sc_bytes = try checkedMulU64(2, rec.shape[0]);
                        const exp_st_bytes = try checkedMulU64(try checkedMulU64(4, rec.shape[0]), @as(u64, @intCast(stride_words)));
                        if (sc_p.nbytes != exp_sc_bytes or st_p.nbytes != exp_st_bytes) {
                            return error.InvalidFitqParts;
                        }
                        rec.payload = .{ .packedrow = .{
                            .code = code,
                            .effort = eff_v.string,
                            .unit = unit_f32,
                            .centre = cen_f64,
                            .stride_words = stride_words,
                            .scale = sc_p,
                            .streams = st_p,
                        } };
                    } else {
                        rec.is_unknown = true;
                        rec.unknown_reason = try std.fmt.allocPrint(allocator, "unknown code '{s}'", .{code_v.string});
                    }
                }
            },
            .exact => {
                if (!objHasOnlyKeys(robj, &.{ "kind", "layer", "role", "shape", "parts", "dtype" })) {
                    rec.is_unknown = true;
                    rec.unknown_reason = try allocator.dupe(u8, "unknown key on exact record");
                } else {
                    const dt_v = robj.get("dtype") orelse return error.InvalidFitqTensorRecord;
                    if (dt_v != .string) return error.InvalidFitqTensorRecord;
                    if (ExactDType.fromStr(dt_v.string)) |dt| {
                        if (parts_arr.len != 1) return error.InvalidFitqParts;
                        const data_p = findNamedPart(parts_arr, "data") orelse return error.InvalidFitqParts;
                        const exp_data_bytes = try checkedMulU64(try rec.checkedNumel(), dt.byteSize());
                        if (data_p.nbytes != exp_data_bytes) return error.InvalidFitqParts;
                        rec.payload = .{ .exact = .{ .dtype = dt, .data = data_p } };
                    } else {
                        rec.is_unknown = true;
                        rec.unknown_reason = try std.fmt.allocPrint(allocator, "unknown dtype '{s}'", .{dt_v.string});
                    }
                }
            },
            .signs => {
                if (!objHasOnlyKeys(robj, &.{ "kind", "layer", "role", "shape", "parts", "n", "block" })) {
                    rec.is_unknown = true;
                    rec.unknown_reason = try allocator.dupe(u8, "unknown key on signs record");
                } else {
                    const n_v = robj.get("n") orelse return error.InvalidFitqTensorRecord;
                    const blk_v = robj.get("block") orelse return error.InvalidFitqTensorRecord;
                    const n = jsonExactU32(n_v) orelse return error.InvalidFitqTensorRecord;
                    const blk = jsonExactU32(blk_v) orelse return error.InvalidFitqTensorRecord;
                    if (rec.shape.len != 1 or n == 0 or rec.shape[0] != n or !isPowerOfTwoU32(blk) or (n % blk) != 0) {
                        return error.InvalidFitqSignsRecord;
                    }
                    if (parts_arr.len != 1) return error.InvalidFitqParts;
                    const bits_p = findNamedPart(parts_arr, "bits") orelse return error.InvalidFitqParts;
                    if (bits_p.nbytes != 4 * ((@as(u64, n) + 31) / 32)) return error.InvalidFitqParts;
                    rec.payload = .{ .signs = .{ .n = n, .block = blk, .bits = bits_p } };
                }
            },
        }

        try rec_list.ensureUnusedCapacity(allocator, 1);
        try rec_map.ensureUnusedCapacity(1);
        const idx = rec_list.items.len;
        rec_list.appendAssumeCapacity(rec);
        rec_map.putAssumeCapacity(tname, idx);
        rec_committed = true;
    }

    // §3.3 Part layout verification: offset 0, align64(prev_end), zero gap bytes, exact EOF.
    std.mem.sort(PartSpan, all_parts.items, {}, struct {
        fn lt(_: void, a: PartSpan, b: PartSpan) bool {
            return a.offset < b.offset;
        }
    }.lt);
    const payload_len: u64 = @intCast(file_size - payload0);
    var expected_off: u64 = 0;
    for (all_parts.items) |ps| {
        if (ps.offset != expected_off) return error.InvalidFitqPartLayout;
        const part_end = std.math.add(u64, ps.offset, ps.nbytes) catch return error.FitqPartOutOfBounds;
        if (part_end > payload_len or part_end > std.math.maxInt(u64) - 63) return error.FitqPartOutOfBounds;
        expected_off = align64U64(part_end);
    }
    if (all_parts.items.len > 0) {
        const last = all_parts.items[all_parts.items.len - 1];
        const last_end = std.math.add(u64, last.offset, last.nbytes) catch return error.FitqPartOutOfBounds;
        if (last_end != payload_len) return error.FitqTrailingBytes;
    } else if (payload_len != 0) {
        return error.FitqTrailingBytes;
    }

    if (opts.verify_part_gaps and all_parts.items.len > 1) {
        var cur: usize = payload0;
        for (all_parts.items) |ps| {
            const pstart = payload0 + @as(usize, @intCast(ps.offset));
            for (mapped[cur..pstart]) |b| {
                if (b != 0) return error.FitqNonZeroGapBytes;
            }
            cur = pstart + @as(usize, @intCast(ps.nbytes));
        }
    }

    // Verify `sign_in` references across all known `packed` and `plain8` records (§11.1).
    for (rec_list.items) |rec| {
        if (rec.is_unknown) continue;
        const sin_opt: ?[]const u8 = switch (rec.payload) {
            .@"packed" => |pk| pk.sign_in,
            .plain8 => |p8| p8.sign_in,
            else => null,
        };
        const rin: u32 = switch (rec.payload) {
            .@"packed" => |pk| pk.rot_in,
            .plain8 => |p8| p8.rot_in,
            else => 1,
        };
        if (sin_opt) |sname| {
            const sidx = rec_map.get(sname) orelse return error.MissingFitqSignVector;
            const srec = rec_list.items[sidx];
            if (srec.is_unknown or srec.payload != .signs) return error.InvalidFitqSignVectorRef;
            if (srec.payload.signs.n != rec.shape[1] or srec.payload.signs.block != rin) {
                return error.FitqSignVectorMismatch;
            }
        }
    }

    const path_dup = try allocator.dupe(u8, path);
    errdefer if (!transferred_to_out) allocator.free(path_dup);
    const ple_layers_slice = try ple_layers_list.toOwnedSlice(allocator);
    errdefer if (!transferred_to_out) allocator.free(ple_layers_slice);
    const source_files_slice = try sf_list.toOwnedSlice(allocator);
    errdefer if (!transferred_to_out) allocator.free(source_files_slice);
    const records_slice = try rec_list.toOwnedSlice(allocator);
    errdefer if (!transferred_to_out) {
        for (records_slice) |r| {
            allocator.free(r.shape);
            allocator.free(r.parts);
            if (r.unknown_reason) |ur| allocator.free(ur);
        }
        allocator.free(records_slice);
    };

    var out = FitqFile{
        .allocator = allocator,
        .path = path_dup,
        .mapped = mapped,
        .container_version = CONTAINER_VERSION_1,
        .header_len = hlen,
        .payload0 = payload0,
        .snapshot = snapshot,
        .names = names,
        .weights_sha256 = weights_sha256,
        .signature = signature,
        .is_partial = is_partial,
        .model_type = model_type,
        .model_config_sha256 = model_config_sha256,
        .model_config_json = model_config_json,
        .carry_width = carry_width,
        .ple_layers = ple_layers_slice,
        .num_hidden_layers = num_hidden_layers,
        .drafter = drafter_meta,
        .source_files = source_files_slice,
        .records = records_slice,
        .record_map = rec_map,
        .parsed_json = parsed,
    };
    transferred_to_out = true;
    errdefer out.deinitOwnedWithoutUnmap();

    if (opts.verify_tensor_sha256) try out.verifyAllTensorSha256();
    if (opts.verify_pad_and_sign_bits) try out.verifyAllPadAndSignBits();

    return out;
}

// ---------------------------------------------------------------------------
// Normative FORMAT.md §6.8 Test Vectors + Container/Conformance Unit Tests
// ---------------------------------------------------------------------------

fn xorshift32Words(comptime N: usize) [N]u32 {
    var x: u32 = 0x12345678;
    var out: [N]u32 = undefined;
    for (0..N) |i| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        out[i] = x;
    }
    return out;
}

fn ringSumAndCheck(q: []const u8) struct { sum: u32, check: u32 } {
    var sum: u32 = 0;
    var check: u32 = 0;
    for (q, 0..) |v, p| {
        sum +%= v;
        check +%= @as(u32, @intCast(p + 1)) *% @as(u32, v);
    }
    return .{ .sum = sum, .check = check };
}

fn checkVectorTile(
    code: CodeType,
    unit_bits: u32,
    srow_bits: u16,
    expected_q64: []const u8,
    expected_sum: u32,
    expected_check: u32,
    expected_w8: *const [8]u32,
) !void {
    const words_all = xorshift32Words(48);
    const w = words_all[0..code.spec().w];
    var q: [256]u8 = undefined;
    try decodeTile(code, w, &q);
    try std.testing.expectEqualSlices(u8, expected_q64, q[0..64]);
    const sc = ringSumAndCheck(&q);
    try std.testing.expectEqual(expected_sum, sc.sum);
    try std.testing.expectEqual(expected_check, sc.check);

    const unit: f32 = @bitCast(unit_bits);
    for (0..8) |i| {
        const wf = packedWeightF32(code, q[i], unit, srow_bits);
        const wb: u32 = @bitCast(wf);
        try std.testing.expectEqual(expected_w8[i], wb);
    }
}

fn checkVectorRing(
    code: CodeType,
    nvals: usize,
    words: []const u32,
    expected_prefix: []const u8,
    expected_sum: u32,
    expected_check: u32,
) !void {
    try std.testing.expect(checkPadBits(code, words, nvals));
    var q_buf: [256]u8 = undefined;
    const q = q_buf[0..nvals];
    try decodeRing(code, words, q);
    try std.testing.expectEqualSlices(u8, expected_prefix, q[0..expected_prefix.len]);
    const sc = ringSumAndCheck(q);
    try std.testing.expectEqual(expected_sum, sc.sum);
    try std.testing.expectEqual(expected_check, sc.check);
}

test "FITQ §6.8 full 256-value tile vectors (t2, t2p5, t3, t3p5, t4, t5, t6)" {
    try checkVectorTile(.t2, 0x3C99E99B, 0x3555, &.{
        18, 167, 117, 147, 24, 207, 108, 84, 92, 96, 125, 129, 82, 183, 223, 66,
        54, 76, 73, 41, 142, 204, 104, 135, 168, 135, 16, 89, 222, 27, 166, 134,
        120, 120, 85, 160, 32, 40, 111, 57, 120, 105, 44, 59, 184, 162, 184, 105,
        174, 0, 65, 115, 102, 133, 77, 121, 176, 99, 91, 170, 56, 9, 66, 40,
    }, 32953, 0x0043D88E, &.{
        0xBF2DADD8, 0x3E824B99, 0xBD6FEDC0, 0x3E045C8C, 0xBF240FD8, 0x3F014321, 0xBDEB5EDD, 0xBE87C7B6,
    });

    try checkVectorTile(.t2p5, 0x3CA84241, 0x3555, &.{
        148, 86, 115, 106, 90, 81, 219, 165, 106, 71, 83, 228, 130, 106, 159, 126,
        120, 112, 72, 65, 108, 16, 148, 83, 84, 174, 128, 106, 32, 195, 98, 79,
        170, 143, 121, 73, 72, 104, 148, 220, 112, 229, 148, 222, 128, 116, 104, 124,
        206, 62, 121, 104, 54, 80, 63, 122, 66, 0, 246, 183, 104, 105, 100, 44,
    }, 31815, 0x003F11F1, &.{
        0x3E17B545, 0xBE8D6D5D, 0xBD9F2EBE, 0xBE0EAC46, 0xBE7ED16F, 0xBE9EF32B, 0x3F22568A, 0x3E876E60,
    });

    try checkVectorTile(.t3, 0x3CAB35F1, 0x3555, &.{
        246, 172, 230, 149, 124, 140, 148, 104, 18, 62, 26, 238, 182, 120, 57, 90,
        204, 109, 185, 117, 72, 174, 144, 199, 214, 54, 122, 117, 184, 162, 184, 105,
        162, 150, 128, 88, 112, 183, 35, 139, 206, 122, 24, 166, 84, 183, 206, 126,
        72, 211, 110, 115, 58, 118, 135, 102, 148, 156, 155, 117, 90, 60, 165, 180,
    }, 33981, 0x0040FF36, &.{
        0x3F5553CD, 0x3EA2C4EE, 0x3F38CC96, 0x3E21806D, 0xBC8664F3, 0x3DC2A06B, 0x3E1A5E9F, 0xBE1F70A7,
    });

    try checkVectorTile(.t3p5, 0x3E14F4B8, 0x3555, &.{
        6, 14, 24, 21, 13, 13, 39, 31, 21, 26, 26, 18, 26, 27, 29, 20,
        19, 25, 33, 13, 21, 31, 15, 29, 20, 23, 26, 20, 8, 20, 21, 25,
        29, 17, 21, 28, 26, 39, 20, 27, 21, 17, 13, 9, 33, 21, 13, 19,
        21, 17, 24, 20, 24, 31, 24, 27, 16, 15, 25, 27, 28, 22, 22, 16,
    }, 5395, 0x000A6906, &.{
        0xBF3A2642, 0xBEADBD4F, 0x3E14EB69, 0x00000000, 0xBEC68F36, 0xBEC68F36, 0x3F5F611D, 0x3EF83304,
    });

    try checkVectorTile(.t4, 0x3DF62ACF, 0x3555, &.{
        32, 31, 20, 36, 16, 31, 45, 43, 21, 28, 22, 14, 34, 26, 31, 39,
        36, 29, 31, 33, 37, 17, 30, 40, 17, 39, 31, 23, 26, 39, 26, 25,
        25, 39, 42, 34, 14, 12, 24, 22, 22, 26, 25, 23, 48, 36, 36, 47,
        17, 25, 20, 27, 18, 30, 11, 20, 31, 52, 29, 33, 36, 39, 31, 13,
    }, 7444, 0x000E8E63, &.{
        0x3E0F8FFF, 0x3DCD16DA, 0xBEAE536D, 0x3E99D124, 0xBF002E49, 0x3DCD16DA, 0x3F2932DA, 0x3F14B092,
    });

    try checkVectorTile(.t5, 0x3D073D59, 0x3555, &.{
        110, 134, 108, 163, 78, 108, 139, 131, 103, 133, 102, 98, 125, 116, 113, 143,
        135, 89, 106, 149, 107, 68, 88, 140, 66, 131, 122, 109, 121, 159, 121, 101,
        112, 122, 164, 88, 38, 97, 96, 72, 137, 146, 128, 95, 193, 161, 110, 175,
        110, 96, 101, 122, 105, 137, 56, 115, 122, 181, 165, 139, 119, 129, 118, 78,
    }, 29464, 0x00395CEA, &.{
        0xBD4ACF58, 0x3E5BB5F4, 0xBD92794E, 0x3F089D72, 0xBECDA073, 0xBD92794E, 0x3E8A05FF, 0x3E39E8BB,
    });

    try checkVectorTile(.t6, 0x3D16A4F8, 0x3555, &.{
        102, 110, 116, 167, 91, 120, 156, 160, 107, 121, 118, 98, 131, 118, 119, 150,
        155, 77, 98, 121, 136, 92, 124, 154, 64, 154, 120, 60, 99, 169, 108, 64,
        129, 150, 148, 127, 57, 81, 111, 78, 130, 140, 109, 90, 153, 133, 138, 182,
        104, 113, 113, 135, 56, 94, 73, 86, 111, 187, 149, 177, 118, 138, 88, 72,
    }, 29236, 0x0038D490, &.{
        0xBE03C81C, 0xBCFB0341, 0x3D2FB57B, 0x3F2B009E, 0xBE86EB59, 0x3DBC4270, 0x3F087CF8, 0x3F1509EF,
    });
}

test "FITQ §6.8 short ring 160 & ring 32 vectors (12 vectors) + all-zero invariant" {
    const words_all = xorshift32Words(48);

    try checkVectorRing(.t2p5, 160, &.{
        0xF41BFF65, 0xF514495E, 0xFBC95F61, 0xD487F913, 0x5F1414E1, 0x6C831E85, 0xE5249CAC, 0xA095D974,
        0x6CD1C189, 0xC8F9B4D9, 0x323F96E8, 0xDCBC25B9, 0x596E0000,
    }, &.{
        48, 91, 215, 128, 182, 173, 77, 129, 26, 220, 116, 159, 98, 81, 159, 51,
        222, 171, 126, 67, 106, 127, 127, 9, 196, 120, 94, 152, 106, 164, 175, 126,
        142, 120, 135, 54, 114, 98, 126, 135, 98, 97, 63, 133, 90, 229, 123, 158,
        62, 78, 133, 89, 130, 81, 65, 165, 202, 106, 81, 142, 162, 66, 185, 140,
    }, 20388, 0x00199276);

    try checkVectorRing(.t2p5, 32, &.{ 0x87985AA5, 0x155B24A3, 0x48200000 }, &.{
        148, 166, 115, 121, 90, 81, 155, 79, 106, 71, 83, 228, 130, 106, 159, 126,
        120, 112, 72, 65, 108, 16, 148, 83, 84, 174, 128, 106, 32, 195, 98, 79,
    }, 3584, 0x0000DE96);

    try checkVectorRing(.t3, 160, &.{
        0xECDB3505, 0xC501D738, 0x0333B1AB, 0xD5DB8E28, 0x27C558C7, 0x17622B89, 0x10777280, 0x3AC6BFF3,
        0x4A2D848F, 0xAD3F23F1, 0x6165CD71, 0xC1BBA394, 0x0CE65770, 0x070EBAF4, 0xDA5A095C,
    }, &.{
        62, 137, 138, 56, 138, 92, 110, 153, 96, 71, 164, 148, 194, 205, 96, 97,
        138, 122, 145, 156, 54, 18, 177, 221, 126, 189, 104, 203, 198, 156, 68, 183,
        174, 154, 120, 161, 116, 99, 114, 50, 132, 107, 96, 72, 114, 36, 51, 71,
        88, 126, 187, 141, 142, 144, 220, 159, 36, 191, 81, 41, 170, 93, 79, 43,
    }, 20040, 0x0018BCCD);

    try checkVectorRing(.t3, 32, words_all[0..3], &.{
        246, 124, 135, 107, 124, 140, 148, 190, 18, 62, 26, 238, 182, 120, 57, 90,
        204, 109, 185, 117, 72, 174, 144, 199, 214, 54, 122, 117, 184, 162, 184, 105,
    }, 4353, 0x00011CC9);

    try checkVectorRing(.t3p5, 160, &.{
        0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5180000,
        0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
        0xCD8C4692, 0xEE9AA39D,
    }, &.{
        18, 27, 15, 23, 17, 9, 14, 2, 21, 26, 34, 17, 26, 27, 25, 20,
        19, 29, 33, 17, 17, 31, 11, 33, 20, 15, 30, 20, 8, 12, 25, 25,
        21, 13, 25, 32, 30, 39, 28, 23, 33, 29, 25, 17, 33, 9, 9, 15,
        17, 17, 28, 20, 24, 23, 28, 35, 20, 15, 21, 15, 36, 14, 10, 8,
    }, 3394, 0x00042672);

    try checkVectorRing(.t3p5, 32, &.{ 0x87985AA5, 0x155B0000, 0x4820F4C4, 0x81B3AC98 }, &.{
        10, 14, 5, 20, 17, 14, 4, 33, 13, 30, 12, 10, 30, 35, 21, 12,
        15, 17, 41, 13, 25, 35, 11, 25, 20, 23, 30, 8, 16, 16, 25, 33,
    }, 633, 0x00002C29);

    try checkVectorRing(.t4, 160, words_all[0..20], &.{
        24, 19, 34, 17, 24, 39, 41, 35, 29, 40, 34, 30, 38, 22, 31, 31,
        32, 21, 35, 33, 33, 21, 34, 40, 25, 39, 27, 15, 30, 31, 18, 17,
        21, 27, 42, 22, 6, 16, 36, 30, 30, 34, 37, 27, 44, 32, 32, 47,
        21, 25, 24, 31, 18, 30, 11, 24, 31, 48, 37, 45, 28, 39, 23, 9,
    }, 4656, 0x0005B47D);

    try checkVectorRing(.t4, 32, words_all[0..4], &.{
        24, 12, 13, 37, 20, 31, 35, 26, 17, 40, 30, 21, 38, 34, 23, 31,
        32, 17, 35, 29, 33, 29, 22, 28, 17, 39, 39, 15, 26, 39, 26, 21,
    }, 879, 0x000039F6);

    try checkVectorRing(.t5, 160, words_all[0..25], &.{
        96, 95, 137, 59, 113, 157, 165, 143, 68, 147, 137, 130, 153, 116, 99, 115,
        128, 96, 134, 128, 128, 96, 137, 161, 101, 124, 122, 95, 107, 138, 100, 94,
        119, 122, 171, 123, 38, 83, 124, 114, 130, 146, 142, 88, 144, 119, 96, 147,
        75, 103, 94, 150, 91, 123, 49, 122, 136, 209, 151, 132, 133, 143, 125, 85,
    }, 18894, 0x00173B1B);

    try checkVectorRing(.t5, 32, words_all[0..5], &.{
        124, 76, 52, 148, 64, 150, 168, 79, 68, 140, 109, 91, 125, 123, 134, 108,
        128, 117, 106, 100, 107, 68, 137, 154, 73, 145, 108, 67, 107, 131, 79, 73,
    }, 3459, 0x0000DCD3);

    try checkVectorRing(.t6, 160, words_all[0..30], &.{
        120, 99, 133, 79, 109, 117, 149, 126, 92, 127, 133, 130, 149, 94, 92, 120,
        128, 80, 134, 136, 130, 86, 121, 157, 67, 154, 123, 75, 75, 166, 90, 61,
        102, 150, 154, 124, 60, 84, 132, 96, 115, 143, 130, 78, 162, 142, 135, 185,
        74, 86, 116, 147, 83, 100, 52, 116, 147, 169, 146, 174, 139, 138, 103, 78,
    }, 18658, 0x0016F249);

    try checkVectorRing(.t6, 32, words_all[0..6], &.{
        108, 60, 52, 172, 100, 153, 146, 84, 92, 148, 97, 87, 131, 118, 125, 132,
        152, 89, 122, 100, 124, 68, 97, 133, 91, 130, 132, 87, 84, 166, 102, 58,
    }, 3540, 0x0000E2CD);

    // All-zero invariant + non-zero pad bit rejection
    const zero_words: [48]u32 = @splat(0);
    var zero_q: [256]u8 = undefined;
    for (CODE_SPECS) |spec| {
        try decodeTile(spec.id, zero_words[0..spec.w], &zero_q);
        for (zero_q) |qv| try std.testing.expectEqual(@as(u8, 0), qv);
    }
    try std.testing.expect(!checkPadBits(.t2p5, &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 }, 160));
    try std.testing.expect(!checkPadBits(.t3p5, &.{ 0, 1, 0, 0 }, 32));
}

pub fn buildSignedTestFitqBytes(
    allocator: std.mem.Allocator,
    tensors_json: []const u8,
    tensor_sha256_json: []const u8,
    snapshot: []const u8,
    extra_meta: []const u8,
    payload: []const u8,
) ![]u8 {
    var wsha_h = std.crypto.hash.sha2.Sha256.init(.{});
    wsha_h.update("{\"tensor_sha256\":");
    wsha_h.update(tensor_sha256_json);
    wsha_h.update(",\"tensors\":");
    wsha_h.update(tensors_json);
    wsha_h.update("}");
    var wsha_dig: [32]u8 = undefined;
    wsha_h.final(&wsha_dig);
    const wsha_hex = std.fmt.bytesToHex(wsha_dig, .lower);

    const names_json = "{\"embedding\":\"model.embed.weight\",\"experts\":\"mlp.experts\",\"head\":\"lm_head.weight\",\"layers\":\"model.layers.\"}";
    const zeros64: [64]u8 = @splat('0');
    const pre_sig = try std.fmt.allocPrint(
        allocator,
        "{{\"format\":\"FITQ\",\"meta\":{{{s}\"names\":{s},\"signature\":\"{s}\",\"snapshot\":\"{s}\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{s},\"version\":1}}",
        .{ extra_meta, names_json, zeros64[0..], snapshot, tensor_sha256_json, wsha_hex, tensors_json },
    );
    defer allocator.free(pre_sig);

    var sig_dig: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(pre_sig, &sig_dig, .{});
    const sig_hex = std.fmt.bytesToHex(sig_dig, .lower);

    const sig_needle = "\"signature\":\"" ++ zeros64 ++ "\"";
    const sig_pos = std.mem.indexOf(u8, pre_sig, sig_needle).?;
    const hdr_json = try allocator.dupe(u8, pre_sig);
    defer allocator.free(hdr_json);
    @memcpy(hdr_json[sig_pos + "\"signature\":\"".len ..][0..64], &sig_hex);

    const total_hdr_aligned = align64(HEADER_PREAMBLE_BYTES + hdr_json.len);
    const hlen = total_hdr_aligned - HEADER_PREAMBLE_BYTES;
    const out = try allocator.alloc(u8, total_hdr_aligned + payload.len);
    @memset(out, ' ');
    @memcpy(out[0..4], &FORMAT_MAGIC);
    std.mem.writeInt(u32, out[4..8], CONTAINER_VERSION_1, .little);
    std.mem.writeInt(u64, out[8..16], @intCast(hlen), .little);
    @memcpy(out[HEADER_PREAMBLE_BYTES .. HEADER_PREAMBLE_BYTES + hdr_json.len], hdr_json);
    @memcpy(out[total_hdr_aligned..], payload);
    return out;
}

test "FITQ container v1.0 roundtrip, 1.x unknown record handling, and v2 rejection" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    // 16x16 t4 tile (all zero -> q = 0), rot_in=1, rot_out=1, exact F16 norm [16].
    const t4_bytes: usize = 32 * 4;
    const srow_bytes: usize = 16 * 2;
    const norm_bytes: usize = 16 * 2;
    const future_bytes: usize = 8;

    const p0: usize = 0; // norm [0, 32)
    const p1: usize = align64(p0 + norm_bytes); // s_row [64, 96)
    const p2: usize = align64(p1 + srow_bytes); // streams [128, 256)
    const p3: usize = align64(p2 + t4_bytes); // future unknown [256, 264)
    const payload = try alloc.alloc(u8, p3 + future_bytes);
    defer alloc.free(payload);
    @memset(payload, 0);
    for (0..16) |i| {
        std.mem.writeInt(u16, payload[p0 + i * 2 ..][0..2], 0x3C00, .little); // 1.0 fp16
        std.mem.writeInt(u16, payload[p1 + i * 2 ..][0..2], 0x3C00, .little); // 1.0 fp16
    }

    var d_norm: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload[p0 .. p0 + norm_bytes], &d_norm, .{});
    var h_proj = std.crypto.hash.sha2.Sha256.init(.{});
    h_proj.update(payload[p1 .. p1 + srow_bytes]);
    h_proj.update(payload[p2 .. p2 + t4_bytes]);
    var d_proj: [32]u8 = undefined;
    h_proj.final(&d_proj);
    var d_fut: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload[p3 .. p3 + future_bytes], &d_fut, .{});

    const tsha_json = try std.fmt.allocPrint(
        alloc,
        "{{\"future.x\":\"{s}\",\"model.layers.0.norm.weight\":\"{s}\",\"model.layers.0.proj.weight\":\"{s}\"}}",
        .{
            std.fmt.bytesToHex(d_fut, .lower),
            std.fmt.bytesToHex(d_norm, .lower),
            std.fmt.bytesToHex(d_proj, .lower),
        },
    );
    defer alloc.free(tsha_json);

    const tensors_json = try std.fmt.allocPrint(
        alloc,
        "{{\"future.x\":{{\"kind\":\"future_kind\",\"layer\":-1,\"parts\":{{\"data\":[{d},{d}]}},\"role\":\"other\",\"shape\":[2]}}," ++
            "\"model.layers.0.norm.weight\":{{\"dtype\":\"F16\",\"kind\":\"exact\",\"layer\":0,\"parts\":{{\"data\":[{d},{d}]}},\"role\":\"norms\",\"shape\":[16]}}," ++
            "\"model.layers.0.proj.weight\":{{\"L\":32,\"V\":4,\"centre\":28.5,\"code\":\"t4\",\"effort\":\"e=1\",\"kS\":16,\"kind\":\"packed\",\"layer\":0,\"parts\":{{\"s_row\":[{d},{d}],\"streams\":[{d},{d}]}},\"role\":\"attn\",\"rot_in\":1,\"rot_out\":1,\"shape\":[16,16],\"sign_in\":null,\"unit\":0.125}}}}",
        .{ p3, future_bytes, p0, norm_bytes, p1, srow_bytes, p2, t4_bytes },
    );
    defer alloc.free(tensors_json);

    const fitq_bytes = try buildSignedTestFitqBytes(alloc, tensors_json, tsha_json, "1.1", "\"future_meta\":1,", payload);
    defer alloc.free(fitq_bytes);

    const tmp_path = "/tmp/hix2_test_fitq_v1x.fitq";
    {
        const f = try std.Io.Dir.createFileAbsolute(io, tmp_path, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, fitq_bytes);
    }
    defer std.Io.Dir.deleteFileAbsolute(io, tmp_path) catch {};

    var ff = try FitqFile.open(alloc, io, tmp_path, .{
        .verify_part_gaps = true,
        .verify_tensor_sha256 = true,
        .verify_pad_and_sign_bits = true,
    });
    defer ff.deinit();

    // Unknown 1.x record is checked for layout/sha256, marked unknown, and refused if requested.
    const fut_rec = ff.getRecord("future.x").?;
    try std.testing.expect(fut_rec.is_unknown);
    try std.testing.expectError(error.UnknownFitqRecord, ff.requireRecord("future.x"));

    // Known records decode cleanly.
    const norm_f32 = try ff.decodeExactToF32(alloc, "model.layers.0.norm.weight");
    defer alloc.free(norm_f32);
    try std.testing.expectEqual(@as(usize, 16), norm_f32.len);
    try std.testing.expectEqual(@as(f32, 1.0), norm_f32[0]);

    const mat_f32 = try ff.decodeMatrixToF32(alloc, "model.layers.0.proj.weight");
    defer alloc.free(mat_f32);
    try std.testing.expectEqual(@as(usize, 256), mat_f32.len);
    // q=0, centre=28.5, unit=0.125, s_row=1.0 -> -28.5 * 0.125 = -3.5625
    try std.testing.expectEqual(@as(f32, -3.5625), mat_f32[0]);

    // Verify rot_in=8192 (e.g. Qwen4 hc_down 4*2048) is accepted by default OpenOptions and CPU unrotateMatrixF32.
    {
        var w_rot: [8192]f32 = @splat(0.0);
        w_rot[0] = 90.50966799187809; // sqrt(8192)
        var w_out: [8192]f32 = undefined;
        try unrotateMatrixF32(alloc, &w_rot, 1, 8192, 8192, null, 1, null, &w_out);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), w_out[0], 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), w_out[8191], 1e-4);

        const default_opts: OpenOptions = .{};
        try std.testing.expect(default_opts.max_rot_in >= 8192);
    }

    // Container version 2 must hit version dispatch hook and return UnsupportedFitqVersion.
    const v2_path = "/tmp/hix2_test_fitq_v2.fitq";
    {
        const v2_bytes = try alloc.dupe(u8, fitq_bytes);
        defer alloc.free(v2_bytes);
        std.mem.writeInt(u32, v2_bytes[4..8], 2, .little);
        const f = try std.Io.Dir.createFileAbsolute(io, v2_path, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, v2_bytes);
    }
    defer std.Io.Dir.deleteFileAbsolute(io, v2_path) catch {};
    try std.testing.expectError(error.UnsupportedFitqVersion, FitqFile.open(alloc, io, v2_path, .{}));

    // Corrupted payload byte must fail verify_tensor_sha256 cleanly without double-free or double-munmap.
    const bad_sha_path = "/tmp/hix2_test_fitq_badsha.fitq";
    {
        const bad_bytes = try alloc.dupe(u8, fitq_bytes);
        defer alloc.free(bad_bytes);
        bad_bytes[bad_bytes.len - 1] ^= 0xFF;
        const f = try std.Io.Dir.createFileAbsolute(io, bad_sha_path, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, bad_bytes);
    }
    defer std.Io.Dir.deleteFileAbsolute(io, bad_sha_path) catch {};
    try std.testing.expectError(error.FitqTensorSha256Mismatch, FitqFile.open(alloc, io, bad_sha_path, .{
        .verify_signature = false,
        .verify_weights_sha256 = false,
        .verify_tensor_sha256 = true,
    }));
}

test "FITQ JSON scanner depth guard and exact meta.model.config extraction" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    // Nesting exceeding MAX_JSON_DEPTH must be rejected with error.InvalidFitqJson.
    var deep = std.ArrayList(u8).empty;
    defer deep.deinit(alloc);
    try deep.appendSlice(alloc, "{\"signature\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"x\":");
    for (0..MAX_JSON_DEPTH + 4) |_| try deep.append(alloc, '[');
    try deep.append(alloc, '0');
    for (0..MAX_JSON_DEPTH + 4) |_| try deep.append(alloc, ']');
    try deep.append(alloc, '}');
    try std.testing.expectError(error.InvalidFitqJson, scanHeaderAndExtractSpans(alloc, deep.items));

    // Decoy `"config":{...}` outside `meta.model` must be ignored; real `meta.model.config` extracted.
    const norm_bytes: usize = 16 * 2;
    const payload = try alloc.alloc(u8, norm_bytes);
    defer alloc.free(payload);
    @memset(payload, 0);
    var d_norm: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &d_norm, .{});
    const tsha_json = try std.fmt.allocPrint(alloc, "{{\"model.layers.0.norm.weight\":\"{s}\"}}", .{std.fmt.bytesToHex(d_norm, .lower)});
    defer alloc.free(tsha_json);
    const tensors_json = try std.fmt.allocPrint(
        alloc,
        "{{\"model.layers.0.norm.weight\":{{\"dtype\":\"F16\",\"kind\":\"exact\",\"layer\":0,\"parts\":{{\"data\":[0,{d}]}},\"role\":\"norms\",\"shape\":[16],\"config\":{{\"hidden_size\":1}}}}}}",
        .{norm_bytes},
    );
    defer alloc.free(tensors_json);
    const extra_meta = "\"model\":{\"model_type\":\"qwen3_next\",\"config\":{\"hidden_size\":2048}},";
    const fitq_bytes = try buildSignedTestFitqBytes(alloc, tensors_json, tsha_json, "1.0", extra_meta, payload);
    defer alloc.free(fitq_bytes);

    const cfg_path = "/tmp/hix2_test_fitq_cfg_span.fitq";
    {
        const f = try std.Io.Dir.createFileAbsolute(io, cfg_path, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, fitq_bytes);
    }
    defer std.Io.Dir.deleteFileAbsolute(io, cfg_path) catch {};

    var ff = try FitqFile.open(alloc, io, cfg_path, .{ .verify_tensor_sha256 = true });
    defer ff.deinit();
    try std.testing.expect(ff.model_config_json != null);
    try std.testing.expectEqualStrings("{\"hidden_size\":2048}", ff.model_config_json.?);

    // Standalone drafter.fitq stores config under `meta.drafter.source.config`.
    const df_extra =
        "\"drafter\":{\"target\":{\"model_type\":\"muse_glimmer\",\"config_sha256\":\"" ++
        "0000000000000000000000000000000000000000000000000000000000000000\"},\"source\":{\"config\":{\"dflash_config\":{\"block_size\":16}}}},";
    const df_bytes = try buildSignedTestFitqBytes(alloc, tensors_json, tsha_json, "1.0", df_extra, payload);
    defer alloc.free(df_bytes);
    const df_path = "/tmp/hix2_test_fitq_drafter_cfg_span.fitq";
    {
        const f = try std.Io.Dir.createFileAbsolute(io, df_path, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, df_bytes);
    }
    defer std.Io.Dir.deleteFileAbsolute(io, df_path) catch {};

    var ff_df = try FitqFile.open(alloc, io, df_path, .{ .verify_tensor_sha256 = true });
    defer ff_df.deinit();
    try std.testing.expect(ff_df.model_config_json != null);
    try std.testing.expectEqualStrings("{\"dflash_config\":{\"block_size\":16}}", ff_df.model_config_json.?);
}
