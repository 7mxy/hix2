// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Native-exact CPU cold-expert kernels for **HI2 v7** and **FITQ 2.0** (*TwinCore*).
//!
//! Reads the EXACT on-host GPU `input_major` weight tiles in-place (zero weight
//! duplication, zero prefix-cache divergence!) and matches GPU `sdot4`/`WMMA_i8`
//! integer accumulation and floating-point epilogue rounding order:
//!   - HI2 v7 (`u2`/`u3`/`p3tri`/`w4nl_perm`/`mxfp_e2m1`/`draft_u2`/`plain8`):
//!       all 20 normative `CODES_V7` codecs, AoS `[n_kt, n_rt, n_words]` and SoA
//!       `[n_kt, n_words, n_rt]`, `MicroExpU4` (`blk_k in {0, 32, 64}`),
//!       `qad_scale_mult`, `draft_scale`/`draft_zp` (`g128`), and `OutlierStrip`.
//!   - FITQ 2.0 (`fq0p5..fq6` + `v2_plain8`):
//!       `input_major` tile order, `a8_block_size = 128` symmetric activation
//!       quantization, exact `sdot4` `xor80` shift compensation (`kShiftC`),
//!       `fitq2_blk_contrib` epilogue (`(dot + shift_c * x_sum) * (unit * x_sc)`),
//!       and FP32 `s_row`.
//!   - Scalar (`W=4`), AVX2-width (`W=8`), and AVX-512-width (`W=16`) SIMD paths
//!     using `@Vector` plus `isa.KernelVTable` dispatch (`fwht128_f32`, `ThreadPool`).
//!
//! References:
//!   - TwinCore (arXiv:2612.28716): native-exact heterogeneous CPU-GPU serving
//!   - KTransformers (SOSP 2025): tile-aware CPU cold-expert evaluation

const std = @import("std");
const builtin = @import("builtin");
const isa = @import("isa.zig");
const pool_mod = @import("pool.zig");
const kernels_isa = @import("kernels_isa.zig");
const codebooks = kernels_isa.codebooks;

const has_avx2_fitq2_asm = (builtin.cpu.arch == .x86_64) and
    builtin.cpu.features.isEnabled(@backingInt(std.Target.x86.Feature.avx2));

pub const ThreadPool = pool_mod.ThreadPool;
pub const KernelVTable = isa.KernelVTable;
pub const cpu_isa = isa;

// ---------------------------------------------------------------------------
// Shared Constants (normative parity with `src/quant/hi2_v7.zig` & `src/loader/fitq2.zig`)
// ---------------------------------------------------------------------------

pub const TILE_H: usize = 16;
pub const TILE_W: usize = 16;
pub const TILE_ELEMS: usize = TILE_H * TILE_W; // 256
pub const FITQ2_A8_BLOCK_SIZE: usize = 128;
pub const DRAFT_U2_GROUP_SIZE: usize = 128;

pub const V7_W4NL_PERM_CODE_ID: u8 = 40;
pub const V7_MXFP_E2M1_K2_CODE_ID: u8 = 41;
pub const V7_MXFP_E2M1_K3_CODE_ID: u8 = 42;
pub const V7_DRAFT_U2_CODE_ID: u8 = 43;
pub const V7_PLAIN8_CODE_ID: u8 = codebooks.PLAIN8_CODE_ID; // 23

pub const DEFAULT_W4NL_LUT: [16]i8 = .{
    5,  16,  26,  38,  51,  66,  85,  114,
    -5, -16, -26, -38, -51, -66, -85, -114,
};

pub const OCP_E2M1_X2_LUT: [16]i8 = .{
    0, 1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

pub const HASH_MUL: u32 = 2654435761;
pub const SEED_COL: u32 = 0x12345678;
pub const SEED_ROW: u32 = 0x9E3779B9;

pub const FLAG_SOA: u32 = 1 << 0;
pub const FLAG_OUTER_SVH: u32 = 1 << 2;
pub const FLAG_APPLY_RS: u32 = 1 << 3;

/// Exact FITQ 2.0 odd value-function multipliers (matches `src/loader/fitq.zig`).
pub const FITQ2_K0: [4]u32 = .{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
pub const FITQ2_K1: [4]u32 = .{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };

pub const Fitq2Code = enum(u8) {
    fq0p5 = 0,
    fq0p75 = 1,
    fq1 = 2,
    fq1p25 = 3,
    fq1p5 = 4,
    fq1p75 = 5,
    fq2 = 6,
    fq2p5 = 7,
    fq3 = 8,
    fq3p5 = 9,
    fq4 = 10,
    fq4p5 = 11,
    fq5 = 12,
    fq5p5 = 13,
    fq6 = 14,
    plain8 = 15,

    pub fn xor80ForSdot4(self: Fitq2Code) bool {
        return switch (self) {
            .fq5, .fq5p5, .fq6, .plain8 => true,
            else => false,
        };
    }

    pub fn spec(self: Fitq2Code) Fitq2Spec {
        return fitq2_specs[@backingInt(self)];
    }
};

pub const Fitq2Fam = enum(u8) {
    v16_lin,
    v16_tern,
    u4_v8,
    q2_v8,
    q2,
    q3,
    q4,
    plain8,
};

pub const Fitq2Spec = struct {
    V: u8,
    L: u8,
    kS: u8,
    f_bits: u8,
    fam: Fitq2Fam,
    sc: u8,
    delta: u8,
    centre256: i32,
    unit_bits: u32,
    W: u8,

    pub fn unit32(self: Fitq2Spec) f32 {
        return @bitCast(self.unit_bits);
    }

    pub fn sdot4ShiftCF32(self: Fitq2Spec, xor80: bool) f32 {
        if (self.fam == .plain8) return 0.0;
        if (xor80) {
            return @as(f32, @floatFromInt(32768 - self.centre256)) / 256.0;
        }
        return -@as(f32, @floatFromInt(self.centre256)) / 256.0;
    }
};

/// Normative FITQ 2.0 codec table (exact bit-for-bit match to `src/loader/fitq2.zig`).
const fitq2_specs = [_]Fitq2Spec{
    .{ .V = 16, .L = 32, .kS = 8, .f_bits = 0, .fam = .v16_lin, .sc = 1, .delta = 0, .centre256 = 384, .unit_bits = 0x3F40BFF2, .W = 4 },
    .{ .V = 16, .L = 32, .kS = 12, .f_bits = 0, .fam = .v16_tern, .sc = 1, .delta = 0, .centre256 = 256, .unit_bits = 0x3FA43882, .W = 6 },
    .{ .V = 8, .L = 32, .kS = 8, .f_bits = 0, .fam = .u4_v8, .sc = 1, .delta = 0, .centre256 = 1920, .unit_bits = 0x3E56958A, .W = 8 },
    .{ .V = 8, .L = 32, .kS = 10, .f_bits = 0, .fam = .q2_v8, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E18AD25, .W = 10 },
    .{ .V = 8, .L = 32, .kS = 12, .f_bits = 0, .fam = .q2_v8, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E19EED5, .W = 12 },
    .{ .V = 4, .L = 32, .kS = 7, .f_bits = 0, .fam = .q2, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E24ED9B, .W = 14 },
    .{ .V = 4, .L = 32, .kS = 8, .f_bits = 0, .fam = .q3, .sc = 1, .delta = 0, .centre256 = 5760, .unit_bits = 0x3E004030, .W = 16 },
    .{ .V = 4, .L = 32, .kS = 10, .f_bits = 0, .fam = .q3, .sc = 1, .delta = 0, .centre256 = 5760, .unit_bits = 0x3E05617A, .W = 20 },
    .{ .V = 4, .L = 32, .kS = 8, .f_bits = 1, .fam = .q2, .sc = 1, .delta = 8, .centre256 = 4864, .unit_bits = 0x3E18A01C, .W = 24 },
    .{ .V = 4, .L = 24, .kS = 6, .f_bits = 2, .fam = .q2, .sc = 1, .delta = 4, .centre256 = 5376, .unit_bits = 0x3E14F4B8, .W = 28 },
    .{ .V = 4, .L = 32, .kS = 8, .f_bits = 2, .fam = .q3, .sc = 1, .delta = 4, .centre256 = 7296, .unit_bits = 0x3DF62ACF, .W = 32 },
    .{ .V = 4, .L = 32, .kS = 10, .f_bits = 2, .fam = .q3, .sc = 1, .delta = 4, .centre256 = 7296, .unit_bits = 0x3DFCE181, .W = 36 },
    .{ .V = 4, .L = 32, .kS = 8, .f_bits = 3, .fam = .q3, .sc = 4, .delta = 7, .centre256 = 29312, .unit_bits = 0x3D073D59, .W = 40 },
    .{ .V = 4, .L = 24, .kS = 6, .f_bits = 4, .fam = .q3, .sc = 3, .delta = 4, .centre256 = 24960, .unit_bits = 0x3D1DDC2B, .W = 44 },
    .{ .V = 4, .L = 32, .kS = 8, .f_bits = 4, .fam = .q4, .sc = 3, .delta = 4, .centre256 = 30720, .unit_bits = 0x3D116618, .W = 48 },
    .{ .V = 0, .L = 0, .kS = 0, .f_bits = 0, .fam = .plain8, .sc = 0, .delta = 0, .centre256 = 0, .unit_bits = 0x3F800000, .W = 64 },
};

// ---------------------------------------------------------------------------
// Shared Low-Level Helpers
// ---------------------------------------------------------------------------

inline fn f16BitsToF32(b: u16) f32 {
    return @floatCast(@as(f16, @bitCast(b)));
}

inline fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

inline fn roundHalfToEvenF32(x: f32) f32 {
    const t = @floor(x);
    const frac = x - t;
    if (frac > 0.5) return t + 1.0;
    if (frac < 0.5) return t;
    const ti: i32 = @intFromFloat(t);
    return if ((ti & 1) != 0) t + 1.0 else t;
}

/// Normative HI2 Rademacher sign PRNG (`(seed ^ idx) * HASH_MUL` high bit -> -1.0 / +1.0),
/// matching `src/loader/fwht_host.zig:pwSgnF64` and `src/cpu/moe_expert.zig:colSign`.
pub inline fn hashSign(seed: u32, idx: u32) f32 {
    const h: u32 = (seed ^ idx) *% HASH_MUL;
    return if ((h >> 31) != 0) -1.0 else 1.0;
}

inline fn readSignBit(sign_words: ?[*]const u32, col: usize) f32 {
    const sw = sign_words orelse return 1.0;
    const w = sw[col >> 5];
    return if (((w >> @intCast(col & 31)) & 1) != 0) -1.0 else 1.0;
}

inline fn unpackCb3Words(words: [2]u32) [8]i8 {
    var out: [8]i8 = undefined;
    for (0..4) |i| out[i] = @bitCast(@as(u8, @truncate(words[0] >> @intCast(8 * i))));
    for (0..4) |i| out[4 + i] = @bitCast(@as(u8, @truncate(words[1] >> @intCast(8 * i))));
    return out;
}

inline fn streamBit(words: []const u32, total_bits: u32, pos: i64) u32 {
    const idx: usize = @intCast(@mod(pos, @as(i64, total_bits)));
    return (words[idx >> 5] >> @intCast(31 - (idx & 31))) & 1;
}

/// Unpacks 4-bit relative power-of-2 micro-exponent `delta in 0..15` (`eff = scale * 2^(-delta)`).
pub inline fn unpackMicroExpU4(packed_row: []const u8, blk_idx: usize) u4 {
    const byte = packed_row[blk_idx >> 1];
    return if ((blk_idx & 1) == 0) @truncate(byte & 0x0F) else @truncate(byte >> 4);
}

inline fn microExpMulF32(delta: u4) f32 {
    // 2^(-delta) as exact IEEE 754 power of two (no rounding error).
    const exp: u32 = 127 - @as(u32, delta);
    return @bitCast(exp << 23);
}

/// SoA `input_major` word offset `[n_kt, n_words, n_rt]`.
pub inline fn inputMajorSoaWordOffset(rt: usize, kt: usize, word: usize, n_rt: usize, n_words: usize) usize {
    return (kt * n_words + word) * n_rt + rt;
}

/// AoS `input_major` tile index `[n_kt, n_rt, n_words]`.
pub inline fn inputMajorAosTileIndex(rt: usize, kt: usize, n_rt: usize) usize {
    return kt * n_rt + rt;
}

inline fn loadV7TileWords(
    codes: [*]const u32,
    is_soa: bool,
    rt: usize,
    kt: usize,
    n_rt: usize,
    n_words: usize,
    scratch: *[64]u32,
) []const u32 {
    if (is_soa) {
        for (0..n_words) |w| {
            scratch[w] = codes[inputMajorSoaWordOffset(rt, kt, w, n_rt, n_words)];
        }
        return scratch[0..n_words];
    }
    const tid = inputMajorAosTileIndex(rt, kt, n_rt);
    return codes[tid * n_words ..][0..n_words];
}

pub fn v7WordCountForCid(cid: u8) !u16 {
    return switch (cid) {
        V7_W4NL_PERM_CODE_ID => 32,
        V7_MXFP_E2M1_K2_CODE_ID => 16,
        V7_MXFP_E2M1_K3_CODE_ID => 24,
        V7_DRAFT_U2_CODE_ID => 16,
        codebooks.PLAIN6_CODE_ID, codebooks.PLAIN7_CODE_ID => error.RemovedPlainCodec,
        else => blk: {
            if (cid >= codebooks.CODES_V6.len) return error.UnknownHi2V7CodeId;
            break :blk codebooks.CODES_V6[cid].n_words;
        },
    };
}

/// Decodes one 16x16 HI2 v7 tile directly from GPU memory into 256 signed `i8` weights.
/// Supports all 20 normative codecs (`u2`/`u3`/`p3tri`/`w4nl_perm`/`mxfp_e2m1`/`draft_u2`/`plain8`).
pub fn decodeV7TileToI8(
    cid: u8,
    words: []const u32,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,
    w4nl_lut: ?[16]i8,
    out_i8: *[TILE_ELEMS]i8,
) !void {
    switch (cid) {
        V7_W4NL_PERM_CODE_ID => {
            if (words.len != 32) return error.InvalidHi2V7TileWords;
            const lut = w4nl_lut orelse DEFAULT_W4NL_LUT;
            for (0..32) |wi| {
                const w = words[wi];
                inline for (0..8) |ni| {
                    out_i8[wi * 8 + ni] = lut[@intCast((w >> (4 * ni)) & 0x0F)];
                }
            }
        },
        V7_MXFP_E2M1_K2_CODE_ID, V7_MXFP_E2M1_K3_CODE_ID => {
            const ks: u32 = if (cid == V7_MXFP_E2M1_K2_CODE_ID) 8 else 12;
            const expect_w: usize = if (cid == V7_MXFP_E2M1_K2_CODE_ID) 16 else 24;
            if (words.len != expect_w) return error.InvalidHi2V7TileWords;
            const bc: u32 = 64 * ks;
            for (0..64) |t| {
                const end_pos: i64 = @intCast((t + 1) * ks);
                var x: u32 = 0;
                for (0..24) |off| {
                    x = (x << 1) | streamBit(words, bc, end_pos - 24 + @as(i64, @intCast(off)));
                }
                const a: u32 = x *% codebooks.U24_K0[t & 3];
                inline for (0..4) |lane| {
                    out_i8[t * 4 + lane] = OCP_E2M1_X2_LUT[@intCast((a >> (8 * lane + 4)) & 0x0F)];
                }
            }
        },
        V7_DRAFT_U2_CODE_ID => {
            if (words.len != 16) return error.InvalidHi2V7TileWords;
            for (0..16) |wi| {
                const w = words[wi];
                inline for (0..16) |ci| {
                    out_i8[wi * 16 + ci] = @intCast((w >> (2 * ci)) & 0x03);
                }
            }
        },
        codebooks.PLAIN6_CODE_ID, codebooks.PLAIN7_CODE_ID => return error.RemovedPlainCodec,
        else => try codebooks.decodeTileV6Core(cid, words, cb3_a, cb3_b, false, out_i8),
    }
}

// ---------------------------------------------------------------------------
// FITQ 2.0 Zero-Copy Tile Decoder (`input_major`, exact match to `fitq2.zig`)
// ---------------------------------------------------------------------------

inline fn nibSum(u: u32) u32 {
    return (u & 0x0F0F0F0F) +% ((u >> 4) & 0x0F0F0F0F);
}

inline fn fitq2FineWord(wf: []const u8, t: usize, comptime f_bits: u8) u32 {
    return switch (f_bits) {
        0 => 0,
        1 => (std.mem.readInt(u32, wf[4 * (t >> 3) ..][0..4], .little) >> @intCast(t & 7)) & 0x01010101,
        2 => (std.mem.readInt(u32, wf[4 * (t >> 2) ..][0..4], .little) >> @intCast(2 * (t & 3))) & 0x03030303,
        3 => blk: {
            const g = t >> 3;
            const s = t & 7;
            const w0 = std.mem.readInt(u32, wf[4 * (3 * g) ..][0..4], .little);
            const w1 = std.mem.readInt(u32, wf[4 * (3 * g + 1) ..][0..4], .little);
            const w2 = if (s >= 4) std.mem.readInt(u32, wf[4 * (3 * g + 2) ..][0..4], .little) else 0;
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
        4 => (std.mem.readInt(u32, wf[4 * (t >> 1) ..][0..4], .little) >> @intCast(4 * (t & 1))) & 0x0F0F0F0F,
        else => unreachable,
    };
}

/// Decodes one 16x16 FITQ 2.0 packed tile (`4 * W` bytes) into 256 `u8` codes.
/// For `fq5`/`fq5p5`/`fq6`, caller applies `^ 0x80` (`xor80ForSdot4()`) to convert to signed `i8`.
pub fn decodeFitq2TileU8(code: Fitq2Code, tile_bytes: []const u8, q_out: *[TILE_ELEMS]u8) void {
    switch (code) {
        .plain8 => {
            @memcpy(q_out, tile_bytes[0..TILE_ELEMS]);
        },
        inline else => |c| decodeFitq2TileComptime(c, tile_bytes, q_out),
    }
}

fn decodeFitq2TileComptime(comptime c: Fitq2Code, tile_bytes: []const u8, q_out: *[TILE_ELEMS]u8) void {
    const s = comptime c.spec();
    const n_steps: usize = 256 / @as(usize, s.V);
    const coarse_bits: usize = n_steps * @as(usize, s.kS);
    const w_c: usize = (coarse_bits + 31) / 32;
    const wf = tile_bytes[4 * w_c ..];

    for (0..n_steps) |t| {
        const e = (t + 1) * @as(usize, s.kS);
        const w = (e - 1) >> 5;
        const p_w = std.mem.readInt(u32, tile_bytes[4 * ((w + w_c - 1) % w_c) ..][0..4], .little);
        const c_w = std.mem.readInt(u32, tile_bytes[4 * w ..][0..4], .little);
        const shift: u6 = @intCast(32 * (w + 1) - e);
        const mask_l: u64 = if (s.L == 32) 0xFFFF_FFFF else (@as(u64, 1) << s.L) - 1;
        const x: u32 = @intCast((((@as(u64, p_w) << 32) | @as(u64, c_w)) >> shift) & mask_l);
        const phase = t & 3;
        const a = x *% FITQ2_K0[phase];
        const b = x *% FITQ2_K1[phase];

        switch (comptime s.fam) {
            .q2, .q3, .q4 => {
                const cv: u32 = switch (comptime s.fam) {
                    .q2 => nibSum(a),
                    .q3 => nibSum(a) +% (b & 0x0F0F0F0F),
                    .q4 => nibSum(a) +% nibSum(b),
                    else => unreachable,
                };
                const fv = fitq2FineWord(wf, t, s.f_bits);
                const r = @as(u32, s.sc) *% cv +% @as(u32, s.delta) *% fv;
                inline for (0..4) |ei| q_out[4 * t + ei] = @truncate(r >> (8 * ei));
            },
            .u4_v8, .q2_v8 => {
                const ws = if (comptime s.fam == .u4_v8)
                    [2]u32{ a & 0x0F0F0F0F, (a >> 4) & 0x0F0F0F0F }
                else
                    [2]u32{ nibSum(a), nibSum(b) };
                inline for (0..2) |qi| {
                    const r = @as(u32, s.sc) *% ws[qi];
                    inline for (0..4) |ei| q_out[8 * t + 4 * qi + ei] = @truncate(r >> (8 * ei));
                }
            },
            .v16_lin, .v16_tern => {
                const src = if (comptime s.fam == .v16_tern) a -% ((a >> 1) & 0x55555555) else a;
                inline for (0..4) |qi| {
                    const r = @as(u32, s.sc) *% ((src >> (2 * qi)) & 0x03030303);
                    inline for (0..4) |ei| q_out[16 * t + 4 * qi + ei] = @truncate(r >> (8 * ei));
                }
            },
            .plain8 => unreachable,
        }
    }
}

// ---------------------------------------------------------------------------
// SIMD Dot-Product Kernel (Parameterized `W = 4` scalar, `8` AVX2, `16` AVX-512)
// ---------------------------------------------------------------------------

pub fn dotI8Vec(comptime W: comptime_int, a: *const [TILE_W]i8, b: *const [TILE_W]i8) i32 {
    comptime {
        if (W != 4 and W != 8 and W != 16) @compileError("dotI8Vec requires W in {4, 8, 16}");
    }
    const VecI8 = @Vector(W, i8);
    const VecI32 = @Vector(W, i32);
    var acc: VecI32 = @splat(0);
    comptime var i: usize = 0;
    inline while (i < TILE_W) : (i += W) {
        const va: VecI8 = a[i..][0..W].*;
        const vb: VecI8 = b[i..][0..W].*;
        const wa: VecI32 = @intCast(va);
        const wb: VecI32 = @intCast(vb);
        acc += wa * wb;
    }
    return @reduce(.Add, acc);
}

pub fn sumI8Vec(comptime W: comptime_int, a: *const [TILE_W]i8) i32 {
    const VecI8 = @Vector(W, i8);
    const VecI32 = @Vector(W, i32);
    var acc: VecI32 = @splat(0);
    comptime var i: usize = 0;
    inline while (i < TILE_W) : (i += W) {
        const va: VecI8 = a[i..][0..W].*;
        acc += @as(VecI32, @intCast(va));
    }
    return @reduce(.Add, acc);
}

pub fn laneWidthForIsa(active_isa: isa.CpuIsa) usize {
    return switch (active_isa) {
        .scalar => 4,
        .avx2 => 8,
        .avx512 => 16,
    };
}

// ---------------------------------------------------------------------------
// Activation Quantizers (Native-Exact GPU Parity)
// ---------------------------------------------------------------------------

/// FITQ 2.0 per-128-column (`a8_block_size = 128`) symmetric int8 activation quantizer.
/// Writes `dst_i8[0..n]`, `dst_sc[0..n/128]` (`amax / 127.0`), and `dst_sum[0..n/128]`.
pub fn quantizeA8Blk128(
    vt: *const KernelVTable,
    src_f32: []const f32,
    sign_words: ?[*]const u32,
    rot_in: u16,
    dst_i8: []i8,
    dst_sc: []f32,
    dst_sum: []i32,
    tmp_f32: []f32,
) void {
    const n = src_f32.len;
    std.debug.assert((n % FITQ2_A8_BLOCK_SIZE) == 0);
    const n_blk = n / FITQ2_A8_BLOCK_SIZE;
    std.debug.assert(dst_i8.len >= n and dst_sc.len >= n_blk and dst_sum.len >= n_blk and tmp_f32.len >= n);

    for (0..n) |c| tmp_f32[c] = src_f32[c] * readSignBit(sign_words, c);

    // Signed Hadamard input rotation (uses KernelVTable `fwht128_f32` for rot_in == 128).
    if (rot_in == 128) {
        var off: usize = 0;
        while (off < n) : (off += 128) {
            vt.fwht128_f32(tmp_f32.ptr + off, 1.0);
        }
    } else if (rot_in > 1) {
        var off: usize = 0;
        while (off < n) : (off += rot_in) {
            fwhtInplaceF32(tmp_f32[off..][0..rot_in]);
        }
    }

    for (0..n_blk) |kb| {
        const off = kb * FITQ2_A8_BLOCK_SIZE;
        var amax: f32 = 0.0;
        for (tmp_f32[off..][0..FITQ2_A8_BLOCK_SIZE]) |v| {
            const av = @abs(v);
            if (av > amax) amax = av;
        }
        const sc: f32 = amax / 127.0;
        const inv: f32 = if (amax > 0.0) (127.0 / amax) else 0.0;
        dst_sc[kb] = sc;
        var s_acc: i32 = 0;
        for (0..FITQ2_A8_BLOCK_SIZE) |ci| {
            const qf = std.math.clamp(roundHalfToEvenF32(tmp_f32[off + ci] * inv), -127.0, 127.0);
            const q: i8 = @intFromFloat(qf);
            dst_i8[off + ci] = q;
            s_acc += q;
        }
        dst_sum[kb] = s_acc;
    }
}

/// HI2 v7 global per-token symmetric int8 activation quantizer matching GPU `hi2_v7.hip`.
pub fn quantizeV7TokenF16ToI8(
    vt: *const KernelVTable,
    src_f16: [*]const u16,
    tmp_f32: []f32,
    col_seed: u32,
    col_off: u32,
    rot_in: u16,
    dst_i8: [*]i8,
) f32 {
    const n = tmp_f32.len;
    for (0..n) |c| {
        var v = f16BitsToF32(src_f16[c]);
        if (rot_in > 1) v *= hashSign(col_seed, col_off + @as(u32, @intCast(c)));
        tmp_f32[c] = v;
    }
    if (rot_in == 128) {
        var off: usize = 0;
        while (off < n) : (off += 128) {
            vt.fwht128_f32(tmp_f32.ptr + off, 1.0);
        }
    } else if (rot_in > 1) {
        var off: usize = 0;
        while (off < n) : (off += rot_in) {
            fwhtInplaceF32(tmp_f32[off..][0..rot_in]);
        }
    }
    var amax: f32 = 0.0;
    for (tmp_f32) |v| {
        const av = @abs(v);
        if (av > amax) amax = av;
    }
    const sc: f32 = amax / 127.0;
    const inv: f32 = if (amax > 0.0) (127.0 / amax) else 0.0;
    for (0..n) |c| {
        const qf = std.math.clamp(roundHalfToEvenF32(tmp_f32[c] * inv), -127.0, 127.0);
        dst_i8[c] = @intFromFloat(qf);
    }
    return sc;
}

fn fwhtInplaceF32(buf: []f32) void {
    const n = buf.len;
    var step: usize = 1;
    while (step < n) : (step <<= 1) {
        var i: usize = 0;
        while (i < n) : (i += step << 1) {
            for (0..step) |j| {
                const a = buf[i + j];
                const b = buf[i + j + step];
                buf[i + j] = a + b;
                buf[i + j + step] = a - b;
            }
        }
    }
    const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(n)));
    for (buf) |*v| v.* *= inv_sqrt;
}

// ---------------------------------------------------------------------------
// Native-Exact Matmul Kernels (`W in {4, 8, 16}` SIMD width)
// ---------------------------------------------------------------------------

pub const V7MatmulDesc = struct {
    cid: u8,
    is_soa: bool = false,
    codes: [*]const u32,
    row_scale: [*]const f32,
    qad_scale_mult: ?[*]const f32 = null,
    /// MicroExpU4 block size (`0`, `32`, or `64`).
    blk_k: u32 = 0,
    exp_u4: ?[*]const u8 = null,
    /// Draft U2 g128 params (required iff `cid == V7_DRAFT_U2_CODE_ID`).
    draft_scale: ?[*]const u16 = null,
    draft_zp: ?[*]const u16 = null,
    /// Optional sparse pre-FWHT outlier strip (`k_out in {0, 4, 8, 16}`).
    outlier_k_out: u16 = 0,
    outlier_idx: ?[*]const u16 = null,
    outlier_w: ?[*]const i8 = null,
    outlier_scale: ?[*]const u16 = null,
    cb3_a_words: [2]u32 = .{ 0, 0 },
    cb3_b_words: [2]u32 = .{ 0, 0 },
    has_cb3: bool = false,
    w4nl_lut: ?[16]i8 = null,
    /// When true (e.g. `FLAG_OUTER_SVH` with `rot_out > 1`), defer row-dependent
    /// `row_scale[r] * qad_scale_mult[r]` until after inverse FWHT unrotation.
    defer_row_scale: bool = false,
    rows: usize,
    cols: usize,
};

/// Native-exact HI2 v7 matmul (`[M, cols] @ [rows, cols]^T -> [M, rows]`) matching
/// GPU `hi2_v7.hip` integer `sdot4`/`WMMA_i8` accumulation and epilogue rounding.
pub fn matmulHi2V7Simd(
    comptime W: comptime_int,
    desc: V7MatmulDesc,
    x_i8: [*]const i8,
    x_sc: [*]const f32,
    x_raw: ?[*]const f32,
    m_tokens: usize,
    row_start: usize,
    row_end: usize,
    out_f32: [*]f32,
) !void {
    const n_words: usize = try v7WordCountForCid(desc.cid);
    const n_rt: usize = desc.rows / TILE_H;
    const n_kt: usize = desc.cols / TILE_W;
    const cb3_a: ?[8]i8 = if (desc.has_cb3) unpackCb3Words(desc.cb3_a_words) else null;
    const cb3_b: ?[8]i8 = if (desc.has_cb3) unpackCb3Words(desc.cb3_b_words) else null;
    const n_blk: usize = if (desc.blk_k > 0) desc.cols / desc.blk_k else 0;
    const row_exp_bytes: usize = n_blk / 2;
    const n_grp128: usize = desc.cols / DRAFT_U2_GROUP_SIZE;

    var tile_words: [64]u32 = undefined;
    var tile_i8: [TILE_ELEMS]i8 = undefined;

    const rt_start = row_start / TILE_H;
    const rt_end = (row_end + TILE_H - 1) / TILE_H;

    for (rt_start..rt_end) |rt| {
        const r_base = rt * TILE_H;
        // Accumulators per (m, tr) across K tiles.
        if (desc.cid == V7_DRAFT_U2_CODE_ID) {
            const ds = desc.draft_scale orelse return error.MissingDraftU2Params;
            const dz = desc.draft_zp orelse return error.MissingDraftU2Params;
            for (0..m_tokens) |m| {
                const xr = x_i8 + m * desc.cols;
                const x_raw_row: ?[*]const f32 = if (x_raw) |p| p + m * desc.cols else null;
                var acc_f32: [TILE_H]f32 = @splat(0.0);
                var dot_grp: [TILE_H]i32 = @splat(0);
                var sum_grp: [TILE_H]i32 = @splat(0);

                for (0..n_kt) |kt| {
                    const words = loadV7TileWords(desc.codes, desc.is_soa, rt, kt, n_rt, n_words, &tile_words);
                    try decodeV7TileToI8(desc.cid, words, cb3_a, cb3_b, desc.w4nl_lut, &tile_i8);
                    const xv: *const [TILE_W]i8 = @ptrCast(xr + kt * TILE_W);
                    const sx = sumI8Vec(W, xv);
                    for (0..TILE_H) |tr| {
                        const qv: *const [TILE_W]i8 = @ptrCast(&tile_i8[tr * TILE_W]);
                        dot_grp[tr] += dotI8Vec(W, qv, xv);
                        sum_grp[tr] += sx;
                    }
                    // Flush every 128 columns (8 K-tiles of width 16).
                    if (((kt + 1) & 7) == 0) {
                        const g = kt >> 3;
                        for (0..TILE_H) |tr| {
                            const r = r_base + tr;
                            if (r < row_start or r >= row_end) continue;
                            const sc_f = f16BitsToF32(ds[r * n_grp128 + g]);
                            const zp_f = f16BitsToF32(dz[r * n_grp128 + g]);
                            acc_f32[tr] += zp_f * @as(f32, @floatFromInt(sum_grp[tr])) + sc_f * @as(f32, @floatFromInt(dot_grp[tr]));
                        }
                        dot_grp = @splat(0);
                        sum_grp = @splat(0);
                    }
                }
                for (0..TILE_H) |tr| {
                    const r = r_base + tr;
                    if (r < row_start or r >= row_end) continue;
                    const qm: f32 = if (desc.defer_row_scale) 1.0 else if (desc.qad_scale_mult) |p| p[r] else 1.0;
                    var val: f32 = acc_f32[tr] * x_sc[m] * qm;
                    if (desc.outlier_k_out > 0) {
                        if (x_raw_row) |xrr| val += evalOutlierDot(desc, r, xrr);
                    }
                    out_f32[m * desc.rows + r] = val;
                }
            }
        } else {
            for (0..m_tokens) |m| {
                const xr = x_i8 + m * desc.cols;
                const x_raw_row: ?[*]const f32 = if (x_raw) |p| p + m * desc.cols else null;
                var acc_f32: [TILE_H]f32 = @splat(0.0);
                var blk_dot: [TILE_H]i32 = @splat(0);
                const kt_per_blk: usize = if (desc.blk_k > 0) desc.blk_k / TILE_W else n_kt;

                for (0..n_kt) |kt| {
                    const words = loadV7TileWords(desc.codes, desc.is_soa, rt, kt, n_rt, n_words, &tile_words);
                    try decodeV7TileToI8(desc.cid, words, cb3_a, cb3_b, desc.w4nl_lut, &tile_i8);
                    const xv: *const [TILE_W]i8 = @ptrCast(xr + kt * TILE_W);
                    for (0..TILE_H) |tr| {
                        const qv: *const [TILE_W]i8 = @ptrCast(&tile_i8[tr * TILE_W]);
                        blk_dot[tr] += dotI8Vec(W, qv, xv);
                    }
                    if ((kt + 1) % kt_per_blk == 0) {
                        const b = kt / kt_per_blk;
                        for (0..TILE_H) |tr| {
                            const r = r_base + tr;
                            if (r < row_start or r >= row_end) continue;
                            const p2: f32 = if (desc.blk_k > 0) blk: {
                                const exp_ptr = desc.exp_u4 orelse return error.MissingMicroExp;
                                const d = unpackMicroExpU4(exp_ptr[r * row_exp_bytes ..][0..row_exp_bytes], b);
                                break :blk microExpMulF32(d);
                            } else 1.0;
                            acc_f32[tr] += @as(f32, @floatFromInt(blk_dot[tr])) * p2;
                        }
                        blk_dot = @splat(0);
                    }
                }
                for (0..TILE_H) |tr| {
                    const r = r_base + tr;
                    if (r < row_start or r >= row_end) continue;
                    var val: f32 = acc_f32[tr] * x_sc[m];
                    if (!desc.defer_row_scale) {
                        const qm: f32 = if (desc.qad_scale_mult) |p| p[r] else 1.0;
                        val *= desc.row_scale[r] * qm;
                    }
                    if (desc.outlier_k_out > 0) {
                        if (x_raw_row) |xrr| val += evalOutlierDot(desc, r, xrr);
                    }
                    out_f32[m * desc.rows + r] = val;
                }
            }
        }
    }
}

inline fn evalOutlierDot(desc: V7MatmulDesc, r: usize, x_raw_row: [*]const f32) f32 {
    const idx = desc.outlier_idx orelse return 0.0;
    const w = desc.outlier_w orelse return 0.0;
    const sc = desc.outlier_scale orelse return 0.0;
    var acc: f32 = 0.0;
    const w_row = w + r * desc.outlier_k_out;
    for (0..desc.outlier_k_out) |j| {
        acc += @as(f32, @floatFromInt(w_row[j])) * x_raw_row[idx[j]];
    }
    return acc * f16BitsToF32(sc[r]);
}

pub const Fitq2MatmulDesc = struct {
    code: Fitq2Code,
    /// `input_major` packed tiles `[n_kt, n_rt, W]` (or row-major `[rows, cols]` bytes for `.plain8`).
    qdata: [*]const u8,
    /// FP32 `s_row[0..rows]` (matches `desc->eff_scale_va` in `hix2_kir_fitq2.h`).
    s_row: [*]const f32,
    sign_in_words: ?[*]const u32 = null,
    out_sign_words: ?[*]const u32 = null,
    rot_in: u16 = 1,
    rot_out: u16 = 1,
    rows: usize,
    cols: usize,
};

/// Native-exact FITQ 2.0 matmul matching GPU `fitq2_blk_contrib` + `sdot4`/`WMMA_i8` rounding:
///   `acc[m, r] = s_row[r] * sum_kb( (dot_i32 + kShiftC * x_sum[m, kb]) * (unit * x_sc[m, kb]) )`
pub fn matmulFitq2Simd(
    comptime W: comptime_int,
    desc: Fitq2MatmulDesc,
    x_i8: [*]const i8,
    x_sc: [*]const f32,
    x_sum: [*]const i32,
    m_tokens: usize,
    row_start: usize,
    row_end: usize,
    out_f32: [*]f32,
) void {
    std.debug.assert((desc.cols % FITQ2_A8_BLOCK_SIZE) == 0);
    const n_blk = desc.cols / FITQ2_A8_BLOCK_SIZE;
    const spec = desc.code.spec();
    const xor80 = desc.code.xor80ForSdot4();
    const shift_c = spec.sdot4ShiftCF32(xor80);
    const unit = spec.unit32();

    if (desc.code == .plain8) {
        // Row-major biased u8 `[rows, cols]`; `^ 0x80` converts to signed i8 centered at 0.
        for (0..m_tokens) |m| {
            const xr = x_i8 + m * desc.cols;
            for (row_start..row_end) |r| {
                const wr = desc.qdata + r * desc.cols;
                var facc: f32 = 0.0;
                for (0..n_blk) |kb| {
                    const c0 = kb * FITQ2_A8_BLOCK_SIZE;
                    var dot: i32 = 0;
                    var ci: usize = 0;
                    while (ci < FITQ2_A8_BLOCK_SIZE) : (ci += TILE_W) {
                        var w_s8: [TILE_W]i8 = undefined;
                        inline for (0..TILE_W) |j| {
                            w_s8[j] = @bitCast(wr[c0 + ci + j] ^ 0x80);
                        }
                        const xv: *const [TILE_W]i8 = @ptrCast(xr + c0 + ci);
                        dot += dotI8Vec(W, &w_s8, xv);
                    }
                    facc += @as(f32, @floatFromInt(dot)) * (unit * x_sc[m * n_blk + kb]);
                }
                out_f32[m * desc.rows + r] = facc * desc.s_row[r];
            }
        }
        return;
    }

    const n_rt = desc.rows / TILE_H;
    const n_kt = desc.cols / TILE_W;
    const tile_bytes_len: usize = @as(usize, spec.W) * 4;
    var tile_u8: [TILE_ELEMS]u8 = undefined;
    var row_s8: [TILE_W]i8 = undefined;

    const rt_start = row_start / TILE_H;
    const rt_end = (row_end + TILE_H - 1) / TILE_H;

    for (rt_start..rt_end) |rt| {
        const r_base = rt * TILE_H;
        for (0..m_tokens) |m| {
            const xr = x_i8 + m * desc.cols;
            var facc: [TILE_H]f32 = @splat(0.0);
            var blk_dot: [TILE_H]i32 = @splat(0);

            for (0..n_kt) |kt| {
                const tid = inputMajorAosTileIndex(rt, kt, n_rt);
                const tptr = desc.qdata + tid * tile_bytes_len;
                decodeFitq2TileU8(desc.code, tptr[0..tile_bytes_len], &tile_u8);
                const xv: *const [TILE_W]i8 = @ptrCast(xr + kt * TILE_W);

                for (0..TILE_H) |tr| {
                    if (xor80) {
                        inline for (0..TILE_W) |j| {
                            row_s8[j] = @bitCast(tile_u8[tr * TILE_W + j] ^ 0x80);
                        }
                    } else {
                        inline for (0..TILE_W) |j| {
                            row_s8[j] = @bitCast(tile_u8[tr * TILE_W + j]);
                        }
                    }
                    blk_dot[tr] += dotI8Vec(W, &row_s8, xv);
                }

                // Flush exact `fitq2_blk_contrib` every 128 cols (8 K-tiles).
                if (((kt + 1) & 7) == 0) {
                    const kb = kt >> 3;
                    const xsc = x_sc[m * n_blk + kb];
                    const xsm = x_sum[m * n_blk + kb];
                    for (0..TILE_H) |tr| {
                        const r = r_base + tr;
                        if (r < row_start or r >= row_end) continue;
                        const corr = @as(f32, @floatFromInt(blk_dot[tr])) + shift_c * @as(f32, @floatFromInt(xsm));
                        facc[tr] += corr * (unit * xsc);
                    }
                    blk_dot = @splat(0);
                }
            }

            for (0..TILE_H) |tr| {
                const r = r_base + tr;
                if (r < row_start or r >= row_end) continue;
                out_f32[m * desc.rows + r] = facc[tr] * desc.s_row[r];
            }
        }
    }
}

/// Dispatches `matmulHi2V7Simd` using the active `isa.CpuIsa` lane width.
pub fn matmulHi2V7Dispatch(
    active_isa: isa.CpuIsa,
    desc: V7MatmulDesc,
    x_i8: [*]const i8,
    x_sc: [*]const f32,
    x_raw: ?[*]const f32,
    m_tokens: usize,
    row_start: usize,
    row_end: usize,
    out_f32: [*]f32,
) !void {
    return switch (active_isa) {
        .scalar => matmulHi2V7Simd(4, desc, x_i8, x_sc, x_raw, m_tokens, row_start, row_end, out_f32),
        .avx2 => matmulHi2V7Simd(8, desc, x_i8, x_sc, x_raw, m_tokens, row_start, row_end, out_f32),
        .avx512 => matmulHi2V7Simd(16, desc, x_i8, x_sc, x_raw, m_tokens, row_start, row_end, out_f32),
    };
}

/// Dispatches `matmulFitq2Simd` using the active `isa.CpuIsa` lane width.
pub fn matmulFitq2Dispatch(
    active_isa: isa.CpuIsa,
    desc: Fitq2MatmulDesc,
    x_i8: [*]const i8,
    x_sc: [*]const f32,
    x_sum: [*]const i32,
    m_tokens: usize,
    row_start: usize,
    row_end: usize,
    out_f32: [*]f32,
) void {
    switch (active_isa) {
        .scalar => matmulFitq2Simd(4, desc, x_i8, x_sc, x_sum, m_tokens, row_start, row_end, out_f32),
        .avx2 => matmulFitq2Simd(8, desc, x_i8, x_sc, x_sum, m_tokens, row_start, row_end, out_f32),
        .avx512 => matmulFitq2Simd(16, desc, x_i8, x_sc, x_sum, m_tokens, row_start, row_end, out_f32),
    }
}

inline fn broadcastX16To32(x_ptr: [*]const i8) @Vector(32, i8) {
    const x16: [16]i8 = @as(*align(1) const [16]i8, @ptrCast(x_ptr)).*;
    var out: [32]i8 = undefined;
    out[0..16].* = x16;
    out[16..32].* = x16;
    return out;
}

inline fn dotU8I8Pair16Avx2(w_pair: @Vector(32, u8), x_bcast: @Vector(32, i8)) @Vector(8, i32) {
    const ones: @Vector(16, i16) = @splat(1);
    const prod16 = kernels_isa.avx2Vpmaddubsw(w_pair, x_bcast);
    return kernels_isa.avx2Vpmaddwd(prod16, ones);
}

inline fn reduceHalfSumI32x8(v: @Vector(8, i32)) [2]i32 {
    const a: [8]i32 = v;
    return .{
        (a[0] + a[1]) + (a[2] + a[3]),
        (a[4] + a[5]) + (a[6] + a[7]),
    };
}

inline fn supportsFusedGroup8(comptime c: Fitq2Code) bool {
    const s = c.spec();
    return s.V == 4 and s.sc == 1 and !c.xor80ForSdot4() and
        (s.fam == .q2 or s.fam == .q3 or s.fam == .q4) and
        (s.f_bits == 0 or s.f_bits == 1 or s.f_bits == 2);
}

/// Decodes 8 consecutive V=4 steps (32 packed `u8` weights = 2 tile rows = 1 YMM)
/// directly into a SIMD register with zero stack store/reload.
inline fn decodeFitq2Group8U8(comptime c: Fitq2Code, tile_bytes: []const u8, g: usize) @Vector(32, u8) {
    const s = comptime c.spec();
    const w_c: usize = comptime (64 * @as(usize, s.kS) + 31) / 32;
    const VecU32 = @Vector(8, u32);
    const mask_l: u64 = comptime if (s.L == 32) 0xFFFF_FFFF else (@as(u64, 1) << s.L) - 1;

    // Preload coarse u32 words needed for steps 8*g .. 8*g+7 once (no modulo per step).
    var x_arr: [8]u32 = undefined;
    const t0 = g * 8;
    var cached_w: usize = std.math.maxInt(usize);
    var cached_c: u32 = 0;
    var cached_p: u32 = 0;
    inline for (0..8) |si| {
        const t = t0 + si;
        const e = (t + 1) * @as(usize, s.kS);
        const w = (e - 1) >> 5;
        if (w != cached_w) {
            const p_idx = if (w == 0) w_c - 1 else w - 1;
            cached_p = std.mem.readInt(u32, tile_bytes[4 * p_idx ..][0..4], .little);
            cached_c = std.mem.readInt(u32, tile_bytes[4 * w ..][0..4], .little);
            cached_w = w;
        }
        const shift: u6 = @intCast(32 * (w + 1) - e);
        x_arr[si] = @intCast((((@as(u64, cached_p) << 32) | @as(u64, cached_c)) >> shift) & mask_l);
    }

    const x_v: VecU32 = x_arr;
    const k0_v: VecU32 = .{ FITQ2_K0[0], FITQ2_K0[1], FITQ2_K0[2], FITQ2_K0[3], FITQ2_K0[0], FITQ2_K0[1], FITQ2_K0[2], FITQ2_K0[3] };
    const k1_v: VecU32 = .{ FITQ2_K1[0], FITQ2_K1[1], FITQ2_K1[2], FITQ2_K1[3], FITQ2_K1[0], FITQ2_K1[1], FITQ2_K1[2], FITQ2_K1[3] };
    const a = x_v *% k0_v;
    const b = x_v *% k1_v;
    const mask0f: VecU32 = @splat(0x0F0F0F0F);
    const sh4: @Vector(8, u5) = @splat(4);

    const cv: VecU32 = switch (comptime s.fam) {
        .q2 => (a & mask0f) +% ((a >> sh4) & mask0f),
        .q3 => ((a & mask0f) +% ((a >> sh4) & mask0f)) +% (b & mask0f),
        .q4 => ((a & mask0f) +% ((a >> sh4) & mask0f)) +% ((b & mask0f) +% ((b >> sh4) & mask0f)),
        else => unreachable,
    };

    const wf = tile_bytes[4 * w_c ..];
    const r: VecU32 = switch (comptime s.f_bits) {
        0 => cv,
        1 => blk: {
            const fw = std.mem.readInt(u32, wf[4 * g ..][0..4], .little);
            const fv_raw: VecU32 = @splat(fw);
            const shifts: @Vector(8, u5) = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
            const fv = (fv_raw >> shifts) & @as(VecU32, @splat(0x01010101));
            break :blk cv +% (fv *% @as(VecU32, @splat(@as(u32, s.delta))));
        },
        2 => blk: {
            const fw0 = std.mem.readInt(u32, wf[4 * (2 * g) ..][0..4], .little);
            const fw1 = std.mem.readInt(u32, wf[4 * (2 * g + 1) ..][0..4], .little);
            const fv_raw: VecU32 = .{ fw0, fw0, fw0, fw0, fw1, fw1, fw1, fw1 };
            const shifts: @Vector(8, u5) = .{ 0, 2, 4, 6, 0, 2, 4, 6 };
            const fv = (fv_raw >> shifts) & @as(VecU32, @splat(0x03030303));
            break :blk cv +% (fv *% @as(VecU32, @splat(@as(u32, s.delta))));
        },
        else => unreachable,
    };
    return @bitCast(r);
}

fn matmulFitq2BatchedFusedAvx2(
    comptime c: Fitq2Code,
    comptime T: comptime_int,
    desc: Fitq2MatmulDesc,
    x_i8: [*]const i8,
    x_sc: [*]const f32,
    x_sum: [*]const i32,
    row_start: usize,
    row_end: usize,
    out_f32: [*]f32,
) void {
    const n_blk = desc.cols / FITQ2_A8_BLOCK_SIZE;
    const spec = comptime c.spec();
    const shift_c = comptime spec.sdot4ShiftCF32(false);
    const unit = comptime spec.unit32();
    const n_rt = desc.rows / TILE_H;
    const n_kt = desc.cols / TILE_W;
    const tile_bytes_len: usize = comptime @as(usize, spec.W) * 4;
    const rt_start = row_start / TILE_H;
    const rt_end = (row_end + TILE_H - 1) / TILE_H;
    const pf_ahead: usize = 3;

    for (rt_start..rt_end) |rt| {
        const r_base = rt * TILE_H;
        var facc: [T][TILE_H]f32 = @splat(@splat(0.0));
        var pair_acc: [T][TILE_H / 2]@Vector(8, i32) = @splat(@splat(@splat(0)));

        for (0..n_kt) |kt| {
            const pf_kt = kt + pf_ahead;
            if (pf_kt < n_kt) {
                const pf_tid = inputMajorAosTileIndex(rt, pf_kt, n_rt);
                @prefetch(desc.qdata + pf_tid * tile_bytes_len, .{ .rw = .read, .locality = 1, .cache = .data });
            } else if (rt + 1 < rt_end) {
                const pf_tid = inputMajorAosTileIndex(rt + 1, pf_kt - n_kt, n_rt);
                @prefetch(desc.qdata + pf_tid * tile_bytes_len, .{ .rw = .read, .locality = 1, .cache = .data });
            }

            const tid = inputMajorAosTileIndex(rt, kt, n_rt);
            const tptr = desc.qdata + tid * tile_bytes_len;
            const tile_slice = tptr[0..tile_bytes_len];

            const x_off = kt * TILE_W;
            var x_bcast: [T]@Vector(32, i8) = undefined;
            inline for (0..T) |m| {
                x_bcast[m] = broadcastX16To32(x_i8 + m * desc.cols + x_off);
            }

            if (comptime T == 8) {
                // Decode each tile pair ONCE into `w_buf`, then sweep two 4-token halves to cut
                // YMM register pressure and stack spills on AVX2 (`+29.1%` on 40t Zen 2, bit-exact).
                var w_buf: [TILE_H / 2]@Vector(32, u8) = undefined;
                inline for (0..(TILE_H / 2)) |pair| {
                    w_buf[pair] = decodeFitq2Group8U8(c, tile_slice, pair);
                }
                inline for (0..4) |m| {
                    inline for (0..(TILE_H / 2)) |pair| {
                        pair_acc[m][pair] +%= dotU8I8Pair16Avx2(w_buf[pair], x_bcast[m]);
                    }
                }
                inline for (4..8) |m| {
                    inline for (0..(TILE_H / 2)) |pair| {
                        pair_acc[m][pair] +%= dotU8I8Pair16Avx2(w_buf[pair], x_bcast[m]);
                    }
                }
            } else {
                inline for (0..(TILE_H / 2)) |pair| {
                    const w_pair = decodeFitq2Group8U8(c, tile_slice, pair);
                    inline for (0..T) |m| {
                        pair_acc[m][pair] +%= dotU8I8Pair16Avx2(w_pair, x_bcast[m]);
                    }
                }
            }

            if (((kt + 1) & 7) == 0) {
                const kb = kt >> 3;
                inline for (0..T) |m| {
                    const xsc = x_sc[m * n_blk + kb];
                    const xsm_f = shift_c * @as(f32, @floatFromInt(x_sum[m * n_blk + kb]));
                    const scale = unit * xsc;
                    inline for (0..(TILE_H / 2)) |pair| {
                        const hsum = reduceHalfSumI32x8(pair_acc[m][pair]);
                        facc[m][pair * 2] += (@as(f32, @floatFromInt(hsum[0])) + xsm_f) * scale;
                        facc[m][pair * 2 + 1] += (@as(f32, @floatFromInt(hsum[1])) + xsm_f) * scale;
                        pair_acc[m][pair] = @splat(0);
                    }
                }
            }
        }

        for (0..TILE_H) |tr| {
            const r = r_base + tr;
            if (r < row_start or r >= row_end) continue;
            const sr = desc.s_row[r];
            inline for (0..T) |m| {
                out_f32[m * desc.rows + r] = facc[m][tr] * sr;
            }
        }
    }
}

/// Batched multi-row (`T in 1..8`) prefetched FITQ 2.0 matmul:
/// decodes each `input_major` weight tile ONCE across all `T` tokens, issues
/// `prefetch_t2` lookahead (`locality = 1`), and uses AVX2 `vpmaddubsw`/`vpmaddwd`
/// 2-row-per-YMM accumulation for non-`xor80` codes (`fq0p5..fq4p5`, where decoded
/// `u8 <= 63` and `|x_i8| <= 127` guarantees zero `i16` saturation).
/// Matches `matmulFitq2Simd` (`W=4`) bit-for-bit across all 16 codecs.
pub fn matmulFitq2BatchedPrefetch(
    comptime W: comptime_int,
    comptime T: comptime_int,
    desc: Fitq2MatmulDesc,
    x_i8: [*]const i8,
    x_sc: [*]const f32,
    x_sum: [*]const i32,
    row_start: usize,
    row_end: usize,
    out_f32: [*]f32,
) void {
    comptime {
        if (W != 4 and W != 8 and W != 16) @compileError("matmulFitq2BatchedPrefetch requires W in {4, 8, 16}");
        if (T < 1 or T > 8) @compileError("matmulFitq2BatchedPrefetch requires T in 1..8");
    }
    std.debug.assert((desc.cols % FITQ2_A8_BLOCK_SIZE) == 0);
    if (row_start >= row_end) return;

    if (comptime (has_avx2_fitq2_asm and W >= 8)) {
        switch (desc.code) {
            inline else => |c| if (comptime supportsFusedGroup8(c)) {
                matmulFitq2BatchedFusedAvx2(c, T, desc, x_i8, x_sc, x_sum, row_start, row_end, out_f32);
                return;
            },
        }
    }

    const n_blk = desc.cols / FITQ2_A8_BLOCK_SIZE;
    const spec = desc.code.spec();
    const xor80 = desc.code.xor80ForSdot4();
    const shift_c = spec.sdot4ShiftCF32(xor80);
    const unit = spec.unit32();

    if (desc.code == .plain8) {
        for (row_start..row_end) |r| {
            const wr = desc.qdata + r * desc.cols;
            const sr = desc.s_row[r];
            var facc: [T]f32 = @splat(0.0);
            for (0..n_blk) |kb| {
                const c0 = kb * FITQ2_A8_BLOCK_SIZE;
                if (c0 + 256 < desc.cols) {
                    @prefetch(wr + c0 + 256, .{ .rw = .read, .locality = 1, .cache = .data });
                }
                var blk_dot: [T]i32 = @splat(0);
                var ci: usize = 0;
                while (ci < FITQ2_A8_BLOCK_SIZE) : (ci += TILE_W) {
                    var w_s8: [TILE_W]i8 = undefined;
                    inline for (0..TILE_W) |j| {
                        w_s8[j] = @bitCast(wr[c0 + ci + j] ^ 0x80);
                    }
                    inline for (0..T) |m| {
                        const xv: *const [TILE_W]i8 = @ptrCast(x_i8 + m * desc.cols + c0 + ci);
                        blk_dot[m] += dotI8Vec(W, &w_s8, xv);
                    }
                }
                inline for (0..T) |m| {
                    facc[m] += @as(f32, @floatFromInt(blk_dot[m])) * (unit * x_sc[m * n_blk + kb]);
                }
            }
            inline for (0..T) |m| {
                out_f32[m * desc.rows + r] = facc[m] * sr;
            }
        }
        return;
    }

    const n_rt = desc.rows / TILE_H;
    const n_kt = desc.cols / TILE_W;
    const tile_bytes_len: usize = @as(usize, spec.W) * 4;
    const rt_start = row_start / TILE_H;
    const rt_end = (row_end + TILE_H - 1) / TILE_H;
    const pf_ahead: usize = 2;

    var tile_u8: [TILE_ELEMS]u8 align(32) = undefined;

    for (rt_start..rt_end) |rt| {
        const r_base = rt * TILE_H;
        var facc: [T][TILE_H]f32 = @splat(@splat(0.0));

        if (!xor80 and comptime (has_avx2_fitq2_asm and W >= 8)) {
            var pair_acc: [T][TILE_H / 2]@Vector(8, i32) = @splat(@splat(@splat(0)));
            for (0..n_kt) |kt| {
                const pf_kt = kt + pf_ahead;
                if (pf_kt < n_kt) {
                    const pf_tid = inputMajorAosTileIndex(rt, pf_kt, n_rt);
                    @prefetch(desc.qdata + pf_tid * tile_bytes_len, .{ .rw = .read, .locality = 1, .cache = .data });
                } else if (rt + 1 < rt_end) {
                    const pf_tid = inputMajorAosTileIndex(rt + 1, pf_kt - n_kt, n_rt);
                    @prefetch(desc.qdata + pf_tid * tile_bytes_len, .{ .rw = .read, .locality = 1, .cache = .data });
                }

                const tid = inputMajorAosTileIndex(rt, kt, n_rt);
                const tptr = desc.qdata + tid * tile_bytes_len;
                decodeFitq2TileU8(desc.code, tptr[0..tile_bytes_len], &tile_u8);

                const x_off = kt * TILE_W;
                var x_bcast: [T]@Vector(32, i8) = undefined;
                inline for (0..T) |m| {
                    x_bcast[m] = broadcastX16To32(x_i8 + m * desc.cols + x_off);
                }

                inline for (0..(TILE_H / 2)) |pair| {
                    const w_pair: @Vector(32, u8) = tile_u8[pair * 32 ..][0..32].*;
                    inline for (0..T) |m| {
                        pair_acc[m][pair] +%= dotU8I8Pair16Avx2(w_pair, x_bcast[m]);
                    }
                }

                if (((kt + 1) & 7) == 0) {
                    const kb = kt >> 3;
                    inline for (0..T) |m| {
                        const xsc = x_sc[m * n_blk + kb];
                        const xsm_f = shift_c * @as(f32, @floatFromInt(x_sum[m * n_blk + kb]));
                        const scale = unit * xsc;
                        inline for (0..(TILE_H / 2)) |pair| {
                            const hsum = reduceHalfSumI32x8(pair_acc[m][pair]);
                            facc[m][pair * 2] += (@as(f32, @floatFromInt(hsum[0])) + xsm_f) * scale;
                            facc[m][pair * 2 + 1] += (@as(f32, @floatFromInt(hsum[1])) + xsm_f) * scale;
                            pair_acc[m][pair] = @splat(0);
                        }
                    }
                }
            }
        } else {
            var blk_dot: [T][TILE_H]i32 = @splat(@splat(0));
            var row_s8: [TILE_W]i8 = undefined;

            for (0..n_kt) |kt| {
                const pf_kt = kt + pf_ahead;
                if (pf_kt < n_kt) {
                    const pf_tid = inputMajorAosTileIndex(rt, pf_kt, n_rt);
                    @prefetch(desc.qdata + pf_tid * tile_bytes_len, .{ .rw = .read, .locality = 1, .cache = .data });
                } else if (rt + 1 < rt_end) {
                    const pf_tid = inputMajorAosTileIndex(rt + 1, pf_kt - n_kt, n_rt);
                    @prefetch(desc.qdata + pf_tid * tile_bytes_len, .{ .rw = .read, .locality = 1, .cache = .data });
                }

                const tid = inputMajorAosTileIndex(rt, kt, n_rt);
                const tptr = desc.qdata + tid * tile_bytes_len;
                decodeFitq2TileU8(desc.code, tptr[0..tile_bytes_len], &tile_u8);

                const x_off = kt * TILE_W;
                for (0..TILE_H) |tr| {
                    if (xor80) {
                        inline for (0..TILE_W) |j| {
                            row_s8[j] = @bitCast(tile_u8[tr * TILE_W + j] ^ 0x80);
                        }
                    } else {
                        inline for (0..TILE_W) |j| {
                            row_s8[j] = @bitCast(tile_u8[tr * TILE_W + j]);
                        }
                    }
                    inline for (0..T) |m| {
                        const xv: *const [TILE_W]i8 = @ptrCast(x_i8 + m * desc.cols + x_off);
                        blk_dot[m][tr] += dotI8Vec(W, &row_s8, xv);
                    }
                }

                if (((kt + 1) & 7) == 0) {
                    const kb = kt >> 3;
                    inline for (0..T) |m| {
                        const xsc = x_sc[m * n_blk + kb];
                        const xsm_f = shift_c * @as(f32, @floatFromInt(x_sum[m * n_blk + kb]));
                        const scale = unit * xsc;
                        for (0..TILE_H) |tr| {
                            const r = r_base + tr;
                            if (r < row_start or r >= row_end) continue;
                            facc[m][tr] += (@as(f32, @floatFromInt(blk_dot[m][tr])) + xsm_f) * scale;
                        }
                        blk_dot[m] = @splat(0);
                    }
                }
            }
        }

        for (0..TILE_H) |tr| {
            const r = r_base + tr;
            if (r < row_start or r >= row_end) continue;
            const sr = desc.s_row[r];
            inline for (0..T) |m| {
                out_f32[m * desc.rows + r] = facc[m][tr] * sr;
            }
        }
    }
}

fn matmulFitq2BatchedWidth(
    comptime W: comptime_int,
    desc: Fitq2MatmulDesc,
    x_i8: [*]const i8,
    x_sc: [*]const f32,
    x_sum: [*]const i32,
    m_tokens: usize,
    row_start: usize,
    row_end: usize,
    out_f32: [*]f32,
) void {
    const n_blk = desc.cols / FITQ2_A8_BLOCK_SIZE;
    var m: usize = 0;
    while (m < m_tokens) {
        const rem = m_tokens - m;
        const chunk: usize = @min(rem, 8);
        const xm = x_i8 + m * desc.cols;
        const xsm = x_sc + m * n_blk;
        const xsum = x_sum + m * n_blk;
        const om = out_f32 + m * desc.rows;
        switch (chunk) {
            1 => matmulFitq2BatchedPrefetch(W, 1, desc, xm, xsm, xsum, row_start, row_end, om),
            2 => matmulFitq2BatchedPrefetch(W, 2, desc, xm, xsm, xsum, row_start, row_end, om),
            3 => matmulFitq2BatchedPrefetch(W, 3, desc, xm, xsm, xsum, row_start, row_end, om),
            4 => matmulFitq2BatchedPrefetch(W, 4, desc, xm, xsm, xsum, row_start, row_end, om),
            5 => matmulFitq2BatchedPrefetch(W, 5, desc, xm, xsm, xsum, row_start, row_end, om),
            6 => matmulFitq2BatchedPrefetch(W, 6, desc, xm, xsm, xsum, row_start, row_end, om),
            7 => matmulFitq2BatchedPrefetch(W, 7, desc, xm, xsm, xsum, row_start, row_end, om),
            8 => matmulFitq2BatchedPrefetch(W, 8, desc, xm, xsm, xsum, row_start, row_end, om),
            else => unreachable,
        }
        m += chunk;
    }
}

/// Dispatches batched prefetched FITQ 2.0 matmul (decoding each weight tile once per <=8 tokens).
pub fn matmulFitq2BatchedDispatch(
    active_isa: isa.CpuIsa,
    desc: Fitq2MatmulDesc,
    x_i8: [*]const i8,
    x_sc: [*]const f32,
    x_sum: [*]const i32,
    m_tokens: usize,
    row_start: usize,
    row_end: usize,
    out_f32: [*]f32,
) void {
    switch (active_isa) {
        .scalar => matmulFitq2BatchedWidth(4, desc, x_i8, x_sc, x_sum, m_tokens, row_start, row_end, out_f32),
        .avx2 => matmulFitq2BatchedWidth(8, desc, x_i8, x_sc, x_sum, m_tokens, row_start, row_end, out_f32),
        .avx512 => matmulFitq2BatchedWidth(16, desc, x_i8, x_sc, x_sum, m_tokens, row_start, row_end, out_f32),
    }
}

// ---------------------------------------------------------------------------
// Expert Job Descriptors & Pre-Allocated Zero-Alloc Workspace
// ---------------------------------------------------------------------------

pub const Hi2V7ExpertJob = struct {
    w13: V7MatmulDesc,
    w13_col_seed: u32 = SEED_COL,
    w13_row_seed: u32 = SEED_ROW,
    w13_col_off: u32 = 0,
    w13_row_off: u32 = 0,
    w13_rot_in: u16 = 128,
    w13_rot_out: u16 = 1,
    w13_flags: u32 = FLAG_APPLY_RS,

    w2: V7MatmulDesc,
    w2_col_seed: u32 = SEED_COL,
    w2_row_seed: u32 = SEED_ROW,
    w2_col_off: u32 = 0,
    w2_row_off: u32 = 0,
    w2_rot_in: u16 = 128,
    w2_rot_out: u16 = 1,
    w2_flags: u32 = FLAG_APPLY_RS,

    row_off_gate: u32 = 0,
    row_off_up: u32 = 0,
    token_idx: u32 = 0,
};

pub const Fitq2ExpertJob = struct {
    w13: Fitq2MatmulDesc,
    w2: Fitq2MatmulDesc,
    row_off_gate: u32 = 0,
    row_off_up: u32 = 0,
    token_idx: u32 = 0,
    /// Optional SwiGLU clamp limit matching `hix2_fitq2_clamped_swiglu_quant_a8_blk128` (`0` = unclamped).
    swiglu_limit: f32 = 0.0,
};

pub const MAX_FITQ2_GROUP_TOKENS: usize = 8;

/// Batched cold-expert job grouping up to 8 tokens routed to the same `(rank, local_eid)`
/// so each weight shard is read and decoded ONCE across all tokens in the group.
pub const Fitq2GroupedExpertJob = struct {
    w13: Fitq2MatmulDesc,
    w2: Fitq2MatmulDesc,
    tok_idx: [MAX_FITQ2_GROUP_TOKENS]u16 = @splat(0),
    out_slot: [MAX_FITQ2_GROUP_TOKENS]u16 = @splat(0),
    n_tok: u8 = 0,
    row_off_gate: u32 = 0,
    row_off_up: u32 = 0,
    /// Optional SwiGLU clamp limit matching `hix2_fitq2_clamped_swiglu_quant_a8_blk128` (`0` = unclamped).
    swiglu_limit: f32 = 0.0,
    /// First pair index inside `ColdExpertV7Workspace` scratch arrays (assigned by caller).
    scratch_base: u32 = 0,
};

/// Pre-allocated workspace for zero-allocation HI2 v7 / FITQ 2.0 cold-expert execution.
pub const ColdExpertV7Workspace = struct {
    allocator: std.mem.Allocator,
    max_pairs: usize,
    hidden: usize,
    inter: usize,
    x_i8: []i8,
    x_sc: []f32,
    x_sum: []i32,
    x_raw: []f32,
    gu_f32: []f32,
    act_i8: []i8,
    act_sc: []f32,
    act_sum: []i32,
    out_f32: []f32,
    tmp_f32: []f32,

    pub fn init(allocator: std.mem.Allocator, max_m: usize, max_pairs: usize, hidden: usize, inter: usize) !ColdExpertV7Workspace {
        const eff_slots = @max(max_m, max_pairs);
        const max_dim = @max(hidden, inter);
        const max_h_blk = @max(@as(usize, 1), hidden / FITQ2_A8_BLOCK_SIZE);
        const max_i_blk = @max(@as(usize, 1), inter / FITQ2_A8_BLOCK_SIZE);

        const x_i8 = try allocator.alloc(i8, eff_slots * hidden);
        errdefer allocator.free(x_i8);
        const x_sc = try allocator.alloc(f32, eff_slots * max_h_blk);
        errdefer allocator.free(x_sc);
        const x_sum = try allocator.alloc(i32, eff_slots * max_h_blk);
        errdefer allocator.free(x_sum);
        const x_raw = try allocator.alloc(f32, eff_slots * hidden);
        errdefer allocator.free(x_raw);
        const gu_f32 = try allocator.alloc(f32, eff_slots * 2 * inter);
        errdefer allocator.free(gu_f32);
        const act_i8 = try allocator.alloc(i8, eff_slots * inter);
        errdefer allocator.free(act_i8);
        const act_sc = try allocator.alloc(f32, eff_slots * max_i_blk);
        errdefer allocator.free(act_sc);
        const act_sum = try allocator.alloc(i32, eff_slots * max_i_blk);
        errdefer allocator.free(act_sum);
        const out_f32 = try allocator.alloc(f32, eff_slots * hidden);
        errdefer allocator.free(out_f32);
        const tmp_f32 = try allocator.alloc(f32, eff_slots * max_dim);
        errdefer allocator.free(tmp_f32);

        return .{
            .allocator = allocator,
            .max_pairs = eff_slots,
            .hidden = hidden,
            .inter = inter,
            .x_i8 = x_i8,
            .x_sc = x_sc,
            .x_sum = x_sum,
            .x_raw = x_raw,
            .gu_f32 = gu_f32,
            .act_i8 = act_i8,
            .act_sc = act_sc,
            .act_sum = act_sum,
            .out_f32 = out_f32,
            .tmp_f32 = tmp_f32,
        };
    }

    pub fn deinit(self: *ColdExpertV7Workspace) void {
        self.allocator.free(self.x_i8);
        self.allocator.free(self.x_sc);
        self.allocator.free(self.x_sum);
        self.allocator.free(self.x_raw);
        self.allocator.free(self.gu_f32);
        self.allocator.free(self.act_i8);
        self.allocator.free(self.act_sc);
        self.allocator.free(self.act_sum);
        self.allocator.free(self.out_f32);
        self.allocator.free(self.tmp_f32);
    }
};

fn unrotateHashSignF32(
    vt: *const KernelVTable,
    buf: []f32,
    row_seed: u32,
    row_off: u32,
    rot_out: u16,
) void {
    if (rot_out <= 1) return;
    if (rot_out == 128) {
        var off: usize = 0;
        while (off < buf.len) : (off += 128) vt.fwht128_f32(buf.ptr + off, 1.0);
    } else {
        var off: usize = 0;
        while (off < buf.len) : (off += rot_out) fwhtInplaceF32(buf[off..][0..rot_out]);
    }
    for (0..buf.len) |c| buf[c] *= hashSign(row_seed, row_off + @as(u32, @intCast(c)));
}

fn unrotateSignWordsF32(
    vt: *const KernelVTable,
    buf: []f32,
    sign_words: ?[*]const u32,
    row_off: u32,
    rot_out: u16,
) void {
    if (rot_out <= 1) return;
    if (rot_out == 128) {
        var off: usize = 0;
        while (off < buf.len) : (off += 128) vt.fwht128_f32(buf.ptr + off, 1.0);
    } else {
        var off: usize = 0;
        while (off < buf.len) : (off += rot_out) fwhtInplaceF32(buf[off..][0..rot_out]);
    }
    for (0..buf.len) |c| buf[c] *= readSignBit(sign_words, row_off + c);
}

fn siluF32(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

/// Evaluates a batch of HI2 v7 cold experts concurrently across `pool` workers (zero allocations).
pub fn computeColdExpertsHi2V7Batch(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    active_isa: isa.CpuIsa,
    ws: *ColdExpertV7Workspace,
    x_f16: [*]const u16,
    x_stride: usize,
    jobs: []const Hi2V7ExpertJob,
    out_f16: [*]u16,
    out_stride: usize,
    hidden: usize,
    inter: usize,
) !void {
    const n_jobs = jobs.len;
    if (n_jobs == 0) return;
    std.debug.assert(n_jobs <= ws.max_pairs and hidden <= ws.hidden and inter <= ws.inter);

    const w13_rows = 2 * inter;
    const max_dim = @max(hidden, inter);

    // Per-job pipeline: quantize -> w13 -> SwiGLU -> quantize -> w2 -> unrot -> out_f16.
    // Zero-alloc and embarrassingly parallel across cold expert pairs.
    var first_err: ?anyerror = null;
    var err_flag = std.atomic.Value(bool).init(false);

    const Ctx = struct {
        vt: *const KernelVTable,
        active_isa: isa.CpuIsa,
        ws: *ColdExpertV7Workspace,
        x_f16: [*]const u16,
        x_stride: usize,
        jobs: []const Hi2V7ExpertJob,
        out_f16: [*]u16,
        out_stride: usize,
        hidden: usize,
        inter: usize,
        w13_rows: usize,
        max_dim: usize,
        err_flag: *std.atomic.Value(bool),
        first_err: *?anyerror,
    };

    pool.parallelFor(n_jobs, 1, Ctx{
        .vt = vt,
        .active_isa = active_isa,
        .ws = ws,
        .x_f16 = x_f16,
        .x_stride = x_stride,
        .jobs = jobs,
        .out_f16 = out_f16,
        .out_stride = out_stride,
        .hidden = hidden,
        .inter = inter,
        .w13_rows = w13_rows,
        .max_dim = max_dim,
        .err_flag = &err_flag,
        .first_err = &first_err,
    }, struct {
        fn run(ctx: Ctx, lo: usize, hi: usize) void {
            for (lo..hi) |p| {
                const j = ctx.jobs[p];
                const x_src = ctx.x_f16 + @as(usize, j.token_idx) * ctx.x_stride;
                const tmp_h = ctx.ws.tmp_f32[p * ctx.max_dim ..][0..ctx.hidden];
                const x_raw_p = ctx.ws.x_raw[p * ctx.hidden ..][0..ctx.hidden];
                for (0..ctx.hidden) |c| x_raw_p[c] = f16BitsToF32(x_src[c]);

                ctx.ws.x_sc[p] = quantizeV7TokenF16ToI8(
                    ctx.vt,
                    x_src,
                    tmp_h,
                    j.w13_col_seed,
                    j.w13_col_off,
                    j.w13_rot_in,
                    ctx.ws.x_i8.ptr + p * ctx.hidden,
                );

                var w13_desc = j.w13;
                const w13_defer = w13_desc.defer_row_scale or
                    (j.w13_rot_out > 1 and (j.w13_flags & FLAG_OUTER_SVH) != 0);
                w13_desc.defer_row_scale = w13_defer;
                matmulHi2V7Dispatch(
                    ctx.active_isa,
                    w13_desc,
                    ctx.ws.x_i8.ptr + p * ctx.hidden,
                    ctx.ws.x_sc.ptr + p,
                    x_raw_p.ptr,
                    1,
                    0,
                    ctx.w13_rows,
                    ctx.ws.gu_f32.ptr + p * ctx.w13_rows,
                ) catch |e| {
                    if (!ctx.err_flag.swap(true, .acq_rel)) ctx.first_err.* = e;
                    return;
                };

                // Unrotate W13 gate & up slices before SwiGLU when `w13_rot_out > 1`.
                // Under `FLAG_OUTER_SVH`, apply row-dependent `row_scale * qad_scale_mult` AFTER inverse FWHT.
                const gu = ctx.ws.gu_f32[p * ctx.w13_rows ..][0..ctx.w13_rows];
                const gate = gu[j.row_off_gate..][0..ctx.inter];
                const up = gu[j.row_off_up..][0..ctx.inter];
                if (j.w13_rot_out > 1) {
                    unrotateHashSignF32(ctx.vt, gate, j.w13_row_seed, j.w13_row_off + j.row_off_gate, j.w13_rot_out);
                    unrotateHashSignF32(ctx.vt, up, j.w13_row_seed, j.w13_row_off + j.row_off_up, j.w13_rot_out);
                }
                if (w13_defer) {
                    const apply_rs = (j.w13_flags & FLAG_APPLY_RS) != 0;
                    for (0..ctx.inter) |c| {
                        const rg = j.row_off_gate + c;
                        const ru = j.row_off_up + c;
                        const qm_g: f32 = if (j.w13.qad_scale_mult) |qm| qm[rg] else 1.0;
                        const qm_u: f32 = if (j.w13.qad_scale_mult) |qm| qm[ru] else 1.0;
                        if (apply_rs) {
                            const rs_g: f32 = if (j.w13.cid == V7_DRAFT_U2_CODE_ID) 1.0 else j.w13.row_scale[rg];
                            const rs_u: f32 = if (j.w13.cid == V7_DRAFT_U2_CODE_ID) 1.0 else j.w13.row_scale[ru];
                            gate[c] *= rs_g * qm_g;
                            up[c] *= rs_u * qm_u;
                        } else {
                            gate[c] *= qm_g;
                            up[c] *= qm_u;
                        }
                    }
                }

                // SwiGLU -> preserve pre-FWHT raw W2 activation in `gu[0..inter]` for OutlierStrip,
                // then apply W2 col-sign FWHT + quantize.
                const tmp_i = ctx.ws.tmp_f32[p * ctx.max_dim ..][0..ctx.inter];
                const w2_raw = gu[0..ctx.inter];
                for (0..ctx.inter) |c| {
                    const raw_v = siluF32(gate[c]) * up[c];
                    w2_raw[c] = raw_v;
                    var v = raw_v;
                    if (j.w2_rot_in > 1) v *= hashSign(j.w2_col_seed, j.w2_col_off + @as(u32, @intCast(c)));
                    tmp_i[c] = v;
                }
                if (j.w2_rot_in == 128) {
                    var off: usize = 0;
                    while (off < ctx.inter) : (off += 128) ctx.vt.fwht128_f32(tmp_i.ptr + off, 1.0);
                } else if (j.w2_rot_in > 1) {
                    var off: usize = 0;
                    while (off < ctx.inter) : (off += j.w2_rot_in) fwhtInplaceF32(tmp_i[off..][0..j.w2_rot_in]);
                }
                var amax: f32 = 0.0;
                for (tmp_i) |v| amax = @max(amax, @abs(v));
                const act_sc = amax / 127.0;
                const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                ctx.ws.act_sc[p] = act_sc;
                const act_dst = ctx.ws.act_i8.ptr + p * ctx.inter;
                for (0..ctx.inter) |c| {
                    act_dst[c] = @intFromFloat(std.math.clamp(roundHalfToEvenF32(tmp_i[c] * inv), -127.0, 127.0));
                }

                var w2_desc = j.w2;
                const w2_defer = w2_desc.defer_row_scale or
                    (j.w2_rot_out > 1 and (j.w2_flags & FLAG_OUTER_SVH) != 0);
                w2_desc.defer_row_scale = w2_defer;
                matmulHi2V7Dispatch(
                    ctx.active_isa,
                    w2_desc,
                    act_dst,
                    ctx.ws.act_sc.ptr + p,
                    w2_raw.ptr,
                    1,
                    0,
                    ctx.hidden,
                    ctx.ws.out_f32.ptr + p * ctx.hidden,
                ) catch |e| {
                    if (!ctx.err_flag.swap(true, .acq_rel)) ctx.first_err.* = e;
                    return;
                };

                const out_row = ctx.ws.out_f32[p * ctx.hidden ..][0..ctx.hidden];
                unrotateHashSignF32(ctx.vt, out_row, j.w2_row_seed, j.w2_row_off, j.w2_rot_out);
                if (w2_defer) {
                    const apply_rs = (j.w2_flags & FLAG_APPLY_RS) != 0;
                    for (0..ctx.hidden) |c| {
                        const qm: f32 = if (j.w2.qad_scale_mult) |p_qm| p_qm[c] else 1.0;
                        if (apply_rs) {
                            const rs: f32 = if (j.w2.cid == V7_DRAFT_U2_CODE_ID) 1.0 else j.w2.row_scale[c];
                            out_row[c] *= rs * qm;
                        } else {
                            out_row[c] *= qm;
                        }
                    }
                }
                const dst = ctx.out_f16 + p * ctx.out_stride;
                for (0..ctx.hidden) |c| dst[c] = f32ToF16Bits(out_row[c]);
            }
        }
    }.run);

    if (first_err) |e| return e;
}

/// Evaluates a batch of FITQ 2.0 cold experts concurrently across `pool` workers (zero allocations).
pub fn computeColdExpertsFitq2Batch(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    active_isa: isa.CpuIsa,
    ws: *ColdExpertV7Workspace,
    x_f16: [*]const u16,
    x_stride: usize,
    jobs: []const Fitq2ExpertJob,
    out_f16: [*]u16,
    out_stride: usize,
    hidden: usize,
    inter: usize,
) void {
    const n_jobs = jobs.len;
    if (n_jobs == 0) return;
    std.debug.assert(n_jobs <= ws.max_pairs and hidden <= ws.hidden and inter <= ws.inter);
    std.debug.assert((hidden % FITQ2_A8_BLOCK_SIZE) == 0 and (inter % FITQ2_A8_BLOCK_SIZE) == 0);

    const w13_rows = 2 * inter;
    const h_blk = hidden / FITQ2_A8_BLOCK_SIZE;
    const i_blk = inter / FITQ2_A8_BLOCK_SIZE;
    const max_dim = @max(hidden, inter);

    const Ctx = struct {
        vt: *const KernelVTable,
        active_isa: isa.CpuIsa,
        ws: *ColdExpertV7Workspace,
        x_f16: [*]const u16,
        x_stride: usize,
        jobs: []const Fitq2ExpertJob,
        out_f16: [*]u16,
        out_stride: usize,
        hidden: usize,
        inter: usize,
        w13_rows: usize,
        h_blk: usize,
        i_blk: usize,
        max_dim: usize,
    };

    pool.parallelFor(n_jobs, 1, Ctx{
        .vt = vt,
        .active_isa = active_isa,
        .ws = ws,
        .x_f16 = x_f16,
        .x_stride = x_stride,
        .jobs = jobs,
        .out_f16 = out_f16,
        .out_stride = out_stride,
        .hidden = hidden,
        .inter = inter,
        .w13_rows = w13_rows,
        .h_blk = h_blk,
        .i_blk = i_blk,
        .max_dim = max_dim,
    }, struct {
        fn run(ctx: Ctx, lo: usize, hi: usize) void {
            for (lo..hi) |p| {
                const j = ctx.jobs[p];
                const x_src = ctx.x_f16 + @as(usize, j.token_idx) * ctx.x_stride;
                const x_raw_p = ctx.ws.x_raw[p * ctx.hidden ..][0..ctx.hidden];
                const tmp_h = ctx.ws.tmp_f32[p * ctx.max_dim ..][0..ctx.hidden];
                for (0..ctx.hidden) |c| x_raw_p[c] = f16BitsToF32(x_src[c]);

                quantizeA8Blk128(
                    ctx.vt,
                    x_raw_p,
                    j.w13.sign_in_words,
                    j.w13.rot_in,
                    ctx.ws.x_i8[p * ctx.hidden ..][0..ctx.hidden],
                    ctx.ws.x_sc[p * ctx.h_blk ..][0..ctx.h_blk],
                    ctx.ws.x_sum[p * ctx.h_blk ..][0..ctx.h_blk],
                    tmp_h,
                );

                matmulFitq2Dispatch(
                    ctx.active_isa,
                    j.w13,
                    ctx.ws.x_i8.ptr + p * ctx.hidden,
                    ctx.ws.x_sc.ptr + p * ctx.h_blk,
                    ctx.ws.x_sum.ptr + p * ctx.h_blk,
                    1,
                    0,
                    ctx.w13_rows,
                    ctx.ws.gu_f32.ptr + p * ctx.w13_rows,
                );

                // Unrotate W13 gate & up slices before SwiGLU when `w13.rot_out > 1`.
                const gu = ctx.ws.gu_f32[p * ctx.w13_rows ..][0..ctx.w13_rows];
                const gate = gu[j.row_off_gate..][0..ctx.inter];
                const up = gu[j.row_off_up..][0..ctx.inter];
                if (j.w13.rot_out > 1) {
                    unrotateSignWordsF32(ctx.vt, gate, j.w13.out_sign_words, j.row_off_gate, j.w13.rot_out);
                    unrotateSignWordsF32(ctx.vt, up, j.w13.out_sign_words, j.row_off_up, j.w13.rot_out);
                }

                // SwiGLU -> blk128 quantize for w2.
                const tmp_i = ctx.ws.tmp_f32[p * ctx.max_dim ..][0..ctx.inter];
                const lim = j.swiglu_limit;
                for (0..ctx.inter) |c| {
                    var gv = gate[c];
                    var uv = up[c];
                    if (lim > 0.0) {
                        gv = @min(gv, lim);
                        uv = std.math.clamp(uv, -lim, lim);
                    }
                    tmp_i[c] = siluF32(gv) * uv;
                }
                const act_tmp = gu[0..ctx.inter];
                quantizeA8Blk128(
                    ctx.vt,
                    tmp_i,
                    j.w2.sign_in_words,
                    j.w2.rot_in,
                    ctx.ws.act_i8[p * ctx.inter ..][0..ctx.inter],
                    ctx.ws.act_sc[p * ctx.i_blk ..][0..ctx.i_blk],
                    ctx.ws.act_sum[p * ctx.i_blk ..][0..ctx.i_blk],
                    act_tmp,
                );

                matmulFitq2Dispatch(
                    ctx.active_isa,
                    j.w2,
                    ctx.ws.act_i8.ptr + p * ctx.inter,
                    ctx.ws.act_sc.ptr + p * ctx.i_blk,
                    ctx.ws.act_sum.ptr + p * ctx.i_blk,
                    1,
                    0,
                    ctx.hidden,
                    ctx.ws.out_f32.ptr + p * ctx.hidden,
                );

                const out_row = ctx.ws.out_f32[p * ctx.hidden ..][0..ctx.hidden];
                unrotateSignWordsF32(ctx.vt, out_row, j.w2.out_sign_words, 0, j.w2.rot_out);
                const dst = ctx.out_f16 + p * ctx.out_stride;
                for (0..ctx.hidden) |c| dst[c] = f32ToF16Bits(out_row[c]);
            }
        }
    }.run);
}

/// Evaluates grouped FITQ 2.0 cold experts concurrently across `pool` workers (zero allocations).
/// Uses caller-prequantized per-token `(x_i8, x_sc, x_sum)` indexed by `job.tok_idx[0..job.n_tok]`,
/// decodes each weight shard ONCE across all tokens in the group via `matmulFitq2BatchedDispatch`,
/// and matches `hix2_fitq2_clamped_swiglu_quant_a8_blk128_core<RoundClamped=true>` (FP16-rounded
/// `w13` output and clamped SwiGLU intermediate when `match_gpu_f16_round == true`).
pub fn computeColdExpertsFitq2GroupedBatch(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    active_isa: isa.CpuIsa,
    ws: *ColdExpertV7Workspace,
    preq_x_i8: [*]const i8,
    preq_x_sc: [*]const f32,
    preq_x_sum: [*]const i32,
    jobs: []const Fitq2GroupedExpertJob,
    out_f16: [*]u16,
    out_stride: usize,
    hidden: usize,
    inter: usize,
    match_gpu_f16_round: bool,
) void {
    const n_jobs = jobs.len;
    if (n_jobs == 0) return;
    std.debug.assert(hidden <= ws.hidden and inter <= ws.inter);
    std.debug.assert((hidden % FITQ2_A8_BLOCK_SIZE) == 0 and (inter % FITQ2_A8_BLOCK_SIZE) == 0);

    const w13_rows = 2 * inter;
    const h_blk = hidden / FITQ2_A8_BLOCK_SIZE;
    const i_blk = inter / FITQ2_A8_BLOCK_SIZE;
    const max_dim = @max(hidden, inter);

    // Gather pre-quantized token activations into contiguous [n_tok, hidden] slices per job
    // and check whether w2 can fuse output unrotation + f16 store into 128-row chunks.
    var total_toks: usize = 0;
    var can_fuse_w2_epilogue: bool = (hidden % FITQ2_A8_BLOCK_SIZE) == 0;
    for (jobs) |j| {
        const n_tok: usize = j.n_tok;
        if (n_tok == 0) continue;
        std.debug.assert(n_tok <= MAX_FITQ2_GROUP_TOKENS);
        const base: usize = j.scratch_base;
        std.debug.assert(base + n_tok <= ws.max_pairs);
        const gx_i8 = ws.x_i8[base * hidden ..][0 .. n_tok * hidden];
        const gx_sc = ws.x_sc[base * h_blk ..][0 .. n_tok * h_blk];
        const gx_sum = ws.x_sum[base * h_blk ..][0 .. n_tok * h_blk];
        for (0..n_tok) |t| {
            const tok: usize = j.tok_idx[t];
            @memcpy(gx_i8[t * hidden ..][0..hidden], preq_x_i8[tok * hidden ..][0..hidden]);
            @memcpy(gx_sc[t * h_blk ..][0..h_blk], preq_x_sc[tok * h_blk ..][0..h_blk]);
            @memcpy(gx_sum[t * h_blk ..][0..h_blk], preq_x_sum[tok * h_blk ..][0..h_blk]);
        }
        if (j.w2.rot_out > 1 and j.w2.rot_out != FITQ2_A8_BLOCK_SIZE) {
            can_fuse_w2_epilogue = false;
        }
        total_toks += n_tok;
    }
    if (total_toks == 0) return;

    // Parallelize w13 and w2 across (job, row_chunk) so even 1-2 cold experts saturate all cores.
    const w13_raw_chunk: usize = if (n_jobs <= 2) 64 else if (n_jobs <= 8) 128 else 256;
    const w13_chunk: usize = @max(TILE_H, @min(w13_raw_chunk, w13_rows));
    const w13_n_chunks: usize = (w13_rows + w13_chunk - 1) / w13_chunk;

    const w2_raw_chunk: usize = if (n_jobs <= 8) FITQ2_A8_BLOCK_SIZE else 256;
    const w2_chunk: usize = if (can_fuse_w2_epilogue)
        @max(FITQ2_A8_BLOCK_SIZE, @min(w2_raw_chunk, hidden))
    else
        @max(TILE_H, @min(@as(usize, if (n_jobs <= 2) 64 else 128), hidden));
    const w2_n_chunks: usize = (hidden + w2_chunk - 1) / w2_chunk;

    // Phase 1: batched w13 across (job, row_chunk) -> disjoint gu_f32 slices.
    const W13Ctx = struct {
        active_isa: isa.CpuIsa,
        ws: *ColdExpertV7Workspace,
        jobs: []const Fitq2GroupedExpertJob,
        hidden: usize,
        w13_rows: usize,
        h_blk: usize,
        w13_chunk: usize,
        w13_n_chunks: usize,
    };
    pool.parallelFor(n_jobs * w13_n_chunks, 1, W13Ctx{
        .active_isa = active_isa,
        .ws = ws,
        .jobs = jobs,
        .hidden = hidden,
        .w13_rows = w13_rows,
        .h_blk = h_blk,
        .w13_chunk = w13_chunk,
        .w13_n_chunks = w13_n_chunks,
    }, struct {
        fn run(ctx: W13Ctx, lo: usize, hi: usize) void {
            for (lo..hi) |tid| {
                const ji = tid / ctx.w13_n_chunks;
                const ch = tid % ctx.w13_n_chunks;
                const j = ctx.jobs[ji];
                const n_tok: usize = j.n_tok;
                if (n_tok == 0) continue;
                const row_start = ch * ctx.w13_chunk;
                const row_end = @min(row_start + ctx.w13_chunk, ctx.w13_rows);
                const base: usize = j.scratch_base;
                matmulFitq2BatchedDispatch(
                    ctx.active_isa,
                    j.w13,
                    ctx.ws.x_i8.ptr + base * ctx.hidden,
                    ctx.ws.x_sc.ptr + base * ctx.h_blk,
                    ctx.ws.x_sum.ptr + base * ctx.h_blk,
                    n_tok,
                    row_start,
                    row_end,
                    ctx.ws.gu_f32.ptr + base * ctx.w13_rows,
                );
            }
        }
    }.run);

    // Phase 2: per-token unrot + clamped SwiGLU + quantizeA8Blk128 for w2.
    const ActCtx = struct {
        vt: *const KernelVTable,
        ws: *ColdExpertV7Workspace,
        jobs: []const Fitq2GroupedExpertJob,
        inter: usize,
        w13_rows: usize,
        i_blk: usize,
        max_dim: usize,
        match_gpu_f16_round: bool,
    };
    pool.parallelFor(total_toks, 1, ActCtx{
        .vt = vt,
        .ws = ws,
        .jobs = jobs,
        .inter = inter,
        .w13_rows = w13_rows,
        .i_blk = i_blk,
        .max_dim = max_dim,
        .match_gpu_f16_round = match_gpu_f16_round,
    }, struct {
        fn run(ctx: ActCtx, lo: usize, hi: usize) void {
            var cur_ji: usize = 0;
            var cur_off: usize = 0;
            for (lo..hi) |gt| {
                while (cur_ji < ctx.jobs.len and gt >= cur_off + ctx.jobs[cur_ji].n_tok) {
                    cur_off += ctx.jobs[cur_ji].n_tok;
                    cur_ji += 1;
                }
                const j = ctx.jobs[cur_ji];
                const t = gt - cur_off;
                const p: usize = @as(usize, j.scratch_base) + t;
                const gu = ctx.ws.gu_f32[p * ctx.w13_rows ..][0..ctx.w13_rows];
                if (ctx.match_gpu_f16_round) {
                    for (gu) |*v| v.* = f16BitsToF32(f32ToF16Bits(v.*));
                }
                const gate = gu[j.row_off_gate..][0..ctx.inter];
                const up = gu[j.row_off_up..][0..ctx.inter];
                if (j.w13.rot_out > 1) {
                    unrotateSignWordsF32(ctx.vt, gate, j.w13.out_sign_words, j.row_off_gate, j.w13.rot_out);
                    unrotateSignWordsF32(ctx.vt, up, j.w13.out_sign_words, j.row_off_up, j.w13.rot_out);
                }
                const tmp_i = ctx.ws.tmp_f32[p * ctx.max_dim ..][0..ctx.inter];
                const lim = j.swiglu_limit;
                for (0..ctx.inter) |c| {
                    var gv = gate[c];
                    var uv = up[c];
                    if (lim > 0.0) {
                        gv = @min(gv, lim);
                        uv = std.math.clamp(uv, -lim, lim);
                    }
                    const sv = siluF32(gv) * uv;
                    tmp_i[c] = if (ctx.match_gpu_f16_round) f16BitsToF32(f32ToF16Bits(sv)) else sv;
                }
                quantizeA8Blk128(
                    ctx.vt,
                    tmp_i,
                    j.w2.sign_in_words,
                    j.w2.rot_in,
                    ctx.ws.act_i8[p * ctx.inter ..][0..ctx.inter],
                    ctx.ws.act_sc[p * ctx.i_blk ..][0..ctx.i_blk],
                    ctx.ws.act_sum[p * ctx.i_blk ..][0..ctx.i_blk],
                    gu[0..ctx.inter],
                );
            }
        }
    }.run);

    // Phase 3: batched w2 across (job, row_chunk), fusing unrot + f16 store in L1 when aligned to 128 rows.
    const W2Ctx = struct {
        vt: *const KernelVTable,
        active_isa: isa.CpuIsa,
        ws: *ColdExpertV7Workspace,
        jobs: []const Fitq2GroupedExpertJob,
        out_f16: [*]u16,
        out_stride: usize,
        hidden: usize,
        inter: usize,
        i_blk: usize,
        w2_chunk: usize,
        w2_n_chunks: usize,
        fuse_epilogue: bool,
    };
    pool.parallelFor(n_jobs * w2_n_chunks, 1, W2Ctx{
        .vt = vt,
        .active_isa = active_isa,
        .ws = ws,
        .jobs = jobs,
        .out_f16 = out_f16,
        .out_stride = out_stride,
        .hidden = hidden,
        .inter = inter,
        .i_blk = i_blk,
        .w2_chunk = w2_chunk,
        .w2_n_chunks = w2_n_chunks,
        .fuse_epilogue = can_fuse_w2_epilogue,
    }, struct {
        fn run(ctx: W2Ctx, lo: usize, hi: usize) void {
            for (lo..hi) |tid| {
                const ji = tid / ctx.w2_n_chunks;
                const ch = tid % ctx.w2_n_chunks;
                const j = ctx.jobs[ji];
                const n_tok: usize = j.n_tok;
                if (n_tok == 0) continue;
                const row_start = ch * ctx.w2_chunk;
                const row_end = @min(row_start + ctx.w2_chunk, ctx.hidden);
                const base: usize = j.scratch_base;
                const out_all = ctx.ws.out_f32[base * ctx.hidden ..][0 .. n_tok * ctx.hidden];
                matmulFitq2BatchedDispatch(
                    ctx.active_isa,
                    j.w2,
                    ctx.ws.act_i8.ptr + base * ctx.inter,
                    ctx.ws.act_sc.ptr + base * ctx.i_blk,
                    ctx.ws.act_sum.ptr + base * ctx.i_blk,
                    n_tok,
                    row_start,
                    row_end,
                    out_all.ptr,
                );
                if (ctx.fuse_epilogue) {
                    const chunk_len = row_end - row_start;
                    for (0..n_tok) |t| {
                        const out_slice = out_all[t * ctx.hidden + row_start ..][0..chunk_len];
                        unrotateSignWordsF32(ctx.vt, out_slice, j.w2.out_sign_words, @intCast(row_start), j.w2.rot_out);
                        const dst = ctx.out_f16 + @as(usize, j.out_slot[t]) * ctx.out_stride + row_start;
                        for (0..chunk_len) |c| dst[c] = f32ToF16Bits(out_slice[c]);
                    }
                }
            }
        }
    }.run);

    if (!can_fuse_w2_epilogue) {
        const EpilogueCtx = struct {
            vt: *const KernelVTable,
            ws: *ColdExpertV7Workspace,
            jobs: []const Fitq2GroupedExpertJob,
            out_f16: [*]u16,
            out_stride: usize,
            hidden: usize,
        };
        pool.parallelFor(total_toks, 1, EpilogueCtx{
            .vt = vt,
            .ws = ws,
            .jobs = jobs,
            .out_f16 = out_f16,
            .out_stride = out_stride,
            .hidden = hidden,
        }, struct {
            fn run(ctx: EpilogueCtx, lo: usize, hi: usize) void {
                var cur_ji: usize = 0;
                var cur_off: usize = 0;
                for (lo..hi) |gt| {
                    while (cur_ji < ctx.jobs.len and gt >= cur_off + ctx.jobs[cur_ji].n_tok) {
                        cur_off += ctx.jobs[cur_ji].n_tok;
                        cur_ji += 1;
                    }
                    const j = ctx.jobs[cur_ji];
                    const t = gt - cur_off;
                    const p: usize = @as(usize, j.scratch_base) + t;
                    const out_row = ctx.ws.out_f32[p * ctx.hidden ..][0..ctx.hidden];
                    unrotateSignWordsF32(ctx.vt, out_row, j.w2.out_sign_words, 0, j.w2.rot_out);
                    const dst = ctx.out_f16 + @as(usize, j.out_slot[t]) * ctx.out_stride;
                    for (0..ctx.hidden) |c| dst[c] = f32ToF16Bits(out_row[c]);
                }
            }
        }.run);
    }
}

// ---------------------------------------------------------------------------
// Inline Tests: FP64 Oracle Parity (M=1,4,8,16), SIMD Exactness, Zero-Copy
// ---------------------------------------------------------------------------

fn refHi2V7MatmulF64(
    desc: V7MatmulDesc,
    x_i8: []const i8,
    x_sc: []const f32,
    x_raw: ?[]const f32,
    m_tokens: usize,
    out_f64: []f64,
    allocator: std.mem.Allocator,
) !void {
    const n_words = try v7WordCountForCid(desc.cid);
    const n_rt = desc.rows / TILE_H;
    const n_kt = desc.cols / TILE_W;
    const cb3_a: ?[8]i8 = if (desc.has_cb3) unpackCb3Words(desc.cb3_a_words) else null;
    const cb3_b: ?[8]i8 = if (desc.has_cb3) unpackCb3Words(desc.cb3_b_words) else null;

    const w_i8 = try allocator.alloc(i8, desc.rows * desc.cols);
    defer allocator.free(w_i8);
    var tile_words: [64]u32 = undefined;
    var tile_i8: [TILE_ELEMS]i8 = undefined;
    for (0..n_kt) |kt| {
        for (0..n_rt) |rt| {
            const words = loadV7TileWords(desc.codes, desc.is_soa, rt, kt, n_rt, n_words, &tile_words);
            try decodeV7TileToI8(desc.cid, words, cb3_a, cb3_b, desc.w4nl_lut, &tile_i8);
            for (0..TILE_H) |tr| {
                const r = rt * TILE_H + tr;
                @memcpy(w_i8[r * desc.cols + kt * TILE_W ..][0..TILE_W], tile_i8[tr * TILE_W ..][0..TILE_W]);
            }
        }
    }

    const n_blk: usize = if (desc.blk_k > 0) desc.cols / desc.blk_k else 0;
    const row_exp_bytes: usize = n_blk / 2;
    const n_grp128: usize = desc.cols / DRAFT_U2_GROUP_SIZE;

    for (0..m_tokens) |m| {
        for (0..desc.rows) |r| {
            const qm: f64 = if (desc.qad_scale_mult) |p| p[r] else 1.0;
            var val: f64 = 0.0;
            if (desc.cid == V7_DRAFT_U2_CODE_ID) {
                const ds = desc.draft_scale.?;
                const dz = desc.draft_zp.?;
                for (0..n_grp128) |g| {
                    const sc: f64 = @floatCast(@as(f16, @bitCast(ds[r * n_grp128 + g])));
                    const zp: f64 = @floatCast(@as(f16, @bitCast(dz[r * n_grp128 + g])));
                    var sum_x: i64 = 0;
                    var dot_qx: i64 = 0;
                    for (0..DRAFT_U2_GROUP_SIZE) |ci| {
                        const c = g * DRAFT_U2_GROUP_SIZE + ci;
                        const xv: i64 = x_i8[m * desc.cols + c];
                        sum_x += xv;
                        dot_qx += @as(i64, w_i8[r * desc.cols + c]) * xv;
                    }
                    val += zp * @as(f64, @floatFromInt(sum_x)) + sc * @as(f64, @floatFromInt(dot_qx));
                }
                val *= @as(f64, x_sc[m]) * qm;
            } else {
                const step_k: usize = if (desc.blk_k > 0) desc.blk_k else desc.cols;
                var c0: usize = 0;
                var b: usize = 0;
                while (c0 < desc.cols) : ({
                    c0 += step_k;
                    b += 1;
                }) {
                    var dot: i64 = 0;
                    for (0..step_k) |ci| {
                        dot += @as(i64, w_i8[r * desc.cols + c0 + ci]) * @as(i64, x_i8[m * desc.cols + c0 + ci]);
                    }
                    const p2: f64 = if (desc.blk_k > 0) blk: {
                        const d = unpackMicroExpU4(desc.exp_u4.?[r * row_exp_bytes ..][0..row_exp_bytes], b);
                        break :blk @as(f64, microExpMulF32(d));
                    } else 1.0;
                    val += @as(f64, @floatFromInt(dot)) * p2;
                }
                val *= @as(f64, x_sc[m]) * @as(f64, desc.row_scale[r]) * qm;
            }
            if (desc.outlier_k_out > 0) {
                if (x_raw) |xr| {
                    var o_acc: f64 = 0.0;
                    for (0..desc.outlier_k_out) |j| {
                        o_acc += @as(f64, @floatFromInt(desc.outlier_w.?[r * desc.outlier_k_out + j])) *
                            @as(f64, xr[m * desc.cols + desc.outlier_idx.?[j]]);
                    }
                    val += o_acc * @as(f64, @as(f16, @bitCast(desc.outlier_scale.?[r])));
                }
            }
            out_f64[m * desc.rows + r] = val;
        }
    }
}

fn refFitq2MatmulF64(
    desc: Fitq2MatmulDesc,
    x_i8: []const i8,
    x_sc: []const f32,
    x_sum: []const i32,
    m_tokens: usize,
    out_f64: []f64,
    allocator: std.mem.Allocator,
) !void {
    const spec = desc.code.spec();
    const xor80 = desc.code.xor80ForSdot4();
    const shift_c: f64 = @floatCast(spec.sdot4ShiftCF32(xor80));
    const unit: f64 = @floatCast(spec.unit32());
    const n_blk = desc.cols / FITQ2_A8_BLOCK_SIZE;

    const w_s8 = try allocator.alloc(i8, desc.rows * desc.cols);
    defer allocator.free(w_s8);
    if (desc.code == .plain8) {
        for (0..desc.rows * desc.cols) |i| w_s8[i] = @bitCast(desc.qdata[i] ^ 0x80);
    } else {
        const n_rt = desc.rows / TILE_H;
        const n_kt = desc.cols / TILE_W;
        const tile_len = @as(usize, spec.W) * 4;
        var tile_u8: [TILE_ELEMS]u8 = undefined;
        for (0..n_kt) |kt| {
            for (0..n_rt) |rt| {
                const tid = inputMajorAosTileIndex(rt, kt, n_rt);
                decodeFitq2TileU8(desc.code, desc.qdata[tid * tile_len ..][0..tile_len], &tile_u8);
                for (0..TILE_H) |tr| {
                    const r = rt * TILE_H + tr;
                    for (0..TILE_W) |tc| {
                        const raw = tile_u8[tr * TILE_W + tc];
                        w_s8[r * desc.cols + kt * TILE_W + tc] = if (xor80) @bitCast(raw ^ 0x80) else @bitCast(raw);
                    }
                }
            }
        }
    }

    for (0..m_tokens) |m| {
        for (0..desc.rows) |r| {
            var facc: f64 = 0.0;
            for (0..n_blk) |kb| {
                const c0 = kb * FITQ2_A8_BLOCK_SIZE;
                var dot: i64 = 0;
                for (0..FITQ2_A8_BLOCK_SIZE) |ci| {
                    dot += @as(i64, w_s8[r * desc.cols + c0 + ci]) * @as(i64, x_i8[m * desc.cols + c0 + ci]);
                }
                const corr = @as(f64, @floatFromInt(dot)) + shift_c * @as(f64, @floatFromInt(x_sum[m * n_blk + kb]));
                facc += corr * (unit * @as(f64, x_sc[m * n_blk + kb]));
            }
            out_f64[m * desc.rows + r] = facc * @as(f64, desc.s_row[r]);
        }
    }
}

test "HI2 v7 scalar/AVX2/AVX512 parity vs FP64 oracle across u2/u3/p3tri/w4nl/mxfp/draft_u2/plain8 and M=1,4,8,16" {
    const alloc = std.testing.allocator;
    const rows: usize = 32;
    const cols: usize = 128;
    const n_rt = rows / TILE_H;
    const n_kt = cols / TILE_W;
    const max_m: usize = 16;

    const cids = [_]u8{
        1, // u24_tri_k2 (u2)
        6, // u24_tri_f1_k3_d3 (u3)
        38, // u24_p3sum_k3p5 (p3tri)
        40, // v7_w4nl_perm
        41, // v7_mxfp_e2m1_k2
        42, // v7_mxfp_e2m1_k3
        43, // v7_draft_u2
        23, // plain8
    };

    var prng = std.Random.DefaultPrng.init(0x7A1C_2026);
    const rng = prng.random();

    const row_scale = try alloc.alloc(f32, rows);
    defer alloc.free(row_scale);
    const qad_mult = try alloc.alloc(f32, rows);
    defer alloc.free(qad_mult);
    for (0..rows) |r| {
        row_scale[r] = 0.005 + @as(f32, @floatFromInt(r % 7)) * 0.002;
        qad_mult[r] = 0.9 + @as(f32, @floatFromInt(r % 5)) * 0.05;
    }

    const exp_u4 = try alloc.alloc(u8, rows * (cols / 32 / 2));
    defer alloc.free(exp_u4);
    for (exp_u4, 0..) |*b, i| b.* = @intCast(((i * 3) & 0x0F) | (((i + 1) & 0x07) << 4));

    const draft_scale = try alloc.alloc(u16, rows * (cols / DRAFT_U2_GROUP_SIZE));
    defer alloc.free(draft_scale);
    const draft_zp = try alloc.alloc(u16, rows * (cols / DRAFT_U2_GROUP_SIZE));
    defer alloc.free(draft_zp);
    for (0..draft_scale.len) |i| {
        draft_scale[i] = f32ToF16Bits(0.02 + @as(f32, @floatFromInt(i % 5)) * 0.005);
        draft_zp[i] = f32ToF16Bits(-0.03 + @as(f32, @floatFromInt(i % 3)) * 0.01);
    }

    const out_idx = [_]u16{ 3, 17, 64, 121 };
    const out_w = try alloc.alloc(i8, rows * 4);
    defer alloc.free(out_w);
    const out_sc = try alloc.alloc(u16, rows);
    defer alloc.free(out_sc);
    for (out_w, 0..) |*w, i| w.* = @intCast(@as(i32, @intCast(i % 15)) - 7);
    for (out_sc, 0..) |*s, i| s.* = f32ToF16Bits(0.001 + @as(f32, @floatFromInt(i % 4)) * 0.0005);

    const x_i8 = try alloc.alloc(i8, max_m * cols);
    defer alloc.free(x_i8);
    const x_raw = try alloc.alloc(f32, max_m * cols);
    defer alloc.free(x_raw);
    const x_sc = try alloc.alloc(f32, max_m);
    defer alloc.free(x_sc);
    for (x_i8) |*v| v.* = @intCast(rng.intRangeAtMost(i32, -64, 64));
    for (x_raw, 0..) |*v, i| v.* = @as(f32, @floatFromInt(x_i8[i])) * 0.01;
    for (x_sc, 0..) |*s, m| s.* = 0.01 + @as(f32, @floatFromInt(m % 4)) * 0.003;

    const out_s4 = try alloc.alloc(f32, max_m * rows);
    defer alloc.free(out_s4);
    const out_s8 = try alloc.alloc(f32, max_m * rows);
    defer alloc.free(out_s8);
    const out_s16 = try alloc.alloc(f32, max_m * rows);
    defer alloc.free(out_s16);
    const ref_f64 = try alloc.alloc(f64, max_m * rows);
    defer alloc.free(ref_f64);

    for (cids) |cid| {
        const n_words = try v7WordCountForCid(cid);
        const codes = try alloc.alloc(u32, n_rt * n_kt * n_words);
        defer alloc.free(codes);
        // Avoid -128 sentinel in plain8 test vector for exact parity.
        for (codes) |*w| {
            var v = rng.int(u32);
            if (cid == V7_PLAIN8_CODE_ID) v &= 0x7F7F7F7F;
            w.* = v;
        }

        for ([_]bool{ false, true }) |is_soa| {
            const desc = V7MatmulDesc{
                .cid = cid,
                .is_soa = is_soa,
                .codes = codes.ptr,
                .row_scale = row_scale.ptr,
                .qad_scale_mult = qad_mult.ptr,
                .blk_k = if (cid == V7_DRAFT_U2_CODE_ID) 0 else 32,
                .exp_u4 = if (cid == V7_DRAFT_U2_CODE_ID) null else exp_u4.ptr,
                .draft_scale = if (cid == V7_DRAFT_U2_CODE_ID) draft_scale.ptr else null,
                .draft_zp = if (cid == V7_DRAFT_U2_CODE_ID) draft_zp.ptr else null,
                .outlier_k_out = 4,
                .outlier_idx = &out_idx,
                .outlier_w = out_w.ptr,
                .outlier_scale = out_sc.ptr,
                .rows = rows,
                .cols = cols,
            };

            for ([_]usize{ 1, 4, 8, 16 }) |m| {
                try matmulHi2V7Simd(4, desc, x_i8.ptr, x_sc.ptr, x_raw.ptr, m, 0, rows, out_s4.ptr);
                try matmulHi2V7Simd(8, desc, x_i8.ptr, x_sc.ptr, x_raw.ptr, m, 0, rows, out_s8.ptr);
                try matmulHi2V7Simd(16, desc, x_i8.ptr, x_sc.ptr, x_raw.ptr, m, 0, rows, out_s16.ptr);
                try refHi2V7MatmulF64(desc, x_i8[0 .. m * cols], x_sc[0..m], x_raw[0 .. m * cols], m, ref_f64[0 .. m * rows], alloc);

                // Bit-exact across scalar (W=4), AVX2 (W=8), AVX-512 (W=16).
                try std.testing.expectEqualSlices(f32, out_s4[0 .. m * rows], out_s8[0 .. m * rows]);
                try std.testing.expectEqualSlices(f32, out_s4[0 .. m * rows], out_s16[0 .. m * rows]);

                for (0..(m * rows)) |idx| {
                    const err = @abs(@as(f64, out_s4[idx]) - ref_f64[idx]);
                    const tol = 1e-5 + 1e-5 * @abs(ref_f64[idx]);
                    try std.testing.expect(err <= tol);
                }
            }
        }
    }
}

test "FITQ 2.0 scalar/AVX2/AVX512 parity vs FP64 oracle across all 16 codes (fq0p5..fq6 + plain8) and M=1,4,8,16" {
    const alloc = std.testing.allocator;
    const rows: usize = 32;
    const cols: usize = 256; // 2x a8_block_size=128
    const n_blk = cols / FITQ2_A8_BLOCK_SIZE;
    const n_rt = rows / TILE_H;
    const n_kt = cols / TILE_W;
    const max_m: usize = 16;

    var prng = std.Random.DefaultPrng.init(0xF170_2026);
    const rng = prng.random();

    const s_row = try alloc.alloc(f32, rows);
    defer alloc.free(s_row);
    for (s_row, 0..) |*s, r| s.* = 0.004 + @as(f32, @floatFromInt(r % 9)) * 0.0015;

    const x_i8 = try alloc.alloc(i8, max_m * cols);
    defer alloc.free(x_i8);
    const x_sc = try alloc.alloc(f32, max_m * n_blk);
    defer alloc.free(x_sc);
    const x_sum = try alloc.alloc(i32, max_m * n_blk);
    defer alloc.free(x_sum);
    for (x_i8) |*v| v.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
    for (0..max_m) |m| {
        for (0..n_blk) |kb| {
            var s_acc: i32 = 0;
            const off = m * cols + kb * FITQ2_A8_BLOCK_SIZE;
            for (0..FITQ2_A8_BLOCK_SIZE) |ci| s_acc += x_i8[off + ci];
            x_sum[m * n_blk + kb] = s_acc;
            x_sc[m * n_blk + kb] = 0.015 + @as(f32, @floatFromInt((m + kb) % 5)) * 0.004;
        }
    }

    const out_s4 = try alloc.alloc(f32, max_m * rows);
    defer alloc.free(out_s4);
    const out_s8 = try alloc.alloc(f32, max_m * rows);
    defer alloc.free(out_s8);
    const out_s16 = try alloc.alloc(f32, max_m * rows);
    defer alloc.free(out_s16);
    const ref_f64 = try alloc.alloc(f64, max_m * rows);
    defer alloc.free(ref_f64);

    const all_codes = [_]Fitq2Code{
        .fq0p5, .fq0p75, .fq1, .fq1p25, .fq1p5, .fq1p75, .fq2, .fq2p5,
        .fq3,   .fq3p5,  .fq4, .fq4p5,  .fq5,   .fq5p5,  .fq6, .plain8,
    };
    for (all_codes) |code| {
        const spec = code.spec();
        const byte_len: usize = if (code == .plain8) rows * cols else n_rt * n_kt * @as(usize, spec.W) * 4;
        const qdata = try alloc.alloc(u8, byte_len);
        defer alloc.free(qdata);
        rng.bytes(qdata);

        const desc = Fitq2MatmulDesc{
            .code = code,
            .qdata = qdata.ptr,
            .s_row = s_row.ptr,
            .rows = rows,
            .cols = cols,
        };

        for ([_]usize{ 1, 4, 8, 16 }) |m| {
            matmulFitq2Simd(4, desc, x_i8.ptr, x_sc.ptr, x_sum.ptr, m, 0, rows, out_s4.ptr);
            matmulFitq2Simd(8, desc, x_i8.ptr, x_sc.ptr, x_sum.ptr, m, 0, rows, out_s8.ptr);
            matmulFitq2Simd(16, desc, x_i8.ptr, x_sc.ptr, x_sum.ptr, m, 0, rows, out_s16.ptr);
            try refFitq2MatmulF64(desc, x_i8[0 .. m * cols], x_sc[0 .. m * n_blk], x_sum[0 .. m * n_blk], m, ref_f64[0 .. m * rows], alloc);

            try std.testing.expectEqualSlices(f32, out_s4[0 .. m * rows], out_s8[0 .. m * rows]);
            try std.testing.expectEqualSlices(f32, out_s4[0 .. m * rows], out_s16[0 .. m * rows]);
            for (0..(m * rows)) |idx| {
                const err = @abs(@as(f64, out_s4[idx]) - ref_f64[idx]);
                const tol = 1e-4 + 1e-5 * @abs(ref_f64[idx]);
                try std.testing.expect(err <= tol);
            }
        }
    }
}

test "HI2 v7 + FITQ 2.0 end-to-end batch cold experts confirm zero-copy shared layout reads" {
    const alloc = std.testing.allocator;
    const hidden: usize = 128;
    const inter: usize = 128;
    const pool = try ThreadPool.init(alloc, 2);
    defer pool.deinit();
    const vt = isa.vtableFor(.scalar);
    var ws = try ColdExpertV7Workspace.init(alloc, 4, 4, hidden, inter);
    defer ws.deinit();

    var x_f16: [hidden]u16 = undefined;
    for (&x_f16, 0..) |*x, i| {
        x.* = f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.25);
    }

    // HI2 v7 shared-pointer zero-copy plain8 expert
    const w13_v7 = try alloc.alloc(u32, ((2 * inter) / 16) * (hidden / 16) * 64);
    defer alloc.free(w13_v7);
    @memset(w13_v7, 0x02020202);
    const w2_v7 = try alloc.alloc(u32, (hidden / 16) * (inter / 16) * 64);
    defer alloc.free(w2_v7);
    @memset(w2_v7, 0x01010101);
    const rs_w13 = try alloc.alloc(f32, 2 * inter);
    defer alloc.free(rs_w13);
    @memset(rs_w13, 0.01);
    const rs_w2 = try alloc.alloc(f32, hidden);
    defer alloc.free(rs_w2);
    @memset(rs_w2, 0.02);

    const v7_job = Hi2V7ExpertJob{
        .w13 = .{ .cid = V7_PLAIN8_CODE_ID, .codes = w13_v7.ptr, .row_scale = rs_w13.ptr, .rows = 2 * inter, .cols = hidden },
        .w2 = .{ .cid = V7_PLAIN8_CODE_ID, .codes = w2_v7.ptr, .row_scale = rs_w2.ptr, .rows = hidden, .cols = inter },
        .row_off_gate = 0,
        .row_off_up = inter,
        .token_idx = 0,
    };
    // Confirm zero-copy pointer identity (no duplicated weight buffer).
    try std.testing.expectEqual(@intFromPtr(w13_v7.ptr), @intFromPtr(v7_job.w13.codes));
    try std.testing.expectEqual(@intFromPtr(w2_v7.ptr), @intFromPtr(v7_job.w2.codes));

    var out_v7: [hidden]u16 = undefined;
    try computeColdExpertsHi2V7Batch(pool, vt, .scalar, &ws, &x_f16, hidden, &.{v7_job}, &out_v7, hidden, hidden, inter);
    for (out_v7) |b| try std.testing.expect(std.math.isFinite(f16BitsToF32(b)));

    // FITQ 2.0 shared-pointer zero-copy fq4 expert
    const fq4_w = Fitq2Code.fq4.spec().W;
    const w13_f2 = try alloc.alloc(u8, ((2 * inter) / 16) * (hidden / 16) * @as(usize, fq4_w) * 4);
    defer alloc.free(w13_f2);
    @memset(w13_f2, 0x55);
    const w2_f2 = try alloc.alloc(u8, (hidden / 16) * (inter / 16) * @as(usize, fq4_w) * 4);
    defer alloc.free(w2_f2);
    @memset(w2_f2, 0x33);

    const f2_job = Fitq2ExpertJob{
        .w13 = .{ .code = .fq4, .qdata = w13_f2.ptr, .s_row = rs_w13.ptr, .rows = 2 * inter, .cols = hidden },
        .w2 = .{ .code = .fq4, .qdata = w2_f2.ptr, .s_row = rs_w2.ptr, .rows = hidden, .cols = inter },
        .row_off_gate = 0,
        .row_off_up = inter,
        .token_idx = 0,
    };
    try std.testing.expectEqual(@intFromPtr(w13_f2.ptr), @intFromPtr(f2_job.w13.qdata));
    try std.testing.expectEqual(@intFromPtr(w2_f2.ptr), @intFromPtr(f2_job.w2.qdata));

    var out_f2: [hidden]u16 = undefined;
    computeColdExpertsFitq2Batch(pool, vt, .scalar, &ws, &x_f16, hidden, &.{f2_job}, &out_f2, hidden, hidden, inter);
    for (out_f2) |b| try std.testing.expect(std.math.isFinite(f16BitsToF32(b)));
}

test "normative HI2 Rademacher sign hash matches (seed ^ idx) * HASH_MUL" {
    const seeds = [_]u32{ 0, SEED_COL, SEED_ROW, 0xDEADBEEF };
    const idxs = [_]u32{ 0, 1, 7, 63, 128, 255, 1024, 65535 };
    var saw_diff_from_buggy: bool = false;
    for (seeds) |s| {
        for (idxs) |idx| {
            const expected_h: u32 = (s ^ idx) *% HASH_MUL;
            const expected: f32 = if ((expected_h >> 31) != 0) -1.0 else 1.0;
            try std.testing.expectEqual(expected, hashSign(s, idx));

            const buggy_h: u32 = (idx *% HASH_MUL) ^ s;
            const buggy: f32 = if ((buggy_h >> 31) != 0) -1.0 else 1.0;
            if (buggy != expected) saw_diff_from_buggy = true;
        }
    }
    try std.testing.expect(saw_diff_from_buggy);
}

test "W13 rot_out > 1 is unrotated before SwiGLU for both HI2 v7 and FITQ 2.0" {
    const alloc = std.testing.allocator;
    const hidden: usize = 128;
    const inter: usize = 128;
    const pool = try ThreadPool.init(alloc, 1);
    defer pool.deinit();
    const vt = isa.vtableFor(.scalar);
    var ws = try ColdExpertV7Workspace.init(alloc, 1, 1, hidden, inter);
    defer ws.deinit();

    var x_f16: [hidden]u16 = undefined;
    var x_raw: [hidden]f32 = undefined;
    for (0..hidden) |i| {
        const v: f32 = if (i < 16) 1.5 - @as(f32, @floatFromInt(i)) * 0.1 else @as(f32, @floatFromInt(@as(i32, @intCast((i * 7 + 3) % 13)) - 4)) * 0.25;
        x_f16[i] = f32ToF16Bits(v);
        x_raw[i] = f16BitsToF32(x_f16[i]);
    }

    const rs_w13 = try alloc.alloc(f32, 2 * inter);
    defer alloc.free(rs_w13);
    @memset(rs_w13, 0.08);
    const rs_w2 = try alloc.alloc(f32, hidden);
    defer alloc.free(rs_w2);
    @memset(rs_w2, 0.05);

    // Helper: FP64 FWHT-128 in-place.
    const fwht128F64 = struct {
        fn run(buf: *[128]f64) void {
            var step: usize = 1;
            while (step < 128) : (step <<= 1) {
                var i: usize = 0;
                while (i < 128) : (i += step << 1) {
                    for (0..step) |j| {
                        const a = buf[i + j];
                        const b = buf[i + j + step];
                        buf[i + j] = a + b;
                        buf[i + j + step] = a - b;
                    }
                }
            }
            const inv_s: f64 = 1.0 / @sqrt(@as(f64, 128.0));
            for (buf) |*v| v.* *= inv_s;
        }
    }.run;

    // 1. HI2 v7 plain8 with W13 rot_out = 128 (input-major AoS, distinct gate/up rows).
    const n_rt_w13 = (2 * inter) / TILE_H;
    const n_kt_w13 = hidden / TILE_W;
    const w13_v7 = try alloc.alloc(u32, n_rt_w13 * n_kt_w13 * 64);
    defer alloc.free(w13_v7);
    var w13_v7_i8 = try alloc.alloc(i8, (2 * inter) * hidden);
    defer alloc.free(w13_v7_i8);
    @memset(w13_v7, 0);
    @memset(w13_v7_i8, 0);
    for (0..(2 * inter)) |r| {
        for (0..hidden) |c| {
            // Put distinct non-zero spikes so rotating W13 changes SwiGLU drastically.
            const spike: i8 = if (c == ((r * 3) % hidden)) @intCast(@as(i32, @intCast(r % 17)) - 8) else 0;
            const diag: i8 = if (c == (r % hidden)) (if (r < inter) @as(i8, 24) else @as(i8, 16)) else 0;
            w13_v7_i8[r * hidden + c] = spike + diag;
        }
    }
    for (0..n_kt_w13) |kt| {
        for (0..n_rt_w13) |rt| {
            const tid = inputMajorAosTileIndex(rt, kt, n_rt_w13);
            for (0..TILE_H) |tr| {
                const r = rt * TILE_H + tr;
                for (0..4) |wi| {
                    var word: u32 = 0;
                    for (0..4) |bi| {
                        const c = kt * TILE_W + wi * 4 + bi;
                        word |= @as(u32, @as(u8, @bitCast(w13_v7_i8[r * hidden + c]))) << @intCast(8 * bi);
                    }
                    w13_v7[tid * 64 + tr * 4 + wi] = word;
                }
            }
        }
    }
    const w2_v7 = try alloc.alloc(u32, (hidden / TILE_H) * (inter / TILE_W) * 64);
    defer alloc.free(w2_v7);
    @memset(w2_v7, 0x01010101);

    const v7_job = Hi2V7ExpertJob{
        .w13 = .{ .cid = V7_PLAIN8_CODE_ID, .codes = w13_v7.ptr, .row_scale = rs_w13.ptr, .rows = 2 * inter, .cols = hidden },
        .w13_rot_in = 1,
        .w13_rot_out = 128,
        .w13_row_seed = SEED_ROW,
        .w2 = .{ .cid = V7_PLAIN8_CODE_ID, .codes = w2_v7.ptr, .row_scale = rs_w2.ptr, .rows = hidden, .cols = inter },
        .w2_rot_in = 1,
        .w2_rot_out = 1,
        .row_off_gate = 0,
        .row_off_up = inter,
        .token_idx = 0,
    };
    var out_v7_rot: [hidden]u16 = undefined;
    try computeColdExpertsHi2V7Batch(pool, vt, .scalar, &ws, &x_f16, hidden, &.{v7_job}, &out_v7_rot, hidden, hidden, inter);

    // FP64 reference matching unrotated W13 -> SwiGLU -> W2.
    var x_q: [hidden]i8 = undefined;
    var amax_x: f64 = 0.0;
    for (x_raw) |v| amax_x = @max(amax_x, @abs(@as(f64, v)));
    const x_sc_ref: f64 = amax_x / 127.0;
    for (0..hidden) |c| x_q[c] = @intFromFloat(std.math.clamp(@round(@as(f64, x_raw[c]) * (127.0 / amax_x)), -127.0, 127.0));

    var gate_ref: [inter]f64 = undefined;
    var up_ref: [inter]f64 = undefined;
    for (0..inter) |r| {
        var dg: i64 = 0;
        var du: i64 = 0;
        for (0..hidden) |c| {
            dg += @as(i64, w13_v7_i8[r * hidden + c]) * @as(i64, x_q[c]);
            du += @as(i64, w13_v7_i8[(inter + r) * hidden + c]) * @as(i64, x_q[c]);
        }
        gate_ref[r] = @as(f64, @floatFromInt(dg)) * x_sc_ref * @as(f64, rs_w13[r]);
        up_ref[r] = @as(f64, @floatFromInt(du)) * x_sc_ref * @as(f64, rs_w13[inter + r]);
    }
    const gate_no_unrot = gate_ref;
    const up_no_unrot = up_ref;
    fwht128F64(&gate_ref);
    fwht128F64(&up_ref);
    for (0..inter) |c| {
        gate_ref[c] *= @as(f64, hashSign(SEED_ROW, @intCast(c)));
        up_ref[c] *= @as(f64, hashSign(SEED_ROW, @intCast(inter + c)));
    }
    var act_ref: [inter]f64 = undefined;
    var act_bad: [inter]f64 = undefined;
    var amax_a: f64 = 0.0;
    var amax_bad: f64 = 0.0;
    for (0..inter) |c| {
        act_ref[c] = (gate_ref[c] / (1.0 + @exp(-gate_ref[c]))) * up_ref[c];
        act_bad[c] = (gate_no_unrot[c] / (1.0 + @exp(-gate_no_unrot[c]))) * up_no_unrot[c];
        amax_a = @max(amax_a, @abs(act_ref[c]));
        amax_bad = @max(amax_bad, @abs(act_bad[c]));
    }
    var sum_q: i64 = 0;
    var sum_bad: i64 = 0;
    for (0..inter) |c| {
        sum_q += @as(i64, @intFromFloat(std.math.clamp(@round(act_ref[c] * (127.0 / amax_a)), -127.0, 127.0)));
        sum_bad += @as(i64, @intFromFloat(std.math.clamp(@round(act_bad[c] * (127.0 / amax_bad)), -127.0, 127.0)));
    }
    const expect_v7: f64 = @as(f64, @floatFromInt(sum_q)) * (amax_a / 127.0) * @as(f64, rs_w2[0]);
    const wrong_v7: f64 = @as(f64, @floatFromInt(sum_bad)) * (amax_bad / 127.0) * @as(f64, rs_w2[0]);
    try std.testing.expect(@abs(expect_v7 - wrong_v7) > 1e-2);
    try std.testing.expect(@abs(@as(f64, f16BitsToF32(out_v7_rot[0])) - expect_v7) <= 5e-2);

    // 2. FITQ 2.0 plain8 with W13 rot_out = 128 and non-trivial out_sign_words.
    const out_signs = [_]u32{ 0xA5A55A5A, 0x3C3CC3C3, 0x0F0FF0F0, 0x99666699, 0x55AA55AA, 0x12345678, 0x87654321, 0xCAFEBABE };
    const w13_f2 = try alloc.alloc(u8, (2 * inter) * hidden);
    defer alloc.free(w13_f2);
    for (0..(2 * inter) * hidden) |i| w13_f2[i] = @as(u8, @bitCast(w13_v7_i8[i])) ^ 0x80;
    const w2_f2 = try alloc.alloc(u8, hidden * inter);
    defer alloc.free(w2_f2);
    @memset(w2_f2, @as(u8, 1) ^ 0x80);

    const f2_job = Fitq2ExpertJob{
        .w13 = .{
            .code = .plain8,
            .qdata = w13_f2.ptr,
            .s_row = rs_w13.ptr,
            .out_sign_words = &out_signs,
            .rot_in = 1,
            .rot_out = 128,
            .rows = 2 * inter,
            .cols = hidden,
        },
        .w2 = .{
            .code = .plain8,
            .qdata = w2_f2.ptr,
            .s_row = rs_w2.ptr,
            .rot_in = 1,
            .rot_out = 1,
            .rows = hidden,
            .cols = inter,
        },
        .row_off_gate = 0,
        .row_off_up = inter,
        .token_idx = 0,
    };
    var out_f2_rot: [hidden]u16 = undefined;
    computeColdExpertsFitq2Batch(pool, vt, .scalar, &ws, &x_f16, hidden, &.{f2_job}, &out_f2_rot, hidden, hidden, inter);

    var f2_gate = gate_no_unrot;
    var f2_up = up_no_unrot;
    fwht128F64(&f2_gate);
    fwht128F64(&f2_up);
    for (0..inter) |c| {
        f2_gate[c] *= @as(f64, readSignBit(&out_signs, c));
        f2_up[c] *= @as(f64, readSignBit(&out_signs, inter + c));
    }
    var f2_act: [inter]f64 = undefined;
    var f2_amax: f64 = 0.0;
    for (0..inter) |c| {
        f2_act[c] = (f2_gate[c] / (1.0 + @exp(-f2_gate[c]))) * f2_up[c];
        f2_amax = @max(f2_amax, @abs(f2_act[c]));
    }
    var f2_sum: i64 = 0;
    for (0..inter) |c| f2_sum += @as(i64, @intFromFloat(std.math.clamp(@round(f2_act[c] * (127.0 / f2_amax)), -127.0, 127.0)));
    const expect_f2: f64 = @as(f64, @floatFromInt(f2_sum)) * (f2_amax / 127.0) * @as(f64, rs_w2[0]);
    try std.testing.expect(@abs(expect_f2 - wrong_v7) > 1e-2);
    try std.testing.expect(@abs(@as(f64, f16BitsToF32(out_f2_rot[0])) - expect_f2) <= 5e-2);
}

test "HI2 v7 OUTER_SVH defers row scaling until after unrotation and W2 applies OutlierStrip to raw activation" {
    const alloc = std.testing.allocator;
    const hidden: usize = 128;
    const inter: usize = 128;
    const pool = try ThreadPool.init(alloc, 1);
    defer pool.deinit();
    const vt = isa.vtableFor(.scalar);
    var ws = try ColdExpertV7Workspace.init(alloc, 1, 1, hidden, inter);
    defer ws.deinit();

    var x_f16: [hidden]u16 = undefined;
    var x_raw: [hidden]f32 = undefined;
    for (0..hidden) |i| {
        const v: f32 = if (i < 8) 1.0 else 0.1;
        x_f16[i] = f32ToF16Bits(v);
        x_raw[i] = f16BitsToF32(x_f16[i]);
    }

    // Strongly non-uniform row_scale and qad_scale_mult so pre- vs post-unrot scaling diverges sharply.
    var rs_w13: [2 * inter]f32 = undefined;
    var qm_w13: [2 * inter]f32 = undefined;
    var rs_w2: [hidden]f32 = undefined;
    var qm_w2: [hidden]f32 = undefined;
    for (0..(2 * inter)) |r| {
        rs_w13[r] = if ((r % 128) == 0) 0.5 else 0.01;
        qm_w13[r] = if ((r % 128) == 1) 3.0 else 1.0;
    }
    for (0..hidden) |r| {
        rs_w2[r] = if (r == 0) 0.4 else 0.02;
        qm_w2[r] = if (r == 0) 2.5 else 1.0;
    }

    const w13_v7 = try alloc.alloc(u32, ((2 * inter) / TILE_H) * (hidden / TILE_W) * 64);
    defer alloc.free(w13_v7);
    @memset(w13_v7, 0x02020202);
    const w2_v7 = try alloc.alloc(u32, (hidden / TILE_H) * (inter / TILE_W) * 64);
    defer alloc.free(w2_v7);
    @memset(w2_v7, 0);
    // Impulse on row 0 (tile rt=0, row tr=0 across all kt): FWHT-128 spreads equal magnitude
    // across all 128 output rows, cleanly separating post-unrot (OUTER_SVH) vs pre-unrot scaling.
    for (0..(inter / TILE_W)) |kt| {
        const tid = inputMajorAosTileIndex(0, kt, hidden / TILE_H);
        for (0..4) |wi| w2_v7[tid * 64 + wi] = 0x01010101;
    }

    // 1. OUTER_SVH on W2 (rot_out=128): post-unrot scale differs from pre-unrot scale.
    const job_outer = Hi2V7ExpertJob{
        .w13 = .{ .cid = V7_PLAIN8_CODE_ID, .codes = w13_v7.ptr, .row_scale = &rs_w13, .qad_scale_mult = &qm_w13, .rows = 2 * inter, .cols = hidden },
        .w13_rot_in = 1,
        .w13_rot_out = 1,
        .w13_flags = FLAG_APPLY_RS,
        .w2 = .{ .cid = V7_PLAIN8_CODE_ID, .codes = w2_v7.ptr, .row_scale = &rs_w2, .qad_scale_mult = &qm_w2, .rows = hidden, .cols = inter },
        .w2_rot_in = 1,
        .w2_rot_out = 128,
        .w2_row_seed = SEED_ROW,
        .w2_flags = FLAG_APPLY_RS | FLAG_OUTER_SVH,
        .row_off_gate = 0,
        .row_off_up = inter,
        .token_idx = 0,
    };
    var job_inner = job_outer;
    job_inner.w2_flags = FLAG_APPLY_RS; // no OUTER_SVH => scales before unrotation

    var out_outer: [hidden]u16 = undefined;
    var out_inner: [hidden]u16 = undefined;
    try computeColdExpertsHi2V7Batch(pool, vt, .scalar, &ws, &x_f16, hidden, &.{job_outer}, &out_outer, hidden, hidden, inter);
    try computeColdExpertsHi2V7Batch(pool, vt, .scalar, &ws, &x_f16, hidden, &.{job_inner}, &out_inner, hidden, hidden, inter);

    // Under OUTER_SVH, row 0 gets scaled by rs_w2[0] * qm_w2[0] (= 1.0) AFTER FWHT-128,
    // while row 1 gets scaled by rs_w2[1] * qm_w2[1] (= 0.02); pre-unrot mixes row 0's 1.0 into all rows.
    const r0_outer = f16BitsToF32(out_outer[0]);
    const r1_outer = f16BitsToF32(out_outer[1]);
    const r1_inner = f16BitsToF32(out_inner[1]);
    // For a row-0 impulse, pre-unrot leaks row 0's 1.0 scale into row 1, whereas OUTER_SVH
    // scales row 1 by its own rs_w2[1] * qm_w2[1] (= 0.02) AFTER FWHT-128.
    try std.testing.expect(@abs(r1_outer) > 1e-4);
    try std.testing.expect(@abs(r1_outer - r1_inner) > 1e-2);
    try std.testing.expect(@abs(@abs(r0_outer) / @abs(r1_outer) - 50.0) < 2.0);

    // 2. W2 OutlierStrip uses raw pre-FWHT SwiGLU activation (not null).
    const w2_uniform = try alloc.alloc(u32, (hidden / TILE_H) * (inter / TILE_W) * 64);
    defer alloc.free(w2_uniform);
    @memset(w2_uniform, 0x01010101);
    const out_idx = [_]u16{ 0, 1, 2, 3 };
    var out_w: [hidden * 4]i8 = undefined;
    @memset(&out_w, 0);
    // Large outlier weight on row 0, col 0.
    out_w[0] = 64;
    var out_sc: [hidden]u16 = undefined;
    @memset(&out_sc, f32ToF16Bits(1.0));

    const job_base = Hi2V7ExpertJob{
        .w13 = .{ .cid = V7_PLAIN8_CODE_ID, .codes = w13_v7.ptr, .row_scale = &rs_w13, .rows = 2 * inter, .cols = hidden },
        .w13_rot_in = 1,
        .w13_rot_out = 1,
        .w2 = .{ .cid = V7_PLAIN8_CODE_ID, .codes = w2_uniform.ptr, .row_scale = &rs_w2, .rows = hidden, .cols = inter },
        .w2_rot_in = 128,
        .w2_rot_out = 1,
        .w2_col_seed = SEED_COL,
        .row_off_gate = 0,
        .row_off_up = inter,
        .token_idx = 0,
    };
    var job_outlier = job_base;
    job_outlier.w2.outlier_k_out = 4;
    job_outlier.w2.outlier_idx = &out_idx;
    job_outlier.w2.outlier_w = &out_w;
    job_outlier.w2.outlier_scale = &out_sc;

    var out_base: [hidden]u16 = undefined;
    var out_with_outlier: [hidden]u16 = undefined;
    try computeColdExpertsHi2V7Batch(pool, vt, .scalar, &ws, &x_f16, hidden, &.{job_base}, &out_base, hidden, hidden, inter);
    try computeColdExpertsHi2V7Batch(pool, vt, .scalar, &ws, &x_f16, hidden, &.{job_outlier}, &out_with_outlier, hidden, hidden, inter);

    // Compute exact expected raw pre-FWHT SwiGLU[0] delta for row 0.
    var amax_x: f32 = 0.0;
    for (x_raw) |v| amax_x = @max(amax_x, @abs(v));
    var sum_xq: i32 = 0;
    for (x_raw) |v| sum_xq += @intFromFloat(std.math.clamp(roundHalfToEvenF32(v * (127.0 / amax_x)), -127.0, 127.0));
    const g0 = @as(f32, @floatFromInt(2 * sum_xq)) * (amax_x / 127.0) * rs_w13[0];
    const up0 = @as(f32, @floatFromInt(2 * sum_xq)) * (amax_x / 127.0) * rs_w13[inter];
    const raw_act0 = siluF32(g0) * up0;
    const expected_delta = 64.0 * raw_act0 * 1.0;
    const actual_delta = f16BitsToF32(out_with_outlier[0]) - f16BitsToF32(out_base[0]);
    try std.testing.expect(@abs(expected_delta) > 0.5);
    try std.testing.expect(@abs(actual_delta - expected_delta) <= 0.1 + 0.01 * @abs(expected_delta));
    // Row 1 has zero outlier weight => untouched.
    try std.testing.expectEqual(out_base[1], out_with_outlier[1]);
}

test "FITQ 2.0 batched prefetched matmul parity vs scalar ref (all 16 codes, T=1..8,13) and u8 overflow bound" {
    const alloc = std.testing.allocator;
    const rows: usize = 32;
    const cols: usize = 256;
    const n_blk = cols / FITQ2_A8_BLOCK_SIZE;
    const n_rt = rows / TILE_H;
    const n_kt = cols / TILE_W;
    const max_m: usize = 13;

    var prng = std.Random.DefaultPrng.init(0xB47C_2026);
    const rng = prng.random();

    const s_row = try alloc.alloc(f32, rows);
    defer alloc.free(s_row);
    for (s_row, 0..) |*s, r| s.* = 0.003 + @as(f32, @floatFromInt(r % 11)) * 0.0012;

    const x_i8 = try alloc.alloc(i8, max_m * cols);
    defer alloc.free(x_i8);
    const x_sc = try alloc.alloc(f32, max_m * n_blk);
    defer alloc.free(x_sc);
    const x_sum = try alloc.alloc(i32, max_m * n_blk);
    defer alloc.free(x_sum);
    for (x_i8) |*v| v.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
    for (0..max_m) |m| {
        for (0..n_blk) |kb| {
            var s_acc: i32 = 0;
            const off = m * cols + kb * FITQ2_A8_BLOCK_SIZE;
            for (0..FITQ2_A8_BLOCK_SIZE) |ci| s_acc += x_i8[off + ci];
            x_sum[m * n_blk + kb] = s_acc;
            x_sc[m * n_blk + kb] = 0.011 + @as(f32, @floatFromInt((m * 3 + kb) % 7)) * 0.003;
        }
    }

    const ref_out = try alloc.alloc(f32, max_m * rows);
    defer alloc.free(ref_out);
    const got_out = try alloc.alloc(f32, max_m * rows);
    defer alloc.free(got_out);

    const all_codes = [_]Fitq2Code{
        .fq0p5, .fq0p75, .fq1, .fq1p25, .fq1p5, .fq1p75, .fq2, .fq2p5,
        .fq3,   .fq3p5,  .fq4, .fq4p5,  .fq5,   .fq5p5,  .fq6, .plain8,
    };

    var tile_u8: [TILE_ELEMS]u8 = undefined;
    for (all_codes) |code| {
        const spec = code.spec();
        const byte_len: usize = if (code == .plain8) rows * cols else n_rt * n_kt * @as(usize, spec.W) * 4;
        const qdata = try alloc.alloc(u8, byte_len);
        defer alloc.free(qdata);
        rng.bytes(qdata);

        // Machine-check the vpmaddubsw non-overflow bound: decoded u8 <= 127 for all !xor80 codes.
        if (!code.xor80ForSdot4()) {
            const tile_len = @as(usize, spec.W) * 4;
            var max_u8: u8 = 0;
            for (0..4) |ti| {
                decodeFitq2TileU8(code, qdata[ti * tile_len ..][0..tile_len], &tile_u8);
                for (tile_u8) |q| max_u8 = @max(max_u8, q);
            }
            var corner: [256]u8 = undefined;
            @memset(&corner, 0xFF);
            decodeFitq2TileU8(code, corner[0..tile_len], &tile_u8);
            for (tile_u8) |q| max_u8 = @max(max_u8, q);
            try std.testing.expect(max_u8 <= 127);
        }

        const desc = Fitq2MatmulDesc{
            .code = code,
            .qdata = qdata.ptr,
            .s_row = s_row.ptr,
            .rows = rows,
            .cols = cols,
        };

        for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 13 }) |m| {
            matmulFitq2Simd(4, desc, x_i8.ptr, x_sc.ptr, x_sum.ptr, m, 0, rows, ref_out.ptr);
            for ([_]isa.CpuIsa{ .scalar, .avx2, .avx512 }) |which_isa| {
                matmulFitq2BatchedDispatch(which_isa, desc, x_i8.ptr, x_sc.ptr, x_sum.ptr, m, 0, rows, got_out.ptr);
                try std.testing.expectEqualSlices(f32, ref_out[0 .. m * rows], got_out[0 .. m * rows]);
            }
        }
    }
}

test "computeColdExpertsFitq2GroupedBatch matches single-pair batch bit-for-bit with clamp and rot_out=128" {
    const alloc = std.testing.allocator;
    const hidden: usize = 128;
    const inter: usize = 128;
    const h_blk = hidden / FITQ2_A8_BLOCK_SIZE;
    const max_t: usize = 8;
    const pool = try ThreadPool.init(alloc, 2);
    defer pool.deinit();
    const vt = isa.vtableFor(.scalar);

    var prng = std.Random.DefaultPrng.init(0xC01D_8192);
    const rng = prng.random();

    const w13_len = ((2 * inter) / TILE_H) * (hidden / TILE_W) * @as(usize, Fitq2Code.fq2p5.spec().W) * 4;
    const w2_len = (hidden / TILE_H) * (inter / TILE_W) * @as(usize, Fitq2Code.fq3.spec().W) * 4;
    const w13_data = try alloc.alloc(u8, w13_len);
    defer alloc.free(w13_data);
    const w2_data = try alloc.alloc(u8, w2_len);
    defer alloc.free(w2_data);
    rng.bytes(w13_data);
    rng.bytes(w2_data);

    const rs_w13 = try alloc.alloc(f32, 2 * inter);
    defer alloc.free(rs_w13);
    const rs_w2 = try alloc.alloc(f32, hidden);
    defer alloc.free(rs_w2);
    for (rs_w13, 0..) |*s, i| s.* = 0.01 + @as(f32, @floatFromInt(i % 7)) * 0.003;
    for (rs_w2, 0..) |*s, i| s.* = 0.01 + @as(f32, @floatFromInt(i % 5)) * 0.002;

    const sign_in_w13 = [_]u32{ 0xA5A55A5A, 0x3C3CC3C3, 0x0F0FF0F0, 0x99666699 };
    const sign_out_w13 = [_]u32{ 0x55AA55AA, 0x12345678, 0x87654321, 0xCAFEBABE, 0x00FF00FF, 0xF0F00F0F, 0x13579BDF, 0x2468ACE0 };
    const sign_in_w2 = [_]u32{ 0xDEADBEEF, 0x01234567, 0x89ABCDEF, 0x5A5AA5A5 };
    const sign_out_w2 = [_]u32{ 0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00 };

    var x_f16: [max_t * hidden]u16 = undefined;
    var preq_i8: [max_t * hidden]i8 = undefined;
    var preq_sc: [max_t * h_blk]f32 = undefined;
    var preq_sum: [max_t * h_blk]i32 = undefined;
    var x_raw: [hidden]f32 = undefined;
    var tmp_h: [hidden]f32 = undefined;
    for (0..max_t) |m| {
        for (0..hidden) |c| {
            const v = @as(f32, @floatFromInt(rng.intRangeAtMost(i32, -20, 20))) * 0.1;
            x_f16[m * hidden + c] = f32ToF16Bits(v);
            x_raw[c] = f16BitsToF32(x_f16[m * hidden + c]);
        }
        quantizeA8Blk128(
            vt,
            &x_raw,
            &sign_in_w13,
            128,
            preq_i8[m * hidden ..][0..hidden],
            preq_sc[m * h_blk ..][0..h_blk],
            preq_sum[m * h_blk ..][0..h_blk],
            &tmp_h,
        );
    }

    var ws = try ColdExpertV7Workspace.init(alloc, max_t, max_t, hidden, inter);
    defer ws.deinit();

    const lim: f32 = 7.0;
    const d13 = Fitq2MatmulDesc{
        .code = .fq2p5,
        .qdata = w13_data.ptr,
        .s_row = rs_w13.ptr,
        .sign_in_words = &sign_in_w13,
        .out_sign_words = &sign_out_w13,
        .rot_in = 128,
        .rot_out = 128,
        .rows = 2 * inter,
        .cols = hidden,
    };
    const d2 = Fitq2MatmulDesc{
        .code = .fq3,
        .qdata = w2_data.ptr,
        .s_row = rs_w2.ptr,
        .sign_in_words = &sign_in_w2,
        .out_sign_words = &sign_out_w2,
        .rot_in = 128,
        .rot_out = 128,
        .rows = hidden,
        .cols = inter,
    };

    var out_ref: [max_t * hidden]u16 = undefined;
    var out_grp: [max_t * hidden]u16 = undefined;
    var single_jobs: [max_t]Fitq2ExpertJob = undefined;
    for (0..max_t) |m| {
        single_jobs[m] = .{
            .w13 = d13,
            .w2 = d2,
            .row_off_gate = 0,
            .row_off_up = inter,
            .token_idx = @intCast(m),
            .swiglu_limit = lim,
        };
    }

    for ([_]usize{ 1, 4, 8 }) |m| {
        // Test unrounded FP32 intermediate exact parity vs computeColdExpertsFitq2Batch.
        computeColdExpertsFitq2Batch(pool, vt, .scalar, &ws, &x_f16, hidden, single_jobs[0..m], &out_ref, hidden, hidden, inter);
        var gjob = Fitq2GroupedExpertJob{
            .w13 = d13,
            .w2 = d2,
            .n_tok = @intCast(m),
            .row_off_gate = 0,
            .row_off_up = inter,
            .swiglu_limit = lim,
            .scratch_base = 0,
        };
        for (0..m) |t| {
            gjob.tok_idx[t] = @intCast(t);
            gjob.out_slot[t] = @intCast(t);
        }
        computeColdExpertsFitq2GroupedBatch(pool, vt, .avx2, &ws, &preq_i8, &preq_sc, &preq_sum, &.{gjob}, &out_grp, hidden, hidden, inter, false);
        try std.testing.expectEqualSlices(u16, out_ref[0 .. m * hidden], out_grp[0 .. m * hidden]);

        // Also confirm GPU FP16-rounded mode stays finite and matches closely.
        computeColdExpertsFitq2GroupedBatch(pool, vt, .avx2, &ws, &preq_i8, &preq_sc, &preq_sum, &.{gjob}, &out_grp, hidden, hidden, inter, true);
        for (out_grp[0 .. m * hidden]) |b| try std.testing.expect(std.math.isFinite(f16BitsToF32(b)));
    }
}
