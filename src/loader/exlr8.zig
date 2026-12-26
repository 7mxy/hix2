// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! EXLR8 (`exlr8-v4`, backward-compatible `exlr8-v2`, `v5`-ready vtable)
//! host manifest, overlay (`qheal` / PR #22 `overrides`), TP slice, checksum,
//! dense-option, and normative codebook loader.
//!
//! Zero new `HIX2_*` environment variables: release discovery picks a unique
//! manifest automatically and only asks for `--manifest <name>` when multiple
//! manifests coexist.
//!
//! Standalone pre-build (Section 13 Phase 2a): this module intentionally ships
//! the verified normative `exlr8-v4` / `exlr8-v2` parser, overlay validator,
//! and codec reference library + unit test suite ahead of production CLI/GPU
//! kernel/serve integration in Section 13 Phase 2b (`model_resolver.zig`,
//! `expert_pager.zig`, `hix2_kir_exlr8.h`, `hix2_exlr8_metal.metal`).

const std = @import("std");
const st = @import("safetensors.zig");
const mxfp = @import("../quant/mxfp.zig");

pub const C_MUL1_BITS: u16 = 0x1EEE;
pub const D_MUL1_BITS: u16 = 0xC931;
pub const C_MUL1_F16: f16 = @bitCast(C_MUL1_BITS);
pub const D_MUL1_F16: f16 = @bitCast(D_MUL1_BITS);

pub const MCG_MUL: u32 = 0xCBAC1FED;
pub const MCG_MASK: u32 = 0x8FFF8FFF;
pub const MCG_XOR: u32 = 0x3B603B60;
pub const MUL1_MUL: u32 = 0x83DCD12D;
pub const PMCGX_MUL2: u32 = 0xBCA14C51;
pub const PMUL1X_MUL1: u32 = 0x13755EC1;
pub const PMUL1X_MUL2: u32 = 0xF8D9B559;

pub const TILE_ELEMS: usize = 256;
pub const BLOCK_ELEMS: usize = 128;

pub const ManifestFormat = enum {
    exlr8_v2_manifest,
    exlr8_v4_manifest,
};

pub const MixingMode = enum {
    none,
    width,
    expert,
    per_expert,

    pub fn fromStr(s: []const u8) !MixingMode {
        if (std.mem.eql(u8, s, "none")) return .none;
        if (std.mem.eql(u8, s, "width")) return .width;
        if (std.mem.eql(u8, s, "expert")) return .expert;
        if (std.mem.eql(u8, s, "per_expert")) return .per_expert;
        return error.UnsupportedMixingMode;
    }
};

pub const ExpertTopology = enum {
    swiglu_3mat,
    latent_moe_2mat,
};

pub const OverlayTerm = enum {
    none,
    qheal,
    overrides,
};

pub const CodebookKind = enum(u8) {
    mcg = 0,
    mul1 = 1,
    pmcgx = 2,
    pmul1x = 3,
    q7x = 4,

    pub fn name(self: CodebookKind) []const u8 {
        return switch (self) {
            .mcg => "mcg",
            .mul1 => "mul1",
            .pmcgx => "pmcgx",
            .pmul1x => "pmul1x",
            .q7x => "q7x",
        };
    }

    pub fn stateBits(self: CodebookKind) u8 {
        return codecVTable(self).state_bits;
    }

    pub fn valsPerState(self: CodebookKind) u8 {
        return codecVTable(self).vals_per_state;
    }
};

pub const CodebookSpec = struct {
    kind: CodebookKind,
    f16_mode: bool = false,

    pub fn validK(self: CodebookSpec, k_x4: u32) bool {
        return codecVTable(self.kind).valid_k_fn(k_x4, self.f16_mode);
    }
};

pub const CodecVTable = struct {
    kind: CodebookKind,
    state_bits: u8,
    vals_per_state: u8,
    supports_f16: bool,
    valid_k_fn: *const fn (k_x4: u32, f16_mode: bool) bool,
    decode_tile_f32_fn: *const fn (f16_mode: bool, k_x4: u32, raw_bytes: []const u8, out: *[TILE_ELEMS]f32) anyerror!void,
};

fn validKMcgMul1(k_x4: u32, f16_mode: bool) bool {
    if (k_x4 == 0 or (k_x4 & 3) != 0) return false;
    const k = k_x4 / 4;
    const max_k: u32 = if (f16_mode) 6 else 5;
    return k >= 1 and k <= max_k;
}

fn validKPmcgPmul(k_x4: u32, f16_mode: bool) bool {
    if (k_x4 == 0 or (k_x4 & 1) != 0) return false;
    const max_x4: u32 = if (f16_mode) 24 else 20;
    return k_x4 >= 2 and k_x4 <= max_x4;
}

fn validKQ7x(k_x4: u32, f16_mode: bool) bool {
    if (f16_mode) return false;
    return k_x4 == 3 or k_x4 == 4 or k_x4 == 5;
}

pub const CODEC_REGISTRY = [_]CodecVTable{
    .{ .kind = .mcg, .state_bits = 16, .vals_per_state = 1, .supports_f16 = true, .valid_k_fn = validKMcgMul1, .decode_tile_f32_fn = decodeMcgTileF32 },
    .{ .kind = .mul1, .state_bits = 16, .vals_per_state = 1, .supports_f16 = true, .valid_k_fn = validKMcgMul1, .decode_tile_f32_fn = decodeMul1TileF32 },
    .{ .kind = .pmcgx, .state_bits = 20, .vals_per_state = 2, .supports_f16 = true, .valid_k_fn = validKPmcgPmul, .decode_tile_f32_fn = decodePmcgxTileF32 },
    .{ .kind = .pmul1x, .state_bits = 20, .vals_per_state = 2, .supports_f16 = true, .valid_k_fn = validKPmcgPmul, .decode_tile_f32_fn = decodePmul1xTileF32 },
    .{ .kind = .q7x, .state_bits = 20, .vals_per_state = 4, .supports_f16 = false, .valid_k_fn = validKQ7x, .decode_tile_f32_fn = decodeQ7xTileF32 },
};

pub fn codecVTable(kind: CodebookKind) *const CodecVTable {
    return &CODEC_REGISTRY[@backingInt(kind)];
}

/// Parses a codebook descriptor string (bare/empty -> `mcg`, `.mul1`, `pmcgx-f16`, `q7x`, etc.).
pub fn parseCodebookSuffix(raw: []const u8) !CodebookSpec {
    const s = if (raw.len > 0 and raw[0] == '.') raw[1..] else raw;
    if (s.len == 0 or std.mem.eql(u8, s, "mcg")) return .{ .kind = .mcg, .f16_mode = false };
    if (std.mem.eql(u8, s, "mcg-f16")) return .{ .kind = .mcg, .f16_mode = true };
    if (std.mem.eql(u8, s, "mul1")) return .{ .kind = .mul1, .f16_mode = false };
    if (std.mem.eql(u8, s, "mul1-f16")) return .{ .kind = .mul1, .f16_mode = true };
    if (std.mem.eql(u8, s, "pmcgx")) return .{ .kind = .pmcgx, .f16_mode = false };
    if (std.mem.eql(u8, s, "pmcgx-f16")) return .{ .kind = .pmcgx, .f16_mode = true };
    if (std.mem.eql(u8, s, "pmul1x")) return .{ .kind = .pmul1x, .f16_mode = false };
    if (std.mem.eql(u8, s, "pmul1x-f16")) return .{ .kind = .pmul1x, .f16_mode = true };
    if (std.mem.eql(u8, s, "q7x")) return .{ .kind = .q7x, .f16_mode = false };
    return error.UnsupportedCodebook;
}

/// Parses a width token like `"k3"` -> `12`, `"k1p5"` -> `6`, `"k0p75"` -> `3`, `"k6"` -> `24`.
pub fn parseKToken(raw: []const u8) !u32 {
    if (raw.len < 2 or raw[0] != 'k') return error.InvalidKToken;
    const body = raw[1..];
    if (std.mem.indexOfScalar(u8, body, 'p')) |p_idx| {
        const whole = try std.fmt.parseInt(u32, body[0..p_idx], 10);
        const frac_s = body[p_idx + 1 ..];
        const frac_x4: u32 = if (std.mem.eql(u8, frac_s, "25"))
            1
        else if (std.mem.eql(u8, frac_s, "5"))
            2
        else if (std.mem.eql(u8, frac_s, "75"))
            3
        else
            return error.InvalidKToken;
        const scaled = std.math.mul(u32, whole, 4) catch return error.InvalidKToken;
        return std.math.add(u32, scaled, frac_x4) catch return error.InvalidKToken;
    }
    const whole = try std.fmt.parseInt(u32, body, 10);
    return std.math.mul(u32, whole, 4) catch return error.InvalidKToken;
}

pub fn tileByteLen(k_x4: u32) usize {
    return @as(usize, k_x4) * 8;
}

// ---------------------------------------------------------------------------
// E4M3FN rounding & normative codebook state decoders
// ---------------------------------------------------------------------------

pub fn roundF16ViaE4m3(v: f16) f16 {
    const f: f32 = @floatCast(v);
    const b = mxfp.f32ToFp8E4m3(f);
    return @floatCast(mxfp.fp8E4m3ToF32(b));
}

pub fn roundF16ToE4m3Byte(v: f16) u8 {
    return mxfp.f32ToFp8E4m3(@floatCast(v));
}

pub fn decodeMcgStateF16(s: u16, f16_mode: bool) f16 {
    const x: u32 = ((@as(u32, s) *% MCG_MUL) & MCG_MASK) ^ MCG_XOR;
    const lo: f16 = @bitCast(@as(u16, @truncate(x)));
    const hi: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
    const sum: f16 = lo + hi;
    return if (f16_mode) sum else roundF16ViaE4m3(sum);
}

inline fn sumBytesU32(x: u32) u32 {
    return (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF);
}

pub fn decodeMul1StateI16(s: u16) i16 {
    const x: u32 = @as(u32, s) *% MUL1_MUL;
    return @as(i16, @intCast(sumBytesU32(x))) - 510;
}

pub fn decodeMul1StateF16(s: u16, f16_mode: bool) f16 {
    const x: u32 = @as(u32, s) *% MUL1_MUL;
    const sb = sumBytesU32(x);
    if (f16_mode) {
        const diff: i32 = @as(i32, @intCast(sb)) - 510;
        return @as(f16, @floatFromInt(diff)) * C_MUL1_F16;
    }
    const base: f16 = @floatFromInt(1024 + sb);
    const v: f16 = @mulAdd(f16, base, C_MUL1_F16, D_MUL1_F16);
    return roundF16ViaE4m3(v);
}

pub fn decodeMul1StateRawF16(s: u16) f16 {
    const x: u32 = @as(u32, s) *% MUL1_MUL;
    const base: f16 = @floatFromInt(1024 + sumBytesU32(x));
    return @mulAdd(f16, base, C_MUL1_F16, D_MUL1_F16);
}

pub fn decodePmcgxStateF16(w_in: u32, f16_mode: bool) [2]f16 {
    const w = w_in & 0x000F_FFFF;
    const x1: u32 = ((w *% MCG_MUL) & MCG_MASK) ^ MCG_XOR;
    const x2: u32 = ((w *% PMCGX_MUL2) & MCG_MASK) ^ MCG_XOR;
    const x1_lo: f16 = @bitCast(@as(u16, @truncate(x1)));
    const x1_hi: f16 = @bitCast(@as(u16, @truncate(x1 >> 16)));
    const x2_lo: f16 = @bitCast(@as(u16, @truncate(x2)));
    const x2_hi: f16 = @bitCast(@as(u16, @truncate(x2 >> 16)));
    const v0: f16 = x1_lo + x2_hi;
    const v1: f16 = x1_hi + x2_lo;
    if (f16_mode) return .{ v0, v1 };
    return .{ roundF16ViaE4m3(v0), roundF16ViaE4m3(v1) };
}

pub fn decodePmul1xStateI16(w_in: u32) [2]i16 {
    const w = w_in & 0x000F_FFFF;
    const x1: u32 = w *% PMUL1X_MUL1;
    const x2: u32 = w *% PMUL1X_MUL2;
    const s0: u32 = (x1 & 0xFF) + ((x1 >> 8) & 0xFF) + ((x2 >> 16) & 0xFF) + ((x2 >> 24) & 0xFF);
    const s1: u32 = ((x1 >> 16) & 0xFF) + ((x1 >> 24) & 0xFF) + (x2 & 0xFF) + ((x2 >> 8) & 0xFF);
    return .{ @as(i16, @intCast(s0)) - 510, @as(i16, @intCast(s1)) - 510 };
}

pub fn decodePmul1xStateRawF16(w_in: u32) [2]f16 {
    const w = w_in & 0x000F_FFFF;
    const x1: u32 = w *% PMUL1X_MUL1;
    const x2: u32 = w *% PMUL1X_MUL2;
    const s0: u32 = (x1 & 0xFF) + ((x1 >> 8) & 0xFF) + ((x2 >> 16) & 0xFF) + ((x2 >> 24) & 0xFF);
    const s1: u32 = ((x1 >> 16) & 0xFF) + ((x1 >> 24) & 0xFF) + (x2 & 0xFF) + ((x2 >> 8) & 0xFF);
    return .{
        @mulAdd(f16, @as(f16, @floatFromInt(1024 + s0)), C_MUL1_F16, D_MUL1_F16),
        @mulAdd(f16, @as(f16, @floatFromInt(1024 + s1)), C_MUL1_F16, D_MUL1_F16),
    };
}

pub fn decodePmul1xStateF16(w_in: u32, f16_mode: bool) [2]f16 {
    if (f16_mode) {
        const iv = decodePmul1xStateI16(w_in);
        return .{
            @as(f16, @floatFromInt(iv[0])) * C_MUL1_F16,
            @as(f16, @floatFromInt(iv[1])) * C_MUL1_F16,
        };
    }
    const raw = decodePmul1xStateRawF16(w_in);
    return .{ roundF16ViaE4m3(raw[0]), roundF16ViaE4m3(raw[1]) };
}

pub fn decodeQ7xStateI8(w_in: u32) [4]i8 {
    const w = w_in & 0x000F_FFFF;
    const x: u32 = w << 12;
    const h1: u32 = @truncate((@as(u64, x) * @as(u64, PMUL1X_MUL1)) >> 32);
    const h2: u32 = @truncate((@as(u64, x) * @as(u64, PMUL1X_MUL2)) >> 32);
    return .{
        @as(i8, @intCast(@popCount(h1 & 0x3F))) - 3,
        @as(i8, @intCast(@popCount((h1 >> 8) & 0x3F))) - 3,
        @as(i8, @intCast(@popCount(h2 & 0x3F))) - 3,
        @as(i8, @intCast(@popCount((h2 >> 8) & 0x3F))) - 3,
    };
}

// ---------------------------------------------------------------------------
// 16x16 cyclic bit-ring, placement permutation & H128 Sylvester FWHT
// ---------------------------------------------------------------------------

/// Reads `width` bits ending immediately before bit `end_bit` (MSB-first circular
/// stream over little-endian u32 words — equivalent to swapped adjacent LE i16 pairs).
pub fn ringReadBits(raw_bytes: []const u8, end_bit: usize, width: usize) u32 {
    std.debug.assert(width > 0 and width <= 32);
    std.debug.assert(raw_bytes.len >= 4 and (raw_bytes.len & 3) == 0);
    const total_bits = raw_bytes.len * 8;
    const n_words = raw_bytes.len / 4;
    const start_bit = (end_bit + total_bits - width) % total_bits;
    var acc: u32 = 0;
    for (0..width) |b| {
        const pos = (start_bit + b) % total_bits;
        const word_idx = (pos / 32) % n_words;
        const bit_in_word: u5 = @intCast(31 - (pos % 32));
        const word = std.mem.readInt(u32, raw_bytes[word_idx * 4 ..][0..4], .little);
        acc = (acc << 1) | ((word >> bit_in_word) & 1);
    }
    return acc;
}

/// EXLR8 16x16 placement permutation mapping stream position `j` (0..255) to `(row, col)`.
pub fn placementRowCol(j: usize) struct { row: usize, col: usize } {
    const t = j >> 3;
    const i = j & 7;
    const r0 = 2 * (t & 3);
    const c0 = t >> 2;
    const dr = switch (i) {
        0, 4 => @as(usize, 0),
        1, 5 => @as(usize, 1),
        2, 6 => @as(usize, 8),
        else => @as(usize, 9),
    };
    const dc: usize = if (i >= 4) 8 else 0;
    return .{ .row = r0 + dr, .col = c0 + dc };
}

fn decodeMcgTileF32(f16_mode: bool, k_x4: u32, raw_bytes: []const u8, out: *[TILE_ELEMS]f32) !void {
    if (!validKMcgMul1(k_x4, f16_mode)) return error.InvalidCodebookWidth;
    if (raw_bytes.len != tileByteLen(k_x4)) return error.InvalidTileSize;
    const step = k_x4 / 4;
    for (0..TILE_ELEMS) |j| {
        const s: u16 = @truncate(ringReadBits(raw_bytes, (j + 1) * step, 16));
        const rc = placementRowCol(j);
        out[rc.row * 16 + rc.col] = @floatCast(decodeMcgStateF16(s, f16_mode));
    }
}

pub fn decodeMul1StateF32(s: u16, f16_mode: bool) f32 {
    if (f16_mode) {
        return @as(f32, @floatFromInt(decodeMul1StateI16(s))) * @as(f32, @floatCast(C_MUL1_F16));
    }
    return @floatCast(decodeMul1StateF16(s, false));
}

pub fn decodePmul1xStateF32(w_in: u32, f16_mode: bool) [2]f32 {
    if (f16_mode) {
        const iv = decodePmul1xStateI16(w_in);
        const c: f32 = @floatCast(C_MUL1_F16);
        return .{
            @as(f32, @floatFromInt(iv[0])) * c,
            @as(f32, @floatFromInt(iv[1])) * c,
        };
    }
    const v = decodePmul1xStateF16(w_in, false);
    return .{ @floatCast(v[0]), @floatCast(v[1]) };
}

fn decodeMul1TileF32(f16_mode: bool, k_x4: u32, raw_bytes: []const u8, out: *[TILE_ELEMS]f32) !void {
    if (!validKMcgMul1(k_x4, f16_mode)) return error.InvalidCodebookWidth;
    if (raw_bytes.len != tileByteLen(k_x4)) return error.InvalidTileSize;
    const step = k_x4 / 4;
    for (0..TILE_ELEMS) |j| {
        const s: u16 = @truncate(ringReadBits(raw_bytes, (j + 1) * step, 16));
        const rc = placementRowCol(j);
        out[rc.row * 16 + rc.col] = decodeMul1StateF32(s, f16_mode);
    }
}

fn decodePmcgxTileF32(f16_mode: bool, k_x4: u32, raw_bytes: []const u8, out: *[TILE_ELEMS]f32) !void {
    if (!validKPmcgPmul(k_x4, f16_mode)) return error.InvalidCodebookWidth;
    if (raw_bytes.len != tileByteLen(k_x4)) return error.InvalidTileSize;
    const step = k_x4 / 2;
    for (0..TILE_ELEMS / 2) |p| {
        const w = ringReadBits(raw_bytes, (p + 1) * step, 20);
        const vals = decodePmcgxStateF16(w, f16_mode);
        const rc0 = placementRowCol(2 * p);
        const rc1 = placementRowCol(2 * p + 1);
        out[rc0.row * 16 + rc0.col] = @floatCast(vals[0]);
        out[rc1.row * 16 + rc1.col] = @floatCast(vals[1]);
    }
}

fn decodePmul1xTileF32(f16_mode: bool, k_x4: u32, raw_bytes: []const u8, out: *[TILE_ELEMS]f32) !void {
    if (!validKPmcgPmul(k_x4, f16_mode)) return error.InvalidCodebookWidth;
    if (raw_bytes.len != tileByteLen(k_x4)) return error.InvalidTileSize;
    const step = k_x4 / 2;
    for (0..TILE_ELEMS / 2) |p| {
        const w = ringReadBits(raw_bytes, (p + 1) * step, 20);
        const vals = decodePmul1xStateF32(w, f16_mode);
        const rc0 = placementRowCol(2 * p);
        const rc1 = placementRowCol(2 * p + 1);
        out[rc0.row * 16 + rc0.col] = vals[0];
        out[rc1.row * 16 + rc1.col] = vals[1];
    }
}

fn decodeQ7xTileF32(f16_mode: bool, k_x4: u32, raw_bytes: []const u8, out: *[TILE_ELEMS]f32) !void {
    if (!validKQ7x(k_x4, f16_mode)) return error.InvalidCodebookWidth;
    if (raw_bytes.len != tileByteLen(k_x4)) return error.InvalidTileSize;
    const step = k_x4;
    for (0..TILE_ELEMS / 4) |q| {
        const w = ringReadBits(raw_bytes, (q + 1) * step, 20);
        const vals = decodeQ7xStateI8(w);
        inline for (0..4) |m| {
            const rc = placementRowCol(4 * q + m);
            out[rc.row * 16 + rc.col] = @floatFromInt(vals[m]);
        }
    }
}

pub fn decodeTileF32(spec: CodebookSpec, k_x4: u32, raw_bytes: []const u8, out: *[TILE_ELEMS]f32) !void {
    try codecVTable(spec.kind).decode_tile_f32_fn(spec.f16_mode, k_x4, raw_bytes, out);
}

/// Normalized Sylvester H128 Fast Walsh-Hadamard Transform (`1 / sqrt(128)`).
pub fn h128InplaceF32(vec: *[BLOCK_ELEMS]f32) void {
    var stride: usize = 1;
    while (stride < BLOCK_ELEMS) : (stride <<= 1) {
        var base: usize = 0;
        while (base < BLOCK_ELEMS) : (base += stride * 2) {
            for (0..stride) |i| {
                const a = vec[base + i];
                const b = vec[base + i + stride];
                vec[base + i] = a + b;
                vec[base + i + stride] = a - b;
            }
        }
    }
    const inv_sqrt128: f32 = 1.0 / @sqrt(@as(f32, 128.0));
    for (vec) |*v| v.* *= inv_sqrt128;
}

// ---------------------------------------------------------------------------
// TP/EP sharding ownership & slice paths
// ---------------------------------------------------------------------------

pub fn unitOwnerRank(
    num_units_u: usize,
    expert_idx: usize,
    unit_idx: usize,
    layer_idx: usize,
    tp_world: usize,
) !usize {
    if (tp_world == 0) return error.InvalidTpWorld;
    return (num_units_u * expert_idx + unit_idx + layer_idx) % tp_world;
}

pub fn sharedUnitOwnerRank(
    num_routed_experts: usize,
    num_units_u: usize,
    shared_u_idx: usize,
    layer_idx: usize,
    tp_world: usize,
) !usize {
    if (tp_world == 0) return error.InvalidTpWorld;
    return (num_units_u * num_routed_experts + shared_u_idx + layer_idx) % tp_world;
}

pub fn isValidStoreName(name: []const u8) bool {
    return isValidDenseOption(name);
}

pub fn indexSliceRelPath(
    allocator: std.mem.Allocator,
    tp_world: usize,
    store_name: []const u8,
    rank: usize,
) ![]u8 {
    if (tp_world == 0 or rank >= tp_world) return error.InvalidTpRank;
    if (!isValidStoreName(store_name)) return error.InvalidStoreName;
    return std.fmt.allocPrint(allocator, "index-slices/tp{d}/{s}/rank{d}.safetensors", .{
        tp_world, store_name, rank,
    });
}

pub const BundledSliceKey = struct {
    tp_world: usize,
    store: []const u8,
    rank: usize,
    tensor_name: []const u8,
};

/// Parses `"slices.tpN.<store>.rankR.<tensor>"` inside packed manifest safetensors.
pub fn parseBundledSliceKey(name: []const u8) ?BundledSliceKey {
    const prefix = "slices.tp";
    if (!std.mem.startsWith(u8, name, prefix)) return null;
    const after_tp = name[prefix.len..];
    const dot1 = std.mem.indexOfScalar(u8, after_tp, '.') orelse return null;
    const tp_world = std.fmt.parseInt(usize, after_tp[0..dot1], 10) catch return null;
    if (tp_world == 0) return null;

    const after_tp_dot = after_tp[dot1 + 1 ..];
    const dot2 = std.mem.indexOfScalar(u8, after_tp_dot, '.') orelse return null;
    const store = after_tp_dot[0..dot2];
    if (store.len == 0) return null;

    const after_store = after_tp_dot[dot2 + 1 ..];
    if (!std.mem.startsWith(u8, after_store, "rank")) return null;
    const after_rank = after_store["rank".len..];
    const dot3 = std.mem.indexOfScalar(u8, after_rank, '.') orelse return null;
    const rank = std.fmt.parseInt(usize, after_rank[0..dot3], 10) catch return null;
    if (rank >= tp_world) return null;

    const tensor_name = after_rank[dot3 + 1 ..];
    if (tensor_name.len == 0) return null;
    return .{
        .tp_world = tp_world,
        .store = store,
        .rank = rank,
        .tensor_name = tensor_name,
    };
}

// ---------------------------------------------------------------------------
// Checksums (xxhash64 seed 0) & dense format validation
// ---------------------------------------------------------------------------

pub fn unitXxh64(
    trellis_bytes: []const u8,
    chan_f16_bytes: []const u8,
    block_f16_bytes: []const u8,
    codebook_id_opt: ?u8,
) u64 {
    var h = std.hash.XxHash64.init(0);
    h.update(trellis_bytes);
    h.update(chan_f16_bytes);
    h.update(block_f16_bytes);
    if (codebook_id_opt) |cb| {
        const b = [_]u8{cb};
        h.update(&b);
    }
    return h.final();
}

pub fn nativeUnitXxh64(store_bytes: []const u8) u64 {
    return std.hash.XxHash64.hash(0, store_bytes);
}

pub fn isPadTensorName(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "__pad.");
}

pub fn isValidDenseOption(name: []const u8) bool {
    if (name.len == 0) return false;
    const first = name[0];
    if (!std.ascii.isAlphanumeric(first)) return false;
    for (name) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '.' or c == '_' or c == '-')) return false;
    }
    return !std.mem.eql(u8, name, ".") and !std.mem.eql(u8, name, "..");
}

pub const DenseFormat = enum {
    trellis,
    int4_g32,
    int8_g,
    mxfp8,
    fp8_b128,
    fp8_b32,
    fp8_row,
    bf16,
    fp32,

    pub fn parse(raw: []const u8, is_v2_file: bool) !DenseFormat {
        if (is_v2_file) return error.MatricesInV2Forbidden;
        if (std.mem.startsWith(u8, raw, "row-trellis")) return error.UnsupportedDenseFormat;
        if (std.mem.startsWith(u8, raw, "trellis")) return .trellis;
        if (std.mem.eql(u8, raw, "int4 g32")) return .int4_g32;
        if (std.mem.startsWith(u8, raw, "int8 g")) return .int8_g;
        if (std.mem.eql(u8, raw, "mxfp8")) return .mxfp8;
        if (std.mem.eql(u8, raw, "fp8 b128")) return .fp8_b128;
        if (std.mem.eql(u8, raw, "fp8 b32")) return .fp8_b32;
        if (std.mem.eql(u8, raw, "fp8 row")) return .fp8_row;
        if (std.mem.eql(u8, raw, "bf16")) return .bf16;
        if (std.mem.eql(u8, raw, "fp32")) return .fp32;
        return error.UnsupportedDenseFormat;
    }
};

/// Validates dense `int8 gG` (`G in {16,32,64,128}`): refuses `-128` (`0x80`) and negative/non-finite F16 scales.
pub fn validateDenseInt8Group(
    q8_bytes: []const u8,
    s8_f16_bytes: []const u8,
    group_size: usize,
) !void {
    switch (group_size) {
        16, 32, 64, 128 => {},
        else => return error.InvalidGroupSize,
    }
    if (q8_bytes.len == 0 or (q8_bytes.len % group_size) != 0) return error.InvalidGroupShape;
    const expected_groups = q8_bytes.len / group_size;
    if (s8_f16_bytes.len != expected_groups * 2) return error.InvalidScaleShape;
    for (q8_bytes) |b| {
        if (b == 0x80) return error.Int8Negative128Forbidden;
    }
    for (0..expected_groups) |g| {
        const bits = std.mem.readInt(u16, s8_f16_bytes[g * 2 ..][0..2], .little);
        const f: f32 = mxfp.f16BitsToF32(bits);
        if (!std.math.isFinite(f) or f < 0.0) return error.InvalidScaleValue;
    }
}

/// Validates mixed-codebook file metadata (`;`-separated descriptor list) and
/// per-expert IDs, returning an ID-indexed slice (`table[id]`).
/// Supports either explicit `<id>=<codebook>` / `<id>:<codebook>` entries
/// (preserving out-of-order and sparse IDs while rejecting duplicates, invalid
/// IDs, and mixed implicit/explicit lists) or contiguous bare descriptors.
pub fn validateMixedCodebookFile(
    allocator: std.mem.Allocator,
    codebooks_meta: []const u8,
    expert_cb_ids: []const u8,
    shared_cb_id_opt: ?u8,
) ![]?CodebookSpec {
    var slots: [256]?CodebookSpec = @splat(null);
    var count: usize = 0;
    var max_id: usize = 0;
    var next_implicit: usize = 0;
    var mode: enum { unset, implicit, explicit } = .unset;

    var it = std.mem.splitScalar(u8, codebooks_meta, ';');
    while (it.next()) |raw_part| {
        const part = std.mem.trim(u8, raw_part, " \t");
        if (part.len == 0) continue;

        var id_usize: usize = undefined;
        var spec_str: []const u8 = undefined;
        if (std.mem.indexOfAny(u8, part, "=:")) |sep| {
            if (mode == .implicit) return error.InvalidCodebookId;
            mode = .explicit;
            const id_str = std.mem.trim(u8, part[0..sep], " \t");
            const id_u8 = std.fmt.parseInt(u8, id_str, 10) catch return error.InvalidCodebookId;
            id_usize = id_u8;
            spec_str = std.mem.trim(u8, part[sep + 1 ..], " \t");
        } else {
            if (mode == .explicit) return error.InvalidCodebookId;
            mode = .implicit;
            if (next_implicit >= slots.len) return error.InvalidCodebookId;
            id_usize = next_implicit;
            next_implicit += 1;
            spec_str = part;
        }
        if (slots[id_usize] != null) return error.DuplicateCodebookId;
        slots[id_usize] = try parseCodebookSuffix(spec_str);
        if (id_usize > max_id) max_id = id_usize;
        count += 1;
    }
    if (count == 0) return error.EmptyCodebookTable;
    for (expert_cb_ids) |id| {
        if (id > max_id or slots[id] == null) return error.CodebookIdOutOfBounds;
    }
    if (shared_cb_id_opt) |sid| {
        if (sid > max_id or slots[sid] == null) return error.CodebookIdOutOfBounds;
    }
    const out = try allocator.alloc(?CodebookSpec, max_id + 1);
    @memcpy(out, slots[0 .. max_id + 1]);
    return out;
}

// ---------------------------------------------------------------------------
// qheal / PR #22 overrides validation & base-first xxhash64 verification
// ---------------------------------------------------------------------------

pub const OverlayNamespace = enum {
    dense,
    vocab,
    extra,
    experts,
};

fn isDigits(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| {
        if (!std.ascii.isDigit(c)) return false;
    }
    return true;
}

fn isDiscreteOrForbiddenLeaf(name: []const u8) bool {
    const exact_or_suffix = [_][]const u8{
        ".trellis",
        ".rows",
        ".q4",
        ".q8",
        ".fp8",
        ".bf16",
        ".fp32",
        ".index",
        ".checksum",
        "signs.in",
        "signs.out",
        "heldout_tokens",
    };
    for (exact_or_suffix) |tok| {
        if (std.mem.eql(u8, name, tok) or std.mem.endsWith(u8, name, tok)) return true;
    }
    if (std.mem.indexOf(u8, name, "trellis.") != null) return true;
    if (std.mem.indexOf(u8, name, "err_") != null) return true;
    if (std.mem.indexOf(u8, name, ".record") != null or std.mem.eql(u8, name, "record")) return true;
    if (std.mem.indexOf(u8, name, ".index.") != null) return true;
    if (std.mem.indexOf(u8, name, ".checksum.") != null) return true;
    if (std.mem.indexOf(u8, name, ".signs.in") != null or std.mem.indexOf(u8, name, ".signs.out") != null) return true;
    return false;
}

fn isEligibleScaleLeaf(name: []const u8) bool {
    const scale_suffixes = [_][]const u8{
        ".suh",
        ".svh",
        ".s4",
        ".s8",
        ".scale",
        ".e8m0",
        ".su_block",
        ".sv_block",
        ".weight",
        ".bias",
        ".norm",
    };
    for (scale_suffixes) |sfx| {
        if (std.mem.endsWith(u8, name, sfx)) return true;
    }
    return false;
}

/// Checks whether a tensor name inside a packed manifest safetensors is an
/// eligible `qheal` / `overrides` scale/side-vector overlay (rejecting discrete codes).
pub fn classifyOverlayTensor(name: []const u8) !OverlayNamespace {
    if (isPadTensorName(name)) return error.PaddingTensorSkipped;
    var ns: OverlayNamespace = undefined;
    var leaf: []const u8 = undefined;

    if (std.mem.startsWith(u8, name, "dense.L")) {
        const rest = name["dense.L".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.InvalidOverlayNamespace;
        if (!isDigits(rest[0..dot])) return error.InvalidOverlayNamespace;
        leaf = rest[dot + 1 ..];
        ns = .dense;
    } else if (std.mem.startsWith(u8, name, "vocab.")) {
        leaf = name["vocab.".len..];
        ns = .vocab;
    } else if (std.mem.startsWith(u8, name, "extra.")) {
        const rest = name["extra.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.InvalidOverlayNamespace;
        if (dot == 0) return error.InvalidOverlayNamespace;
        leaf = rest[dot + 1 ..];
        ns = .extra;
    } else if (std.mem.startsWith(u8, name, "experts.L")) {
        const rest = name["experts.L".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.InvalidOverlayNamespace;
        if (!isDigits(rest[0..dot])) return error.InvalidOverlayNamespace;
        leaf = rest[dot + 1 ..];
        ns = .experts;
    } else {
        return error.InvalidOverlayNamespace;
    }

    if (leaf.len == 0) return error.InvalidOverlayNamespace;
    if (isDiscreteOrForbiddenLeaf(leaf)) return error.DiscreteCodeOverrideForbidden;
    if (!isEligibleScaleLeaf(leaf)) return error.DiscreteCodeOverrideForbidden;
    return ns;
}

pub fn validateFiniteTensorBytes(dtype: st.DType, bytes: []const u8) !void {
    switch (dtype) {
        .f16 => {
            if ((bytes.len & 1) != 0) return error.OverlayShapeMismatch;
            var i: usize = 0;
            while (i < bytes.len) : (i += 2) {
                const bits = std.mem.readInt(u16, bytes[i..][0..2], .little);
                if ((bits & 0x7C00) == 0x7C00) return error.NonFiniteOverlay;
            }
        },
        .bf16 => {
            if ((bytes.len & 1) != 0) return error.OverlayShapeMismatch;
            var i: usize = 0;
            while (i < bytes.len) : (i += 2) {
                const bits = std.mem.readInt(u16, bytes[i..][0..2], .little);
                if ((bits & 0x7F80) == 0x7F80) return error.NonFiniteOverlay;
            }
        },
        .f32 => {
            if ((bytes.len & 3) != 0) return error.OverlayShapeMismatch;
            var i: usize = 0;
            while (i < bytes.len) : (i += 4) {
                const v: f32 = @bitCast(std.mem.readInt(u32, bytes[i..][0..4], .little));
                if (!std.math.isFinite(v)) return error.NonFiniteOverlay;
            }
        },
        .f64 => {
            if ((bytes.len & 7) != 0) return error.OverlayShapeMismatch;
            var i: usize = 0;
            while (i < bytes.len) : (i += 8) {
                const v: f64 = @bitCast(std.mem.readInt(u64, bytes[i..][0..8], .little));
                if (!std.math.isFinite(v)) return error.NonFiniteOverlay;
            }
        },
        .f8_e4m3 => {
            for (bytes) |b| {
                if ((b & 0x7F) == 0x7F) return error.NonFiniteOverlay;
            }
        },
        .f8_e8m0 => {
            for (bytes) |b| {
                if (b == 0xFF) return error.NonFiniteOverlay;
            }
        },
        else => return error.DiscreteCodeOverrideForbidden,
    }
}

pub const BaseUnitRef = struct {
    name: []const u8,
    trellis_bytes: []const u8,
    chan_f16_bytes: []const u8,
    block_f16_bytes: []const u8,
    codebook_id: ?u8 = null,
    expected_xxh64: u64,
};

pub const MutableTensorSlot = struct {
    name: []const u8,
    dtype: st.DType,
    shape: []const usize,
    data: []u8,
};

pub const OverlayPatch = struct {
    name: []const u8,
    dtype: st.DType,
    shape: []const usize,
    bytes: []const u8,
};

// ---------------------------------------------------------------------------
// ABI mirrors (match abi/common/hix2_exlr8_abi.h byte-for-byte)
// ---------------------------------------------------------------------------

pub const ABI_VERSION: u32 = 5;

pub const CB_MCG: u32 = 0;
pub const CB_MUL1: u32 = 1;
pub const CB_PMCGX: u32 = 2;
pub const CB_PMUL1X: u32 = 3;
pub const CB_Q7X: u32 = 4;

pub const LAYOUT_ROW_MAJOR_TILES: u32 = 0;
pub const LAYOUT_INPUT_MAJOR_TILES: u32 = 1;

pub const FLAG_F16_MODE: u32 = 1 << 0;
pub const FLAG_OUT_F32: u32 = 1 << 1;
pub const FLAG_USE_SLC: u32 = 1 << 2;
pub const FLAG_APPLY_FWHT_IN: u32 = 1 << 3;
pub const FLAG_APPLY_FWHT_OUT: u32 = 1 << 4;
pub const FLAG_QHEAL_REPLACE: u32 = 1 << 5;
pub const FLAG_QHEAL_F16: u32 = 1 << 6;
pub const FLAG_QHEAL_ADD_MODE: u32 = 1 << 7;
pub const FLAG_X_F32: u32 = 1 << 8;

pub const MAX_QHEAL_LORA_RANK: u32 = 256;

pub const Hix2Exlr8SparseEntry = extern struct {
    row: u32,
    col: u32,
    value: f32,
    pad: u32 = 0,
};

pub const Hix2Exlr8QhealOverlayDesc = extern struct {
    sparse_va: u64 = 0,
    lora_a_va: u64 = 0,
    lora_b_va: u64 = 0,
    n_rows: u32,
    k_cols: u32,
    sparse_count: u32 = 0,
    lora_rank: u32 = 0,
    lora_alpha: f32 = 1.0,
    flags: u32 = 0,
    pad0: u64 = 0,
    pad1: u64 = 0,
};

pub const Hix2Exlr8Desc = extern struct {
    tiles_va: u64,
    row_scale_va: u64 = 0,
    col_scale_va: u64 = 0,
    tile_scale_va: u64 = 0,
    n_rows: u32,
    k_cols: u32,
    codebook: u32,
    k_x4: u32,
    layout: u32 = LAYOUT_ROW_MAJOR_TILES,
    flags: u32 = 0,
    scalar_scale: f32 = 1.0,
    pad0: u32 = 0,
};

pub const Hix2Exlr8DequantArgs = extern struct {
    desc_va: u64,
    out_va: u64,
    out_stride: u32 = 0,
    flags: u32 = 0,
    pad0: u64 = 0,
};

pub const Hix2Exlr8MatmulArgs = extern struct {
    desc_va: u64,
    x_va: u64,
    out_va: u64,
    overlay_va: u64 = 0,
    m_tokens: u32,
    x_stride: u32 = 0,
    out_stride: u32 = 0,
    flags: u32 = 0,
    split_k: u32 = 1,
    pad0: u32 = 0,
    pad1: u64 = 0,
};

pub const Hix2Exlr8QhealApplyArgs = extern struct {
    overlay_va: u64,
    x_va: u64 = 0,
    dst_va: u64,
    m_tokens: u32 = 0,
    x_stride: u32 = 0,
    dst_stride: u32 = 0,
    flags: u32 = 0,
    pad0: u64 = 0,
    pad1: u64 = 0,
    pad2: u64 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Hix2Exlr8SparseEntry) == 16);
    std.debug.assert(@sizeOf(Hix2Exlr8QhealOverlayDesc) == 64);
    std.debug.assert(@sizeOf(Hix2Exlr8Desc) == 64);
    std.debug.assert(@sizeOf(Hix2Exlr8DequantArgs) == 32);
    std.debug.assert(@sizeOf(Hix2Exlr8MatmulArgs) == 64);
    std.debug.assert(@sizeOf(Hix2Exlr8QhealApplyArgs) == 64);
}

// ---------------------------------------------------------------------------
// qheal sparse & low-rank overlay validation
// ---------------------------------------------------------------------------

pub const QhealSparseOverlay = struct {
    n_rows: u32,
    k_cols: u32,
    entries: []const Hix2Exlr8SparseEntry,
    replace: bool = false,
    expected_shape: ?[]const usize = null,
};

pub const QhealLowRankOverlay = struct {
    n_rows: u32,
    k_cols: u32,
    rank: u32,
    alpha: f32 = 1.0,
    dtype: st.DType = .f32,
    a_shape: []const usize,
    b_shape: []const usize,
    a_bytes: []const u8,
    b_bytes: []const u8,
    max_rank: u32 = MAX_QHEAL_LORA_RANK,
};

pub const QhealOverlay = struct {
    n_rows: u32,
    k_cols: u32,
    sparse: ?QhealSparseOverlay = null,
    low_rank: ?QhealLowRankOverlay = null,
};

/// Validates a sparse COO `qheal` overlay:
/// - non-empty target shape (and optional 2D expected shape match)
/// - `row < n_rows` and `col < k_cols`
/// - strictly ascending unique `(row, col)` ordering (rejects unsorted & duplicates)
/// - finite float values (rejects NaN / +-Inf)
pub fn validateQhealSparseOverlay(ov: QhealSparseOverlay) !void {
    if (ov.n_rows == 0 or ov.k_cols == 0) return error.OverlayShapeMismatch;
    if (ov.expected_shape) |shape| {
        if (shape.len != 2) return error.OverlayRankMismatch;
        if (shape[0] != ov.n_rows or shape[1] != ov.k_cols) return error.OverlayShapeMismatch;
    }

    var prev_row: u32 = 0;
    var prev_col: u32 = 0;
    for (ov.entries, 0..) |e, i| {
        if (e.row >= ov.n_rows or e.col >= ov.k_cols) return error.OverlayIndexOutOfBounds;
        if (!std.math.isFinite(e.value)) return error.NonFiniteOverlay;
        if (i > 0) {
            if (e.row < prev_row or (e.row == prev_row and e.col < prev_col)) {
                return error.UnsortedOverlayIndex;
            }
            if (e.row == prev_row and e.col == prev_col) {
                return error.DuplicateOverlayIndex;
            }
        }
        prev_row = e.row;
        prev_col = e.col;
    }
}

/// Validates a low-rank `qheal` overlay (`alpha * B[n_rows, rank] @ A[rank, k_cols]`):
/// - non-empty matrix shape, `1 <= rank <= max_rank`, finite `alpha`
/// - `.f16` or `.f32` dtype only
/// - exact 2D shapes `[rank, k_cols]` and `[n_rows, rank]`
/// - exact overflow-checked byte lengths and all elements finite
pub fn validateQhealLowRankOverlay(ov: QhealLowRankOverlay) !void {
    if (ov.n_rows == 0 or ov.k_cols == 0) return error.OverlayShapeMismatch;
    if (ov.rank == 0 or ov.rank > ov.max_rank) return error.OverlayRankMismatch;
    if (!std.math.isFinite(ov.alpha)) return error.NonFiniteOverlay;

    const elem_bytes: usize = switch (ov.dtype) {
        .f16 => 2,
        .f32 => 4,
        else => return error.OverlayDTypeMismatch,
    };

    if (ov.a_shape.len != 2 or ov.b_shape.len != 2) return error.OverlayRankMismatch;
    if (ov.a_shape[0] != ov.rank or ov.a_shape[1] != ov.k_cols) return error.OverlayShapeMismatch;
    if (ov.b_shape[0] != ov.n_rows or ov.b_shape[1] != ov.rank) return error.OverlayShapeMismatch;

    const a_elems = std.math.mul(usize, ov.rank, ov.k_cols) catch return error.OverlayShapeMismatch;
    const b_elems = std.math.mul(usize, ov.n_rows, ov.rank) catch return error.OverlayShapeMismatch;
    const a_expected_bytes = std.math.mul(usize, a_elems, elem_bytes) catch return error.OverlayShapeMismatch;
    const b_expected_bytes = std.math.mul(usize, b_elems, elem_bytes) catch return error.OverlayShapeMismatch;
    if (ov.a_bytes.len != a_expected_bytes or ov.b_bytes.len != b_expected_bytes) {
        return error.OverlayShapeMismatch;
    }

    try validateFiniteTensorBytes(ov.dtype, ov.a_bytes);
    try validateFiniteTensorBytes(ov.dtype, ov.b_bytes);
}

/// Validates a combined sparse + low-rank `qheal` overlay against target shape `[n_rows, k_cols]`.
pub fn validateQhealOverlay(ov: QhealOverlay) !void {
    if (ov.n_rows == 0 or ov.k_cols == 0) return error.OverlayShapeMismatch;
    if (ov.sparse) |sp| {
        if (sp.n_rows != ov.n_rows or sp.k_cols != ov.k_cols) return error.OverlayShapeMismatch;
        try validateQhealSparseOverlay(sp);
    }
    if (ov.low_rank) |lr| {
        if (lr.n_rows != ov.n_rows or lr.k_cols != ov.k_cols) return error.OverlayShapeMismatch;
        try validateQhealLowRankOverlay(lr);
    }
}

/// Enforces the mandatory EXLR8 overlay ordering:
///   1) Verify unmodified base `xxhash64` checksums FIRST.
///   2) Reject discrete code overrides, bad namespaces, dtype/shape mismatches, and NaN/Inf.
///   3) Apply eligible scale/side-vector overlays in memory.
pub fn verifyBaseAndApplyOverlays(
    base_units: []const BaseUnitRef,
    targets: []MutableTensorSlot,
    overlays: []const OverlayPatch,
) !usize {
    for (base_units) |u| {
        const got = unitXxh64(u.trellis_bytes, u.chan_f16_bytes, u.block_f16_bytes, u.codebook_id);
        if (got != u.expected_xxh64) return error.BaseChecksumMismatch;
    }

    // Pass 2: validate EVERY overlay against target slots before mutating any buffer.
    for (overlays) |ov| {
        if (isPadTensorName(ov.name)) continue;
        if (parseBundledSliceKey(ov.name) != null) continue;
        _ = try classifyOverlayTensor(ov.name);
        try validateFiniteTensorBytes(ov.dtype, ov.bytes);

        var matched = false;
        for (targets) |*dst| {
            if (!std.mem.eql(u8, dst.name, ov.name)) continue;
            if (dst.dtype != ov.dtype) return error.OverlayDTypeMismatch;
            if (!std.mem.eql(usize, dst.shape, ov.shape)) return error.OverlayShapeMismatch;
            if (dst.data.len != ov.bytes.len) return error.OverlayShapeMismatch;
            matched = true;
            break;
        }
        if (!matched) return error.OverlayTargetMissing;
    }

    // Pass 3: apply validated overlays atomically (infallible copies).
    var applied: usize = 0;
    for (overlays) |ov| {
        if (isPadTensorName(ov.name)) continue;
        if (parseBundledSliceKey(ov.name) != null) continue;
        for (targets) |*dst| {
            if (!std.mem.eql(u8, dst.name, ov.name)) continue;
            @memcpy(dst.data, ov.bytes);
            applied += 1;
            break;
        }
    }
    return applied;
}

// ---------------------------------------------------------------------------
// Manifest IR & versioned v2 / v4 / v5-ready parser vtable
// ---------------------------------------------------------------------------

pub const LayerPlan = struct {
    layer_idx: u32,
    store: []u8,
    codebook: ?CodebookSpec = null,
    k_x4: ?u32 = null,
    topology: ExpertTopology = .swiglu_3mat,
    moe_intermediate_size: ?u32 = null,
    shared_u: ?u32 = null,
    deinit_store: bool = true,
};

pub const Manifest = struct {
    allocator: std.mem.Allocator,
    format: ManifestFormat,
    version: u32,
    has_requires: bool,
    mixing: MixingMode,
    overlay_term: OverlayTerm,
    requires_trellis: [][]u8,
    requires_stores: [][]u8,
    dense_options: [][]u8,
    layers: []LayerPlan,
    dense_selections: std.StringHashMap([]u8),
    overlay_tensor_names: [][]u8,
    bundled_slice_names: [][]u8,
    skipped_pad_tensors: usize,

    pub fn deinit(self: *Manifest) void {
        const a = self.allocator;
        for (self.requires_trellis) |s| a.free(s);
        a.free(self.requires_trellis);
        for (self.requires_stores) |s| a.free(s);
        a.free(self.requires_stores);
        for (self.dense_options) |s| a.free(s);
        a.free(self.dense_options);
        for (self.layers) |l| {
            if (l.deinit_store) a.free(l.store);
        }
        a.free(self.layers);
        var it = self.dense_selections.iterator();
        while (it.next()) |e| {
            a.free(e.key_ptr.*);
            a.free(e.value_ptr.*);
        }
        self.dense_selections.deinit();
        for (self.overlay_tensor_names) |s| a.free(s);
        a.free(self.overlay_tensor_names);
        for (self.bundled_slice_names) |s| a.free(s);
        a.free(self.bundled_slice_names);
    }

    /// Returns dense directory search order from lowest to highest precedence
    /// (`dense/`, then `dense/<opt0>/`, `dense/<opt1>/`, ...; later wins).
    pub fn denseSearchOrder(self: *const Manifest, allocator: std.mem.Allocator) ![][]u8 {
        var list = try allocator.alloc([]u8, 1 + self.dense_options.len);
        errdefer allocator.free(list);
        var filled: usize = 0;
        errdefer for (list[0..filled]) |p| allocator.free(p);

        list[0] = try allocator.dupe(u8, "dense");
        filled = 1;
        for (self.dense_options, 0..) |opt, i| {
            list[i + 1] = try std.fmt.allocPrint(allocator, "dense/{s}", .{opt});
            filled += 1;
        }
        return list;
    }
};

pub const ManifestVTable = struct {
    format_name: []const u8,
    parse_fn: *const fn (allocator: std.mem.Allocator, root: std.json.ObjectMap) anyerror!Manifest,
};

fn dupStringArray(allocator: std.mem.Allocator, val_opt: ?std.json.Value) ![][]u8 {
    const val = val_opt orelse return try allocator.alloc([]u8, 0);
    const arr = switch (val) {
        .array => |a| a,
        else => return error.InvalidManifest,
    };
    var out = try allocator.alloc([]u8, arr.items.len);
    errdefer allocator.free(out);
    var filled: usize = 0;
    errdefer for (out[0..filled]) |s| allocator.free(s);
    for (arr.items, 0..) |item, i| {
        const s = switch (item) {
            .string => |str| str,
            else => return error.InvalidManifest,
        };
        out[i] = try allocator.dupe(u8, s);
        filled += 1;
    }
    return out;
}

fn parseDenseSection(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    out_opts: *[][]u8,
    out_map: *std.StringHashMap([]u8),
) !void {
    const dv = root.get("dense") orelse {
        out_opts.* = try allocator.alloc([]u8, 0);
        return;
    };
    switch (dv) {
        .array => |arr| {
            var opts: std.ArrayList([]u8) = .empty;
            errdefer {
                for (opts.items) |s| allocator.free(s);
                opts.deinit(allocator);
            }
            for (arr.items) |item| {
                const s = switch (item) {
                    .string => |str| str,
                    else => return error.InvalidManifest,
                };
                if (!isValidDenseOption(s)) return error.InvalidDenseOption;
                try opts.append(allocator, try allocator.dupe(u8, s));
            }
            out_opts.* = try opts.toOwnedSlice(allocator);
        },
        .object => |obj| {
            if (obj.get("options")) |ov| {
                const arr = switch (ov) {
                    .array => |a| a,
                    else => return error.InvalidManifest,
                };
                var opts: std.ArrayList([]u8) = .empty;
                errdefer {
                    for (opts.items) |s| allocator.free(s);
                    opts.deinit(allocator);
                }
                for (arr.items) |item| {
                    const s = switch (item) {
                        .string => |str| str,
                        else => return error.InvalidManifest,
                    };
                    if (!isValidDenseOption(s)) return error.InvalidDenseOption;
                    try opts.append(allocator, try allocator.dupe(u8, s));
                }
                out_opts.* = try opts.toOwnedSlice(allocator);
            } else {
                out_opts.* = try allocator.alloc([]u8, 0);
            }
            var lit = obj.iterator();
            while (lit.next()) |le| {
                if (std.mem.eql(u8, le.key_ptr.*, "options")) continue;
                const inner = switch (le.value_ptr.*) {
                    .object => |io| io,
                    else => continue,
                };
                var mit = inner.iterator();
                while (mit.next()) |me| {
                    const sel = switch (me.value_ptr.*) {
                        .string => |str| str,
                        else => return error.InvalidManifest,
                    };
                    const key = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ le.key_ptr.*, me.key_ptr.* });
                    errdefer allocator.free(key);
                    const val = try allocator.dupe(u8, sel);
                    errdefer allocator.free(val);
                    try out_map.put(key, val);
                }
            }
        },
        else => return error.InvalidManifest,
    }
}

fn jsonNonNegativeU32(val: std.json.Value) !u32 {
    return switch (val) {
        .integer => |i| blk: {
            if (i < 0) return error.InvalidManifest;
            break :blk std.math.cast(u32, i) orelse return error.InvalidManifest;
        },
        else => error.InvalidManifest,
    };
}

fn jsonPositiveU32(val: std.json.Value) !u32 {
    const v = try jsonNonNegativeU32(val);
    if (v == 0) return error.InvalidManifest;
    return v;
}

fn parseLayersSection(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    moe_sizes_opt: ?std.json.Value,
    shared_u_default: ?u32,
) ![]LayerPlan {
    var list: std.ArrayList(LayerPlan) = .empty;
    errdefer {
        for (list.items) |l| if (l.deinit_store) allocator.free(l.store);
        list.deinit(allocator);
    }

    const lv = root.get("layers") orelse root.get("experts") orelse return try list.toOwnedSlice(allocator);
    const lobj = switch (lv) {
        .object => |o| o,
        else => return error.InvalidManifest,
    };

    var it = lobj.iterator();
    while (it.next()) |entry| {
        const lidx = std.fmt.parseInt(u32, entry.key_ptr.*, 10) catch return error.InvalidLayerIndex;
        const spec_obj = switch (entry.value_ptr.*) {
            .object => |o| o,
            .string => |s| {
                if (!isValidStoreName(s)) return error.InvalidStoreName;
                const k_opt: ?u32 = if (std.mem.startsWith(u8, s, "k"))
                    parseKToken(s) catch null
                else
                    null;
                try list.append(allocator, .{
                    .layer_idx = lidx,
                    .store = try allocator.dupe(u8, s),
                    .k_x4 = k_opt,
                });
                continue;
            },
            else => return error.InvalidManifest,
        };

        const store_s = if (spec_obj.get("store")) |sv|
            switch (sv) {
                .string => |s| s,
                else => return error.InvalidManifest,
            }
        else if (spec_obj.get("width")) |wv|
            switch (wv) {
                .string => |s| s,
                else => return error.InvalidManifest,
            }
        else
            "default";
        if (!isValidStoreName(store_s)) return error.InvalidStoreName;

        var cb_opt: ?CodebookSpec = null;
        if (spec_obj.get("codebook")) |cv| {
            const cs = switch (cv) {
                .string => |s| s,
                else => return error.InvalidManifest,
            };
            cb_opt = try parseCodebookSuffix(cs);
        }

        var k_opt: ?u32 = null;
        if (spec_obj.get("k")) |kv| {
            k_opt = switch (kv) {
                .string => |s| try parseKToken(s),
                .integer => |i| blk: {
                    if (i <= 0) return error.InvalidKToken;
                    const u = std.math.cast(u32, i) orelse return error.InvalidKToken;
                    break :blk std.math.mul(u32, u, 4) catch return error.InvalidKToken;
                },
                else => return error.InvalidKToken,
            };
        } else if (std.mem.startsWith(u8, store_s, "k")) {
            k_opt = parseKToken(store_s) catch null;
        }

        // Support both 3-matrix SwiGLU (gate/up/down) and 2-matrix LatentMoE (up/down).
        var topology: ExpertTopology = .swiglu_3mat;
        if (spec_obj.get("matrices")) |mv| {
            if (mv == .array) {
                var has_gate = false;
                var has_up = false;
                var has_down = false;
                for (mv.array.items) |mi| {
                    if (mi != .string) continue;
                    if (std.mem.eql(u8, mi.string, "gate")) has_gate = true;
                    if (std.mem.eql(u8, mi.string, "up")) has_up = true;
                    if (std.mem.eql(u8, mi.string, "down")) has_down = true;
                }
                if (!has_gate and has_up and has_down) topology = .latent_moe_2mat;
            }
        } else if (spec_obj.get("up") != null and spec_obj.get("down") != null and spec_obj.get("gate") == null) {
            topology = .latent_moe_2mat;
        } else if (root.get("architecture")) |av| {
            if (av == .object and av.object.get("up") != null and av.object.get("down") != null and av.object.get("gate") == null) {
                topology = .latent_moe_2mat;
            }
        }

        var moe_int: ?u32 = null;
        if (spec_obj.get("moe_intermediate_size")) |iv| {
            moe_int = try jsonPositiveU32(iv);
        } else if (moe_sizes_opt) |ms| {
            if (ms == .array and lidx < ms.array.items.len and ms.array.items[lidx] != .null) {
                moe_int = try jsonPositiveU32(ms.array.items[lidx]);
            } else if (ms == .object) {
                if (ms.object.get(entry.key_ptr.*)) |lv_int| {
                    if (lv_int != .null) moe_int = try jsonPositiveU32(lv_int);
                }
            }
        }

        var shared_u: ?u32 = shared_u_default;
        if (spec_obj.get("shared_u")) |su| {
            shared_u = try jsonPositiveU32(su);
        }

        try list.append(allocator, .{
            .layer_idx = lidx,
            .store = try allocator.dupe(u8, store_s),
            .codebook = cb_opt,
            .k_x4 = k_opt,
            .topology = topology,
            .moe_intermediate_size = moe_int,
            .shared_u = shared_u,
        });
    }
    return list.toOwnedSlice(allocator);
}

fn parseCommonManifest(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    fmt: ManifestFormat,
    require_req_section: bool,
) !Manifest {
    const ver_v = root.get("version") orelse return error.InvalidManifest;
    const version: u32 = try jsonNonNegativeU32(ver_v);

    var has_requires = false;
    var mixing: MixingMode = .none;
    var req_trellis: [][]u8 = try allocator.alloc([]u8, 0);
    errdefer {
        for (req_trellis) |s| allocator.free(s);
        allocator.free(req_trellis);
    }
    var req_stores: [][]u8 = try allocator.alloc([]u8, 0);
    errdefer {
        for (req_stores) |s| allocator.free(s);
        allocator.free(req_stores);
    }

    if (root.get("requires")) |rv| {
        const robj = switch (rv) {
            .object => |o| o,
            else => return error.InvalidManifest,
        };
        has_requires = true;
        if (robj.get("mixing")) |mv| {
            mixing = switch (mv) {
                .string => |s| try MixingMode.fromStr(s),
                else => return error.InvalidManifest,
            };
        }
        allocator.free(req_trellis);
        req_trellis = try dupStringArray(allocator, robj.get("trellis"));
        // Fail early on unsupported codebook names in requires.trellis.
        for (req_trellis) |cb_name| {
            _ = try parseCodebookSuffix(cb_name);
        }
        allocator.free(req_stores);
        req_stores = try dupStringArray(allocator, robj.get("stores"));
    } else if (require_req_section and version != 1) {
        // Note: live Kimi-K3.1-Pro uses exlr8-v4-manifest version=1 with requires;
        // if a v4 manifest truly omits requires, allow empty only if version==1; otherwise wait:
        // DSV4.1-Flash uses exlr8-v2-manifest (require_req_section == false).
        return error.MissingRequiresSection;
    }

    var overlay_term: OverlayTerm = .none;
    if (root.get("qheal") != null) {
        overlay_term = .qheal;
    } else if (root.get("overrides") != null) {
        overlay_term = .overrides;
    }

    var dense_opts: [][]u8 = undefined;
    var dense_map = std.StringHashMap([]u8).init(allocator);
    errdefer {
        var it = dense_map.iterator();
        while (it.next()) |e| {
            allocator.free(e.key_ptr.*);
            allocator.free(e.value_ptr.*);
        }
        dense_map.deinit();
    }
    try parseDenseSection(allocator, root, &dense_opts, &dense_map);
    errdefer {
        for (dense_opts) |s| allocator.free(s);
        allocator.free(dense_opts);
    }

    var shared_u_default: ?u32 = null;
    if (root.get("shared_U") orelse root.get("shared_u")) |suv| {
        shared_u_default = try jsonPositiveU32(suv);
    }
    const layers = try parseLayersSection(allocator, root, root.get("moe_intermediate_sizes"), shared_u_default);

    return .{
        .allocator = allocator,
        .format = fmt,
        .version = version,
        .has_requires = has_requires,
        .mixing = mixing,
        .overlay_term = overlay_term,
        .requires_trellis = req_trellis,
        .requires_stores = req_stores,
        .dense_options = dense_opts,
        .layers = layers,
        .dense_selections = dense_map,
        .overlay_tensor_names = try allocator.alloc([]u8, 0),
        .bundled_slice_names = try allocator.alloc([]u8, 0),
        .skipped_pad_tensors = 0,
    };
}

fn parseV2Manifest(allocator: std.mem.Allocator, root: std.json.ObjectMap) anyerror!Manifest {
    // exlr8-v2-manifest (e.g. DSV4.1-Flash k3/k4/native) omits `requires`.
    return parseCommonManifest(allocator, root, .exlr8_v2_manifest, false);
}

fn parseV4Manifest(allocator: std.mem.Allocator, root: std.json.ObjectMap) anyerror!Manifest {
    return parseCommonManifest(allocator, root, .exlr8_v4_manifest, true);
}

pub const MANIFEST_VTABLES = [_]ManifestVTable{
    .{ .format_name = "exlr8-v2-manifest", .parse_fn = parseV2Manifest },
    .{ .format_name = "exlr8-v4-manifest", .parse_fn = parseV4Manifest },
};

pub fn parseManifestJson(allocator: std.mem.Allocator, json_bytes: []const u8) !Manifest {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidManifest,
    };
    const fmt_val = root.get("format") orelse return error.InvalidManifest;
    const fmt_str = switch (fmt_val) {
        .string => |s| s,
        else => return error.InvalidManifest,
    };
    for (MANIFEST_VTABLES) |vt| {
        if (std.mem.eql(u8, fmt_str, vt.format_name)) {
            return vt.parse_fn(allocator, root);
        }
    }
    return error.UnsupportedManifestFormat;
}

/// Parses a packed `exlr8-manifest-NAME.safetensors` container, always skipping
/// `__pad.*` tensors (required by live `glm-5.3-exlr8-k2-k3-k4/qh322.safetensors`),
/// separating bundled `slices.tpN.<store>.rankR.*` from overlay tensors.
pub fn parseManifestSafetensors(
    allocator: std.mem.Allocator,
    sf: *const st.SafetensorsFile,
    embedded_manifest_json: ?[]const u8,
) !Manifest {
    var mf = if (embedded_manifest_json) |mj|
        try parseManifestJson(allocator, mj)
    else
        Manifest{
            .allocator = allocator,
            .format = .exlr8_v4_manifest,
            .version = 1,
            .has_requires = false,
            .mixing = .none,
            .overlay_term = .qheal,
            .requires_trellis = try allocator.alloc([]u8, 0),
            .requires_stores = try allocator.alloc([]u8, 0),
            .dense_options = try allocator.alloc([]u8, 0),
            .layers = try allocator.alloc(LayerPlan, 0),
            .dense_selections = std.StringHashMap([]u8).init(allocator),
            .overlay_tensor_names = try allocator.alloc([]u8, 0),
            .bundled_slice_names = try allocator.alloc([]u8, 0),
            .skipped_pad_tensors = 0,
        };
    errdefer mf.deinit();

    var ov_names: std.ArrayList([]u8) = .empty;
    errdefer {
        for (ov_names.items) |s| allocator.free(s);
        ov_names.deinit(allocator);
    }
    var sl_names: std.ArrayList([]u8) = .empty;
    errdefer {
        for (sl_names.items) |s| allocator.free(s);
        sl_names.deinit(allocator);
    }

    var skipped: usize = 0;
    for (sf.tensors) |tm| {
        if (isPadTensorName(tm.name)) {
            skipped += 1;
            continue;
        }
        if (parseBundledSliceKey(tm.name) != null) {
            try sl_names.append(allocator, try allocator.dupe(u8, tm.name));
            continue;
        }
        _ = try classifyOverlayTensor(tm.name);
        try ov_names.append(allocator, try allocator.dupe(u8, tm.name));
    }

    allocator.free(mf.overlay_tensor_names);
    allocator.free(mf.bundled_slice_names);
    mf.overlay_tensor_names = try ov_names.toOwnedSlice(allocator);
    mf.bundled_slice_names = try sl_names.toOwnedSlice(allocator);
    mf.skipped_pad_tensors = skipped;
    if (mf.overlay_term == .none and mf.overlay_tensor_names.len > 0) {
        mf.overlay_term = .qheal;
    }
    return mf;
}

/// Extracts `__metadata__["manifest"]` / `__metadata__["exlr8_manifest"]` from raw
/// safetensors bytes without mutating `src/loader/safetensors.zig`.
pub fn extractEmbeddedManifestJson(allocator: std.mem.Allocator, raw_safetensors: []const u8) !?[]u8 {
    if (raw_safetensors.len < 8) return error.InvalidSafetensors;
    const hdr_len = std.math.cast(usize, std.mem.readInt(u64, raw_safetensors[0..8], .little)) orelse return error.InvalidSafetensors;
    if (hdr_len > raw_safetensors.len - 8) return error.InvalidSafetensors;
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw_safetensors[8 .. 8 + hdr_len], .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidSafetensors;
    const md = parsed.value.object.get("__metadata__") orelse return null;
    if (md != .object) return null;
    if (md.object.get("manifest") orelse md.object.get("exlr8_manifest")) |mv| {
        if (mv == .string) return try allocator.dupe(u8, mv.string);
    }
    return null;
}

// ---------------------------------------------------------------------------
// Manifest auto-selection (zero new HIX2_* env vars; optional --manifest <name>)
// ---------------------------------------------------------------------------

fn manifestStem(file_name: []const u8) ?[]const u8 {
    const pfx = "exlr8-manifest-";
    if (!std.mem.startsWith(u8, file_name, pfx)) return null;
    const rest = file_name[pfx.len..];
    if (std.mem.endsWith(u8, rest, ".json")) return rest[0 .. rest.len - ".json".len];
    if (std.mem.endsWith(u8, rest, ".safetensors")) return rest[0 .. rest.len - ".safetensors".len];
    return null;
}

/// Selects a single manifest from `manifests/` entries:
/// - Refuses ambiguous `<NAME>.json` + `<NAME>.safetensors` pairs.
/// - Auto-selects when exactly one manifest exists (zero config!).
/// - Otherwise matches `override_opt` (`--manifest <name>` bare stem or filename).
pub fn selectManifestFile(files: []const []const u8, override_opt: ?[]const u8) ![]const u8 {
    if (files.len == 0) return error.ManifestNotFound;

    // Detect duplicate stems across .json and .safetensors.
    for (files, 0..) |a, i| {
        const sa = manifestStem(a) orelse continue;
        for (files[i + 1 ..]) |b| {
            const sb = manifestStem(b) orelse continue;
            if (std.mem.eql(u8, sa, sb)) return error.AmbiguousManifestPair;
        }
    }

    if (override_opt) |ov| {
        for (files) |f| {
            if (std.mem.eql(u8, f, ov)) return f;
            if (manifestStem(f)) |st_name| {
                if (std.mem.eql(u8, st_name, ov)) return f;
            }
        }
        return error.ManifestNotFound;
    }

    var count: usize = 0;
    var single: []const u8 = "";
    for (files) |f| {
        if (manifestStem(f) != null) {
            single = f;
            count += 1;
        }
    }
    if (count == 0) return error.ManifestNotFound;
    if (count > 1) return error.MultipleManifestsRequireFlag;
    return single;
}
