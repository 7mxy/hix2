//! Unified GGML Quantized Format Decoders, K-first R_GROUP=64 Repackers, GGMLBLB1 Container & CPU Oracles.
//! Supports IQ4_NL, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0 across dense and MoE weights.

const std = @import("std");
const abi = @import("abi");
const codebooks = @import("codebooks");
const gguf = @import("gguf.zig");

pub const ROW_GROUP: u32 = abi.HIX2_GGML_R_GROUP;

pub const IQ4_NL_BLOCK_ELEMS: u32 = 32;
pub const IQ4_NL_BLOCK_BYTES: usize = 18;
pub const IQ4_XS_BLOCK_ELEMS: u32 = 256;
pub const IQ4_XS_BLOCK_BYTES: usize = 136;
pub const Q4_K_BLOCK_ELEMS: u32 = 256;
pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q5_K_BLOCK_ELEMS: u32 = 256;
pub const Q5_K_BLOCK_BYTES: usize = 176;
pub const Q6_K_BLOCK_ELEMS: u32 = 256;
pub const Q6_K_BLOCK_BYTES: usize = 210;
pub const Q8_0_BLOCK_ELEMS: u32 = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

pub const KVALUES_IQ4NL = codebooks.KVALUES_IQ4NL;
pub const CB4_IQ4NL_WORDS = [4]u32{
    abi.HIX2_IQ4_CB0,
    abi.HIX2_IQ4_CB1,
    abi.HIX2_IQ4_CB2,
    abi.HIX2_IQ4_CB3,
};

pub const GGML_BLOB_MAGIC: [8]u8 = "GGMLBLB1".*;

pub const GgmlKind = enum(u32) {
    iq4_nl = abi.HIX2_GGML_KIND_IQ4_NL,
    iq4_xs = abi.HIX2_GGML_KIND_IQ4_XS,
    q4_k = abi.HIX2_GGML_KIND_Q4_K,
    q5_k = abi.HIX2_GGML_KIND_Q5_K,
    q6_k = abi.HIX2_GGML_KIND_Q6_K,
    q8_0 = abi.HIX2_GGML_KIND_Q8_0,

    pub fn fromGgufType(t: gguf.GgmlType) ?GgmlKind {
        return switch (t) {
            .iq4_nl => .iq4_nl,
            .iq4_xs => .iq4_xs,
            .q4_k => .q4_k,
            .q5_k => .q5_k,
            .q6_k => .q6_k,
            .q8_0 => .q8_0,
            else => null,
        };
    }

    pub fn toGgufType(self: GgmlKind) gguf.GgmlType {
        return switch (self) {
            .iq4_nl => .iq4_nl,
            .iq4_xs => .iq4_xs,
            .q4_k => .q4_k,
            .q5_k => .q5_k,
            .q6_k => .q6_k,
            .q8_0 => .q8_0,
        };
    }

    pub fn blkElems(self: GgmlKind) u32 {
        return switch (self) {
            .iq4_nl, .q8_0 => 32,
            .iq4_xs, .q4_k, .q5_k, .q6_k => 256,
        };
    }

    pub fn rawBlockBytes(self: GgmlKind) usize {
        return switch (self) {
            .iq4_nl => IQ4_NL_BLOCK_BYTES,
            .iq4_xs => IQ4_XS_BLOCK_BYTES,
            .q4_k => Q4_K_BLOCK_BYTES,
            .q5_k => Q5_K_BLOCK_BYTES,
            .q6_k => Q6_K_BLOCK_BYTES,
            .q8_0 => Q8_0_BLOCK_BYTES,
        };
    }

    pub fn qsWordsPerBlk(self: GgmlKind) usize {
        return switch (self) {
            .iq4_nl => 4,
            .q8_0 => 8,
            .iq4_xs, .q4_k, .q5_k, .q6_k => 32,
        };
    }

    pub fn dWordBytes(self: GgmlKind) usize {
        return switch (self) {
            .q4_k, .q5_k => 4,
            .iq4_nl, .iq4_xs, .q6_k, .q8_0 => 2,
        };
    }

    pub fn scalesWordsPerBlk(self: GgmlKind) usize {
        return switch (self) {
            .iq4_nl, .q8_0 => 0,
            .iq4_xs => 2,
            .q4_k, .q5_k, .q6_k => 4,
        };
    }

    pub fn auxWordsPerBlk(self: GgmlKind) usize {
        return switch (self) {
            .q5_k => 8,
            .q6_k => 16,
            .iq4_nl, .iq4_xs, .q4_k, .q8_0 => 0,
        };
    }

    pub fn rowRawBytes(self: GgmlKind, k_cols: u32) !usize {
        const bk = self.blkElems();
        if (k_cols == 0 or (k_cols % bk) != 0) return error.UnalignedKCols;
        return @as(usize, k_cols / bk) * self.rawBlockBytes();
    }

    pub fn repackedBlockBytes(self: GgmlKind) usize {
        return self.qsWordsPerBlk() * 4 +
            self.dWordBytes() +
            self.scalesWordsPerBlk() * 4 +
            self.auxWordsPerBlk() * 4;
    }

    pub fn repackedRowBytes(self: GgmlKind, k_cols: u32) !usize {
        const bk = self.blkElems();
        if (k_cols == 0 or (k_cols % bk) != 0) return error.UnalignedKCols;
        return @as(usize, k_cols / bk) * self.repackedBlockBytes();
    }

    pub fn name(self: GgmlKind) []const u8 {
        return switch (self) {
            .iq4_nl => "IQ4_NL",
            .iq4_xs => "IQ4_XS",
            .q4_k => "Q4_K",
            .q5_k => "Q5_K",
            .q6_k => "Q6_K",
            .q8_0 => "Q8_0",
        };
    }
};

pub fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

pub fn f32ToF16Bits(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

fn readU16Le(b: []const u8) u16 {
    return std.mem.readInt(u16, b[0..2], .little);
}

fn readU32Le(b: []const u8) u32 {
    return std.mem.readInt(u32, b[0..4], .little);
}

fn writeU16Le(b: []u8, v: u16) void {
    std.mem.writeInt(u16, b[0..2], v, .little);
}

fn writeU32Le(b: []u8, v: u32) void {
    std.mem.writeInt(u32, b[0..4], v, .little);
}

fn getScaleMinK4(j: usize, q: []const u8) struct { sc: u8, m: u8 } {
    if (j < 4) {
        return .{ .sc = q[j] & 63, .m = q[j + 4] & 63 };
    }
    return .{
        .sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
        .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
    };
}

fn packScaleMinK4(sc: [8]u8, mn: [8]u8, q: *[12]u8) void {
    @memset(q, 0);
    for (0..4) |j| {
        q[j] = (sc[j] & 63) | (((sc[j + 4] >> 4) & 3) << 6);
        q[j + 4] = (mn[j] & 63) | (((mn[j + 4] >> 4) & 3) << 6);
        q[j + 8] = (sc[j + 4] & 0xF) | ((mn[j + 4] & 0xF) << 4);
    }
}

/// Canonical GGML `dequantize_row_iq4_nl`.
pub fn dequantRowIq4Nl(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % IQ4_NL_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / IQ4_NL_BLOCK_ELEMS;
    if (raw_row.len != nb * IQ4_NL_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |ib| {
        const blk = raw_row[ib * IQ4_NL_BLOCK_BYTES ..][0..IQ4_NL_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const qs = blk[2..18];
        const dst = out_f32[ib * 32 ..][0..32];
        for (0..16) |j| {
            dst[j] = d * @as(f32, @floatFromInt(KVALUES_IQ4NL[qs[j] & 0x0F]));
            dst[j + 16] = d * @as(f32, @floatFromInt(KVALUES_IQ4NL[qs[j] >> 4]));
        }
    }
}

/// Canonical GGML `dequantize_row_iq4_xs`.
pub fn dequantRowIq4Xs(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % IQ4_XS_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / IQ4_XS_BLOCK_ELEMS;
    if (raw_row.len != nb * IQ4_XS_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * IQ4_XS_BLOCK_BYTES ..][0..IQ4_XS_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const scales_h = readU16Le(blk[2..4]);
        const scales_l = blk[4..8];
        const qs_all = blk[8..136];
        for (0..8) |ib| {
            const ls_lo: i32 = @intCast((scales_l[ib / 2] >> @intCast(4 * (ib % 2))) & 0x0F);
            const ls_hi: i32 = @intCast(((scales_h >> @intCast(2 * ib)) & 3) << 4);
            const ls: i32 = (ls_lo | ls_hi) - 32;
            const dl = d * @as(f32, @floatFromInt(ls));
            const qs = qs_all[ib * 16 ..][0..16];
            const dst = out_f32[i * 256 + ib * 32 ..][0..32];
            for (0..16) |j| {
                dst[j] = dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[qs[j] & 0x0F]));
                dst[j + 16] = dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[qs[j] >> 4]));
            }
        }
    }
}

/// Canonical GGML `dequantize_row_q4_K`.
pub fn dequantRowQ4K(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % Q4_K_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / Q4_K_BLOCK_ELEMS;
    if (raw_row.len != nb * Q4_K_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * Q4_K_BLOCK_BYTES ..][0..Q4_K_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const dmin = f16BitsToF32(readU16Le(blk[2..4]));
        const sc = blk[4..16];
        const qs = blk[16..144];
        for (0..4) |c| {
            const q = qs[c * 32 ..][0..32];
            const is = c * 2;
            const sm0 = getScaleMinK4(is + 0, sc);
            const sm1 = getScaleMinK4(is + 1, sc);
            const d1 = d * @as(f32, @floatFromInt(sm0.sc));
            const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
            const d2 = d * @as(f32, @floatFromInt(sm1.sc));
            const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
            const dst = out_f32[i * 256 + c * 64 ..][0..64];
            for (0..32) |l| {
                dst[l] = d1 * @as(f32, @floatFromInt(q[l] & 0xF)) - m1;
                dst[l + 32] = d2 * @as(f32, @floatFromInt(q[l] >> 4)) - m2;
            }
        }
    }
}

/// Canonical GGML `dequantize_row_q5_K`.
pub fn dequantRowQ5K(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % Q5_K_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / Q5_K_BLOCK_ELEMS;
    if (raw_row.len != nb * Q5_K_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * Q5_K_BLOCK_BYTES ..][0..Q5_K_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const dmin = f16BitsToF32(readU16Le(blk[2..4]));
        const sc = blk[4..16];
        const qh = blk[16..48];
        const qs = blk[48..176];
        for (0..4) |c| {
            const q = qs[c * 32 ..][0..32];
            const is = c * 2;
            const m1_bit: u8 = @as(u8, 1) << @intCast(is);
            const m2_bit: u8 = @as(u8, 1) << @intCast(is + 1);
            const sm0 = getScaleMinK4(is + 0, sc);
            const sm1 = getScaleMinK4(is + 1, sc);
            const d1 = d * @as(f32, @floatFromInt(sm0.sc));
            const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
            const d2 = d * @as(f32, @floatFromInt(sm1.sc));
            const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
            const dst = out_f32[i * 256 + c * 64 ..][0..64];
            for (0..32) |l| {
                const hi1: i32 = if ((qh[l] & m1_bit) != 0) 16 else 0;
                const hi2: i32 = if ((qh[l] & m2_bit) != 0) 16 else 0;
                dst[l] = d1 * @as(f32, @floatFromInt(@as(i32, q[l] & 0xF) + hi1)) - m1;
                dst[l + 32] = d2 * @as(f32, @floatFromInt(@as(i32, q[l] >> 4) + hi2)) - m2;
            }
        }
    }
}

/// Canonical GGML `dequantize_row_q6_K`.
pub fn dequantRowQ6K(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % Q6_K_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / Q6_K_BLOCK_ELEMS;
    if (raw_row.len != nb * Q6_K_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * Q6_K_BLOCK_BYTES ..][0..Q6_K_BLOCK_BYTES];
        const ql_all = blk[0..128];
        const qh_all = blk[128..192];
        const sc_all = blk[192..208];
        const d = f16BitsToF32(readU16Le(blk[208..210]));
        for (0..2) |hc| {
            const ql = ql_all[hc * 64 ..][0..64];
            const qh = qh_all[hc * 32 ..][0..32];
            const sc = sc_all[hc * 8 ..][0..8];
            const dst = out_f32[i * 256 + hc * 128 ..][0..128];
            for (0..32) |l| {
                const is = l / 16;
                const q1: i32 = @as(i32, @intCast((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4))) - 32;
                const q2: i32 = @as(i32, @intCast((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4))) - 32;
                const q3: i32 = @as(i32, @intCast((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4))) - 32;
                const q4: i32 = @as(i32, @intCast((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4))) - 32;
                const s0: f32 = @floatFromInt(@as(i8, @bitCast(sc[is + 0])));
                const s1: f32 = @floatFromInt(@as(i8, @bitCast(sc[is + 2])));
                const s2: f32 = @floatFromInt(@as(i8, @bitCast(sc[is + 4])));
                const s3: f32 = @floatFromInt(@as(i8, @bitCast(sc[is + 6])));
                dst[l + 0] = d * s0 * @as(f32, @floatFromInt(q1));
                dst[l + 32] = d * s1 * @as(f32, @floatFromInt(q2));
                dst[l + 64] = d * s2 * @as(f32, @floatFromInt(q3));
                dst[l + 96] = d * s3 * @as(f32, @floatFromInt(q4));
            }
        }
    }
}

/// Canonical GGML `dequantize_row_q8_0`.
pub fn dequantRowQ80(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % Q8_0_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / Q8_0_BLOCK_ELEMS;
    if (raw_row.len != nb * Q8_0_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |ib| {
        const blk = raw_row[ib * Q8_0_BLOCK_BYTES ..][0..Q8_0_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const qs = blk[2..34];
        const dst = out_f32[ib * 32 ..][0..32];
        for (0..32) |j| {
            dst[j] = d * @as(f32, @floatFromInt(@as(i8, @bitCast(qs[j]))));
        }
    }
}

pub fn dequantRow(kind: GgmlKind, raw_row: []const u8, out_f32: []f32) !void {
    return switch (kind) {
        .iq4_nl => dequantRowIq4Nl(raw_row, out_f32),
        .iq4_xs => dequantRowIq4Xs(raw_row, out_f32),
        .q4_k => dequantRowQ4K(raw_row, out_f32),
        .q5_k => dequantRowQ5K(raw_row, out_f32),
        .q6_k => dequantRowQ6K(raw_row, out_f32),
        .q8_0 => dequantRowQ80(raw_row, out_f32),
    };
}

fn nearestIq4NlIndex(val: f32) u8 {
    var best_idx: u8 = 0;
    var best_err: f32 = std.math.inf(f32);
    for (KVALUES_IQ4NL, 0..) |kv, idx| {
        const diff = @abs(val - @as(f32, @floatFromInt(kv)));
        if (diff < best_err) {
            best_err = diff;
            best_idx = @intCast(idx);
        }
    }
    return best_idx;
}

/// Synthetic encoder producing valid GGML IQ4_NL blocks.
pub fn quantizeRowIq4Nl(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 32) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 32;
    if (out_raw.len != nb * IQ4_NL_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |ib| {
        const src = src_f32[ib * 32 ..][0..32];
        var amax: f32 = 0.0;
        for (src) |v| amax = @max(amax, @abs(v));
        const d_val: f32 = if (amax > 0.0) amax / 113.0 else 0.0;
        const d_bits = f32ToF16Bits(d_val);
        const d = f16BitsToF32(d_bits);
        const inv: f32 = if (d > 0.0) 1.0 / d else 0.0;
        const dst = out_raw[ib * IQ4_NL_BLOCK_BYTES ..][0..IQ4_NL_BLOCK_BYTES];
        writeU16Le(dst[0..2], d_bits);
        for (0..16) |j| {
            const q0 = nearestIq4NlIndex(src[j] * inv);
            const q1 = nearestIq4NlIndex(src[j + 16] * inv);
            dst[2 + j] = q0 | (q1 << 4);
        }
    }
}

/// Synthetic encoder producing valid GGML IQ4_XS blocks.
pub fn quantizeRowIq4Xs(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    if (out_raw.len != nb * IQ4_XS_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [8]f32 = undefined;
        var max_sub_d: f32 = 0.0;
        for (0..8) |ib| {
            var amax: f32 = 0.0;
            for (blk_src[ib * 32 ..][0..32]) |v| amax = @max(amax, @abs(v));
            sub_d[ib] = amax / 113.0;
            max_sub_d = @max(max_sub_d, sub_d[ib]);
        }
        const d_bits = f32ToF16Bits(if (max_sub_d > 0.0) max_sub_d / 31.0 else 0.0);
        const d = f16BitsToF32(d_bits);
        var scales_h: u16 = 0;
        var scales_l: [4]u8 = .{ 0, 0, 0, 0 };
        const dst = out_raw[i * IQ4_XS_BLOCK_BYTES ..][0..IQ4_XS_BLOCK_BYTES];
        writeU16Le(dst[0..2], d_bits);
        for (0..8) |ib| {
            var ls_signed: i32 = if (d > 0.0) @intFromFloat(@round(sub_d[ib] / d)) else 1;
            ls_signed = std.math.clamp(ls_signed, 1, 31);
            const ls: u8 = @intCast(ls_signed + 32);
            scales_l[ib / 2] |= (ls & 0x0F) << @intCast(4 * (ib % 2));
            scales_h |= @as(u16, (ls >> 4) & 3) << @intCast(2 * ib);
            const dl = d * @as(f32, @floatFromInt(ls_signed));
            const inv: f32 = if (dl > 0.0) 1.0 / dl else 0.0;
            const sub = blk_src[ib * 32 ..][0..32];
            for (0..16) |j| {
                const q0 = nearestIq4NlIndex(sub[j] * inv);
                const q1 = nearestIq4NlIndex(sub[j + 16] * inv);
                dst[8 + ib * 16 + j] = q0 | (q1 << 4);
            }
        }
        writeU16Le(dst[2..4], scales_h);
        @memcpy(dst[4..8], &scales_l);
    }
}

fn quantizeRowQK4Or5(src_f32: []const f32, out_raw: []u8, is_q5: bool) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    const blk_bytes: usize = if (is_q5) Q5_K_BLOCK_BYTES else Q4_K_BLOCK_BYTES;
    const qmax: f32 = if (is_q5) 31.0 else 15.0;
    const qmax_i: i32 = if (is_q5) 31 else 15;
    if (out_raw.len != nb * blk_bytes) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [8]f32 = undefined;
        var sub_m: [8]f32 = undefined;
        var max_d: f32 = 0.0;
        var max_m: f32 = 0.0;
        for (0..8) |ib| {
            var lo: f32 = 0.0;
            var hi: f32 = 0.0;
            for (blk_src[ib * 32 ..][0..32]) |v| {
                lo = @min(lo, v);
                hi = @max(hi, v);
            }
            sub_m[ib] = -lo;
            sub_d[ib] = (hi - lo) / qmax;
            max_d = @max(max_d, sub_d[ib]);
            max_m = @max(max_m, sub_m[ib]);
        }
        const d_bits = f32ToF16Bits(if (max_d > 0.0) max_d / 63.0 else 0.0);
        const dm_bits = f32ToF16Bits(if (max_m > 0.0) max_m / 63.0 else 0.0);
        const d = f16BitsToF32(d_bits);
        const dmin = f16BitsToF32(dm_bits);
        var sc: [8]u8 = undefined;
        var mn: [8]u8 = undefined;
        for (0..8) |ib| {
            const s_q: i32 = if (d > 0.0) @intFromFloat(@round(sub_d[ib] / d)) else 0;
            const m_q: i32 = if (dmin > 0.0) @intFromFloat(@round(sub_m[ib] / dmin)) else 0;
            sc[ib] = @intCast(std.math.clamp(s_q, 0, 63));
            mn[ib] = @intCast(std.math.clamp(m_q, 0, 63));
        }
        const dst = out_raw[i * blk_bytes ..][0..blk_bytes];
        writeU16Le(dst[0..2], d_bits);
        writeU16Le(dst[2..4], dm_bits);
        var packed_sm: [12]u8 = undefined;
        packScaleMinK4(sc, mn, &packed_sm);
        @memcpy(dst[4..16], &packed_sm);
        const q_off: usize = if (is_q5) 48 else 16;
        if (is_q5) @memset(dst[16..48], 0);
        for (0..4) |c| {
            const is = c * 2;
            const d1 = d * @as(f32, @floatFromInt(sc[is]));
            const m1 = dmin * @as(f32, @floatFromInt(mn[is]));
            const d2 = d * @as(f32, @floatFromInt(sc[is + 1]));
            const m2 = dmin * @as(f32, @floatFromInt(mn[is + 1]));
            const inv1: f32 = if (d1 > 0.0) 1.0 / d1 else 0.0;
            const inv2: f32 = if (d2 > 0.0) 1.0 / d2 else 0.0;
            for (0..32) |l| {
                const v0 = blk_src[c * 64 + l];
                const v1 = blk_src[c * 64 + 32 + l];
                const q0: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round((v0 + m1) * inv1))), 0, qmax_i));
                const q1: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round((v1 + m2) * inv2))), 0, qmax_i));
                dst[q_off + c * 32 + l] = (q0 & 0xF) | ((q1 & 0xF) << 4);
                if (is_q5) {
                    if ((q0 & 16) != 0) dst[16 + l] |= @as(u8, 1) << @intCast(is);
                    if ((q1 & 16) != 0) dst[16 + l] |= @as(u8, 1) << @intCast(is + 1);
                }
            }
        }
    }
}

pub fn quantizeRowQ4K(src_f32: []const f32, out_raw: []u8) !void {
    return quantizeRowQK4Or5(src_f32, out_raw, false);
}

pub fn quantizeRowQ5K(src_f32: []const f32, out_raw: []u8) !void {
    return quantizeRowQK4Or5(src_f32, out_raw, true);
}

/// Synthetic encoder producing valid GGML Q6_K blocks.
pub fn quantizeRowQ6K(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    if (out_raw.len != nb * Q6_K_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [16]f32 = undefined;
        var max_sub_d: f32 = 0.0;
        for (0..16) |is| {
            var amax: f32 = 0.0;
            for (blk_src[is * 16 ..][0..16]) |v| amax = @max(amax, @abs(v));
            sub_d[is] = amax / 31.0;
            max_sub_d = @max(max_sub_d, sub_d[is]);
        }
        const d_bits = f32ToF16Bits(if (max_sub_d > 0.0) max_sub_d / 127.0 else 0.0);
        const d = f16BitsToF32(d_bits);
        const dst = out_raw[i * Q6_K_BLOCK_BYTES ..][0..Q6_K_BLOCK_BYTES];
        @memset(dst[0..192], 0);
        writeU16Le(dst[208..210], d_bits);
        var sc: [16]i8 = undefined;
        for (0..16) |is| {
            const sq: i32 = if (d > 0.0) @intFromFloat(@round(sub_d[is] / d)) else 0;
            sc[is] = @intCast(std.math.clamp(sq, -128, 127));
            dst[192 + is] = @bitCast(sc[is]);
        }
        for (0..2) |hc| {
            const ql = dst[hc * 64 ..][0..64];
            const qh = dst[128 + hc * 32 ..][0..32];
            const sc_h = sc[hc * 8 ..][0..8];
            const sub_src = blk_src[hc * 128 ..][0..128];
            for (0..32) |l| {
                const is = l / 16;
                const d0 = d * @as(f32, @floatFromInt(sc_h[is + 0]));
                const d1 = d * @as(f32, @floatFromInt(sc_h[is + 2]));
                const d2 = d * @as(f32, @floatFromInt(sc_h[is + 4]));
                const d3 = d * @as(f32, @floatFromInt(sc_h[is + 6]));
                const q1: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sub_src[l + 0] * (if (d0 != 0.0) 1.0 / d0 else 0.0)))) + 32, 0, 63));
                const q2: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sub_src[l + 32] * (if (d1 != 0.0) 1.0 / d1 else 0.0)))) + 32, 0, 63));
                const q3: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sub_src[l + 64] * (if (d2 != 0.0) 1.0 / d2 else 0.0)))) + 32, 0, 63));
                const q4: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sub_src[l + 96] * (if (d3 != 0.0) 1.0 / d3 else 0.0)))) + 32, 0, 63));
                ql[l] = (q1 & 0xF) | ((q3 & 0xF) << 4);
                ql[l + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4);
                qh[l] = ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6);
            }
        }
    }
}

/// Synthetic encoder producing valid GGML Q8_0 blocks.
pub fn quantizeRowQ80(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 32) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 32;
    if (out_raw.len != nb * Q8_0_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |ib| {
        const src = src_f32[ib * 32 ..][0..32];
        var amax: f32 = 0.0;
        for (src) |v| amax = @max(amax, @abs(v));
        const d_bits = f32ToF16Bits(if (amax > 0.0) amax / 127.0 else 0.0);
        const d = f16BitsToF32(d_bits);
        const inv: f32 = if (d > 0.0) 1.0 / d else 0.0;
        const dst = out_raw[ib * Q8_0_BLOCK_BYTES ..][0..Q8_0_BLOCK_BYTES];
        writeU16Le(dst[0..2], d_bits);
        for (0..32) |j| {
            const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(src[j] * inv))), -127, 127);
            dst[2 + j] = @bitCast(@as(i8, @intCast(qi)));
        }
    }
}

pub fn quantizeRow(kind: GgmlKind, src_f32: []const f32, out_raw: []u8) !void {
    return switch (kind) {
        .iq4_nl => quantizeRowIq4Nl(src_f32, out_raw),
        .iq4_xs => quantizeRowIq4Xs(src_f32, out_raw),
        .q4_k => quantizeRowQ4K(src_f32, out_raw),
        .q5_k => quantizeRowQ5K(src_f32, out_raw),
        .q6_k => quantizeRowQ6K(src_f32, out_raw),
        .q8_0 => quantizeRowQ80(src_f32, out_raw),
    };
}

pub const RepackedGgmlSlice = struct {
    qs_bytes: []u8,
    d_bytes: []u8,
    scales_bytes: []u8,
    aux_bytes: []u8,
    r_logical: u32,
    r_total: u32,
    k_cols: u32,
    kind: GgmlKind,
    flags: u32 = 0,

    pub fn deinit(self: *RepackedGgmlSlice, allocator: std.mem.Allocator) void {
        if (self.qs_bytes.len > 0) allocator.free(self.qs_bytes);
        if (self.d_bytes.len > 0) allocator.free(self.d_bytes);
        if (self.scales_bytes.len > 0) allocator.free(self.scales_bytes);
        if (self.aux_bytes.len > 0) allocator.free(self.aux_bytes);
        self.* = undefined;
    }
};

fn repackBlockIntoSlot(
    kind: GgmlKind,
    blk: []const u8,
    rg: usize,
    kb: usize,
    r64: usize,
    n_kb: usize,
    qs_bytes: []u8,
    d_bytes: []u8,
    scales_bytes: []u8,
    aux_bytes: []u8,
) void {
    const blk_idx = rg * n_kb + kb;
    const qs_words = kind.qsWordsPerBlk();
    const sc_words = kind.scalesWordsPerBlk();
    const aux_words = kind.auxWordsPerBlk();

    switch (kind) {
        .iq4_nl => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[0..2]);
            for (0..4) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[2 + w * 4 ..][0..4]);
            }
        },
        .q8_0 => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[0..2]);
            for (0..8) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[2 + w * 4 ..][0..4]);
            }
        },
        .iq4_xs => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[0..2]);
            const scales_h = readU16Le(blk[2..4]);
            const scales_l = blk[4..8];
            var sc_words_v: [2]u32 = .{ 0, 0 };
            for (0..8) |ib| {
                const ls_lo: i32 = @intCast((scales_l[ib / 2] >> @intCast(4 * (ib % 2))) & 0x0F);
                const ls_hi: i32 = @intCast(((scales_h >> @intCast(2 * ib)) & 3) << 4);
                const s8: u8 = @bitCast(@as(i8, @intCast((ls_lo | ls_hi) - 32)));
                sc_words_v[ib >> 2] |= @as(u32, s8) << @intCast((ib & 3) * 8);
            }
            for (0..sc_words) |w| {
                const slot = ((blk_idx * sc_words + w) * 64 + r64) * 4;
                writeU32Le(scales_bytes[slot..][0..4], sc_words_v[w]);
            }
            for (0..32) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[8 + w * 4 ..][0..4]);
            }
        },
        .q4_k => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 4 ..][0..4], blk[0..4]);
            const sc_raw = blk[4..16];
            var sc_w: [4]u32 = .{ 0, 0, 0, 0 };
            for (0..8) |ib| {
                const sm = getScaleMinK4(ib, sc_raw);
                sc_w[ib >> 2] |= @as(u32, sm.sc) << @intCast((ib & 3) * 8);
                sc_w[2 + (ib >> 2)] |= @as(u32, sm.m) << @intCast((ib & 3) * 8);
            }
            for (0..sc_words) |w| {
                const slot = ((blk_idx * sc_words + w) * 64 + r64) * 4;
                writeU32Le(scales_bytes[slot..][0..4], sc_w[w]);
            }
            for (0..32) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[16 + w * 4 ..][0..4]);
            }
        },
        .q5_k => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 4 ..][0..4], blk[0..4]);
            const sc_raw = blk[4..16];
            var sc_w: [4]u32 = .{ 0, 0, 0, 0 };
            for (0..8) |ib| {
                const sm = getScaleMinK4(ib, sc_raw);
                sc_w[ib >> 2] |= @as(u32, sm.sc) << @intCast((ib & 3) * 8);
                sc_w[2 + (ib >> 2)] |= @as(u32, sm.m) << @intCast((ib & 3) * 8);
            }
            for (0..sc_words) |w| {
                const slot = ((blk_idx * sc_words + w) * 64 + r64) * 4;
                writeU32Le(scales_bytes[slot..][0..4], sc_w[w]);
            }
            for (0..aux_words) |w| {
                const slot = ((blk_idx * aux_words + w) * 64 + r64) * 4;
                @memcpy(aux_bytes[slot..][0..4], blk[16 + w * 4 ..][0..4]);
            }
            for (0..32) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[48 + w * 4 ..][0..4]);
            }
        },
        .q6_k => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[208..210]);
            for (0..sc_words) |w| {
                const slot = ((blk_idx * sc_words + w) * 64 + r64) * 4;
                @memcpy(scales_bytes[slot..][0..4], blk[192 + w * 4 ..][0..4]);
            }
            for (0..aux_words) |w| {
                const slot = ((blk_idx * aux_words + w) * 64 + r64) * 4;
                @memcpy(aux_bytes[slot..][0..4], blk[128 + w * 4 ..][0..4]);
            }
            for (0..32) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[w * 4 ..][0..4]);
            }
        },
    }
}

/// Repacks `[row_start .. row_start + row_count, col_start .. col_start + k_slice]`
/// from raw GGML rows `[R, full_k_cols]` into K-first R_GROUP=64 SoA arrays.
pub fn repackSlice(
    allocator: std.mem.Allocator,
    kind: GgmlKind,
    raw: []const u8,
    row_start: u32,
    row_count: u32,
    full_k_cols: u32,
    col_start: u32,
    k_slice: u32,
) !RepackedGgmlSlice {
    return repackSliceImpl(allocator, kind, raw, row_start, row_count, full_k_cols, col_start, k_slice, 0);
}

fn unpermuteInterleavedRopeRow(lr: usize, unpermute_head_dim: u32) usize {
    if (unpermute_head_dim == 0) return lr;
    const hd: usize = unpermute_head_dim;
    const half = hd / 2;
    const h_base = (lr / hd) * hd;
    const in_h = lr % hd;
    return if (in_h < half) h_base + in_h * 2 else h_base + (in_h - half) * 2 + 1;
}

fn repackSliceImpl(
    allocator: std.mem.Allocator,
    kind: GgmlKind,
    raw: []const u8,
    row_start: u32,
    row_count: u32,
    full_k_cols: u32,
    col_start: u32,
    k_slice: u32,
    unpermute_head_dim: u32,
) !RepackedGgmlSlice {
    const bk = kind.blkElems();
    if (full_k_cols == 0 or (full_k_cols % bk) != 0) return error.UnalignedKCols;
    if (k_slice == 0 or (col_start % bk) != 0 or (k_slice % bk) != 0) return error.UnalignedKCols;
    if (col_start + k_slice > full_k_cols) return error.SliceOutOfBounds;
    if (unpermute_head_dim != 0) {
        if ((unpermute_head_dim % 2) != 0 or (row_count % unpermute_head_dim) != 0) {
            return error.InvalidRopeHeadDim;
        }
    }

    const full_row_bytes = try kind.rowRawBytes(full_k_cols);
    const total_rows = raw.len / full_row_bytes;
    if (raw.len != total_rows * full_row_bytes) return error.InvalidRawLength;
    if (row_start + row_count > total_rows) return error.SliceOutOfBounds;

    const r_total = ((row_count + ROW_GROUP - 1) / ROW_GROUP) * ROW_GROUP;
    const rg_cnt: usize = @intCast(r_total / ROW_GROUP);
    const n_kb: usize = @intCast(k_slice / bk);
    const total_blks = rg_cnt * n_kb;
    const kb_off: usize = @intCast(col_start / bk);
    const blk_bytes = kind.rawBlockBytes();

    const qs_bytes = try allocator.alloc(u8, total_blks * kind.qsWordsPerBlk() * 64 * 4);
    errdefer allocator.free(qs_bytes);
    @memset(qs_bytes, 0);

    const d_bytes = try allocator.alloc(u8, total_blks * 64 * kind.dWordBytes());
    errdefer allocator.free(d_bytes);
    @memset(d_bytes, 0);

    const scales_len = total_blks * kind.scalesWordsPerBlk() * 64 * 4;
    const scales_bytes: []u8 = if (scales_len > 0) try allocator.alloc(u8, scales_len) else &.{};
    errdefer if (scales_bytes.len > 0) allocator.free(scales_bytes);
    if (scales_bytes.len > 0) @memset(scales_bytes, 0);

    const aux_len = total_blks * kind.auxWordsPerBlk() * 64 * 4;
    const aux_bytes: []u8 = if (aux_len > 0) try allocator.alloc(u8, aux_len) else &.{};
    errdefer if (aux_bytes.len > 0) allocator.free(aux_bytes);
    if (aux_bytes.len > 0) @memset(aux_bytes, 0);

    for (0..row_count) |lr| {
        const mapped_lr = unpermuteInterleavedRopeRow(lr, unpermute_head_dim);
        const src_row = raw[@as(usize, row_start + @as(u32, @intCast(mapped_lr))) * full_row_bytes ..][0..full_row_bytes];
        const rg = lr / ROW_GROUP;
        const r64 = lr % ROW_GROUP;
        for (0..n_kb) |kb| {
            const blk = src_row[(kb_off + kb) * blk_bytes ..][0..blk_bytes];
            repackBlockIntoSlot(kind, blk, rg, kb, r64, n_kb, qs_bytes, d_bytes, scales_bytes, aux_bytes);
        }
    }

    return .{
        .qs_bytes = qs_bytes,
        .d_bytes = d_bytes,
        .scales_bytes = scales_bytes,
        .aux_bytes = aux_bytes,
        .r_logical = row_count,
        .r_total = r_total,
        .k_cols = k_slice,
        .kind = kind,
    };
}

/// Repacks concatenated row slices `[row_start_a..+count_a ; row_start_b..+count_b]`
/// (same GgmlKind, e.g. `w13 = [gate; up]` or `idx_qk = [q; k]`).
pub fn repackConcatRows(
    allocator: std.mem.Allocator,
    kind: GgmlKind,
    raw_a: []const u8,
    raw_b: []const u8,
    k_cols: u32,
) !RepackedGgmlSlice {
    const row_bytes = try kind.rowRawBytes(k_cols);
    const rows_a: u32 = @intCast(raw_a.len / row_bytes);
    const rows_b: u32 = @intCast(raw_b.len / row_bytes);
    const combined = try allocator.alloc(u8, raw_a.len + raw_b.len);
    defer allocator.free(combined);
    @memcpy(combined[0..raw_a.len], raw_a);
    @memcpy(combined[raw_a.len..], raw_b);
    return repackSlice(allocator, kind, combined, 0, rows_a + rows_b, k_cols, 0, k_cols);
}

pub fn repack(
    allocator: std.mem.Allocator,
    kind: GgmlKind,
    raw: []const u8,
    r_logical: u32,
    k_cols: u32,
) !RepackedGgmlSlice {
    return repackSlice(allocator, kind, raw, 0, r_logical, k_cols, 0, k_cols);
}

pub fn repackFromGgufTensor(
    allocator: std.mem.Allocator,
    gf: *const gguf.GgufFile,
    info: *const gguf.TensorInfo,
) !RepackedGgmlSlice {
    return repackFromGgufTensorUnpermuteRope(allocator, gf, info, 0);
}

/// Repacks a 2D GGUF tensor and optionally converts llama.cpp interleaved RoPE
/// head rows `[0, hd/2, 1, hd/2+1, ...]` back to NeoX split-half order `[0..hd-1]`.
pub fn repackFromGgufTensorUnpermuteRope(
    allocator: std.mem.Allocator,
    gf: *const gguf.GgufFile,
    info: *const gguf.TensorInfo,
    unpermute_head_dim: u32,
) !RepackedGgmlSlice {
    if (info.n_dims != 2) return error.Expected2DTensor;
    const k_cols: u32 = @intCast(info.dims[0]);
    const r_logical: u32 = @intCast(info.dims[1]);
    const kind = GgmlKind.fromGgufType(info.ggml_type) orelse return error.UnsupportedGgmlType;
    return repackSliceImpl(allocator, kind, gf.tensorData(info), 0, r_logical, k_cols, 0, k_cols, unpermute_head_dim);
}

/// Decodes repacked `K-first R_GROUP=64` data back to dense F32 `[r_total, k_cols]` for parity testing.
pub fn dequantRepackedToF32(rep: *const RepackedGgmlSlice, out_f32: []f32) !void {
    if (out_f32.len != @as(usize, rep.r_total) * rep.k_cols) return error.InvalidOutputSize;
    const bk = rep.kind.blkElems();
    const rg_cnt: usize = @intCast(rep.r_total / ROW_GROUP);
    const n_kb: usize = @intCast(rep.k_cols / bk);
    const qs_words = rep.kind.qsWordsPerBlk();
    const sc_words = rep.kind.scalesWordsPerBlk();
    const aux_words = rep.kind.auxWordsPerBlk();

    for (0..rg_cnt) |rg| {
        for (0..ROW_GROUP) |r64| {
            const row = rg * ROW_GROUP + r64;
            const out_row = out_f32[row * rep.k_cols ..][0..rep.k_cols];
            for (0..n_kb) |kb| {
                const blk_idx = rg * n_kb + kb;
                switch (rep.kind) {
                    .iq4_nl => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        const dst = out_row[kb * 32 ..][0..32];
                        for (0..4) |w| {
                            const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + w) * 64 + r64) * 4 ..][0..4]);
                            for (0..4) |b| {
                                const byte: u8 = @intCast((qw >> @intCast(b * 8)) & 0xFF);
                                dst[w * 4 + b] = d * @as(f32, @floatFromInt(KVALUES_IQ4NL[byte & 0xF]));
                                dst[16 + w * 4 + b] = d * @as(f32, @floatFromInt(KVALUES_IQ4NL[byte >> 4]));
                            }
                        }
                    },
                    .q8_0 => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        const dst = out_row[kb * 32 ..][0..32];
                        for (0..8) |w| {
                            const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + w) * 64 + r64) * 4 ..][0..4]);
                            for (0..4) |b| {
                                const qv: i8 = @bitCast(@as(u8, @intCast((qw >> @intCast(b * 8)) & 0xFF)));
                                dst[w * 4 + b] = d * @as(f32, @floatFromInt(qv));
                            }
                        }
                    },
                    .iq4_xs => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        const sc0 = readU32Le(rep.scales_bytes[((blk_idx * sc_words + 0) * 64 + r64) * 4 ..][0..4]);
                        const sc1 = readU32Le(rep.scales_bytes[((blk_idx * sc_words + 1) * 64 + r64) * 4 ..][0..4]);
                        for (0..8) |ib| {
                            const sc_w = if (ib < 4) sc0 else sc1;
                            const s8: i8 = @bitCast(@as(u8, @intCast((sc_w >> @intCast((ib & 3) * 8)) & 0xFF)));
                            const dl = d * @as(f32, @floatFromInt(s8));
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..4) |j| {
                                const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 4 + j) * 64 + r64) * 4 ..][0..4]);
                                for (0..4) |b| {
                                    const byte: u8 = @intCast((qw >> @intCast(b * 8)) & 0xFF);
                                    dst[j * 4 + b] = dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[byte & 0xF]));
                                    dst[16 + j * 4 + b] = dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[byte >> 4]));
                                }
                            }
                        }
                    },
                    .q4_k, .q5_k => {
                        const dm_w = readU32Le(rep.d_bytes[(blk_idx * 64 + r64) * 4 ..][0..4]);
                        const d = f16BitsToF32(@intCast(dm_w & 0xFFFF));
                        const dmin = f16BitsToF32(@intCast(dm_w >> 16));
                        const is_q5 = (rep.kind == .q5_k);
                        for (0..8) |ib| {
                            const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                            const mn_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + 2 + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                            const sc: f32 = @floatFromInt((sc_w >> @intCast((ib & 3) * 8)) & 0xFF);
                            const mn: f32 = @floatFromInt((mn_w >> @intCast((ib & 3) * 8)) & 0xFF);
                            const dl = d * sc;
                            const ml = dmin * mn;
                            const chunk = ib >> 1;
                            const nib_shift: u5 = if ((ib & 1) != 0) 4 else 0;
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..8) |j| {
                                const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + chunk * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                const hw = if (is_q5) readU32Le(rep.aux_bytes[((blk_idx * aux_words + j) * 64 + r64) * 4 ..][0..4]) else 0;
                                for (0..4) |b| {
                                    const s: u5 = @intCast(b * 8);
                                    var q: i32 = @intCast(((qw >> s) >> nib_shift) & 0xF);
                                    if (is_q5 and (((hw >> s) >> @intCast(ib)) & 1) != 0) q += 16;
                                    dst[j * 4 + b] = dl * @as(f32, @floatFromInt(q)) - ml;
                                }
                            }
                        }
                    },
                    .q6_k => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        for (0..8) |ib| {
                            const hc = ib >> 2;
                            const q_hi_nib = (ib >> 1) & 1;
                            const p = ib & 1;
                            const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + hc * 2 + q_hi_nib) * 64 + r64) * 4 ..][0..4]);
                            const sc0: f32 = @floatFromInt(@as(i8, @bitCast(@as(u8, @intCast((sc_w >> @intCast((p * 2 + 0) * 8)) & 0xFF)))));
                            const sc1: f32 = @floatFromInt(@as(i8, @bitCast(@as(u8, @intCast((sc_w >> @intCast((p * 2 + 1) * 8)) & 0xFF)))));
                            const nib_shift: u5 = if (q_hi_nib != 0) 4 else 0;
                            const hbit_idx: u5 = @intCast((ib & 3) * 2);
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..8) |j| {
                                const ql = readU32Le(rep.qs_bytes[((blk_idx * qs_words + hc * 16 + p * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                const qh = readU32Le(rep.aux_bytes[((blk_idx * aux_words + hc * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                const sc_eff = if (j < 4) sc0 else sc1;
                                for (0..4) |b| {
                                    const s: u5 = @intCast(b * 8);
                                    const lo4: u32 = ((ql >> s) >> nib_shift) & 0xF;
                                    const hi2: u32 = (((qh >> s) >> hbit_idx) & 3) << 4;
                                    const q: i32 = @as(i32, @intCast(lo4 | hi2)) - 32;
                                    dst[j * 4 + b] = d * sc_eff * @as(f32, @floatFromInt(q));
                                }
                            }
                        }
                    },
                }
            }
        }
    }
}

pub const BlobEntry = struct {
    kind: u32,
    flags: u32,
    r_total: u32,
    k_cols: u32,
    qs_off: u64,
    qs_len: u64,
    d_off: u64,
    d_len: u64,
    scales_off: u64,
    scales_len: u64,
    aux_off: u64,
    aux_len: u64,
};

const BLOB_HEADER_BYTES: usize = 16;
const BLOB_ENTRY_BYTES: usize = 80;

fn alignUp64(v: usize) usize {
    return (v + 63) & ~@as(usize, 63);
}

/// Serializes 1 (dense) or E (MoE experts) repacked slices into one 64B-aligned `GGMLBLB1` blob.
pub fn buildGgmlBlob(allocator: std.mem.Allocator, slices: []const RepackedGgmlSlice) ![]u8 {
    if (slices.len == 0) return error.EmptyBlob;
    const table_end = alignUp64(BLOB_HEADER_BYTES + slices.len * BLOB_ENTRY_BYTES);
    var total_bytes: usize = table_end;
    for (slices) |sl| {
        total_bytes += alignUp64(sl.qs_bytes.len);
        total_bytes += alignUp64(sl.d_bytes.len);
        total_bytes += alignUp64(sl.scales_bytes.len);
        total_bytes += alignUp64(sl.aux_bytes.len);
    }

    const out = try allocator.alloc(u8, total_bytes);
    errdefer allocator.free(out);
    @memset(out, 0);

    @memcpy(out[0..8], &GGML_BLOB_MAGIC);
    writeU32Le(out[8..12], @intCast(slices.len));
    writeU32Le(out[12..16], 0);

    var cursor: usize = table_end;
    for (slices, 0..) |sl, i| {
        const eo = BLOB_HEADER_BYTES + i * BLOB_ENTRY_BYTES;
        writeU32Le(out[eo + 0 ..][0..4], @intFromEnum(sl.kind));
        writeU32Le(out[eo + 4 ..][0..4], sl.flags);
        writeU32Le(out[eo + 8 ..][0..4], sl.r_total);
        writeU32Le(out[eo + 12 ..][0..4], sl.k_cols);

        const qs_off = cursor;
        if (sl.qs_bytes.len > 0) @memcpy(out[cursor..][0..sl.qs_bytes.len], sl.qs_bytes);
        cursor += alignUp64(sl.qs_bytes.len);

        const d_off = cursor;
        if (sl.d_bytes.len > 0) @memcpy(out[cursor..][0..sl.d_bytes.len], sl.d_bytes);
        cursor += alignUp64(sl.d_bytes.len);

        const scales_off = if (sl.scales_bytes.len > 0) cursor else 0;
        if (sl.scales_bytes.len > 0) @memcpy(out[cursor..][0..sl.scales_bytes.len], sl.scales_bytes);
        cursor += alignUp64(sl.scales_bytes.len);

        const aux_off = if (sl.aux_bytes.len > 0) cursor else 0;
        if (sl.aux_bytes.len > 0) @memcpy(out[cursor..][0..sl.aux_bytes.len], sl.aux_bytes);
        cursor += alignUp64(sl.aux_bytes.len);

        std.mem.writeInt(u64, out[eo + 16 ..][0..8], qs_off, .little);
        std.mem.writeInt(u64, out[eo + 24 ..][0..8], sl.qs_bytes.len, .little);
        std.mem.writeInt(u64, out[eo + 32 ..][0..8], d_off, .little);
        std.mem.writeInt(u64, out[eo + 40 ..][0..8], sl.d_bytes.len, .little);
        std.mem.writeInt(u64, out[eo + 48 ..][0..8], scales_off, .little);
        std.mem.writeInt(u64, out[eo + 56 ..][0..8], sl.scales_bytes.len, .little);
        std.mem.writeInt(u64, out[eo + 64 ..][0..8], aux_off, .little);
        std.mem.writeInt(u64, out[eo + 72 ..][0..8], sl.aux_bytes.len, .little);
    }
    return out;
}

pub fn parseGgmlBlobNumDescs(blob: []const u8) !u32 {
    if (blob.len < BLOB_HEADER_BYTES) return error.TruncatedGgmlBlob;
    if (!std.mem.eql(u8, blob[0..8], &GGML_BLOB_MAGIC)) return error.InvalidGgmlBlobMagic;
    const n = readU32Le(blob[8..12]);
    if (n == 0 or blob.len < BLOB_HEADER_BYTES + @as(usize, n) * BLOB_ENTRY_BYTES) {
        return error.TruncatedGgmlBlob;
    }
    return n;
}

pub fn fillGgmlDescsFromBlob(blob: []const u8, base_va: u64, out_descs: []abi.Hix2GgmlDesc) !u32 {
    const n = try parseGgmlBlobNumDescs(blob);
    if (out_descs.len < n) return error.OutputTooSmall;
    for (0..n) |i| {
        const eo = BLOB_HEADER_BYTES + i * BLOB_ENTRY_BYTES;
        const kind = readU32Le(blob[eo + 0 ..][0..4]);
        const flags = readU32Le(blob[eo + 4 ..][0..4]);
        const r_total = readU32Le(blob[eo + 8 ..][0..4]);
        const k_cols = readU32Le(blob[eo + 12 ..][0..4]);
        const qs_off = std.mem.readInt(u64, blob[eo + 16 ..][0..8], .little);
        const qs_len = std.mem.readInt(u64, blob[eo + 24 ..][0..8], .little);
        const d_off = std.mem.readInt(u64, blob[eo + 32 ..][0..8], .little);
        const d_len = std.mem.readInt(u64, blob[eo + 40 ..][0..8], .little);
        const sc_off = std.mem.readInt(u64, blob[eo + 48 ..][0..8], .little);
        const sc_len = std.mem.readInt(u64, blob[eo + 56 ..][0..8], .little);
        const aux_off = std.mem.readInt(u64, blob[eo + 64 ..][0..8], .little);
        const aux_len = std.mem.readInt(u64, blob[eo + 72 ..][0..8], .little);

        if (qs_off + qs_len > blob.len or d_off + d_len > blob.len or
            sc_off + sc_len > blob.len or aux_off + aux_len > blob.len)
        {
            return error.TruncatedGgmlBlob;
        }
        out_descs[i] = .{
            .qs_va = base_va + qs_off,
            .d_va = base_va + d_off,
            .scales_va = if (sc_len > 0) base_va + sc_off else 0,
            .aux_va = if (aux_len > 0) base_va + aux_off else 0,
            .r_total = r_total,
            .k_cols = k_cols,
            .kind = kind,
            .flags = flags,
            .pad = .{ 0, 0, 0, 0 },
        };
    }
    return n;
}

/// CPU activation per-32 symmetric int8 quantization oracle matching `hix2_ggml_quant_a8`.
pub fn quantizeActPer32Cpu(
    x_f16: []const u16,
    m_tokens: u32,
    k_cols: u32,
    out_i8: []i8,
    out_sc: []f32,
    out_sum: []f32,
) !void {
    if ((k_cols % 32) != 0) return error.UnalignedKCols;
    const n_k32 = k_cols / 32;
    if (x_f16.len != @as(usize, m_tokens) * k_cols or
        out_i8.len != @as(usize, m_tokens) * k_cols or
        out_sc.len != @as(usize, m_tokens) * n_k32 or
        out_sum.len != @as(usize, m_tokens) * n_k32)
    {
        return error.BufferSizeMismatch;
    }

    for (0..m_tokens) |m| {
        for (0..n_k32) |sb| {
            const base = m * k_cols + sb * 32;
            var amax: f32 = 0.0;
            var vals: [32]f32 = undefined;
            for (0..32) |j| {
                const v = f16BitsToF32(x_f16[base + j]);
                vals[j] = v;
                amax = @max(amax, @abs(v));
            }
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            var qsum: i32 = 0;
            for (0..32) |j| {
                const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(vals[j] * inv))), -127, 127);
                out_i8[base + j] = @intCast(qi);
                qsum += qi;
            }
            out_sc[m * n_k32 + sb] = sc;
            out_sum[m * n_k32 + sb] = @as(f32, @floatFromInt(qsum)) * sc;
        }
    }
}

/// FP64 reference oracle matching `hix2_ggml_*_gemv_a8` / `gemm_a8` W * X_a8 dot products.
pub fn refGemmA8F64(
    rep: *const RepackedGgmlSlice,
    x_i8: []const i8,
    x_sc: []const f32,
    x_sum: []const f32,
    m_tokens: u32,
    out_f32: []f32,
) !void {
    const r_total = rep.r_total;
    const k_cols = rep.k_cols;
    const n_k32 = k_cols / 32;
    if (out_f32.len != @as(usize, m_tokens) * r_total) return error.InvalidOutputSize;

    const bk = rep.kind.blkElems();
    const rg_cnt: usize = @intCast(r_total / ROW_GROUP);
    const n_kb: usize = @intCast(k_cols / bk);
    const sb_per_blk: usize = @intCast(bk / 32);
    const qs_words = rep.kind.qsWordsPerBlk();
    const sc_words = rep.kind.scalesWordsPerBlk();
    const aux_words = rep.kind.auxWordsPerBlk();

    for (0..m_tokens) |m| {
        const xm_i8 = x_i8[m * k_cols ..][0..k_cols];
        const xm_sc = x_sc[m * n_k32 ..][0..n_k32];
        const xm_sum = x_sum[m * n_k32 ..][0..n_k32];
        for (0..rg_cnt) |rg| {
            for (0..ROW_GROUP) |r64| {
                const row = rg * ROW_GROUP + r64;
                var acc: f64 = 0.0;
                for (0..n_kb) |kb| {
                    const blk_idx = rg * n_kb + kb;
                    for (0..sb_per_blk) |ib| {
                        const k32 = kb * sb_per_blk + ib;
                        const xsc_f: f64 = @floatCast(xm_sc[k32]);
                        const xsum_f: f64 = @floatCast(xm_sum[k32]);
                        switch (rep.kind) {
                            .iq4_nl, .iq4_xs => {
                                const d: f64 = @floatCast(f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2])));
                                var dl = d;
                                if (rep.kind == .iq4_xs) {
                                    const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                                    const s8: i8 = @bitCast(@as(u8, @intCast((sc_w >> @intCast((ib & 3) * 8)) & 0xFF)));
                                    dl *= @floatFromInt(s8);
                                }
                                var dot: i32 = 0;
                                for (0..4) |j| {
                                    const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 4 + j) * 64 + r64) * 4 ..][0..4]);
                                    for (0..4) |b| {
                                        const byte: u8 = @intCast((qw >> @intCast(b * 8)) & 0xFF);
                                        dot += @as(i32, KVALUES_IQ4NL[byte & 0xF]) * @as(i32, xm_i8[k32 * 32 + j * 4 + b]);
                                        dot += @as(i32, KVALUES_IQ4NL[byte >> 4]) * @as(i32, xm_i8[k32 * 32 + 16 + j * 4 + b]);
                                    }
                                }
                                acc += @as(f64, @floatFromInt(dot)) * (dl * xsc_f);
                            },
                            .q8_0 => {
                                const d: f64 = @floatCast(f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2])));
                                var dot: i32 = 0;
                                for (0..8) |j| {
                                    const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + j) * 64 + r64) * 4 ..][0..4]);
                                    for (0..4) |b| {
                                        const qv: i8 = @bitCast(@as(u8, @intCast((qw >> @intCast(b * 8)) & 0xFF)));
                                        dot += @as(i32, qv) * @as(i32, xm_i8[k32 * 32 + j * 4 + b]);
                                    }
                                }
                                acc += @as(f64, @floatFromInt(dot)) * (d * xsc_f);
                            },
                            .q4_k, .q5_k => {
                                const dm_w = readU32Le(rep.d_bytes[(blk_idx * 64 + r64) * 4 ..][0..4]);
                                const d: f64 = @floatCast(f16BitsToF32(@intCast(dm_w & 0xFFFF)));
                                const dmin: f64 = @floatCast(f16BitsToF32(@intCast(dm_w >> 16)));
                                const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                                const mn_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + 2 + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                                const sc: f64 = @floatFromInt((sc_w >> @intCast((ib & 3) * 8)) & 0xFF);
                                const mn: f64 = @floatFromInt((mn_w >> @intCast((ib & 3) * 8)) & 0xFF);
                                const chunk = ib >> 1;
                                const nib_shift: u5 = if ((ib & 1) != 0) 4 else 0;
                                const is_q5 = (rep.kind == .q5_k);
                                var dot: i32 = 0;
                                for (0..8) |j| {
                                    const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + chunk * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                    const hw = if (is_q5) readU32Le(rep.aux_bytes[((blk_idx * aux_words + j) * 64 + r64) * 4 ..][0..4]) else 0;
                                    for (0..4) |b| {
                                        const s: u5 = @intCast(b * 8);
                                        var q: i32 = @intCast(((qw >> s) >> nib_shift) & 0xF);
                                        if (is_q5 and (((hw >> s) >> @intCast(ib)) & 1) != 0) q += 16;
                                        dot += q * @as(i32, xm_i8[k32 * 32 + j * 4 + b]);
                                    }
                                }
                                acc += @as(f64, @floatFromInt(dot)) * (d * sc * xsc_f) - (dmin * mn) * xsum_f;
                            },
                            .q6_k => {
                                const d: f64 = @floatCast(f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2])));
                                const hc = ib >> 2;
                                const q_hi_nib = (ib >> 1) & 1;
                                const p = ib & 1;
                                const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + hc * 2 + q_hi_nib) * 64 + r64) * 4 ..][0..4]);
                                const sc0: f64 = @floatFromInt(@as(i8, @bitCast(@as(u8, @intCast((sc_w >> @intCast((p * 2 + 0) * 8)) & 0xFF)))));
                                const sc1: f64 = @floatFromInt(@as(i8, @bitCast(@as(u8, @intCast((sc_w >> @intCast((p * 2 + 1) * 8)) & 0xFF)))));
                                const nib_shift: u5 = if (q_hi_nib != 0) 4 else 0;
                                const hbit_idx: u5 = @intCast((ib & 3) * 2);
                                var d0: i32 = 0;
                                var d1: i32 = 0;
                                for (0..8) |j| {
                                    const ql = readU32Le(rep.qs_bytes[((blk_idx * qs_words + hc * 16 + p * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                    const qh = readU32Le(rep.aux_bytes[((blk_idx * aux_words + hc * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                    for (0..4) |b| {
                                        const s: u5 = @intCast(b * 8);
                                        const lo4: u32 = ((ql >> s) >> nib_shift) & 0xF;
                                        const hi2: u32 = (((qh >> s) >> hbit_idx) & 3) << 4;
                                        const q: i32 = @as(i32, @intCast(lo4 | hi2)) - 32;
                                        const xv = @as(i32, xm_i8[k32 * 32 + j * 4 + b]);
                                        if (j < 4) d0 += q * xv else d1 += q * xv;
                                    }
                                }
                                acc += (@as(f64, @floatFromInt(d0)) * (d * sc0) + @as(f64, @floatFromInt(d1)) * (d * sc1)) * xsc_f;
                            },
                        }
                    }
                }
                out_f32[m * r_total + row] = @floatCast(acc);
            }
        }
    }
}

/// FP64 exact reference `Y[m, r] = sum_k dequant(W[r, k]) * f16(X[m, k])`.
pub fn refGemmExactF64(
    allocator: std.mem.Allocator,
    kind: GgmlKind,
    raw: []const u8,
    r_logical: u32,
    k_cols: u32,
    x_f16: []const u16,
    m_tokens: u32,
    out_f32: []f32,
) !void {
    if (out_f32.len < @as(usize, m_tokens) * r_logical) return error.InvalidOutputSize;
    const row_bytes = try kind.rowRawBytes(k_cols);
    const w_row = try allocator.alloc(f32, k_cols);
    defer allocator.free(w_row);

    for (0..r_logical) |r| {
        try dequantRow(kind, raw[r * row_bytes ..][0..row_bytes], w_row);
        for (0..m_tokens) |m| {
            const x_row = x_f16[m * k_cols ..][0..k_cols];
            var acc: f64 = 0.0;
            for (0..k_cols) |k| {
                acc += @as(f64, @floatCast(w_row[k])) * @as(f64, @floatCast(f16BitsToF32(x_row[k])));
            }
            out_f32[m * r_logical + r] = @floatCast(acc);
        }
    }
}

test "all 6 ggml formats: canonical decode, K-first repack 0-ULP roundtrip, GGUF bridge, and GGMLBLB1" {
    const allocator = std.testing.allocator;
    const kinds = [_]GgmlKind{ .iq4_nl, .iq4_xs, .q4_k, .q5_k, .q6_k, .q8_0 };
    const r: u32 = 77;
    const k: u32 = 512;

    const src_f32 = try allocator.alloc(f32, r * k);
    defer allocator.free(src_f32);
    for (src_f32, 0..) |*dst, idx| {
        const x = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 97)) - 48)) * 0.03125;
        dst.* = x + @as(f32, if ((idx & 7) == 0) 0.15 else -0.05);
    }

    const w_ref = try allocator.alloc(f32, r * k);
    defer allocator.free(w_ref);

    var rep_list: [kinds.len]RepackedGgmlSlice = undefined;
    var n_built: usize = 0;
    defer for (0..n_built) |i| rep_list[i].deinit(allocator);

    for (kinds, 0..) |kind, ki| {
        const rb = try kind.rowRawBytes(k);
        const raw = try allocator.alloc(u8, r * rb);
        defer allocator.free(raw);
        for (0..r) |row| {
            try quantizeRow(kind, src_f32[row * k ..][0..k], raw[row * rb ..][0..rb]);
            try dequantRow(kind, raw[row * rb ..][0..rb], w_ref[row * k ..][0..k]);
        }

        // Verify repackSlice with col slicing (second half of K = 256..512)
        var rep = try repack(allocator, kind, raw, r, k);
        rep_list[ki] = rep;
        n_built += 1;
        try std.testing.expectEqual(@as(u32, 128), rep.r_total);

        const w_dec = try allocator.alloc(f32, rep.r_total * k);
        defer allocator.free(w_dec);
        try dequantRepackedToF32(&rep, w_dec);

        for (0..r) |row| {
            for (0..k) |col| {
                try std.testing.expectEqual(w_ref[row * k + col], w_dec[row * k + col]);
            }
        }
        // Padding rows [r .. 128) decode to exact zero
        for (r..rep.r_total) |row| {
            for (0..k) |col| {
                try std.testing.expectEqual(@as(f32, 0.0), w_dec[row * k + col]);
            }
        }

        // Check K-slice [col 256..512)
        var rep_k2 = try repackSlice(allocator, kind, raw, 0, r, k, 256, 256);
        defer rep_k2.deinit(allocator);
        const w_k2 = try allocator.alloc(f32, rep_k2.r_total * 256);
        defer allocator.free(w_k2);
        try dequantRepackedToF32(&rep_k2, w_k2);
        for (0..r) |row| {
            for (0..256) |col| {
                try std.testing.expectEqual(w_ref[row * k + 256 + col], w_k2[row * 256 + col]);
            }
        }
    }

    // Check GGMLBLB1 serialization + Hix2GgmlDesc hydration
    const blob = try buildGgmlBlob(allocator, rep_list[0..kinds.len]);
    defer allocator.free(blob);
    try std.testing.expectEqual(@as(u32, kinds.len), try parseGgmlBlobNumDescs(blob));
    var descs: [kinds.len]abi.Hix2GgmlDesc = undefined;
    const base_va: u64 = 0x1000_0000;
    const filled = try fillGgmlDescsFromBlob(blob, base_va, &descs);
    try std.testing.expectEqual(@as(u32, kinds.len), filled);
    for (kinds, 0..) |kind, i| {
        try std.testing.expectEqual(@intFromEnum(kind), descs[i].kind);
        try std.testing.expectEqual(@as(u32, 128), descs[i].r_total);
        try std.testing.expectEqual(k, descs[i].k_cols);
        try std.testing.expect((descs[i].qs_va & 63) == 0);
        try std.testing.expect((descs[i].d_va & 63) == 0);
    }

    // Check GGUF bridge on synthetic multi-tensor GGUF
    var q4_raw: [Q4_K_BLOCK_BYTES * 2]u8 = undefined;
    try quantizeRowQ4K(src_f32[0..256], q4_raw[0..Q4_K_BLOCK_BYTES]);
    try quantizeRowQ4K(src_f32[k .. k + 256], q4_raw[Q4_K_BLOCK_BYTES..]);
    const gguf_buf = try gguf.buildSyntheticGgufForTest(allocator, gguf.DEFAULT_ALIGNMENT, &.{}, &.{
        .{ .name = "blk.0.attn_q.weight", .dims = &.{ 256, 2 }, .ggml_type = .q4_k, .data = &q4_raw },
    });
    defer allocator.free(gguf_buf);
    var gf = try gguf.GgufFile.parseSlice(allocator, gguf_buf);
    defer gf.deinit();
    var rep_gf = try repackFromGgufTensor(allocator, &gf, gf.findTensor("blk.0.attn_q.weight").?);
    defer rep_gf.deinit(allocator);
    try std.testing.expectEqual(GgmlKind.q4_k, rep_gf.kind);
    try std.testing.expectEqual(@as(u32, 64), rep_gf.r_total);

    // Verify interleaved RoPE head unpermutation: [hf0, hf2, hf1, hf3] -> [hf0, hf1, hf2, hf3]
    var rope_raw: [Q4_K_BLOCK_BYTES * 4]u8 = undefined;
    const perm_idx = [4]usize{ 0, 2, 1, 3 };
    for (0..4) |pr| {
        const s_off = (perm_idx[pr] % 2) * k;
        try quantizeRowQ4K(src_f32[s_off .. s_off + 256], rope_raw[pr * Q4_K_BLOCK_BYTES ..][0..Q4_K_BLOCK_BYTES]);
    }
    const rope_gguf = try gguf.buildSyntheticGgufForTest(allocator, gguf.DEFAULT_ALIGNMENT, &.{}, &.{
        .{ .name = "blk.0.attn_q.weight", .dims = &.{ 256, 4 }, .ggml_type = .q4_k, .data = &rope_raw },
    });
    defer allocator.free(rope_gguf);
    var gf_rope = try gguf.GgufFile.parseSlice(allocator, rope_gguf);
    defer gf_rope.deinit();
    var rep_unperm = try repackFromGgufTensorUnpermuteRope(allocator, &gf_rope, gf_rope.findTensor("blk.0.attn_q.weight").?, 4);
    defer rep_unperm.deinit(allocator);
    const dec_unperm = try allocator.alloc(f32, @as(usize, rep_unperm.r_total) * rep_unperm.k_cols);
    defer allocator.free(dec_unperm);
    try dequantRepackedToF32(&rep_unperm, dec_unperm);
    const dec_orig = try allocator.alloc(f32, @as(usize, rep_gf.r_total) * rep_gf.k_cols);
    defer allocator.free(dec_orig);
    try dequantRepackedToF32(&rep_gf, dec_orig);
    try std.testing.expectEqualSlices(f32, dec_orig[0..256], dec_unperm[0..256]);
    try std.testing.expectEqualSlices(f32, dec_orig[256..512], dec_unperm[256..512]);
    try std.testing.expectEqualSlices(f32, dec_orig[0..256], dec_unperm[512..768]);
    try std.testing.expectEqualSlices(f32, dec_orig[256..512], dec_unperm[768..1024]);
}

test "GgmlKind.repackedRowBytes covers expanded repacked scale/aux planes" {
    try std.testing.expectEqual(@as(usize, 148), try GgmlKind.q4_k.repackedRowBytes(256));
    try std.testing.expect((try GgmlKind.q4_k.repackedRowBytes(256)) > (try GgmlKind.q4_k.rowRawBytes(256)));
    try std.testing.expect((try GgmlKind.q5_k.repackedRowBytes(256)) > (try GgmlKind.q5_k.rowRawBytes(256)));
    try std.testing.expectEqual(try GgmlKind.q6_k.rowRawBytes(256), try GgmlKind.q6_k.repackedRowBytes(256));
    try std.testing.expect((try GgmlKind.iq4_xs.repackedRowBytes(256)) >= (try GgmlKind.iq4_xs.rowRawBytes(256)));
    try std.testing.expectEqual(try GgmlKind.iq4_nl.rowRawBytes(32), try GgmlKind.iq4_nl.repackedRowBytes(32));
    try std.testing.expectEqual(try GgmlKind.q8_0.rowRawBytes(32), try GgmlKind.q8_0.repackedRowBytes(32));
}
