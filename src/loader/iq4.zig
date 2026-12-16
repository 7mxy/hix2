//! GGML IQ4_NL (type 20) & IQ4_XS (type 23) decoder, lossless K-first repacker (R_GROUP=64),
//! row/col TP sharding, GGUF tensor bridge, and FP64 reference oracle.

const std = @import("std");
const abi = @import("abi");
const codebooks = @import("codebooks");
const gguf = @import("gguf.zig");
const hi2_v5 = @import("hi2_v5.zig");

pub const ROW_GROUP: u32 = abi.HIX2_IQ4_R_GROUP;
pub const IQ4_NL_BLOCK_ELEMS: u32 = 32;
pub const IQ4_NL_BLOCK_BYTES: usize = 18;
pub const IQ4_XS_BLOCK_ELEMS: u32 = 256;
pub const IQ4_XS_BLOCK_BYTES: usize = 136;

pub const KVALUES_IQ4NL = codebooks.KVALUES_IQ4NL;
pub const CB4_IQ4NL_WORDS = [4]u32{
    abi.HIX2_IQ4_CB0,
    abi.HIX2_IQ4_CB1,
    abi.HIX2_IQ4_CB2,
    abi.HIX2_IQ4_CB3,
};

comptime {
    const packed_cb = hi2_v5.packCb4I8(KVALUES_IQ4NL);
    if (packed_cb[0] != CB4_IQ4NL_WORDS[0] or
        packed_cb[1] != CB4_IQ4NL_WORDS[1] or
        packed_cb[2] != CB4_IQ4NL_WORDS[2] or
        packed_cb[3] != CB4_IQ4NL_WORDS[3])
    {
        @compileError("CB4_IQ4NL_WORDS mismatch with KVALUES_IQ4NL");
    }
}

pub const Iq4Kind = enum(u32) {
    iq4_nl = abi.HIX2_IQ4_KIND_NL,
    iq4_xs = abi.HIX2_IQ4_KIND_XS,
};

pub fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

pub fn f32ToF16Bits(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

fn roundEvenF64(x: f64) f64 {
    const f = @floor(x);
    const d = x - f;
    if (d > 0.5) return f + 1.0;
    if (d < 0.5) return f;
    const fi: i64 = @intFromFloat(f);
    return if ((fi & 1) == 0) f else f + 1.0;
}

/// Canonical GGML `dequantize_row_iq4_nl` matching `llama.cpp/ggml/src/ggml-quants.c`.
pub fn dequantRowIq4Nl(raw_row: []const u8, out_f32: []f32) !void {
    if (out_f32.len == 0 or (out_f32.len % IQ4_NL_BLOCK_ELEMS) != 0) return error.InvalidIq4Alignment;
    const n_blk = out_f32.len / IQ4_NL_BLOCK_ELEMS;
    if (raw_row.len != n_blk * IQ4_NL_BLOCK_BYTES) return error.LengthMismatch;

    for (0..n_blk) |b| {
        const blk = raw_row[b * IQ4_NL_BLOCK_BYTES ..][0..IQ4_NL_BLOCK_BYTES];
        const d = f16BitsToF32(std.mem.readInt(u16, blk[0..2], .little));
        const qs = blk[2..18];
        const y = out_f32[b * 32 ..][0..32];
        for (0..16) |j| {
            y[j] = d * @as(f32, @floatFromInt(KVALUES_IQ4NL[qs[j] & 0xF]));
            y[j + 16] = d * @as(f32, @floatFromInt(KVALUES_IQ4NL[qs[j] >> 4]));
        }
    }
}

/// Canonical GGML `dequantize_row_iq4_xs` matching `llama.cpp/ggml/src/ggml-quants.c`.
pub fn dequantRowIq4Xs(raw_row: []const u8, out_f32: []f32) !void {
    if (out_f32.len == 0 or (out_f32.len % IQ4_XS_BLOCK_ELEMS) != 0) return error.InvalidIq4Alignment;
    const n_sb = out_f32.len / IQ4_XS_BLOCK_ELEMS;
    if (raw_row.len != n_sb * IQ4_XS_BLOCK_BYTES) return error.LengthMismatch;

    for (0..n_sb) |sb| {
        const blk = raw_row[sb * IQ4_XS_BLOCK_BYTES ..][0..IQ4_XS_BLOCK_BYTES];
        const d = f16BitsToF32(std.mem.readInt(u16, blk[0..2], .little));
        const scales_h = std.mem.readInt(u16, blk[2..4], .little);
        const scales_l = blk[4..8];
        const qs_all = blk[8..136];
        const y_sb = out_f32[sb * 256 ..][0..256];

        for (0..8) |ib| {
            const lo4: u32 = (scales_l[ib / 2] >> @intCast(4 * (ib % 2))) & 0xF;
            const hi2: u32 = (scales_h >> @intCast(2 * ib)) & 3;
            const ls: i32 = @intCast(lo4 | (hi2 << 4));
            const dl: f32 = d * @as(f32, @floatFromInt(ls - 32));
            const qs = qs_all[ib * 16 ..][0..16];
            const y = y_sb[ib * 32 ..][0..32];
            for (0..16) |j| {
                y[j] = dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[qs[j] & 0xF]));
                y[j + 16] = dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[qs[j] >> 4]));
            }
        }
    }
}

fn nearestIq4NlIdx(scaled: f32) u8 {
    var best_idx: u8 = 0;
    var best_dist: f32 = std.math.inf(f32);
    for (KVALUES_IQ4NL, 0..) |kv, idx| {
        const dist = @abs(scaled - @as(f32, @floatFromInt(kv)));
        if (dist < best_dist) {
            best_dist = dist;
            best_idx = @intCast(idx);
        }
    }
    return best_idx;
}

/// Reference IQ4_NL quantizer for unit and parity tests.
pub fn quantizeRowIq4Nl(src_f32: []const f32, out_raw: []u8) !void {
    if (src_f32.len == 0 or (src_f32.len % IQ4_NL_BLOCK_ELEMS) != 0) return error.InvalidIq4Alignment;
    const n_blk = src_f32.len / IQ4_NL_BLOCK_ELEMS;
    if (out_raw.len != n_blk * IQ4_NL_BLOCK_BYTES) return error.LengthMismatch;

    for (0..n_blk) |b| {
        const x = src_f32[b * 32 ..][0..32];
        var amax: f32 = 0.0;
        for (x) |v| {
            const av = @abs(v);
            if (av > amax) amax = av;
        }
        const d: f32 = if (amax > 0.0) amax / 119.0 else 0.0;
        const d_bits = f32ToF16Bits(d);
        const d_q = f16BitsToF32(d_bits);
        const inv_d: f32 = if (d_q != 0.0) 1.0 / d_q else 0.0;

        const dst = out_raw[b * IQ4_NL_BLOCK_BYTES ..][0..IQ4_NL_BLOCK_BYTES];
        std.mem.writeInt(u16, dst[0..2], d_bits, .little);
        for (0..16) |j| {
            const idx0 = nearestIq4NlIdx(x[j] * inv_d);
            const idx1 = nearestIq4NlIdx(x[j + 16] * inv_d);
            dst[2 + j] = idx0 | (idx1 << 4);
        }
    }
}

/// Reference IQ4_XS quantizer for unit and parity tests.
pub fn quantizeRowIq4Xs(src_f32: []const f32, out_raw: []u8) !void {
    if (src_f32.len == 0 or (src_f32.len % IQ4_XS_BLOCK_ELEMS) != 0) return error.InvalidIq4Alignment;
    const n_sb = src_f32.len / IQ4_XS_BLOCK_ELEMS;
    if (out_raw.len != n_sb * IQ4_XS_BLOCK_BYTES) return error.LengthMismatch;

    for (0..n_sb) |sb| {
        const x_sb = src_f32[sb * 256 ..][0..256];
        var sub_d: [8]f32 = undefined;
        var max_abs_d: f32 = 0.0;
        for (0..8) |ib| {
            const x = x_sb[ib * 32 ..][0..32];
            var amax: f32 = 0.0;
            for (x) |v| {
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            sub_d[ib] = amax / 119.0;
            if (sub_d[ib] > max_abs_d) max_abs_d = sub_d[ib];
        }
        const d: f32 = if (max_abs_d > 0.0) max_abs_d / 31.0 else 0.0;
        const d_bits = f32ToF16Bits(d);
        const d_q = f16BitsToF32(d_bits);

        const dst = out_raw[sb * IQ4_XS_BLOCK_BYTES ..][0..IQ4_XS_BLOCK_BYTES];
        std.mem.writeInt(u16, dst[0..2], d_bits, .little);
        var scales_h: u16 = 0;
        var scales_l: [4]u8 = @splat(0);

        for (0..8) |ib| {
            const ls_raw: i32 = if (d_q != 0.0) blk: {
                const q = @as(i32, @intFromFloat(roundEvenF64(@as(f64, sub_d[ib] / d_q)))) + 32;
                break :blk std.math.clamp(q, 0, 63);
            } else 32;
            const ls_u: u32 = @intCast(ls_raw);
            if ((ib & 1) == 0) {
                scales_l[ib / 2] = @intCast(ls_u & 0xF);
            } else {
                scales_l[ib / 2] |= @intCast((ls_u & 0xF) << 4);
            }
            scales_h |= @as(u16, @intCast((ls_u >> 4) & 3)) << @intCast(2 * ib);

            const dl = d_q * @as(f32, @floatFromInt(ls_raw - 32));
            const inv_dl: f32 = if (dl != 0.0) 1.0 / dl else 0.0;
            const x = x_sb[ib * 32 ..][0..32];
            const qs = dst[8 + ib * 16 ..][0..16];
            for (0..16) |j| {
                const idx0 = nearestIq4NlIdx(x[j] * inv_dl);
                const idx1 = nearestIq4NlIdx(x[j + 16] * inv_dl);
                qs[j] = idx0 | (idx1 << 4);
            }
        }
        std.mem.writeInt(u16, dst[2..4], scales_h, .little);
        @memcpy(dst[4..8], &scales_l);
    }
}

pub const RepackedIq4Slice = struct {
    allocator: std.mem.Allocator,
    kind: Iq4Kind,
    r_total: u32,
    k_cols: u32,
    codes: []u32,
    scales: []u32,

    pub fn deinit(self: *RepackedIq4Slice) void {
        self.allocator.free(self.codes);
        self.allocator.free(self.scales);
    }

    pub fn toDesc(self: *const RepackedIq4Slice, codes_va: u64, scales_va: u64) abi.Hix2Iq4Desc {
        return .{
            .codes_va = codes_va,
            .scales_va = scales_va,
            .r_total = self.r_total,
            .k_cols = self.k_cols,
            .kind = @intFromEnum(self.kind),
            .pad = 0,
        };
    }
};

fn packBlock32Nibbles(qs: *const [16]u8) [4]u32 {
    var c: [32]u8 = undefined;
    for (0..16) |j| {
        c[j] = qs[j] & 0xF;
        c[j + 16] = qs[j] >> 4;
    }
    var words: [4]u32 = undefined;
    for (0..4) |kw| {
        var w: u32 = 0;
        const base = kw * 8;
        for (0..4) |b| {
            const byte_val: u32 = @as(u32, c[base + b]) | (@as(u32, c[base + 4 + b]) << 4);
            w |= byte_val << @intCast(b * 8);
        }
        words[kw] = w;
    }
    return words;
}

/// Repacks `[r_total_src, k_cols_src]` raw GGML IQ4_NL matrix slice
/// `[row_start..+row_count, col_start..+col_count]` into lossless K-first `R_GROUP=64` layout.
pub fn repackIq4NlSlice(
    allocator: std.mem.Allocator,
    raw: []const u8,
    r_total_src: u32,
    k_cols_src: u32,
    row_start: u32,
    row_count: u32,
    col_start: u32,
    col_count: u32,
) !RepackedIq4Slice {
    if (k_cols_src == 0 or (k_cols_src % IQ4_NL_BLOCK_ELEMS) != 0) return error.InvalidIq4Alignment;
    if (col_count == 0 or (col_start % IQ4_NL_BLOCK_ELEMS) != 0 or (col_count % IQ4_NL_BLOCK_ELEMS) != 0) {
        return error.InvalidIq4Alignment;
    }
    if (row_count == 0 or row_start + row_count > r_total_src or col_start + col_count > k_cols_src) {
        return error.InvalidSliceBounds;
    }
    const src_blk_per_row: usize = k_cols_src / IQ4_NL_BLOCK_ELEMS;
    const src_row_bytes: usize = src_blk_per_row * IQ4_NL_BLOCK_BYTES;
    if (raw.len != @as(usize, r_total_src) * src_row_bytes) return error.LengthMismatch;

    const g_r: usize = (row_count + ROW_GROUP - 1) / ROW_GROUP;
    const n_blk: usize = col_count / IQ4_NL_BLOCK_ELEMS;
    const words_per_row: usize = col_count / 8;
    const n_scale_pairs: usize = (n_blk + 1) / 2;
    const col_blk_off: usize = col_start / IQ4_NL_BLOCK_ELEMS;

    const codes = try allocator.alloc(u32, g_r * words_per_row * ROW_GROUP);
    errdefer allocator.free(codes);
    @memset(codes, 0);

    const scales = try allocator.alloc(u32, g_r * n_scale_pairs * ROW_GROUP);
    errdefer allocator.free(scales);
    @memset(scales, 0);

    for (0..row_count) |lr| {
        const sr: usize = row_start + lr;
        const g: usize = lr / ROW_GROUP;
        const rl: usize = lr % ROW_GROUP;
        const row_bytes = raw[sr * src_row_bytes ..][0..src_row_bytes];

        for (0..n_blk) |kb| {
            const blk = row_bytes[(col_blk_off + kb) * IQ4_NL_BLOCK_BYTES ..][0..IQ4_NL_BLOCK_BYTES];
            const d_bits = std.mem.readInt(u16, blk[0..2], .little);
            const ws = packBlock32Nibbles(blk[2..18]);
            for (0..4) |kw| {
                const idx = (g * words_per_row + kb * 4 + kw) * ROW_GROUP + rl;
                codes[idx] = ws[kw];
            }
            const pair = kb >> 1;
            const sc_idx = (g * n_scale_pairs + pair) * ROW_GROUP + rl;
            if ((kb & 1) == 0) {
                scales[sc_idx] = (scales[sc_idx] & 0xFFFF0000) | @as(u32, d_bits);
            } else {
                scales[sc_idx] = (scales[sc_idx] & 0x0000FFFF) | (@as(u32, d_bits) << 16);
            }
        }
    }

    return .{
        .allocator = allocator,
        .kind = .iq4_nl,
        .r_total = row_count,
        .k_cols = col_count,
        .codes = codes,
        .scales = scales,
    };
}

/// Repacks `[r_total_src, k_cols_src]` raw GGML IQ4_XS matrix slice
/// `[row_start..+row_count, col_start..+col_count]` into lossless K-first `R_GROUP=64` layout.
pub fn repackIq4XsSlice(
    allocator: std.mem.Allocator,
    raw: []const u8,
    r_total_src: u32,
    k_cols_src: u32,
    row_start: u32,
    row_count: u32,
    col_start: u32,
    col_count: u32,
) !RepackedIq4Slice {
    if (k_cols_src == 0 or (k_cols_src % IQ4_XS_BLOCK_ELEMS) != 0) return error.InvalidIq4Alignment;
    if (col_count == 0 or (col_start % IQ4_XS_BLOCK_ELEMS) != 0 or (col_count % IQ4_XS_BLOCK_ELEMS) != 0) {
        return error.InvalidIq4Alignment;
    }
    if (row_count == 0 or row_start + row_count > r_total_src or col_start + col_count > k_cols_src) {
        return error.InvalidSliceBounds;
    }
    const src_sb_per_row: usize = k_cols_src / IQ4_XS_BLOCK_ELEMS;
    const src_row_bytes: usize = src_sb_per_row * IQ4_XS_BLOCK_BYTES;
    if (raw.len != @as(usize, r_total_src) * src_row_bytes) return error.LengthMismatch;

    const g_r: usize = (row_count + ROW_GROUP - 1) / ROW_GROUP;
    const n_sb: usize = col_count / IQ4_XS_BLOCK_ELEMS;
    const words_per_row: usize = col_count / 8;
    const col_sb_off: usize = col_start / IQ4_XS_BLOCK_ELEMS;

    const codes = try allocator.alloc(u32, g_r * words_per_row * ROW_GROUP);
    errdefer allocator.free(codes);
    @memset(codes, 0);

    const scales = try allocator.alloc(u32, g_r * n_sb * ROW_GROUP * 2);
    errdefer allocator.free(scales);
    @memset(scales, 0);

    for (0..row_count) |lr| {
        const sr: usize = row_start + lr;
        const g: usize = lr / ROW_GROUP;
        const rl: usize = lr % ROW_GROUP;
        const row_bytes = raw[sr * src_row_bytes ..][0..src_row_bytes];

        for (0..n_sb) |sb| {
            const blk = row_bytes[(col_sb_off + sb) * IQ4_XS_BLOCK_BYTES ..][0..IQ4_XS_BLOCK_BYTES];
            const d_bits = std.mem.readInt(u16, blk[0..2], .little);
            const scales_h = std.mem.readInt(u16, blk[2..4], .little);
            const scales_l = std.mem.readInt(u32, blk[4..8], .little);
            const qs_all = blk[8..136];

            const sc_base = ((g * n_sb + sb) * ROW_GROUP + rl) * 2;
            scales[sc_base + 0] = @as(u32, d_bits) | (@as(u32, scales_h) << 16);
            scales[sc_base + 1] = scales_l;

            for (0..8) |ib| {
                const kb = sb * 8 + ib;
                const ws = packBlock32Nibbles(qs_all[ib * 16 ..][0..16]);
                for (0..4) |kw| {
                    const idx = (g * words_per_row + kb * 4 + kw) * ROW_GROUP + rl;
                    codes[idx] = ws[kw];
                }
            }
        }
    }

    return .{
        .allocator = allocator,
        .kind = .iq4_xs,
        .r_total = row_count,
        .k_cols = col_count,
        .codes = codes,
        .scales = scales,
    };
}

pub fn repackIq4Nl(allocator: std.mem.Allocator, raw: []const u8, r_total: u32, k_cols: u32) !RepackedIq4Slice {
    return repackIq4NlSlice(allocator, raw, r_total, k_cols, 0, r_total, 0, k_cols);
}

pub fn repackIq4Xs(allocator: std.mem.Allocator, raw: []const u8, r_total: u32, k_cols: u32) !RepackedIq4Slice {
    return repackIq4XsSlice(allocator, raw, r_total, k_cols, 0, r_total, 0, k_cols);
}

/// Bridges a 2D GGML `iq4_nl` or `iq4_xs` tensor from `GgufFile` directly into `RepackedIq4Slice`.
/// GGML stores `[ne0=k_cols, ne1=r_total]`.
pub fn repackFromGgufTensor(
    allocator: std.mem.Allocator,
    file: *const gguf.GgufFile,
    info: *const gguf.TensorInfo,
) !RepackedIq4Slice {
    if (info.n_dims != 2) return error.InvalidTensorDims;
    const k_cols: u32 = std.math.cast(u32, info.dims[0]) orelse return error.TensorTooLarge;
    const r_total: u32 = std.math.cast(u32, info.dims[1]) orelse return error.TensorTooLarge;
    const raw = file.tensorData(info);
    return switch (info.ggml_type) {
        .iq4_nl => repackIq4Nl(allocator, raw, r_total, k_cols),
        .iq4_xs => repackIq4Xs(allocator, raw, r_total, k_cols),
        else => error.UnsupportedGgmlType,
    };
}

/// Reconstructs `[r_total, k_cols]` weights from `RepackedIq4Slice` in FP32 for exact verification.
pub fn dequantRepackedToF32(rep: *const RepackedIq4Slice, out_f32: []f32) !void {
    if (out_f32.len != @as(usize, rep.r_total) * rep.k_cols) return error.LengthMismatch;
    const words_per_row: usize = rep.k_cols / 8;
    const n_blk: usize = rep.k_cols / 32;
    const n_scale_pairs: usize = (n_blk + 1) / 2;
    const n_sb: usize = rep.k_cols / 256;

    for (0..rep.r_total) |r| {
        const g: usize = r / ROW_GROUP;
        const rl: usize = r % ROW_GROUP;
        const row_out = out_f32[r * rep.k_cols ..][0..rep.k_cols];

        for (0..n_blk) |kb| {
            const scale: f32 = switch (rep.kind) {
                .iq4_nl => blk: {
                    const pair = kb >> 1;
                    const packed_sc = rep.scales[(g * n_scale_pairs + pair) * ROW_GROUP + rl];
                    const d_bits: u16 = @intCast(if ((kb & 1) == 0) (packed_sc & 0xFFFF) else (packed_sc >> 16));
                    break :blk f16BitsToF32(d_bits);
                },
                .iq4_xs => blk: {
                    const sb = kb >> 3;
                    const ib = kb & 7;
                    const sc_base = ((g * n_sb + sb) * ROW_GROUP + rl) * 2;
                    const w0 = rep.scales[sc_base + 0];
                    const w1 = rep.scales[sc_base + 1];
                    const d = f16BitsToF32(@intCast(w0 & 0xFFFF));
                    const scales_h = w0 >> 16;
                    const lo4: u32 = (w1 >> @intCast(4 * ib)) & 0xF;
                    const hi2: u32 = (scales_h >> @intCast(2 * ib)) & 3;
                    const ls: i32 = @intCast(lo4 | (hi2 << 4));
                    break :blk d * @as(f32, @floatFromInt(ls - 32));
                },
            };

            for (0..4) |kw| {
                const w = rep.codes[(g * words_per_row + kb * 4 + kw) * ROW_GROUP + rl];
                const blk_base = kb * 32 + kw * 8;
                for (0..4) |b| {
                    const byte_val: u32 = (w >> @intCast(b * 8)) & 0xFF;
                    const q0 = KVALUES_IQ4NL[byte_val & 0xF];
                    const q1 = KVALUES_IQ4NL[byte_val >> 4];
                    row_out[blk_base + b] = scale * @as(f32, @floatFromInt(q0));
                    row_out[blk_base + 4 + b] = scale * @as(f32, @floatFromInt(q1));
                }
            }
        }
    }
}

/// CPU activation per-32 symmetric int8 quantization oracle matching `hix2_iq4_quant_a8`.
pub fn quantizeActPer32Cpu(
    x_f16: []const u16,
    m_tokens: u32,
    k_cols: u32,
    out_i8: []i8,
    out_sc: []f32,
) !void {
    if (k_cols == 0 or (k_cols % 32) != 0) return error.InvalidIq4Alignment;
    const n_blk: usize = k_cols / 32;
    if (x_f16.len != @as(usize, m_tokens) * k_cols) return error.LengthMismatch;
    if (out_i8.len != @as(usize, m_tokens) * k_cols) return error.LengthMismatch;
    if (out_sc.len != @as(usize, m_tokens) * n_blk) return error.LengthMismatch;

    for (0..m_tokens) |m| {
        const x_row = x_f16[m * k_cols ..][0..k_cols];
        const q_row = out_i8[m * k_cols ..][0..k_cols];
        const s_row = out_sc[m * n_blk ..][0..n_blk];
        for (0..n_blk) |kb| {
            var am: f32 = 0.0;
            var xf: [32]f32 = undefined;
            for (0..32) |j| {
                const v = f16BitsToF32(x_row[kb * 32 + j]);
                xf[j] = v;
                const av = @abs(v);
                if (av > am) am = av;
            }
            const inv: f32 = if (am > 0.0) 127.0 / am else 0.0;
            s_row[kb] = am * (1.0 / 127.0);
            for (0..32) |j| {
                const qi: i32 = @intFromFloat(roundEvenF64(@as(f64, xf[j] * inv)));
                q_row[kb * 32 + j] = @intCast(std.math.clamp(qi, -127, 127));
            }
        }
    }
}

/// FP64 reference oracle matching `hix2_iq4_gemv_a8` and `hix2_iq4_gemm_a8`.
pub fn refGemmA8F64(
    rep: *const RepackedIq4Slice,
    x_i8: []const i8,
    x_sc: []const f32,
    m_tokens: u32,
    out_f32: []f32,
) !void {
    const n_blk: usize = rep.k_cols / 32;
    if (x_i8.len != @as(usize, m_tokens) * rep.k_cols) return error.LengthMismatch;
    if (x_sc.len != @as(usize, m_tokens) * n_blk) return error.LengthMismatch;
    if (out_f32.len != @as(usize, m_tokens) * rep.r_total) return error.LengthMismatch;

    const words_per_row: usize = rep.k_cols / 8;
    const n_scale_pairs: usize = (n_blk + 1) / 2;
    const n_sb: usize = rep.k_cols / 256;

    for (0..m_tokens) |m| {
        const xr = x_i8[m * rep.k_cols ..][0..rep.k_cols];
        const xs = x_sc[m * n_blk ..][0..n_blk];
        for (0..rep.r_total) |r| {
            const g = r / ROW_GROUP;
            const rl = r % ROW_GROUP;
            var acc: f64 = 0.0;
            for (0..n_blk) |kb| {
                const w_sc: f64 = switch (rep.kind) {
                    .iq4_nl => blk: {
                        const pair = kb >> 1;
                        const packed_sc = rep.scales[(g * n_scale_pairs + pair) * ROW_GROUP + rl];
                        const d_bits: u16 = @intCast(if ((kb & 1) == 0) (packed_sc & 0xFFFF) else (packed_sc >> 16));
                        break :blk @floatCast(f16BitsToF32(d_bits));
                    },
                    .iq4_xs => blk: {
                        const sb = kb >> 3;
                        const ib = kb & 7;
                        const sc_base = ((g * n_sb + sb) * ROW_GROUP + rl) * 2;
                        const w0 = rep.scales[sc_base + 0];
                        const w1 = rep.scales[sc_base + 1];
                        const d: f64 = @floatCast(f16BitsToF32(@intCast(w0 & 0xFFFF)));
                        const scales_h = w0 >> 16;
                        const lo4: u32 = (w1 >> @intCast(4 * ib)) & 0xF;
                        const hi2: u32 = (scales_h >> @intCast(2 * ib)) & 3;
                        const ls: i32 = @intCast(lo4 | (hi2 << 4));
                        break :blk d * @as(f64, @floatFromInt(ls - 32));
                    },
                };
                var b_dot: i32 = 0;
                for (0..4) |kw| {
                    const w = rep.codes[(g * words_per_row + kb * 4 + kw) * ROW_GROUP + rl];
                    const blk_base = kb * 32 + kw * 8;
                    for (0..4) |b| {
                        const byte_val: u32 = (w >> @intCast(b * 8)) & 0xFF;
                        const q0: i32 = KVALUES_IQ4NL[byte_val & 0xF];
                        const q1: i32 = KVALUES_IQ4NL[byte_val >> 4];
                        b_dot += q0 * @as(i32, xr[blk_base + b]);
                        b_dot += q1 * @as(i32, xr[blk_base + 4 + b]);
                    }
                }
                acc += @as(f64, @floatFromInt(b_dot)) * (w_sc * @as(f64, xs[kb]));
            }
            out_f32[m * rep.r_total + r] = @floatCast(acc);
        }
    }
}

/// Exact FP64 `X_f16 @ dequant(W)^T` reference (no A8 activation quantization).
pub fn refGemmExactF64(
    allocator: std.mem.Allocator,
    kind: Iq4Kind,
    raw_weights: []const u8,
    r_total: u32,
    k_cols: u32,
    x_f16: []const u16,
    m_tokens: u32,
    out_f32: []f32,
) !void {
    if (x_f16.len != @as(usize, m_tokens) * k_cols) return error.LengthMismatch;
    if (out_f32.len != @as(usize, m_tokens) * r_total) return error.LengthMismatch;

    const w_row = try allocator.alloc(f32, k_cols);
    defer allocator.free(w_row);

    const row_bytes: usize = switch (kind) {
        .iq4_nl => (k_cols / IQ4_NL_BLOCK_ELEMS) * IQ4_NL_BLOCK_BYTES,
        .iq4_xs => (k_cols / IQ4_XS_BLOCK_ELEMS) * IQ4_XS_BLOCK_BYTES,
    };
    if (raw_weights.len != @as(usize, r_total) * row_bytes) return error.LengthMismatch;

    for (0..m_tokens) |m| {
        const xr = x_f16[m * k_cols ..][0..k_cols];
        for (0..r_total) |r| {
            const raw_r = raw_weights[r * row_bytes ..][0..row_bytes];
            switch (kind) {
                .iq4_nl => try dequantRowIq4Nl(raw_r, w_row),
                .iq4_xs => try dequantRowIq4Xs(raw_r, w_row),
            }
            var acc: f64 = 0.0;
            for (0..k_cols) |k| {
                acc += @as(f64, f16BitsToF32(xr[k])) * @as(f64, w_row[k]);
            }
            out_f32[m * r_total + r] = @floatCast(acc);
        }
    }
}

test "iq4_nl and iq4_xs canonical decode, K-first repack, GGUF bridge, and TP slice" {
    const alloc = std.testing.allocator;

    // 1. Hand-crafted IQ4_NL block (d=0.5, known nibbles including 0 and 15)
    var hand_nl: [18]u8 = undefined;
    std.mem.writeInt(u16, hand_nl[0..2], f32ToF16Bits(0.5), .little);
    for (0..16) |j| {
        hand_nl[2 + j] = @intCast((j & 0xF) | (((15 - j) & 0xF) << 4));
    }
    var out32: [32]f32 = undefined;
    try dequantRowIq4Nl(&hand_nl, &out32);
    for (0..16) |j| {
        try std.testing.expectEqual(@as(f32, 0.5) * @as(f32, @floatFromInt(KVALUES_IQ4NL[j])), out32[j]);
        try std.testing.expectEqual(@as(f32, 0.5) * @as(f32, @floatFromInt(KVALUES_IQ4NL[15 - j])), out32[j + 16]);
    }

    // 2. Hand-crafted IQ4_XS block verifying negative (ls < 32), zero (ls == 32), and positive (ls > 32) sub-scales
    var hand_xs: [136]u8 = undefined;
    std.mem.writeInt(u16, hand_xs[0..2], f32ToF16Bits(0.25), .little);
    const target_ls = [8]u8{ 0, 17, 32, 48, 63, 15, 31, 45 };
    var sh: u16 = 0;
    var sl: [4]u8 = @splat(0);
    for (target_ls, 0..) |ls, ib| {
        if ((ib & 1) == 0) sl[ib / 2] = ls & 0xF else sl[ib / 2] |= (ls & 0xF) << 4;
        sh |= @as(u16, (ls >> 4) & 3) << @intCast(2 * ib);
    }
    std.mem.writeInt(u16, hand_xs[2..4], sh, .little);
    @memcpy(hand_xs[4..8], &sl);
    for (0..128) |j| hand_xs[8 + j] = @intCast(((j * 3) & 0xF) | ((((j * 7 + 1) & 0xF)) << 4));

    var out256: [256]f32 = undefined;
    try dequantRowIq4Xs(&hand_xs, &out256);
    for (0..8) |ib| {
        const expected_dl: f32 = 0.25 * @as(f32, @floatFromInt(@as(i32, target_ls[ib]) - 32));
        for (0..16) |j| {
            const q = hand_xs[8 + ib * 16 + j];
            try std.testing.expectEqual(expected_dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[q & 0xF])), out256[ib * 32 + j]);
            try std.testing.expectEqual(expected_dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[q >> 4])), out256[ib * 32 + j + 16]);
        }
    }

    // 3. Round-trip repack + GGUF bridge + TP slice on non-aligned R=77 and odd K/32=3 (K=96) for NL
    var prng = std.Random.DefaultPrng.init(0x194_2026);
    const rng = prng.random();
    const nl_r: u32 = 77;
    const nl_k: u32 = 96; // 3 blocks per row (tests odd n_blk scale pair!)
    const nl_raw = try alloc.alloc(u8, nl_r * (nl_k / 32) * IQ4_NL_BLOCK_BYTES);
    defer alloc.free(nl_raw);
    const nl_src = try alloc.alloc(f32, nl_r * nl_k);
    defer alloc.free(nl_src);
    for (nl_src) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;
    for (0..nl_r) |r| {
        try quantizeRowIq4Nl(nl_src[r * nl_k ..][0..nl_k], nl_raw[r * 3 * 18 ..][0 .. 3 * 18]);
    }
    var nl_rep = try repackIq4Nl(alloc, nl_raw, nl_r, nl_k);
    defer nl_rep.deinit();

    const nl_ref = try alloc.alloc(f32, nl_r * nl_k);
    defer alloc.free(nl_ref);
    const nl_got = try alloc.alloc(f32, nl_r * nl_k);
    defer alloc.free(nl_got);
    for (0..nl_r) |r| try dequantRowIq4Nl(nl_raw[r * 3 * 18 ..][0 .. 3 * 18], nl_ref[r * nl_k ..][0..nl_k]);
    try dequantRepackedToF32(&nl_rep, nl_got);
    try std.testing.expectEqualSlices(f32, nl_ref, nl_got);

    // Column-sliced NL check (col 32..96)
    var nl_col_rep = try repackIq4NlSlice(alloc, nl_raw, nl_r, nl_k, 10, 67, 32, 64);
    defer nl_col_rep.deinit();
    const nl_col_got = try alloc.alloc(f32, 67 * 64);
    defer alloc.free(nl_col_got);
    try dequantRepackedToF32(&nl_col_rep, nl_col_got);
    for (0..67) |r| {
        try std.testing.expectEqualSlices(f32, nl_ref[(10 + r) * nl_k + 32 ..][0..64], nl_col_got[r * 64 ..][0..64]);
    }

    // 4. XS GGUF bridge + TP row slice (R=70, K=512)
    const xs_r: u32 = 70;
    const xs_k: u32 = 512;
    const xs_row_bytes: usize = (xs_k / 256) * IQ4_XS_BLOCK_BYTES;
    const xs_raw = try alloc.alloc(u8, xs_r * xs_row_bytes);
    defer alloc.free(xs_raw);
    const xs_src = try alloc.alloc(f32, xs_r * xs_k);
    defer alloc.free(xs_src);
    for (xs_src) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 2.0;
    for (0..xs_r) |r| {
        try quantizeRowIq4Xs(xs_src[r * xs_k ..][0..xs_k], xs_raw[r * xs_row_bytes ..][0..xs_row_bytes]);
    }
    const g_bytes = try gguf.buildSyntheticGgufForTest(alloc, 32, &.{}, &.{
        .{ .name = "blk.0.ffn_gate.weight", .dims = &.{ xs_k, xs_r }, .ggml_type = .iq4_xs, .data = xs_raw },
    });
    defer alloc.free(g_bytes);
    var gf = try gguf.GgufFile.parseSlice(alloc, g_bytes);
    defer gf.deinit();
    const xs_info = gf.findTensor("blk.0.ffn_gate.weight").?;
    var xs_rep = try repackFromGgufTensor(alloc, &gf, xs_info);
    defer xs_rep.deinit();

    const xs_ref = try alloc.alloc(f32, xs_r * xs_k);
    defer alloc.free(xs_ref);
    const xs_got = try alloc.alloc(f32, xs_r * xs_k);
    defer alloc.free(xs_got);
    for (0..xs_r) |r| try dequantRowIq4Xs(xs_raw[r * xs_row_bytes ..][0..xs_row_bytes], xs_ref[r * xs_k ..][0..xs_k]);
    try dequantRepackedToF32(&xs_rep, xs_got);
    try std.testing.expectEqualSlices(f32, xs_ref, xs_got);
}
