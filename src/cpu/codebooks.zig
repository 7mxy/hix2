const std = @import("std");

/// Normative HI2 v4.1 Lloyd-Max unit Gaussian FP16 levels (ascending order),
/// exact bit-for-bit match to `hi2/format_v4.py`.
pub const GAUSS_LM_2 = [4]u16{ 0xbe0b, 0xb73f, 0x373f, 0x3e0b };
pub const GAUSS_LM_3 = [8]u16{ 0xc04e, 0xbd60, 0xba0c, 0xb3d8, 0x33d8, 0x3a0c, 0x3d60, 0x404e };
pub const GAUSS_LM_4 = [16]u16{
    0xc177, 0xc023, 0xbe78, 0xbd06, 0xbb89, 0xb940, 0xb635, 0xb01b,
    0x301b, 0x3635, 0x3940, 0x3b89, 0x3d06, 0x3e78, 0x4023, 0x4177,
};

/// Normative symmetric uniform FP16 levels (ascending order),
/// exact bit-for-bit match to `hi2/format_v4.py`.
pub const UNIFORM_SYM_2 = [4]u16{ 0xbdf9, 0xb7f7, 0x37f7, 0x3df9 };
pub const UNIFORM_SYM_3 = [8]u16{ 0xc01a, 0xbddc, 0xbb08, 0xb4b0, 0x34b0, 0x3b08, 0x3ddc, 0x401a };
pub const UNIFORM_SYM_4 = [16]u16{
    0xc107, 0xc05c, 0xbf60, 0xbe09, 0xbcb1, 0xbab4, 0xb806, 0xb15d,
    0x315d, 0x3806, 0x3ab4, 0x3cb1, 0x3e09, 0x3f60, 0x405c, 0x4107,
};

/// Legacy unversioned HI2 v5.0 signed `int8` defaults (preserved when `.hi2v5_cb*_i8` tensors are absent).
pub const GAUSS_LM_I8_2 = [4]i8{ -127, -48, 48, 127 };
pub const GAUSS_LM_I8_3 = [8]i8{ -127, -79, -46, -15, 15, 46, 79, 127 };
pub const GAUSS_LM_I8_4 = [16]i8{
    -127, -99, -77, -60, -45, -32, -19, -6,
    6,    19,  32,  45,  60,  77,  99,  127,
};

/// Normative `hi2/format_v5.py` signed `int8` Lloyd-Max N(0,1) codebooks (ascending logical code order),
/// used when explicit codebook tensors are written or selected by row-table port.
pub const FORMAT_V5_GAUSS_LM_I8_2 = [4]i8{ -127, -38, 38, 127 };
pub const FORMAT_V5_GAUSS_LM_I8_3 = [8]i8{ -127, -79, -45, -14, 14, 45, 79, 127 };
pub const FORMAT_V5_GAUSS_LM_I8_4 = [16]i8{
    -127, -96, -75, -58, -44, -31, -18, -6,
    6,    18,  31,  44,  58,  75,  96,  127,
};

test "HI2 v5.0 GAUSS_LM_I8 legacy and format_v5.py vectors" {
    try std.testing.expectEqualSlices(i8, &[_]i8{ -127, -48, 48, 127 }, &GAUSS_LM_I8_2);
    try std.testing.expectEqualSlices(
        i8,
        &[_]i8{ -127, -79, -46, -15, 15, 46, 79, 127 },
        &GAUSS_LM_I8_3,
    );
    try std.testing.expectEqualSlices(
        i8,
        &[_]i8{
            -127, -99, -77, -60, -45, -32, -19, -6,
            6,    19,  32,  45,  60,  77,  99,  127,
        },
        &GAUSS_LM_I8_4,
    );
    try std.testing.expectEqualSlices(i8, &[_]i8{ -127, -38, 38, 127 }, &FORMAT_V5_GAUSS_LM_I8_2);
    try std.testing.expectEqualSlices(
        i8,
        &[_]i8{ -127, -79, -45, -14, 14, 45, 79, 127 },
        &FORMAT_V5_GAUSS_LM_I8_3,
    );
    try std.testing.expectEqualSlices(
        i8,
        &[_]i8{
            -127, -96, -75, -58, -44, -31, -18, -6,
            6,    18,  31,  44,  58,  75,  96,  127,
        },
        &FORMAT_V5_GAUSS_LM_I8_4,
    );
}

/// Canonical GGML IQ4_NL / IQ4_XS 4-bit non-linear int8 codebook (`kvalues_iq4nl`).
pub const KVALUES_IQ4NL = [16]i8{
    -127, -104, -83, -65, -49, -35, -22, -10,
    1,    13,   25,  38,  53,  69,  89,  113,
};

// ---------------------------------------------------------------------------
// HI2 v6.0 / v6.1 tile codebook specs and 16x16 reference decoder
// ---------------------------------------------------------------------------

pub const TILE_H_V6: u32 = 16;
pub const TILE_W_V6: u32 = 16;
pub const TILE_ELEMS_V6: u32 = TILE_H_V6 * TILE_W_V6;

pub const U24_K0: [4]u32 = .{ 0x9C08B7, 0x21C301, 0xBE79B1, 0x93FDED };
pub const U24_K1: [4]u32 = .{ 0xA3BAE7, 0x541CA5, 0x64AA37, 0xB0A0D3 };

pub const DEFAULT_CB3_A: [8]i8 = .{ -38, -20, -10, -3, 3, 10, 20, 38 };
pub const DEFAULT_CB3_B: [8]i8 = .{ -21, -11, -5, -1, 1, 5, 11, 21 };
pub const DEFAULT_CB4_A: [16]i8 = .{ -54, -40, -30, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 30, 40, 54 };
pub const DEFAULT_CB4_B: [16]i8 = .{ -26, -18, -14, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 14, 18, 26 };

pub const PLAIN6_CODE_ID: u8 = 22;
pub const PLAIN8_CODE_ID: u8 = 23;
pub const PLAIN7_CODE_ID: u8 = 32;

pub const FAM_U24_TRI: u8 = 0;
pub const FAM_U24_IH4S: u8 = 1;
pub const FAM_U24_Q2Z: u8 = 2;
pub const FAM_U24_P3SUM: u8 = 3;
pub const FAM_U24_P4SUM: u8 = 4;
pub const FAM_PLAIN6: u8 = 5;
pub const FAM_PLAIN8: u8 = 6;
pub const FAM_PLAIN7: u8 = 7;

pub const V6CodeSpec = struct {
    code_id: u8,
    name: []const u8,
    n_words: u16,
    ks_c: u8,
    f_bits: u8,
    fam: u8,
    delta: u8,
    bpw_x100: u16,
    cb_pct: u16,
};

pub const CODES_V6: [39]V6CodeSpec = .{
    .{ .code_id = 0, .name = "u24_tri_k1p5", .n_words = 12, .ks_c = 6, .f_bits = 0, .fam = 0, .delta = 0, .bpw_x100 = 150, .cb_pct = 100 },
    .{ .code_id = 1, .name = "u24_tri_k2", .n_words = 16, .ks_c = 8, .f_bits = 0, .fam = 0, .delta = 0, .bpw_x100 = 200, .cb_pct = 100 },
    .{ .code_id = 2, .name = "u24_tri_k2p5", .n_words = 20, .ks_c = 10, .f_bits = 0, .fam = 0, .delta = 0, .bpw_x100 = 250, .cb_pct = 100 },
    .{ .code_id = 3, .name = "u24_tri_f1_k2p5", .n_words = 20, .ks_c = 6, .f_bits = 1, .fam = 0, .delta = 4, .bpw_x100 = 250, .cb_pct = 100 },
    .{ .code_id = 4, .name = "u24_tri_f1_k2p5_d6", .n_words = 20, .ks_c = 6, .f_bits = 1, .fam = 0, .delta = 6, .bpw_x100 = 250, .cb_pct = 100 },
    .{ .code_id = 5, .name = "u24_tri_f1_k2p75_d4", .n_words = 22, .ks_c = 7, .f_bits = 1, .fam = 0, .delta = 4, .bpw_x100 = 275, .cb_pct = 100 },
    .{ .code_id = 6, .name = "u24_tri_f1_k3_d3", .n_words = 24, .ks_c = 8, .f_bits = 1, .fam = 0, .delta = 3, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 7, .name = "u24_tri_f1_k3", .n_words = 24, .ks_c = 8, .f_bits = 1, .fam = 0, .delta = 6, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 8, .name = "u24_tri_k3", .n_words = 24, .ks_c = 12, .f_bits = 0, .fam = 0, .delta = 0, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 9, .name = "u24_tri_f2_k4_d2", .n_words = 32, .ks_c = 8, .f_bits = 2, .fam = 0, .delta = 2, .bpw_x100 = 400, .cb_pct = 100 },
    .{ .code_id = 10, .name = "u24_tri_f2_k4p25_d2", .n_words = 34, .ks_c = 9, .f_bits = 2, .fam = 0, .delta = 2, .bpw_x100 = 425, .cb_pct = 100 },
    .{ .code_id = 11, .name = "u24_ih4s_k3p5_d3", .n_words = 28, .ks_c = 6, .f_bits = 2, .fam = 1, .delta = 3, .bpw_x100 = 350, .cb_pct = 100 },
    .{ .code_id = 12, .name = "u24_ih4s_k3p5", .n_words = 28, .ks_c = 6, .f_bits = 2, .fam = 1, .delta = 4, .bpw_x100 = 350, .cb_pct = 100 },
    .{ .code_id = 13, .name = "u24_q2z_k4", .n_words = 32, .ks_c = 8, .f_bits = 2, .fam = 2, .delta = 4, .bpw_x100 = 400, .cb_pct = 100 },
    .{ .code_id = 14, .name = "u24_p3sum_k2", .n_words = 16, .ks_c = 8, .f_bits = 0, .fam = 3, .delta = 0, .bpw_x100 = 200, .cb_pct = 100 },
    .{ .code_id = 15, .name = "u24_p3sum_k2p75", .n_words = 22, .ks_c = 7, .f_bits = 1, .fam = 3, .delta = 16, .bpw_x100 = 275, .cb_pct = 100 },
    .{ .code_id = 16, .name = "u24_p3sum_k3", .n_words = 24, .ks_c = 8, .f_bits = 1, .fam = 3, .delta = 20, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 17, .name = "u24_p3sum_k3p25", .n_words = 26, .ks_c = 9, .f_bits = 1, .fam = 3, .delta = 16, .bpw_x100 = 325, .cb_pct = 100 },
    .{ .code_id = 18, .name = "u24_p3sum_k3p75", .n_words = 30, .ks_c = 7, .f_bits = 2, .fam = 3, .delta = 10, .bpw_x100 = 375, .cb_pct = 100 },
    .{ .code_id = 19, .name = "u24_p4sum_k3", .n_words = 24, .ks_c = 8, .f_bits = 1, .fam = 4, .delta = 20, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 20, .name = "u24_p4sum_k3p25", .n_words = 26, .ks_c = 9, .f_bits = 1, .fam = 4, .delta = 16, .bpw_x100 = 325, .cb_pct = 100 },
    .{ .code_id = 21, .name = "u24_p4sum_k4p25", .n_words = 34, .ks_c = 9, .f_bits = 2, .fam = 4, .delta = 10, .bpw_x100 = 425, .cb_pct = 100 },
    .{ .code_id = 22, .name = "plain6", .n_words = 48, .ks_c = 0, .f_bits = 0, .fam = 5, .delta = 0, .bpw_x100 = 600, .cb_pct = 100 },
    .{ .code_id = 23, .name = "plain8", .n_words = 64, .ks_c = 0, .f_bits = 0, .fam = 6, .delta = 0, .bpw_x100 = 800, .cb_pct = 100 },
    .{ .code_id = 24, .name = "u24_p3sum_f3", .n_words = 40, .ks_c = 8, .f_bits = 3, .fam = 3, .delta = 6, .bpw_x100 = 500, .cb_pct = 100 },
    .{ .code_id = 25, .name = "u24_p4sum_f3", .n_words = 40, .ks_c = 8, .f_bits = 3, .fam = 4, .delta = 8, .bpw_x100 = 500, .cb_pct = 100 },
    .{ .code_id = 26, .name = "u24_p3sum_f3_k5p25", .n_words = 42, .ks_c = 9, .f_bits = 3, .fam = 3, .delta = 6, .bpw_x100 = 525, .cb_pct = 125 },
    .{ .code_id = 27, .name = "u24_p4sum_f3_k5p25", .n_words = 42, .ks_c = 9, .f_bits = 3, .fam = 4, .delta = 8, .bpw_x100 = 525, .cb_pct = 100 },
    .{ .code_id = 28, .name = "u24_p3sum_f4", .n_words = 48, .ks_c = 8, .f_bits = 4, .fam = 3, .delta = 3, .bpw_x100 = 600, .cb_pct = 100 },
    .{ .code_id = 29, .name = "u24_p4sum_f4", .n_words = 48, .ks_c = 8, .f_bits = 4, .fam = 4, .delta = 4, .bpw_x100 = 600, .cb_pct = 100 },
    .{ .code_id = 30, .name = "u24_p3sum_f5", .n_words = 56, .ks_c = 8, .f_bits = 5, .fam = 3, .delta = 2, .bpw_x100 = 700, .cb_pct = 150 },
    .{ .code_id = 31, .name = "u24_p4sum_f5", .n_words = 56, .ks_c = 8, .f_bits = 5, .fam = 4, .delta = 2, .bpw_x100 = 700, .cb_pct = 100 },
    .{ .code_id = 32, .name = "plain7", .n_words = 56, .ks_c = 0, .f_bits = 0, .fam = 7, .delta = 0, .bpw_x100 = 700, .cb_pct = 100 },
    .{ .code_id = 33, .name = "u24_tri_k2p25", .n_words = 18, .ks_c = 9, .f_bits = 0, .fam = 0, .delta = 0, .bpw_x100 = 225, .cb_pct = 100 },
    .{ .code_id = 34, .name = "u24_tri_f2_k4p5_d2", .n_words = 36, .ks_c = 10, .f_bits = 2, .fam = 0, .delta = 2, .bpw_x100 = 450, .cb_pct = 100 },
    .{ .code_id = 35, .name = "u24_tri_f2_k4p75_d2", .n_words = 38, .ks_c = 11, .f_bits = 2, .fam = 0, .delta = 2, .bpw_x100 = 475, .cb_pct = 100 },
    .{ .code_id = 36, .name = "u24_p4sum_f3_k5p5", .n_words = 44, .ks_c = 10, .f_bits = 3, .fam = 4, .delta = 8, .bpw_x100 = 550, .cb_pct = 100 },
    .{ .code_id = 37, .name = "u24_p4sum_f3_k5p75", .n_words = 46, .ks_c = 11, .f_bits = 3, .fam = 4, .delta = 8, .bpw_x100 = 575, .cb_pct = 100 },
    .{ .code_id = 38, .name = "u24_p3sum_k3p5", .n_words = 28, .ks_c = 10, .f_bits = 1, .fam = 3, .delta = 12, .bpw_x100 = 350, .cb_pct = 100 },
};

/// Banker's round (half-to-even) of `v * cb_pct / 100`, matching Python `round(v * (cb_pct / 100.0))`.
pub fn scaleCb3Table(default_vals: [8]i8, cb_pct: u16) [8]i8 {
    if (cb_pct == 100) return default_vals;
    var out: [8]i8 = undefined;
    for (default_vals, 0..) |v, i| {
        const neg = v < 0;
        const abs_v: u32 = @intCast(if (neg) -@as(i32, v) else @as(i32, v));
        const prod: u32 = abs_v * @as(u32, cb_pct);
        var q: u32 = prod / 100;
        const rem: u32 = prod % 100;
        if (rem > 50 or (rem == 50 and (q & 1) == 1)) {
            q += 1;
        }
        const signed: i32 = if (neg) -@as(i32, @intCast(q)) else @as(i32, @intCast(q));
        out[i] = @intCast(std.math.clamp(signed, -127, 127));
    }
    return out;
}

inline fn unpackWordToI8(word: u32, dst: *[4]i8) void {
    dst[0] = @bitCast(@as(u8, @truncate(word)));
    dst[1] = @bitCast(@as(u8, @truncate(word >> 8)));
    dst[2] = @bitCast(@as(u8, @truncate(word >> 16)));
    dst[3] = @bitCast(@as(u8, @truncate(word >> 24)));
}

inline fn streamBit(words: []const u32, total_bits: u32, pos: i64) u32 {
    const idx: usize = @intCast(@mod(pos, @as(i64, total_bits)));
    return (words[idx >> 5] >> @intCast(31 - (idx & 31))) & 1;
}

inline fn fineWordScalar(wf: []const u32, fb: u8, t: usize) u32 {
    if (fb == 0) return 0;
    const bit_pos: usize = t * @as(usize, fb);
    const wi: usize = bit_pos >> 3;
    const sb: u5 = @intCast(bit_pos & 7);
    const lo_b: u8 = @min(fb, 8 - @as(u8, sb));
    const lo_mask_byte: u32 = if (lo_b >= 8) 0xFF else ((@as(u32, 1) << @intCast(lo_b)) - 1);
    const lo_m: u32 = lo_mask_byte * 0x01010101;
    var val: u32 = (wf[wi] >> sb) & lo_m;
    if (lo_b < fb) {
        const hi_b: u8 = fb - lo_b;
        const hi_mask_byte: u32 = (@as(u32, 1) << @intCast(hi_b)) - 1;
        const hi_m: u32 = (hi_mask_byte << @intCast(lo_b)) * 0x01010101;
        val |= (wf[wi + 1] << @intCast(lo_b)) & hi_m;
    }
    return val;
}

/// Bit-for-bit reference decoder for a single 16x16 HI2 v6.0 tile (256 row-major i8 weights).
pub fn decodeTileV6Core(
    cid: u8,
    words: []const u32,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,
    strict: bool,
    out_i8: *[TILE_ELEMS_V6]i8,
) !void {
    if (cid >= CODES_V6.len) return error.UnknownHi2V6CodeId;
    const spec = CODES_V6[cid];
    if (words.len != spec.n_words) return error.InvalidHi2V6TileWords;

    switch (spec.fam) {
        FAM_PLAIN6 => {
            for (0..16) |g| {
                const w0 = words[3 * g];
                const w1 = words[3 * g + 1];
                const w2 = words[3 * g + 2];
                const us = [4]u32{
                    w0 & 0x3F3F3F3F,
                    ((w0 >> 6) & 0x03030303) | ((w1 & 0x0F0F0F0F) << 2),
                    ((w1 >> 4) & 0x0F0F0F0F) | ((w2 & 0x03030303) << 4),
                    (w2 >> 2) & 0x3F3F3F3F,
                };
                for (us, 0..) |u, p| {
                    const q_w: u32 = ((u | 0x80808080) -% 0x20202020) ^ 0x80808080;
                    var lanes: [4]i8 = undefined;
                    unpackWordToI8(q_w, &lanes);
                    if (strict) {
                        for (lanes) |v| {
                            if (v < -31) return error.InvalidPlain6Sentinel;
                        }
                    }
                    out_i8[(g * 4 + p) * 4 ..][0..4].* = lanes;
                }
            }
            return;
        },
        FAM_PLAIN7 => {
            for (0..8) |g| {
                const ws = words[7 * g ..][0..7];
                const us = [8]u32{
                    ws[0] & 0x7F7F7F7F,
                    ((ws[0] >> 7) & 0x01010101) | ((ws[1] << 1) & 0x7E7E7E7E),
                    ((ws[1] >> 6) & 0x03030303) | ((ws[2] << 2) & 0x7C7C7C7C),
                    ((ws[2] >> 5) & 0x07070707) | ((ws[3] << 3) & 0x78787878),
                    ((ws[3] >> 4) & 0x0F0F0F0F) | ((ws[4] << 4) & 0x70707070),
                    ((ws[4] >> 3) & 0x1F1F1F1F) | ((ws[5] << 5) & 0x60606060),
                    ((ws[5] >> 2) & 0x3F3F3F3F) | ((ws[6] << 6) & 0x40404040),
                    (ws[6] >> 1) & 0x7F7F7F7F,
                };
                for (us, 0..) |u, p| {
                    const q_w: u32 = ((u | 0x80808080) -% 0x40404040) ^ 0x80808080;
                    var lanes: [4]i8 = undefined;
                    unpackWordToI8(q_w, &lanes);
                    if (strict) {
                        for (lanes) |v| {
                            if (v < -63) return error.InvalidPlain7Sentinel;
                        }
                    }
                    out_i8[(g * 8 + p) * 4 ..][0..4].* = lanes;
                }
            }
            return;
        },
        FAM_PLAIN8 => {
            for (0..64) |t| {
                var lanes: [4]i8 = undefined;
                unpackWordToI8(words[t], &lanes);
                for (&lanes) |*v| {
                    if (v.* == -128) {
                        if (strict) return error.InvalidPlain8Sentinel;
                        v.* = -127;
                    }
                }
                out_i8[t * 4 ..][0..4].* = lanes;
            }
            return;
        },
        else => {},
    }

    const ks_c: u32 = spec.ks_c;
    const fb: u8 = spec.f_bits;
    const delta: u32 = spec.delta;
    const wc: usize = (@as(usize, 64) * ks_c + 31) / 32;
    const bc: u32 = 64 * ks_c;
    const w_coarse = words[0..wc];
    const w_fine = words[wc..];

    const c_a = cb3_a orelse scaleCb3Table(DEFAULT_CB3_A, spec.cb_pct);
    const c_b = cb3_b orelse scaleCb3Table(DEFAULT_CB3_B, spec.cb_pct);
    const sym: u32 = if (fb > 0) ((@as(u32, 1) << @intCast(fb)) - 1) else 0;
    const bias_asym: i32 = if (fb >= 3) (@as(i32, 1) << @intCast(fb - 1)) else 0;

    for (0..64) |t| {
        const end_pos: i64 = @intCast((t + 1) * ks_c);
        var x: u32 = 0;
        for (0..24) |off| {
            const bit = streamBit(w_coarse, bc, end_pos - 24 + @as(i64, @intCast(off)));
            x = (x << 1) | bit;
        }
        const p = t & 3;
        const a: u32 = x *% U24_K0[p];
        const fw: u32 = fineWordScalar(w_fine, fb, t);

        var lanes: [4]i8 = undefined;
        switch (spec.fam) {
            FAM_U24_TRI => {
                const hi = (a >> 4) & 0x0F0F0F0F;
                const lo = a & 0x0F0F0F0F;
                const hi_t = hi +% (fw *% (2 * delta)) +% 0x80808080;
                const lo_t = lo +% ((delta * sym) *% 0x01010101);
                unpackWordToI8((hi_t -% lo_t) ^ 0x80808080, &lanes);
            },
            FAM_U24_IH4S => {
                const b: u32 = x *% U24_K1[p];
                const pos = (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F);
                const neg = (b & 0x0F0F0F0F) +% ((b >> 4) & 0x0F0F0F0F);
                const hi_t = pos +% (fw *% (2 * delta)) +% 0x80808080;
                const lo_t = neg +% ((delta * sym) *% 0x01010101);
                unpackWordToI8((hi_t -% lo_t) ^ 0x80808080, &lanes);
            },
            FAM_U24_Q2Z => {
                const c = (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F);
                const r_w = c +% (fw << 2);
                unpackWordToI8(((r_w | 0x80808080) -% 0x15151515) ^ 0x80808080, &lanes);
            },
            FAM_U24_P3SUM, FAM_U24_P4SUM => {
                for (0..4) |lane| {
                    const sh: u5 = @intCast(8 * lane);
                    const bk: usize = @intCast((a >> sh) & 0xFF);
                    var val: i32 = if (spec.fam == FAM_U24_P3SUM)
                        @as(i32, c_a[(bk >> 5) & 7]) + @as(i32, c_b[(bk >> 1) & 7])
                    else
                        @as(i32, DEFAULT_CB4_A[(bk >> 4) & 15]) + @as(i32, DEFAULT_CB4_B[bk & 15]);

                    const fw_lane: i32 = @intCast((fw >> sh) & 0xFF);
                    if (fb >= 3) {
                        val += @as(i32, @intCast(delta)) * (fw_lane - bias_asym);
                    } else if (fb > 0) {
                        val += @as(i32, @intCast(delta)) * (2 * fw_lane - @as(i32, @intCast(sym)));
                    }
                    lanes[lane] = @intCast(std.math.clamp(val, -127, 127));
                }
            },
            else => return error.UnknownHi2V6CodeFamily,
        }
        out_i8[t * 4 ..][0..4].* = lanes;
    }
}

pub const Hi2V5KFirstGemvArgs = extern struct {
    x_i8: [*]const i8,
    x_scale: f32,
    cb2_i8: u32,
    cb3_pos_i8: u32,
    cb3_neg_i8: u32,
    cb4_i8: [4]u32,
    codes: [*]const u32,
    block_off: [*]const u32,
    block_nbits: [*]const u8,
    row_scale: [*]const f32,
    out_f32: [*]f32,
    r_total: u32,
    k_cols: u32,
};

pub const Hi2V6GemvArgs = extern struct {
    x_i8: [*]const i8,
    x_scale: f32,
    codes: [*]const u32,
    tile_off: ?[*]const u32,
    tile_cid: ?[*]const u8,
    row_scale: [*]const f32,
    blk_scale: ?[*]const u16,
    out_f32: [*]f32,
    cb3_a_words: [2]u32,
    cb3_b_words: [2]u32,
    r_total: u32,
    k_cols: u32,
    uniform_cid: i32,
    n_words: u32,
    blk_k: u32,
    flags: u32,
};
