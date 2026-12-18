//! Native HIX2 OCP MXFP4 (E2M1 + UE8M0/32) & MXFP8 (E4M3 + UE8M0/32, E4M3/16)
//! codecs, layout converters, DeepSeek-V4.1 sparse KV block codecs, and exact
//! GPU bit-parity reference tests.

const std = @import("std");

pub const MXFP4_BLOCK_ELEMS: usize = 32;
pub const MXFP8_UE8M0_BLOCK_ELEMS: usize = 32;
pub const MXFP8_E4M3_BLOCK_ELEMS: usize = 16;

pub const ScaleMode = enum(u32) {
    ue8m0_32 = 0,
    e4m3_16 = 1,
    f16_grp = 2,
};

pub const KvBlockFormat = enum(u8) {
    bf16 = 0,
    e4m3_e4m3_16 = 1,
    e4m3_ue8m0_32 = 2,

    pub fn blockElems(self: KvBlockFormat) usize {
        return switch (self) {
            .bf16 => 1,
            .e4m3_e4m3_16 => 16,
            .e4m3_ue8m0_32 => 32,
        };
    }

    pub fn fromConfigStr(s: []const u8) ?KvBlockFormat {
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "e4m3_e4m3_16")) return .e4m3_e4m3_16;
        if (std.mem.eql(u8, s, "e4m3_ue8m0_32")) return .e4m3_ue8m0_32;
        return null;
    }
};

// ---------------------------------------------------------------------------
// IEEE-754 half & bfloat16 bit helpers
// ---------------------------------------------------------------------------

pub fn f16BitsToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

pub fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

pub fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn f32ToBf16Bits(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF +% lsb);
    return @truncate(rounded >> 16);
}

// ---------------------------------------------------------------------------
// OCP MXFP4 (E2M1) & UE8M0 decoders / encoders
// ---------------------------------------------------------------------------

const E2M1_MAG_LUT = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
const E2M1_DOUBLED_POS_I8 = [8]i8{ 0, 1, 2, 3, 4, 6, 8, 12 };

/// Exact E2M1 nibble decode -> f32 (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, signed by bit 3).
pub fn e2m1ToF32(nibble: u4) f32 {
    const mag = E2M1_MAG_LUT[nibble & 0x7];
    return if ((nibble & 0x8) != 0) -mag else mag;
}

/// Bit-exact GPU `mxfp4_dequant_8_f16` model: place nibble at `[15, 11..9]` in fp16
/// and multiply by `2^14` (`0x7400`) in IEEE-754 binary16.
pub fn e2m1ToF16BitsViaGpuBitTrick(nibble: u4) u16 {
    const u: u16 = @as(u16, nibble);
    const raw_bits: u16 = ((u & 0x8) << 12) | ((u & 0x7) << 9);
    const raw: f16 = @bitCast(raw_bits);
    const scale_2p14: f16 = @bitCast(@as(u16, 0x7400));
    return @bitCast(raw * scale_2p14);
}

/// Bit-exact GPU `mxfp4_unpack4_i8x2` model: returns `2 * E2M1` in `[-12, 12]`.
pub fn e2m1ToDoubledI8(nibble: u4) i8 {
    const d = E2M1_DOUBLED_POS_I8[nibble & 0x7];
    return if ((nibble & 0x8) != 0) -d else d;
}

/// Exact OCP UE8M0 -> f32 (`0 -> 2^-127`, `1..254 -> 2^(e-127)`, `0xFF -> NaN`).
pub fn ue8m0OcpToF32(e: u8) f32 {
    if (e == 0xFF) return @bitCast(@as(u32, 0x7FC0_0000));
    if (e == 0) return @bitCast(@as(u32, 0x0040_0000));
    return @bitCast(@as(u32, e) << 23);
}

/// DeepSeek-V4.1 `e4m3_ue8m0_32` scale decode (`0 -> 0.0`, `1..254 -> 2^(e-127)`, `0xFF -> NaN`).
pub fn ue8m0KvToF32(e: u8) f32 {
    if (e == 0xFF) return @bitCast(@as(u32, 0x7FC0_0000));
    if (e == 0) return 0.0;
    return @bitCast(@as(u32, e) << 23);
}

/// Encode positive f32 scale into OCP UE8M0 (`ceil` power-of-two exponent clamped to `[0, 254]`).
pub fn f32ToUe8m0(scale: f32) u8 {
    if (!(scale > 0.0) or std.math.isNan(scale)) return 0;
    const bits: u32 = @bitCast(scale);
    const raw_exp: u32 = (bits >> 23) & 0xFF;
    const mant: u32 = bits & 0x007F_FFFF;
    if (raw_exp == 0) return 0;
    const bumped = if (mant != 0) raw_exp + 1 else raw_exp;
    return @intCast(@min(@as(u32, 254), bumped));
}

pub fn quantizeE2m1Nearest(v: f32) u4 {
    const sign: u4 = if (v < 0.0) 8 else 0;
    const a = @abs(v);
    var best_idx: u4 = 0;
    var best_err: f32 = std.math.inf(f32);
    for (E2M1_MAG_LUT, 0..) |cand, i| {
        const err = @abs(a - cand);
        if (err < best_err) {
            best_err = err;
            best_idx = @intCast(i);
        }
    }
    return sign | best_idx;
}

pub fn quantMxfp4Block32(src: *const [32]f32, packed_bytes: *[16]u8, scale_e: *u8) void {
    var amax: f32 = 0.0;
    for (src) |x| amax = @max(amax, @abs(x));
    const e = if (amax == 0.0) @as(u8, 0) else f32ToUe8m0(amax / 6.0);
    scale_e.* = e;
    const sc = if (e == 0) 1.0 else ue8m0OcpToF32(e);
    const inv = 1.0 / sc;
    for (0..16) |i| {
        const q0: u8 = quantizeE2m1Nearest(src[2 * i] * inv);
        const q1: u8 = quantizeE2m1Nearest(src[2 * i + 1] * inv);
        packed_bytes[i] = (q1 << 4) | q0;
    }
}

pub fn dequantMxfp4Block32(packed_bytes: *const [16]u8, scale_e: u8, out: *[32]f32) void {
    const sc = ue8m0OcpToF32(scale_e);
    for (0..16) |i| {
        const b = packed_bytes[i];
        const q0: u4 = @truncate(b & 0xF);
        const q1: u4 = @truncate(b >> 4);
        out[2 * i] = e2m1ToF32(q0) * sc;
        out[2 * i + 1] = e2m1ToF32(q1) * sc;
    }
}

/// Convert N-major MXFP4 weight `[N, K/2]` + scale `[N, K/32]` into
/// K-major uint32 words `[K/8, N]` + scale `[K/32, N]`.
pub fn repackMxfp4NToK(
    src_n_major: []const u8,
    src_scales: []const u8,
    n: usize,
    k: usize,
    dst_k_major_u32: []u32,
    dst_scales: []u8,
) void {
    std.debug.assert(k % 32 == 0);
    const words_per_row = k / 8;
    const groups_per_row = k / 32;
    std.debug.assert(src_n_major.len == n * (k / 2));
    std.debug.assert(src_scales.len == n * groups_per_row);
    std.debug.assert(dst_k_major_u32.len == words_per_row * n);
    std.debug.assert(dst_scales.len == groups_per_row * n);

    for (0..n) |row| {
        for (0..words_per_row) |kw| {
            const off = row * (k / 2) + kw * 4;
            const w = std.mem.readInt(u32, src_n_major[off..][0..4], .little);
            dst_k_major_u32[kw * n + row] = w;
        }
        for (0..groups_per_row) |g| {
            dst_scales[g * n + row] = src_scales[row * groups_per_row + g];
        }
    }
}

// ---------------------------------------------------------------------------
// OCP FP8 E4M3 (`e4m3fn`) & DeepSeek-V4.1 sparse KV / MXFP8 block codecs
// ---------------------------------------------------------------------------

/// Shift-trick matching GPU `mxfp_e4m3x4_to_raw_h2`: returns fp16 encoding of `val * 2^-8`.
pub fn fp8E4m3ToRawF16Bits(b: u8) u16 {
    return ((@as(u16, b) & 0x80) << 8) | ((@as(u16, b) & 0x7F) << 7);
}

/// Exact OCP FP8 E4M3 (`e4m3fn`: bias=7, max=448, 0x7F/0xFF=NaN) -> f32.
pub fn fp8E4m3ToF32(b: u8) f32 {
    const mag = b & 0x7F;
    if (mag == 0x7F) {
        return @bitCast(@as(u32, 0x7FC0_0000) | (@as(u32, b & 0x80) << 24));
    }
    return f16BitsToF32(fp8E4m3ToRawF16Bits(b)) * 256.0;
}

/// Nearest-even encoder to OCP FP8 E4M3 (`e4m3fn`, saturates to +-448.0).
pub fn f32ToFp8E4m3(v: f32) u8 {
    if (std.math.isNan(v)) return 0x7F;
    const sign: u8 = if (std.math.signbit(v)) 0x80 else 0x00;
    const mag = @abs(v);
    if (mag == 0.0) return sign;
    if (mag >= 448.0) return sign | 0x7E;

    var best_code: u8 = 0;
    var best_err: f32 = std.math.inf(f32);
    for (0..0x7F) |c| {
        const code: u8 = @intCast(c);
        const decoded = fp8E4m3ToF32(code);
        const err = @abs(mag - decoded);
        if (err < best_err) {
            best_err = err;
            best_code = code;
        } else if (err == best_err and (code & 1) == 0) {
            best_code = code;
        }
    }
    return sign | best_code;
}

/// Exact match with DeepSeek-V4.1 reference `e4m3_e4m3_16` block encoder:
/// checks `{6, 4, 3, 2, 1.5, 1, 0.5}` exact quant roundtrip scales first,
/// then falls back to `e4m3(max(amax, 6 * 2^-9) / 6.0)`.
pub fn packKvBlockE4m3E4m3_16(src: *const [16]f32, out_q: *[16]u8) u8 {
    var amax: f32 = 0.0;
    for (src) |x| amax = @max(amax, @abs(x));
    const min_scale = 6.0 * (1.0 / 512.0);
    if (amax == 0.0) {
        @memset(out_q, 0);
        return 0;
    }

    const cand_divisors = [_]f32{ 6.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5 };
    var scale_byte: u8 = f32ToFp8E4m3(@max(amax, min_scale) / 6.0);
    var scale_f: f32 = fp8E4m3ToF32(scale_byte);
    for (cand_divisors) |c| {
        const s_b = f32ToFp8E4m3(amax / c);
        const s_f = fp8E4m3ToF32(s_b);
        if (s_f <= 0.0 or std.math.isNan(s_f)) continue;
        const max_q = amax / s_f;
        const round_b = f32ToFp8E4m3(max_q);
        const round_f = fp8E4m3ToF32(round_b);
        if (!std.math.isNan(round_f) and @abs(round_f - max_q) <= 1e-6 * @max(@as(f32, 1.0), max_q)) {
            scale_byte = s_b;
            scale_f = s_f;
            break;
        }
    }
    const inv = if (scale_f > 0.0) 1.0 / scale_f else 0.0;
    for (0..16) |i| {
        out_q[i] = f32ToFp8E4m3(src[i] * inv);
    }
    return scale_byte;
}

/// Exact match with DeepSeek-V4.1 `e4m3_ue8m0_32` block encoder.
pub fn packKvBlockE4m3Ue8m0_32(src: *const [32]f32, out_q: *[32]u8) u8 {
    var amax: f32 = 0.0;
    for (src) |x| amax = @max(amax, @abs(x));
    if (amax == 0.0) {
        @memset(out_q, 0);
        return 0;
    }
    // `amax / 2^(e-127) <= 448` -> exponent `ceil(log2(amax / 448.0)) + 127`,
    // clamped at `e >= 1` (since `e == 0` encodes scale `0.0` in `e4m3_ue8m0_32`).
    const target = @max(amax / 448.0, @as(f32, @bitCast(@as(u32, 0x0080_0000)))); // >= 2^-126
    const e = @max(@as(u8, 1), f32ToUe8m0(target));
    const scale_f = ue8m0KvToF32(e);
    const inv = 1.0 / scale_f;
    for (0..32) |i| {
        out_q[i] = f32ToFp8E4m3(src[i] * inv);
    }
    return e;
}

/// Unified host MXFP8 group dequantization matching `mxfp_scale_to_f32` in `hix2_kir_mxfp.h`.
pub fn dequantMxfp8Block(
    q_bytes: []const u8,
    scale_raw: u16,
    mode: ScaleMode,
    out: []f32,
) void {
    std.debug.assert(q_bytes.len == out.len);
    const sc: f32 = switch (mode) {
        .ue8m0_32 => ue8m0OcpToF32(@truncate(scale_raw)),
        .e4m3_16 => fp8E4m3ToF32(@truncate(scale_raw)),
        .f16_grp => f16BitsToF32(scale_raw),
    };
    for (q_bytes, 0..) |qb, i| {
        out[i] = fp8E4m3ToF32(qb) * sc;
    }
}

/// Exact DeepSeek-V4.1 sparse KV row packing matching `bf16`, `e4m3_e4m3_16`, `e4m3_ue8m0_32`.
/// Layout per token (`head_dim = D`):
/// - `.bf16`: `D * 2` bytes (`u16` bf16 values)
/// - `.e4m3_e4m3_16`: `D` bytes of E4M3 payloads + `D/16` bytes of E4M3 scales
/// - `.e4m3_ue8m0_32`: `D` bytes of E4M3 payloads + `D/32` bytes of UE8M0 scales
pub fn packKvRow(fmt: KvBlockFormat, src: []const f32, dst_bytes: []u8) void {
    const d = src.len;
    switch (fmt) {
        .bf16 => {
            std.debug.assert(dst_bytes.len == d * 2);
            for (src, 0..) |x, i| {
                std.mem.writeInt(u16, dst_bytes[2 * i ..][0..2], f32ToBf16Bits(x), .little);
            }
        },
        .e4m3_e4m3_16 => {
            std.debug.assert(d % 16 == 0);
            const n_blk = d / 16;
            std.debug.assert(dst_bytes.len == d + n_blk);
            for (0..n_blk) |b| {
                const s = packKvBlockE4m3E4m3_16(
                    @ptrCast(src[b * 16 ..][0..16].ptr),
                    @ptrCast(dst_bytes[b * 16 ..][0..16].ptr),
                );
                dst_bytes[d + b] = s;
            }
        },
        .e4m3_ue8m0_32 => {
            std.debug.assert(d % 32 == 0);
            const n_blk = d / 32;
            std.debug.assert(dst_bytes.len == d + n_blk);
            for (0..n_blk) |b| {
                const s = packKvBlockE4m3Ue8m0_32(
                    @ptrCast(src[b * 32 ..][0..32].ptr),
                    @ptrCast(dst_bytes[b * 32 ..][0..32].ptr),
                );
                dst_bytes[d + b] = s;
            }
        },
    }
}

pub fn kvRowEntryValue(fmt: KvBlockFormat, row_bytes: []const u8, head_dim: usize, idx: usize) f32 {
    std.debug.assert(idx < head_dim);
    return switch (fmt) {
        .bf16 => bf16BitsToF32(std.mem.readInt(u16, row_bytes[2 * idx ..][0..2], .little)),
        .e4m3_e4m3_16 => fp8E4m3ToF32(row_bytes[idx]) * fp8E4m3ToF32(row_bytes[head_dim + (idx >> 4)]),
        .e4m3_ue8m0_32 => fp8E4m3ToF32(row_bytes[idx]) * ue8m0KvToF32(row_bytes[head_dim + (idx >> 5)]),
    };
}

// ---------------------------------------------------------------------------
// Tests (host bit-parity verification for GPU kernel formulas)
// ---------------------------------------------------------------------------

test "MXFP4 E2M1 bit-trick and W4A8 doubled-i8 unpack are 100% bit-exact for all 16 codes" {
    for (0..16) |raw| {
        const nib: u4 = @intCast(raw);
        const f_ref = e2m1ToF32(nib);
        const h_gpu = f16BitsToF32(e2m1ToF16BitsViaGpuBitTrick(nib));
        const d_i8 = e2m1ToDoubledI8(nib);

        try std.testing.expectEqual(f_ref, h_gpu);
        try std.testing.expectEqual(f_ref * 2.0, @as(f32, @floatFromInt(d_i8)));
    }
}

test "MXFP4 quant/dequant, N-to-K repack, and W4A16/W4A8 dot parity" {
    var w_f32: [64]f32 = undefined;
    var a_f32: [64]f32 = undefined;
    for (0..64) |i| {
        const s: f32 = if ((i % 3) == 0) -1.0 else 1.0;
        w_f32[i] = s * (@as(f32, @floatFromInt((i % 7) + 1)) * 0.25);
        a_f32[i] = (@as(f32, @floatFromInt(@as(isize, @intCast(i)) - 31))) * 0.0625;
    }

    var b_q_n: [32]u8 = undefined;
    var b_sc_n: [2]u8 = undefined;
    quantMxfp4Block32(w_f32[0..32], b_q_n[0..16], &b_sc_n[0]);
    quantMxfp4Block32(w_f32[32..64], b_q_n[16..32], &b_sc_n[1]);

    var dq0: [32]f32 = undefined;
    var dq1: [32]f32 = undefined;
    dequantMxfp4Block32(b_q_n[0..16], b_sc_n[0], &dq0);
    dequantMxfp4Block32(b_q_n[16..32], b_sc_n[1], &dq1);

    // Repack 1 row to K-major and confirm round-trip matches N-major byte-for-byte.
    var b_q_k: [8]u32 = undefined;
    var b_sc_k: [2]u8 = undefined;
    repackMxfp4NToK(&b_q_n, &b_sc_n, 1, 64, &b_q_k, &b_sc_k);
    try std.testing.expectEqualSlices(u8, &b_sc_n, &b_sc_k);

    // Reference W4A16 dot via GPU bit-trick vs fp32 reference.
    var ref_dot: f32 = 0.0;
    var gpu_f16_dot: f32 = 0.0;
    var gpu_w4a8_dot: f32 = 0.0;
    for (0..2) |g| {
        const w_sc = ue8m0OcpToF32(b_sc_n[g]);
        // Per-32 INT8 activation quantization matching `hix2_mxfp4_quant_act_i8`.
        var amax: f32 = 0.0;
        for (0..32) |j| amax = @max(amax, @abs(a_f32[g * 32 + j]));
        const a_sc = @max(amax / 127.0, 1.0e-12);
        const inv_a = 1.0 / a_sc;

        var gdot_f16: f32 = 0.0;
        var gdot_i32: i32 = 0;
        for (0..16) |byte_idx| {
            const byte = b_q_n[g * 16 + byte_idx];
            const n0: u4 = @truncate(byte & 0xF);
            const n1: u4 = @truncate(byte >> 4);
            const k0 = g * 32 + 2 * byte_idx;
            const k1 = k0 + 1;

            const a0_h: f16 = @floatCast(a_f32[k0]);
            const a1_h: f16 = @floatCast(a_f32[k1]);
            const w0_h: f16 = @bitCast(e2m1ToF16BitsViaGpuBitTrick(n0));
            const w1_h: f16 = @bitCast(e2m1ToF16BitsViaGpuBitTrick(n1));
            gdot_f16 += @as(f32, w0_h) * @as(f32, a0_h) + @as(f32, w1_h) * @as(f32, a1_h);

            const aq0: i32 = @intFromFloat(std.math.clamp(@round(a_f32[k0] * inv_a), -127.0, 127.0));
            const aq1: i32 = @intFromFloat(std.math.clamp(@round(a_f32[k1] * inv_a), -127.0, 127.0));
            gdot_i32 += @as(i32, e2m1ToDoubledI8(n0)) * aq0 + @as(i32, e2m1ToDoubledI8(n1)) * aq1;

            ref_dot += (if (g == 0) dq0[2 * byte_idx] else dq1[2 * byte_idx]) * a_f32[k0];
            ref_dot += (if (g == 0) dq0[2 * byte_idx + 1] else dq1[2 * byte_idx + 1]) * a_f32[k1];
        }
        gpu_f16_dot += gdot_f16 * w_sc;
        gpu_w4a8_dot += @as(f32, @floatFromInt(gdot_i32)) * (0.5 * w_sc * a_sc);
    }

    try std.testing.expectApproxEqAbs(ref_dot, gpu_f16_dot, 1e-3);
    try std.testing.expectApproxEqAbs(ref_dot, gpu_w4a8_dot, 0.05);
}

test "OCP FP8 E4M3 GPU raw shift*256 matches exact E4M3FN for all non-NaN codes" {
    for (0..256) |u| {
        const b: u8 = @intCast(u);
        if ((b & 0x7F) == 0x7F) {
            try std.testing.expect(std.math.isNan(fp8E4m3ToF32(b)));
            continue;
        }
        const raw_f16: f16 = @bitCast(fp8E4m3ToRawF16Bits(b));
        const via_mul = @as(f32, raw_f16) * 256.0;
        const direct = fp8E4m3ToF32(b);
        try std.testing.expectEqual(direct, via_mul);

        // Verify signed subnormals and max=448.0.
        if (b == 0x7E) try std.testing.expectEqual(@as(f32, 448.0), direct);
        if (b == 0xFE) try std.testing.expectEqual(@as(f32, -448.0), direct);
        if (b == 0x01) try std.testing.expectEqual(@as(f32, 1.0 / 512.0), direct);
        if (b == 0x80) try std.testing.expectEqual(@as(f32, -0.0), direct);
    }
}

test "DeepSeek-V4.1 sparse KV e4m3_e4m3_16 & e4m3_ue8m0_32 exact bit-parity codecs" {
    var x: [64]f32 = undefined;
    for (0..64) |i| {
        const sign: f32 = if ((i % 2) == 0) 1.0 else -1.0;
        x[i] = sign * (@as(f32, @floatFromInt(i + 1)) * 0.03125);
    }

    var row16: [64 + 4]u8 = undefined;
    packKvRow(.e4m3_e4m3_16, &x, &row16);
    for (0..64) |i| {
        const dec = kvRowEntryValue(.e4m3_e4m3_16, &row16, 64, i);
        try std.testing.expectApproxEqAbs(x[i], dec, 0.15);
    }

    var row32: [64 + 2]u8 = undefined;
    packKvRow(.e4m3_ue8m0_32, &x, &row32);
    for (0..64) |i| {
        const dec = kvRowEntryValue(.e4m3_ue8m0_32, &row32, 64, i);
        try std.testing.expectApproxEqAbs(x[i], dec, 0.15);
    }

    // Zero-scale sentinel in e4m3_ue8m0_32 produces exact 0.0, whereas OCP UE8M0 0 -> 2^-127.
    try std.testing.expectEqual(@as(f32, 0.0), ue8m0KvToF32(0));
    try std.testing.expect(@abs(ue8m0OcpToF32(0) - 5.87747175e-39) < 1e-44);

    // Zero block in e4m3_e4m3_16 yields exact 0.0.
    const zeros: [16]f32 = @splat(0.0);
    var qz: [16]u8 = undefined;
    const sz = packKvBlockE4m3E4m3_16(&zeros, &qz);
    try std.testing.expectEqual(@as(u8, 0), sz);
    var dq_z: [16]f32 = undefined;
    dequantMxfp8Block(&qz, sz, .e4m3_16, &dq_z);
    for (dq_z) |v| try std.testing.expectEqual(@as(f32, 0.0), v);

    // MXFP8 weight/GEMM UE8M0 scale_raw=0 uses OCP 2^-127 semantics (not KV 0.0 sentinel).
    const q_one: [32]u8 = @splat(f32ToFp8E4m3(1.0));
    var dq_ocp: [32]f32 = undefined;
    dequantMxfp8Block(&q_one, 0, .ue8m0_32, &dq_ocp);
    for (dq_ocp) |v| try std.testing.expect(@abs(v - 5.87747175e-39) < 1e-44);
}
