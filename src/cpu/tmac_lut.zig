//! Foundation module for 10D #5 T-MAC Bit-Serial LUT-GEMM (`2/3/4-bit`).
//! Runtime dispatch wiring into `cpu_tail.zig` and RDNA model runners is intentionally deferred
//! to the follow-up ABBA qualification PR so this pre-build stays 100% file-disjoint.
//!
//! Layout (`TmacMatrix`):
//!   - `planes`: `[rows, bits, cols / 8]` u8 bytes.
//!     Each `u8` packs two 4-bit bit-plane groups (`q = 0, 1`):
//!       low  nibble (`& 0xF`): bit `p` of `[k0, k1, k2, k3]`
//!       high nibble (`>> 4`):  bit `p` of `[k4, k5, k6, k7]`
//!     In little-endian `uint32_t`, every word covers 32 consecutive K columns (`8` quads),
//!     matching `kernels/hip/quant/hix2_kir_tmac.h` bit-for-bit with zero repacking.
//!   - `scales_f16`: `[rows, cols / group_size]` f16
//!   - `zeros_f16`:  optional `[rows, cols / group_size]` f16 (null => symmetric `2^(bits-1)`).
//!
//! Mathematical identity (multiplication-free bit-serial inner loop):
//!   sum_{k in blk} s * (u_k - z) * x_k
//!     = s * ( sum_{p=0}^{bits-1} 2^p * sum_q LUT_q[nib4(p, q)] - z * sum_x_blk )
//!   where LUT_q[m] = sum_{i=0..3} ((m >> i) & 1) * x[4q + i], for m in [0..15].

const std = @import("std");

pub const TmacBits = enum(u8) {
    b2 = 2,
    b3 = 3,
    b4 = 4,

    pub fn fromU8(v: u8) !TmacBits {
        return switch (v) {
            2 => .b2,
            3 => .b3,
            4 => .b4,
            else => error.UnsupportedTmacBits,
        };
    }

    pub fn defaultZeroPoint(self: TmacBits) f32 {
        return switch (self) {
            .b2 => 2.0,
            .b3 => 4.0,
            .b4 => 8.0,
        };
    }
};

pub const TmacArchKind = enum {
    cpu,
    rdna1,
    rdna2,
    rdna3,
};

pub const TmacExecPath = enum {
    none,
    cpu_tmac_f32,
    cpu_tmac_i16,
    gpu_rdna1_reg_lut,
    gpu_wave32_reg_lut,
};

/// Zero-env dispatch policy helper staged for post-ABBA wiring (CPU cold-expert tail, LFM3/d1, and RDNA1 `gfx1011` sub-4-bit decode).
pub fn autoSelectTmacPath(arch: TmacArchKind, bits: u8, m_tokens: u32, is_cold_tail: bool) TmacExecPath {
    if (bits < 2 or bits > 4) return .none;
    return switch (arch) {
        .cpu => if (m_tokens <= 4 or is_cold_tail) .cpu_tmac_i16 else .cpu_tmac_f32,
        .rdna1 => if (m_tokens <= 8) .gpu_rdna1_reg_lut else .none,
        .rdna2, .rdna3 => if (bits <= 3 and m_tokens == 1 and is_cold_tail) .gpu_wave32_reg_lut else .none,
    };
}

pub const TmacMatrix = struct {
    allocator: std.mem.Allocator,
    rows: u32,
    cols: u32,
    group_size: u32,
    bits: TmacBits,
    planes: []u8,
    scales_f16: []u16,
    zeros_f16: ?[]u16,

    pub fn deinit(self: *TmacMatrix) void {
        self.allocator.free(self.planes);
        self.allocator.free(self.scales_f16);
        if (self.zeros_f16) |zf| self.allocator.free(zf);
        self.planes = &.{};
        self.scales_f16 = &.{};
        self.zeros_f16 = null;
    }

    pub inline fn rowStrideBytes(self: *const TmacMatrix) usize {
        return @as(usize, @backingInt(self.bits)) * (@as(usize, self.cols) / 8);
    }

    pub inline fn planeStrideBytes(self: *const TmacMatrix) usize {
        return @as(usize, self.cols) / 8;
    }

    pub fn packFromU8Codes(
        allocator: std.mem.Allocator,
        rows: u32,
        cols: u32,
        group_size: u32,
        bits: TmacBits,
        codes: []const u8,
        scales_f16: []const u16,
        zeros_f16: ?[]const u16,
    ) !TmacMatrix {
        if (rows == 0 or cols == 0 or (cols % 32) != 0) return error.InvalidShape;
        if (group_size < 32 or (group_size % 32) != 0 or (cols % group_size) != 0) return error.InvalidGroupSize;
        const n_groups = (@as(usize, rows) * cols) / group_size;
        if (codes.len != @as(usize, rows) * cols or scales_f16.len != n_groups) return error.InvalidLength;
        if (zeros_f16) |zf| {
            if (zf.len != n_groups) return error.InvalidLength;
        }

        const b_u8: usize = @backingInt(bits);
        const plane_bytes = @as(usize, cols) / 8;
        const planes = try allocator.alloc(u8, @as(usize, rows) * b_u8 * plane_bytes);
        errdefer allocator.free(planes);
        @memset(planes, 0);

        const max_code: u8 = (@as(u8, 1) << @intCast(b_u8)) - 1;
        const n_bytes_per_plane = @as(usize, cols) / 8;
        for (0..rows) |r| {
            const row_codes = codes[r * cols ..][0..cols];
            const row_planes = planes[r * b_u8 * plane_bytes ..][0 .. b_u8 * plane_bytes];
            for (0..b_u8) |p| {
                const dst_p = row_planes[p * plane_bytes ..][0..plane_bytes];
                const bit_sh: u3 = @intCast(p);
                for (0..n_bytes_per_plane) |bi| {
                    const k0 = bi * 8;
                    var packed_byte: u8 = 0;
                    for (0..8) |sub| {
                        const c = row_codes[k0 + sub] & max_code;
                        const bit_val: u8 = (c >> bit_sh) & 1;
                        packed_byte |= (bit_val << @intCast(sub));
                    }
                    dst_p[bi] = packed_byte;
                }
            }
        }

        const sc_copy = try allocator.dupe(u16, scales_f16);
        errdefer allocator.free(sc_copy);
        const zp_copy: ?[]u16 = if (zeros_f16) |zf| try allocator.dupe(u16, zf) else null;

        return .{
            .allocator = allocator,
            .rows = rows,
            .cols = cols,
            .group_size = group_size,
            .bits = bits,
            .planes = planes,
            .scales_f16 = sc_copy,
            .zeros_f16 = zp_copy,
        };
    }

    /// Reconstructs one quantized integer weight code `[0 .. 2^bits - 1]` from bit-planes.
    pub inline fn readCode(self: *const TmacMatrix, row: usize, col: usize) u8 {
        const b_u8: usize = @backingInt(self.bits);
        const p_stride = self.planeStrideBytes();
        const r_off = row * b_u8 * p_stride;
        const byte_idx = col >> 3;
        const bit_sh: u3 = @intCast(col & 7);
        var code: u8 = 0;
        for (0..b_u8) |p| {
            const bval = (self.planes[r_off + p * p_stride + byte_idx] >> bit_sh) & 1;
            code |= (bval << @intCast(p));
        }
        return code;
    }
};

pub inline fn f16BitsToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

pub inline fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

pub const ActLutF32 = struct {
    allocator: std.mem.Allocator,
    m_tokens: u32,
    k_cols: u32,
    group_size: u32,
    lut: []f32, // [m_tokens, k_cols / 4, 16]
    grp_sums: []f32, // [m_tokens, k_cols / group_size]

    pub fn init(allocator: std.mem.Allocator, m_tokens: u32, k_cols: u32, group_size: u32) !ActLutF32 {
        if ((k_cols % 32) != 0 or group_size < 32 or (k_cols % group_size) != 0) return error.InvalidShape;
        const n_quads = @as(usize, k_cols) / 4;
        const n_grps = @as(usize, k_cols) / group_size;
        const lut = try allocator.alloc(f32, @as(usize, m_tokens) * n_quads * 16);
        errdefer allocator.free(lut);
        const grp_sums = try allocator.alloc(f32, @as(usize, m_tokens) * n_grps);
        return .{
            .allocator = allocator,
            .m_tokens = m_tokens,
            .k_cols = k_cols,
            .group_size = group_size,
            .lut = lut,
            .grp_sums = grp_sums,
        };
    }

    pub fn deinit(self: *ActLutF32) void {
        self.allocator.free(self.lut);
        self.allocator.free(self.grp_sums);
    }

    pub fn populateFromF32(self: *ActLutF32, x_f32: []const f32) !void {
        if (x_f32.len != @as(usize, self.m_tokens) * self.k_cols) return error.InvalidLength;
        const n_quads = @as(usize, self.k_cols) / 4;
        const n_grps = @as(usize, self.k_cols) / self.group_size;
        const quads_per_grp = @as(usize, self.group_size) / 4;
        for (0..self.m_tokens) |mi| {
            const x_row = x_f32[mi * self.k_cols ..][0..self.k_cols];
            const dst_lut = self.lut[mi * n_quads * 16 ..][0 .. n_quads * 16];
            const dst_sum = self.grp_sums[mi * n_grps ..][0..n_grps];
            for (0..n_grps) |gi| {
                var g_acc: f32 = 0.0;
                for (0..quads_per_grp) |qq| {
                    const q = gi * quads_per_grp + qq;
                    const x0 = x_row[q * 4 + 0];
                    const x1 = x_row[q * 4 + 1];
                    const x2 = x_row[q * 4 + 2];
                    const x3 = x_row[q * 4 + 3];
                    const t = dst_lut[q * 16 ..][0..16];
                    t[0] = 0.0;
                    t[1] = x0;
                    t[2] = x1;
                    t[3] = x0 + x1;
                    t[4] = x2;
                    t[5] = x2 + x0;
                    t[6] = x2 + x1;
                    t[7] = x2 + x0 + x1;
                    for (0..8) |lo| t[8 + lo] = t[lo] + x3;
                    g_acc += t[15];
                }
                dst_sum[gi] = g_acc;
            }
        }
    }

    pub fn populateFromF16(self: *ActLutF32, x_f16: []const u16, scratch_f32: []f32) !void {
        if (x_f16.len != @as(usize, self.m_tokens) * self.k_cols or scratch_f32.len < x_f16.len) return error.InvalidLength;
        for (x_f16, 0..) |v, i| scratch_f32[i] = f16BitsToF32(v);
        try self.populateFromF32(scratch_f32[0..x_f16.len]);
    }
};

pub const ActLutI16 = struct {
    allocator: std.mem.Allocator,
    m_tokens: u32,
    k_cols: u32,
    group_size: u32,
    lut: []i16, // [m_tokens, k_cols / 4, 16], scaled per group so |x_q| <= 127
    grp_scales: []f32, // [m_tokens, k_cols / group_size]
    grp_sums_i32: []i32, // [m_tokens, k_cols / group_size]

    pub fn init(allocator: std.mem.Allocator, m_tokens: u32, k_cols: u32, group_size: u32) !ActLutI16 {
        if ((k_cols % 32) != 0 or group_size < 32 or (k_cols % group_size) != 0) return error.InvalidShape;
        const n_quads = @as(usize, k_cols) / 4;
        const n_grps = @as(usize, k_cols) / group_size;
        const lut = try allocator.alloc(i16, @as(usize, m_tokens) * n_quads * 16);
        errdefer allocator.free(lut);
        const grp_scales = try allocator.alloc(f32, @as(usize, m_tokens) * n_grps);
        errdefer allocator.free(grp_scales);
        const grp_sums_i32 = try allocator.alloc(i32, @as(usize, m_tokens) * n_grps);
        return .{
            .allocator = allocator,
            .m_tokens = m_tokens,
            .k_cols = k_cols,
            .group_size = group_size,
            .lut = lut,
            .grp_scales = grp_scales,
            .grp_sums_i32 = grp_sums_i32,
        };
    }

    pub fn deinit(self: *ActLutI16) void {
        self.allocator.free(self.lut);
        self.allocator.free(self.grp_scales);
        self.allocator.free(self.grp_sums_i32);
    }

    pub fn populateFromF32(self: *ActLutI16, x_f32: []const f32) !void {
        if (x_f32.len != @as(usize, self.m_tokens) * self.k_cols) return error.InvalidLength;
        const n_quads = @as(usize, self.k_cols) / 4;
        const n_grps = @as(usize, self.k_cols) / self.group_size;
        const quads_per_grp = @as(usize, self.group_size) / 4;
        for (0..self.m_tokens) |mi| {
            const x_row = x_f32[mi * self.k_cols ..][0..self.k_cols];
            const dst_lut = self.lut[mi * n_quads * 16 ..][0 .. n_quads * 16];
            const dst_sc = self.grp_scales[mi * n_grps ..][0..n_grps];
            const dst_sum = self.grp_sums_i32[mi * n_grps ..][0..n_grps];
            for (0..n_grps) |gi| {
                const gx = x_row[gi * self.group_size ..][0..self.group_size];
                var amax: f32 = 0.0;
                for (gx) |xv| amax = @max(amax, @abs(xv));
                const sc: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
                const inv_sc: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                dst_sc[gi] = sc;

                var g_sum: i32 = 0;
                for (0..quads_per_grp) |qq| {
                    const q = gi * quads_per_grp + qq;
                    const x0: i16 = @intFromFloat(std.math.clamp(@round(gx[qq * 4 + 0] * inv_sc), -127.0, 127.0));
                    const x1: i16 = @intFromFloat(std.math.clamp(@round(gx[qq * 4 + 1] * inv_sc), -127.0, 127.0));
                    const x2: i16 = @intFromFloat(std.math.clamp(@round(gx[qq * 4 + 2] * inv_sc), -127.0, 127.0));
                    const x3: i16 = @intFromFloat(std.math.clamp(@round(gx[qq * 4 + 3] * inv_sc), -127.0, 127.0));
                    const t = dst_lut[q * 16 ..][0..16];
                    t[0] = 0;
                    t[1] = x0;
                    t[2] = x1;
                    t[3] = x0 + x1;
                    t[4] = x2;
                    t[5] = x2 + x0;
                    t[6] = x2 + x1;
                    t[7] = x2 + x0 + x1;
                    for (0..8) |lo| t[8 + lo] = t[lo] + x3;
                    g_sum += t[15];
                }
                dst_sum[gi] = g_sum;
            }
        }
    }
};

/// Lossless F32 T-MAC bit-serial LUT-GEMM (`out[M, N]`), zero multiplications in the inner bit-plane loop.
pub fn tmacGemmF32(w: *const TmacMatrix, act: *const ActLutF32, out_f32: []f32) !void {
    if (act.k_cols != w.cols or act.group_size != w.group_size) return error.ShapeMismatch;
    if (out_f32.len != @as(usize, act.m_tokens) * w.rows) return error.InvalidLength;

    const b_u8: usize = @backingInt(w.bits);
    const p_stride = w.planeStrideBytes();
    const r_stride = w.rowStrideBytes();
    const n_grps = @as(usize, w.cols) / w.group_size;
    const bytes_per_grp = @as(usize, w.group_size) / 8;
    const quads_per_grp = @as(usize, w.group_size) / 4;
    const n_quads = @as(usize, w.cols) / 4;
    const def_zp = w.bits.defaultZeroPoint();
    const pow2 = [4]f32{ 1.0, 2.0, 4.0, 8.0 };

    for (0..act.m_tokens) |mi| {
        const lut_m = act.lut[mi * n_quads * 16 ..][0 .. n_quads * 16];
        const sum_m = act.grp_sums[mi * n_grps ..][0..n_grps];
        const out_m = out_f32[mi * w.rows ..][0..w.rows];

        for (0..w.rows) |n| {
            const row_planes = w.planes[n * r_stride ..][0..r_stride];
            const row_scales = w.scales_f16[n * n_grps ..][0..n_grps];
            const row_zeros: ?[]const u16 = if (w.zeros_f16) |zf| zf[n * n_grps ..][0..n_grps] else null;
            var acc: f32 = 0.0;

            for (0..n_grps) |gi| {
                const lut_g = lut_m[gi * quads_per_grp * 16 ..][0 .. quads_per_grp * 16];
                const b_off = gi * bytes_per_grp;
                var grp_acc: f32 = 0.0;
                for (0..b_u8) |p| {
                    const wp = row_planes[p * p_stride + b_off ..][0..bytes_per_grp];
                    var p_acc: f32 = 0.0;
                    for (0..bytes_per_grp) |bi| {
                        const byte_v = wp[bi];
                        const q0 = bi * 2;
                        const q1 = q0 + 1;
                        p_acc += lut_g[q0 * 16 + (byte_v & 0xF)] + lut_g[q1 * 16 + (byte_v >> 4)];
                    }
                    grp_acc += p_acc * pow2[p];
                }
                const sc = f16BitsToF32(row_scales[gi]);
                const zp = if (row_zeros) |rz| f16BitsToF32(rz[gi]) else def_zp;
                acc += sc * (grp_acc - zp * sum_m[gi]);
            }
            out_m[n] = acc;
        }
    }
}

/// Fast integer `i16` T-MAC bit-serial LUT-GEMM (`out[M, N]`), zero floating-point ops inside bit-plane loops.
/// Processes 4 packed bytes (8 quads) per unrolled step with pure integer shift-accumulate per bit-plane.
pub fn tmacGemmI16(w: *const TmacMatrix, act: *const ActLutI16, out_f32: []f32) !void {
    if (act.k_cols != w.cols or act.group_size != w.group_size) return error.ShapeMismatch;
    if (out_f32.len != @as(usize, act.m_tokens) * w.rows) return error.InvalidLength;

    const b_u8: usize = @backingInt(w.bits);
    const p_stride = w.planeStrideBytes();
    const r_stride = w.rowStrideBytes();
    const n_grps = @as(usize, w.cols) / w.group_size;
    const bytes_per_grp = @as(usize, w.group_size) / 8;
    const quads_per_grp = @as(usize, w.group_size) / 4;
    const n_quads = @as(usize, w.cols) / 4;
    const def_zp = w.bits.defaultZeroPoint();

    for (0..act.m_tokens) |mi| {
        const lut_m = act.lut[mi * n_quads * 16 ..][0 .. n_quads * 16];
        const sc_m = act.grp_scales[mi * n_grps ..][0..n_grps];
        const sum_m = act.grp_sums_i32[mi * n_grps ..][0..n_grps];
        const out_m = out_f32[mi * w.rows ..][0..w.rows];

        for (0..w.rows) |n| {
            const row_planes = w.planes[n * r_stride ..][0..r_stride];
            const row_scales = w.scales_f16[n * n_grps ..][0..n_grps];
            const row_zeros: ?[]const u16 = if (w.zeros_f16) |zf| zf[n * n_grps ..][0..n_grps] else null;
            var acc: f32 = 0.0;

            for (0..n_grps) |gi| {
                const lut_g = lut_m[gi * quads_per_grp * 16 ..][0 .. quads_per_grp * 16];
                const b_off = gi * bytes_per_grp;
                var grp_i32: i32 = 0;

                for (0..b_u8) |p| {
                    const wp = row_planes[p * p_stride + b_off ..][0..bytes_per_grp];
                    var p_i32: i32 = 0;
                    var bi: usize = 0;
                    while (bi + 4 <= bytes_per_grp) : (bi += 4) {
                        const b0 = wp[bi + 0];
                        const b1 = wp[bi + 1];
                        const b2 = wp[bi + 2];
                        const b3 = wp[bi + 3];
                        const q_base = bi * 2;
                        p_i32 += @as(i32, lut_g[(q_base + 0) * 16 + (b0 & 0xF)]) +
                            @as(i32, lut_g[(q_base + 1) * 16 + (b0 >> 4)]) +
                            @as(i32, lut_g[(q_base + 2) * 16 + (b1 & 0xF)]) +
                            @as(i32, lut_g[(q_base + 3) * 16 + (b1 >> 4)]) +
                            @as(i32, lut_g[(q_base + 4) * 16 + (b2 & 0xF)]) +
                            @as(i32, lut_g[(q_base + 5) * 16 + (b2 >> 4)]) +
                            @as(i32, lut_g[(q_base + 6) * 16 + (b3 & 0xF)]) +
                            @as(i32, lut_g[(q_base + 7) * 16 + (b3 >> 4)]);
                    }
                    while (bi < bytes_per_grp) : (bi += 1) {
                        const bv = wp[bi];
                        p_i32 += @as(i32, lut_g[(bi * 2) * 16 + (bv & 0xF)]) +
                            @as(i32, lut_g[(bi * 2 + 1) * 16 + (bv >> 4)]);
                    }
                    grp_i32 += p_i32 << @intCast(p);
                }

                const w_sc = f16BitsToF32(row_scales[gi]);
                const zp = if (row_zeros) |rz| f16BitsToF32(rz[gi]) else def_zp;
                const grp_f: f32 = @as(f32, @floatFromInt(grp_i32)) - zp * @as(f32, @floatFromInt(sum_m[gi]));
                acc += (w_sc * sc_m[gi]) * grp_f;
            }
            out_m[n] = acc;
        }
    }
}

/// Exact FP64 dequantize-and-matmul oracle from bit-serial `TmacMatrix` for parity verification.
pub fn dequantAndMatmulRefF64(
    w: *const TmacMatrix,
    x_f32: []const f32,
    m_tokens: u32,
    out_f64: []f64,
) !void {
    if (x_f32.len != @as(usize, m_tokens) * w.cols or out_f64.len != @as(usize, m_tokens) * w.rows) {
        return error.InvalidLength;
    }
    const n_grps = @as(usize, w.cols) / w.group_size;
    const def_zp: f64 = w.bits.defaultZeroPoint();
    for (0..m_tokens) |mi| {
        const xr = x_f32[mi * w.cols ..][0..w.cols];
        for (0..w.rows) |n| {
            var acc: f64 = 0.0;
            for (0..n_grps) |gi| {
                const sc: f64 = f16BitsToF32(w.scales_f16[n * n_grps + gi]);
                const zp: f64 = if (w.zeros_f16) |zf| f16BitsToF32(zf[n * n_grps + gi]) else def_zp;
                for (0..w.group_size) |kk| {
                    const col = gi * w.group_size + kk;
                    const code: f64 = @floatFromInt(w.readCode(n, col));
                    acc += (sc * (code - zp)) * @as(f64, xr[col]);
                }
            }
            out_f64[mi * w.rows + n] = acc;
        }
    }
}

pub const TmacBenchResult = struct {
    f32_ns: u64,
    i16_ns: u64,
};

pub fn benchTmacKernel(
    allocator: std.mem.Allocator,
    io: std.Io,
    w: *const TmacMatrix,
    x_f32: []const f32,
    m_tokens: u32,
    iters: u32,
) !TmacBenchResult {
    var lut_f = try ActLutF32.init(allocator, m_tokens, w.cols, w.group_size);
    defer lut_f.deinit();
    var lut_i = try ActLutI16.init(allocator, m_tokens, w.cols, w.group_size);
    defer lut_i.deinit();
    const out_buf = try allocator.alloc(f32, @as(usize, m_tokens) * w.rows);
    defer allocator.free(out_buf);

    const n_it = @max(@as(u32, 1), iters);
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..n_it) |_| {
        try lut_f.populateFromF32(x_f32);
        try tmacGemmF32(w, &lut_f, out_buf);
        std.mem.doNotOptimizeAway(&out_buf[0]);
    }
    const t1 = std.Io.Timestamp.now(io, .awake);
    for (0..n_it) |_| {
        try lut_i.populateFromF32(x_f32);
        try tmacGemmI16(w, &lut_i, out_buf);
        std.mem.doNotOptimizeAway(&out_buf[0]);
    }
    const t2 = std.Io.Timestamp.now(io, .awake);
    return .{
        .f32_ns = @intCast(@max(@as(i128, 1), t0.durationTo(t1).nanoseconds) / n_it),
        .i16_ns = @intCast(@max(@as(i128, 1), t1.durationTo(t2).nanoseconds) / n_it),
    };
}

// ===========================================================================
// Unit tests
// ===========================================================================

fn xs32(state: *u32) u32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.* = x;
    return x;
}

fn checkRelL2(got: []const f32, ref: []const f64, max_rel_l2: f64) !void {
    var err2: f64 = 0.0;
    var ref2: f64 = 0.0;
    for (got, ref) |g, r| {
        const d = @as(f64, g) - r;
        err2 += d * d;
        ref2 += r * r;
    }
    const rel_l2 = if (ref2 > 0.0) @sqrt(err2 / ref2) else @sqrt(err2);
    try std.testing.expect(rel_l2 <= max_rel_l2);
}

test "T-MAC bit-serial pack and F32/I16 LUT-GEMM parity across 2/3/4-bit symmetric and asymmetric weights" {
    const allocator = std.testing.allocator;
    const rows: u32 = 96;
    const cols: u32 = 256;
    const group_size: u32 = 64;
    const n_grps = (rows * cols) / group_size;

    const codes = try allocator.alloc(u8, rows * cols);
    defer allocator.free(codes);
    const scales = try allocator.alloc(u16, n_grps);
    defer allocator.free(scales);
    const zeros = try allocator.alloc(u16, n_grps);
    defer allocator.free(zeros);

    var s: u32 = 0x517cc1b7;
    for (scales, 0..) |*sc, i| sc.* = f32ToF16Bits(0.01 + 0.003 * @as(f32, @floatFromInt(i % 13)));
    for (zeros, 0..) |*zp, i| zp.* = f32ToF16Bits(1.25 + 0.5 * @as(f32, @floatFromInt(i % 5)));

    const bits_list = [_]TmacBits{ .b2, .b3, .b4 };
    const m_cases = [_]u32{ 1, 4 };

    for (bits_list) |tb| {
        const mod_mask: u32 = @as(u32, 1) << @intCast(@backingInt(tb));
        for (codes) |*c| c.* = @intCast(xs32(&s) % mod_mask);

        for ([_]?[]const u16{ null, zeros }) |zp_opt| {
            var mat = try TmacMatrix.packFromU8Codes(allocator, rows, cols, group_size, tb, codes, scales, zp_opt);
            defer mat.deinit();

            // Bit-exact roundtrip verification on every position
            for (0..rows) |r| {
                for (0..cols) |c_idx| {
                    try std.testing.expectEqual(codes[r * cols + c_idx], mat.readCode(r, c_idx));
                }
            }

            for (m_cases) |m_cur| {
                const x_f32 = try allocator.alloc(f32, m_cur * cols);
                defer allocator.free(x_f32);
                for (x_f32) |*xv| xv.* = @as(f32, @floatFromInt(@as(i32, @intCast(xs32(&s) % 33)) - 16)) * 0.05;

                const out_f32 = try allocator.alloc(f32, m_cur * rows);
                defer allocator.free(out_f32);
                const out_i16 = try allocator.alloc(f32, m_cur * rows);
                defer allocator.free(out_i16);
                const ref64 = try allocator.alloc(f64, m_cur * rows);
                defer allocator.free(ref64);

                var lut_f = try ActLutF32.init(allocator, m_cur, cols, group_size);
                defer lut_f.deinit();
                try lut_f.populateFromF32(x_f32);
                try tmacGemmF32(&mat, &lut_f, out_f32);

                var lut_i = try ActLutI16.init(allocator, m_cur, cols, group_size);
                defer lut_i.deinit();
                try lut_i.populateFromF32(x_f32);
                try tmacGemmI16(&mat, &lut_i, out_i16);

                try dequantAndMatmulRefF64(&mat, x_f32, m_cur, ref64);

                try checkRelL2(out_f32, ref64, 1e-5);
                try checkRelL2(out_i16, ref64, 1.5e-2);
            }
        }
    }
}

test "T-MAC zero-env auto selector routes CPU cold tail and RDNA1 decode cleanly" {
    try std.testing.expectEqual(TmacExecPath.cpu_tmac_i16, autoSelectTmacPath(.cpu, 3, 1, true));
    try std.testing.expectEqual(TmacExecPath.cpu_tmac_f32, autoSelectTmacPath(.cpu, 4, 32, false));
    try std.testing.expectEqual(TmacExecPath.gpu_rdna1_reg_lut, autoSelectTmacPath(.rdna1, 2, 4, false));
    try std.testing.expectEqual(TmacExecPath.none, autoSelectTmacPath(.rdna2, 4, 1, false));
}
