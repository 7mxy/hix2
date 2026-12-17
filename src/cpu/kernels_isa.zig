const std = @import("std");
const builtin = @import("builtin");
pub const codebooks = @import("codebooks");

/// C-ABI vtable of CPU SIMD kernels parameterized by vector width `W` (4=scalar, 8=AVX2, 16=AVX-512).
pub const KernelVTable = struct {
    dot_f16_f32: *const fn (a: [*]const u16, b: [*]const u16, n: usize) callconv(.c) f32,
    dot_f32_f16: *const fn (a: [*]const f32, b: [*]const u16, n: usize) callconv(.c) f32,
    dot_f32_f32: *const fn (a: [*]const f32, b: [*]const f32, n: usize) callconv(.c) f32,
    axpy_f32: *const fn (dst: [*]f32, src: [*]const f32, scale: f32, n: usize) callconv(.c) void,
    axpy_f16_to_f32: *const fn (dst: [*]f32, src: [*]const u16, scale: f32, n: usize) callconv(.c) void,
    gemm_f16_row_range: *const fn (
        x: [*]const u16,
        w: [*]const u16,
        out_f16: ?[*]u16,
        out_f32: ?[*]f32,
        m: usize,
        k: usize,
        ldx: usize,
        ldo: usize,
        n_start: usize,
        n_end: usize,
    ) callconv(.c) void,
    gemm_f32_f16w_row_range: *const fn (
        x: [*]const f32,
        w: [*]const u16,
        bias: ?[*]const f32,
        out: [*]f32,
        m: usize,
        k: usize,
        ldx: usize,
        ldo: usize,
        n_start: usize,
        n_end: usize,
    ) callconv(.c) void,
    w8a16_gemm_row_range: *const fn (
        x: [*]const u16,
        w_u8: [*]const u8,
        w_scale: [*]const f32,
        out_f16: ?[*]u16,
        out_f32: ?[*]f32,
        m: usize,
        k: usize,
        ldx: usize,
        ldo: usize,
        n_start: usize,
        n_end: usize,
    ) callconv(.c) void,
    rmsnorm_f16_row: *const fn (x: [*]const u16, w: [*]const u16, resid: ?[*]const u16, out: [*]u16, n: usize, eps: f32) callconv(.c) void,
    layernorm_f16_row: *const fn (x: [*]const u16, w: [*]const u16, b: ?[*]const u16, out: [*]u16, n: usize, eps: f32) callconv(.c) void,
    layernorm_f32_row: *const fn (x: [*]const f32, w: [*]const f32, b: ?[*]const f32, out: [*]f32, n: usize, eps: f32) callconv(.c) void,
    swiglu_f16: *const fn (a: [*]const u16, b: [*]const u16, out: [*]u16, n: usize) callconv(.c) void,
    swiglu_f32: *const fn (a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) callconv(.c) void,
    swiglu_softcap_f16: *const fn (gate: [*]const f32, up: [*]const f32, out: [*]u16, n: usize, gate_cap: f32, up_cap: f32) callconv(.c) void,
    add_f16: *const fn (a: [*]const u16, b: [*]const u16, out: [*]u16, n: usize) callconv(.c) void,
    fwht128_f32: *const fn (buf: [*]f32, scale: f32) callconv(.c) void,
    hi2_v4_gemv_rows: *const fn (
        x_f16: [*]const u16,
        packed_w: [*]const u8,
        scales_f16: [*]const u16,
        out_f32: [*]f32,
        k: usize,
        bpw: u32,
        row_start: usize,
        row_end: usize,
    ) callconv(.c) void,
    hi2_v5_gemv_i8_rows: *const fn (
        x_i8: [*]const i8,
        x_scales: [*]const f32,
        packed_w: [*]const u8,
        w_scales: [*]const u16,
        out_f32: [*]f32,
        k: usize,
        row_start: usize,
        row_end: usize,
    ) callconv(.c) void,
    hi2_v5_kfirst_gemv_i8_rows: *const fn (
        x_i8: [*]const i8,
        x_scale: f32,
        codes: [*]const u32,
        block_off: [*]const u32,
        block_nbits: [*]const u8,
        row_scale: [*]const f32,
        cb4_i8: *const [4]u32,
        cb3_pos: u32,
        cb3_neg: u32,
        cb2_i8: u32,
        out_f32: ?[*]f32,
        out_f16: ?[*]u16,
        r_total: usize,
        k_cols: usize,
        blk_begin: usize,
        blk_end: usize,
    ) callconv(.c) void,
    hi2_v5_kfirst_row_gemv_i8_rows: *const fn (
        args: *const codebooks.Hi2V5KFirstGemvArgs,
        row_start: usize,
        row_end: usize,
    ) callconv(.c) void,
    hi2_v6_gemv_i8_rows: *const fn (
        args: *const codebooks.Hi2V6GemvArgs,
        row_start: usize,
        row_end: usize,
    ) callconv(.c) void,
};

pub const GAUSS_LM_2 = codebooks.GAUSS_LM_2;
pub const GAUSS_LM_3 = codebooks.GAUSS_LM_3;
pub const GAUSS_LM_4 = codebooks.GAUSS_LM_4;
pub const GAUSS_LM_I8_4 = codebooks.GAUSS_LM_I8_4;

fn buildF32Table(comptime N: usize, comptime cb: [N]u16) [N]f32 {
    var out: [N]f32 = undefined;
    for (0..N) |i| {
        out[i] = @floatCast(@as(f16, @bitCast(cb[i])));
    }
    return out;
}

const CB2_F32 = buildF32Table(4, GAUSS_LM_2);
const CB3_F32 = buildF32Table(8, GAUSS_LM_3);
const CB4_F32 = buildF32Table(16, GAUSS_LM_4);

const GAUSS_LM_U8_4: [16]u8 = blk: {
    var out: [16]u8 = undefined;
    for (0..16) |i| {
        out[i] = @as(u8, @bitCast(GAUSS_LM_I8_4[i])) ^ 0x80;
    }
    break :blk out;
};

const has_avx2_asm = (builtin.cpu.arch == .x86_64) and
    builtin.cpu.features.isEnabled(@backingInt(std.Target.x86.Feature.avx2));
const has_avx512_vnni_asm = (builtin.cpu.arch == .x86_64) and
    builtin.cpu.features.isEnabled(@backingInt(std.Target.x86.Feature.avx512bw)) and
    builtin.cpu.features.isEnabled(@backingInt(std.Target.x86.Feature.avx512vnni));

inline fn f16BitsToF32(b: u16) f32 {
    return @floatCast(@as(f16, @bitCast(b)));
}

inline fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

/// Generic SIMD kernel implementation parameterized by lane width `W` (4=scalar, 8=AVX2, 16=AVX-512).
pub fn Impl(comptime W: comptime_int) type {
    comptime {
        if (W != 4 and W != 8 and W != 16) {
            @compileError("kernels_isa.Impl requires W in {4, 8, 16}");
        }
    }

    const VecF32 = @Vector(W, f32);
    const VecF16 = @Vector(W, f16);
    const VecU16 = @Vector(W, u16);
    const VecU8 = @Vector(W, u8);
    const VecI8 = @Vector(W, i8);
    const VecI32 = @Vector(W, i32);

    return struct {
        inline fn loadF16AsF32(ptr: [*]const u16) VecF32 {
            const raw: VecU16 = @as(*align(1) const VecU16, @ptrCast(ptr)).*;
            const h: VecF16 = @bitCast(raw);
            return @floatCast(h);
        }

        inline fn storeF32AsF16(ptr: [*]u16, v: VecF32) void {
            const h: VecF16 = @floatCast(v);
            const raw: VecU16 = @bitCast(h);
            @as(*align(1) VecU16, @ptrCast(ptr)).* = raw;
        }

        inline fn loadF32(ptr: [*]const f32) VecF32 {
            return @as(*align(1) const VecF32, @ptrCast(ptr)).*;
        }

        inline fn storeF32(ptr: [*]f32, v: VecF32) void {
            @as(*align(1) VecF32, @ptrCast(ptr)).* = v;
        }

        inline fn loadU8Biased128AsF32(ptr: [*]const u8) VecF32 {
            const raw: VecU8 = @as(*align(1) const VecU8, @ptrCast(ptr)).*;
            const wide: VecI32 = @intCast(raw);
            const bias: VecI32 = @splat(128);
            return @floatFromInt(wide - bias);
        }

        inline fn loadVecAsF32(comptime T: type, ptr: [*]const T) VecF32 {
            return switch (T) {
                u16 => loadF16AsF32(ptr),
                f32 => loadF32(ptr),
                u8 => loadU8Biased128AsF32(ptr),
                else => @compileError("unsupported vector element type"),
            };
        }

        inline fn storeF32AsType(comptime T: type, ptr: [*]T, v: VecF32) void {
            switch (T) {
                u16 => storeF32AsF16(ptr, v),
                f32 => storeF32(ptr, v),
                else => @compileError("unsupported store element type"),
            }
        }

        inline fn loadScalarAsF32(comptime T: type, v: T) f32 {
            return switch (T) {
                u16 => f16BitsToF32(v),
                f32 => v,
                u8 => @as(f32, @floatFromInt(v)) - 128.0,
                else => @compileError("unsupported scalar element type"),
            };
        }

        inline fn f32ToScalar(comptime T: type, v: f32) T {
            return switch (T) {
                u16 => f32ToF16Bits(v),
                f32 => v,
                else => @compileError("unsupported output scalar type"),
            };
        }

        inline fn loadI8AsI32(ptr: [*]const i8) VecI32 {
            const v: VecI8 = @as(*align(1) const VecI8, @ptrCast(ptr)).*;
            return @intCast(v);
        }

        inline fn roundF16Vec(v: VecF32) VecF32 {
            const h: VecF16 = @floatCast(v);
            return @floatCast(h);
        }

        /// Fast 5-term Chebyshev-economized SIMD exp(x) with Cody-Waite range reduction.
        inline fn expVec(x: VecF32) VecF32 {
            const lo: VecF32 = @splat(-87.3365);
            const hi: VecF32 = @splat(88.0);
            const log2e: VecF32 = @splat(1.4426950408889634);
            const ln2_hi: VecF32 = @splat(0.693145751953125);
            const ln2_lo: VecF32 = @splat(1.4286068203094172e-6);

            const c5: VecF32 = @splat(0.008333334);
            const c4: VecF32 = @splat(0.04191690);
            const c3: VecF32 = @splat(0.16666667);
            const c2: VecF32 = @splat(0.49998873);
            const one: VecF32 = @splat(1.0);

            const xc = @min(@max(x, lo), hi);
            const nf = @round(xc * log2e);
            const r = @mulAdd(VecF32, nf, -ln2_lo, @mulAdd(VecF32, nf, -ln2_hi, xc));

            var poly = @mulAdd(VecF32, c5, r, c4);
            poly = @mulAdd(VecF32, poly, r, c3);
            poly = @mulAdd(VecF32, poly, r, c2);
            poly = @mulAdd(VecF32, poly, r, one);
            poly = @mulAdd(VecF32, poly, r, one);

            const ni: VecI32 = @intFromFloat(nf);
            const bias: VecI32 = @splat(127);
            const shift: @Vector(W, u5) = @splat(23);
            const exp_bits: @Vector(W, u32) = @bitCast(ni + bias);
            const scale: VecF32 = @bitCast(exp_bits << shift);
            const res = poly * scale;
            return @select(f32, x < lo, @as(VecF32, @splat(0.0)), res);
        }

        inline fn tanhVec(x: VecF32) VecF32 {
            const lo: VecF32 = @splat(-10.0);
            const hi: VecF32 = @splat(10.0);
            const two: VecF32 = @splat(2.0);
            const one: VecF32 = @splat(1.0);
            const cx = @min(@max(x, lo), hi);
            const e2 = expVec(cx * two);
            return (e2 - one) / (e2 + one);
        }

        inline fn siluVec(x: VecF32) VecF32 {
            const one: VecF32 = @splat(1.0);
            const underflow: VecF32 = @splat(-88.0);
            const raw = x / (one + expVec(-x));
            return @select(f32, x < underflow, @as(VecF32, @splat(0.0)), raw);
        }

        inline fn dotSlice(comptime TA: type, comptime TB: type, a: [*]const TA, b: [*]const TB, n: usize) f32 {
            var acc: VecF32 = @splat(0.0);
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                acc = @mulAdd(VecF32, loadVecAsF32(TA, a + i), loadVecAsF32(TB, b + i), acc);
            }
            var sum: f32 = @reduce(.Add, acc);
            while (i < n) : (i += 1) {
                sum = @mulAdd(f32, loadScalarAsF32(TA, a[i]), loadScalarAsF32(TB, b[i]), sum);
            }
            return sum;
        }

        inline fn axpySlice(comptime TSrc: type, dst: [*]f32, src: [*]const TSrc, scale: f32, n: usize) void {
            const vscale: VecF32 = @splat(scale);
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                const vd = loadF32(dst + i);
                const vs = loadVecAsF32(TSrc, src + i);
                storeF32(dst + i, @mulAdd(VecF32, vscale, vs, vd));
            }
            while (i < n) : (i += 1) {
                dst[i] = @mulAdd(f32, scale, loadScalarAsF32(TSrc, src[i]), dst[i]);
            }
        }

        pub fn dot_f16_f32(a: [*]const u16, b: [*]const u16, n: usize) callconv(.c) f32 {
            return dotSlice(u16, u16, a, b, n);
        }

        pub fn dot_f32_f16(a: [*]const f32, b: [*]const u16, n: usize) callconv(.c) f32 {
            return dotSlice(f32, u16, a, b, n);
        }

        pub fn dot_f32_f32(a: [*]const f32, b: [*]const f32, n: usize) callconv(.c) f32 {
            return dotSlice(f32, f32, a, b, n);
        }

        pub fn axpy_f32(dst: [*]f32, src: [*]const f32, scale: f32, n: usize) callconv(.c) void {
            axpySlice(f32, dst, src, scale, n);
        }

        pub fn axpy_f16_to_f32(dst: [*]f32, src: [*]const u16, scale: f32, n: usize) callconv(.c) void {
            axpySlice(u16, dst, src, scale, n);
        }

        inline fn storeGemmResult(
            out_f16: ?[*]u16,
            out_f32: ?[*]f32,
            idx: usize,
            val: f32,
        ) void {
            if (out_f16) |o16| o16[idx] = f32ToF16Bits(val);
            if (out_f32) |o32| o32[idx] = val;
        }

        inline fn finalizeGemmVal(
            val: f32,
            w_scale: ?[*]const f32,
            bias: ?[*]const f32,
            row: usize,
        ) f32 {
            const s = if (w_scale) |ws| val * ws[row] else val;
            return if (bias) |bp| s + bp[row] else s;
        }

        fn gemmRowRange(
            comptime XType: type,
            comptime WType: type,
            x: [*]const XType,
            w: [*]const WType,
            w_scale: ?[*]const f32,
            bias: ?[*]const f32,
            out_f16: ?[*]u16,
            out_f32: ?[*]f32,
            m: usize,
            k: usize,
            ldx: usize,
            ldo: usize,
            n_start: usize,
            n_end: usize,
        ) void {
            if (m == 0 or n_start >= n_end) return;

            // Fast decode path (m == 1): 4-row unroll + 2x K-unroll.
            if (m == 1) {
                var n: usize = n_start;
                while (n + 4 <= n_end) : (n += 4) {
                    const ws = [4][*]const WType{
                        w + (n + 0) * k,
                        w + (n + 1) * k,
                        w + (n + 2) * k,
                        w + (n + 3) * k,
                    };
                    var a: [4]VecF32 = @splat(@splat(0.0));
                    var b: [4]VecF32 = @splat(@splat(0.0));

                    var j: usize = 0;
                    while (j + 2 * W <= k) : (j += 2 * W) {
                        const vx0 = loadVecAsF32(XType, x + j);
                        const vx1 = loadVecAsF32(XType, x + j + W);
                        inline for (0..4) |r| {
                            a[r] = @mulAdd(VecF32, vx0, loadVecAsF32(WType, ws[r] + j), a[r]);
                            b[r] = @mulAdd(VecF32, vx1, loadVecAsF32(WType, ws[r] + j + W), b[r]);
                        }
                    }
                    if (j + W <= k) {
                        const vx = loadVecAsF32(XType, x + j);
                        inline for (0..4) |r| {
                            a[r] = @mulAdd(VecF32, vx, loadVecAsF32(WType, ws[r] + j), a[r]);
                        }
                        j += W;
                    }
                    var s: [4]f32 = undefined;
                    inline for (0..4) |r| {
                        s[r] = @reduce(.Add, a[r] + b[r]);
                    }
                    while (j < k) : (j += 1) {
                        const xv = loadScalarAsF32(XType, x[j]);
                        inline for (0..4) |r| {
                            s[r] = @mulAdd(f32, xv, loadScalarAsF32(WType, ws[r][j]), s[r]);
                        }
                    }
                    inline for (0..4) |r| {
                        storeGemmResult(out_f16, out_f32, n + r, finalizeGemmVal(s[r], w_scale, bias, n + r));
                    }
                }
                while (n < n_end) : (n += 1) {
                    const s = dotSlice(XType, WType, x, w + n * k, k);
                    storeGemmResult(out_f16, out_f32, n, finalizeGemmVal(s, w_scale, bias, n));
                }
                return;
            }

            // Prefill path (m >= 8): MC x KC stack-packed x_pack blocking + MR x NR micro-kernel.
            if (m >= 8) {
                const MC: usize = 32;
                const KC: usize = 256;
                const NC: usize = 32;
                const MR: usize = if (W == 16) 6 else 2;
                const NR: usize = 4;

                var x_pack: [MC * KC]f32 align(64) = undefined;
                var c_buf: [MC * NC]f32 align(64) = undefined;

                var mc_start: usize = 0;
                while (mc_start < m) : (mc_start += MC) {
                    const mc: usize = @min(MC, m - mc_start);
                    var nc_start: usize = n_start;
                    while (nc_start < n_end) : (nc_start += NC) {
                        const nc: usize = @min(NC, n_end - nc_start);
                        @memset(c_buf[0 .. mc * nc], 0.0);

                        var kc_start: usize = 0;
                        while (kc_start < k) : (kc_start += KC) {
                            const kc: usize = @min(KC, k - kc_start);
                            for (0..mc) |ti| {
                                const src_row = x + (mc_start + ti) * ldx + kc_start;
                                const dst_row = x_pack[ti * kc ..].ptr;
                                var j: usize = 0;
                                while (j + W <= kc) : (j += W) {
                                    storeF32(dst_row + j, loadVecAsF32(XType, src_row + j));
                                }
                                while (j < kc) : (j += 1) {
                                    dst_row[j] = loadScalarAsF32(XType, src_row[j]);
                                }
                            }

                            var r: usize = 0;
                            while (r + NR <= nc) : (r += NR) {
                                const ws = [NR][*]const WType{
                                    w + (nc_start + r + 0) * k + kc_start,
                                    w + (nc_start + r + 1) * k + kc_start,
                                    w + (nc_start + r + 2) * k + kc_start,
                                    w + (nc_start + r + 3) * k + kc_start,
                                };

                                var t: usize = 0;
                                while (t + MR <= mc) : (t += MR) {
                                    var acc: [MR][NR]VecF32 = @splat(@splat(@as(VecF32, @splat(0.0))));
                                    var j: usize = 0;
                                    while (j + W <= kc) : (j += W) {
                                        var vw: [NR]VecF32 = undefined;
                                        inline for (0..NR) |nr| {
                                            vw[nr] = loadVecAsF32(WType, ws[nr] + j);
                                        }
                                        inline for (0..MR) |mr| {
                                            const vx = loadF32(x_pack[(t + mr) * kc + j ..].ptr);
                                            inline for (0..NR) |nr| {
                                                acc[mr][nr] = @mulAdd(VecF32, vx, vw[nr], acc[mr][nr]);
                                            }
                                        }
                                    }
                                    var s: [MR][NR]f32 = undefined;
                                    inline for (0..MR) |mr| {
                                        inline for (0..NR) |nr| {
                                            s[mr][nr] = @reduce(.Add, acc[mr][nr]);
                                        }
                                    }
                                    while (j < kc) : (j += 1) {
                                        var fw: [NR]f32 = undefined;
                                        inline for (0..NR) |nr| fw[nr] = loadScalarAsF32(WType, ws[nr][j]);
                                        inline for (0..MR) |mr| {
                                            const xv = x_pack[(t + mr) * kc + j];
                                            inline for (0..NR) |nr| {
                                                s[mr][nr] = @mulAdd(f32, xv, fw[nr], s[mr][nr]);
                                            }
                                        }
                                    }
                                    inline for (0..MR) |mr| {
                                        inline for (0..NR) |nr| {
                                            c_buf[(t + mr) * nc + (r + nr)] += s[mr][nr];
                                        }
                                    }
                                }
                                while (t < mc) : (t += 1) {
                                    const xp = x_pack[t * kc ..].ptr;
                                    var acc: [NR]VecF32 = @splat(@splat(0.0));
                                    var j: usize = 0;
                                    while (j + W <= kc) : (j += W) {
                                        const vx = loadF32(xp + j);
                                        inline for (0..NR) |nr| {
                                            acc[nr] = @mulAdd(VecF32, vx, loadVecAsF32(WType, ws[nr] + j), acc[nr]);
                                        }
                                    }
                                    var s: [NR]f32 = undefined;
                                    inline for (0..NR) |nr| s[nr] = @reduce(.Add, acc[nr]);
                                    while (j < kc) : (j += 1) {
                                        const xv = xp[j];
                                        inline for (0..NR) |nr| {
                                            s[nr] = @mulAdd(f32, xv, loadScalarAsF32(WType, ws[nr][j]), s[nr]);
                                        }
                                    }
                                    inline for (0..NR) |nr| c_buf[t * nc + (r + nr)] += s[nr];
                                }
                            }
                            while (r < nc) : (r += 1) {
                                const wn = w + (nc_start + r) * k + kc_start;
                                for (0..mc) |t| {
                                    c_buf[t * nc + r] += dotSlice(f32, WType, x_pack[t * kc ..].ptr, wn, kc);
                                }
                            }
                        }

                        for (0..mc) |t| {
                            const o_base = (mc_start + t) * ldo + nc_start;
                            for (0..nc) |r| {
                                const val = finalizeGemmVal(c_buf[t * nc + r], w_scale, bias, nc_start + r);
                                storeGemmResult(out_f16, out_f32, o_base + r, val);
                            }
                        }
                    }
                }
                return;
            }

            // Small-batch path (2 <= m < 8): 2-token x 4-row micro-kernel without packing.
            var n: usize = n_start;
            while (n + 4 <= n_end) : (n += 4) {
                const ws = [4][*]const WType{
                    w + (n + 0) * k,
                    w + (n + 1) * k,
                    w + (n + 2) * k,
                    w + (n + 3) * k,
                };
                var t: usize = 0;
                while (t + 2 <= m) : (t += 2) {
                    const xt0 = x + (t + 0) * ldx;
                    const xt1 = x + (t + 1) * ldx;
                    var a0: [4]VecF32 = @splat(@splat(0.0));
                    var a1: [4]VecF32 = @splat(@splat(0.0));
                    var j: usize = 0;
                    while (j + W <= k) : (j += W) {
                        const vx0 = loadVecAsF32(XType, xt0 + j);
                        const vx1 = loadVecAsF32(XType, xt1 + j);
                        inline for (0..4) |r| {
                            const vw = loadVecAsF32(WType, ws[r] + j);
                            a0[r] = @mulAdd(VecF32, vx0, vw, a0[r]);
                            a1[r] = @mulAdd(VecF32, vx1, vw, a1[r]);
                        }
                    }
                    var s0: [4]f32 = undefined;
                    var s1: [4]f32 = undefined;
                    inline for (0..4) |r| {
                        s0[r] = @reduce(.Add, a0[r]);
                        s1[r] = @reduce(.Add, a1[r]);
                    }
                    while (j < k) : (j += 1) {
                        const x0 = loadScalarAsF32(XType, xt0[j]);
                        const x1 = loadScalarAsF32(XType, xt1[j]);
                        inline for (0..4) |r| {
                            const fw = loadScalarAsF32(WType, ws[r][j]);
                            s0[r] = @mulAdd(f32, x0, fw, s0[r]);
                            s1[r] = @mulAdd(f32, x1, fw, s1[r]);
                        }
                    }
                    const o0 = (t + 0) * ldo + n;
                    const o1 = (t + 1) * ldo + n;
                    inline for (0..4) |r| {
                        storeGemmResult(out_f16, out_f32, o0 + r, finalizeGemmVal(s0[r], w_scale, bias, n + r));
                        storeGemmResult(out_f16, out_f32, o1 + r, finalizeGemmVal(s1[r], w_scale, bias, n + r));
                    }
                }
                if (t < m) {
                    const xt = x + t * ldx;
                    var acc: [4]VecF32 = @splat(@splat(0.0));
                    var j: usize = 0;
                    while (j + W <= k) : (j += W) {
                        const vx = loadVecAsF32(XType, xt + j);
                        inline for (0..4) |r| {
                            acc[r] = @mulAdd(VecF32, vx, loadVecAsF32(WType, ws[r] + j), acc[r]);
                        }
                    }
                    var s: [4]f32 = undefined;
                    inline for (0..4) |r| s[r] = @reduce(.Add, acc[r]);
                    while (j < k) : (j += 1) {
                        const xv = loadScalarAsF32(XType, xt[j]);
                        inline for (0..4) |r| {
                            s[r] = @mulAdd(f32, xv, loadScalarAsF32(WType, ws[r][j]), s[r]);
                        }
                    }
                    const o = t * ldo + n;
                    inline for (0..4) |r| {
                        storeGemmResult(out_f16, out_f32, o + r, finalizeGemmVal(s[r], w_scale, bias, n + r));
                    }
                }
            }
            while (n < n_end) : (n += 1) {
                const wn = w + n * k;
                for (0..m) |t| {
                    const s = dotSlice(XType, WType, x + t * ldx, wn, k);
                    storeGemmResult(out_f16, out_f32, t * ldo + n, finalizeGemmVal(s, w_scale, bias, n));
                }
            }
        }

        pub fn gemm_f16_row_range(
            x: [*]const u16,
            w: [*]const u16,
            out_f16: ?[*]u16,
            out_f32: ?[*]f32,
            m: usize,
            k: usize,
            ldx: usize,
            ldo: usize,
            n_start: usize,
            n_end: usize,
        ) callconv(.c) void {
            gemmRowRange(u16, u16, x, w, null, null, out_f16, out_f32, m, k, ldx, ldo, n_start, n_end);
        }

        pub fn gemm_f32_f16w_row_range(
            x: [*]const f32,
            w: [*]const u16,
            bias: ?[*]const f32,
            out: [*]f32,
            m: usize,
            k: usize,
            ldx: usize,
            ldo: usize,
            n_start: usize,
            n_end: usize,
        ) callconv(.c) void {
            gemmRowRange(f32, u16, x, w, null, bias, null, out, m, k, ldx, ldo, n_start, n_end);
        }

        pub fn w8a16_gemm_row_range(
            x: [*]const u16,
            w_u8: [*]const u8,
            w_scale: [*]const f32,
            out_f16: ?[*]u16,
            out_f32: ?[*]f32,
            m: usize,
            k: usize,
            ldx: usize,
            ldo: usize,
            n_start: usize,
            n_end: usize,
        ) callconv(.c) void {
            gemmRowRange(u16, u8, x, w_u8, w_scale, null, out_f16, out_f32, m, k, ldx, ldo, n_start, n_end);
        }

        pub fn rmsnorm_f16_row(
            x: [*]const u16,
            w: [*]const u16,
            resid: ?[*]const u16,
            out: [*]u16,
            n: usize,
            eps: f32,
        ) callconv(.c) void {
            if (n == 0) return;
            var sq_acc: VecF32 = @splat(0.0);
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                const vx = loadF16AsF32(x + i);
                sq_acc = @mulAdd(VecF32, vx, vx, sq_acc);
            }
            var sq: f32 = @reduce(.Add, sq_acc);
            while (i < n) : (i += 1) {
                const xv = f16BitsToF32(x[i]);
                sq = @mulAdd(f32, xv, xv, sq);
            }
            const inv: f32 = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(n)) + eps);
            const vinv: VecF32 = @splat(inv);

            i = 0;
            while (i + W <= n) : (i += W) {
                const vx = loadF16AsF32(x + i);
                const vw = loadF16AsF32(w + i);
                // Matches hix2_lfm3_rmsnorm_f16: normalize in fp32, round to fp16, scale by weight.
                var y = roundF16Vec(vx * vinv) * vw;
                if (resid) |rp| {
                    y = roundF16Vec(y) + loadF16AsF32(rp + i);
                }
                storeF32AsF16(out + i, y);
            }
            while (i < n) : (i += 1) {
                const norm_r: f32 = f16BitsToF32(f32ToF16Bits(f16BitsToF32(x[i]) * inv));
                var y = norm_r * f16BitsToF32(w[i]);
                if (resid) |rp| {
                    y = f16BitsToF32(f32ToF16Bits(y)) + f16BitsToF32(rp[i]);
                }
                out[i] = f32ToF16Bits(y);
            }
        }

        inline fn layernormRow(comptime T: type, x: [*]const T, w: [*]const T, b: ?[*]const T, out: [*]T, n: usize, eps: f32) void {
            if (n == 0) return;
            const n_f: f32 = @floatFromInt(n);
            var sum_v: VecF32 = @splat(0.0);
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                sum_v += loadVecAsF32(T, x + i);
            }
            var sum: f32 = @reduce(.Add, sum_v);
            while (i < n) : (i += 1) {
                sum += loadScalarAsF32(T, x[i]);
            }
            const mean: f32 = sum / n_f;
            const vmean: VecF32 = @splat(mean);

            var sq_v: VecF32 = @splat(0.0);
            i = 0;
            while (i + W <= n) : (i += W) {
                const d = loadVecAsF32(T, x + i) - vmean;
                sq_v = @mulAdd(VecF32, d, d, sq_v);
            }
            var sq: f32 = @reduce(.Add, sq_v);
            while (i < n) : (i += 1) {
                const d = loadScalarAsF32(T, x[i]) - mean;
                sq = @mulAdd(f32, d, d, sq);
            }
            const inv: f32 = 1.0 / @sqrt(sq / n_f + eps);
            const vinv: VecF32 = @splat(inv);

            i = 0;
            while (i + W <= n) : (i += W) {
                const d = (loadVecAsF32(T, x + i) - vmean) * vinv;
                const vw = loadVecAsF32(T, w + i);
                const vb: VecF32 = if (b) |bp| loadVecAsF32(T, bp + i) else @splat(0.0);
                storeF32AsType(T, out + i, @mulAdd(VecF32, d, vw, vb));
            }
            while (i < n) : (i += 1) {
                const d = (loadScalarAsF32(T, x[i]) - mean) * inv;
                const bv: f32 = if (b) |bp| loadScalarAsF32(T, bp[i]) else 0.0;
                out[i] = f32ToScalar(T, @mulAdd(f32, d, loadScalarAsF32(T, w[i]), bv));
            }
        }

        pub fn layernorm_f16_row(x: [*]const u16, w: [*]const u16, b: ?[*]const u16, out: [*]u16, n: usize, eps: f32) callconv(.c) void {
            layernormRow(u16, x, w, b, out, n, eps);
        }

        pub fn layernorm_f32_row(x: [*]const f32, w: [*]const f32, b: ?[*]const f32, out: [*]f32, n: usize, eps: f32) callconv(.c) void {
            layernormRow(f32, x, w, b, out, n, eps);
        }

        inline fn swigluSlice(comptime T: type, a: [*]const T, b: [*]const T, out: [*]T, n: usize) void {
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                const va = loadVecAsF32(T, a + i);
                const vb = loadVecAsF32(T, b + i);
                storeF32AsType(T, out + i, siluVec(va) * vb);
            }
            while (i < n) : (i += 1) {
                const g = loadScalarAsF32(T, a[i]);
                const u = loadScalarAsF32(T, b[i]);
                out[i] = f32ToScalar(T, (g / (1.0 + @exp(-g))) * u);
            }
        }

        pub fn swiglu_f16(a: [*]const u16, b: [*]const u16, out: [*]u16, n: usize) callconv(.c) void {
            swigluSlice(u16, a, b, out, n);
        }

        pub fn swiglu_f32(a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) callconv(.c) void {
            swigluSlice(f32, a, b, out, n);
        }

        pub fn swiglu_softcap_f16(
            gate: [*]const f32,
            up: [*]const f32,
            out: [*]u16,
            n: usize,
            gate_cap: f32,
            up_cap: f32,
        ) callconv(.c) void {
            const has_gcap = gate_cap > 0.0;
            const has_ucap = up_cap > 0.0;
            const vgcap: VecF32 = @splat(gate_cap);
            const vucap: VecF32 = @splat(up_cap);
            const inv_gcap: VecF32 = @splat(if (has_gcap) (1.0 / gate_cap) else 0.0);
            const inv_ucap: VecF32 = @splat(if (has_ucap) (1.0 / up_cap) else 0.0);

            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                var vg = loadF32(gate + i);
                var vu = loadF32(up + i);
                if (has_gcap) vg = tanhVec(vg * inv_gcap) * vgcap;
                if (has_ucap) vu = tanhVec(vu * inv_ucap) * vucap;
                storeF32AsF16(out + i, siluVec(vg) * vu);
            }
            while (i < n) : (i += 1) {
                var g = gate[i];
                var u = up[i];
                if (has_gcap) g = std.math.tanh(g / gate_cap) * gate_cap;
                if (has_ucap) u = std.math.tanh(u / up_cap) * up_cap;
                out[i] = f32ToF16Bits((g / (1.0 + @exp(-g))) * u);
            }
        }

        pub fn add_f16(a: [*]const u16, b: [*]const u16, out: [*]u16, n: usize) callconv(.c) void {
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                const va = loadF16AsF32(a + i);
                const vb = loadF16AsF32(b + i);
                storeF32AsF16(out + i, va + vb);
            }
            while (i < n) : (i += 1) {
                out[i] = f32ToF16Bits(f16BitsToF32(a[i]) + f16BitsToF32(b[i]));
            }
        }

        fn bflyPartnerMask(comptime step: comptime_int) [W]i32 {
            var mask: [W]i32 = undefined;
            for (0..W) |lane| {
                mask[lane] = @intCast(lane ^ step);
            }
            return mask;
        }

        fn bflySignVec(comptime step: comptime_int) VecF32 {
            var signs: [W]f32 = undefined;
            for (0..W) |lane| {
                signs[lane] = if ((lane & step) == 0) 1.0 else -1.0;
            }
            return signs;
        }

        pub fn fwht128_f32(buf: [*]f32, scale: f32) callconv(.c) void {
            const n_vecs = 128 / W;
            var vecs: [n_vecs]VecF32 = undefined;
            for (0..n_vecs) |vi| {
                vecs[vi] = loadF32(buf + vi * W);
            }

            inline for ([_]comptime_int{ 1, 2, 4, 8, 16, 32, 64 }) |step| {
                if (step < W) {
                    const pmask = comptime bflyPartnerMask(step);
                    const svec = comptime bflySignVec(step);
                    for (0..n_vecs) |vi| {
                        const partner = @shuffle(f32, vecs[vi], undefined, pmask);
                        vecs[vi] = @mulAdd(VecF32, vecs[vi], svec, partner);
                    }
                } else {
                    const vstep = step / W;
                    var base: usize = 0;
                    while (base < n_vecs) : (base += vstep * 2) {
                        for (0..vstep) |k_off| {
                            const a = vecs[base + k_off];
                            const b = vecs[base + k_off + vstep];
                            vecs[base + k_off] = a + b;
                            vecs[base + k_off + vstep] = a - b;
                        }
                    }
                }
            }

            const inv_sqrt128: f32 = 0.08838834764831845;
            const vscale: VecF32 = @splat(scale * inv_sqrt128);
            for (0..n_vecs) |vi| {
                storeF32(buf + vi * W, vecs[vi] * vscale);
            }
        }

        pub fn hi2_v4_gemv_rows(
            x_f16: [*]const u16,
            packed_w: [*]const u8,
            scales_f16: [*]const u16,
            out_f32: [*]f32,
            k: usize,
            bpw: u32,
            row_start: usize,
            row_end: usize,
        ) callconv(.c) void {
            if (row_start >= row_end) return;
            if (bpw != 2 and bpw != 3 and bpw != 4) {
                for (row_start..row_end) |r| out_f32[r] = 0.0;
                return;
            }
            const row_bytes: usize = (k * bpw) / 8;

            for (row_start..row_end) |row| {
                const rp = packed_w + row * row_bytes;
                var acc: VecF32 = @splat(0.0);
                var scalar_tail: f32 = 0.0;

                switch (bpw) {
                    2 => {
                        const nw = k / 16;
                        for (0..nw) |wi| {
                            const w = std.mem.readInt(u32, rp[wi * 4 ..][0..4], .little);
                            var dw: [16]f32 = undefined;
                            inline for (0..16) |i| {
                                dw[i] = CB2_F32[(w >> @intCast(i * 2)) & 3];
                            }
                            const j = wi * 16;
                            inline for (0..(16 / W)) |c| {
                                const vw: VecF32 = dw[c * W ..][0..W].*;
                                const vx = loadF16AsF32(x_f16 + j + c * W);
                                acc = @mulAdd(VecF32, vw, vx, acc);
                            }
                        }
                    },
                    3 => {
                        const ng = k / 32;
                        for (0..ng) |g| {
                            const gptr = rp + g * 12;
                            const w0 = std.mem.readInt(u32, gptr[0..4], .little);
                            const w1 = std.mem.readInt(u32, gptr[4..8], .little);
                            const w2 = std.mem.readInt(u32, gptr[8..12], .little);
                            var dw: [32]f32 = undefined;
                            inline for (0..16) |i| {
                                const mag: u32 = (w0 >> @intCast(2 * i)) & 3;
                                const sign = ((w2 >> @intCast(i)) & 1) != 0;
                                const code: usize = if (sign) (3 - mag) else (4 + mag);
                                dw[i] = CB3_F32[code];
                            }
                            inline for (16..32) |i| {
                                const mag: u32 = (w1 >> @intCast(2 * (i - 16))) & 3;
                                const sign = ((w2 >> @intCast(i)) & 1) != 0;
                                const code: usize = if (sign) (3 - mag) else (4 + mag);
                                dw[i] = CB3_F32[code];
                            }
                            const j = g * 32;
                            inline for (0..(32 / W)) |c| {
                                const vw: VecF32 = dw[c * W ..][0..W].*;
                                const vx = loadF16AsF32(x_f16 + j + c * W);
                                acc = @mulAdd(VecF32, vw, vx, acc);
                            }
                        }
                    },
                    4 => {
                        const nw = k / 8;
                        var wi: usize = 0;
                        while (wi + 2 <= nw) : (wi += 2) {
                            const w0 = std.mem.readInt(u32, rp[wi * 4 ..][0..4], .little);
                            const w1 = std.mem.readInt(u32, rp[(wi + 1) * 4 ..][0..4], .little);
                            var dw: [16]f32 = undefined;
                            inline for (0..8) |i| {
                                dw[i] = CB4_F32[(w0 >> @intCast(4 * i)) & 0xF];
                                dw[8 + i] = CB4_F32[(w1 >> @intCast(4 * i)) & 0xF];
                            }
                            const j = wi * 8;
                            inline for (0..(16 / W)) |c| {
                                const vw: VecF32 = dw[c * W ..][0..W].*;
                                const vx = loadF16AsF32(x_f16 + j + c * W);
                                acc = @mulAdd(VecF32, vw, vx, acc);
                            }
                        }
                        if (wi < nw) {
                            const w = std.mem.readInt(u32, rp[wi * 4 ..][0..4], .little);
                            const j = wi * 8;
                            inline for (0..8) |i| {
                                const wv = CB4_F32[(w >> @intCast(4 * i)) & 0xF];
                                scalar_tail = @mulAdd(f32, wv, f16BitsToF32(x_f16[j + i]), scalar_tail);
                            }
                        }
                    },
                    else => unreachable,
                }

                const dot = @reduce(.Add, acc) + scalar_tail;
                out_f32[row] = dot * f16BitsToF32(scales_f16[row]);
            }
        }

        // --- HI2 v5.0 SIMD LUT + Integer Dot Product Helpers ---

        inline fn unpackNibbles32(rp: [*]const u8) @Vector(32, u8) {
            const raw = @as(*align(1) const @Vector(16, u8), @ptrCast(rp)).*;
            const lo: @Vector(4, u32) = @bitCast(raw & @as(@Vector(16, u8), @splat(0x0F)));
            const hi: @Vector(4, u32) = @bitCast(raw >> @as(@Vector(16, u3), @splat(4)));
            const mask = [8]i32{ 0, ~@as(i32, 0), 1, ~@as(i32, 1), 2, ~@as(i32, 2), 3, ~@as(i32, 3) };
            return @bitCast(@shuffle(u32, lo, hi, mask));
        }

        inline fn unpackNibbles64(rp: [*]const u8) @Vector(64, u8) {
            const raw = @as(*align(1) const @Vector(32, u8), @ptrCast(rp)).*;
            const lo: @Vector(8, u32) = @bitCast(raw & @as(@Vector(32, u8), @splat(0x0F)));
            const hi: @Vector(8, u32) = @bitCast(raw >> @as(@Vector(32, u3), @splat(4)));
            const mask = [16]i32{
                0, ~@as(i32, 0), 1, ~@as(i32, 1), 2, ~@as(i32, 2), 3, ~@as(i32, 3),
                4, ~@as(i32, 4), 5, ~@as(i32, 5), 6, ~@as(i32, 6), 7, ~@as(i32, 7),
            };
            return @bitCast(@shuffle(u32, lo, hi, mask));
        }

        inline fn avx2Vpshufb(lut: @Vector(32, i8), idx: @Vector(32, u8)) @Vector(32, i8) {
            var out: @Vector(32, i8) = undefined;
            asm ("vpshufb %[idx], %[lut], %[out]"
                : [out] "=x" (out),
                : [idx] "x" (idx),
                  [lut] "x" (lut),
            );
            return out;
        }

        inline fn avx2Vpabsb(a: @Vector(32, i8)) @Vector(32, u8) {
            var out: @Vector(32, u8) = undefined;
            asm ("vpabsb %[a], %[out]"
                : [out] "=x" (out),
                : [a] "x" (a),
            );
            return out;
        }

        inline fn avx2Vpsignb(a: @Vector(32, i8), s: @Vector(32, i8)) @Vector(32, i8) {
            var out: @Vector(32, i8) = undefined;
            asm ("vpsignb %[s], %[a], %[out]"
                : [out] "=x" (out),
                : [a] "x" (a),
                  [s] "x" (s),
            );
            return out;
        }

        inline fn avx2Vpmaddubsw(ua: @Vector(32, u8), sb: @Vector(32, i8)) @Vector(16, i16) {
            var out: @Vector(16, i16) = undefined;
            asm ("vpmaddubsw %[sb], %[ua], %[out]"
                : [out] "=x" (out),
                : [ua] "x" (ua),
                  [sb] "x" (sb),
            );
            return out;
        }

        inline fn avx2Vpmaddwd(a: @Vector(16, i16), b: @Vector(16, i16)) @Vector(8, i32) {
            var out: @Vector(8, i32) = undefined;
            asm ("vpmaddwd %[b], %[a], %[out]"
                : [out] "=x" (out),
                : [a] "x" (a),
                  [b] "x" (b),
            );
            return out;
        }

        inline fn avx512Vpshufb(lut: @Vector(64, u8), idx: @Vector(64, u8)) @Vector(64, u8) {
            var out: @Vector(64, u8) = undefined;
            asm ("vpshufb %[idx], %[lut], %[out]"
                : [out] "=v" (out),
                : [idx] "v" (idx),
                  [lut] "v" (lut),
            );
            return out;
        }

        inline fn avx512Vpdpbusd(acc: @Vector(16, i32), ua: @Vector(64, u8), sb: @Vector(64, i8)) @Vector(16, i32) {
            var out: @Vector(16, i32) = acc;
            asm ("vpdpbusd %[sb], %[ua], %[out]"
                : [out] "+v" (out),
                : [ua] "v" (ua),
                  [sb] "v" (sb),
            );
            return out;
        }

        inline fn v5TailDot8(rp: [*]const u8, x_i8: [*]const i8, j: usize) i32 {
            const w = std.mem.readInt(u32, rp[j / 2 ..][0..4], .little);
            var sum: i32 = 0;
            inline for (0..4) |b| {
                const bv = (w >> @intCast(b * 8)) & 0xFF;
                sum += @as(i32, GAUSS_LM_I8_4[bv & 0xF]) * @as(i32, x_i8[j + b]);
                sum += @as(i32, GAUSS_LM_I8_4[bv >> 4]) * @as(i32, x_i8[j + 4 + b]);
            }
            return sum;
        }

        fn repeat16Vec(comptime T: type, comptime N: comptime_int, src: [16]T) @Vector(N * 16, T) {
            var arr: [N * 16]T = undefined;
            inline for (0..N) |i| {
                @memcpy(arr[i * 16 ..][0..16], &src);
            }
            return arr;
        }

        fn v5GemvNRows(
            comptime R: comptime_int,
            x_i8: [*]const i8,
            x_scales: [*]const f32,
            packed_w: [*]const u8,
            w_scales: [*]const u16,
            out_f32: [*]f32,
            k: usize,
            row: usize,
        ) void {
            const row_bytes: usize = k / 2;
            const num_tiles: usize = (k + 127) / 128;
            var rps: [R][*]const u8 = undefined;
            var row_acc: [R]f32 = @splat(0.0);
            inline for (0..R) |r| {
                rps[r] = packed_w + (row + r) * row_bytes;
            }

            if (comptime (W == 16 and has_avx512_vnni_asm)) {
                const lut64: @Vector(64, u8) = repeat16Vec(u8, 4, GAUSS_LM_U8_4);
                const ones64: @Vector(64, u8) = @splat(1);
                for (0..num_tiles) |tile| {
                    const t_start = tile * 128;
                    const t_end = @min(t_start + 128, k);
                    var acc: [R]@Vector(16, i32) = @splat(@splat(0));
                    var x_sum_acc: @Vector(16, i32) = @splat(0);
                    var tail: [R]i32 = @splat(0);

                    var j: usize = t_start;
                    while (j + 64 <= t_end) : (j += 64) {
                        const xv = @as(*align(1) const @Vector(64, i8), @ptrCast(x_i8 + j)).*;
                        x_sum_acc = avx512Vpdpbusd(x_sum_acc, ones64, xv);
                        inline for (0..R) |r| {
                            const nibs = unpackNibbles64(rps[r] + j / 2);
                            const w_u8 = avx512Vpshufb(lut64, nibs);
                            acc[r] = avx512Vpdpbusd(acc[r], w_u8, xv);
                        }
                    }
                    while (j + 8 <= t_end) : (j += 8) {
                        inline for (0..R) |r| {
                            tail[r] += v5TailDot8(rps[r], x_i8, j);
                        }
                    }
                    const bias_corr: i32 = @reduce(.Add, x_sum_acc) << 7;
                    const xs = x_scales[tile];
                    inline for (0..R) |r| {
                        const sum_i32 = (@reduce(.Add, acc[r]) - bias_corr) + tail[r];
                        row_acc[r] = @mulAdd(f32, @as(f32, @floatFromInt(sum_i32)), xs, row_acc[r]);
                    }
                }
            } else if (comptime (W >= 8 and has_avx2_asm)) {
                const lut32: @Vector(32, i8) = repeat16Vec(i8, 2, GAUSS_LM_I8_4);
                const ones16: @Vector(16, i16) = @splat(1);
                for (0..num_tiles) |tile| {
                    const t_start = tile * 128;
                    const t_end = @min(t_start + 128, k);
                    var acc: [R]@Vector(8, i32) = @splat(@splat(0));
                    var tail: [R]i32 = @splat(0);

                    var j: usize = t_start;
                    while (j + 32 <= t_end) : (j += 32) {
                        const xv = @as(*align(1) const @Vector(32, i8), @ptrCast(x_i8 + j)).*;
                        const abs_x = avx2Vpabsb(xv);
                        inline for (0..R) |r| {
                            const nibs = unpackNibbles32(rps[r] + j / 2);
                            const w_i8 = avx2Vpshufb(lut32, nibs);
                            const sw = avx2Vpsignb(w_i8, xv);
                            acc[r] += avx2Vpmaddwd(avx2Vpmaddubsw(abs_x, sw), ones16);
                        }
                    }
                    while (j + 8 <= t_end) : (j += 8) {
                        inline for (0..R) |r| {
                            tail[r] += v5TailDot8(rps[r], x_i8, j);
                        }
                    }
                    const xs = x_scales[tile];
                    inline for (0..R) |r| {
                        const sum_i32 = @reduce(.Add, acc[r]) + tail[r];
                        row_acc[r] = @mulAdd(f32, @as(f32, @floatFromInt(sum_i32)), xs, row_acc[r]);
                    }
                }
            } else {
                for (0..num_tiles) |tile| {
                    const t_start = tile * 128;
                    const t_end = @min(t_start + 128, k);
                    var acc: [R]VecI32 = @splat(@splat(0));
                    var tail: [R]i32 = @splat(0);

                    var j: usize = t_start;
                    while (j + 16 <= t_end) : (j += 16) {
                        var vx: [16 / W]VecI32 = undefined;
                        inline for (0..(16 / W)) |c| {
                            vx[c] = loadI8AsI32(x_i8 + j + c * W);
                        }
                        inline for (0..R) |r| {
                            const w0 = std.mem.readInt(u32, rps[r][j / 2 ..][0..4], .little);
                            const w1 = std.mem.readInt(u32, rps[r][j / 2 + 4 ..][0..4], .little);
                            var dw: [16]i32 = undefined;
                            inline for (0..4) |b| {
                                const bv0 = (w0 >> @intCast(b * 8)) & 0xFF;
                                dw[b] = GAUSS_LM_I8_4[bv0 & 0xF];
                                dw[4 + b] = GAUSS_LM_I8_4[bv0 >> 4];
                                const bv1 = (w1 >> @intCast(b * 8)) & 0xFF;
                                dw[8 + b] = GAUSS_LM_I8_4[bv1 & 0xF];
                                dw[12 + b] = GAUSS_LM_I8_4[bv1 >> 4];
                            }
                            inline for (0..(16 / W)) |c| {
                                const vw: VecI32 = dw[c * W ..][0..W].*;
                                acc[r] += vw * vx[c];
                            }
                        }
                    }
                    while (j + 8 <= t_end) : (j += 8) {
                        inline for (0..R) |r| {
                            tail[r] += v5TailDot8(rps[r], x_i8, j);
                        }
                    }
                    const xs = x_scales[tile];
                    inline for (0..R) |r| {
                        const sum_i32 = @reduce(.Add, acc[r]) + tail[r];
                        row_acc[r] = @mulAdd(f32, @as(f32, @floatFromInt(sum_i32)), xs, row_acc[r]);
                    }
                }
            }

            inline for (0..R) |r| {
                out_f32[row + r] = row_acc[r] * f16BitsToF32(w_scales[row + r]);
            }
        }

        pub fn hi2_v5_gemv_i8_rows(
            x_i8: [*]const i8,
            x_scales: [*]const f32,
            packed_w: [*]const u8,
            w_scales: [*]const u16,
            out_f32: [*]f32,
            k: usize,
            row_start: usize,
            row_end: usize,
        ) callconv(.c) void {
            if (row_start >= row_end) return;
            var row: usize = row_start;
            while (row + 4 <= row_end) : (row += 4) {
                v5GemvNRows(4, x_i8, x_scales, packed_w, w_scales, out_f32, k, row);
            }
            while (row < row_end) : (row += 1) {
                v5GemvNRows(1, x_i8, x_scales, packed_w, w_scales, out_f32, k, row);
            }
        }

        inline fn lookupByteLut(lut: u32, idx: u32) i8 {
            return @as(i8, @bitCast(@as(u8, @truncate((lut >> @intCast((idx & 3) * 8)) & 0xFF))));
        }

        inline fn dotU32I8(w_i8: u32, x_p: [*]const i8) i32 {
            var s: i32 = 0;
            inline for (0..4) |b| {
                const wb: i8 = @bitCast(@as(u8, @truncate((w_i8 >> @intCast(b * 8)) & 0xFF)));
                s += @as(i32, wb) * @as(i32, x_p[b]);
            }
            return s;
        }

        fn unpackI3Dot8(w0: u32, w1: u32, w2: u32, cb3_pos: u32, cb3_neg: u32, x_p: [*]const i8) i32 {
            const s = [8]u32{
                w0 & 0x07070707,
                (w0 >> 3) & 0x07070707,
                ((w0 >> 6) & 0x03030303) | ((w1 & 0x01010101) << 2),
                (w1 >> 1) & 0x07070707,
                (w1 >> 4) & 0x07070707,
                ((w1 >> 7) & 0x01010101) | ((w2 & 0x03030303) << 1),
                (w2 >> 2) & 0x07070707,
                (w2 >> 5) & 0x07070707,
            };
            var total: i32 = 0;
            inline for (0..8) |qi| {
                inline for (0..4) |b| {
                    const code = (s[qi] >> @intCast(b * 8)) & 7;
                    // Sign-magnitude sm3 codes: 0..3 index cb3_pos, 4..7 index reversed cb3_neg[code - 4].
                    const wb = if (code < 4) lookupByteLut(cb3_pos, code) else lookupByteLut(cb3_neg, code - 4);
                    total += @as(i32, wb) * @as(i32, x_p[qi * 4 + b]);
                }
            }
            return total;
        }

        inline fn accumBlock4Scalar(
            nw: usize,
            r_count: usize,
            w_blk: [*]const u32,
            x_i8: [*]const i8,
            cb4_bytes: *const [16]i8,
            acc_arr: *[64]i32,
        ) void {
            for (0..nw) |wi| {
                const x_ptr = x_i8 + wi * 8;
                const row_p = w_blk + wi * 64;
                for (0..r_count) |r| {
                    const w = row_p[r];
                    var s: i32 = 0;
                    inline for (0..4) |b| {
                        const byte_v = (w >> @intCast(b * 8)) & 0xFF;
                        s += @as(i32, cb4_bytes[byte_v & 0xF]) * @as(i32, x_ptr[b]);
                        s += @as(i32, cb4_bytes[(byte_v >> 4) & 0xF]) * @as(i32, x_ptr[4 + b]);
                    }
                    acc_arr[r] += s;
                }
            }
        }

        // --- HI2 v5.0 K-first [wr, 64] & HI2 v6.0/v6.1 SIMD GEMV kernels ---

        inline fn broadcastX4x16(x_ptr: [*]const i8) @Vector(64, i8) {
            const xw = std.mem.readInt(u32, @as(*align(1) const [4]u8, @ptrCast(x_ptr)), .little);
            const v: @Vector(16, u32) = @splat(xw);
            return @bitCast(v);
        }

        inline fn broadcastX4x8(x_ptr: [*]const i8) @Vector(32, i8) {
            const xw = std.mem.readInt(u32, @as(*align(1) const [4]u8, @ptrCast(x_ptr)), .little);
            const v: @Vector(8, u32) = @splat(xw);
            return @bitCast(v);
        }

        inline fn sum4I8(x_ptr: [*]const i8) i32 {
            return @as(i32, x_ptr[0]) + @as(i32, x_ptr[1]) + @as(i32, x_ptr[2]) + @as(i32, x_ptr[3]);
        }

        inline fn lut16From4Bytes(u32_word: u32, bias_u8: u8) @Vector(16, u8) {
            var arr: [16]u8 = @splat(0);
            inline for (0..4) |i| {
                arr[i] = @as(u8, @truncate(u32_word >> @intCast(i * 8))) ^ bias_u8;
            }
            return arr;
        }

        inline fn lut16From8Bytes(pos_w: u32, neg_w: u32, bias_u8: u8) @Vector(16, u8) {
            var arr: [16]u8 = @splat(0);
            inline for (0..4) |i| {
                arr[i] = @as(u8, @truncate(pos_w >> @intCast(i * 8))) ^ bias_u8;
                arr[4 + i] = @as(u8, @truncate(neg_w >> @intCast(i * 8))) ^ bias_u8;
            }
            return arr;
        }

        inline fn lut16FromCb4(cb4: [4]u32, bias_u8: u8) @Vector(16, u8) {
            var arr: [16]u8 = undefined;
            inline for (0..4) |w| {
                inline for (0..4) |b| {
                    arr[w * 4 + b] = @as(u8, @truncate(cb4[w] >> @intCast(b * 8))) ^ bias_u8;
                }
            }
            return arr;
        }

        inline fn rep16To32(lane16: @Vector(16, u8)) @Vector(32, i8) {
            const a: [16]u8 = lane16;
            var out: [32]u8 = undefined;
            out[0..16].* = a;
            out[16..32].* = a;
            return @bitCast(out);
        }

        inline fn rep16To64(lane16: @Vector(16, u8)) @Vector(64, u8) {
            const a: [16]u8 = lane16;
            var out: [64]u8 = undefined;
            out[0..16].* = a;
            out[16..32].* = a;
            out[32..48].* = a;
            out[48..64].* = a;
            return out;
        }

        inline fn avx512DotPackedW(
            acc: @Vector(16, i32),
            w_u8: @Vector(64, u8),
            x_ptr: [*]const i8,
            sum_x_bias: *i32,
        ) @Vector(16, i32) {
            sum_x_bias.* += sum4I8(x_ptr) * 128;
            return avx512Vpdpbusd(acc, w_u8, broadcastX4x16(x_ptr));
        }

        inline fn avx2DotSignedW(
            acc: @Vector(8, i32),
            w_i8: @Vector(32, i8),
            x_ptr: [*]const i8,
        ) @Vector(8, i32) {
            const vx = broadcastX4x8(x_ptr);
            const x_abs = avx2Vpabsb(vx);
            const w_s = avx2Vpsignb(w_i8, vx);
            const prod16 = avx2Vpmaddubsw(x_abs, w_s);
            return acc +% avx2Vpmaddwd(prod16, @splat(1));
        }

        inline fn scalarDotWord(w_word: u32, x_ptr: [*]const i8) i32 {
            var s: i32 = 0;
            inline for (0..4) |b| {
                const wv: i8 = @bitCast(@as(u8, @truncate(w_word >> @intCast(b * 8))));
                s += @as(i32, wv) * @as(i32, x_ptr[b]);
            }
            return s;
        }

        inline fn v5ScalarUnpack2(w: u32, cb2: u32, x_ptr: [*]const i8) i32 {
            var sum: i32 = 0;
            inline for (0..4) |q| {
                const sh: u5 = @intCast(q * 2);
                const sub = (w >> sh) & 0x03030303;
                inline for (0..4) |b| {
                    const code: u5 = @intCast(((sub >> @intCast(b * 8)) & 3) * 8);
                    const wv: i8 = @bitCast(@as(u8, @truncate(cb2 >> code)));
                    sum += @as(i32, wv) * @as(i32, x_ptr[q * 4 + b]);
                }
            }
            return sum;
        }

        inline fn v5ScalarUnpack3(w0: u32, w1: u32, w2: u32, cb3_pos: u32, cb3_neg: u32, x_ptr: [*]const i8) i32 {
            const idxs = [8]u32{
                w0 & 0x07070707,
                (w0 >> 3) & 0x07070707,
                ((w0 >> 6) & 0x03030303) | ((w1 & 0x01010101) << 2),
                (w1 >> 1) & 0x07070707,
                (w1 >> 4) & 0x07070707,
                ((w1 >> 7) & 0x01010101) | ((w2 & 0x03030303) << 1),
                (w2 >> 2) & 0x07070707,
                (w2 >> 5) & 0x07070707,
            };
            var sum: i32 = 0;
            inline for (0..8) |q| {
                inline for (0..4) |b| {
                    const code = (idxs[q] >> @intCast(b * 8)) & 7;
                    const src_w = if ((code & 4) != 0) cb3_neg else cb3_pos;
                    const wv: i8 = @bitCast(@as(u8, @truncate(src_w >> @intCast((code & 3) * 8))));
                    sum += @as(i32, wv) * @as(i32, x_ptr[q * 4 + b]);
                }
            }
            return sum;
        }

        inline fn v5ScalarUnpack4(w: u32, cb4: [4]u32, x_ptr: [*]const i8) i32 {
            var sum: i32 = 0;
            inline for (0..4) |b| {
                const bv = (w >> @intCast(b * 8)) & 0xFF;
                const lo = bv & 0xF;
                const hi = bv >> 4;
                const w_lo: i8 = @bitCast(@as(u8, @truncate(cb4[lo >> 2] >> @intCast((lo & 3) * 8))));
                const w_hi: i8 = @bitCast(@as(u8, @truncate(cb4[hi >> 2] >> @intCast((hi & 3) * 8))));
                sum += @as(i32, w_lo) * @as(i32, x_ptr[b]) + @as(i32, w_hi) * @as(i32, x_ptr[4 + b]);
            }
            return sum;
        }

        fn v5KfirstGrpChunk(
            args: *const codebooks.Hi2V5KFirstGemvArgs,
            grp_codes: [*]const u32,
            nb: u8,
            g_base: usize,
            r_in_grp: usize,
        ) VecI32 {
            const k: usize = args.k_cols;
            const x_i8 = args.x_i8;
            if (comptime (W == 16 and has_avx512_vnni_asm)) {
                var acc: @Vector(16, i32) = @splat(0);
                var sum_x_bias: i32 = 0;
                switch (nb) {
                    2 => {
                        const lut = rep16To64(lut16From4Bytes(args.cb2_i8, 0x80));
                        const nw = k / 16;
                        for (0..nw) |wi| {
                            const w: @Vector(16, u32) = @as(*align(1) const @Vector(16, u32), @ptrCast(grp_codes + wi * 64 + r_in_grp)).*;
                            const m: @Vector(16, u32) = @splat(0x03030303);
                            acc = avx512DotPackedW(acc, avx512Vpshufb(lut, @bitCast(w & m)), x_i8 + wi * 16 + 0, &sum_x_bias);
                            acc = avx512DotPackedW(acc, avx512Vpshufb(lut, @bitCast((w >> @as(@Vector(16, u5), @splat(2))) & m)), x_i8 + wi * 16 + 4, &sum_x_bias);
                            acc = avx512DotPackedW(acc, avx512Vpshufb(lut, @bitCast((w >> @as(@Vector(16, u5), @splat(4))) & m)), x_i8 + wi * 16 + 8, &sum_x_bias);
                            acc = avx512DotPackedW(acc, avx512Vpshufb(lut, @bitCast((w >> @as(@Vector(16, u5), @splat(6))) & m)), x_i8 + wi * 16 + 12, &sum_x_bias);
                        }
                    },
                    3 => {
                        const lut = rep16To64(lut16From8Bytes(args.cb3_pos_i8, args.cb3_neg_i8, 0x80));
                        const ng = k / 32;
                        const m7: @Vector(16, u32) = @splat(0x07070707);
                        const m3: @Vector(16, u32) = @splat(0x03030303);
                        const m1: @Vector(16, u32) = @splat(0x01010101);
                        for (0..ng) |gi| {
                            const base_w = gi * 3;
                            const w0: @Vector(16, u32) = @as(*align(1) const @Vector(16, u32), @ptrCast(grp_codes + (base_w + 0) * 64 + r_in_grp)).*;
                            const w1: @Vector(16, u32) = @as(*align(1) const @Vector(16, u32), @ptrCast(grp_codes + (base_w + 1) * 64 + r_in_grp)).*;
                            const w2: @Vector(16, u32) = @as(*align(1) const @Vector(16, u32), @ptrCast(grp_codes + (base_w + 2) * 64 + r_in_grp)).*;
                            const s0 = w0 & m7;
                            const s1 = (w0 >> @as(@Vector(16, u5), @splat(3))) & m7;
                            const s2 = ((w0 >> @as(@Vector(16, u5), @splat(6))) & m3) | ((w1 & m1) << @as(@Vector(16, u5), @splat(2)));
                            const s3 = (w1 >> @as(@Vector(16, u5), @splat(1))) & m7;
                            const s4 = (w1 >> @as(@Vector(16, u5), @splat(4))) & m7;
                            const s5 = ((w1 >> @as(@Vector(16, u5), @splat(7))) & m1) | ((w2 & m3) << @as(@Vector(16, u5), @splat(1)));
                            const s6 = (w2 >> @as(@Vector(16, u5), @splat(2))) & m7;
                            const s7 = (w2 >> @as(@Vector(16, u5), @splat(5))) & m7;
                            const idxs = [8]@Vector(16, u32){ s0, s1, s2, s3, s4, s5, s6, s7 };
                            inline for (0..8) |q| {
                                acc = avx512DotPackedW(acc, avx512Vpshufb(lut, @bitCast(idxs[q])), x_i8 + gi * 32 + q * 4, &sum_x_bias);
                            }
                        }
                    },
                    4 => {
                        const lut = rep16To64(lut16FromCb4(args.cb4_i8, 0x80));
                        const nw = k / 8;
                        const m: @Vector(16, u32) = @splat(0x0F0F0F0F);
                        for (0..nw) |wi| {
                            const w: @Vector(16, u32) = @as(*align(1) const @Vector(16, u32), @ptrCast(grp_codes + wi * 64 + r_in_grp)).*;
                            acc = avx512DotPackedW(acc, avx512Vpshufb(lut, @bitCast(w & m)), x_i8 + wi * 8 + 0, &sum_x_bias);
                            acc = avx512DotPackedW(acc, avx512Vpshufb(lut, @bitCast((w >> @as(@Vector(16, u5), @splat(4))) & m)), x_i8 + wi * 8 + 4, &sum_x_bias);
                        }
                    },
                    8 => {
                        const nw = k / 4;
                        const bias: @Vector(64, u8) = @splat(0x80);
                        for (0..nw) |wi| {
                            const w: @Vector(64, u8) = @bitCast(@as(*align(1) const @Vector(16, u32), @ptrCast(grp_codes + wi * 64 + r_in_grp)).*);
                            acc = avx512DotPackedW(acc, w ^ bias, x_i8 + wi * 4, &sum_x_bias);
                        }
                    },
                    else => {},
                }
                _ = g_base;
                return acc -% @as(@Vector(16, i32), @splat(sum_x_bias));
            } else if (comptime (W == 8 and has_avx2_asm)) {
                var acc: @Vector(8, i32) = @splat(0);
                switch (nb) {
                    2 => {
                        const lut = rep16To32(lut16From4Bytes(args.cb2_i8, 0));
                        const nw = k / 16;
                        const m: @Vector(8, u32) = @splat(0x03030303);
                        for (0..nw) |wi| {
                            const w: @Vector(8, u32) = @as(*align(1) const @Vector(8, u32), @ptrCast(grp_codes + wi * 64 + r_in_grp)).*;
                            acc = avx2DotSignedW(acc, avx2Vpshufb(lut, @bitCast(w & m)), x_i8 + wi * 16 + 0);
                            acc = avx2DotSignedW(acc, avx2Vpshufb(lut, @bitCast((w >> @as(@Vector(8, u5), @splat(2))) & m)), x_i8 + wi * 16 + 4);
                            acc = avx2DotSignedW(acc, avx2Vpshufb(lut, @bitCast((w >> @as(@Vector(8, u5), @splat(4))) & m)), x_i8 + wi * 16 + 8);
                            acc = avx2DotSignedW(acc, avx2Vpshufb(lut, @bitCast((w >> @as(@Vector(8, u5), @splat(6))) & m)), x_i8 + wi * 16 + 12);
                        }
                    },
                    3 => {
                        const lut = rep16To32(lut16From8Bytes(args.cb3_pos_i8, args.cb3_neg_i8, 0));
                        const ng = k / 32;
                        const m7: @Vector(8, u32) = @splat(0x07070707);
                        const m3: @Vector(8, u32) = @splat(0x03030303);
                        const m1: @Vector(8, u32) = @splat(0x01010101);
                        for (0..ng) |gi| {
                            const base_w = gi * 3;
                            const w0: @Vector(8, u32) = @as(*align(1) const @Vector(8, u32), @ptrCast(grp_codes + (base_w + 0) * 64 + r_in_grp)).*;
                            const w1: @Vector(8, u32) = @as(*align(1) const @Vector(8, u32), @ptrCast(grp_codes + (base_w + 1) * 64 + r_in_grp)).*;
                            const w2: @Vector(8, u32) = @as(*align(1) const @Vector(8, u32), @ptrCast(grp_codes + (base_w + 2) * 64 + r_in_grp)).*;
                            const s0 = w0 & m7;
                            const s1 = (w0 >> @as(@Vector(8, u5), @splat(3))) & m7;
                            const s2 = ((w0 >> @as(@Vector(8, u5), @splat(6))) & m3) | ((w1 & m1) << @as(@Vector(8, u5), @splat(2)));
                            const s3 = (w1 >> @as(@Vector(8, u5), @splat(1))) & m7;
                            const s4 = (w1 >> @as(@Vector(8, u5), @splat(4))) & m7;
                            const s5 = ((w1 >> @as(@Vector(8, u5), @splat(7))) & m1) | ((w2 & m3) << @as(@Vector(8, u5), @splat(1)));
                            const s6 = (w2 >> @as(@Vector(8, u5), @splat(2))) & m7;
                            const s7 = (w2 >> @as(@Vector(8, u5), @splat(5))) & m7;
                            const idxs = [8]@Vector(8, u32){ s0, s1, s2, s3, s4, s5, s6, s7 };
                            inline for (0..8) |q| {
                                acc = avx2DotSignedW(acc, avx2Vpshufb(lut, @bitCast(idxs[q])), x_i8 + gi * 32 + q * 4);
                            }
                        }
                    },
                    4 => {
                        const lut = rep16To32(lut16FromCb4(args.cb4_i8, 0));
                        const nw = k / 8;
                        const m: @Vector(8, u32) = @splat(0x0F0F0F0F);
                        for (0..nw) |wi| {
                            const w: @Vector(8, u32) = @as(*align(1) const @Vector(8, u32), @ptrCast(grp_codes + wi * 64 + r_in_grp)).*;
                            acc = avx2DotSignedW(acc, avx2Vpshufb(lut, @bitCast(w & m)), x_i8 + wi * 8 + 0);
                            acc = avx2DotSignedW(acc, avx2Vpshufb(lut, @bitCast((w >> @as(@Vector(8, u5), @splat(4))) & m)), x_i8 + wi * 8 + 4);
                        }
                    },
                    8 => {
                        const nw = k / 4;
                        for (0..nw) |wi| {
                            const w: @Vector(32, i8) = @bitCast(@as(*align(1) const @Vector(8, u32), @ptrCast(grp_codes + wi * 64 + r_in_grp)).*);
                            acc = avx2DotSignedW(acc, w, x_i8 + wi * 4);
                        }
                    },
                    else => {},
                }
                return acc;
            } else {
                var acc_arr: [W]i32 = @splat(0);
                for (0..W) |lane| {
                    const rr = r_in_grp + lane;
                    switch (nb) {
                        2 => for (0..(k / 16)) |wi| {
                            acc_arr[lane] += v5ScalarUnpack2(grp_codes[wi * 64 + rr], args.cb2_i8, x_i8 + wi * 16);
                        },
                        3 => for (0..(k / 32)) |gi| {
                            const b = gi * 3;
                            acc_arr[lane] += v5ScalarUnpack3(
                                grp_codes[(b + 0) * 64 + rr],
                                grp_codes[(b + 1) * 64 + rr],
                                grp_codes[(b + 2) * 64 + rr],
                                args.cb3_pos_i8,
                                args.cb3_neg_i8,
                                x_i8 + gi * 32,
                            );
                        },
                        4 => for (0..(k / 8)) |wi| {
                            acc_arr[lane] += v5ScalarUnpack4(grp_codes[wi * 64 + rr], args.cb4_i8, x_i8 + wi * 8);
                        },
                        8 => for (0..(k / 4)) |wi| {
                            acc_arr[lane] += scalarDotWord(grp_codes[wi * 64 + rr], x_i8 + wi * 4);
                        },
                        else => {},
                    }
                }
                return acc_arr;
            }
        }

        pub fn hi2_v5_kfirst_gemv_i8_rows(
            x_i8: [*]const i8,
            x_scale: f32,
            codes: [*]const u32,
            block_off: [*]const u32,
            block_nbits: [*]const u8,
            row_scale: [*]const f32,
            cb4_i8: *const [4]u32,
            cb3_pos: u32,
            cb3_neg: u32,
            cb2_i8: u32,
            out_f32: ?[*]f32,
            out_f16: ?[*]u16,
            r_total: usize,
            k_cols: usize,
            blk_begin: usize,
            blk_end: usize,
        ) callconv(.c) void {
            if (blk_begin >= blk_end) return;
            const cb4_bytes: *const [16]i8 = @ptrCast(cb4_i8);
            const has_avx2 = comptime (W >= 8 and has_avx2_asm);
            const has_avx512 = comptime (W == 16 and has_avx512_vnni_asm);
            const cb4_has_min_i8 = blk_cb: {
                var has_min = false;
                inline for (0..16) |ci| {
                    if (cb4_bytes[ci] == -128) has_min = true;
                }
                break :blk_cb has_min;
            };

            var g: usize = blk_begin;
            while (g < blk_end) : (g += 1) {
                const r_base = g * 64;
                if (r_base >= r_total) break;
                const r_count = @min(@as(usize, 64), r_total - r_base);
                const nb = block_nbits[g];
                const w_blk = codes + block_off[g];
                var acc_arr: [64]i32 = @splat(0);

                if (nb == 4 and r_count == 64) {
                    const nw = k_cols >> 3;
                    if (comptime has_avx512) {
                        var cb_u8: [16]u8 = undefined;
                        inline for (0..16) |ci| {
                            cb_u8[ci] = @as(u8, @bitCast(cb4_bytes[ci])) ^ 0x80;
                        }
                        const lut64: @Vector(64, u8) = repeat16Vec(u8, 4, cb_u8);
                        const mask_lo: @Vector(64, u8) = @splat(0x0F);
                        const sh_hi: @Vector(64, u8) = @splat(4);
                        var acc_v: [4]@Vector(16, i32) = @splat(@splat(0));
                        var x_sum: i32 = 0;

                        for (0..nw) |wi| {
                            const x_ptr = x_i8 + wi * 8;
                            inline for (0..8) |xi| x_sum += @as(i32, x_ptr[xi]);
                            const xm0 = std.mem.readInt(i32, @ptrCast(x_ptr), .little);
                            const xm1 = std.mem.readInt(i32, @ptrCast(x_ptr + 4), .little);
                            const xv0: @Vector(64, i8) = @bitCast(@as(@Vector(16, i32), @splat(xm0)));
                            const xv1: @Vector(64, i8) = @bitCast(@as(@Vector(16, i32), @splat(xm1)));
                            const row_p = w_blk + wi * 64;
                            inline for (0..4) |ci| {
                                const wv = @as(*align(1) const @Vector(64, u8), @ptrCast(row_p + ci * 16)).*;
                                const w_lo = avx512Vpshufb(lut64, wv & mask_lo);
                                const w_hi = avx512Vpshufb(lut64, (wv >> sh_hi) & mask_lo);
                                acc_v[ci] = avx512Vpdpbusd(acc_v[ci], w_lo, xv0);
                                acc_v[ci] = avx512Vpdpbusd(acc_v[ci], w_hi, xv1);
                            }
                        }
                        const bias: @Vector(16, i32) = @splat(x_sum * 128);
                        inline for (0..4) |ci| {
                            const sub = acc_v[ci] - bias;
                            acc_arr[ci * 16 ..][0..16].* = sub;
                        }
                    } else if (comptime has_avx2) {
                        // vpsignb(-128, x < 0) keeps -128 in i8; fall back to scalar if codebook contains -128.
                        if (cb4_has_min_i8) {
                            accumBlock4Scalar(nw, 64, w_blk, x_i8, cb4_bytes, &acc_arr);
                        } else {
                            const lut32: @Vector(32, i8) = repeat16Vec(i8, 2, cb4_bytes.*);
                            const ones16: @Vector(16, i16) = @splat(1);
                            const mask_lo: @Vector(32, u8) = @splat(0x0F);
                            const sh_hi: @Vector(32, u8) = @splat(4);
                            var acc_v: [8]@Vector(8, i32) = @splat(@splat(0));

                            for (0..nw) |wi| {
                                const x_ptr = x_i8 + wi * 8;
                                const xm0 = std.mem.readInt(i32, @ptrCast(x_ptr), .little);
                                const xm1 = std.mem.readInt(i32, @ptrCast(x_ptr + 4), .little);
                                const xv0: @Vector(32, i8) = @bitCast(@as(@Vector(8, i32), @splat(xm0)));
                                const xv1: @Vector(32, i8) = @bitCast(@as(@Vector(8, i32), @splat(xm1)));
                                const ax0 = avx2Vpabsb(xv0);
                                const ax1 = avx2Vpabsb(xv1);
                                const row_p = w_blk + wi * 64;
                                inline for (0..8) |ci| {
                                    const wv = @as(*align(1) const @Vector(32, u8), @ptrCast(row_p + ci * 8)).*;
                                    const w_lo = avx2Vpshufb(lut32, wv & mask_lo);
                                    const w_hi = avx2Vpshufb(lut32, (wv >> sh_hi) & mask_lo);
                                    acc_v[ci] += avx2Vpmaddwd(avx2Vpmaddubsw(ax0, avx2Vpsignb(w_lo, xv0)), ones16);
                                    acc_v[ci] += avx2Vpmaddwd(avx2Vpmaddubsw(ax1, avx2Vpsignb(w_hi, xv1)), ones16);
                                }
                            }
                            inline for (0..8) |ci| {
                                acc_arr[ci * 8 ..][0..8].* = acc_v[ci];
                            }
                        }
                    } else {
                        accumBlock4Scalar(nw, 64, w_blk, x_i8, cb4_bytes, &acc_arr);
                    }
                } else if (nb == 4) {
                    const nw = k_cols >> 3;
                    accumBlock4Scalar(nw, r_count, w_blk, x_i8, cb4_bytes, &acc_arr);
                } else if (nb == 8) {
                    const nw = k_cols >> 2;
                    for (0..nw) |wi| {
                        const x_ptr = x_i8 + wi * 4;
                        const row_p = w_blk + wi * 64;
                        for (0..r_count) |r| {
                            acc_arr[r] += dotU32I8(row_p[r], x_ptr);
                        }
                    }
                } else if (nb == 3) {
                    const ng = k_cols >> 5;
                    for (0..ng) |gi| {
                        const x_ptr = x_i8 + gi * 32;
                        const row_p0 = w_blk + (gi * 3) * 64;
                        const row_p1 = w_blk + (gi * 3 + 1) * 64;
                        const row_p2 = w_blk + (gi * 3 + 2) * 64;
                        for (0..r_count) |r| {
                            acc_arr[r] += unpackI3Dot8(row_p0[r], row_p1[r], row_p2[r], cb3_pos, cb3_neg, x_ptr);
                        }
                    }
                } else {
                    const nw = k_cols >> 4;
                    for (0..nw) |wi| {
                        const x_ptr = x_i8 + wi * 16;
                        const row_p = w_blk + wi * 64;
                        for (0..r_count) |r| {
                            const w = row_p[r];
                            var s: i32 = 0;
                            inline for (0..4) |qi| {
                                const shift = qi * 2;
                                inline for (0..4) |b| {
                                    const code = ((w >> @intCast(shift)) >> @intCast(b * 8)) & 3;
                                    s += @as(i32, lookupByteLut(cb2_i8, code)) * @as(i32, x_ptr[qi * 4 + b]);
                                }
                            }
                            acc_arr[r] += s;
                        }
                    }
                }

                // Store scaled outputs.
                const rs_p = row_scale + r_base;
                if (out_f32) |o32| {
                    var r: usize = 0;
                    while (r + W <= r_count) : (r += W) {
                        const va: VecF32 = @floatFromInt(@as(@Vector(W, i32), acc_arr[r..][0..W].*));
                        const vrs = loadF32(rs_p + r);
                        const vsc: VecF32 = @splat(x_scale);
                        storeF32(o32 + r_base + r, va * (vrs * vsc));
                    }
                    while (r < r_count) : (r += 1) {
                        o32[r_base + r] = @as(f32, @floatFromInt(acc_arr[r])) * (rs_p[r] * x_scale);
                    }
                }
                if (out_f16) |o16| {
                    var r: usize = 0;
                    while (r + W <= r_count) : (r += W) {
                        const va: VecF32 = @floatFromInt(@as(@Vector(W, i32), acc_arr[r..][0..W].*));
                        const vrs = loadF32(rs_p + r);
                        const vsc: VecF32 = @splat(x_scale);
                        storeF32AsF16(o16 + r_base + r, va * (vrs * vsc));
                    }
                    while (r < r_count) : (r += 1) {
                        o16[r_base + r] = f32ToF16Bits(@as(f32, @floatFromInt(acc_arr[r])) * (rs_p[r] * x_scale));
                    }
                }
            }
        }

        pub fn hi2_v5_kfirst_row_gemv_i8_rows(
            args: *const codebooks.Hi2V5KFirstGemvArgs,
            row_start: usize,
            row_end: usize,
        ) callconv(.c) void {
            if (row_start >= row_end or row_start >= args.r_total) return;
            const r_end = @min(row_end, @as(usize, args.r_total));
            const g_start = row_start / 64;
            const g_end = (r_end + 63) / 64;
            const vx_scale: VecF32 = @splat(args.x_scale);

            for (g_start..g_end) |g| {
                const g_base = g * 64;
                const grp_lo = @max(row_start, g_base) - g_base;
                const grp_hi = @min(r_end, g_base + 64) - g_base;
                const grp_codes = args.codes + args.block_off[g];
                const nb = args.block_nbits[g];

                var r = grp_lo;
                while (r + W <= grp_hi) : (r += W) {
                    const acc = v5KfirstGrpChunk(args, grp_codes, nb, g_base, r);
                    const acc_f: VecF32 = @floatFromInt(acc);
                    const rs_v = loadF32(args.row_scale + g_base + r);
                    const scaled = @mulAdd(VecF32, acc_f, rs_v * vx_scale, @as(VecF32, @splat(0.0)));
                    storeF32(args.out_f32 + g_base + r, scaled);
                }
                if (r < grp_hi) {
                    var tmp_out: [W]f32 = undefined;
                    const acc = v5KfirstGrpChunk(args, grp_codes, nb, g_base, r);
                    const acc_f: VecF32 = @floatFromInt(acc);
                    const zero_v: VecF32 = @splat(0.0);
                    const scaled = @mulAdd(VecF32, acc_f, vx_scale, zero_v);
                    tmp_out = scaled;
                    for (r..grp_hi) |rr| {
                        const lane = rr - r;
                        args.out_f32[g_base + rr] = tmp_out[lane] * args.row_scale[g_base + rr];
                    }
                }
            }
        }

        fn unpackCb3Slice(words: [2]u32) [8]i8 {
            var out: [8]i8 = undefined;
            inline for (0..4) |i| {
                out[i] = @bitCast(@as(u8, @truncate(words[0] >> @intCast(i * 8))));
                out[4 + i] = @bitCast(@as(u8, @truncate(words[1] >> @intCast(i * 8))));
            }
            return out;
        }

        /// Transposes a 16x16 i8 tile [row][col] into 4 chunks of [16_rows]u32 along K (col 0..3, 4..7, 8..11, 12..15).
        inline fn transpose16x16K4(tile: *const [256]i8) [4][16]u32 {
            var cols: [4][16]u32 = undefined;
            inline for (0..16) |r| {
                const row_ptr: [*]const u32 = @ptrCast(@alignCast(&tile[r * 16]));
                cols[0][r] = row_ptr[0];
                cols[1][r] = row_ptr[1];
                cols[2][r] = row_ptr[2];
                cols[3][r] = row_ptr[3];
            }
            return cols;
        }

        pub fn hi2_v6_gemv_i8_rows(
            args: *const codebooks.Hi2V6GemvArgs,
            row_start: usize,
            row_end: usize,
        ) callconv(.c) void {
            if (row_start >= row_end or row_start >= args.r_total) return;
            const r_end = @min(row_end, @as(usize, args.r_total));
            const n_rt: usize = args.r_total / 16;
            const n_kt: usize = args.k_cols / 16;
            const rt_start: usize = row_start / 16;
            const rt_end: usize = @min(n_rt, (r_end + 15) / 16);

            const has_cb3 = (args.flags & 2) != 0;
            const apply_rs = (args.flags & 8) != 0;
            const has_blk_scale = (args.flags & 16) != 0 and args.blk_scale != null and args.blk_k > 0;
            const blk_kt_n: usize = if (has_blk_scale) @as(usize, args.blk_k) / 16 else n_kt;
            const n_blks: usize = if (has_blk_scale) (n_kt / blk_kt_n) else 1;
            const cb3_a: ?[8]i8 = if (has_cb3) unpackCb3Slice(args.cb3_a_words) else null;
            const cb3_b: ?[8]i8 = if (has_cb3) unpackCb3Slice(args.cb3_b_words) else null;

            const is_soa = (args.flags & 1) != 0 and args.uniform_cid >= 0;
            const vx_scale: VecF32 = @splat(args.x_scale);

            for (rt_start..rt_end) |rt| {
                const r_base = rt * 16;
                var row_acc: [16 / W]VecF32 = @splat(@splat(0.0));

                for (0..n_blks) |blk_idx| {
                    var blk_i32: [16]i32 = @splat(0);
                    var sum_x_bias: i32 = 0;

                    for (0..blk_kt_n) |bk| {
                        const kt = blk_idx * blk_kt_n + bk;
                        const tile_idx = rt * n_kt + kt;
                        const cid: u8 = if (is_soa) @intCast(args.uniform_cid) else args.tile_cid.?[tile_idx];
                        const spec = codebooks.CODES_V6[cid];
                        var tile_words: [64]u32 = undefined;
                        if (is_soa) {
                            const nw: usize = args.n_words;
                            for (0..nw) |wi| {
                                tile_words[wi] = args.codes[(rt * nw + wi) * n_kt + kt];
                            }
                        } else {
                            const off = args.tile_off.?[tile_idx];
                            const end_off = args.tile_off.?[tile_idx + 1];
                            const nw: usize = @min(@as(usize, spec.n_words), end_off - off);
                            for (0..nw) |wi| {
                                tile_words[wi] = args.codes[off + wi];
                            }
                        }

                        var tile_i8: [256]i8 align(16) = undefined;
                        codebooks.decodeTileV6Core(cid, tile_words[0..spec.n_words], cb3_a, cb3_b, false, &tile_i8) catch unreachable;
                        const x_tile = args.x_i8 + kt * 16;

                        if (comptime (W == 16 and has_avx512_vnni_asm)) {
                            const k4 = transpose16x16K4(&tile_i8);
                            var acc16: @Vector(16, i32) = blk_i32;
                            const bias: @Vector(64, u8) = @splat(0x80);
                            inline for (0..4) |kc| {
                                const w_bytes: @Vector(64, u8) = @bitCast(@as(@Vector(16, u32), k4[kc]));
                                acc16 = avx512DotPackedW(acc16, w_bytes ^ bias, x_tile + kc * 4, &sum_x_bias);
                            }
                            blk_i32 = acc16;
                        } else if (comptime (W >= 8 and has_avx2_asm)) {
                            const k4 = transpose16x16K4(&tile_i8);
                            var acc_lo: @Vector(8, i32) = blk_i32[0..8].*;
                            var acc_hi: @Vector(8, i32) = blk_i32[8..16].*;
                            inline for (0..4) |kc| {
                                const w_lo: @Vector(32, i8) = @bitCast(@as(@Vector(8, u32), k4[kc][0..8].*));
                                const w_hi: @Vector(32, i8) = @bitCast(@as(@Vector(8, u32), k4[kc][8..16].*));
                                acc_lo = avx2DotSignedW(acc_lo, w_lo, x_tile + kc * 4);
                                acc_hi = avx2DotSignedW(acc_hi, w_hi, x_tile + kc * 4);
                            }
                            blk_i32[0..8].* = acc_lo;
                            blk_i32[8..16].* = acc_hi;
                        } else {
                            for (0..16) |r| {
                                const rp: [*]const u32 = @ptrCast(@alignCast(&tile_i8[r * 16]));
                                inline for (0..4) |kc| {
                                    blk_i32[r] += scalarDotWord(rp[kc], x_tile + kc * 4);
                                }
                            }
                        }
                    }

                    if (comptime (W == 16 and has_avx512_vnni_asm)) {
                        var v16: @Vector(16, i32) = blk_i32;
                        v16 -%= @as(@Vector(16, i32), @splat(sum_x_bias));
                        blk_i32 = v16;
                    }

                    inline for (0..(16 / W)) |c| {
                        const vi: @Vector(W, i32) = blk_i32[c * W ..][0..W].*;
                        const vf: VecF32 = @floatFromInt(vi);
                        var bsc: VecF32 = @splat(1.0);
                        if (has_blk_scale) {
                            var bs_arr: [W]f32 = undefined;
                            inline for (0..W) |lane| {
                                bs_arr[lane] = f16BitsToF32(args.blk_scale.?[(r_base + c * W + lane) * n_blks + blk_idx]);
                            }
                            bsc = bs_arr;
                        }
                        row_acc[c] = @mulAdd(VecF32, vf, bsc, row_acc[c]);
                    }
                }

                inline for (0..(16 / W)) |c| {
                    var out_v = row_acc[c] * vx_scale;
                    if (apply_rs) {
                        out_v *= loadF32(args.row_scale + r_base + c * W);
                    }
                    if (r_base + c * W >= row_start and r_base + (c + 1) * W <= r_end) {
                        storeF32(args.out_f32 + r_base + c * W, out_v);
                    } else {
                        const tmp: [W]f32 = out_v;
                        for (0..W) |lane| {
                            const rr = r_base + c * W + lane;
                            if (rr >= row_start and rr < r_end) args.out_f32[rr] = tmp[lane];
                        }
                    }
                }
            }
        }
    };
}

/// Build an in-tree `KernelVTable` for vector width `W`.
pub fn makeVtable(comptime W: comptime_int) KernelVTable {
    const I = Impl(W);
    return .{
        .dot_f16_f32 = I.dot_f16_f32,
        .dot_f32_f16 = I.dot_f32_f16,
        .dot_f32_f32 = I.dot_f32_f32,
        .axpy_f32 = I.axpy_f32,
        .axpy_f16_to_f32 = I.axpy_f16_to_f32,
        .gemm_f16_row_range = I.gemm_f16_row_range,
        .gemm_f32_f16w_row_range = I.gemm_f32_f16w_row_range,
        .w8a16_gemm_row_range = I.w8a16_gemm_row_range,
        .rmsnorm_f16_row = I.rmsnorm_f16_row,
        .layernorm_f16_row = I.layernorm_f16_row,
        .layernorm_f32_row = I.layernorm_f32_row,
        .swiglu_f16 = I.swiglu_f16,
        .swiglu_f32 = I.swiglu_f32,
        .swiglu_softcap_f16 = I.swiglu_softcap_f16,
        .add_f16 = I.add_f16,
        .fwht128_f32 = I.fwht128_f32,
        .hi2_v4_gemv_rows = I.hi2_v4_gemv_rows,
        .hi2_v5_gemv_i8_rows = I.hi2_v5_gemv_i8_rows,
        .hi2_v5_kfirst_gemv_i8_rows = I.hi2_v5_kfirst_gemv_i8_rows,
        .hi2_v5_kfirst_row_gemv_i8_rows = I.hi2_v5_kfirst_row_gemv_i8_rows,
        .hi2_v6_gemv_i8_rows = I.hi2_v6_gemv_i8_rows,
    };
}

/// Export all C-ABI kernel symbols `hix2_cpu_<name><suffix>` for target object compilation.
pub fn exportAll(comptime suffix: []const u8, comptime W: comptime_int) void {
    const I = Impl(W);
    inline for (@typeInfo(KernelVTable).@"struct".field_names) |fname| {
        const fn_val = @field(I, fname);
        @export(&fn_val, .{ .name = "hix2_cpu_" ++ fname ++ suffix });
    }
}
