// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
//! Two-pass FITQ 2.0 prefill GEMM planner:
//!   Pass 1: `hix2_fitq2_<code|v4_lo|v4_hi>_decode_to_i8` decodes input-major
//!           tiles once into contiguous signed `int8_t[ns, K]` (pre-XORed for
//!           `fq5`, `fq5p5`, and `fq6`).
//!   Pass 2: `hix2_fitq2_i8_gemm_a8_bm64_bn128{,_splitk}` runs a pure signed
//!           `int8 x int8` `sdot4`/`WMMA_i8` GEMM with runtime `shift_c`,
//!           `unit`, `eff_scale_va`, and optional fused `unrot128`.

const std = @import("std");
const abi = @import("abi");

pub const DEFAULT_MIN_M: u32 = 1024;
pub const METAL_NAX_MIN_M: u32 = 32;
pub const METAL_NAX_BM64_MIN_M: u32 = 64;
pub const MAX_SPLIT_K: u32 = 8;
pub const TARGET_MIN_CTAS: u32 = 48;

pub fn minCodeForArch(has_wmma_i8: bool) u32 {
    return if (has_wmma_i8) abi.HIX2_FITQ_CODE_FQ3 else abi.HIX2_FITQ_CODE_FQ5;
}

pub const PlanInput = struct {
    enabled: bool = true,
    min_m: u32 = DEFAULT_MIN_M,
    min_code: u32 = abi.HIX2_FITQ_CODE_FQ5,
    m_tokens: u32,
    r_total: u32,
    k_total: u32,
    out_stride: u32,
    code: u32,
    rot_out: u32,
    apply_unrot: bool,
    unit_bits: u32,
    eff_scale_va: u64,
    out_signs_va: u64,
    scratch_bytes: u64,
    /// Opt-in for `planMetalTwoPass` callers that implement row chunking (`r0`/`ns` loop).
    /// Defaults to `false` so unchunked Metal callers fail closed to `null` instead of overflowing scratch.
    allow_chunk: bool = false,
};

pub const TwoPassPlan = struct {
    r_total: u32,
    k_total: u32,
    n_kt: u32,
    n_chunk: u32,
    split_k: u32,
    shift_c: f32,
    unit: f32,
    fuse_unrot: bool,
    w_i8_bytes: u64,
    partial_off_bytes: u64,
    partial_bytes: u64,
    total_scratch_bytes: u64,

    pub fn canFuseUnrot(self: TwoPassPlan) bool {
        return self.split_k == 1 and self.fuse_unrot;
    }
};

pub fn alignUp256(v: u64) u64 {
    return (v + 255) & ~@as(u64, 255);
}

pub fn divCeilU32(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Exact `kShiftC` matching `Fitq2CodeMeta<CodeId>::kShiftC` in `hix2_kir_fitq2.h`.
/// Returns `null` for `v2_plain8` (skipped) and non-FITQ-2.0 codes.
pub fn shiftCForCode(code: u32) ?f32 {
    return switch (code) {
        abi.HIX2_FITQ_CODE_FQ0P5 => -384.0 / 256.0,
        abi.HIX2_FITQ_CODE_FQ0P75 => -256.0 / 256.0,
        abi.HIX2_FITQ_CODE_FQ1 => -1920.0 / 256.0,
        abi.HIX2_FITQ_CODE_FQ1P25 => -3840.0 / 256.0,
        abi.HIX2_FITQ_CODE_FQ1P5 => -3840.0 / 256.0,
        abi.HIX2_FITQ_CODE_FQ1P75 => -3840.0 / 256.0,
        abi.HIX2_FITQ_CODE_FQ2 => -5760.0 / 256.0,
        abi.HIX2_FITQ_CODE_FQ2P5 => -5760.0 / 256.0,
        abi.HIX2_FITQ_CODE_FQ3 => -4864.0 / 256.0,
        abi.HIX2_FITQ_CODE_FQ3P5 => -5376.0 / 256.0,
        abi.HIX2_FITQ_CODE_FQ4 => -7296.0 / 256.0,
        abi.HIX2_FITQ_CODE_FQ4P5 => -7296.0 / 256.0,
        abi.HIX2_FITQ_CODE_FQ5 => (32768.0 - 29312.0) / 256.0,
        abi.HIX2_FITQ_CODE_FQ5P5 => (32768.0 - 24960.0) / 256.0,
        abi.HIX2_FITQ_CODE_FQ6 => (32768.0 - 30720.0) / 256.0,
        else => null,
    };
}

pub fn planTwoPass(in: PlanInput) ?TwoPassPlan {
    if (!in.enabled) return null;
    const threshold = @max(@as(u32, 1), in.min_m);
    if (in.m_tokens < threshold) return null;
    if (in.m_tokens == 0 or in.r_total == 0 or in.k_total == 0) return null;
    if ((in.r_total & 15) != 0 or (in.k_total & 15) != 0) return null;
    if (in.eff_scale_va == 0) return null;

    // Skip v2_plain8 (already contiguous u8 in memory), non-FITQ-2.0, and codes below arch crossover.
    if (in.code < in.min_code) return null;
    const shift_c = shiftCForCode(in.code) orelse return null;
    const unit: f32 = @bitCast(in.unit_bits);

    const k64 = @as(u64, in.k_total);
    const full_w_bytes = alignUp256(@as(u64, in.r_total) * k64);
    var n_chunk: u32 = in.r_total;
    if (full_w_bytes > in.scratch_bytes) {
        const max_fit_rows: u32 = @intCast(@min(@as(u64, in.r_total), in.scratch_bytes / k64));
        const aligned_rows = (max_fit_rows / 128) * 128;
        if (aligned_rows == 0) return null;
        n_chunk = aligned_rows;
        if (alignUp256(@as(u64, n_chunk) * k64) > in.scratch_bytes) {
            if (n_chunk <= 128) return null;
            n_chunk -= 128;
        }
    }

    const w_i8_bytes = alignUp256(@as(u64, n_chunk) * k64);
    if (w_i8_bytes > in.scratch_bytes) return null;

    const rem_bytes = in.scratch_bytes - w_i8_bytes;
    const tiles_m = divCeilU32(in.m_tokens, 64);
    const tiles_n = divCeilU32(n_chunk, 128);
    const base_ctas = tiles_m * tiles_n;
    const n_k128 = in.k_total / 128;

    var split_k: u32 = 1;
    if (base_ctas > 0 and base_ctas < TARGET_MIN_CTAS and n_k128 >= 4 and rem_bytes > 0) {
        const desired_sk = @min(MAX_SPLIT_K, @min(n_k128 / 2, divCeilU32(TARGET_MIN_CTAS, base_ctas)));
        const bytes_per_sk = @as(u64, in.m_tokens) * @as(u64, n_chunk) * 4;
        if (bytes_per_sk > 0) {
            const fit_sk: u32 = @intCast(@min(@as(u64, MAX_SPLIT_K), rem_bytes / bytes_per_sk));
            if (fit_sk >= 2 and desired_sk >= 2) {
                split_k = @min(desired_sk, fit_sk);
            }
        }
    }

    const partial_bytes: u64 = if (split_k > 1)
        @as(u64, split_k) * @as(u64, in.m_tokens) * @as(u64, n_chunk) * 4
    else
        0;

    // Require out_stride == r_total (or chunked multiple of 128) and rot_out == 128 for fused unrot128.
    const fuse_unrot = in.apply_unrot and in.rot_out == 128 and
        (in.r_total & 127) == 0 and (in.out_stride & 3) == 0;

    return .{
        .r_total = in.r_total,
        .k_total = in.k_total,
        .n_kt = in.k_total / 16,
        .n_chunk = n_chunk,
        .split_k = split_k,
        .shift_c = shift_c,
        .unit = unit,
        .fuse_unrot = fuse_unrot,
        .w_i8_bytes = w_i8_bytes,
        .partial_off_bytes = w_i8_bytes,
        .partial_bytes = partial_bytes,
        .total_scratch_bytes = w_i8_bytes + partial_bytes,
    };
}

pub fn chunkRowCount(plan: TwoPassPlan, r0: u32) u32 {
    return @min(plan.n_chunk, plan.r_total - r0);
}

pub fn effScaleVa(base_va: u64, r0: u32) u64 {
    if (base_va == 0) return 0;
    return base_va + @as(u64, r0) * 4;
}

pub fn outSignsVa(base_va: u64, r0: u32) u64 {
    if (base_va == 0) return 0;
    return base_va + @as(u64, r0 >> 5) * 4;
}

pub fn outVaOffset(base_va: u64, r0: u32, out_f32: bool) u64 {
    const elem_bytes: u64 = if (out_f32) 4 else 2;
    return base_va + @as(u64, r0) * elem_bytes;
}

pub fn decodeGridX(ns: u32, n_kt: u32) u32 {
    const n_rt = divCeilU32(ns, 16);
    return divCeilU32(n_rt * n_kt, 16);
}

pub fn gemmGridX(m_tokens: u32) u32 {
    return divCeilU32(m_tokens, 64);
}

pub fn gemmGridY(ns: u32) u32 {
    return divCeilU32(ns, 128);
}

/// Plans Metal 4 NAX two-pass (`decode_to_i8` -> `pf_nax_i8_bm{32,64}_bn128`).
/// Chunks rows in multiples of 128 when `alignUp256(r_total * K) > scratch_bytes`.
pub fn planMetalTwoPass(in: PlanInput) ?TwoPassPlan {
    if (!in.enabled) return null;
    const threshold = @max(@as(u32, 1), in.min_m);
    if (in.m_tokens < threshold) return null;
    if (in.m_tokens == 0 or in.r_total == 0 or in.k_total == 0) return null;
    if ((in.r_total & 15) != 0 or (in.k_total & 127) != 0) return null;
    if (in.eff_scale_va == 0) return null;
    if (in.code < in.min_code) return null;
    const shift_c = shiftCForCode(in.code) orelse return null;
    const unit: f32 = @bitCast(in.unit_bits);

    const k64 = @as(u64, in.k_total);
    const full_w_bytes = alignUp256(@as(u64, in.r_total) * k64);
    var n_chunk: u32 = in.r_total;
    if (full_w_bytes > in.scratch_bytes) {
        if (!in.allow_chunk) return null;
        const max_fit_rows: u32 = @intCast(@min(@as(u64, in.r_total), in.scratch_bytes / k64));
        const aligned_rows = (max_fit_rows / 128) * 128;
        if (aligned_rows == 0) return null;
        n_chunk = aligned_rows;
        if (alignUp256(@as(u64, n_chunk) * k64) > in.scratch_bytes) {
            if (n_chunk <= 128) return null;
            n_chunk -= 128;
        }
    }

    const w_i8_bytes = alignUp256(@as(u64, n_chunk) * k64);
    if (w_i8_bytes > in.scratch_bytes) return null;

    const fuse_unrot = in.apply_unrot and in.rot_out == 128 and
        (in.r_total & 127) == 0 and (in.out_stride & 3) == 0;

    return .{
        .r_total = in.r_total,
        .k_total = in.k_total,
        .n_kt = in.k_total / 16,
        .n_chunk = n_chunk,
        .split_k = 1,
        .shift_c = shift_c,
        .unit = unit,
        .fuse_unrot = fuse_unrot,
        .w_i8_bytes = w_i8_bytes,
        .partial_off_bytes = w_i8_bytes,
        .partial_bytes = 0,
        .total_scratch_bytes = w_i8_bytes,
    };
}

pub fn metalDecodeGridX(n_kt: u32) u32 {
    return divCeilU32(n_kt, 2);
}

pub fn metalDecodeGridY(ns: u32) u32 {
    return divCeilU32(ns, 64);
}

pub fn metalUseBm64(m_tokens: u32) bool {
    return m_tokens >= METAL_NAX_BM64_MIN_M;
}

pub fn metalGemmGridX(m_tokens: u32) u32 {
    const bm: u32 = if (metalUseBm64(m_tokens)) 64 else 32;
    return divCeilU32(m_tokens, bm);
}

pub fn metalGemmGridY(ns: u32) u32 {
    return divCeilU32(ns, 128);
}

test "fitq2_twopass: shiftCForCode covers all 15 packed codes and skips plain8" {
    try std.testing.expectEqual(@as(?f32, -1.5), shiftCForCode(abi.HIX2_FITQ_CODE_FQ0P5));
    try std.testing.expectEqual(@as(?f32, -1.0), shiftCForCode(abi.HIX2_FITQ_CODE_FQ0P75));
    try std.testing.expectEqual(@as(?f32, -7.5), shiftCForCode(abi.HIX2_FITQ_CODE_FQ1));
    try std.testing.expectEqual(@as(?f32, -15.0), shiftCForCode(abi.HIX2_FITQ_CODE_FQ1P75));
    try std.testing.expectEqual(@as(?f32, -22.5), shiftCForCode(abi.HIX2_FITQ_CODE_FQ2));
    try std.testing.expectEqual(@as(?f32, -19.0), shiftCForCode(abi.HIX2_FITQ_CODE_FQ3));
    try std.testing.expectEqual(@as(?f32, -21.0), shiftCForCode(abi.HIX2_FITQ_CODE_FQ3P5));
    try std.testing.expectEqual(@as(?f32, -28.5), shiftCForCode(abi.HIX2_FITQ_CODE_FQ4));
    try std.testing.expectEqual(@as(?f32, -28.5), shiftCForCode(abi.HIX2_FITQ_CODE_FQ4P5));
    try std.testing.expectEqual(@as(?f32, 13.5), shiftCForCode(abi.HIX2_FITQ_CODE_FQ5));
    try std.testing.expectEqual(@as(?f32, 30.5), shiftCForCode(abi.HIX2_FITQ_CODE_FQ5P5));
    try std.testing.expectEqual(@as(?f32, 8.0), shiftCForCode(abi.HIX2_FITQ_CODE_FQ6));
    try std.testing.expect(shiftCForCode(abi.HIX2_FITQ_CODE_V2_PLAIN8) == null);
    try std.testing.expect(shiftCForCode(abi.HIX2_FITQ_CODE_T4) == null);
}

test "fitq2_twopass: crossover, chunking, split_k, and offset helpers" {
    const unit_bits: u32 = @bitCast(@as(f32, 0.05));
    const base = PlanInput{
        .min_code = minCodeForArch(false),
        .m_tokens = 1024,
        .r_total = 4096,
        .k_total = 2048,
        .out_stride = 4096,
        .code = abi.HIX2_FITQ_CODE_FQ5P5,
        .rot_out = 128,
        .apply_unrot = true,
        .unit_bits = unit_bits,
        .eff_scale_va = 0x1000,
        .out_signs_va = 0x2000,
        .scratch_bytes = 8 * 1024 * 1024,
    };
    const p = planTwoPass(base).?;
    try std.testing.expectEqual(@as(u32, 4096), p.n_chunk);
    try std.testing.expectEqual(@as(u32, 1), p.split_k);
    try std.testing.expect(p.canFuseUnrot());
    try std.testing.expectEqual(@as(u64, 8 * 1024 * 1024), p.total_scratch_bytes);

    var below = base;
    below.m_tokens = DEFAULT_MIN_M - 1;
    try std.testing.expect(planTwoPass(below) == null);

    var low_code_rdna2 = base;
    low_code_rdna2.code = abi.HIX2_FITQ_CODE_FQ4;
    try std.testing.expect(planTwoPass(low_code_rdna2) == null);

    var low_code_rdna3 = low_code_rdna2;
    low_code_rdna3.min_code = minCodeForArch(true);
    try std.testing.expect(planTwoPass(low_code_rdna3) != null);

    var p8 = base;
    p8.code = abi.HIX2_FITQ_CODE_V2_PLAIN8;
    try std.testing.expect(planTwoPass(p8) == null);

    var big = base;
    big.r_total = 12288;
    big.out_stride = 12288;
    big.scratch_bytes = 4 * 1024 * 1024;
    const pb = planTwoPass(big).?;
    try std.testing.expectEqual(@as(u32, 2048), pb.n_chunk);
    try std.testing.expect(pb.total_scratch_bytes <= big.scratch_bytes);
    try std.testing.expectEqual(@as(u64, 0x1000 + 2048 * 4), effScaleVa(0x1000, 2048));
    try std.testing.expectEqual(@as(u64, 0x2000 + 64 * 4), outSignsVa(0x2000, 2048));
    try std.testing.expectEqual(@as(u64, 0x4000 + 2048 * 2), outVaOffset(0x4000, 2048, false));
    try std.testing.expectEqual(@as(u64, 0x4000 + 2048 * 4), outVaOffset(0x4000, 2048, true));
    try std.testing.expectEqual(@as(u32, 64), decodeGridX(128, 128));
    try std.testing.expectEqual(@as(u32, 16), gemmGridX(1024));
    try std.testing.expectEqual(@as(u32, 32), gemmGridY(4096));

    // Partial 128-column K tail (e.g. DeepSeek-V4.1 TP=4 shared_w2: 5120x576, fq4).
    var k576 = base;
    k576.min_code = abi.HIX2_FITQ_CODE_FQ0P5;
    k576.code = abi.HIX2_FITQ_CODE_FQ4;
    k576.m_tokens = 2048;
    k576.r_total = 5120;
    k576.k_total = 576;
    k576.out_stride = 5120;
    k576.scratch_bytes = 12 * 1024 * 1024;
    const p576 = planTwoPass(k576).?;
    try std.testing.expectEqual(@as(u32, 36), p576.n_kt);
    try std.testing.expectEqual(@as(u32, 5120), p576.n_chunk);
    try std.testing.expectEqual(@as(u32, 1), p576.split_k);
    try std.testing.expect(p576.canFuseUnrot());
    try std.testing.expectEqual(alignUp256(@as(u64, 5120) * 576), p576.w_i8_bytes);

    var k568 = k576;
    k568.k_total = 568;
    try std.testing.expect(planTwoPass(k568) == null);

    var k576_sk = k576;
    k576_sk.m_tokens = 1024;
    k576_sk.r_total = 256;
    k576_sk.out_stride = 256;
    const p576_sk = planTwoPass(k576_sk).?;
    try std.testing.expectEqual(@as(u32, 2), p576_sk.split_k);
    try std.testing.expect(!p576_sk.canFuseUnrot());
    try std.testing.expect(p576_sk.total_scratch_bytes <= k576_sk.scratch_bytes);

    // Metal 4 NAX two-pass planner checks
    var m_in = base;
    m_in.min_m = METAL_NAX_MIN_M;
    m_in.min_code = abi.HIX2_FITQ_CODE_FQ0P5;
    m_in.code = abi.HIX2_FITQ_CODE_FQ3P5;
    m_in.m_tokens = 32;
    const mp32 = planMetalTwoPass(m_in).?;
    try std.testing.expectEqual(@as(u32, 4096), mp32.n_chunk);
    try std.testing.expectEqual(@as(u32, 1), mp32.split_k);
    try std.testing.expect(mp32.canFuseUnrot());
    try std.testing.expect(!metalUseBm64(32));
    try std.testing.expect(metalUseBm64(64));
    try std.testing.expectEqual(@as(u32, 64), metalDecodeGridX(128));
    try std.testing.expectEqual(@as(u32, 64), metalDecodeGridY(4096));
    try std.testing.expectEqual(@as(u32, 1), metalGemmGridX(32));
    try std.testing.expectEqual(@as(u32, 1), metalGemmGridX(64));
    try std.testing.expectEqual(@as(u32, 32), metalGemmGridY(4096));
    m_in.m_tokens = 31;
    try std.testing.expect(planMetalTwoPass(m_in) == null);
    m_in.m_tokens = 64;
    m_in.scratch_bytes = 4 * 1024 * 1024;
    try std.testing.expect(planMetalTwoPass(m_in) == null);
    m_in.allow_chunk = true;
    const mp_chunk = planMetalTwoPass(m_in).?;
    try std.testing.expectEqual(@as(u32, 2048), mp_chunk.n_chunk);
    try std.testing.expect(mp_chunk.total_scratch_bytes <= m_in.scratch_bytes);
    m_in.scratch_bytes = 128 * 1024;
    try std.testing.expect(planMetalTwoPass(m_in) == null);
}
