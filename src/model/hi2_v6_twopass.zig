const std = @import("std");

pub const DEFAULT_MIN_M: u32 = 1024;
pub const MAX_SPLIT_K: u32 = 8;
pub const TARGET_MIN_CTAS: u32 = 48;
pub const PLAIN8_CID: u8 = 23;

pub const PlanInput = struct {
    enabled: bool = true,
    min_m: u32 = DEFAULT_MIN_M,
    m_tokens: u32,
    r_total: u32,
    k_total: u32,
    n_kt: u32,
    is_soa: bool,
    apply_rs: bool,
    uniform_cid: u8,
    blk_k: u32,
    n_blk: u32,
    blk_scale_va: u64,
    row_scale_va: u64,
    scratch_bytes: u64,
};

pub const TwoPassPlan = struct {
    is_soa_decode: bool,
    has_blk_scale: bool,
    apply_rs: bool,
    r_total: u32,
    k_total: u32,
    n_kt: u32,
    blk_k: u32,
    n_blk: u32,
    n_chunk: u32,
    split_k: u32,
    w_i8_bytes: u64,
    partial_off_bytes: u64,
    partial_bytes: u64,
    total_scratch_bytes: u64,
};

pub fn alignUp256(v: u64) u64 {
    return (v + 255) & ~@as(u64, 255);
}

pub fn divCeilU32(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

pub fn planTwoPass(in: PlanInput) ?TwoPassPlan {
    if (!in.enabled) return null;
    const threshold = @max(@as(u32, 1), in.min_m);
    if (in.m_tokens < threshold) return null;
    if (in.m_tokens == 0 or in.r_total == 0 or in.k_total == 0) return null;
    if (in.n_kt == 0 or in.n_kt * 16 != in.k_total) return null;

    // Skip plain8 (already decoded int8 in memory).
    if (in.is_soa and in.uniform_cid == PLAIN8_CID) return null;

    const has_blk_scale = in.blk_scale_va != 0;
    if (has_blk_scale) {
        // Pass 2 accumulates blk_scale at 64-K step boundaries without mid-step division.
        if (in.blk_k < 64 or (in.blk_k & 63) != 0) return null;
        if (in.n_blk == 0 or in.n_blk * in.blk_k != in.k_total) return null;
    }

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
    const n_k64 = divCeilU32(in.k_total, 64);

    var split_k: u32 = 1;
    if (base_ctas > 0 and base_ctas < TARGET_MIN_CTAS and n_k64 >= 4 and rem_bytes > 0) {
        const desired_sk = @min(MAX_SPLIT_K, @min(n_k64 / 2, divCeilU32(TARGET_MIN_CTAS, base_ctas)));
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

    return .{
        .is_soa_decode = in.is_soa,
        .has_blk_scale = has_blk_scale,
        .apply_rs = in.apply_rs and in.row_scale_va != 0,
        .r_total = in.r_total,
        .k_total = in.k_total,
        .n_kt = in.n_kt,
        .blk_k = if (has_blk_scale) in.blk_k else 0,
        .n_blk = if (has_blk_scale) in.n_blk else 0,
        .n_chunk = n_chunk,
        .split_k = split_k,
        .w_i8_bytes = w_i8_bytes,
        .partial_off_bytes = w_i8_bytes,
        .partial_bytes = partial_bytes,
        .total_scratch_bytes = w_i8_bytes + partial_bytes,
    };
}

pub fn chunkRowCount(plan: TwoPassPlan, r0: u32) u32 {
    return @min(plan.n_chunk, plan.r_total - r0);
}

pub fn blkScaleVa(base_va: u64, r0: u32, n_blk: u32, has_blk_scale: bool) u64 {
    if (!has_blk_scale or base_va == 0) return 0;
    return base_va + @as(u64, r0) * @as(u64, n_blk) * 2;
}

pub fn rowScaleVa(base_va: u64, r0: u32, apply_rs: bool) u64 {
    if (!apply_rs or base_va == 0) return 0;
    return base_va + @as(u64, r0) * 4;
}

pub fn outVaOffset(base_va: u64, r0: u32, out_f32: bool) u64 {
    const elem_bytes: u64 = if (out_f32) 4 else 2;
    return base_va + @as(u64, r0) * elem_bytes;
}

pub fn decodeGridX(ns: u32, n_kt: u32, is_soa: bool) u32 {
    const n_rt = divCeilU32(ns, 16);
    const total_tiles = n_rt * n_kt;
    return if (is_soa) divCeilU32(total_tiles, 256) else divCeilU32(total_tiles, 8);
}

pub fn gemmGridX(m_tokens: u32, ns: u32) u32 {
    return divCeilU32(m_tokens, 64) * divCeilU32(ns, 128);
}

test "crossover guard respects enable toggle, min_m, and plain8 skip" {
    const scratch_8m: u64 = 8 * 1024 * 1024;
    const base = PlanInput{
        .enabled = true,
        .min_m = DEFAULT_MIN_M,
        .m_tokens = 1024,
        .r_total = 2560,
        .k_total = 2560,
        .n_kt = 160,
        .is_soa = false,
        .apply_rs = true,
        .uniform_cid = 0,
        .blk_k = 0,
        .n_blk = 0,
        .blk_scale_va = 0,
        .row_scale_va = 0x1000,
        .scratch_bytes = scratch_8m,
    };

    try std.testing.expect(planTwoPass(base) != null);

    var below = base;
    below.m_tokens = 1023;
    try std.testing.expect(planTwoPass(below) == null);

    var disabled = base;
    disabled.enabled = false;
    try std.testing.expect(planTwoPass(disabled) == null);

    var plain8 = base;
    plain8.is_soa = true;
    plain8.uniform_cid = PLAIN8_CID;
    try std.testing.expect(planTwoPass(plain8) == null);

    // Non-SoA matrices with uniform_cid == 23 fallback metadata still use nosoa path if not is_soa.
    var soa_cid9 = base;
    soa_cid9.is_soa = true;
    soa_cid9.uniform_cid = 9;
    const p_soa = planTwoPass(soa_cid9).?;
    try std.testing.expect(p_soa.is_soa_decode);
}

test "scratch sizing fits single chunk for 2560x2560 and chunks safely for 12288x2560" {
    const scratch_8m: u64 = 8 * 1024 * 1024;

    const p_small = planTwoPass(.{
        .m_tokens = 1024,
        .r_total = 2560,
        .k_total = 2560,
        .n_kt = 160,
        .is_soa = false,
        .apply_rs = true,
        .uniform_cid = 0,
        .blk_k = 0,
        .n_blk = 0,
        .blk_scale_va = 0,
        .row_scale_va = 0x1000,
        .scratch_bytes = scratch_8m,
    }).?;
    try std.testing.expectEqual(@as(u32, 2560), p_small.n_chunk);
    try std.testing.expectEqual(@as(u32, 1), p_small.split_k);
    try std.testing.expect(p_small.total_scratch_bytes <= scratch_8m);

    const p_large = planTwoPass(.{
        .m_tokens = 1024,
        .r_total = 12288,
        .k_total = 2560,
        .n_kt = 160,
        .is_soa = true,
        .apply_rs = false,
        .uniform_cid = 20,
        .blk_k = 128,
        .n_blk = 20,
        .blk_scale_va = 0x2000,
        .row_scale_va = 0x3000,
        .scratch_bytes = scratch_8m,
    }).?;
    try std.testing.expect(p_large.n_chunk < 12288);
    try std.testing.expectEqual(@as(u32, 0), p_large.n_chunk % 128);
    try std.testing.expect(p_large.total_scratch_bytes <= scratch_8m);
    try std.testing.expect(!p_large.apply_rs);

    // Narrow matrix (512x2560) at explicit min_m=128 gets split_k > 1 while remaining inside 8 MiB scratch.
    const p_narrow = planTwoPass(.{
        .min_m = 128,
        .m_tokens = 128,
        .r_total = 512,
        .k_total = 2560,
        .n_kt = 160,
        .is_soa = false,
        .apply_rs = true,
        .uniform_cid = 0,
        .blk_k = 128,
        .n_blk = 20,
        .blk_scale_va = 0x2000,
        .row_scale_va = 0x3000,
        .scratch_bytes = scratch_8m,
    }).?;
    try std.testing.expectEqual(@as(u32, 512), p_narrow.n_chunk);
    try std.testing.expect(p_narrow.split_k >= 2);
    try std.testing.expectEqual(p_narrow.w_i8_bytes, p_narrow.partial_off_bytes);
    try std.testing.expect(p_narrow.total_scratch_bytes <= scratch_8m);
}

test "blk_k invariant and scale/output offset helpers" {
    const scratch_8m: u64 = 8 * 1024 * 1024;

    // Invalid blk_k (not positive multiple of 64) falls back safely.
    try std.testing.expect(planTwoPass(.{
        .m_tokens = 1024,
        .r_total = 1024,
        .k_total = 1024,
        .n_kt = 64,
        .is_soa = false,
        .apply_rs = true,
        .uniform_cid = 0,
        .blk_k = 32,
        .n_blk = 32,
        .blk_scale_va = 0x2000,
        .row_scale_va = 0x3000,
        .scratch_bytes = scratch_8m,
    }) == null);

    // Scratch too small for even 128 rows falls back safely.
    try std.testing.expect(planTwoPass(.{
        .m_tokens = 1024,
        .r_total = 1024,
        .k_total = 8192,
        .n_kt = 512,
        .is_soa = false,
        .apply_rs = true,
        .uniform_cid = 0,
        .blk_k = 0,
        .n_blk = 0,
        .blk_scale_va = 0,
        .row_scale_va = 0x3000,
        .scratch_bytes = 512 * 1024,
    }) == null);

    try std.testing.expectEqual(@as(u64, 0x2000 + 256 * 20 * 2), blkScaleVa(0x2000, 256, 20, true));
    try std.testing.expectEqual(@as(u64, 0), blkScaleVa(0x2000, 256, 20, false));
    try std.testing.expectEqual(@as(u64, 0x3000 + 256 * 4), rowScaleVa(0x3000, 256, true));
    try std.testing.expectEqual(@as(u64, 0), rowScaleVa(0x3000, 256, false));
    try std.testing.expectEqual(@as(u64, 0x4000 + 256 * 2), outVaOffset(0x4000, 256, false));
    try std.testing.expectEqual(@as(u64, 0x4000 + 256 * 4), outVaOffset(0x4000, 256, true));
    try std.testing.expectEqual(@as(u32, 100), decodeGridX(128, 100, false)); // 8 * 100 = 800 tiles / 8
    try std.testing.expectEqual(@as(u32, 4), decodeGridX(128, 100, true)); // 800 / 256 ceil = 4
    try std.testing.expectEqual(@as(u32, 4), gemmGridX(128, 256)); // 2 * 2
}
