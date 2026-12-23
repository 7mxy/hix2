//! Standalone CPU reference parity suite for DeepSeek-V4.1 fast indexer & INT8-KV Split-K MLA kernels.
//! Mirrors the exact math in `kernels/hip/deepseek41/dsv41_sparse_mla.hip` and validates
//! ABI layouts from `abi/deepseek41/hix2_deepseek41_abi.h` without requiring GPU hardware.
//!
//! Run:
//!   `zig test src/model/deepseek41/test_indexer_fast.zig`

const std = @import("std");

const HIX2_DS41_MLA_FLAG_MAIN_KV_I8: u32 = 1;

const Hix2Ds41IndexerQuantI8Args = extern struct {
    src_f16_va: u64,
    dst_i8_va: u64,
    dst_sc_va: u64,
    n_rows: u32,
    head_dim: u32,
    src_stride: u32,
    pad0: u32,
};

const Hix2Ds41IndexerScoreI8Args = extern struct {
    q_i8_va: u64,
    q_sc_va: u64,
    weights_va: u64,
    k_i8_va: u64,
    k_sc_va: u64,
    cand_mask_va: u64,
    out_scores_va: u64,
    m_tokens: u32,
    kv_len: u32,
    max_kv_stride: u32,
    n_heads: u32,
    head_dim: u32,
    use_cand_mask: u32,
    start_pos: u32,
    ratio: u32,
    weight_scale: f32,
    pad0: u32,
};

const Hix2Ds41IndexerTopkRadixArgs = extern struct {
    scores_va: u64,
    out_indices_va: u64,
    out_cand_va: u64,
    in_cand_idx_va: u64,
    in_cand_cnt_va: u64,
    out_cand_idx_va: u64,
    out_cand_cnt_va: u64,
    m_tokens: u32,
    score_stride: u32,
    start_pos: u32,
    ratio: u32,
    fixed_kv_len: u32,
    topk: u32,
    candidate_blocks: u32,
    block_size: u32,
    in_cand_stride: u32,
    in_cand_len: u32,
    out_cand_stride: u32,
    cand_mode: u32,
};

const Hix2Ds41KvQuantI8G32Args = extern struct {
    src_f16_va: u64,
    dst_i8_va: u64,
    n_rows: u32,
    head_dim: u32,
    src_stride: u32,
    pad0: u32,
};

const Hix2Ds41SparseMlaMqaArgs = extern struct {
    q_va: u64,
    window_va: u64,
    recent_kv_va: u64,
    main_kv_va: u64,
    selected_va: u64,
    sink_va: u64,
    out_va: u64,
    partial_o_va: u64,
    partial_lse_va: u64,
    m_tokens: u32,
    start_pos: u32,
    n_heads: u32,
    head_dim: u32,
    window_cap: u32,
    ratio: u32,
    selected_k: u32,
    selected_stride: u32,
    prefill_kv_len: u32,
    split_k: u32,
    scale: f32,
    pad0: u32,
};

// Mirrors hix2_ds41_indexer_topk radix parameters (12+12+8 bit split on 64 KiB CU LDS budget).
const RADIX_BITS: u32 = 12;
const HIST_BINS: usize = 1 << RADIX_BITS;
const SHIFT1: u5 = @intCast(32 - RADIX_BITS);
const SHIFT2: u5 = @intCast(32 - 2 * RADIX_BITS);
const BIN_MASK: u32 = HIST_BINS - 1;
const LSB_BINS: usize = 1 << SHIFT2;
const LSB_MASK: u32 = LSB_BINS - 1;

fn xorshift32(state: *u32) u32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.* = x;
    return x;
}

fn randSignedF32(state: *u32, scale: f32) f32 {
    const u = xorshift32(state);
    const f = (@as(f32, @floatFromInt(u & 0x00FF_FFFF)) / @as(f32, 0x0080_0000)) - 1.0;
    return f * scale;
}

fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn f16BitsToF32(b: u16) f32 {
    return @floatCast(@as(f16, @bitCast(b)));
}

fn scoreOrd(v: f32) u32 {
    if (!std.math.isFinite(v)) return 0;
    if (v == 0.0) return 0x8000_0000;
    const u: u32 = @bitCast(v);
    return u ^ (if ((u & 0x8000_0000) != 0) @as(u32, 0xFFFF_FFFF) else @as(u32, 0x8000_0000));
}

fn pickDescBucket(hist: []const u32, rem_k_in: u32) struct { early: bool, win: u32, rem_k: u32 } {
    var tot: u32 = 0;
    for (hist) |c| tot += c;
    if (tot < rem_k_in) return .{ .early = true, .win = 0, .rem_k = rem_k_in };
    var acc: u32 = 0;
    var bi: usize = hist.len;
    while (bi > 0) {
        bi -= 1;
        const c = hist[bi];
        if (acc + c >= rem_k_in) {
            return .{ .early = false, .win = @intCast(bi), .rem_k = rem_k_in - acc };
        }
        acc += c;
    }
    unreachable;
}

fn pickAscBucket(hist: []const u32, need: u32) struct { win: usize, rem_win: u32 } {
    var acc: u32 = 0;
    for (hist, 0..) |c, bi| {
        if (acc + c >= need) return .{ .win = bi, .rem_win = need - acc };
        acc += c;
    }
    return .{ .win = hist.len, .rem_win = 0 };
}

fn blockMax(scores: []const f32, b: usize, block_size: usize, count: usize) f32 {
    const r0 = b * block_size;
    const r1 = @min(r0 + block_size, count);
    var mx: f32 = -std.math.inf(f32);
    for (scores[r0..r1]) |v| mx = @max(mx, v);
    return mx;
}

fn refBitonicSortAsc(buf: []i32) void {
    const n2 = buf.len;
    var k: usize = 2;
    while (k <= n2) : (k <<= 1) {
        var j: usize = k >> 1;
        while (j > 0) : (j >>= 1) {
            for (0..n2) |i| {
                const ixj = i ^ j;
                if (ixj > i) {
                    const asc = (i & k) == 0;
                    if (if (asc) buf[i] > buf[ixj] else buf[i] < buf[ixj]) {
                        std.mem.swap(i32, &buf[i], &buf[ixj]);
                    }
                }
            }
        }
    }
}

const RadixTopkResult = struct {
    passes_used: u32,
    cand_count: u32,
};

/// Mirrors `ds41_indexer_topk_radix_impl` exactly (12+12+conditional-8 radix, ascending tie-break, bitonic sort).
fn simRadixTopk(
    allocator: std.mem.Allocator,
    scores: []const f32,
    count: usize,
    topk: usize,
    cand_mode: u32,
    in_cand_idx: ?[]const i32,
    candidate_blocks: usize,
    block_size: usize,
    out_indices: []i32,
    out_cand_mask: ?[]u8,
    out_cand_idx: ?[]i32,
) !RadixTopkResult {
    var hist: [HIST_BINS]u32 = undefined;
    var lsb_hist: [LSB_BINS]u32 = undefined;
    var passes_used: u32 = 0;
    var cand_count: u32 = 0;

    // Step 1: Candidate block mask & compact candidate index list (dense mode).
    if (cand_mode == 0 and candidate_blocks > 0 and (out_cand_mask != null or out_cand_idx != null) and count > 0) {
        const bs = @max(block_size, 1);
        const nblocks = (count + bs - 1) / bs;
        const target_b = @min(nblocks, candidate_blocks);
        if (nblocks <= target_b) {
            if (out_cand_mask) |cm| @memset(cm[0..count], 1);
            if (out_cand_idx) |ci| {
                const n_emit = @min(count, ci.len);
                for (0..n_emit) |i| ci[i] = @intCast(i);
                cand_count = @intCast(n_emit);
            }
        } else {
            if (out_cand_mask) |cm| @memset(cm[0..count], 0);
            const last_b = nblocks - 1;
            const last_r0 = last_b * bs;
            if (out_cand_mask) |cm| @memset(cm[last_r0..count], 1);
            if (out_cand_idx) |ci| {
                for (last_r0..count) |r| {
                    if (cand_count < ci.len) ci[cand_count] = @intCast(r);
                    cand_count += 1;
                }
            }
            const rem_target: u32 = @intCast(if (target_b > 0) target_b - 1 else 0);
            if (rem_target > 0) {
                @memset(&hist, 0);
                for (0..last_b) |b| {
                    const key = scoreOrd(blockMax(scores, b, bs, count));
                    if (key != 0) hist[key >> SHIFT1] += 1;
                }
                const p1 = pickDescBucket(&hist, rem_target);
                var thresh_ord: u32 = 0;
                if (!p1.early) {
                    if (hist[p1.win] == p1.rem_k) {
                        thresh_ord = p1.win << SHIFT1;
                    } else {
                        @memset(&hist, 0);
                        for (0..last_b) |b| {
                            const key = scoreOrd(blockMax(scores, b, bs, count));
                            if ((key >> SHIFT1) == p1.win) hist[(key >> SHIFT2) & BIN_MASK] += 1;
                        }
                        const p2 = pickDescBucket(&hist, p1.rem_k);
                        if (!p2.early) {
                            if (hist[p2.win] == p2.rem_k or hist[p2.win] <= 1) {
                                thresh_ord = (p1.win << SHIFT1) | (p2.win << SHIFT2);
                            } else {
                                const pref2 = (p1.win << RADIX_BITS) | p2.win;
                                @memset(&lsb_hist, 0);
                                for (0..last_b) |b| {
                                    const key = scoreOrd(blockMax(scores, b, bs, count));
                                    if ((key >> SHIFT2) == pref2) lsb_hist[key & LSB_MASK] += 1;
                                }
                                const p3 = pickDescBucket(&lsb_hist, p2.rem_k);
                                thresh_ord = (p1.win << SHIFT1) | (p2.win << SHIFT2) | p3.win;
                            }
                        }
                    }
                }
                var emitted_b: u32 = 0;
                for (0..last_b) |b| {
                    const key = scoreOrd(blockMax(scores, b, bs, count));
                    if (key > thresh_ord and emitted_b < rem_target) {
                        const r0 = b * bs;
                        const r1 = @min(r0 + bs, count);
                        if (out_cand_mask) |cm| @memset(cm[r0..r1], 1);
                        if (out_cand_idx) |ci| {
                            for (r0..r1) |r| {
                                if (cand_count < ci.len) ci[cand_count] = @intCast(r);
                                cand_count += 1;
                            }
                        }
                        emitted_b += 1;
                    }
                }
                if (emitted_b < rem_target) {
                    const need_b = rem_target - emitted_b;
                    const blk_b = @max(@as(usize, 1), (last_b + HIST_BINS - 1) >> RADIX_BITS);
                    @memset(&hist, 0);
                    for (0..last_b) |b| {
                        if (scoreOrd(blockMax(scores, b, bs, count)) == thresh_ord) hist[b / blk_b] += 1;
                    }
                    const ab = pickAscBucket(&hist, need_b);
                    const pre_end = if (ab.win < HIST_BINS) @min(ab.win * blk_b, last_b) else last_b;
                    for (0..pre_end) |b| {
                        if (scoreOrd(blockMax(scores, b, bs, count)) == thresh_ord) {
                            const r0 = b * bs;
                            const r1 = @min(r0 + bs, count);
                            if (out_cand_mask) |cm| @memset(cm[r0..r1], 1);
                            if (out_cand_idx) |ci| {
                                for (r0..r1) |r| {
                                    if (cand_count < ci.len) ci[cand_count] = @intCast(r);
                                    cand_count += 1;
                                }
                            }
                        }
                    }
                    if (ab.win < HIST_BINS) {
                        const w0 = ab.win * blk_b;
                        const w1 = @min(w0 + blk_b, last_b);
                        var ew: u32 = 0;
                        for (w0..w1) |b| {
                            if (scoreOrd(blockMax(scores, b, bs, count)) == thresh_ord) {
                                if (ew < ab.rem_win) {
                                    const r0 = b * bs;
                                    const r1 = @min(r0 + bs, count);
                                    if (out_cand_mask) |cm| @memset(cm[r0..r1], 1);
                                    if (out_cand_idx) |ci| {
                                        for (r0..r1) |r| {
                                            if (cand_count < ci.len) ci[cand_count] = @intCast(r);
                                            cand_count += 1;
                                        }
                                    }
                                }
                                ew += 1;
                                if (ew >= ab.rem_win) break;
                            }
                        }
                    }
                }
            }
            if (out_cand_idx) |ci| cand_count = @min(cand_count, @as(u32, @intCast(ci.len)));
        }
    }

    const use_cand = (cand_mode != 0 and in_cand_idx != null);
    const eff_n = if (use_cand) in_cand_idx.?.len else count;
    const k_sel = @min(eff_n, topk);
    if (k_sel == 0 or (!use_cand and eff_n <= topk)) {
        for (0..topk) |i| out_indices[i] = if (i < k_sel) @intCast(i) else -1;
        return .{ .passes_used = 0, .cand_count = cand_count };
    }

    if (use_cand and eff_n <= topk) {
        var emitted: usize = 0;
        for (in_cand_idx.?) |r| {
            if (r >= 0 and @as(usize, @intCast(r)) < count) {
                out_indices[emitted] = r;
                emitted += 1;
            }
        }
        var n2: usize = 32;
        while (n2 < emitted) n2 <<= 1;
        const sb = try allocator.alloc(i32, n2);
        defer allocator.free(sb);
        for (0..n2) |i| sb[i] = if (i < emitted) out_indices[i] else std.math.maxInt(i32);
        refBitonicSortAsc(sb);
        for (0..topk) |i| out_indices[i] = if (i < emitted) sb[i] else -1;
        return .{ .passes_used = 0, .cand_count = cand_count };
    }

    const readEntry = struct {
        fn get(sc: []const f32, cnt: usize, cm: u32, ci: ?[]const i32, j: usize) ?struct { row: i32, key: u32 } {
            if (cm != 0 and ci != null) {
                const r = ci.?[j];
                if (r < 0 or @as(usize, @intCast(r)) >= cnt) return null;
                const val = if (cm == 2) sc[j] else sc[@intCast(r)];
                return .{ .row = r, .key = scoreOrd(val) };
            }
            return .{ .row = @intCast(j), .key = scoreOrd(sc[j]) };
        }
    }.get;

    // Pass 1: top 12 bits
    @memset(&hist, 0);
    passes_used += 1;
    for (0..eff_n) |j| {
        if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
            if (e.key != 0) hist[e.key >> SHIFT1] += 1;
        }
    }
    const p1 = pickDescBucket(&hist, @intCast(k_sel));
    var thresh_ord: u32 = 0;
    if (!p1.early) {
        if (hist[p1.win] == p1.rem_k) {
            thresh_ord = p1.win << SHIFT1;
        } else {
            // Pass 2: middle 12 bits
            @memset(&hist, 0);
            passes_used += 1;
            for (0..eff_n) |j| {
                if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                    if ((e.key >> SHIFT1) == p1.win) hist[(e.key >> SHIFT2) & BIN_MASK] += 1;
                }
            }
            const p2 = pickDescBucket(&hist, p1.rem_k);
            if (!p2.early) {
                if (hist[p2.win] == p2.rem_k or hist[p2.win] <= 1) {
                    thresh_ord = (p1.win << SHIFT1) | (p2.win << SHIFT2);
                } else {
                    // Conditional Pass 3: low 8 bits
                    const pref2 = (p1.win << RADIX_BITS) | p2.win;
                    @memset(&lsb_hist, 0);
                    passes_used += 1;
                    for (0..eff_n) |j| {
                        if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                            if ((e.key >> SHIFT2) == pref2) lsb_hist[e.key & LSB_MASK] += 1;
                        }
                    }
                    const p3 = pickDescBucket(&lsb_hist, p2.rem_k);
                    thresh_ord = (p1.win << SHIFT1) | (p2.win << SHIFT2) | p3.win;
                }
            }
        }
    }

    var emitted: usize = 0;
    for (0..eff_n) |j| {
        if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
            if (e.key > thresh_ord and emitted < k_sel) {
                out_indices[emitted] = e.row;
                emitted += 1;
            }
        }
    }
    if (emitted < k_sel) {
        const need: u32 = @intCast(k_sel - emitted);
        const raw_rb = (eff_n + HIST_BINS - 1) >> RADIX_BITS;
        const row_b = if (raw_rb > 4) ((raw_rb + 3) & ~@as(usize, 3)) else 4;
        @memset(&hist, 0);
        for (0..eff_n) |j| {
            if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                if (e.key == thresh_ord) hist[j / row_b] += 1;
            }
        }
        const ab = pickAscBucket(&hist, need);
        const pre_end = if (ab.win < HIST_BINS) @min(ab.win * row_b, eff_n) else eff_n;
        for (0..pre_end) |j| {
            if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                if (e.key == thresh_ord and emitted < k_sel) {
                    out_indices[emitted] = e.row;
                    emitted += 1;
                }
            }
        }
        if (ab.win < HIST_BINS) {
            const w0 = ab.win * row_b;
            const w1 = @min(w0 + row_b, eff_n);
            var ew: u32 = 0;
            for (w0..w1) |j| {
                if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                    if (e.key == thresh_ord) {
                        if (ew < ab.rem_win and emitted < k_sel) {
                            out_indices[emitted] = e.row;
                            emitted += 1;
                        }
                        ew += 1;
                        if (ew >= ab.rem_win) break;
                    }
                }
            }
        }
    }

    var n2: usize = 32;
    while (n2 < emitted) n2 <<= 1;
    const sb = try allocator.alloc(i32, n2);
    defer allocator.free(sb);
    for (0..n2) |i| sb[i] = if (i < emitted) out_indices[i] else std.math.maxInt(i32);
    refBitonicSortAsc(sb);
    for (0..topk) |i| out_indices[i] = if (i < emitted) sb[i] else -1;
    return .{ .passes_used = passes_used, .cand_count = cand_count };
}

fn oracleTopk(
    allocator: std.mem.Allocator,
    scores: []const f32,
    count: usize,
    topk: usize,
    cand_mode: u32,
    in_cand_idx: ?[]const i32,
    out_indices: []i32,
) !void {
    const Item = struct { key: u32, pos: usize, row: i32 };
    var items: std.ArrayList(Item) = .empty;
    defer items.deinit(allocator);
    if (cand_mode != 0 and in_cand_idx != null) {
        for (in_cand_idx.?, 0..) |r, j| {
            if (r < 0 or @as(usize, @intCast(r)) >= count) continue;
            const v = if (cand_mode == 2) scores[j] else scores[@intCast(r)];
            try items.append(allocator, .{ .key = scoreOrd(v), .pos = j, .row = r });
        }
    } else {
        for (0..count) |r| {
            try items.append(allocator, .{ .key = scoreOrd(scores[r]), .pos = r, .row = @intCast(r) });
        }
    }
    std.mem.sort(Item, items.items, {}, struct {
        fn lt(_: void, a: Item, b: Item) bool {
            if (a.key != b.key) return a.key > b.key;
            return a.pos < b.pos;
        }
    }.lt);
    const take = @min(items.items.len, topk);
    const rows = try allocator.alloc(i32, take);
    defer allocator.free(rows);
    for (0..take) |i| rows[i] = items.items[i].row;
    std.mem.sort(i32, rows, {}, std.sort.asc(i32));
    for (0..topk) |i| out_indices[i] = if (i < take) rows[i] else -1;
}

fn quantRowSymI8(src_f16: []const u16, dst_i8: []i8) f32 {
    var amax: f32 = 0.0;
    for (src_f16) |b| amax = @max(amax, @abs(f16BitsToF32(b)));
    const sc = amax * (1.0 / 127.0);
    const inv: f32 = if (amax > 0.0) (127.0 / amax) else 0.0;
    for (src_f16, 0..) |b, i| {
        const q = std.math.clamp(@as(i32, @intFromFloat(@round(f16BitsToF32(b) * inv))), -127, 127);
        dst_i8[i] = @intCast(q);
    }
    return sc;
}

fn quantKvRowGroup32(src_f16: []const u16, dst_rec: []u8) void {
    const hd = src_f16.len;
    const n_grp = hd / 32;
    for (0..n_grp) |g| {
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        for (0..32) |j| {
            const v = f16BitsToF32(src_f16[g * 32 + j]);
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const zero = 0.5 * (lo + hi);
        const scale = @max((hi - lo) * (1.0 / 254.0), 1.0e-6);
        const sc_b = f32ToF16Bits(scale);
        const zp_b = f32ToF16Bits(zero);
        const s_q = f16BitsToF32(sc_b);
        const z_q = f16BitsToF32(zp_b);
        const meta_word: u32 = @as(u32, sc_b) | (@as(u32, zp_b) << 16);
        std.mem.writeInt(u32, dst_rec[hd + g * 4 ..][0..4], meta_word, .little);
        for (0..32) |j| {
            const v = f16BitsToF32(src_f16[g * 32 + j]);
            const q = std.math.clamp(@as(i32, @intFromFloat(@round((v - z_q) / s_q))), -127, 127);
            dst_rec[g * 32 + j] = @bitCast(@as(i8, @intCast(q)));
        }
    }
}

fn kirSplitKRange(total: usize, split_k: usize, sp: usize) struct { start: usize, end: usize } {
    return .{
        .start = (sp * total) / split_k,
        .end = ((sp + 1) * total) / split_k,
    };
}

test "abi struct sizes match hix2_deepseek41_abi.h static_asserts" {
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(Hix2Ds41IndexerQuantI8Args));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(Hix2Ds41IndexerScoreI8Args));
    try std.testing.expectEqual(@as(usize, 104), @sizeOf(Hix2Ds41IndexerTopkRadixArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(Hix2Ds41KvQuantI8G32Args));
    try std.testing.expectEqual(@as(usize, 120), @sizeOf(Hix2Ds41SparseMlaMqaArgs));
    try std.testing.expectEqual(@as(u32, 1), HIX2_DS41_MLA_FLAG_MAIN_KV_I8);
}

test "scoreOrd monotonicity and non-finite mapping" {
    try std.testing.expectEqual(@as(u32, 0), scoreOrd(-std.math.inf(f32)));
    try std.testing.expectEqual(@as(u32, 0), scoreOrd(std.math.inf(f32)));
    try std.testing.expectEqual(@as(u32, 0), scoreOrd(std.math.nan(f32)));
    try std.testing.expectEqual(scoreOrd(-0.0), scoreOrd(0.0));
    const ordered = [_]f32{ -1.0e20, -10.5, -1.0e-38, -0.0, 1.0e-38, 0.25, 1.0, 1.000001, 1.0e20 };
    for (1..ordered.len) |i| {
        try std.testing.expect(scoreOrd(ordered[i - 1]) < scoreOrd(ordered[i]));
    }
}

test "radix topk exact parity: random, top-24-bit ties, non-finite fill, and candidate list modes" {
    const allocator = std.testing.allocator;
    var rng: u32 = 0xD541_A110;

    // 1. Dense random scores with negative values and -inf entries.
    const n_dense: usize = 16_384;
    const k_sel: usize = 512;
    const scores = try allocator.alloc(f32, n_dense);
    defer allocator.free(scores);
    for (scores, 0..) |*v, i| {
        v.* = if (i % 11 == 0) -std.math.inf(f32) else randSignedF32(&rng, 5.0);
    }
    const got = try allocator.alloc(i32, k_sel);
    defer allocator.free(got);
    const exp = try allocator.alloc(i32, k_sel);
    defer allocator.free(exp);
    const res = try simRadixTopk(allocator, scores, n_dense, k_sel, 0, null, 0, 8, got, null, null);
    try oracleTopk(allocator, scores, n_dense, k_sel, 0, null, exp);
    try std.testing.expect(res.passes_used <= 3);
    try std.testing.expectEqualSlices(i32, exp, got);

    // 2. Force conditional Pass 3 (many distinct floats sharing top 24 bits).
    const n_lsb: usize = 2048;
    const lsb_scores = try allocator.alloc(f32, n_lsb);
    defer allocator.free(lsb_scores);
    const base_bits: u32 = @bitCast(@as(f32, 1.5));
    for (lsb_scores, 0..) |*v, i| {
        v.* = @bitCast((base_bits & 0xFFFF_FF00) | (xorshift32(&rng) & 0xFF));
        _ = i;
    }
    const got_lsb = try allocator.alloc(i32, 257);
    defer allocator.free(got_lsb);
    const exp_lsb = try allocator.alloc(i32, 257);
    defer allocator.free(exp_lsb);
    const res_lsb = try simRadixTopk(allocator, lsb_scores, n_lsb, 257, 0, null, 0, 8, got_lsb, null, null);
    try oracleTopk(allocator, lsb_scores, n_lsb, 257, 0, null, exp_lsb);
    try std.testing.expectEqual(@as(u32, 3), res_lsb.passes_used);
    try std.testing.expectEqualSlices(i32, exp_lsb, got_lsb);

    // 3. Deterministic ascending-index tie-break + candidate block mask & compact list export.
    const tie_n: usize = 4096;
    const tie_k: usize = 600;
    const tie_sc = try allocator.alloc(f32, tie_n);
    defer allocator.free(tie_sc);
    @memset(tie_sc, 2.5);
    for (0..100) |hi| tie_sc[3000 + hi * 8] = 10.0;
    const tie_got = try allocator.alloc(i32, tie_k);
    defer allocator.free(tie_got);
    const tie_exp = try allocator.alloc(i32, tie_k);
    defer allocator.free(tie_exp);
    const tie_mask = try allocator.alloc(u8, tie_n);
    defer allocator.free(tie_mask);
    const cand_cap: usize = 128 * 8;
    const cand_idx = try allocator.alloc(i32, cand_cap);
    defer allocator.free(cand_idx);
    const tie_res = try simRadixTopk(allocator, tie_sc, tie_n, tie_k, 0, null, 128, 8, tie_got, tie_mask, cand_idx);
    try oracleTopk(allocator, tie_sc, tie_n, tie_k, 0, null, tie_exp);
    try std.testing.expectEqualSlices(i32, tie_exp, tie_got);
    try std.testing.expectEqual(@as(u32, 1024), tie_res.cand_count);
    for (0..27 * 8) |r| try std.testing.expectEqual(@as(u8, 1), tie_mask[r]);
    for (27 * 8..3000) |r| try std.testing.expectEqual(@as(u8, 0), tie_mask[r]);
    // Ensure compact list contains exact same set of rows as tie_mask.
    var seen: usize = 0;
    for (cand_idx[0..tie_res.cand_count]) |r| {
        try std.testing.expect(r >= 0 and r < @as(i32, @intCast(tie_n)));
        try std.testing.expectEqual(@as(u8, 1), tie_mask[@intCast(r)]);
        seen += 1;
    }
    try std.testing.expectEqual(@as(usize, 1024), seen);

    // 4. Compact candidate list gather mode (cand_mode = 1) with invalid (-1) slots.
    const c_list = try allocator.alloc(i32, 1200);
    defer allocator.free(c_list);
    for (c_list, 0..) |*r, j| {
        r.* = if (j % 17 == 0) -1 else @intCast((j * 13) % n_dense);
    }
    const got_c1 = try allocator.alloc(i32, 300);
    defer allocator.free(got_c1);
    const exp_c1 = try allocator.alloc(i32, 300);
    defer allocator.free(exp_c1);
    _ = try simRadixTopk(allocator, scores, n_dense, 300, 1, c_list, 0, 8, got_c1, null, null);
    try oracleTopk(allocator, scores, n_dense, 300, 1, c_list, exp_c1);
    try std.testing.expectEqualSlices(i32, exp_c1, got_c1);

    // 5. Compact packed-score mode (cand_mode = 2).
    const packed_sc = try allocator.alloc(f32, c_list.len);
    defer allocator.free(packed_sc);
    for (c_list, 0..) |r, j| {
        packed_sc[j] = if (r < 0) -std.math.inf(f32) else scores[@intCast(r)];
    }
    const got_c2 = try allocator.alloc(i32, 300);
    defer allocator.free(got_c2);
    _ = try simRadixTopk(allocator, packed_sc, n_dense, 300, 2, c_list, 0, 8, got_c2, null, null);
    try std.testing.expectEqualSlices(i32, exp_c1, got_c2);
}

test "indexer INT8 sdot4 bm64 ReLU homogeneity, causal mask, and FP16 reference accuracy" {
    const allocator = std.testing.allocator;
    var rng: u32 = 0x1D8B_6412;

    const m_tokens: usize = 67; // exercises full BM=64 tile + partial tail tile
    const kv_len: usize = 139; // exercises full BN=128 tile + partial tail tile
    const n_heads: usize = 32;
    const head_dim: usize = 128;
    const start_pos: usize = 80;
    const ratio: usize = 2;
    const w_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(n_heads * head_dim)));

    const q_f16 = try allocator.alloc(u16, m_tokens * n_heads * head_dim);
    defer allocator.free(q_f16);
    const k_f16 = try allocator.alloc(u16, kv_len * head_dim);
    defer allocator.free(k_f16);
    const w_f16 = try allocator.alloc(u16, m_tokens * n_heads);
    defer allocator.free(w_f16);
    const cand_mask = try allocator.alloc(u8, m_tokens * kv_len);
    defer allocator.free(cand_mask);

    for (q_f16) |*v| v.* = f32ToF16Bits(randSignedF32(&rng, 0.25));
    for (k_f16) |*v| v.* = f32ToF16Bits(randSignedF32(&rng, 0.25));
    for (w_f16) |*v| v.* = f32ToF16Bits(randSignedF32(&rng, 0.5)); // includes negative weights
    for (0..m_tokens) |mi| {
        for (0..kv_len) |ri| {
            cand_mask[mi * kv_len + ri] = @intFromBool(((mi * 7 + ri * 13) % 4) != 0);
        }
    }

    const q_i8 = try allocator.alloc(i8, q_f16.len);
    defer allocator.free(q_i8);
    const q_sc = try allocator.alloc(f32, m_tokens * n_heads);
    defer allocator.free(q_sc);
    for (0..m_tokens * n_heads) |row| {
        q_sc[row] = quantRowSymI8(q_f16[row * head_dim ..][0..head_dim], q_i8[row * head_dim ..][0..head_dim]);
    }
    const k_i8 = try allocator.alloc(i8, k_f16.len);
    defer allocator.free(k_i8);
    const k_sc = try allocator.alloc(f32, kv_len);
    defer allocator.free(k_sc);
    for (0..kv_len) |row| {
        k_sc[row] = quantRowSymI8(k_f16[row * head_dim ..][0..head_dim], k_i8[row * head_dim ..][0..head_dim]);
    }

    var max_homog_err: f64 = 0.0;
    var max_fp16_err: f64 = 0.0;
    var active_cnt: usize = 0;
    for (0..m_tokens) |mi| {
        const c_len = @min((start_pos + mi + 1) / ratio, kv_len);
        for (0..kv_len) |ri| {
            if (ri >= c_len or cand_mask[mi * kv_len + ri] == 0) continue;
            var acc_hoisted: f32 = 0.0;
            var acc_exact_i8: f64 = 0.0;
            var acc_fp16: f64 = 0.0;
            for (0..n_heads) |h| {
                const q_off = (mi * n_heads + h) * head_dim;
                const w = f16BitsToF32(w_f16[mi * n_heads + h]) * w_scale;
                var dot_i32: i32 = 0;
                var dot_f64: f64 = 0.0;
                for (0..head_dim) |d| {
                    dot_i32 += @as(i32, q_i8[q_off + d]) * @as(i32, k_i8[ri * head_dim + d]);
                    dot_f64 += @as(f64, f16BitsToF32(q_f16[q_off + d])) * @as(f64, f16BitsToF32(k_f16[ri * head_dim + d]));
                }
                const qw = w * q_sc[mi * n_heads + h];
                acc_hoisted += @as(f32, @floatFromInt(@max(dot_i32, 0))) * qw;
                const deq_dot = @as(f64, @floatFromInt(dot_i32)) * @as(f64, q_sc[mi * n_heads + h]) * @as(f64, k_sc[ri]);
                acc_exact_i8 += @max(deq_dot, 0.0) * @as(f64, w);
                acc_fp16 += @max(dot_f64, 0.0) * @as(f64, w);
            }
            const got_sc: f64 = @as(f64, acc_hoisted * k_sc[ri]);
            max_homog_err = @max(max_homog_err, @abs(got_sc - acc_exact_i8));
            max_fp16_err = @max(max_fp16_err, @abs(got_sc - acc_fp16));
            active_cnt += 1;
        }
    }
    try std.testing.expect(active_cnt > 0);
    // Exact positive-homogeneity identity holds to FP32 rounding even with negative weights.
    try std.testing.expect(max_homog_err < 1.0e-5);
    // Symmetric INT8 per-head/per-row tracks FP16 closely across 32 heads x 128 dims.
    try std.testing.expect(max_fp16_err < 2.0e-2);
}

test "sparse_mla_mqa8 split-K combine & INT8 per-32 compressed KV gather parity" {
    const allocator = std.testing.allocator;
    var rng: u32 = 0x5A17_9E32;

    const n_heads: usize = 8; // TP=8 local heads
    const head_dim: usize = 512;
    const window_cap: usize = 128;
    const start_pos: usize = 192;
    const ratio: usize = 2;
    const sel_k: usize = 64;
    const main_cap: usize = 96;
    const rec_bytes = head_dim + 4 * (head_dim / 32); // 576 B/row = 9x64B cachelines
    try std.testing.expectEqual(@as(usize, 576), rec_bytes);
    try std.testing.expectEqual(@as(usize, 0), rec_bytes % 64);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const q_f16 = try allocator.alloc(u16, n_heads * head_dim);
    defer allocator.free(q_f16);
    const win_f16 = try allocator.alloc(u16, window_cap * head_dim);
    defer allocator.free(win_f16);
    const main_f16 = try allocator.alloc(u16, main_cap * head_dim);
    defer allocator.free(main_f16);
    const main_i8 = try allocator.alloc(u8, main_cap * rec_bytes);
    defer allocator.free(main_i8);
    const sink = try allocator.alloc(f32, n_heads);
    defer allocator.free(sink);
    const sel = try allocator.alloc(i32, sel_k);
    defer allocator.free(sel);

    for (q_f16) |*v| v.* = f32ToF16Bits(randSignedF32(&rng, 0.25));
    for (win_f16) |*v| v.* = f32ToF16Bits(randSignedF32(&rng, 0.25));
    for (main_f16) |*v| v.* = f32ToF16Bits(randSignedF32(&rng, 0.25));
    for (0..main_cap) |r| {
        quantKvRowGroup32(main_f16[r * head_dim ..][0..head_dim], main_i8[r * rec_bytes ..][0..rec_bytes]);
    }
    for (sink) |*v| v.* = randSignedF32(&rng, 0.5);
    for (sel, 0..) |*s, i| s.* = if (i % 9 == 4) -1 else @intCast((i * 5) % main_cap);

    const swa_count = @min(start_pos + 1, window_cap);
    const swa_first = start_pos + 1 - swa_count;
    const total_keys = swa_count + sel_k;

    // Reference FP16 online-softmax attention (matches split_k = 1).
    const ref_f16 = try allocator.alloc(f64, n_heads * head_dim);
    defer allocator.free(ref_f16);
    for (0..n_heads) |h| {
        var high: f64 = -1.0e30;
        var denom: f64 = 0.0;
        var acc: [head_dim]f64 = @splat(0.0);
        for (0..total_keys) |ki| {
            const key_row: []const u16 = if (ki < swa_count)
                win_f16[((swa_first + ki) % window_cap) * head_dim ..][0..head_dim]
            else blk: {
                const cr = sel[ki - swa_count];
                if (cr < 0) continue;
                break :blk main_f16[@as(usize, @intCast(cr)) * head_dim ..][0..head_dim];
            };
            var dot: f64 = 0.0;
            for (0..head_dim) |d| dot += @as(f64, f16BitsToF32(q_f16[h * head_dim + d])) * @as(f64, f16BitsToF32(key_row[d]));
            const score = dot * @as(f64, scale);
            const nh = @max(high, score);
            const corr = @exp(high - nh);
            const p = @exp(score - nh);
            denom = denom * corr + p;
            high = nh;
            for (0..head_dim) |d| acc[d] = acc[d] * corr + p * @as(f64, f16BitsToF32(key_row[d]));
        }
        const mh = @max(high, @as(f64, sink[h]));
        const cw = @exp(high - mh);
        const td = @exp(@as(f64, sink[h]) - mh) + denom * cw;
        for (0..head_dim) |d| ref_f16[h * head_dim + d] = (acc[d] * cw) / td;
    }

    // Quantize Q per-32 for INT8 main_kv_va path.
    const n_grp = head_dim / 32;
    const q_i8 = try allocator.alloc(i8, n_heads * head_dim);
    defer allocator.free(q_i8);
    const q_sc = try allocator.alloc(f32, n_heads * n_grp);
    defer allocator.free(q_sc);
    const q_sum = try allocator.alloc(f32, n_heads * n_grp);
    defer allocator.free(q_sum);
    for (0..n_heads) |h| {
        for (0..n_grp) |g| {
            var amax: f32 = 0.0;
            var fsum: f32 = 0.0;
            for (0..32) |j| {
                const v = f16BitsToF32(q_f16[h * head_dim + g * 32 + j]);
                amax = @max(amax, @abs(v));
                fsum += v;
            }
            q_sc[h * n_grp + g] = amax * (1.0 / 127.0);
            q_sum[h * n_grp + g] = fsum;
            const inv: f32 = if (amax > 0.0) (127.0 / amax) else 0.0;
            for (0..32) |j| {
                const v = f16BitsToF32(q_f16[h * head_dim + g * 32 + j]);
                q_i8[h * head_dim + g * 32 + j] = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(v * inv))), -127, 127));
            }
        }
    }
    _ = ratio;

    // Verify split_k = 1, 16, 32, 72 for BOTH FP16 and INT8 per-32 compressed KV gather.
    const splits = [_]usize{ 1, 16, 32, 72 };
    for (splits) |split_k| {
        const part_o = try allocator.alloc(f32, split_k * n_heads * head_dim);
        defer allocator.free(part_o);
        const part_h = try allocator.alloc(f32, split_k * n_heads);
        defer allocator.free(part_h);
        const part_d = try allocator.alloc(f32, split_k * n_heads);
        defer allocator.free(part_d);

        inline for ([_]bool{ false, true }) |use_i8| {
            for (0..split_k) |sp| {
                const rng_sp = kirSplitKRange(total_keys, split_k, sp);
                for (0..n_heads) |h| {
                    var high: f32 = -1.0e30;
                    var denom: f32 = 0.0;
                    var acc: [head_dim]f32 = @splat(0.0);
                    for (rng_sp.start..rng_sp.end) |ki| {
                        var score: f32 = 0.0;
                        if (ki < swa_count) {
                            const key_row = win_f16[((swa_first + ki) % window_cap) * head_dim ..][0..head_dim];
                            var dot: f32 = 0.0;
                            for (0..head_dim) |d| dot += f16BitsToF32(q_f16[h * head_dim + d]) * f16BitsToF32(key_row[d]);
                            score = dot * scale;
                            const nh = @max(high, score);
                            const corr = @exp(high - nh);
                            const p = @exp(score - nh);
                            denom = denom * corr + p;
                            high = nh;
                            for (0..head_dim) |d| acc[d] = acc[d] * corr + p * f16BitsToF32(key_row[d]);
                        } else {
                            const cr = sel[ki - swa_count];
                            if (cr < 0) continue;
                            if (!use_i8) {
                                const key_row = main_f16[@as(usize, @intCast(cr)) * head_dim ..][0..head_dim];
                                var dot: f32 = 0.0;
                                for (0..head_dim) |d| dot += f16BitsToF32(q_f16[h * head_dim + d]) * f16BitsToF32(key_row[d]);
                                score = dot * scale;
                                const nh = @max(high, score);
                                const corr = @exp(high - nh);
                                const p = @exp(score - nh);
                                denom = denom * corr + p;
                                high = nh;
                                for (0..head_dim) |d| acc[d] = acc[d] * corr + p * f16BitsToF32(key_row[d]);
                            } else {
                                const rec = main_i8[@as(usize, @intCast(cr)) * rec_bytes ..][0..rec_bytes];
                                var dot: f32 = 0.0;
                                for (0..n_grp) |g| {
                                    const mw = std.mem.readInt(u32, rec[head_dim + g * 4 ..][0..4], .little);
                                    const k_sc = f16BitsToF32(@truncate(mw));
                                    const k_zp = f16BitsToF32(@truncate(mw >> 16));
                                    var gd: i32 = 0;
                                    for (0..32) |j| {
                                        const kb: i8 = @bitCast(rec[g * 32 + j]);
                                        gd += @as(i32, q_i8[h * head_dim + g * 32 + j]) * @as(i32, kb);
                                    }
                                    dot += k_zp * q_sum[h * n_grp + g] + (q_sc[h * n_grp + g] * k_sc) * @as(f32, @floatFromInt(gd));
                                }
                                score = dot * scale;
                                const nh = @max(high, score);
                                const corr = @exp(high - nh);
                                const p = @exp(score - nh);
                                denom = denom * corr + p;
                                high = nh;
                                for (0..n_grp) |g| {
                                    const mw = std.mem.readInt(u32, rec[head_dim + g * 4 ..][0..4], .little);
                                    const k_sc = f16BitsToF32(@truncate(mw));
                                    const k_zp = f16BitsToF32(@truncate(mw >> 16));
                                    const p_sc = p * k_sc;
                                    const p_zp = p * k_zp;
                                    for (0..32) |j| {
                                        const kb: i8 = @bitCast(rec[g * 32 + j]);
                                        const idx = g * 32 + j;
                                        acc[idx] = acc[idx] * corr + p_zp + p_sc * @as(f32, @floatFromInt(kb));
                                    }
                                }
                            }
                        }
                    }
                    const lse_i = sp * n_heads + h;
                    part_h[lse_i] = if (denom > 0.0) high else -1.0e30;
                    part_d[lse_i] = denom;
                    if (denom > 0.0) @memcpy(part_o[lse_i * head_dim ..][0..head_dim], &acc);
                }
            }

            // Combine across split_k + sink.
            var max_err: f64 = 0.0;
            for (0..n_heads) |h| {
                var mh: f32 = sink[h];
                for (0..split_k) |sp| {
                    const lse_i = sp * n_heads + h;
                    if (part_d[lse_i] > 0.0) mh = @max(mh, part_h[lse_i]);
                }
                var td: f32 = @exp(sink[h] - mh);
                var acc: [head_dim]f32 = @splat(0.0);
                for (0..split_k) |sp| {
                    const lse_i = sp * n_heads + h;
                    if (part_d[lse_i] > 0.0) {
                        const wt = @exp(part_h[lse_i] - mh);
                        td += part_d[lse_i] * wt;
                        const po = part_o[lse_i * head_dim ..][0..head_dim];
                        for (0..head_dim) |d| acc[d] += po[d] * wt;
                    }
                }
                const inv_d = 1.0 / td;
                for (0..head_dim) |d| {
                    const got: f64 = @as(f64, acc[d] * inv_d);
                    max_err = @max(max_err, @abs(got - ref_f16[h * head_dim + d]));
                }
            }
            try std.testing.expect(max_err < (if (use_i8) @as(f64, 5.0e-3) else @as(f64, 1.0e-5)));
        }
    }
}
