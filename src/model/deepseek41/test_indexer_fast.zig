//! Standalone CPU reference parity suite for DeepSeek-V4.1 fast indexer & INT8-KV Split-K MLA kernels.
//! Mirrors the exact math in `kernels/hip/deepseek41/dsv41_sparse_mla.hip` and validates
//! ABI layouts from `abi/deepseek41/hix2_deepseek41_abi.h` without requiring GPU hardware.
//!
//! Run:
//!   `zig test src/model/deepseek41/test_indexer_fast.zig`

const std = @import("std");

const HIX2_DS41_MLA_FLAG_MAIN_KV_I8: u32 = 1;
const HIX2_DS41_IDX_FAST_BM: u32 = 32;
const HIX2_DS41_IDX_FAST_BN: u32 = 64;
const HIX2_DS41_IDX_FAST_HTILE: u32 = 4;
const HIX2_DS41_TOPK_COARSE_BLOCKS: u32 = 256;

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

const Hix2Ds41IndexerScoreI8CompactArgs = extern struct {
    q_i8_va: u64,
    q_sc_va: u64,
    weights_va: u64,
    k_i8_va: u64,
    k_sc_va: u64,
    in_cand_idx_va: u64,
    in_cand_cnt_va: u64,
    out_scores_va: u64,
    m_tokens: u32,
    kv_len: u32,
    in_cand_stride: u32,
    n_heads: u32,
    head_dim: u32,
    start_pos: u32,
    ratio: u32,
    weight_scale: f32,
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
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(Hix2Ds41IndexerScoreI8CompactArgs));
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

test "wave3c pillar 2: ABI constants and exact LDS occupancy budgets (gfx1030 64 KiB/CU)" {
    const lds_cu: usize = 65_536;
    const k4: usize = 128 / 4;

    // BM32xBN64 H_TILE=4 dense indexer scorer -> <= 32 KiB (2 WGs/CU).
    const idx_fast_lds = (k4 * HIX2_DS41_IDX_FAST_BN + HIX2_DS41_IDX_FAST_HTILE * k4 * HIX2_DS41_IDX_FAST_BM) * @sizeOf(u32) +
        (HIX2_DS41_IDX_FAST_HTILE * HIX2_DS41_IDX_FAST_BM + HIX2_DS41_IDX_FAST_BN) * @sizeOf(f32) +
        HIX2_DS41_IDX_FAST_BM * (HIX2_DS41_IDX_FAST_BN / 32) * @sizeOf(u32) + @sizeOf(u32);
    try std.testing.expectEqual(@as(usize, 25_604), idx_fast_lds);
    try std.testing.expect(idx_fast_lds <= lds_cu / 2);

    // Double-buffered Ds41MlaSmem<true> (INT8 g32) -> 9,232 B (<= 10 KiB, 4+ WGs/CU).
    const mla_i8_union = @max(@as(usize, 8 * 128 * 8), @as(usize, 2 * 8 * 128 * 4 + 2 * 8 * 16 * 4));
    const mla_i8_lds = mla_i8_union + 2 * 8;
    try std.testing.expectEqual(@as(usize, 9_232), mla_i8_lds);
    try std.testing.expect(mla_i8_lds <= 10 * 1024);

    // Double-buffered Ds41MlaSmem<false> (FP16) -> 16,400 B (<= 18 KiB, 3 WGs/CU).
    const mla_f16_lds: usize = 2 * 8 * 128 * 8 + 2 * 8;
    try std.testing.expectEqual(@as(usize, 16_400), mla_f16_lds);
    try std.testing.expect(mla_f16_lds <= 18 * 1024);

    // Ds41TopkShared with coarse bmax_hi/bmin_hi[256] -> 17,468 B (<= 21,845 B, 3 WGs/CU).
    const topk_lds = HIST_BINS * @sizeOf(u32) + HIX2_DS41_TOPK_COARSE_BLOCKS * @sizeOf(u16) * 2 + 8 * @sizeOf(u32) + 7 * @sizeOf(u32);
    try std.testing.expectEqual(@as(usize, 17_468), topk_lds);
    try std.testing.expect(topk_lds <= lds_cu / 3);
}

const CoarseTopkStats = struct {
    passes_used: u32,
    p2_blocks: u32,
    p2_skipped: u32,
    emit_blind: u32,
    emit_skipped: u32,
};

/// Mirrors the exact Wave32 coarse bmax_hi/bmin_hi (>> 16) pruning in `ds41_indexer_topk_radix_impl`.
fn simRadixTopkCoarse(
    allocator: std.mem.Allocator,
    scores: []const f32,
    count: usize,
    topk: usize,
    cand_mode: u32,
    in_cand_idx: ?[]const i32,
    out_indices: []i32,
) !CoarseTopkStats {
    var hist: [HIST_BINS]u32 = undefined;
    var lsb_hist: [LSB_BINS]u32 = undefined;
    var bmax_hi: [HIX2_DS41_TOPK_COARSE_BLOCKS]u16 = @splat(0);
    var bmin_hi: [HIX2_DS41_TOPK_COARSE_BLOCKS]u16 = @splat(0xFFFF);
    var stats = CoarseTopkStats{ .passes_used = 0, .p2_blocks = 0, .p2_skipped = 0, .emit_blind = 0, .emit_skipped = 0 };

    const use_cand = (cand_mode != 0 and in_cand_idx != null);
    const eff_n = if (use_cand) in_cand_idx.?.len else count;
    const k_sel = @min(eff_n, topk);
    const sc_aligned4 = !use_cand;
    const n4 = eff_n >> 2;
    const use_coarse = eff_n >= 1024;
    const eff_n4 = (eff_n + 3) >> 2;
    const block_v4_raw = if (use_coarse) (eff_n4 + HIX2_DS41_TOPK_COARSE_BLOCKS - 1) / HIX2_DS41_TOPK_COARSE_BLOCKS else 0;
    const block_v4 = if (block_v4_raw > 0) block_v4_raw else 1;
    const n_coarse = if (use_coarse) (n4 + block_v4 - 1) / block_v4 else 0;
    const block_rows = block_v4 << 2;
    const n_coarse_gen = if (use_coarse) (eff_n + block_rows - 1) / block_rows else 0;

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

    // Pass 1: collect exact per-block top-16-bit bounds.
    @memset(&hist, 0);
    stats.passes_used += 1;
    if (sc_aligned4 and use_coarse) {
        for (0..n_coarse) |b| {
            const v0 = b * block_v4;
            const v1 = @min(v0 + block_v4, n4);
            var bmx: u32 = 0;
            var bmn: u32 = 0xFFFF_FFFF;
            for (v0..v1) |v_i| {
                const base = v_i << 2;
                inline for (0..4) |c| {
                    const k = scoreOrd(scores[base + c]);
                    if (k != 0) hist[k >> SHIFT1] += 1;
                    bmx = @max(bmx, k);
                    bmn = @min(bmn, k);
                }
            }
            if (b + 1 == n_coarse) {
                for ((n4 << 2)..eff_n) |r| {
                    const k = scoreOrd(scores[r]);
                    if (k != 0) hist[k >> SHIFT1] += 1;
                    bmx = @max(bmx, k);
                    bmn = @min(bmn, k);
                }
            }
            bmax_hi[b] = @truncate(bmx >> 16);
            bmin_hi[b] = if (bmn <= bmx) @truncate(bmn >> 16) else 0xFFFF;
        }
    } else if (use_coarse) {
        for (0..n_coarse_gen) |b| {
            const j0 = b * block_rows;
            const j1 = @min(j0 + block_rows, eff_n);
            var bmx: u32 = 0;
            var bmn: u32 = 0xFFFF_FFFF;
            for (j0..j1) |j| {
                var k: u32 = 0;
                if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                    k = e.key;
                    if (k != 0) hist[k >> SHIFT1] += 1;
                }
                bmx = @max(bmx, k);
                bmn = @min(bmn, k);
            }
            bmax_hi[b] = @truncate(bmx >> 16);
            bmin_hi[b] = if (bmn <= bmx) @truncate(bmn >> 16) else 0xFFFF;
        }
    } else {
        for (0..eff_n) |j| {
            if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                if (e.key != 0) hist[e.key >> SHIFT1] += 1;
            }
        }
    }

    const overlaps = struct {
        fn ok(mx: []const u16, mn: []const u16, b: usize, lo: u32, hi: u32) bool {
            return !(@as(u32, mx[b]) < lo or @as(u32, mn[b]) > hi);
        }
    }.ok;

    const p1 = pickDescBucket(&hist, @intCast(k_sel));
    var thresh_ord: u32 = 0;
    if (!p1.early) {
        if (hist[p1.win] == p1.rem_k) {
            thresh_ord = p1.win << SHIFT1;
        } else {
            const b1_lo_hi = p1.win << (SHIFT1 - 16);
            const b1_hi_hi = b1_lo_hi | ((@as(u32, 1) << (SHIFT1 - 16)) - 1);
            @memset(&hist, 0);
            stats.passes_used += 1;
            if (sc_aligned4 and use_coarse) {
                for (0..n_coarse) |b| {
                    stats.p2_blocks += 1;
                    if (!overlaps(&bmax_hi, &bmin_hi, b, b1_lo_hi, b1_hi_hi)) {
                        stats.p2_skipped += 1;
                        continue;
                    }
                    const v0 = b * block_v4;
                    const v1 = @min(v0 + block_v4, n4);
                    for (v0..v1) |v_i| {
                        const base = v_i << 2;
                        inline for (0..4) |c| {
                            const k = scoreOrd(scores[base + c]);
                            if ((k >> SHIFT1) == p1.win) hist[(k >> SHIFT2) & BIN_MASK] += 1;
                        }
                    }
                    if (b + 1 == n_coarse) {
                        for ((n4 << 2)..eff_n) |r| {
                            const k = scoreOrd(scores[r]);
                            if ((k >> SHIFT1) == p1.win) hist[(k >> SHIFT2) & BIN_MASK] += 1;
                        }
                    }
                }
            } else if (use_coarse) {
                for (0..n_coarse_gen) |b| {
                    stats.p2_blocks += 1;
                    if (!overlaps(&bmax_hi, &bmin_hi, b, b1_lo_hi, b1_hi_hi)) {
                        stats.p2_skipped += 1;
                        continue;
                    }
                    const j0 = b * block_rows;
                    const j1 = @min(j0 + block_rows, eff_n);
                    for (j0..j1) |j| {
                        if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                            if ((e.key >> SHIFT1) == p1.win) hist[(e.key >> SHIFT2) & BIN_MASK] += 1;
                        }
                    }
                }
            } else {
                for (0..eff_n) |j| {
                    if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                        if ((e.key >> SHIFT1) == p1.win) hist[(e.key >> SHIFT2) & BIN_MASK] += 1;
                    }
                }
            }
            const p2 = pickDescBucket(&hist, p1.rem_k);
            if (!p2.early) {
                if (hist[p2.win] == p2.rem_k or hist[p2.win] <= 1) {
                    thresh_ord = (p1.win << SHIFT1) | (p2.win << SHIFT2);
                } else {
                    const pref2 = (p1.win << RADIX_BITS) | p2.win;
                    const p2_hi = pref2 >> (16 - SHIFT2);
                    @memset(&lsb_hist, 0);
                    stats.passes_used += 1;
                    if (sc_aligned4 and use_coarse) {
                        for (0..n_coarse) |b| {
                            if (!overlaps(&bmax_hi, &bmin_hi, b, p2_hi, p2_hi)) continue;
                            const v0 = b * block_v4;
                            const v1 = @min(v0 + block_v4, n4);
                            for (v0..v1) |v_i| {
                                const base = v_i << 2;
                                inline for (0..4) |c| {
                                    const k = scoreOrd(scores[base + c]);
                                    if ((k >> SHIFT2) == pref2) lsb_hist[k & LSB_MASK] += 1;
                                }
                            }
                            if (b + 1 == n_coarse) {
                                for ((n4 << 2)..eff_n) |r| {
                                    const k = scoreOrd(scores[r]);
                                    if ((k >> SHIFT2) == pref2) lsb_hist[k & LSB_MASK] += 1;
                                }
                            }
                        }
                    } else if (use_coarse) {
                        for (0..n_coarse_gen) |b| {
                            if (!overlaps(&bmax_hi, &bmin_hi, b, p2_hi, p2_hi)) continue;
                            const j0 = b * block_rows;
                            const j1 = @min(j0 + block_rows, eff_n);
                            for (j0..j1) |j| {
                                if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                                    if ((e.key >> SHIFT2) == pref2) lsb_hist[e.key & LSB_MASK] += 1;
                                }
                            }
                        }
                    } else {
                        for (0..eff_n) |j| {
                            if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                                if ((e.key >> SHIFT2) == pref2) lsb_hist[e.key & LSB_MASK] += 1;
                            }
                        }
                    }
                    const p3 = pickDescBucket(&lsb_hist, p2.rem_k);
                    thresh_ord = (p1.win << SHIFT1) | (p2.win << SHIFT2) | p3.win;
                }
            }
        }
    }

    const t_hi = thresh_ord >> 16;
    var emitted: usize = 0;
    if (sc_aligned4 and use_coarse) {
        for (0..n_coarse) |b| {
            if (@as(u32, bmax_hi[b]) < t_hi) {
                stats.emit_skipped += 1;
                continue;
            }
            const v0 = b * block_v4;
            const v1 = @min(v0 + block_v4, n4);
            if (@as(u32, bmin_hi[b]) > t_hi) {
                stats.emit_blind += 1;
                const r0 = v0 << 2;
                const r1 = if (b + 1 == n_coarse) eff_n else (v1 << 2);
                for (r0..r1) |r| {
                    if (emitted < k_sel) {
                        out_indices[emitted] = @intCast(r);
                        emitted += 1;
                    }
                }
                continue;
            }
            for (v0..v1) |v_i| {
                const base = v_i << 2;
                inline for (0..4) |c| {
                    if (scoreOrd(scores[base + c]) > thresh_ord and emitted < k_sel) {
                        out_indices[emitted] = @intCast(base + c);
                        emitted += 1;
                    }
                }
            }
            if (b + 1 == n_coarse) {
                for ((n4 << 2)..eff_n) |r| {
                    if (scoreOrd(scores[r]) > thresh_ord and emitted < k_sel) {
                        out_indices[emitted] = @intCast(r);
                        emitted += 1;
                    }
                }
            }
        }
    } else if (use_coarse) {
        for (0..n_coarse_gen) |b| {
            if (@as(u32, bmax_hi[b]) < t_hi) {
                stats.emit_skipped += 1;
                continue;
            }
            const j0 = b * block_rows;
            const j1 = @min(j0 + block_rows, eff_n);
            for (j0..j1) |j| {
                if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                    if (e.key > thresh_ord and emitted < k_sel) {
                        out_indices[emitted] = e.row;
                        emitted += 1;
                    }
                }
            }
        }
    } else {
        for (0..eff_n) |j| {
            if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                if (e.key > thresh_ord and emitted < k_sel) {
                    out_indices[emitted] = e.row;
                    emitted += 1;
                }
            }
        }
    }

    // Pass 4 tie-break (mirrors the fixed wave-0 tail emit outside the block loop).
    if (emitted < k_sel) {
        const need: u32 = @intCast(k_sel - emitted);
        const raw_rb = (eff_n + HIST_BINS - 1) >> RADIX_BITS;
        const row_b = if (raw_rb > 4) ((raw_rb + 3) & ~@as(usize, 3)) else 4;
        @memset(&hist, 0);
        if (sc_aligned4 and use_coarse) {
            for (0..n_coarse) |b| {
                if (!overlaps(&bmax_hi, &bmin_hi, b, t_hi, t_hi)) continue;
                const v0 = b * block_v4;
                const v1 = @min(v0 + block_v4, n4);
                for (v0..v1) |v_i| {
                    const base = v_i << 2;
                    inline for (0..4) |c| {
                        if (scoreOrd(scores[base + c]) == thresh_ord) hist[(base + c) / row_b] += 1;
                    }
                }
                if (b + 1 == n_coarse) {
                    for ((n4 << 2)..eff_n) |r| {
                        if (scoreOrd(scores[r]) == thresh_ord) hist[r / row_b] += 1;
                    }
                }
            }
        } else if (use_coarse) {
            for (0..n_coarse_gen) |b| {
                if (!overlaps(&bmax_hi, &bmin_hi, b, t_hi, t_hi)) continue;
                const j0 = b * block_rows;
                const j1 = @min(j0 + block_rows, eff_n);
                for (j0..j1) |j| {
                    if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                        if (e.key == thresh_ord) hist[j / row_b] += 1;
                    }
                }
            }
        } else {
            for (0..eff_n) |j| {
                if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                    if (e.key == thresh_ord) hist[j / row_b] += 1;
                }
            }
        }
        const ab = pickAscBucket(&hist, need);
        const pre_end = if (ab.win < HIST_BINS) @min(ab.win * row_b, eff_n) else eff_n;
        if (sc_aligned4 and use_coarse) {
            const pre_n4 = @min(pre_end >> 2, n4);
            for (0..n_coarse) |b| {
                const v0 = b * block_v4;
                if (v0 >= pre_n4) break;
                if (!overlaps(&bmax_hi, &bmin_hi, b, t_hi, t_hi)) continue;
                const v1 = @min(v0 + block_v4, pre_n4);
                for (v0..v1) |v_i| {
                    const base = v_i << 2;
                    inline for (0..4) |c| {
                        if (scoreOrd(scores[base + c]) == thresh_ord and emitted < k_sel) {
                            out_indices[emitted] = @intCast(base + c);
                            emitted += 1;
                        }
                    }
                }
            }
            for ((pre_n4 << 2)..pre_end) |r| {
                if (scoreOrd(scores[r]) == thresh_ord and emitted < k_sel) {
                    out_indices[emitted] = @intCast(r);
                    emitted += 1;
                }
            }
        } else if (use_coarse) {
            for (0..n_coarse_gen) |b| {
                const j0 = b * block_rows;
                if (j0 >= pre_end) break;
                if (!overlaps(&bmax_hi, &bmin_hi, b, t_hi, t_hi)) continue;
                const j1 = @min(j0 + block_rows, pre_end);
                for (j0..j1) |j| {
                    if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                        if (e.key == thresh_ord and emitted < k_sel) {
                            out_indices[emitted] = e.row;
                            emitted += 1;
                        }
                    }
                }
            }
        } else {
            for (0..pre_end) |j| {
                if (readEntry(scores, count, cand_mode, in_cand_idx, j)) |e| {
                    if (e.key == thresh_ord and emitted < k_sel) {
                        out_indices[emitted] = e.row;
                        emitted += 1;
                    }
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
    return stats;
}

test "wave3c pillar 2: coarse block-max/min topk exact parity, tail regression, and block skip ratio" {
    const allocator = std.testing.allocator;
    var rng: u32 = 0xC0A2_5E16;

    // 1. Clustered peak scores (realistic softmax/indexer distribution) verify high block skip ratio.
    const n_peak: usize = 16_384;
    const k_peak: usize = 512;
    const peak_sc = try allocator.alloc(f32, n_peak);
    defer allocator.free(peak_sc);
    for (peak_sc, 0..) |*v, i| {
        const block_hot = (i >= 12000 and i < 12768);
        v.* = if (block_hot) 50.0 + randSignedF32(&rng, 5.0) else randSignedF32(&rng, 2.0);
    }
    const got_p = try allocator.alloc(i32, k_peak);
    defer allocator.free(got_p);
    const exp_p = try allocator.alloc(i32, k_peak);
    defer allocator.free(exp_p);
    const st_p = try simRadixTopkCoarse(allocator, peak_sc, n_peak, k_peak, 0, null, got_p);
    try oracleTopk(allocator, peak_sc, n_peak, k_peak, 0, null, exp_p);
    try std.testing.expectEqualSlices(i32, exp_p, got_p);
    try std.testing.expect(st_p.p2_skipped > (st_p.p2_blocks * 9) / 10);
    try std.testing.expect(st_p.emit_skipped > 200);

    // Trigger blind-emit explicitly (k=1024 > 768 hot entries => entire hot blocks have bmin_hi > t_hi).
    const got_b = try allocator.alloc(i32, 1024);
    defer allocator.free(got_b);
    const exp_b = try allocator.alloc(i32, 1024);
    defer allocator.free(exp_b);
    const st_b = try simRadixTopkCoarse(allocator, peak_sc, n_peak, 1024, 0, null, got_b);
    try oracleTopk(allocator, peak_sc, n_peak, 1024, 0, null, exp_b);
    try std.testing.expectEqualSlices(i32, exp_b, got_b);
    try std.testing.expect(st_b.emit_blind > 0);

    // 2. Non-multiple-of-4 tail sizes + Pass 4 tie-break inside mid-array 4-element tail regression.
    const tail_sizes = [_]usize{ 1023, 1027, 2051, 4099 };
    for (tail_sizes) |tn| {
        const ts = try allocator.alloc(f32, tn);
        defer allocator.free(ts);
        @memset(ts, 1.0); // force Pass 4 tie-break across all rows including mid-array tails
        ts[tn - 1] = 5.0;
        ts[tn - 2] = 5.0;
        if (tn >= 1027) ts[102] = 1.0;
        const tk: usize = 603; // non-multiple of 4 to stress pre_end % 4 != 0
        const tgot = try allocator.alloc(i32, tk);
        defer allocator.free(tgot);
        const texp = try allocator.alloc(i32, tk);
        defer allocator.free(texp);
        _ = try simRadixTopkCoarse(allocator, ts, tn, tk, 0, null, tgot);
        try oracleTopk(allocator, ts, tn, tk, 0, null, texp);
        try std.testing.expectEqualSlices(i32, texp, tgot);
    }

    // 3. Forced Pass-3 top-24-bit ties + non-finite entries (NaN, +inf, -inf) + cand_mode=1/2.
    const n_mix: usize = 2050;
    const mix_sc = try allocator.alloc(f32, n_mix);
    defer allocator.free(mix_sc);
    const base_bits: u32 = @bitCast(@as(f32, 2.0));
    for (mix_sc, 0..) |*v, i| {
        if (i % 64 == 0) v.* = -std.math.inf(f32) else if (i % 64 == 1) v.* = std.math.inf(f32) else if (i % 64 == 2) v.* = std.math.nan(f32) else v.* = @bitCast((base_bits & 0xFFFF_FF00) | (xorshift32(&rng) & 0xFF));
    }
    const mgot = try allocator.alloc(i32, 333);
    defer allocator.free(mgot);
    const mexp = try allocator.alloc(i32, 333);
    defer allocator.free(mexp);
    const st_m = try simRadixTopkCoarse(allocator, mix_sc, n_mix, 333, 0, null, mgot);
    try oracleTopk(allocator, mix_sc, n_mix, 333, 0, null, mexp);
    try std.testing.expectEqual(@as(u32, 3), st_m.passes_used);
    try std.testing.expectEqualSlices(i32, mexp, mgot);

    const clist = try allocator.alloc(i32, 1500);
    defer allocator.free(clist);
    for (clist, 0..) |*r, j| r.* = if (j % 19 == 0) -1 else @intCast((j * 17) % n_mix);
    const cgot1 = try allocator.alloc(i32, 300);
    defer allocator.free(cgot1);
    const cgot2 = try allocator.alloc(i32, 300);
    defer allocator.free(cgot2);
    const cexp = try allocator.alloc(i32, 300);
    defer allocator.free(cexp);
    const psc = try allocator.alloc(f32, clist.len);
    defer allocator.free(psc);
    for (clist, 0..) |r, j| psc[j] = if (r < 0) -std.math.inf(f32) else mix_sc[@intCast(r)];
    _ = try simRadixTopkCoarse(allocator, mix_sc, n_mix, 300, 1, clist, cgot1);
    _ = try simRadixTopkCoarse(allocator, psc, n_mix, 300, 2, clist, cgot2);
    try oracleTopk(allocator, mix_sc, n_mix, 300, 1, clist, cexp);
    try std.testing.expectEqualSlices(i32, cexp, cgot1);
    try std.testing.expectEqualSlices(i32, cexp, cgot2);
}

test "wave3c pillar 2: BM32xBN64 H4 swizzle bank-conflict-free proof & partial-head parity" {
    // 1. Prove swz_k (sK[32][64]) and swz_q (sQ[4][32][32]) are bijections and 0-bank-conflict.
    const swz_k = struct {
        fn f(kk: u32, idx: u32) u32 {
            return (((idx >> 1) ^ ((kk >> 2) << 1)) << 1) | (idx & 1);
        }
    }.f;
    const swz_q = struct {
        fn f(kk: u32, idx: u32) u32 {
            return (((idx >> 2) ^ (kk >> 2)) << 2) | (idx & 3);
        }
    }.f;

    for (0..32) |kk_u| {
        const kk: u32 = @intCast(kk_u);
        var seen_k: [64]bool = @splat(false);
        for (0..64) |idx_u| {
            const s = swz_k(kk, @intCast(idx_u));
            try std.testing.expect(s < 64 and !seen_k[s]);
            seen_k[s] = true;
        }
        var seen_q: [32]bool = @splat(false);
        for (0..32) |idx_u| {
            const s = swz_q(kk, @intCast(idx_u));
            try std.testing.expect(s < 32 and !seen_q[s]);
            seen_q[s] = true;
        }
        // Store conflict-free check across every 32-thread wave (tid = l_row * 8 + l_k4).
        for (0..8) |w| {
            var banks_k: [32]bool = @splat(false);
            var banks_q: [32]bool = @splat(false);
            for (0..32) |lane| {
                const tid: u32 = @intCast(w * 32 + lane);
                const l_row = tid >> 3;
                const l_k4 = tid & 7;
                const bk = swz_k(l_k4 * 4, l_row) & 31;
                const bq = swz_q(l_k4 * 4, l_row) & 31;
                try std.testing.expect(!banks_k[bk]);
                try std.testing.expect(!banks_q[bq]);
                banks_k[bk] = true;
                banks_q[bq] = true;
            }
        }
        // Load conflict-free check (uint2 for sK across 8 distinct ln; uint4 for sQ across 4 distinct lm).
        for (0..4) |wn_u| {
            const wn: u32 = @intCast(wn_u);
            var banks: [32]bool = @splat(false);
            for (0..8) |ln_u| {
                const n_lds = wn * 16 + @as(u32, @intCast(ln_u)) * 2;
                const s = swz_k(kk, n_lds);
                try std.testing.expectEqual(@as(u32, 0), s & 1);
                inline for (0..2) |b| {
                    try std.testing.expect(!banks[(s + b) & 31]);
                    banks[(s + b) & 31] = true;
                }
            }
        }
        for (0..2) |wm_u| {
            const wm: u32 = @intCast(wm_u);
            var banks: [32]bool = @splat(false);
            for (0..4) |lm_u| {
                const m_lds = wm * 16 + @as(u32, @intCast(lm_u)) * 4;
                const s = swz_q(kk, m_lds);
                try std.testing.expectEqual(@as(u32, 0), s & 3);
                inline for (0..4) |b| {
                    try std.testing.expect(!banks[(s + b) & 31]);
                    banks[(s + b) & 31] = true;
                }
            }
        }
    }

    // 2. Verify H_TILE=4 grouping (including non-multiple-of-4 n_heads=30) & odd max_kv_stride=71.
    const allocator = std.testing.allocator;
    var rng: u32 = 0xB326_4040;
    const head_counts = [_]usize{ 30, 32 };
    const strides = [_]usize{ 71, 72 };
    const m_tokens: usize = 33;
    const kv_len: usize = 71;
    const head_dim: usize = 128;
    const start_pos: usize = 40;
    const ratio: usize = 2;

    for (head_counts) |n_heads| {
        for (strides) |max_kv_stride| {
            const q_i8 = try allocator.alloc(i8, m_tokens * n_heads * head_dim);
            defer allocator.free(q_i8);
            const k_i8 = try allocator.alloc(i8, kv_len * head_dim);
            defer allocator.free(k_i8);
            const q_sc = try allocator.alloc(f32, m_tokens * n_heads);
            defer allocator.free(q_sc);
            const k_sc = try allocator.alloc(f32, kv_len);
            defer allocator.free(k_sc);
            const w_f32 = try allocator.alloc(f32, m_tokens * n_heads);
            defer allocator.free(w_f32);
            const cand = try allocator.alloc(u8, m_tokens * max_kv_stride);
            defer allocator.free(cand);
            @memset(cand, 0);

            for (q_i8) |*x| x.* = @intCast(@as(i32, @intCast(xorshift32(&rng) % 255)) - 127);
            for (k_i8) |*x| x.* = @intCast(@as(i32, @intCast(xorshift32(&rng) % 255)) - 127);
            for (q_sc) |*x| x.* = 0.005 + @abs(randSignedF32(&rng, 0.02));
            for (k_sc) |*x| x.* = 0.005 + @abs(randSignedF32(&rng, 0.02));
            for (w_f32) |*x| x.* = randSignedF32(&rng, 0.3);
            for (0..m_tokens) |mi| {
                for (0..kv_len) |ri| cand[mi * max_kv_stride + ri] = @intFromBool(((mi * 5 + ri * 11) % 3) != 0);
            }

            // Compare H_TILE=4 tile-accumulated ReLU homogeneity vs per-head ungrouped reference.
            var max_err: f64 = 0.0;
            var bm: usize = 0;
            while (bm < m_tokens) : (bm += HIX2_DS41_IDX_FAST_BM) {
                const m_cnt = @min(HIX2_DS41_IDX_FAST_BM, m_tokens - bm);
                var bn: usize = 0;
                while (bn < max_kv_stride) : (bn += HIX2_DS41_IDX_FAST_BN) {
                    const r_cnt = @min(HIX2_DS41_IDX_FAST_BN, max_kv_stride - bn);
                    const causal_max = @min((start_pos + bm + m_cnt) / ratio, kv_len);
                    if (bn >= causal_max) continue;
                    for (0..m_cnt) |mr| {
                        const abs_m = bm + mr;
                        const c_len = @min((start_pos + abs_m + 1) / ratio, kv_len);
                        for (0..r_cnt) |kr| {
                            const row = bn + kr;
                            if (row >= c_len or cand[abs_m * max_kv_stride + row] == 0) continue;
                            var acc_h4: f32 = 0.0;
                            var h0: usize = 0;
                            while (h0 < n_heads) : (h0 += HIX2_DS41_IDX_FAST_HTILE) {
                                const h_cnt = @min(HIX2_DS41_IDX_FAST_HTILE, n_heads - h0);
                                for (0..h_cnt) |hi| {
                                    const h = h0 + hi;
                                    var dot: i32 = 0;
                                    for (0..head_dim) |d| {
                                        dot += @as(i32, q_i8[(abs_m * n_heads + h) * head_dim + d]) * @as(i32, k_i8[row * head_dim + d]);
                                    }
                                    const qw = w_f32[abs_m * n_heads + h] * q_sc[abs_m * n_heads + h];
                                    acc_h4 += @as(f32, @floatFromInt(@max(dot, 0))) * qw;
                                }
                            }
                            const got = @as(f64, acc_h4 * k_sc[row]);
                            var ref: f64 = 0.0;
                            for (0..n_heads) |h| {
                                var dot: i32 = 0;
                                for (0..head_dim) |d| {
                                    dot += @as(i32, q_i8[(abs_m * n_heads + h) * head_dim + d]) * @as(i32, k_i8[row * head_dim + d]);
                                }
                                const deq = @as(f64, @floatFromInt(dot)) * @as(f64, q_sc[abs_m * n_heads + h]) * @as(f64, k_sc[row]);
                                ref += @max(deq, 0.0) * @as(f64, w_f32[abs_m * n_heads + h]);
                            }
                            max_err = @max(max_err, @abs(got - ref));
                        }
                    }
                }
            }
            try std.testing.expect(max_err < 1.0e-5);
        }
    }
}

test "wave3c pillar 2: double-buffered mqa8 INT8 g32 with pre-multiplied scale & 4-key SWA tile" {
    const allocator = std.testing.allocator;
    var rng: u32 = 0xD0B1_B0FF;

    const head_dim: usize = 512;
    const n_grp: usize = head_dim / 32;
    const rec_bytes: usize = head_dim + 4 * n_grp;
    const window_cap: usize = 32;
    const swa_count: usize = 19; // non-multiple of 4 and 8 to test 4-key SWA tiling tail
    const sel_k: usize = 21; // non-multiple of 8 to test double-buffer ping-pong tail
    const main_cap: usize = 32;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    const q_f16 = try allocator.alloc(u16, head_dim);
    defer allocator.free(q_f16);
    const win_f16 = try allocator.alloc(u16, window_cap * head_dim);
    defer allocator.free(win_f16);
    const main_f16 = try allocator.alloc(u16, main_cap * head_dim);
    defer allocator.free(main_f16);
    const main_i8 = try allocator.alloc(u8, main_cap * rec_bytes);
    defer allocator.free(main_i8);
    const sel = try allocator.alloc(i32, sel_k);
    defer allocator.free(sel);

    for (q_f16) |*v| v.* = f32ToF16Bits(randSignedF32(&rng, 0.3));
    for (win_f16) |*v| v.* = f32ToF16Bits(randSignedF32(&rng, 0.3));
    for (main_f16) |*v| v.* = f32ToF16Bits(randSignedF32(&rng, 0.3));
    for (0..main_cap) |r| quantKvRowGroup32(main_f16[r * head_dim ..][0..head_dim], main_i8[r * rec_bytes ..][0..rec_bytes]);
    for (sel, 0..) |*s, i| s.* = if (i % 7 == 3) -1 else @intCast((i * 3) % main_cap);

    // Pre-multiply q_sc and q_sum by scale (matches ds41_sparse_mla_mqa8_impl Phase 2).
    var q_i8: [head_dim]i8 = undefined;
    var q_sc_scaled: [n_grp]f32 = undefined;
    var q_sum_scaled: [n_grp]f32 = undefined;
    for (0..n_grp) |g| {
        var amax: f32 = 0.0;
        var fsum: f32 = 0.0;
        for (0..32) |j| {
            const v = f16BitsToF32(q_f16[g * 32 + j]);
            amax = @max(amax, @abs(v));
            fsum += v;
        }
        q_sc_scaled[g] = amax * (1.0 / 127.0) * scale;
        q_sum_scaled[g] = fsum * scale;
        const inv: f32 = if (amax > 0.0) (127.0 / amax) else 0.0;
        for (0..32) |j| {
            const v = f16BitsToF32(q_f16[g * 32 + j]);
            q_i8[g * 32 + j] = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(v * inv))), -127, 127));
        }
    }

    // Reference un-tiled FP16 online softmax.
    var ref_high: f64 = -1.0e30;
    var ref_denom: f64 = 0.0;
    var ref_acc: [head_dim]f64 = @splat(0.0);
    for (0..swa_count + sel_k) |ki| {
        const key_row: []const u16 = if (ki < swa_count)
            win_f16[ki * head_dim ..][0..head_dim]
        else blk: {
            const cr = sel[ki - swa_count];
            if (cr < 0) continue;
            break :blk main_f16[@as(usize, @intCast(cr)) * head_dim ..][0..head_dim];
        };
        var dot: f64 = 0.0;
        for (0..head_dim) |d| dot += @as(f64, f16BitsToF32(q_f16[d])) * @as(f64, f16BitsToF32(key_row[d]));
        const sc = dot * @as(f64, scale);
        const nh = @max(ref_high, sc);
        const corr = @exp(ref_high - nh);
        const p = @exp(sc - nh);
        ref_denom = ref_denom * corr + p;
        ref_high = nh;
        for (0..head_dim) |d| ref_acc[d] = ref_acc[d] * corr + p * @as(f64, f16BitsToF32(key_row[d]));
    }

    // Simulated Phase-1 4-key tiled SWA + Phase-2 ping-pong double-buffer INT8 g32.
    var high: f32 = -1.0e30;
    var denom: f32 = 0.0;
    var acc: [head_dim]f32 = @splat(0.0);
    var zp_acc: [n_grp]f32 = @splat(0.0);

    var swa_base: usize = 0;
    while (swa_base < swa_count) : (swa_base += 4) {
        const n_sub = @min(4, swa_count - swa_base);
        var tile_scores: [4]f32 = undefined;
        var tile_high = high;
        for (0..n_sub) |s| {
            const key_row = win_f16[(swa_base + s) * head_dim ..][0..head_dim];
            var dot: f32 = 0.0;
            for (0..head_dim) |d| dot += f16BitsToF32(q_f16[d]) * f16BitsToF32(key_row[d]);
            tile_scores[s] = dot * scale;
            tile_high = @max(tile_high, tile_scores[s]);
        }
        if (tile_high > high) {
            const corr = @exp(high - tile_high);
            denom *= corr;
            for (&acc) |*a| a.* *= corr;
            high = tile_high;
        }
        for (0..n_sub) |s| {
            const p = @exp(tile_scores[s] - high);
            denom += p;
            const key_row = win_f16[(swa_base + s) * head_dim ..][0..head_dim];
            for (0..head_dim) |d| acc[d] += p * f16BitsToF32(key_row[d]);
        }
    }

    // Ping-pong 2 x 8-row LDS buffers.
    var buf_rows: [2][8][rec_bytes]u8 = undefined;
    var buf_valid: [2][8]bool = .{ @splat(false), @splat(false) };
    const loadTile = struct {
        fn fill(dst: *[8][rec_bytes]u8, vld: *[8]bool, src: []const u8, s_idx: []const i32, base: usize, rb: usize) void {
            for (0..8) |k| {
                if (base + k < s_idx.len and s_idx[base + k] >= 0) {
                    const cr: usize = @intCast(s_idx[base + k]);
                    @memcpy(&dst[k], src[cr * rb ..][0..rb]);
                    vld[k] = true;
                } else {
                    vld[k] = false;
                }
            }
        }
    }.fill;

    loadTile(&buf_rows[0], &buf_valid[0], main_i8, sel, 0, rec_bytes);
    var cur_buf: usize = 0;
    var s_base: usize = 0;
    while (s_base < sel_k) : (s_base += 8) {
        const nxt_buf = cur_buf ^ 1;
        const has_next = (s_base + 8 < sel_k);
        if (has_next) loadTile(&buf_rows[nxt_buf], &buf_valid[nxt_buf], main_i8, sel, s_base + 8, rec_bytes);
        const n_kt = @min(8, sel_k - s_base);
        var kt_base: usize = 0;
        while (kt_base < n_kt) : (kt_base += 4) {
            const n_sub = @min(4, n_kt - kt_base);
            var tile_scores: [4]f32 = undefined;
            var tile_high = high;
            var vmask: u32 = 0;
            for (0..n_sub) |s| {
                const kt = kt_base + s;
                if (!buf_valid[cur_buf][kt]) continue;
                vmask |= @as(u32, 1) << @intCast(s);
                const rec = &buf_rows[cur_buf][kt];
                var d_acc: f32 = 0.0;
                for (0..n_grp) |g| {
                    const mw = std.mem.readInt(u32, rec[head_dim + g * 4 ..][0..4], .little);
                    const k_sc = f16BitsToF32(@truncate(mw));
                    const k_zp = f16BitsToF32(@truncate(mw >> 16));
                    var gd: i32 = 0;
                    for (0..32) |j| gd += @as(i32, q_i8[g * 32 + j]) * @as(i32, @as(i8, @bitCast(rec[g * 32 + j])));
                    d_acc += k_zp * q_sum_scaled[g] + (q_sc_scaled[g] * k_sc) * @as(f32, @floatFromInt(gd));
                }
                tile_scores[s] = d_acc;
                tile_high = @max(tile_high, d_acc);
            }
            if (vmask != 0) {
                if (tile_high > high) {
                    const corr = @exp(high - tile_high);
                    denom *= corr;
                    for (&acc) |*a| a.* *= corr;
                    for (&zp_acc) |*z| z.* *= corr;
                    high = tile_high;
                }
                for (0..n_sub) |s| {
                    if ((vmask & (@as(u32, 1) << @intCast(s))) == 0) continue;
                    const p = @exp(tile_scores[s] - high);
                    denom += p;
                    const rec = &buf_rows[cur_buf][kt_base + s];
                    for (0..n_grp) |g| {
                        const mw = std.mem.readInt(u32, rec[head_dim + g * 4 ..][0..4], .little);
                        const k_sc = f16BitsToF32(@truncate(mw));
                        const k_zp = f16BitsToF32(@truncate(mw >> 16));
                        const p_sc = p * k_sc;
                        zp_acc[g] += p * k_zp;
                        for (0..32) |j| acc[g * 32 + j] += p_sc * @as(f32, @floatFromInt(@as(i8, @bitCast(rec[g * 32 + j]))));
                    }
                }
            }
        }
        cur_buf = nxt_buf;
    }

    var max_err: f64 = 0.0;
    for (0..head_dim) |d| {
        const got: f64 = @as(f64, (acc[d] + zp_acc[d / 32]) / denom);
        const ref: f64 = ref_acc[d] / ref_denom;
        max_err = @max(max_err, @abs(got - ref));
    }
    try std.testing.expect(max_err < 5.0e-3);
}

test "wave3e: bm64 LDS fits 5 WGs/WGP (10w/simd), k4/kc swizzle identity, and uint4 cand_mask parity" {
    // 1. Exact bm64 LDS without s_cand[64][4]: 25,348 B <= floor(131,072 / 5) = 26,214 B (gfx1030 WGP).
    const bm: usize = 64;
    const bn: usize = 128;
    const k4_dim: usize = 32;
    const bm64_lds = k4_dim * bn * @sizeOf(u32) + k4_dim * bm * @sizeOf(u32) +
        bm * @sizeOf(f32) + bn * @sizeOf(f32) + @sizeOf(u32);
    try std.testing.expectEqual(@as(usize, 25_348), bm64_lds);
    try std.testing.expect(bm64_lds <= 131_072 / 5);

    // 2. Verify factored k4/kc swizzle matches original swz_idx, n_swz1 == n_swz0 + 4, swz_m1 == swz_m0 ^ 32.
    const swz_orig = struct {
        fn f(kk: u32, idx: u32) u32 {
            return (((idx >> 2) ^ ((kk >> 2) << 1)) << 2) | (idx & 3);
        }
    }.f;
    for (0..8) |k4_u| {
        const k4: u32 = @intCast(k4_u);
        const swz_xor = k4 << 3;
        for (0..4) |kc_u| {
            const kk: u32 = k4 * 4 + @as(u32, @intCast(kc_u));
            for (0..2) |wm_u| {
                for (0..8) |lm_u| {
                    const m_lds: u32 = @intCast(wm_u * 32 + lm_u * 4);
                    try std.testing.expectEqual(swz_orig(kk, m_lds), m_lds ^ swz_xor);
                }
            }
            for (0..4) |wn_u| {
                for (0..4) |ln_u| {
                    const n_lds0: u32 = @intCast(wn_u * 32 + ln_u * 8);
                    const n_swz0 = n_lds0 ^ swz_xor;
                    try std.testing.expectEqual(swz_orig(kk, n_lds0), n_swz0);
                    try std.testing.expectEqual(swz_orig(kk, n_lds0 + 4), n_swz0 + 4);
                }
            }
        }
        for (0..32) |lr_u| {
            const lr: u32 = @intCast(lr_u);
            const swz_m0 = (((lr >> 2) ^ (k4 << 1)) << 2) | (lr & 3);
            const swz_m1_ref = ((((32 + lr) >> 2) ^ (k4 << 1)) << 2) | (lr & 3);
            try std.testing.expectEqual(swz_m1_ref, swz_m0 ^ 32);
        }
    }

    // 3. Verify uint4 32-byte s_any scan and uint2 8-byte epilogue mask parity vs scalar byte scan.
    var rng: u32 = 0xB640_E3E3;
    const strides = [_]usize{ 127, 128, 129 };
    for (strides) |stride| {
        var mask_buf: [256]u8 = @splat(0);
        for (0..stride) |i| {
            mask_buf[i] = if ((xorshift32(&rng) & 7) == 0) 1 else 0;
        }
        // Test empty, single-byte at index 31, and random dense patterns on 32-byte groups.
        var patterns: [3][32]u8 = undefined;
        @memset(&patterns[0], 0);
        @memset(&patterns[1], 0);
        patterns[1][31] = 255;
        @memcpy(&patterns[2], mask_buf[0..32]);
        for (patterns) |pat| {
            var scalar_any: bool = false;
            for (pat) |b| if (b != 0) {
                scalar_any = true;
            };
            var vec_or: u32 = 0;
            for (0..8) |w| {
                vec_or |= std.mem.readInt(u32, pat[w * 4 ..][0..4], .little);
            }
            try std.testing.expectEqual(scalar_any, vec_or != 0);
            for (0..4) |g8| {
                const lo = std.mem.readInt(u32, pat[g8 * 8 ..][0..4], .little);
                const hi = std.mem.readInt(u32, pat[g8 * 8 + 4 ..][0..4], .little);
                for (0..4) |c| {
                    try std.testing.expectEqual(pat[g8 * 8 + c] != 0, ((lo >> @intCast(c * 8)) & 0xFF) != 0);
                    try std.testing.expectEqual(pat[g8 * 8 + 4 + c] != 0, ((hi >> @intCast(c * 8)) & 0xFF) != 0);
                }
            }
        }
    }
}

test "TP=W query-token-sharded comp_idx matches unsharded sel_indices bit-for-bit across uneven tails and compact mode" {
    const allocator = std.testing.allocator;
    var rng: u32 = 0x39A1_77CC;
    const ratio: usize = 2;
    const start_pos: usize = 235_000;
    const max_kv: usize = 1024;
    const topk: usize = 64;

    const test_cases = [_]struct { m: usize, w: usize }{
        .{ .m = 128, .w = 8 }, // even
        .{ .m = 131, .w = 8 }, // uneven tail
        .{ .m = 73, .w = 16 }, // includes empty tail rank (r=15)
    };

    const scores = try allocator.alloc(f32, 131 * max_kv);
    defer allocator.free(scores);
    for (scores, 0..) |*v, i| {
        v.* = if (i % 13 == 0) -std.math.inf(f32) else randSignedF32(&rng, 4.0);
    }

    for (test_cases) |tc| {
        const m_chunk = (tc.m + tc.w - 1) / tc.w;
        const padded_m = m_chunk * tc.w;
        const ref_sel = try allocator.alloc(i32, tc.m * topk);
        defer allocator.free(ref_sel);
        const gathered_sel = try allocator.alloc(i32, padded_m * topk);
        defer allocator.free(gathered_sel);
        @memset(gathered_sel, -99);

        // Unsharded reference over [0..m).
        for (0..tc.m) |tok| {
            const causal = @min((start_pos + tok + 1) / ratio, max_kv);
            _ = try simRadixTopk(
                allocator,
                scores[tok * max_kv ..][0..max_kv],
                causal,
                topk,
                0,
                null,
                0,
                8,
                ref_sel[tok * topk ..][0..topk],
                null,
                null,
            );
        }

        // Sharded across W ranks with exact causal start_pos + m_start + local token index.
        const shard_buf = try allocator.alloc(i32, m_chunk * topk);
        defer allocator.free(shard_buf);
        for (0..tc.w) |r| {
            const m_start = r * m_chunk;
            const m_loc = if (m_start < tc.m) @min(m_chunk, tc.m - m_start) else 0;
            @memset(shard_buf, -77);
            for (0..m_loc) |lt| {
                const tok = m_start + lt;
                const causal = @min((start_pos + m_start + lt + 1) / ratio, max_kv);
                _ = try simRadixTopk(
                    allocator,
                    scores[tok * max_kv ..][0..max_kv],
                    causal,
                    topk,
                    0,
                    null,
                    0,
                    8,
                    shard_buf[lt * topk ..][0..topk],
                    null,
                    null,
                );
            }
            // Simulate flat allGatherU32Async of m_chunk * topk words from each rank into rank slot r.
            @memcpy(gathered_sel[r * m_chunk * topk ..][0 .. m_chunk * topk], shard_buf);
        }

        // Bit-identical across all [0..m) rows (dense mode).
        try std.testing.expectEqualSlices(i32, ref_sel, gathered_sel[0 .. tc.m * topk]);

        // Also verify compact candidate list mode (cand_mode=1 gather & cand_mode=2 packed)
        // when each rank owns its own [m_start..m_start+m_loc) candidate slice.
        const cand_cap: usize = 256;
        const cand_idx = try allocator.alloc(i32, tc.m * cand_cap);
        defer allocator.free(cand_idx);
        const packed_sc = try allocator.alloc(f32, tc.m * cand_cap);
        defer allocator.free(packed_sc);
        for (0..tc.m) |tok| {
            const causal = @min((start_pos + tok + 1) / ratio, max_kv);
            for (0..cand_cap) |j| {
                const r_val: i32 = if (j % 19 == 0) -1 else @intCast((tok * 17 + j * 3) % causal);
                cand_idx[tok * cand_cap + j] = r_val;
                packed_sc[tok * cand_cap + j] = if (r_val < 0) -std.math.inf(f32) else scores[tok * max_kv + @as(usize, @intCast(r_val))];
            }
            _ = try simRadixTopk(
                allocator,
                scores[tok * max_kv ..][0..max_kv],
                causal,
                topk,
                1,
                cand_idx[tok * cand_cap ..][0..cand_cap],
                0,
                8,
                ref_sel[tok * topk ..][0..topk],
                null,
                null,
            );
        }
        inline for ([_]u32{ 1, 2 }) |cmode| {
            @memset(gathered_sel, -88);
            for (0..tc.w) |r| {
                const m_start = r * m_chunk;
                const m_loc = if (m_start < tc.m) @min(m_chunk, tc.m - m_start) else 0;
                @memset(shard_buf, -66);
                for (0..m_loc) |lt| {
                    const tok = m_start + lt;
                    const causal = @min((start_pos + m_start + lt + 1) / ratio, max_kv);
                    const sc_slice = if (cmode == 2)
                        packed_sc[tok * cand_cap ..][0..cand_cap]
                    else
                        scores[tok * max_kv ..][0..max_kv];
                    _ = try simRadixTopk(
                        allocator,
                        sc_slice,
                        causal,
                        topk,
                        cmode,
                        cand_idx[tok * cand_cap ..][0..cand_cap],
                        0,
                        8,
                        shard_buf[lt * topk ..][0..topk],
                        null,
                        null,
                    );
                }
                @memcpy(gathered_sel[r * m_chunk * topk ..][0 .. m_chunk * topk], shard_buf);
            }
            try std.testing.expectEqualSlices(i32, ref_sel, gathered_sel[0 .. tc.m * topk]);
        }
    }
}

test "simRadixTopkCoarse handles unaligned trailing rows (eff_n=2049, 1025) within 256 coarse blocks" {
    const allocator = std.testing.allocator;
    for ([_]usize{ 1025, 2049 }) |eff_n| {
        const topk: usize = @min(eff_n, 2048);
        const scores = try allocator.alloc(f32, eff_n);
        defer allocator.free(scores);
        const cand_idx = try allocator.alloc(i32, eff_n);
        defer allocator.free(cand_idx);
        const out_ref = try allocator.alloc(i32, topk);
        defer allocator.free(out_ref);
        const out_got = try allocator.alloc(i32, topk);
        defer allocator.free(out_got);
        for (0..eff_n) |i| {
            scores[i] = @as(f32, @floatFromInt((i * 37 + 11) % 997)) * 0.01;
            cand_idx[i] = @intCast(i);
        }
        // Make the trailing row the highest score so dropping it would fail exactness.
        scores[eff_n - 1] = 999.0;
        _ = try simRadixTopk(allocator, scores, eff_n, topk, 0, null, 0, 8, out_ref, null, null);
        _ = try simRadixTopkCoarse(allocator, scores, eff_n, topk, 1, cand_idx, out_got);
        try std.testing.expectEqualSlices(i32, out_ref, out_got);
    }
}
