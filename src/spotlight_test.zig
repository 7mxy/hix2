const std = @import("std");

comptime {
    _ = @import("model/spotlight_types.zig");
    _ = @import("model/spotlight_head.zig");
    _ = @import("server/spotlight.zig");
    _ = @import("loader/tokenizer.zig");
    _ = @import("model/lfm3/config.zig");
    _ = @import("model/lfm3/loader.zig");
    _ = @import("model/lfm3/spotlight_head.zig");
}

// ---------------------------------------------------------------------------
// CPU Oracle for shared Wave32 hix2-kir GQA Spotlight kernels
// Mirrors kernels/hip/common/spotlight_gqa_kir.hip bit-for-bit in semantics.
// ---------------------------------------------------------------------------

const OracleKvMode = enum(u32) {
    fp16 = 0,
    int8_per32 = 1,
    int8_planar_sym = 2,
};

const OracleKvLayout = enum(u32) {
    token_major = 0,
    block_head_major = 1,
    flat_slot_k = 2,
    planar_split = 3,
};

const INVALID_BLOCK: u32 = 0xFFFFFFFF;
const LOG2E: f64 = 1.44269504088896340736;

const OracleParams = struct {
    q_f16: []const f16, // [q_m, num_q_heads, head_dim]
    q_scale: ?[]const f32 = null, // [num_q_heads, head_dim]
    kv_pool: []const u8,
    kv_host_pool: ?[]const u8 = null,
    kv_res: ?[]const i32 = null,
    block_table: ?[]const u32 = null,
    head_weights: ?[]const f32 = null, // [num_q_heads]
    head_inv_temps: ?[]const f32 = null, // [num_q_heads]
    sinks: ?[]const f32 = null, // [q_m, num_q_heads] optional attention sink logits
    topk_ids: ?[]const i32 = null, // [q_m, topk] optional sparse selected key positions
    topk: u32 = 0,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    kv_mode: OracleKvMode,
    kv_layout: OracleKvLayout,
    window: u32 = 0,
    q_m: u32,
    q_pos_start: u32,
    ctx_start: u32,
    ctx_len: u32,
    attn_scale: f32 = 0.0,
    qk_clip: f32 = 0.0,
    q_log_alpha: f32 = 0.0,
    q_log_n_floor: f32 = 0.0,
    inv_q_total: f32 = 1.0,
};

fn oracleRecBytes(mode: OracleKvMode, head_dim: u32) usize {
    return switch (mode) {
        .fp16 => @as(usize, head_dim) * 2,
        .int8_per32 => @as(usize, head_dim) + @as(usize, head_dim / 32) * 4,
        .int8_planar_sym => @as(usize, head_dim) + @as(usize, head_dim / 32) * 2,
    };
}

fn oraclePlanarBlkBytes(mode: OracleKvMode, head_dim: u32, block_size: u32) usize {
    const data_bytes = @as(usize, block_size) * head_dim;
    return switch (mode) {
        .fp16 => data_bytes * 2,
        .int8_planar_sym => data_bytes + @as(usize, block_size) * (head_dim / 32) * 2,
        .int8_per32 => unreachable,
    };
}

fn oracleReadPlanarSplitK(p: OracleParams, kp: u32, kvh: u32, out_k: []f32) bool {
    const hd = p.head_dim;
    const bs = p.block_size;
    const eff_pos = oracleEffPos(kp, p.window);
    var pb: u32 = eff_pos / bs;
    const slot: u32 = eff_pos - pb * bs;
    if (p.block_table) |bt| {
        if (pb >= bt.len) return false;
        pb = bt[pb];
        if (pb == INVALID_BLOCK) return false;
    }

    const blk_bytes = oraclePlanarBlkBytes(p.kv_mode, hd, bs);
    var pool: []const u8 = p.kv_pool;
    var blk_off: usize = 0;
    if (p.kv_res) |res| {
        const mapped: i32 = if (pb < res.len) res[pb] else -1;
        if (mapped >= 0) {
            blk_off = (@as(usize, @intCast(mapped)) * p.num_kv_heads + kvh) * (blk_bytes * 2);
        } else {
            pool = p.kv_host_pool orelse return false;
            blk_off = (@as(usize, pb) * p.num_kv_heads + kvh) * (blk_bytes * 2);
        }
    } else {
        blk_off = (@as(usize, pb) * p.num_kv_heads + kvh) * blk_bytes;
    }
    if (blk_off + blk_bytes > pool.len) return false;
    const k_blk = pool[blk_off .. blk_off + blk_bytes];

    switch (p.kv_mode) {
        .fp16 => {
            const tok_off = @as(usize, slot) * hd * 2;
            for (0..hd) |d| {
                const bits = std.mem.readInt(u16, k_blk[tok_off + d * 2 ..][0..2], .little);
                out_k[d] = @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .int8_planar_sym => {
            const data_bytes = @as(usize, bs) * hd;
            const groups_per_tok = @as(usize, hd / 32);
            const tok_data_off = @as(usize, slot) * hd;
            const tok_sc_base = data_bytes + @as(usize, slot) * groups_per_tok * 2;
            for (0..groups_per_tok) |g| {
                const sc_bits = std.mem.readInt(u16, k_blk[tok_sc_base + g * 2 ..][0..2], .little);
                const sc: f32 = @floatCast(@as(f16, @bitCast(sc_bits)));
                for (0..32) |i| {
                    const q_i8: i8 = @bitCast(k_blk[tok_data_off + g * 32 + i]);
                    out_k[g * 32 + i] = @as(f32, @floatFromInt(q_i8)) * sc;
                }
            }
        },
        .int8_per32 => return false,
    }
    return true;
}

fn oracleWritePlanarSplitK(
    k_blk: []u8,
    mode: OracleKvMode,
    head_dim: u32,
    block_size: u32,
    slot: u32,
    vals: []const f32,
) void {
    switch (mode) {
        .fp16 => {
            const tok_off = @as(usize, slot) * head_dim * 2;
            for (0..head_dim) |d| {
                const h: f16 = @floatCast(vals[d]);
                std.mem.writeInt(u16, k_blk[tok_off + d * 2 ..][0..2], @bitCast(h), .little);
            }
        },
        .int8_planar_sym => {
            const data_bytes = @as(usize, block_size) * head_dim;
            const groups_per_tok = @as(usize, head_dim / 32);
            const tok_data_off = @as(usize, slot) * head_dim;
            const tok_sc_base = data_bytes + @as(usize, slot) * groups_per_tok * 2;
            for (0..groups_per_tok) |g| {
                const base = g * 32;
                var amax: f32 = 0.0;
                for (0..32) |i| amax = @max(amax, @abs(vals[base + i]));
                const sc_h: f16 = @floatCast(amax * (1.0 / 127.0));
                const sc_f: f32 = @floatCast(sc_h);
                const inv: f32 = if (sc_f > 0.0) (1.0 / sc_f) else 0.0;
                std.mem.writeInt(u16, k_blk[tok_sc_base + g * 2 ..][0..2], @bitCast(sc_h), .little);
                for (0..32) |i| {
                    const rf = @round(vals[base + i] * inv);
                    const qi: i32 = @intFromFloat(@max(-127.0, @min(127.0, rf)));
                    k_blk[tok_data_off + base + i] = @bitCast(@as(i8, @intCast(qi)));
                }
            }
        },
        .int8_per32 => unreachable,
    }
}

fn oracleLoadK(p: OracleParams, kp: u32, kvh: u32, out_k: []f32) bool {
    if (p.kv_layout == .planar_split) {
        return oracleReadPlanarSplitK(p, kp, kvh, out_k);
    }
    const rec = oracleKRecSlice(p, kp, kvh) orelse return false;
    oracleReadK(rec, p.kv_mode, p.head_dim, out_k);
    return true;
}

fn oracleEffPos(kp: u32, window: u32) u32 {
    if (window == 0) return kp;
    return kp % window;
}

fn oracleWindowLo(q_pos: u32, window: u32) u32 {
    return if (window > 0 and q_pos >= window) (q_pos - window + 1) else 0;
}

fn oracleQueryTau(q_pos: u32, log_alpha: f32, log_n_floor: f32) f32 {
    if (log_alpha != 0.0 and log_n_floor > 0.0) {
        const ratio = @as(f32, @floatFromInt(q_pos + 1)) / log_n_floor;
        if (ratio > 1.0) return 1.0 + log_alpha * @log(ratio);
    }
    return 1.0;
}

fn oracleKRecSlice(p: OracleParams, kp: u32, kvh: u32) ?[]const u8 {
    const rec_bytes = oracleRecBytes(p.kv_mode, p.head_dim);
    const eff_pos = oracleEffPos(kp, p.window);
    var pb: u32 = eff_pos / p.block_size;
    const slot: u32 = eff_pos - pb * p.block_size;
    var pool: []const u8 = p.kv_pool;

    if (p.block_table) |bt| {
        if (pb >= bt.len) return null;
        pb = bt[pb];
        if (pb == INVALID_BLOCK) return null;
        if (p.kv_res) |res| {
            if (pb >= res.len) {
                pool = p.kv_host_pool orelse return null;
            } else {
                const mapped = res[pb];
                if (mapped >= 0) {
                    pb = @intCast(mapped);
                } else {
                    pool = p.kv_host_pool orelse return null;
                }
            }
        }
    }

    const rec_idx: usize = switch (p.kv_layout) {
        .token_major => ((@as(usize, pb) * p.block_size + slot) * p.num_kv_heads + kvh) * 2,
        .block_head_major => blk: {
            const pool_recs = @as(usize, p.num_kv_heads) * p.block_size;
            break :blk @as(usize, pb) * 2 * pool_recs + @as(usize, kvh) * p.block_size + slot;
        },
        .flat_slot_k => (@as(usize, pb) * p.block_size + slot) * p.num_kv_heads + kvh,
        .planar_split => unreachable,
    };
    const off = rec_idx * rec_bytes;
    if (off + rec_bytes > pool.len) return null;
    return pool[off .. off + rec_bytes];
}

fn oracleReadK(rec: []const u8, mode: OracleKvMode, head_dim: u32, out_k: []f32) void {
    switch (mode) {
        .fp16 => {
            for (0..head_dim) |d| {
                const bits = std.mem.readInt(u16, rec[d * 2 ..][0..2], .little);
                out_k[d] = @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .int8_per32 => {
            const n_grp = head_dim / 32;
            for (0..n_grp) |g| {
                const meta_off = @as(usize, head_dim) + g * 4;
                const sc_bits = std.mem.readInt(u16, rec[meta_off..][0..2], .little);
                const zp_bits = std.mem.readInt(u16, rec[meta_off + 2 ..][0..2], .little);
                const sc: f32 = @floatCast(@as(f16, @bitCast(sc_bits)));
                const zp: f32 = @floatCast(@as(f16, @bitCast(zp_bits)));
                for (0..32) |i| {
                    const q_i8: i8 = @bitCast(rec[g * 32 + i]);
                    out_k[g * 32 + i] = @as(f32, @floatFromInt(q_i8)) * sc + zp;
                }
            }
        },
        .int8_planar_sym => unreachable,
    }
}

fn oracleWriteK(dst: []u8, mode: OracleKvMode, head_dim: u32, vals: []const f32) void {
    switch (mode) {
        .fp16 => {
            for (0..head_dim) |d| {
                const h: f16 = @floatCast(vals[d]);
                std.mem.writeInt(u16, dst[d * 2 ..][0..2], @bitCast(h), .little);
            }
        },
        .int8_per32 => {
            const n_grp = head_dim / 32;
            for (0..n_grp) |g| {
                const base = g * 32;
                var lo: f32 = vals[base];
                var hi: f32 = vals[base];
                for (1..32) |i| {
                    lo = @min(lo, vals[base + i]);
                    hi = @max(hi, vals[base + i]);
                }
                const zero_f: f32 = 0.5 * (lo + hi);
                const scale_f: f32 = @max((hi - lo) * (1.0 / 254.0), 1.0e-6);
                const sc_h: f16 = @floatCast(scale_f);
                const zp_h: f16 = @floatCast(zero_f);
                const s_q: f32 = @floatCast(sc_h);
                const z_q: f32 = @floatCast(zp_h);
                const meta_off = @as(usize, head_dim) + g * 4;
                std.mem.writeInt(u16, dst[meta_off..][0..2], @bitCast(sc_h), .little);
                std.mem.writeInt(u16, dst[meta_off + 2 ..][0..2], @bitCast(zp_h), .little);
                for (0..32) |i| {
                    const rf = @round((vals[base + i] - z_q) / s_q);
                    const qi: i32 = @intFromFloat(@max(-127.0, @min(127.0, rf)));
                    dst[base + i] = @bitCast(@as(i8, @intCast(qi)));
                }
            }
        },
        .int8_planar_sym => unreachable,
    }
}

fn oracleLoadQ(p: OracleParams, qi: u32, h: u32, out_q: []f32) void {
    const hd = p.head_dim;
    const base = (@as(usize, qi) * p.num_q_heads + h) * hd;
    for (0..hd) |d| {
        var v: f32 = @floatCast(p.q_f16[base + d]);
        if (p.q_scale) |qs| v *= qs[@as(usize, h) * hd + d];
        out_q[d] = v;
    }
    if (p.qk_clip > 0.0) {
        var sq: f32 = 0.0;
        for (0..hd) |d| sq += out_q[d] * out_q[d];
        const mul = @min(@as(f32, 1.0), p.qk_clip / (@sqrt(sq) + 1.0e-6));
        for (0..hd) |d| out_q[d] *= mul;
    }
}

fn oracleRunLseAndAccum(allocator: std.mem.Allocator, p: OracleParams) !struct { lse_l2: []f32, out_scores: []f32 } {
    if (p.kv_mode == .int8_planar_sym and p.kv_layout != .planar_split) {
        return error.InvalidSpotlightKvCombo;
    }
    const hd = p.head_dim;
    const g_ratio = p.num_q_heads / p.num_kv_heads;
    const attn_scale: f32 = if (p.attn_scale > 0.0) p.attn_scale else (1.0 / @sqrt(@as(f32, @floatFromInt(hd))));

    const lse_l2 = try allocator.alloc(f32, @as(usize, p.q_m) * p.num_q_heads);
    errdefer allocator.free(lse_l2);

    const q_buf = try allocator.alloc(f32, hd);
    defer allocator.free(q_buf);
    const k_buf = try allocator.alloc(f32, hd);
    defer allocator.free(k_buf);

    // Online softmax base-2 LSE pass (mirrors hix2_spotlight_gqa_lse_f16).
    for (0..p.q_m) |qi_u| {
        const qi: u32 = @intCast(qi_u);
        const q_pos = p.q_pos_start + qi;
        const kv_lo = oracleWindowLo(q_pos, p.window);
        const kv_hi = q_pos + 1;
        const tau = oracleQueryTau(q_pos, p.q_log_alpha, p.q_log_n_floor);
        for (0..p.num_q_heads) |h_u| {
            const h: u32 = @intCast(h_u);
            const kvh = h / g_ratio;
            const inv_t: f32 = if (p.head_inv_temps) |ht| ht[h] else 1.0;
            const eff_scale_l2: f64 = @as(f64, attn_scale) * inv_t * tau * LOG2E;
            oracleLoadQ(p, qi, h, q_buf);

            const use_topk = (p.topk_ids != null and p.topk > 0 and kv_hi > p.topk);
            const iter_n: u32 = if (use_topk) p.topk else (kv_hi - kv_lo);

            var m_l2: f64 = -1.0e30;
            var l_i: f64 = 0.0;
            var idx: u32 = 0;
            while (idx < iter_n) : (idx += 1) {
                var kp: u32 = kv_lo + idx;
                if (use_topk) {
                    const kp_i = p.topk_ids.?[qi_u * p.topk + idx];
                    if (kp_i < 0) continue;
                    kp = @intCast(kp_i);
                    if (kp < kv_lo or kp >= kv_hi) continue;
                }
                if (!oracleLoadK(p, kp, kvh, k_buf)) continue;
                var dot: f64 = 0.0;
                for (0..hd) |d| dot += @as(f64, q_buf[d]) * @as(f64, k_buf[d]);
                const score_l2 = dot * eff_scale_l2;
                if (score_l2 > m_l2) {
                    const alpha = if (m_l2 > -1.0e29) std.math.exp2(m_l2 - score_l2) else 0.0;
                    l_i = l_i * alpha + 1.0;
                    m_l2 = score_l2;
                } else if (m_l2 > -1.0e29) {
                    l_i += std.math.exp2(score_l2 - m_l2);
                }
            }
            if (p.sinks) |sk| {
                const sink_raw: f64 = @as(f64, sk[qi_u * p.num_q_heads + h_u]);
                if (sink_raw > -1.0e29) {
                    const sink_l2 = sink_raw * @as(f64, inv_t) * LOG2E;
                    if (sink_l2 > m_l2) {
                        const alpha = if (m_l2 > -1.0e29) std.math.exp2(m_l2 - sink_l2) else 0.0;
                        l_i = l_i * alpha + 1.0;
                        m_l2 = sink_l2;
                    } else if (m_l2 > -1.0e29) {
                        l_i += std.math.exp2(sink_l2 - m_l2);
                    }
                }
            }
            lse_l2[qi_u * p.num_q_heads + h_u] = if (l_i > 0.0 and m_l2 > -1.0e29)
                @floatCast(m_l2 + @log2(@max(l_i, 1.0e-30)))
            else
                -1.0e30;
        }
    }

    const weighted = (p.head_weights != null);
    const out_len = if (weighted) @as(usize, p.ctx_len) else (@as(usize, p.num_q_heads) * p.ctx_len);
    const out_scores = try allocator.alloc(f32, out_len);
    errdefer allocator.free(out_scores);
    @memset(out_scores, 0.0);

    // Key-driven zero-atomic accumulation pass (mirrors hix2_spotlight_gqa_accum_f16).
    for (0..p.ctx_len) |kp_u| {
        const kp: u32 = @intCast(kp_u);
        const k_pos = p.ctx_start + kp;
        if (weighted) {
            var acc: f64 = 0.0;
            for (0..p.num_kv_heads) |kvh_u| {
                const kvh: u32 = @intCast(kvh_u);
                if (!oracleLoadK(p, k_pos, kvh, k_buf)) continue;
                for (0..g_ratio) |gi| {
                    const h: u32 = @intCast(kvh * g_ratio + gi);
                    const w = p.head_weights.?[h];
                    if (w == 0.0) continue;
                    const inv_t: f32 = if (p.head_inv_temps) |ht| ht[h] else 1.0;
                    const head_scale_l2: f64 = @as(f64, attn_scale) * inv_t * LOG2E;
                    for (0..p.q_m) |qi_u| {
                        const qi: u32 = @intCast(qi_u);
                        const q_pos = p.q_pos_start + qi;
                        if (k_pos > q_pos or k_pos < oracleWindowLo(q_pos, p.window)) continue;
                        if (p.topk_ids) |tk| {
                            if (p.topk > 0 and (q_pos + 1) > p.topk) {
                                var selected = false;
                                for (0..p.topk) |idx| {
                                    if (tk[qi_u * p.topk + idx] == @as(i32, @intCast(k_pos))) {
                                        selected = true;
                                        break;
                                    }
                                }
                                if (!selected) continue;
                            }
                        }
                        const lse_val = lse_l2[qi_u * p.num_q_heads + h];
                        if (lse_val <= -1.0e29) continue;
                        const tau = oracleQueryTau(q_pos, p.q_log_alpha, p.q_log_n_floor);
                        oracleLoadQ(p, qi, h, q_buf);
                        var dot: f64 = 0.0;
                        for (0..hd) |d| dot += @as(f64, q_buf[d]) * @as(f64, k_buf[d]);
                        const score_l2 = dot * head_scale_l2 * tau;
                        acc += std.math.exp2(score_l2 - lse_val) * w;
                    }
                }
            }
            out_scores[kp_u] = @floatCast(acc * p.inv_q_total);
        } else {
            for (0..p.num_q_heads) |h_u| {
                const h: u32 = @intCast(h_u);
                const kvh = h / g_ratio;
                if (!oracleLoadK(p, k_pos, kvh, k_buf)) continue;
                const inv_t: f32 = if (p.head_inv_temps) |ht| ht[h] else 1.0;
                const head_scale_l2: f64 = @as(f64, attn_scale) * inv_t * LOG2E;
                var acc: f64 = 0.0;
                for (0..p.q_m) |qi_u| {
                    const qi: u32 = @intCast(qi_u);
                    const q_pos = p.q_pos_start + qi;
                    if (k_pos > q_pos or k_pos < oracleWindowLo(q_pos, p.window)) continue;
                    if (p.topk_ids) |tk| {
                        if (p.topk > 0 and (q_pos + 1) > p.topk) {
                            var selected = false;
                            for (0..p.topk) |idx| {
                                if (tk[qi_u * p.topk + idx] == @as(i32, @intCast(k_pos))) {
                                    selected = true;
                                    break;
                                }
                            }
                            if (!selected) continue;
                        }
                    }
                    const lse_val = lse_l2[qi_u * p.num_q_heads + h_u];
                    if (lse_val <= -1.0e29) continue;
                    const tau = oracleQueryTau(q_pos, p.q_log_alpha, p.q_log_n_floor);
                    oracleLoadQ(p, qi, h, q_buf);
                    var dot: f64 = 0.0;
                    for (0..hd) |d| dot += @as(f64, q_buf[d]) * @as(f64, k_buf[d]);
                    const score_l2 = dot * head_scale_l2 * tau;
                    acc += std.math.exp2(score_l2 - lse_val);
                }
                out_scores[h_u * p.ctx_len + kp_u] = @floatCast(acc * p.inv_q_total);
            }
        }
    }

    return .{ .lse_l2 = lse_l2, .out_scores = out_scores };
}

test "spotlight_gqa oracle: GQA grouping, causal mask, all 3 KV layouts, FP16 and INT8_PER32" {
    const a = std.testing.allocator;
    const layouts = [_]OracleKvLayout{ .token_major, .block_head_major, .flat_slot_k };
    const modes = [_]OracleKvMode{ .fp16, .int8_per32 };
    const head_dims = [_]u32{ 64, 128, 256 };

    for (head_dims) |hd| {
        const num_q: u32 = 6;
        const num_kv: u32 = 2; // G = 3 (matches Inkling-2 ratio)
        const blk_sz: u32 = 4;
        const seq_len: u32 = 10;
        const q_m: u32 = 3;
        const q_pos_start: u32 = 5; // causal window cuts off keys >= 6,7,8
        const bt = [_]u32{ 2, 0, 1 };

        const q_f16 = try a.alloc(f16, @as(usize, q_m) * num_q * hd);
        defer a.free(q_f16);
        for (q_f16, 0..) |*v, i| {
            const x: f32 = @sin(@as(f32, @floatFromInt(i + 1)) * 0.17) * 0.5;
            v.* = @floatCast(x);
        }

        const k_tmp = try a.alloc(f32, hd);
        defer a.free(k_tmp);

        for (modes) |mode| {
            const rec_b = oracleRecBytes(mode, hd);
            const recs_per_blk_mult: usize = 2;
            const pool_sz = bt.len * blk_sz * num_kv * recs_per_blk_mult * rec_b;

            for (layouts) |layout| {
                const pool = try a.alloc(u8, pool_sz);
                defer a.free(pool);
                @memset(pool, 0);

                var p = OracleParams{
                    .q_f16 = q_f16,
                    .kv_pool = pool,
                    .block_table = &bt,
                    .num_q_heads = num_q,
                    .num_kv_heads = num_kv,
                    .head_dim = hd,
                    .block_size = blk_sz,
                    .kv_mode = mode,
                    .kv_layout = layout,
                    .q_m = q_m,
                    .q_pos_start = q_pos_start,
                    .ctx_start = 0,
                    .ctx_len = seq_len,
                    .inv_q_total = 1.0 / @as(f32, @floatFromInt(q_m)),
                };

                // Populate K for all positions.
                for (0..seq_len) |kp_u| {
                    const kp: u32 = @intCast(kp_u);
                    for (0..num_kv) |kvh_u| {
                        const kvh: u32 = @intCast(kvh_u);
                        for (0..hd) |d| {
                            k_tmp[d] = @cos(@as(f32, @floatFromInt((kp + 1) * 31 + kvh * 13 + d)) * 0.11) * 0.7;
                        }
                        const rec_const = oracleKRecSlice(p, kp, kvh).?;
                        const off = @intFromPtr(rec_const.ptr) - @intFromPtr(pool.ptr);
                        oracleWriteK(pool[off .. off + rec_b], mode, hd, k_tmp);
                    }
                }

                // Per-head mode: each head's probability mass over [0..q_pos_start+q_m-1] sums to 1.0,
                // and strictly future positions (k_pos > q_pos_start + q_m - 1) have EXACT 0.0 mass.
                const per_head = try oracleRunLseAndAccum(a, p);
                defer a.free(per_head.lse_l2);
                defer a.free(per_head.out_scores);

                for (0..num_q) |h| {
                    var sum_p: f64 = 0.0;
                    for (0..seq_len) |kp| {
                        const v = per_head.out_scores[h * seq_len + kp];
                        try std.testing.expect(std.math.isFinite(v));
                        try std.testing.expect(v >= 0.0);
                        if (kp > q_pos_start + q_m - 1) {
                            try std.testing.expectEqual(@as(f32, 0.0), v);
                        }
                        sum_p += v;
                    }
                    try std.testing.expectApproxEqAbs(@as(f64, 1.0), sum_p, 1e-4);
                }

                // Weighted mode MUST match exact weighted linear combination of per-head scores.
                const hw = [_]f32{ 0.35, 0.0, 0.15, 0.25, 0.10, 0.15 };
                p.head_weights = &hw;
                const wres = try oracleRunLseAndAccum(a, p);
                defer a.free(wres.lse_l2);
                defer a.free(wres.out_scores);

                for (0..seq_len) |kp| {
                    var ref: f64 = 0.0;
                    for (0..num_q) |h| ref += @as(f64, hw[h]) * per_head.out_scores[h * seq_len + kp];
                    try std.testing.expectApproxEqAbs(ref, wres.out_scores[kp], 1e-5);
                }
            }
        }
    }
}

test "spotlight_gqa oracle: online softmax LSE numerical stability, windowing, temps, Inkling-2 scaling & host offload" {
    const a = std.testing.allocator;
    const hd: u32 = 128;
    const num_q: u32 = 4;
    const num_kv: u32 = 2;
    const blk_sz: u32 = 4;
    const rec_b = oracleRecBytes(.fp16, hd);
    const bt = [_]u32{ 0, 1, 2, INVALID_BLOCK };

    const q_f16 = try a.alloc(f16, num_q * hd);
    defer a.free(q_f16);
    // Drive huge finite logits (~+1000) to verify online softmax shift prevents overflow.
    @memset(q_f16, @as(f16, 10.0));

    const vram_pool = try a.alloc(u8, 3 * blk_sz * num_kv * 2 * rec_b);
    defer a.free(vram_pool);
    @memset(vram_pool, 0);
    const host_pool = try a.alloc(u8, 3 * blk_sz * num_kv * 2 * rec_b);
    defer a.free(host_pool);
    @memset(host_pool, 0);

    const k_tmp = try a.alloc(f32, hd);
    defer a.free(k_tmp);

    // Block 1 offloaded to host (`res[1] == -1`); block 0 and 2 resident on VRAM.
    const res_tbl = [_]i32{ 0, -1, 2 };
    const p_base = OracleParams{
        .q_f16 = q_f16,
        .kv_pool = vram_pool,
        .kv_host_pool = host_pool,
        .kv_res = &res_tbl,
        .block_table = &bt,
        .head_inv_temps = &[_]f32{ 1.0, 2.0, 0.5, 1.0 },
        .num_q_heads = num_q,
        .num_kv_heads = num_kv,
        .head_dim = hd,
        .block_size = blk_sz,
        .kv_mode = .fp16,
        .kv_layout = .token_major,
        .q_m = 1,
        .q_pos_start = 11,
        .ctx_start = 0,
        .ctx_len = 12,
        .qk_clip = 22.627417,
        .q_log_alpha = 0.1,
        .q_log_n_floor = 4.0,
        .inv_q_total = 1.0,
    };

    for (0..12) |kp_u| {
        const kp: u32 = @intCast(kp_u);
        for (0..num_kv) |kvh_u| {
            const kvh: u32 = @intCast(kvh_u);
            // Make position 7 sharply dominant even across huge logit magnitude.
            @memset(k_tmp, if (kp == 7) @as(f32, 12.0) else @as(f32, 11.0));
            const blk_i = kp / blk_sz;
            const slot_i = kp % blk_sz;
            const rec_idx = ((@as(usize, bt[blk_i]) * blk_sz + slot_i) * num_kv + kvh) * 2;
            const dst_pool = if (res_tbl[bt[blk_i]] < 0) host_pool else vram_pool;
            oracleWriteK(dst_pool[rec_idx * rec_b ..][0..rec_b], .fp16, hd, k_tmp);
        }
    }

    const r_full = try oracleRunLseAndAccum(a, p_base);
    defer a.free(r_full.lse_l2);
    defer a.free(r_full.out_scores);

    for (0..num_q) |h| {
        try std.testing.expect(std.math.isFinite(r_full.lse_l2[h]));
        var s: f64 = 0.0;
        for (0..12) |kp| s += r_full.out_scores[h * 12 + kp];
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), s, 1e-4);
        // Dominant offloaded key at kp=7 gets highest mass and higher inv_temp sharpens it further.
        try std.testing.expect(r_full.out_scores[h * 12 + 7] > r_full.out_scores[h * 12 + 0]);
    }
    try std.testing.expect(r_full.out_scores[1 * 12 + 7] > r_full.out_scores[0 * 12 + 7]);
    try std.testing.expect(r_full.out_scores[2 * 12 + 7] < r_full.out_scores[0 * 12 + 7]);

    // Sliding window ring excludes positions < q_pos_start - window + 1 (11 - 4 + 1 = 8).
    var p_win = p_base;
    p_win.window = 4;
    p_win.kv_res = null;
    p_win.kv_host_pool = null;
    const r_win = try oracleRunLseAndAccum(a, p_win);
    defer a.free(r_win.lse_l2);
    defer a.free(r_win.out_scores);
    for (0..num_q) |h| {
        for (0..8) |kp| {
            try std.testing.expectEqual(@as(f32, 0.0), r_win.out_scores[h * 12 + kp]);
        }
        var s: f64 = 0.0;
        for (8..12) |kp| s += r_win.out_scores[h * 12 + kp];
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), s, 1e-4);
    }

    // Invalid block sentinel produces clean finite zero mass (no crash / no NaN).
    var p_bad = p_base;
    p_bad.q_pos_start = 12;
    p_bad.ctx_start = 12;
    p_bad.ctx_len = 1;
    const r_bad = try oracleRunLseAndAccum(a, p_bad);
    defer a.free(r_bad.lse_l2);
    defer a.free(r_bad.out_scores);
    for (0..num_q) |h| {
        try std.testing.expectEqual(@as(f32, 0.0), r_bad.out_scores[h]);
    }
}

test "spotlight_gqa oracle: sink-inclusive LSE reduces context mass proportionally and matches absent when -inf" {
    const a = std.testing.allocator;
    const hd: u32 = 128;
    const num_q: u32 = 4;
    const num_kv: u32 = 2;
    const blk_sz: u32 = 4;
    const ctx_len: u32 = 8;
    const rec_b = oracleRecBytes(.fp16, hd);
    const bt = [_]u32{ 0, 1 };

    const q_f16 = try a.alloc(f16, num_q * hd);
    defer a.free(q_f16);
    @memset(q_f16, @as(f16, 0.0)); // all Q*K logits = 0.0 => sum_k exp(0) = ctx_len = 8

    const pool = try a.alloc(u8, bt.len * blk_sz * num_kv * 2 * rec_b);
    defer a.free(pool);
    @memset(pool, 0);

    const p_no_sink = OracleParams{
        .q_f16 = q_f16,
        .kv_pool = pool,
        .block_table = &bt,
        .num_q_heads = num_q,
        .num_kv_heads = num_kv,
        .head_dim = hd,
        .block_size = blk_sz,
        .kv_mode = .fp16,
        .kv_layout = .token_major,
        .q_m = 1,
        .q_pos_start = ctx_len - 1,
        .ctx_start = 0,
        .ctx_len = ctx_len,
        .inv_q_total = 1.0,
    };

    const r_none = try oracleRunLseAndAccum(a, p_no_sink);
    defer a.free(r_none.lse_l2);
    defer a.free(r_none.out_scores);

    // -inf sinks match sinks_va == 0 identically.
    const sinks_inf = [_]f32{ -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32) };
    var p_inf = p_no_sink;
    p_inf.sinks = &sinks_inf;
    const r_inf = try oracleRunLseAndAccum(a, p_inf);
    defer a.free(r_inf.lse_l2);
    defer a.free(r_inf.out_scores);
    for (0..num_q) |h| {
        try std.testing.expectApproxEqAbs(r_none.lse_l2[h], r_inf.lse_l2[h], 1e-6);
        for (0..ctx_len) |kp| {
            try std.testing.expectApproxEqAbs(r_none.out_scores[h * ctx_len + kp], r_inf.out_scores[h * ctx_len + kp], 1e-6);
        }
    }

    // With all Q*K = 0 (exp sum = 8):
    //   head 0: sink = log(8) => exp(sink) = 8 => context mass = 8 / (8 + 8) = 0.5
    //   head 1: sink = log(24) => exp(sink) = 24 => context mass = 8 / (8 + 24) = 0.25
    //   head 2: sink = -inf => context mass = 1.0
    //   head 3: sink = 0.0 => exp(sink) = 1 => context mass = 8 / (8 + 1) = 8/9
    const sinks_mixed = [_]f32{ @log(@as(f32, 8.0)), @log(@as(f32, 24.0)), -std.math.inf(f32), 0.0 };
    var p_sink = p_no_sink;
    p_sink.sinks = &sinks_mixed;
    const r_sink = try oracleRunLseAndAccum(a, p_sink);
    defer a.free(r_sink.lse_l2);
    defer a.free(r_sink.out_scores);

    const expected_mass = [_]f64{ 0.5, 0.25, 1.0, 8.0 / 9.0 };
    for (0..num_q) |h| {
        var mass: f64 = 0.0;
        for (0..ctx_len) |kp| mass += r_sink.out_scores[h * ctx_len + kp];
        try std.testing.expectApproxEqAbs(expected_mass[h], mass, 1e-5);
    }
}

test "spotlight_gqa oracle: Mistral-5 split-KV PLANAR_SPLIT FP16 and INT8_PLANAR_SYM (resident + streaming)" {
    const a = std.testing.allocator;
    const hd: u32 = 256;
    const bs: u32 = 16;
    const num_q: u32 = 16;
    const num_kv: u32 = 1;
    const n_phys_blks: u32 = 4;
    const total_toks: u32 = 36;
    const q_m: u32 = 3;
    const q_pos_start: u32 = 33;
    const ctx_len: u32 = 32;

    var prng = std.Random.DefaultPrng.init(0x51a7_2026);
    const rng = prng.random();

    const q_f16 = try a.alloc(f16, @as(usize, q_m) * num_q * hd);
    defer a.free(q_f16);
    for (q_f16) |*x| x.* = @floatCast(rng.floatNorm(f32) * 0.25);

    const k_vals = try a.alloc(f32, @as(usize, total_toks) * hd);
    defer a.free(k_vals);
    for (k_vals) |*x| x.* = rng.floatNorm(f32) * 0.35;

    // Logical blocks 0,1,2 -> physical 2,0,3 (non-identity mapping).
    const block_table = [_]u32{ 2, 0, 3 };
    const head_w = try a.alloc(f32, num_q);
    defer a.free(head_w);
    for (0..num_q) |h| head_w[h] = 1.0 / @as(f32, @floatFromInt(num_q));

    // Verify invalid combo fails closed.
    try std.testing.expectError(error.InvalidSpotlightKvCombo, oracleRunLseAndAccum(a, .{
        .q_f16 = q_f16,
        .kv_pool = &.{},
        .num_q_heads = num_q,
        .num_kv_heads = num_kv,
        .head_dim = hd,
        .block_size = bs,
        .kv_mode = .int8_planar_sym,
        .kv_layout = .token_major,
        .q_m = q_m,
        .q_pos_start = q_pos_start,
        .ctx_start = 0,
        .ctx_len = ctx_len,
    }));

    inline for ([_]OracleKvMode{ .fp16, .int8_planar_sym }) |mode| {
        const blk_bytes = oraclePlanarBlkBytes(mode, hd, bs);
        // Non-streaming split-KV pool: K-only plane [phys_blk][blk_bytes]
        const dev_pool = try a.alloc(u8, @as(usize, n_phys_blks) * blk_bytes);
        defer a.free(dev_pool);
        @memset(dev_pool, 0);

        // Streaming interleaved [K, V] pools: ring slot 0 holds phys blk 2; host holds phys blks 0,3.
        const ring_pool = try a.alloc(u8, 1 * blk_bytes * 2);
        defer a.free(ring_pool);
        @memset(ring_pool, 0);
        const host_pool = try a.alloc(u8, @as(usize, n_phys_blks) * blk_bytes * 2);
        defer a.free(host_pool);
        @memset(host_pool, 0);
        const res = [_]i32{ -1, -1, 0, -1 };

        for (0..total_toks) |kp| {
            const lb = kp / bs;
            const slot: u32 = @intCast(kp % bs);
            const pb = block_table[lb];
            const vals = k_vals[kp * hd ..][0..hd];
            oracleWritePlanarSplitK(dev_pool[pb * blk_bytes ..][0..blk_bytes], mode, hd, bs, slot, vals);
            if (res[pb] >= 0) {
                const rs: usize = @intCast(res[pb]);
                oracleWritePlanarSplitK(ring_pool[rs * blk_bytes * 2 ..][0..blk_bytes], mode, hd, bs, slot, vals);
            } else {
                oracleWritePlanarSplitK(host_pool[pb * blk_bytes * 2 ..][0..blk_bytes], mode, hd, bs, slot, vals);
            }
        }

        const r_dev = try oracleRunLseAndAccum(a, .{
            .q_f16 = q_f16,
            .kv_pool = dev_pool,
            .block_table = &block_table,
            .head_weights = head_w,
            .num_q_heads = num_q,
            .num_kv_heads = num_kv,
            .head_dim = hd,
            .block_size = bs,
            .kv_mode = mode,
            .kv_layout = .planar_split,
            .q_m = q_m,
            .q_pos_start = q_pos_start,
            .ctx_start = 0,
            .ctx_len = ctx_len,
            .inv_q_total = 1.0 / @as(f32, @floatFromInt(q_m)),
        });
        defer a.free(r_dev.lse_l2);
        defer a.free(r_dev.out_scores);

        const r_stream = try oracleRunLseAndAccum(a, .{
            .q_f16 = q_f16,
            .kv_pool = ring_pool,
            .kv_host_pool = host_pool,
            .kv_res = &res,
            .block_table = &block_table,
            .head_weights = head_w,
            .num_q_heads = num_q,
            .num_kv_heads = num_kv,
            .head_dim = hd,
            .block_size = bs,
            .kv_mode = mode,
            .kv_layout = .planar_split,
            .q_m = q_m,
            .q_pos_start = q_pos_start,
            .ctx_start = 0,
            .ctx_len = ctx_len,
            .inv_q_total = 1.0 / @as(f32, @floatFromInt(q_m)),
        });
        defer a.free(r_stream.lse_l2);
        defer a.free(r_stream.out_scores);

        // Resident and streaming [K, V] paths must agree identically.
        var mass_sum: f64 = 0.0;
        for (0..ctx_len) |kp| {
            try std.testing.expectApproxEqAbs(r_dev.out_scores[kp], r_stream.out_scores[kp], 1e-6);
            mass_sum += r_dev.out_scores[kp];
        }
        try std.testing.expect(mass_sum > 0.0 and mass_sum <= 1.0 + 1e-5);
        for (0..r_dev.lse_l2.len) |i| {
            try std.testing.expectApproxEqAbs(r_dev.lse_l2[i], r_stream.lse_l2[i], 1e-6);
        }

        // Unmapped block (kv_host_pool == null with res < 0) safely skips non-resident blocks.
        const r_skip = try oracleRunLseAndAccum(a, .{
            .q_f16 = q_f16,
            .kv_pool = ring_pool,
            .kv_host_pool = null,
            .kv_res = &res,
            .block_table = &block_table,
            .head_weights = head_w,
            .num_q_heads = num_q,
            .num_kv_heads = num_kv,
            .head_dim = hd,
            .block_size = bs,
            .kv_mode = mode,
            .kv_layout = .planar_split,
            .q_m = q_m,
            .q_pos_start = q_pos_start,
            .ctx_start = 0,
            .ctx_len = ctx_len,
            .inv_q_total = 1.0 / @as(f32, @floatFromInt(q_m)),
        });
        defer a.free(r_skip.lse_l2);
        defer a.free(r_skip.out_scores);
        var skip_mass: f64 = 0.0;
        for (0..ctx_len) |kp| {
            if (kp < bs) {
                try std.testing.expect(r_skip.out_scores[kp] > 0.0);
            } else {
                try std.testing.expectEqual(@as(f32, 0.0), r_skip.out_scores[kp]);
            }
            skip_mass += r_skip.out_scores[kp];
        }
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), skip_mass, 1e-5);
    }
}

test "spotlight_gqa oracle: Muse-Glimmer-1.5 BLOCK_HEAD_MAJOR 32Q:2KV (G=16) FP16 and INT8_PER32" {
    const a = std.testing.allocator;
    const hd: u32 = 128;
    const bs: u32 = 16;
    const num_q: u32 = 32;
    const num_kv: u32 = 2;
    const n_phys_blks: u32 = 3;
    const total_toks: u32 = 20;
    const q_m: u32 = 2;
    const q_pos_start: u32 = 18;
    const ctx_len: u32 = 16;

    var prng = std.Random.DefaultPrng.init(0x611e_2026);
    const rng = prng.random();

    const q_f16 = try a.alloc(f16, @as(usize, q_m) * num_q * hd);
    defer a.free(q_f16);
    for (q_f16) |*x| x.* = @floatCast(rng.floatNorm(f32) * 0.25);

    const k_vals = try a.alloc(f32, @as(usize, total_toks) * num_kv * hd);
    defer a.free(k_vals);
    for (k_vals) |*x| x.* = rng.floatNorm(f32) * 0.35;

    const block_table = [_]u32{ 2, 0 };
    const head_w = try a.alloc(f32, num_q);
    defer a.free(head_w);
    for (0..num_q) |h| head_w[h] = 1.0 / @as(f32, @floatFromInt(num_q));

    var res_f16: [ctx_len]f32 = undefined;
    var res_i8: [ctx_len]f32 = undefined;

    inline for ([_]OracleKvMode{ .fp16, .int8_per32 }) |mode| {
        const rec_bytes = oracleRecBytes(mode, hd);
        const pool_recs = @as(usize, num_kv) * bs;
        const pool = try a.alloc(u8, @as(usize, n_phys_blks) * 2 * pool_recs * rec_bytes);
        defer a.free(pool);
        @memset(pool, 0);

        for (0..total_toks) |kp| {
            const pb = block_table[kp / bs];
            const slot: u32 = @intCast(kp % bs);
            for (0..num_kv) |kvh| {
                const rec_idx = @as(usize, pb) * 2 * pool_recs + kvh * bs + slot;
                oracleWriteK(pool[rec_idx * rec_bytes ..][0..rec_bytes], mode, hd, k_vals[(kp * num_kv + kvh) * hd ..][0..hd]);
            }
        }

        const r = try oracleRunLseAndAccum(a, .{
            .q_f16 = q_f16,
            .kv_pool = pool,
            .block_table = &block_table,
            .head_weights = head_w,
            .num_q_heads = num_q,
            .num_kv_heads = num_kv,
            .head_dim = hd,
            .block_size = bs,
            .kv_mode = mode,
            .kv_layout = .block_head_major,
            .q_m = q_m,
            .q_pos_start = q_pos_start,
            .ctx_start = 0,
            .ctx_len = ctx_len,
            .inv_q_total = 1.0 / @as(f32, @floatFromInt(q_m)),
        });
        defer a.free(r.lse_l2);
        defer a.free(r.out_scores);

        var mass: f64 = 0.0;
        for (0..ctx_len) |kp| {
            mass += r.out_scores[kp];
            if (mode == .fp16) res_f16[kp] = r.out_scores[kp] else res_i8[kp] = r.out_scores[kp];
        }
        try std.testing.expect(mass > 0.0 and mass <= 1.0 + 1e-5);
    }

    // INT8_PER32 closely tracks FP16 attention mass distribution.
    var max_diff: f32 = 0.0;
    for (0..ctx_len) |kp| max_diff = @max(max_diff, @abs(res_f16[kp] - res_i8[kp]));
    try std.testing.expect(max_diff < 5e-3);
}

test "spotlight_gqa oracle: sparse DSA top-k mask excludes unselected tokens and renormalizes selected mass" {
    const a = std.testing.allocator;
    const hd: u32 = 64;
    const bs: u32 = 16;
    const num_q: u32 = 4;
    const num_kv: u32 = 1;
    const total_toks: u32 = 18;
    const ctx_len: u32 = 16;
    const q_m: u32 = 2;
    const q_pos_start: u32 = 16;
    const topk: u32 = 4;

    const q_f16 = try a.alloc(f16, @as(usize, q_m) * num_q * hd);
    defer a.free(q_f16);
    @memset(q_f16, @as(f16, 0.0));

    const blk_bytes = oraclePlanarBlkBytes(.fp16, hd, bs);
    const pool = try a.alloc(u8, 2 * blk_bytes);
    defer a.free(pool);
    @memset(pool, 0);

    // Query 0 selects {1, 3, 7, 11}; query 1 selects {2, 3, 10, -1} (with invalid sentinel).
    const topk_ids = [_]i32{ 1, 3, 7, 11, 2, 3, 10, -1 };
    const head_w = [_]f32{ 0.25, 0.25, 0.25, 0.25 };

    const r = try oracleRunLseAndAccum(a, .{
        .q_f16 = q_f16,
        .kv_pool = pool,
        .head_weights = &head_w,
        .topk_ids = &topk_ids,
        .topk = topk,
        .num_q_heads = num_q,
        .num_kv_heads = num_kv,
        .head_dim = hd,
        .block_size = bs,
        .kv_mode = .fp16,
        .kv_layout = .planar_split,
        .q_m = q_m,
        .q_pos_start = q_pos_start,
        .ctx_start = 0,
        .ctx_len = ctx_len,
        .inv_q_total = 0.5,
    });
    defer a.free(r.lse_l2);
    defer a.free(r.out_scores);

    _ = total_toks;
    var mass: f64 = 0.0;
    for (0..ctx_len) |kp| mass += r.out_scores[kp];
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), mass, 1e-5);
    // Query 0 contributes 0.5/4 each to {1,3,7,11}; query 1 contributes 0.5/3 each to {2,3,10}.
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), r.out_scores[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.125), r.out_scores[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5 / 3.0), r.out_scores[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.125 + 0.5 / 3.0), r.out_scores[3], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), r.out_scores[4], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.125), r.out_scores[7], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5 / 3.0), r.out_scores[10], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.125), r.out_scores[11], 1e-5);
}

// ---------------------------------------------------------------------------
// CPU Oracle for HIX2-KIR Wave32 DeepSeek-V4.1 MLA Spotlight kernels
// Mirrors kernels/hip/deepseek41/dsv41_spotlight_mla.hip bit-for-bit in semantics.
// ---------------------------------------------------------------------------

const Ds41OracleKvMode = enum(u32) {
    fp16 = 0,
    int8_g32 = 1,
};

const Ds41OracleParams = struct {
    q_f16: []const f16, // [q_m, n_heads, head_dim] contiguous [q_nope | q_pe]
    window_f16: []const f16, // [window_cap, head_dim]
    recent_f16: ?[]const f16 = null, // optional [chunk_m, head_dim]
    main_kv: ?[]const u8 = null, // FP16 or INT8 g32 compressed rows / VRAM ring
    selected: ?[]const i32 = null, // [q_m, selected_stride]
    res_table: ?[]const i32 = null, // optional [n_rows] ring residency table
    sink: ?[]const f32 = null, // optional [n_heads] natural-log sink logits
    head_weights: ?[]const f32 = null, // optional [n_heads]
    head_inv_temps: ?[]const f32 = null, // optional [n_heads]
    n_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    window_cap: u32,
    ratio: u32,
    selected_k: u32,
    selected_stride: u32,
    n_rows: u32 = 0,
    n_slots: u32 = 0,
    kv_mode: Ds41OracleKvMode = .fp16,
    q_m: u32,
    q_pos_start: u32,
    recent_pos_start: u32 = 0,
    ctx_start: u32,
    ctx_len: u32,
    attn_scale: f32 = 0.0,
    inv_q_total: f32 = 1.0,
};

fn ds41CompRowBytes(mode: Ds41OracleKvMode, head_dim: u32) usize {
    return switch (mode) {
        .fp16 => @as(usize, head_dim) * 2,
        .int8_g32 => @as(usize, head_dim) + @as(usize, head_dim / 32) * 4,
    };
}

fn ds41ReadCompRow(p: Ds41OracleParams, crow: i32, out_k: []f32) bool {
    if (crow < 0) return false;
    const raw = p.main_kv orelse return false;
    var eff: u32 = @intCast(crow);
    if (p.res_table) |res| {
        if (p.n_rows != 0 and eff >= p.n_rows) return false;
        if (eff >= res.len) return false;
        const slot = res[eff];
        if (slot < 0) return false;
        if (p.n_slots != 0 and @as(u32, @intCast(slot)) >= p.n_slots) return false;
        eff = @intCast(slot);
    }
    const rb = ds41CompRowBytes(p.kv_mode, p.head_dim);
    const off = @as(usize, eff) * rb;
    if (off + rb > raw.len) return false;
    const rec = raw[off .. off + rb];
    switch (p.kv_mode) {
        .fp16 => {
            for (0..p.head_dim) |d| {
                const bits = std.mem.readInt(u16, rec[d * 2 ..][0..2], .little);
                out_k[d] = @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .int8_g32 => {
            const n_grp = p.head_dim / 32;
            for (0..n_grp) |g| {
                const meta_off = @as(usize, p.head_dim) + g * 4;
                const sc_bits = std.mem.readInt(u16, rec[meta_off..][0..2], .little);
                const zp_bits = std.mem.readInt(u16, rec[meta_off + 2 ..][0..2], .little);
                const sc: f32 = @floatCast(@as(f16, @bitCast(sc_bits)));
                const zp: f32 = @floatCast(@as(f16, @bitCast(zp_bits)));
                for (0..32) |i| {
                    const q_i8: i8 = @bitCast(rec[g * 32 + i]);
                    out_k[g * 32 + i] = @as(f32, @floatFromInt(q_i8)) * sc + zp;
                }
            }
        },
    }
    return true;
}

fn ds41ReadSwaRow(p: Ds41OracleParams, kpos: u32, out_k: []f32) bool {
    if (p.window_cap == 0) return false;
    if (p.recent_f16) |rec| {
        if (kpos >= p.recent_pos_start) {
            const off = @as(usize, kpos - p.recent_pos_start) * p.head_dim;
            if (off + p.head_dim > rec.len) return false;
            for (0..p.head_dim) |d| out_k[d] = @floatCast(rec[off + d]);
            return true;
        }
    }
    const slot = kpos % p.window_cap;
    const off = @as(usize, slot) * p.head_dim;
    if (off + p.head_dim > p.window_f16.len) return false;
    for (0..p.head_dim) |d| out_k[d] = @floatCast(p.window_f16[off + d]);
    return true;
}

fn ds41DotNopePlusPe(q: []const f32, k: []const f32, nope_dim: u32) f64 {
    var dot_nope: f64 = 0.0;
    var dot_pe: f64 = 0.0;
    for (0..q.len) |d| {
        const prod = @as(f64, q[d]) * @as(f64, k[d]);
        if (d < nope_dim) dot_nope += prod else dot_pe += prod;
    }
    return dot_nope + dot_pe;
}

fn ds41SpotOracleRun(allocator: std.mem.Allocator, p: Ds41OracleParams) !struct { lse_l2: []f32, out_scores: []f32 } {
    const hd = p.head_dim;
    const nope_dim = hd - p.rope_dim;
    const attn_scale: f64 = if (p.attn_scale > 0.0)
        @as(f64, p.attn_scale)
    else
        (1.0 / @sqrt(@as(f64, @floatFromInt(hd))));

    const lse_l2 = try allocator.alloc(f32, @as(usize, p.q_m) * p.n_heads);
    errdefer allocator.free(lse_l2);

    const q_buf = try allocator.alloc(f32, hd);
    defer allocator.free(q_buf);
    const k_buf = try allocator.alloc(f32, hd);
    defer allocator.free(k_buf);

    // LSE pass (mirrors hix2_ds41_spotlight_mla_lse_f16).
    for (0..p.q_m) |qi_u| {
        const qi: u32 = @intCast(qi_u);
        const cur_pos = p.q_pos_start + qi;
        const swa_n: u32 = if (p.window_cap == 0) 0 else @min(cur_pos + 1, p.window_cap);
        const swa_first: u32 = cur_pos + 1 - swa_n;
        const sel_n: u32 = if (p.ratio == 0 or p.selected_k == 0 or p.selected == null or p.main_kv == null)
            0
        else
            @min((cur_pos + 1) / p.ratio, p.selected_k);

        for (0..p.n_heads) |h_u| {
            const inv_t: f64 = if (p.head_inv_temps) |ht| @as(f64, ht[h_u]) else 1.0;
            const eff_scale_l2 = attn_scale * inv_t * LOG2E;
            const q_off = (qi_u * p.n_heads + h_u) * hd;
            for (0..hd) |d| q_buf[d] = @floatCast(p.q_f16[q_off + d]);

            var m_l2: f64 = -1.0e30;
            var l_i: f64 = 0.0;
            var swa_i: u32 = 0;
            while (swa_i < swa_n) : (swa_i += 1) {
                if (!ds41ReadSwaRow(p, swa_first + swa_i, k_buf)) continue;
                const sc = ds41DotNopePlusPe(q_buf, k_buf, nope_dim) * eff_scale_l2;
                if (sc > m_l2) {
                    const alpha = if (m_l2 > -1.0e29) std.math.exp2(m_l2 - sc) else 0.0;
                    l_i = l_i * alpha + 1.0;
                    m_l2 = sc;
                } else if (m_l2 > -1.0e29) {
                    l_i += std.math.exp2(sc - m_l2);
                }
            }
            if (sel_n > 0) {
                const sel_row = p.selected.?[qi_u * p.selected_stride ..][0..sel_n];
                for (sel_row) |crow| {
                    if (!ds41ReadCompRow(p, crow, k_buf)) continue;
                    const sc = ds41DotNopePlusPe(q_buf, k_buf, nope_dim) * eff_scale_l2;
                    if (sc > m_l2) {
                        const alpha = if (m_l2 > -1.0e29) std.math.exp2(m_l2 - sc) else 0.0;
                        l_i = l_i * alpha + 1.0;
                        m_l2 = sc;
                    } else if (m_l2 > -1.0e29) {
                        l_i += std.math.exp2(sc - m_l2);
                    }
                }
            }
            if (p.sink) |sk| {
                const sink_raw: f64 = @as(f64, sk[h_u]);
                if (sink_raw > -1.0e29) {
                    const sink_l2 = sink_raw * inv_t * LOG2E;
                    if (sink_l2 > m_l2) {
                        const alpha = if (m_l2 > -1.0e29) std.math.exp2(m_l2 - sink_l2) else 0.0;
                        l_i = l_i * alpha + 1.0;
                        m_l2 = sink_l2;
                    } else if (m_l2 > -1.0e29) {
                        l_i += std.math.exp2(sink_l2 - m_l2);
                    }
                }
            }
            lse_l2[qi_u * p.n_heads + h_u] = if (l_i > 0.0 and m_l2 > -1.0e29)
                @floatCast(m_l2 + @log2(@max(l_i, 1.0e-30)))
            else
                -1.0e30;
        }
    }

    const weighted = (p.head_weights != null);
    const out_len = if (weighted) @as(usize, p.ctx_len) else (@as(usize, p.n_heads) * p.ctx_len);
    const out_scores = try allocator.alloc(f32, out_len);
    errdefer allocator.free(out_scores);
    @memset(out_scores, 0.0);

    const inv_ratio: f64 = if (p.ratio > 0) (1.0 / @as(f64, @floatFromInt(p.ratio))) else 0.0;
    const swa_k_buf = try allocator.alloc(f32, hd);
    defer allocator.free(swa_k_buf);
    const comp_k_buf = try allocator.alloc(f32, hd);
    defer allocator.free(comp_k_buf);

    // Key-driven accumulation pass (mirrors hix2_ds41_spotlight_mla_accum_f16).
    for (0..p.ctx_len) |kp_u| {
        const k_pos: u32 = p.ctx_start + @as(u32, @intCast(kp_u));
        const has_swa_k = ds41ReadSwaRow(p, k_pos, swa_k_buf);
        const crow: i32 = if (p.ratio > 0) @intCast(k_pos / p.ratio) else -1;
        const has_comp_k = (p.ratio > 0) and ds41ReadCompRow(p, crow, comp_k_buf);

        const h_count: usize = if (weighted) 1 else p.n_heads;
        for (0..h_count) |hy| {
            var acc: f64 = 0.0;
            for (0..p.q_m) |qi_u| {
                const q_pos = p.q_pos_start + @as(u32, @intCast(qi_u));
                if (k_pos > q_pos) continue;
                const swa_n: u32 = if (p.window_cap == 0) 0 else @min(q_pos + 1, p.window_cap);
                const in_swa = has_swa_k and (swa_n > 0) and (k_pos >= (q_pos + 1 - swa_n));
                var comp_matches: usize = 0;
                const sel_n: u32 = if (p.ratio == 0 or p.selected_k == 0 or p.selected == null or p.main_kv == null)
                    0
                else
                    @min((q_pos + 1) / p.ratio, p.selected_k);
                if (has_comp_k and sel_n > 0 and @as(u32, @intCast(crow)) < ((q_pos + 1) / p.ratio)) {
                    const sel_row = p.selected.?[qi_u * p.selected_stride ..][0..sel_n];
                    for (sel_row) |s| {
                        if (s == crow) comp_matches += 1;
                    }
                }
                if (!in_swa and comp_matches == 0) continue;

                const h0: usize = if (weighted) 0 else hy;
                const h1: usize = if (weighted) p.n_heads else (hy + 1);
                for (h0..h1) |h| {
                    const w: f64 = if (weighted) @as(f64, p.head_weights.?[h]) else 1.0;
                    if (w == 0.0) continue;
                    const lse_val: f64 = @as(f64, lse_l2[qi_u * p.n_heads + h]);
                    if (lse_val <= -1.0e29) continue;
                    const inv_t: f64 = if (p.head_inv_temps) |ht| @as(f64, ht[h]) else 1.0;
                    const eff_scale_l2 = attn_scale * inv_t * LOG2E;
                    const q_off = (qi_u * p.n_heads + h) * hd;
                    for (0..hd) |d| q_buf[d] = @floatCast(p.q_f16[q_off + d]);

                    var mass: f64 = 0.0;
                    if (in_swa) {
                        const sc = ds41DotNopePlusPe(q_buf, swa_k_buf, nope_dim) * eff_scale_l2;
                        mass += std.math.exp2(sc - lse_val);
                    }
                    if (comp_matches > 0) {
                        const sc = ds41DotNopePlusPe(q_buf, comp_k_buf, nope_dim) * eff_scale_l2;
                        mass += std.math.exp2(sc - lse_val) * @as(f64, @floatFromInt(comp_matches)) * inv_ratio;
                    }
                    acc += mass * w;
                }
            }
            const dst = if (weighted) kp_u else (hy * p.ctx_len + kp_u);
            out_scores[dst] = @floatCast(acc * p.inv_q_total);
        }
    }

    return .{ .lse_l2 = lse_l2, .out_scores = out_scores };
}

test "dsv41_spotlight_mla oracle: q_nope.c_kv + q_pe.k_pe, SWA+DSA sparse mass, FP16/INT8_G32, ring, sinks & weighted parity" {
    const a = std.testing.allocator;
    const hd: u32 = 512;
    const rope_dim: u32 = 64;
    const n_heads: u32 = 4;
    const window_cap: u32 = 4;
    const ratio: u32 = 2;
    const ctx_len: u32 = 12; // 6 compressed rows: 0..5
    const q_m: u32 = 2;
    const q_pos_start: u32 = 12; // recent chunk starts at 10 (covers kpos 10, 11 in recent_f16)
    const recent_pos_start: u32 = 10;
    const selected_k: u32 = 4;

    var prng = std.Random.DefaultPrng.init(0xD541_5007);
    const rng = prng.random();

    const q_f16 = try a.alloc(f16, @as(usize, q_m) * n_heads * hd);
    defer a.free(q_f16);
    for (q_f16) |*x| x.* = @floatCast(rng.floatNorm(f32) * 0.25);

    const win_f16 = try a.alloc(f16, @as(usize, window_cap) * hd);
    defer a.free(win_f16);
    for (win_f16) |*x| x.* = @floatCast(rng.floatNorm(f32) * 0.30);

    const recent_f16 = try a.alloc(f16, 4 * hd); // positions 10..13
    defer a.free(recent_f16);
    for (recent_f16) |*x| x.* = @floatCast(rng.floatNorm(f32) * 0.30);

    const n_comp: usize = 6;
    const comp_f32 = try a.alloc(f32, n_comp * hd);
    defer a.free(comp_f32);
    for (comp_f32) |*x| x.* = rng.floatNorm(f32) * 0.35;

    // Build FP16 and INT8_G32 compressed KV pools (plus ring-mapped pool with row 2 evicted = -1).
    const rb_f16 = ds41CompRowBytes(.fp16, hd);
    const main_f16 = try a.alloc(u8, n_comp * rb_f16);
    defer a.free(main_f16);
    for (0..n_comp) |ci| {
        oracleWriteK(main_f16[ci * rb_f16 ..][0..rb_f16], .fp16, hd, comp_f32[ci * hd ..][0..hd]);
    }

    const rb_i8 = ds41CompRowBytes(.int8_g32, hd);
    const main_i8 = try a.alloc(u8, n_comp * rb_i8);
    defer a.free(main_i8);
    for (0..n_comp) |ci| {
        oracleWriteK(main_i8[ci * rb_i8 ..][0..rb_i8], .int8_per32, hd, comp_f32[ci * hd ..][0..hd]);
    }

    // Query 0 selects rows {0, 1, 3, 5}; Query 1 selects {0, 0, 2, -1} (duplicate + invalid sentinel).
    const selected = [_]i32{ 0, 1, 3, 5, 0, 0, 2, -1 };
    const head_w = [_]f32{ 0.4, 0.0, 0.25, 0.35 };
    const inv_temps = [_]f32{ 1.0, 1.5, 0.8, 1.2 };
    const sinks = [_]f32{ 0.2, -0.5, -std.math.inf(f32), 0.7 };

    // 1. FP16 per-head + weighted parity & exact probability conservation (with sink = -inf on head 2).
    const p_f16 = Ds41OracleParams{
        .q_f16 = q_f16,
        .window_f16 = win_f16,
        .recent_f16 = recent_f16,
        .main_kv = main_f16,
        .selected = &selected,
        .sink = &sinks,
        .head_inv_temps = &inv_temps,
        .n_heads = n_heads,
        .head_dim = hd,
        .rope_dim = rope_dim,
        .window_cap = window_cap,
        .ratio = ratio,
        .selected_k = selected_k,
        .selected_stride = selected_k,
        .kv_mode = .fp16,
        .q_m = q_m,
        .q_pos_start = q_pos_start,
        .recent_pos_start = recent_pos_start,
        .ctx_start = 0,
        .ctx_len = ctx_len,
        .inv_q_total = 1.0 / @as(f32, @floatFromInt(q_m)),
    };
    const r_ph = try ds41SpotOracleRun(a, p_f16);
    defer a.free(r_ph.lse_l2);
    defer a.free(r_ph.out_scores);

    // Unselected compressed row 4 (tokens 8, 9) is strictly outside SWA window (>= 9 for q0=12, >= 10 for q1=13):
    // token 8 MUST receive exact 0.0 mass on every head!
    for (0..n_heads) |h| {
        try std.testing.expectEqual(@as(f32, 0.0), r_ph.out_scores[h * ctx_len + 8]);
        var mass: f64 = 0.0;
        for (0..ctx_len) |kp| {
            const v = r_ph.out_scores[h * ctx_len + kp];
            try std.testing.expect(std.math.isFinite(v) and v >= 0.0);
            mass += v;
        }
        try std.testing.expect(mass > 0.0 and mass <= 1.0 + 1e-4);
    }
    // Tokens 0 and 1 share compressed row 0 equally (neither is in SWA) => identical mass!
    for (0..n_heads) |h| {
        try std.testing.expectApproxEqAbs(r_ph.out_scores[h * ctx_len + 0], r_ph.out_scores[h * ctx_len + 1], 1e-6);
    }

    var p_w = p_f16;
    p_w.head_weights = &head_w;
    const r_w = try ds41SpotOracleRun(a, p_w);
    defer a.free(r_w.lse_l2);
    defer a.free(r_w.out_scores);
    for (0..ctx_len) |kp| {
        var ref: f64 = 0.0;
        for (0..n_heads) |h| ref += @as(f64, head_w[h]) * r_ph.out_scores[h * ctx_len + kp];
        try std.testing.expectApproxEqAbs(ref, r_w.out_scores[kp], 1e-5);
    }

    // 2. INT8_G32 closely tracks FP16 MLA attention mass.
    var p_i8 = p_w;
    p_i8.main_kv = main_i8;
    p_i8.kv_mode = .int8_g32;
    const r_i8 = try ds41SpotOracleRun(a, p_i8);
    defer a.free(r_i8.lse_l2);
    defer a.free(r_i8.out_scores);
    var max_diff: f32 = 0.0;
    for (0..ctx_len) |kp| max_diff = @max(max_diff, @abs(r_w.out_scores[kp] - r_i8.out_scores[kp]));
    try std.testing.expect(max_diff < 5e-3);

    // 3. VRAM CLOCK ring indirection skips evicted row 2 (-1) and remaps resident rows cleanly.
    const n_slots: usize = 3;
    const ring_f16 = try a.alloc(u8, n_slots * rb_f16);
    defer a.free(ring_f16);
    // Map crow 0 -> slot 2, crow 1 -> slot 0, crow 2 -> -1 (evicted), crow 3 -> slot 1, crow 4/5 -> -1.
    const res_tbl = [_]i32{ 2, 0, -1, 1, -1, -1 };
    @memcpy(ring_f16[2 * rb_f16 ..][0..rb_f16], main_f16[0 * rb_f16 ..][0..rb_f16]);
    @memcpy(ring_f16[0 * rb_f16 ..][0..rb_f16], main_f16[1 * rb_f16 ..][0..rb_f16]);
    @memcpy(ring_f16[1 * rb_f16 ..][0..rb_f16], main_f16[3 * rb_f16 ..][0..rb_f16]);
    var p_ring = p_w;
    p_ring.main_kv = ring_f16;
    p_ring.res_table = &res_tbl;
    p_ring.n_rows = n_comp;
    p_ring.n_slots = n_slots;
    const r_ring = try ds41SpotOracleRun(a, p_ring);
    defer a.free(r_ring.lse_l2);
    defer a.free(r_ring.out_scores);
    // Row 2 (tokens 4, 5) is evicted and outside SWA => exact 0.0 mass!
    try std.testing.expectEqual(@as(f32, 0.0), r_ring.out_scores[4]);
    try std.testing.expectEqual(@as(f32, 0.0), r_ring.out_scores[5]);
    try std.testing.expect(r_ring.out_scores[0] > 0.0);

    // 4. Verify q_nope and q_pe both contribute identically (pure RoPE-tail key vs pure nope key).
    const z_q = try a.alloc(f16, hd);
    defer a.free(z_q);
    @memset(z_q, @as(f16, 0.0));
    z_q[0] = @floatCast(@as(f32, 2.0)); // q_nope[0] = 2
    z_q[hd - rope_dim] = @floatCast(@as(f32, 2.0)); // q_pe[0] = 2

    const z_win = try a.alloc(f16, 2 * hd);
    defer a.free(z_win);
    @memset(z_win, @as(f16, 0.0));
    z_win[0 * hd + 0] = @floatCast(@as(f32, 3.0)); // pos 0: pure c_kv[0] = 3 -> dot = 6
    z_win[1 * hd + (hd - rope_dim)] = @floatCast(@as(f32, 3.0)); // pos 1: pure k_pe[0] = 3 -> dot = 6

    const r_split = try ds41SpotOracleRun(a, .{
        .q_f16 = z_q,
        .window_f16 = z_win,
        .n_heads = 1,
        .head_dim = hd,
        .rope_dim = rope_dim,
        .window_cap = 2,
        .ratio = 0,
        .selected_k = 0,
        .selected_stride = 0,
        .q_m = 1,
        .q_pos_start = 1,
        .ctx_start = 0,
        .ctx_len = 2,
        .inv_q_total = 1.0,
    });
    defer a.free(r_split.lse_l2);
    defer a.free(r_split.out_scores);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), r_split.out_scores[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), r_split.out_scores[1], 1e-6);
}

test "deepseek41 spotlight wire prompt and response JSON round-trip" {
    const a = std.testing.allocator;
    const spotlight = @import("server/spotlight.zig");
    const body =
        \\{"model":"deepseek41","items":["fn nope() {}","fn target() { return 42; }"],"questions":{"q0":{"probe":"find target"}},"thinking":"high"}
    ;
    var req = try spotlight.parseSpotlightRequest(a, body, "deepseek41");
    defer req.deinit();

    var built = try spotlight.buildSpotlightPrompt(a, null, &req, .deepseek41);
    defer built.deinit();
    try std.testing.expect(built.ctx_tok_end > built.ctx_tok_start);
    try std.testing.expectEqual(@as(usize, 1), built.query_slices.len);

    // Sidecar calibrated response emits exact scores array matching items.len.
    const tok_s = try a.dupe(f32, &.{});
    defer a.free(tok_s);
    const line_s = try a.dupe(f32, &.{ 0.125, 0.875 });
    defer a.free(line_s);
    var q_arr = [_]@import("model/spotlight_types.zig").SpotlightQueryScores{
        .{ .token_scores = tok_s, .line_scores = line_s },
    };
    const res = @import("model/spotlight_types.zig").SpotlightResult{ .query_scores = &q_arr };
    const json = try spotlight.formatSpotlightResponseJson(a, &req, &built, &res);
    defer a.free(json);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"q0\":{\"scores\":[0.125000,0.875000]}") != null);
}
