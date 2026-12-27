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
