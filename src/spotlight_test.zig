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
};

const OracleKvLayout = enum(u32) {
    token_major = 0,
    block_head_major = 1,
    flat_slot_k = 2,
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
    };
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

            var m_l2: f64 = -1.0e30;
            var l_i: f64 = 0.0;
            var kp: u32 = kv_lo;
            while (kp < kv_hi) : (kp += 1) {
                const rec = oracleKRecSlice(p, kp, kvh) orelse continue;
                oracleReadK(rec, p.kv_mode, hd, k_buf);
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
                const rec = oracleKRecSlice(p, k_pos, kvh) orelse continue;
                oracleReadK(rec, p.kv_mode, hd, k_buf);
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
                const rec = oracleKRecSlice(p, k_pos, kvh) orelse continue;
                oracleReadK(rec, p.kv_mode, hd, k_buf);
                const inv_t: f32 = if (p.head_inv_temps) |ht| ht[h] else 1.0;
                const head_scale_l2: f64 = @as(f64, attn_scale) * inv_t * LOG2E;
                var acc: f64 = 0.0;
                for (0..p.q_m) |qi_u| {
                    const qi: u32 = @intCast(qi_u);
                    const q_pos = p.q_pos_start + qi;
                    if (k_pos > q_pos or k_pos < oracleWindowLo(q_pos, p.window)) continue;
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
