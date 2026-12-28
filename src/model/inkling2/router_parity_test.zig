//! Host reference parity test for `hix2_kir_moe_router::topk_select_reg_wave32`.
//! Verifies exact expert IDs (including lower-index tie-breaks), `used_mask` tracking
//! across up to 8 Wave32 chunks (`ne <= 256`), and normalized route weights.

const std = @import("std");

fn refTopkScalar(
    scores: []const f32,
    bias: []const f32,
    top_k: usize,
    route_scale: f32,
    out_ids: []u32,
    out_wts: []f32,
) void {
    var used: [256]bool = @splat(false);
    var sum_r: f32 = 0.0;
    for (0..top_k) |k| {
        var bv: f32 = -1.0e30;
        var be: u32 = 0xFFFFFFFF;
        for (scores, 0..) |s, e| {
            if (used[e]) continue;
            const key = s + bias[e];
            if (key > bv or (key == bv and @as(u32, @intCast(e)) < be)) {
                bv = key;
                be = @intCast(e);
            }
        }
        used[be] = true;
        const w = scores[be];
        out_ids[k] = be;
        out_wts[k] = w;
        sum_r += w;
    }
    const inv = route_scale / (sum_r + 1.0e-20);
    for (0..top_k) |k| {
        out_wts[k] *= inv;
    }
}

fn simTopkRegWave32(
    scores: []const f32,
    bias: []const f32,
    top_k: usize,
    route_scale: f32,
    out_ids: []u32,
    out_wts: []f32,
) void {
    const ne: u32 = @intCast(scores.len);
    const n_chunks: u32 = (ne + 31) >> 5;
    var sb: [32][8]f32 = undefined;
    var used_mask: [32]u32 = @splat(0);

    for (0..32) |lane_usize| {
        const lane: u32 = @intCast(lane_usize);
        for (0..8) |j_usize| {
            const j: u32 = @intCast(j_usize);
            const e = j * 32 + lane;
            sb[lane_usize][j_usize] = if (j < n_chunks and e < ne)
                scores[e] + bias[e]
            else
                -1.0e30;
        }
    }

    var sum_r: f32 = 0.0;
    for (0..top_k) |k| {
        var lane_bv: [32]f32 = undefined;
        var lane_be: [32]u32 = undefined;
        for (0..32) |lane_usize| {
            const lane: u32 = @intCast(lane_usize);
            var bv: f32 = -1.0e30;
            var be: u32 = 0xFFFFFFFF;
            for (0..8) |j_usize| {
                const j: u32 = @intCast(j_usize);
                const e = j * 32 + lane;
                if (j < n_chunks and e < ne and ((used_mask[lane_usize] >> @intCast(j)) & 1) == 0) {
                    const key = sb[lane_usize][j_usize];
                    if (key > bv or (key == bv and e < be)) {
                        bv = key;
                        be = e;
                    }
                }
            }
            lane_bv[lane_usize] = bv;
            lane_be[lane_usize] = be;
        }

        // Exact Wave32 XOR-butterfly argmax (masks 16, 8, 4, 2, 1).
        inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
            var next_bv: [32]f32 = undefined;
            var next_be: [32]u32 = undefined;
            for (0..32) |lane_usize| {
                const peer = lane_usize ^ mask;
                var bv = lane_bv[lane_usize];
                var be = lane_be[lane_usize];
                const ov = lane_bv[peer];
                const oe = lane_be[peer];
                if (ov > bv or (ov == bv and oe < be)) {
                    bv = ov;
                    be = oe;
                }
                next_bv[lane_usize] = bv;
                next_be[lane_usize] = be;
            }
            lane_bv = next_bv;
            lane_be = next_be;
        }

        const be = lane_be[0];
        for (0..32) |lane_usize| {
            const lane: u32 = @intCast(lane_usize);
            if ((be & 31) == lane and (be >> 5) < 8) {
                used_mask[lane_usize] |= @as(u32, 1) << @intCast(be >> 5);
            }
        }
        const w_sel = scores[be];
        out_ids[k] = be;
        out_wts[k] = w_sel;
        sum_r += w_sel;
    }

    const inv = route_scale / (sum_r + 1.0e-20);
    for (0..top_k) |k| {
        out_wts[k] *= inv;
    }
}

test "inkling2 topk_select_reg_wave32 matches scalar reference across sizes and ties" {
    const cases = [_]struct { ne: usize, tk: usize }{
        .{ .ne = 1, .tk = 1 },
        .{ .ne = 8, .tk = 4 },
        .{ .ne = 32, .tk = 8 },
        .{ .ne = 33, .tk = 8 },
        .{ .ne = 128, .tk = 8 },
        .{ .ne = 256, .tk = 8 },
    };

    var prng = std.Random.DefaultPrng.init(0xC0DE_1234);
    const rng = prng.random();
    var scores: [256]f32 = undefined;
    var bias: [256]f32 = undefined;
    var ref_ids: [8]u32 = undefined;
    var got_ids: [8]u32 = undefined;
    var ref_wts: [8]f32 = undefined;
    var got_wts: [8]f32 = undefined;

    for (cases) |c| {
        // Random case with negative and positive biases.
        for (0..c.ne) |i| {
            scores[i] = rng.float(f32);
            bias[i] = (rng.float(f32) - 0.5) * 0.4;
        }
        refTopkScalar(scores[0..c.ne], bias[0..c.ne], c.tk, 2.5, ref_ids[0..c.tk], ref_wts[0..c.tk]);
        simTopkRegWave32(scores[0..c.ne], bias[0..c.ne], c.tk, 2.5, got_ids[0..c.tk], got_wts[0..c.tk]);
        try std.testing.expectEqualSlices(u32, ref_ids[0..c.tk], got_ids[0..c.tk]);
        for (0..c.tk) |k| {
            try std.testing.expectEqual(ref_wts[k], got_wts[k]);
        }

        // Exact tie-break case: equal combined scores across chunks must prefer lowest index.
        for (0..c.ne) |i| {
            scores[i] = 0.25 + @as(f32, @floatFromInt(i % 4)) * 0.1;
            bias[i] = 0.5 - scores[i];
        }
        refTopkScalar(scores[0..c.ne], bias[0..c.ne], c.tk, 1.0, ref_ids[0..c.tk], ref_wts[0..c.tk]);
        simTopkRegWave32(scores[0..c.ne], bias[0..c.ne], c.tk, 1.0, got_ids[0..c.tk], got_wts[0..c.tk]);
        try std.testing.expectEqualSlices(u32, ref_ids[0..c.tk], got_ids[0..c.tk]);
        for (0..c.tk) |k| {
            try std.testing.expectEqual(ref_wts[k], got_wts[k]);
        }
    }
}
