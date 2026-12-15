// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! First native Zig slice of the HI2 v6.2 quantizer.
//!
//! This is a direct port of the no-fine `u24_tri` top-128 tail-biting Viterbi
//! encoder in `hi2/csrc/viterbi_v6_hip.hip`.  It deliberately reuses the
//! hix2 loader's codec table and exact tile decoder so the bytes it writes are
//! checked by the same code that serves them.

const std = @import("std");
const v6 = @import("hi2_v6");

const MAX_BEAM = 128;
const MAX_CAND = 4 * MAX_BEAM;

const Candidate = struct {
    key: u64,
    meta: u32,
};

fn keyOf(state: u32, cost: f32) u64 {
    return (@as(u64, state) << 32) | @as(u32, @bitCast(cost));
}

fn stateOf(key: u64) u32 {
    return @intCast(key >> 32);
}

fn costOf(key: u64) f32 {
    return @bitCast(@as(u32, @intCast(key & 0xFFFF_FFFF)));
}

fn lessThan(_: void, a: Candidate, b: Candidate) bool {
    return a.key < b.key;
}

fn lessCost(_: void, a: Candidate, b: Candidate) bool {
    return costOf(a.key) < costOf(b.key);
}

fn packMeta(prev: u32, branch: u32) u32 {
    return (prev & 0x7F) | ((branch & 0xFFF) << 7);
}

fn stepCost(win: u32, k0: u32, y: *const [4]f32, q: ?*[4]i8) f32 {
    const a: u32 = (win & 0xFF_FFFF) *% (k0 & 0xFF_FFFF);
    const hi = (a >> 4) & 0x0F0F0F0F;
    const lo = a & 0x0F0F0F0F;
    const qs = ((hi | 0x8080_8080) -% lo) ^ 0x8080_8080;
    var err: f32 = 0;
    for (0..4) |v| {
        const sh: u5 = @intCast(8 * v);
        const c: i32 = @as(i8, @bitCast(@as(u8, @intCast((qs >> sh) & 0xFF))));
        const tot: i32 = std.math.clamp(c, -127, 127);
        if (q) |dst| dst[v] = @intCast(tot);
        const d: f32 = @as(f32, @floatFromInt(tot)) - y[v];
        err += d * d;
    }
    return err;
}

fn sortTop(cands: []Candidate) void {
    // First pass: state-major so equal states become adjacent.
    std.mem.sort(Candidate, cands, {}, lessThan);

    // The HIP kernel marks every candidate whose state already appeared.
    for (0..256) |tid| {
        const a = cands[tid];
        const b = cands[tid + 256];
        if (tid > 0 and stateOf(a.key) == stateOf(cands[tid - 1].key)) {
            cands[tid].key = (a.key & 0xFFFF_FFFF_0000_0000) | 0x7F80_0000;
        }
        if (stateOf(b.key) == stateOf(cands[tid + 255].key)) {
            cands[tid + 256].key =
                (b.key & 0xFFFF_FFFF_0000_0000) | 0x7F80_0000;
        }
    }

    // Second pass: cost-major, which is the beam the next step consumes.
    std.mem.sort(Candidate, cands, {}, lessCost);
}



/// 1D FWHT-128 with the column signs used by HI2 v6.2 (`rot_1d`).
pub fn rot1d(row: []f32, col_off: u32) !void {
    if (row.len % 128 != 0) return error.InvalidRotationLength;
    var tmp: [128]f64 = undefined;
    var base: usize = 0;
    while (base < row.len) : (base += 128) {
        for (0..128) |j| {
            tmp[j] = @as(f64, row[base + j]) *
                v6.pwSgnF64(col_off + @as(u32, @intCast(base + j)), v6.SEED_COL);
        }
        v6.fwhtTileInplaceF64(&tmp, 128);
        for (0..128) |j| row[base + j] = @floatCast(tmp[j]);
    }
}

pub const MatrixEncoded = struct {
    codes: []u32,
    tile_code_id: []u8,
    row_scale: []f32,
    blk_scale: ?[]f16 = null,
    blk_k: u32 = 0,

    pub fn deinit(self: *MatrixEncoded, allocator: std.mem.Allocator) void {
        allocator.free(self.codes);
        allocator.free(self.tile_code_id);
        allocator.free(self.row_scale);
        if (self.blk_scale) |b| allocator.free(b);
    }
};

/// Host-provided batch encoder for complete matrices of 16x16 target tiles.
/// `targets` is `[n_tiles, 256]` row-major f32; the callback fills `q`
/// (`[n_tiles, 256]` i8) and `words` (`[n_tiles, n_words]` u32).
/// cid 5 (`u24_tri_f1_k2p75_d4`, f_bits=1) is only encodable through the
/// host batch kernel; the scalar ziggurat encoder stays no-fine only.
fn batchCodecSupported(cid: u8, spec: v6.V6CodeSpec) bool {
    if (genericCodecSupported(spec)) return true;
    if (spec.fam != v6.FAM_U24_TRI) return false;
    if (spec.f_bits == 0) return true;
    return cid == 5 and spec.f_bits == 1;
}

fn scalarTriCodecSupported(spec: v6.V6CodeSpec) bool {
    return spec.fam == v6.FAM_U24_TRI and spec.f_bits == 0;
}

/// Generic scalar families: codebook sum (`p3sum`) and two-stream nibble
/// (`ih4s`) with 0/1/2 fine bits per weight.
fn genericCodecSupported(spec: v6.V6CodeSpec) bool {
    if (spec.fam != v6.FAM_U24_IH4S and spec.fam != v6.FAM_U24_P3SUM) return false;
    return spec.f_bits <= 2;
}

fn sigmaCFor(cid: u8) f64 {
    return switch (cid) {
        0 => 5.196, 1 => 5.196, 2 => 5.196, 3 => 6.557, 4 => 7.937,
        5 => 6.557, 6 => 6.0, 7 => 7.937, 8 => 5.196, 9 => 6.856,
        10 => 6.856, 11 => 11.445, 12 => 12.649, 13 => 7.681, 14 => 26.749,
        15 => 31.169, 16 => 33.399, 17 => 31.169, 18 => 34.864, 19 => 37.901,
        20 => 35.951, 21 => 39.205, 22 => 17.9, 23 => 73.32, 24 => 28.866,
        25 => 36.447, 26 => 34.605, 27 => 36.447, 28 => 28.788, 29 => 36.337,
        30 => 42.149, 31 => 36.309, 32 => 36.66,
        else => 5.196,
    };
}

fn scalarCodecSupported(spec: v6.V6CodeSpec) bool {
    return scalarTriCodecSupported(spec) or genericCodecSupported(spec);
}


pub const BatchEncoder = struct {
    ctx: ?*anyopaque = null,
    encode_fn: *const fn (
        ctx: ?*anyopaque,
        cid: u8,
        targets: []const f32,
        q: []i8,
        words: []u32,
    ) anyerror!void,

    pub fn encode(
        self: BatchEncoder,
        cid: u8,
        targets: []const f32,
        q: []i8,
        words: []u32,
    ) !void {
        if (targets.len == 0 or targets.len % 256 != 0) return error.InvalidBatchTargets;
        const n_tiles = targets.len / 256;
        const spec = try v6.codeSpec(cid);
        if (!batchCodecSupported(cid, spec)) return error.UnsupportedCodec;
        if (q.len != n_tiles * 256) return error.InvalidBatchQ;
        if (words.len != n_tiles * @as(usize, spec.n_words)) return error.InvalidBatchWords;
        try self.encode_fn(self.ctx, cid, targets, q, words);
    }
};

/// Quantize a full 2-D row-major matrix into the v6.2 slim wire fields.
/// `cid` must be a no-fine `u24_tri` codec (1 or 2).
pub fn encodeMatrix(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
) !MatrixEncoded {
    return encodeMatrixBlk(allocator, cid, rows, cols, data, 0);
}

/// Same as `encodeMatrix`, with optional per-`blk_k` column scales (v6.1).
/// `blk_k` must be 0 or a multiple of 128 dividing `cols`.
pub fn encodeMatrixBlk(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    blk_k: u32,
) !MatrixEncoded {
    return encodeMatrixBlkWith(allocator, cid, rows, cols, data, blk_k, null);
}

/// Same as `encodeMatrixBlk`, but when `batch` is provided all 16x16 target
/// tiles are collected and filled by one `BatchEncoder.encode` call.
pub fn encodeMatrixBlkWith(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    blk_k: u32,
    batch: ?BatchEncoder,
) !MatrixEncoded {
    const spec = try v6.codeSpec(cid);
    if (batch) |_| {
        if (!batchCodecSupported(cid, spec)) return error.UnsupportedCodec;
    } else {
        if (!scalarCodecSupported(spec)) return error.UnsupportedCodec;
    }
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
        return error.InvalidMatrixShape;
    if (data.len != rows * cols) return error.InvalidMatrixData;
    if (blk_k != 0 and (blk_k % 128 != 0 or cols % blk_k != 0))
        return error.InvalidBlockSize;
    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const n_words: usize = spec.n_words;
    const n_blk: usize = if (blk_k == 0) 0 else cols / blk_k;

    const codes = try allocator.alloc(u32, n_rt * n_kt * n_words);
    errdefer allocator.free(codes);
    const ids = try allocator.alloc(u8, n_rt);
    errdefer allocator.free(ids);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);
    const blk_scales = if (n_blk == 0) null else try allocator.alloc(f16, rows * n_blk);
    errdefer if (blk_scales) |b| allocator.free(b);
    @memset(ids, cid);

    const batch_targets: ?[]f32 = if (batch != null)
        try allocator.alloc(f32, n_rt * n_kt * 256)
    else
        null;
    defer if (batch_targets) |buf| allocator.free(buf);
    const batch_q: ?[]i8 = if (batch != null)
        try allocator.alloc(i8, n_rt * n_kt * 256)
    else
        null;
    defer if (batch_q) |buf| allocator.free(buf);

    const group = try allocator.alloc(f32, 16 * cols);
    defer allocator.free(group);
    var stack_target: [256]f32 = undefined;
    var q: [256]i8 = undefined;
    var rt: usize = 0;
    while (rt < n_rt) : (rt += 1) {
        for (0..16) |rr| {
            const src = data[(rt * 16 + rr) * cols ..][0..cols];
            const dst = group[rr * cols ..][0..cols];
            @memcpy(dst, src);
            try rot1d(dst, 0);
            var ss: f64 = 0;
            for (dst) |x| ss += @as(f64, x) * @as(f64, x);
            const rms = @sqrt(ss / @as(f64, @floatFromInt(cols)));
            const sc: f32 = if (rms == 0) 1.0 else @floatCast(rms / sigmaCFor(cid));
            scales[rt * 16 + rr] = sc;
            if (blk_scales) |bs| {
                for (0..n_blk) |b| {
                    const lo = b * blk_k;
                    const hi = lo + blk_k;
                    var sb: f64 = 0;
                    for (dst[lo..hi]) |x| sb += @as(f64, x) * @as(f64, x);
                    const brms = @sqrt(sb / @as(f64, @floatFromInt(blk_k)));
                    const rel: f32 = if (rms == 0 or brms == 0) 1.0 else @floatCast(brms / rms);
                    bs[(rt * 16 + rr) * n_blk + b] = @floatCast(rel);
                }
            }
        }
        for (0..n_kt) |kt| {
            const tile_idx = rt * n_kt + kt;
            const target: *[256]f32 = if (batch_targets) |buf|
                @ptrCast(buf.ptr + tile_idx * 256)
            else
                &stack_target;
            const b = if (blk_k == 0) 0 else (kt * 16) / blk_k;
            for (0..16) |rr| {
                const r = rt * 16 + rr;
                const blk_rel: f32 = if (blk_scales) |bs| @floatCast(bs[r * n_blk + b]) else 1.0;
                const sc = scales[r] * blk_rel;
                for (0..16) |cc| {
                    target[rr * 16 + cc] = group[rr * cols + kt * 16 + cc] / sc;
                }
            }
            if (batch == null) {
                const out = codes[tile_idx * n_words ..][0..n_words];
                try encodeTile(allocator, cid, target, &q, out);
            }
        }
    }
    if (batch) |encoder| {
        try encoder.encode(cid, batch_targets.?, batch_q.?, codes);
    }
    return .{ .codes = codes, .tile_code_id = ids, .row_scale = scales, .blk_scale = blk_scales, .blk_k = blk_k };
}

/// GPTQ block encoder: after each 16-column tile is quantized, propagate its
/// error into all remaining tiles using a caller-provided inverse Hessian in
/// the already-rotated input basis. `hinv` is dense `[cols, cols]`.
pub fn encodeMatrixGptq(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    hinv: []const f32,
) !MatrixEncoded {
    return encodeMatrixGptqWith(allocator, cid, rows, cols, data, hinv, null);
}

/// Same as `encodeMatrixGptq`, with an optional `BatchEncoder`. Independent
/// row tiles are batched together for each 16-column GPTQ step.
pub fn encodeMatrixGptqWith(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    hinv: []const f32,
    batch: ?BatchEncoder,
) !MatrixEncoded {
    const spec = try v6.codeSpec(cid);
    if (batch) |_| {
        if (!batchCodecSupported(cid, spec)) return error.UnsupportedCodec;
    } else {
        if (!scalarCodecSupported(spec)) return error.UnsupportedCodec;
    }
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
        return error.InvalidMatrixShape;
    if (data.len != rows * cols) return error.InvalidMatrixData;
    if (hinv.len != cols * cols) return error.InvalidHessianShape;
    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const n_words: usize = spec.n_words;

    const codes = try allocator.alloc(u32, n_rt * n_kt * n_words);
    errdefer allocator.free(codes);
    const ids = try allocator.alloc(u8, n_rt);
    errdefer allocator.free(ids);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);
    @memset(ids, cid);
    const wrot = try allocator.alloc(f32, rows * cols);
    defer allocator.free(wrot);
    for (0..rows) |r| {
        const dst = wrot[r * cols ..][0..cols];
        @memcpy(dst, data[r * cols ..][0..cols]);
        try rot1d(dst, 0);
        var ss: f64 = 0;
        for (dst) |x| ss += @as(f64, x) * @as(f64, x);
        const rms = @sqrt(ss / @as(f64, @floatFromInt(cols)));
        scales[r] = if (rms == 0) 1.0 else @floatCast(rms / sigmaCFor(cid));
    }

    if (batch) |encoder| {
        for (0..rows) |r| {
            const row = wrot[r * cols ..][0..cols];
            for (row) |*x| x.* /= scales[r];
        }
        const targets = try allocator.alloc(f32, n_rt * 256);
        defer allocator.free(targets);
        const q_tiles = try allocator.alloc(i8, n_rt * 256);
        defer allocator.free(q_tiles);
        const words = try allocator.alloc(u32, n_rt * n_words);
        defer allocator.free(words);
        const next_col_step: usize = 16;
        var kt: usize = 0;
        while (kt < n_kt) : (kt += 1) {
            for (0..n_rt) |rt| {
                const target = targets[rt * 256 ..][0..256];
                for (0..16) |rr| {
                    const row = wrot[(rt * 16 + rr) * cols ..][0..cols];
                    @memcpy(target[rr * 16 ..][0..16], row[kt * next_col_step ..][0..16]);
                }
            }
            try encoder.encode(cid, targets, q_tiles, words);
            const next_col = (kt + 1) * next_col_step;
            for (0..n_rt) |rt| {
                @memcpy(
                    codes[(rt * n_kt + kt) * n_words ..][0..n_words],
                    words[rt * n_words ..][0..n_words],
                );
                if (next_col >= cols) continue;
                const q_tile = q_tiles[rt * 256 ..][0..256];
                for (0..16) |c| {
                    const gc = kt * next_col_step + c;
                    const hdiag = hinv[gc * cols + gc];
                    if (hdiag <= 0) continue;
                    for (next_col..cols) |j| {
                        const coef = hinv[gc * cols + j] / hdiag;
                        if (coef == 0) continue;
                        for (0..16) |rr| {
                            const row_base = (rt * 16 + rr) * cols;
                            const e = wrot[row_base + gc] - @as(f32, @floatFromInt(q_tile[rr * 16 + c]));
                            wrot[row_base + j] -= e * coef;
                        }
                    }
                }
            }
        }
    } else {
        const group = try allocator.alloc(f32, 16 * cols);
        defer allocator.free(group);
        var target: [256]f32 = undefined;
        var q: [256]i8 = undefined;
        var rt: usize = 0;
        while (rt < n_rt) : (rt += 1) {
            for (0..16) |rr| {
                const r = rt * 16 + rr;
                for (0..cols) |j| group[rr * cols + j] = wrot[r * cols + j] / scales[r];
            }
            for (0..n_kt) |kt| {
                for (0..16) |rr| {
                    for (0..16) |cc| target[rr * 16 + cc] = group[rr * cols + kt * 16 + cc];
                }
                const out = codes[(rt * n_kt + kt) * n_words ..][0..n_words];
                try encodeTile(allocator, cid, &target, &q, out);

                const next_col = (kt + 1) * 16;
                if (next_col >= cols) continue;
                for (0..16) |c| {
                    const gc = kt * 16 + c;
                    const hdiag = hinv[gc * cols + gc];
                    if (hdiag <= 0) continue;
                    for (next_col..cols) |j| {
                        const coef = hinv[gc * cols + j] / hdiag;
                        if (coef == 0) continue;
                        for (0..16) |rr| {
                            const e = target[rr * 16 + c] - @as(f32, @floatFromInt(q[rr * 16 + c]));
                            group[rr * cols + j] -= e * coef;
                        }
                    }
                }
            }
        }
    }
    return .{ .codes = codes, .tile_code_id = ids, .row_scale = scales };
}

/// Closed-form QAD scale polish: decode the chosen codes and refit each row
/// scale by least squares against the rotated original. Codebook and block
/// scales are unchanged. This is the cheap scale-only QAD stage.
pub fn qadRefineRowScales(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    enc: *MatrixEncoded,
) !void {
    const spec = try v6.codeSpec(cid);
    const supported = scalarCodecSupported(spec) or
        (spec.fam == v6.FAM_U24_TRI and cid == 5 and spec.f_bits == 1);
    if (!supported) return error.UnsupportedCodec;
    if (rows != enc.row_scale.len or cols % 16 != 0 or rows % 16 != 0) return error.InvalidMatrixShape;
    const n_kt = cols / 16;
    const row_buf = try allocator.alloc(f32, cols);
    defer allocator.free(row_buf);
    var q_tile: [256]i8 = undefined;
    for (0..rows) |r| {
        @memcpy(row_buf, data[r * cols ..][0..cols]);
        try rot1d(row_buf, 0);
        const rt = r / 16;
        const rr = r % 16;
        var num: f64 = 0;
        var den: f64 = 0;
        for (0..n_kt) |kt| {
            const words = enc.codes[(rt * n_kt + kt) * spec.n_words ..][0..spec.n_words];
            try v6.decodeTileV6(cid, words, null, null, true, &q_tile);
            for (0..16) |cc| {
                const qv: f64 = @floatFromInt(q_tile[rr * 16 + cc]);
                num += @as(f64, row_buf[kt * 16 + cc]) * qv;
                den += qv * qv;
            }
        }
        if (den > 0) enc.row_scale[r] = @floatCast(num / den);
    }
}

/// Encode one 256-weight tile with the scalar CPU encoder.
pub fn encodeTile(
    allocator: std.mem.Allocator,
    cid: u8,
    target: *const [256]f32,
    q_out: *[256]i8,
    words_out: []u32,
) !void {
    const spec = try v6.codeSpec(cid);
    if (!scalarCodecSupported(spec)) return error.UnsupportedCodec;
    return encodeTriTile(allocator, cid, target, q_out, words_out);
}

/// Encode one 256-weight tile. Existing no-fine `u24_tri` codecs keep the
/// original top-128 encoder path; fine-bit `ih4s`/`p3sum` codecs delegate to
/// the generic scalar encoder.
pub fn encodeTriTile(
    allocator: std.mem.Allocator,
    cid: u8,
    target: *const [256]f32,
    q_out: *[256]i8,
    words_out: []u32,
) !void {
    const spec = try v6.codeSpec(cid);
    if (genericCodecSupported(spec)) {
        return encodeGenericTile(allocator, cid, spec, target, q_out, words_out);
    }
    if (!scalarTriCodecSupported(spec)) {
        return error.UnsupportedCodec;
    }
    if (words_out.len != spec.n_words) return error.InvalidHi2V6TileWords;

    const ks: u32 = spec.ks_c;
    const m_bits: u32 = 24 - ks;
    const state_mask: u32 = (@as(u32, 1) << @intCast(m_bits)) - 1;
    const n_close: u32 = (m_bits + ks - 1) / ks;
    const bc: u32 = 64 * ks;
    const n_branches: u32 = @as(u32, 1) << @intCast(ks);
    const wc: usize = (@as(usize, 64) * ks + 31) / 32;

    var cur: [MAX_BEAM]u64 = undefined;
    var cands: [MAX_CAND]Candidate = undefined;
    var prev_hist: [64][MAX_BEAM]u8 = undefined;
    var br_hist: [64][MAX_BEAM]u16 = undefined;
    var s0: u32 = 0;

    for (0..2) |pass| {
        for (0..MAX_BEAM) |i| {
            cur[i] = keyOf(0, if (i == 0) 0 else std.math.inf(f32));
        }
        const start_state: u32 = if (pass == 0) 0 else s0;

        for (0..64) |t| {
            var req_mask: u32 = 0;
            var req_val: u32 = 0;
            if (pass == 1 and t >= 64 - n_close) {
                for (0..ks) |j| {
                    const pos: u32 = @intCast(t * ks + j);
                    if (pos >= bc - m_bits) {
                        const s0_bit: u5 = @intCast(bc - 1 - pos);
                        const b_bit: u32 = @as(u32, 1) << @intCast(ks - 1 - j);
                        req_mask |= b_bit;
                        req_val |= ((start_state >> s0_bit) & 1) * b_bit;
                    }
                }
            }

            const k0 = v6.U24_K0[t & 3];
            const y: [4]f32 = .{
                target[t * 4 + 0],
                target[t * 4 + 1],
                target[t * 4 + 2],
                target[t * 4 + 3],
            };

            for (0..MAX_CAND) |i| {
                cands[i] = .{ .key = keyOf(0xFFFF_FFFF, std.math.inf(f32)), .meta = 0 };
            }

            if (t == 0) {
                if (ks <= 8) {
                    const b: u32 = @intCast(0);
                    _ = b;
                    for (0..@min(n_branches, 256)) |bi| {
                        const branch: u32 = @intCast(bi);
                        if ((branch & req_mask) != req_val) continue;
                        const win: u32 = ((start_state << @intCast(ks)) | branch) & 0xFF_FFFF;
                        const cost = stepCost(win, k0, &y, null);
                        const meta = packMeta(0, branch);
                        const idx = branch;
                        if (cost < costOf(cands[idx].key)) {
                            cands[idx] = .{ .key = keyOf(win & state_mask, cost), .meta = meta };
                        }
                    }
                } else {
                    // HIP: four branch values per thread, keeping its best two.
                    const reps = n_branches / 256;
                    for (0..256) |tid| {
                        var c0: f32 = std.math.inf(f32);
                        var c1: f32 = std.math.inf(f32);
                        var st0: u32 = 0xFFFF_FFFF;
                        var st1: u32 = 0xFFFF_FFFF;
                        var m0: u32 = 0;
                        var m1: u32 = 0;
                        for (0..reps) |k| {
                            const branch: u32 = (@as(u32, @intCast(k)) << 8) | @as(u32, @intCast(tid));
                            if ((branch & req_mask) != req_val) continue;
                            const win: u32 = ((start_state << @intCast(ks)) | branch) & 0xFF_FFFF;
                            const tot = stepCost(win, k0, &y, null);
                            const nst = win & state_mask;
                            const meta = packMeta(0, branch);
                            if (tot < c0) {
                                c1 = c0;
                                st1 = st0;
                                m1 = m0;
                                c0 = tot;
                                st0 = nst;
                                m0 = meta;
                            } else if (tot < c1) {
                                c1 = tot;
                                st1 = nst;
                                m1 = meta;
                            }
                        }
                        cands[tid] = .{ .key = keyOf(st0, c0), .meta = m0 };
                        cands[tid + 256] = .{ .key = keyOf(st1, c1), .meta = m1 };
                    }
                }
            } else {
                const half_b = n_branches / 2;
                for (0..256) |tid| {
                    const pi: usize = tid >> 1;
                    const prev_idx: u32 = @intCast(pi);
                    const half: u32 = @intCast(tid & 1);
                    const pc = costOf(cur[pi]);
                    var c0: f32 = std.math.inf(f32);
                    var c1: f32 = std.math.inf(f32);
                    var st0: u32 = 0xFFFF_FFFF;
                    var st1: u32 = 0xFFFF_FFFF;
                    var m0: u32 = 0;
                    var m1: u32 = 0;
                    if (pc < 1e29) {
                        const ps = stateOf(cur[pi]);
                        const b_start: u32 = half * half_b;
                        for (b_start..b_start + half_b) |branch_raw| {
                            const branch: u32 = @intCast(branch_raw);
                            if ((branch & req_mask) != req_val) continue;
                            const win: u32 = ((ps << @intCast(ks)) | branch) & 0xFF_FFFF;
                            const tot = pc + stepCost(win, k0, &y, null);
                            const nst = win & state_mask;
                            const meta = packMeta(prev_idx, branch);
                            if (tot < c0) {
                                c1 = c0;
                                st1 = st0;
                                m1 = m0;
                                c0 = tot;
                                st0 = nst;
                                m0 = meta;
                            } else if (tot < c1) {
                                c1 = tot;
                                st1 = nst;
                                m1 = meta;
                            }
                        }
                    }
                    cands[tid] = .{ .key = keyOf(st0, c0), .meta = m0 };
                    cands[tid + 256] = .{ .key = keyOf(st1, c1), .meta = m1 };
                }
            }

            sortTop(&cands);
            for (0..MAX_BEAM) |i| {
                cur[i] = cands[i].key;
                if (pass == 1) {
                    const meta = cands[i].meta;
                    prev_hist[t][i] = @intCast(meta & 0x7F);
                    br_hist[t][i] = @intCast((meta >> 7) & 0xFFF);
                }
            }
        }

        if (pass == 0) {
            s0 = stateOf(cur[0]) & state_mask;
        } else {
            var cur_idx: usize = 0;
            var branch_by_t: [64]u16 = undefined;
            var ti: usize = 64;
            while (ti > 0) {
                ti -= 1;
                branch_by_t[ti] = br_hist[ti][cur_idx];
                cur_idx = prev_hist[ti][cur_idx];
            }

            for (0..64) |tid| {
                var win: u32 = 0;
                for (0..4) |kk| {
                    const st = (tid + 64 - (3 - kk)) & 63;
                    win = (win << @intCast(ks)) | branch_by_t[st];
                }
                win &= 0xFF_FFFF;
                var qv: [4]i8 = undefined;
                const yf = yFor(target, tid);
                _ = stepCost(win, k0For(tid & 3), &yf, &qv);
                for (0..4) |v| q_out[tid * 4 + v] = qv[v];
            }

            for (0..wc) |wi| {
                const bit_start = wi * 32;
                const bit_end = @min(bit_start + 32, bc);
                var cw: u32 = 0;
                var ts = bit_start / ks;
                while (ts * ks < bit_end) : (ts += 1) {
                    const br: u32 = branch_by_t[ts];
                    const s_lo = ts * ks;
                    const s_hi = s_lo + ks;
                    const ov_lo = @max(s_lo, bit_start);
                    const ov_hi = @min(s_hi, bit_end);
                    for (ov_lo..ov_hi) |p| {
                        const b = (br >> @intCast(s_hi - 1 - p)) & 1;
                        cw |= b << @intCast(bit_start + 31 - p);
                    }
                }
                words_out[wi] = cw;
            }
        }
    }
}

const StepEval = struct {
    cost: f32,
    fw: u32,
};

fn roundEvenF32(x: f32) f32 {
    const lo = @floor(x);
    const frac = x - lo;
    if (frac == 0.5) {
        if (@floor(lo * 0.5) == lo * 0.5) return lo;
        return lo + 1.0;
    }
    return @round(x);
}

fn fineBaseLanes(
    spec: v6.V6CodeSpec,
    ca: *const [8]i8,
    cb: *const [8]i8,
    win: u32,
    k0: u32,
    k1: u32,
    lanes: *[4]i32,
) void {
    const a: u32 = (win & 0xFF_FFFF) *% (k0 & 0xFF_FFFF);
    switch (spec.fam) {
        v6.FAM_U24_TRI => {
            const hi = (a >> 4) & 0x0F0F0F0F;
            const lo = a & 0x0F0F0F0F;
            for (0..4) |v| {
                const sh: u5 = @intCast(8 * v);
                lanes[v] = @as(i32, @intCast((hi >> sh) & 0xFF)) -
                    @as(i32, @intCast((lo >> sh) & 0xFF));
            }
        },
        v6.FAM_U24_IH4S => {
            const b: u32 = (win & 0xFF_FFFF) *% (k1 & 0xFF_FFFF);
            const pos = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F);
            const neg = (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F);
            for (0..4) |v| {
                const sh: u5 = @intCast(8 * v);
                lanes[v] = @as(i32, @intCast((pos >> sh) & 0xFF)) -
                    @as(i32, @intCast((neg >> sh) & 0xFF));
            }
        },
        v6.FAM_U24_P3SUM => {
            for (0..4) |v| {
                const sh: u5 = @intCast(8 * v);
                const bk: usize = @intCast((a >> sh) & 0xFF);
                lanes[v] = @as(i32, ca[(bk >> 5) & 7]) + @as(i32, cb[(bk >> 1) & 7]);
            }
        },
        else => unreachable,
    }
}

fn evalGenericStep(
    spec: v6.V6CodeSpec,
    ca: *const [8]i8,
    cb: *const [8]i8,
    win: u32,
    k0: u32,
    k1: u32,
    y: *const [4]f32,
    out_q: ?*[4]i8,
) StepEval {
    var base: [4]i32 = undefined;
    fineBaseLanes(spec, ca, cb, win, k0, k1, &base);
    const fb = spec.f_bits;
    const delta_i: i32 = @intCast(spec.delta);
    const delta_f: f32 = @floatFromInt(spec.delta);
    var err: f32 = 0;
    var fw: u32 = 0;
    for (0..4) |v| {
        const sh: u5 = @intCast(8 * v);
        const c = base[v];
        const yv = y[v];
        var tot: i32 = undefined;
        if (fb == 0) {
            tot = c;
        } else if (fb == 1) {
            const f: i32 = if (yv > @as(f32, @floatFromInt(c))) 1 else 0;
            tot = std.math.clamp(c + delta_i * (2 * f - 1), -127, 127);
            fw |= @as(u32, @intCast(f)) << sh;
        } else if (fb == 2) {
            const arg: f32 = (yv - @as(f32, @floatFromInt(c))) / (2.0 * delta_f) + 1.5;
            const r = roundEvenF32(arg);
            const f: i32 = @intFromFloat(std.math.clamp(r, 0.0, 3.0));
            tot = std.math.clamp(c + delta_i * (2 * f - 3), -127, 127);
            fw |= @as(u32, @intCast(f)) << sh;
        } else {
            unreachable;
        }
        if (out_q) |dst| dst[v] = @intCast(tot);
        const d: f32 = @as(f32, @floatFromInt(tot)) - yv;
        err += d * d;
    }
    return .{ .cost = err, .fw = fw };
}

fn encodeGenericTile(
    allocator: std.mem.Allocator,
    cid: u8,
    spec: v6.V6CodeSpec,
    target: *const [256]f32,
    q_out: *[256]i8,
    words_out: []u32,
) !void {
    _ = allocator;
    _ = cid;
    if (!genericCodecSupported(spec)) return error.UnsupportedCodec;
    if (words_out.len != spec.n_words) return error.InvalidHi2V6TileWords;

    const ca = v6.scaleCb3Table(v6.DEFAULT_CB3_A, spec.cb_pct);
    const cb = v6.scaleCb3Table(v6.DEFAULT_CB3_B, spec.cb_pct);

    const ks: u32 = spec.ks_c;
    const m_bits: u32 = 24 - ks;
    const state_mask: u32 = (@as(u32, 1) << @intCast(m_bits)) - 1;
    const n_close: u32 = (m_bits + ks - 1) / ks;
    const bc: u32 = 64 * ks;
    const n_branches: u32 = @as(u32, 1) << @intCast(ks);
    const wc: usize = (@as(usize, 64) * ks + 31) / 32;
    const n_fine: usize = 8 * @as(usize, spec.f_bits);
    if (wc + n_fine != words_out.len) return error.InvalidHi2V6TileWords;

    var cur: [MAX_BEAM]u64 = undefined;
    var cands: [MAX_CAND]Candidate = undefined;
    var prev_hist: [64][MAX_BEAM]u8 = undefined;
    var br_hist: [64][MAX_BEAM]u16 = undefined;
    var s0: u32 = 0;

    for (0..2) |pass| {
        for (0..MAX_BEAM) |i| {
            cur[i] = keyOf(0, if (i == 0) 0 else std.math.inf(f32));
        }
        const start_state: u32 = if (pass == 0) 0 else s0;

        for (0..64) |t| {
            var req_mask: u32 = 0;
            var req_val: u32 = 0;
            if (pass == 1 and t >= 64 - n_close) {
                for (0..ks) |j| {
                    const pos: u32 = @intCast(t * ks + j);
                    if (pos >= bc - m_bits) {
                        const s0_bit: u5 = @intCast(bc - 1 - pos);
                        const b_bit: u32 = @as(u32, 1) << @intCast(ks - 1 - j);
                        req_mask |= b_bit;
                        req_val |= ((start_state >> s0_bit) & 1) * b_bit;
                    }
                }
            }

            const k0 = v6.U24_K0[t & 3];
            const k1 = v6.U24_K1[t & 3];
            const y: [4]f32 = .{
                target[t * 4 + 0],
                target[t * 4 + 1],
                target[t * 4 + 2],
                target[t * 4 + 3],
            };

            for (0..MAX_CAND) |i| {
                cands[i] = .{ .key = keyOf(0xFFFF_FFFF, std.math.inf(f32)), .meta = 0 };
            }

            if (t == 0) {
                if (ks <= 8) {
                    for (0..@min(n_branches, 256)) |bi| {
                        const branch: u32 = @intCast(bi);
                        if ((branch & req_mask) != req_val) continue;
                        const win: u32 = ((start_state << @intCast(ks)) | branch) & 0xFF_FFFF;
                        const res = evalGenericStep(spec, &ca, &cb, win, k0, k1, &y, null);
                        const meta = packMeta(0, branch);
                        const idx = branch;
                        if (res.cost < costOf(cands[idx].key)) {
                            cands[idx] = .{ .key = keyOf(win & state_mask, res.cost), .meta = meta };
                        }
                    }
                } else {
                    const reps = n_branches / 256;
                    for (0..256) |tid| {
                        var c0: f32 = std.math.inf(f32);
                        var c1: f32 = std.math.inf(f32);
                        var st0: u32 = 0xFFFF_FFFF;
                        var st1: u32 = 0xFFFF_FFFF;
                        var m0: u32 = 0;
                        var m1: u32 = 0;
                        for (0..reps) |k| {
                            const branch: u32 = (@as(u32, @intCast(k)) << 8) | @as(u32, @intCast(tid));
                            if ((branch & req_mask) != req_val) continue;
                            const win: u32 = ((start_state << @intCast(ks)) | branch) & 0xFF_FFFF;
                            const tot = evalGenericStep(spec, &ca, &cb, win, k0, k1, &y, null).cost;
                            const nst = win & state_mask;
                            const meta = packMeta(0, branch);
                            if (tot < c0) {
                                c1 = c0;
                                st1 = st0;
                                m1 = m0;
                                c0 = tot;
                                st0 = nst;
                                m0 = meta;
                            } else if (tot < c1) {
                                c1 = tot;
                                st1 = nst;
                                m1 = meta;
                            }
                        }
                        cands[tid] = .{ .key = keyOf(st0, c0), .meta = m0 };
                        cands[tid + 256] = .{ .key = keyOf(st1, c1), .meta = m1 };
                    }
                }
            } else {
                const half_b = n_branches / 2;
                for (0..256) |tid| {
                    const pi: usize = tid >> 1;
                    const prev_idx: u32 = @intCast(pi);
                    const half: u32 = @intCast(tid & 1);
                    const pc = costOf(cur[pi]);
                    var c0: f32 = std.math.inf(f32);
                    var c1: f32 = std.math.inf(f32);
                    var st0: u32 = 0xFFFF_FFFF;
                    var st1: u32 = 0xFFFF_FFFF;
                    var m0: u32 = 0;
                    var m1: u32 = 0;
                    if (pc < 1e29) {
                        const ps = stateOf(cur[pi]);
                        const b_start: u32 = half * half_b;
                        for (b_start..b_start + half_b) |branch_raw| {
                            const branch: u32 = @intCast(branch_raw);
                            if ((branch & req_mask) != req_val) continue;
                            const win: u32 = ((ps << @intCast(ks)) | branch) & 0xFF_FFFF;
                            const tot = pc + evalGenericStep(spec, &ca, &cb, win, k0, k1, &y, null).cost;
                            const nst = win & state_mask;
                            const meta = packMeta(prev_idx, branch);
                            if (tot < c0) {
                                c1 = c0;
                                st1 = st0;
                                m1 = m0;
                                c0 = tot;
                                st0 = nst;
                                m0 = meta;
                            } else if (tot < c1) {
                                c1 = tot;
                                st1 = nst;
                                m1 = meta;
                            }
                        }
                    }
                    cands[tid] = .{ .key = keyOf(st0, c0), .meta = m0 };
                    cands[tid + 256] = .{ .key = keyOf(st1, c1), .meta = m1 };
                }
            }

            sortTop(&cands);
            for (0..MAX_BEAM) |i| {
                cur[i] = cands[i].key;
                if (pass == 1) {
                    const meta = cands[i].meta;
                    prev_hist[t][i] = @intCast(meta & 0x7F);
                    br_hist[t][i] = @intCast((meta >> 7) & 0xFFF);
                }
            }
        }

        if (pass == 0) {
            s0 = stateOf(cur[0]) & state_mask;
        } else {
            var cur_idx: usize = 0;
            var branch_by_t: [64]u16 = undefined;
            var ti: usize = 64;
            while (ti > 0) {
                ti -= 1;
                branch_by_t[ti] = br_hist[ti][cur_idx];
                cur_idx = prev_hist[ti][cur_idx];
            }

            var fw_by_t: [64]u32 = undefined;
            for (0..64) |tid| {
                var win: u32 = 0;
                for (0..4) |kk| {
                    const st = (tid + 64 - (3 - kk)) & 63;
                    win = (win << @intCast(ks)) | branch_by_t[st];
                }
                win &= 0xFF_FFFF;
                var qv: [4]i8 = undefined;
                const yf = yFor(target, tid);
                const res = evalGenericStep(
                    spec,
                    &ca,
                    &cb,
                    win,
                    k0For(tid & 3),
                    v6.U24_K1[tid & 3],
                    &yf,
                    &qv,
                );
                fw_by_t[tid] = res.fw;
                for (0..4) |v| q_out[tid * 4 + v] = qv[v];
            }

            for (0..wc) |wi| {
                const bit_start = wi * 32;
                const bit_end = @min(bit_start + 32, bc);
                var cw: u32 = 0;
                var ts = bit_start / ks;
                while (ts * ks < bit_end) : (ts += 1) {
                    const br: u32 = branch_by_t[ts];
                    const s_lo = ts * ks;
                    const s_hi = s_lo + ks;
                    const ov_lo = @max(s_lo, bit_start);
                    const ov_hi = @min(s_hi, bit_end);
                    for (ov_lo..ov_hi) |p| {
                        const b = (br >> @intCast(s_hi - 1 - p)) & 1;
                        cw |= b << @intCast(bit_start + 31 - p);
                    }
                }
                words_out[wi] = cw;
            }

            const fb = spec.f_bits;
            if (fb > 0) {
                const steps_per_word: usize = 8 / @as(usize, fb);
                const lane_mask: u32 = if (fb == 1) 0x0101_0101 else 0x0303_0303;
                for (0..n_fine) |wi| {
                    var wval: u32 = 0;
                    for (0..steps_per_word) |s| {
                        const t = wi * steps_per_word + s;
                        const shift: u5 = @intCast(@as(usize, fb) * s);
                        wval |= (fw_by_t[t] & lane_mask) << shift;
                    }
                    words_out[wc + wi] = wval;
                }
            }
        }
    }
}

fn k0For(p: usize) u32 {
    return v6.U24_K0[p];
}

fn yFor(target: *const [256]f32, tid: usize) [4]f32 {
    return .{
        target[tid * 4 + 0],
        target[tid * 4 + 1],
        target[tid * 4 + 2],
        target[tid * 4 + 3],
    };
}

test "rot1d preserves energy" {
    var row: [256]f32 = undefined;
    for (0..256) |i| row[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13) % 19)) - 9)) / 3.0;
    var e0: f64 = 0;
    for (row) |x| e0 += @as(f64, x) * @as(f64, x);
    try rot1d(&row, 0);
    var e1: f64 = 0;
    for (row) |x| e1 += @as(f64, x) * @as(f64, x);
    try std.testing.expectApproxEqAbs(e0, e1, 1e-3);
}

test "u24 tri encoder bytes decode to its own q" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const rand = prng.random();

    for ([_]u8{ 1, 2 }) |cid| {
        const spec = try v6.codeSpec(cid);
        var target: [256]f32 = undefined;
        for (&target) |*x| x.* = rand.floatNorm(f32) * 0.8;

        var q: [256]i8 = undefined;
        var words: [32]u32 = undefined;
        try encodeTile(
            allocator,
            cid,
            &target,
            &q,
            words[0..spec.n_words],
        );

        var decoded: [256]i8 = undefined;
        try v6.decodeTileV6(cid, words[0..spec.n_words], null, null, true, &decoded);
        try std.testing.expectEqualSlices(i8, &q, &decoded);

        var err: f64 = 0;
        for (target, q) |x, y| {
            const d = @as(f64, x) - @as(f64, @floatFromInt(y));
            err += d * d;
        }
        try std.testing.expect(std.math.isFinite(err));
        try std.testing.expect(err < 256.0 * 16.0);
    }
}

test "u24 tri encoder is deterministic" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(19);
    const rand = prng.random();
    var target: [256]f32 = undefined;
    for (&target) |*x| x.* = rand.floatNorm(f32);

    const spec = try v6.codeSpec(2);
    var q1: [256]i8 = undefined;
    var q2: [256]i8 = undefined;
    var w1: [32]u32 = undefined;
    var w2: [32]u32 = undefined;
    try encodeTriTile(allocator, 2, &target, &q1, w1[0..spec.n_words]);
    try encodeTriTile(allocator, 2, &target, &q2, w2[0..spec.n_words]);
    try std.testing.expectEqualSlices(i8, &q1, &q2);
    try std.testing.expectEqualSlices(u32, w1[0..spec.n_words], w2[0..spec.n_words]);
}

test "gptq with identity inverse Hessian matches RTN codes" {
    const allocator = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 128;
    var data: [16 * 128]f32 = undefined;
    for (0..data.len) |i| {
        data[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17) % 37)) - 18)) / 7.0;
    }
    var hinv: [128 * 128]f32 = undefined;
    @memset(&hinv, 0);
    for (0..cols) |i| hinv[i * cols + i] = 1.0;

    var a = try encodeMatrix(allocator, 2, rows, cols, &data);
    defer a.deinit(allocator);
    var b = try encodeMatrixGptq(allocator, 2, rows, cols, &data, &hinv);
    defer b.deinit(allocator);
    try std.testing.expectEqualSlices(u32, a.codes, b.codes);
    try std.testing.expectEqualSlices(u8, a.tile_code_id, b.tile_code_id);
}

test "generic fine codecs decode to encoder q with finite MSE" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(23);
    const rand = prng.random();

    for ([_]u8{ 11, 12, 15 }) |cid| {
        const spec = try v6.codeSpec(cid);
        var target: [256]f32 = undefined;
        for (&target) |*x| x.* = rand.floatNorm(f32) * 5.196;

        var q: [256]i8 = undefined;
        var words: [32]u32 = undefined;
        try encodeTile(allocator, cid, &target, &q, words[0..spec.n_words]);

        var decoded: [256]i8 = undefined;
        try v6.decodeTileV6(cid, words[0..spec.n_words], null, null, true, &decoded);
        try std.testing.expectEqualSlices(i8, &q, &decoded);

        var err: f64 = 0;
        for (target, q) |x, y| {
            const d = @as(f64, x) - @as(f64, @floatFromInt(y));
            err += d * d;
        }
        const mse = err / 256.0;
        try std.testing.expect(std.math.isFinite(mse));
        try std.testing.expect(mse < 16.0);
    }
}

test "encodeMatrixBlk accepts generic codecs without batch" {
    const allocator = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 128;
    var data: [rows * cols]f32 = undefined;
    for (&data, 0..) |*x, i| {
        x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13) % 29)) - 14)) / 5.0;
    }
    for ([_]u8{ 11, 12, 15 }) |cid| {
        const spec = try v6.codeSpec(cid);
        var enc = try encodeMatrixBlk(allocator, cid, rows, cols, &data, 0);
        defer enc.deinit(allocator);
        const n_kt = cols / 16;
        try std.testing.expectEqual(@as(usize, 1), enc.tile_code_id.len);
        try std.testing.expectEqual(cid, enc.tile_code_id[0]);
        try std.testing.expectEqual(n_kt * @as(usize, spec.n_words), enc.codes.len);
        try std.testing.expectEqual(rows, enc.row_scale.len);
    }
}
