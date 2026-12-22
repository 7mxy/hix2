const std = @import("std");
const util = @import("util");
const cpu_pool = @import("../../cpu/pool.zig");
const tokenizer_mod = @import("../../loader/tokenizer.zig");
const model_config = @import("../../loader/model_config.zig");
const cfg_mod = @import("config.zig");
const loader_mod = @import("loader.zig");
const spotlight_types = @import("../spotlight_types.zig");

extern "c" fn erff(x: f32) callconv(.c) f32;

const INV_SQRT2: f32 = 0.70710678118654752440;
const SIMD_W: usize = 8;
const VecF32 = @Vector(SIMD_W, f32);

pub const ExecutorKind = enum {
    cpu_simd,
    metal_kir,
};

pub const ComputeExecutor = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        forwardWindow: *const fn (
            ptr: *anyopaque,
            tokens: []const u32,
            out_probs: []f32,
        ) anyerror!void,
    };

    pub fn forwardWindow(self: ComputeExecutor, tokens: []const u32, out_probs: []f32) !void {
        return self.vtable.forwardWindow(self.ptr, tokens, out_probs);
    }

    pub fn from(comptime T: type, ptr: *T) ComputeExecutor {
        const Shim = struct {
            fn sForwardWindow(p: *anyopaque, tokens: []const u32, out_probs: []f32) anyerror!void {
                return @as(*T, @ptrCast(@alignCast(p))).forwardWindow(tokens, out_probs);
            }
            const vtable = VTable{
                .forwardWindow = sForwardWindow,
            };
        };
        return .{ .ptr = ptr, .vtable = &Shim.vtable };
    }
};

pub const RopeTables = struct {
    allocator: std.mem.Allocator,
    hf: u32,
    max_seq: u32,
    cos_full: []f32,
    sin_full: []f32,
    cos_sliding: []f32,
    sin_sliding: []f32,
    shared_tables: bool,

    pub fn init(allocator: std.mem.Allocator, cfg: *const cfg_mod.ModernBertConfig, max_seq: u32) !RopeTables {
        const hf: u32 = cfg.head_dim / 2;
        const n: usize = @as(usize, max_seq) * hf;
        const cos_full = try allocator.alloc(f32, n);
        errdefer allocator.free(cos_full);
        const sin_full = try allocator.alloc(f32, n);
        errdefer allocator.free(sin_full);
        try fillRopeTable(cos_full, sin_full, cfg.head_dim, max_seq, cfg.rope_theta_full);

        const shared = cfg.rope_theta_full == cfg.rope_theta_sliding;
        if (shared) {
            return .{
                .allocator = allocator,
                .hf = hf,
                .max_seq = max_seq,
                .cos_full = cos_full,
                .sin_full = sin_full,
                .cos_sliding = cos_full,
                .sin_sliding = sin_full,
                .shared_tables = true,
            };
        }

        const cos_sliding = try allocator.alloc(f32, n);
        errdefer allocator.free(cos_sliding);
        const sin_sliding = try allocator.alloc(f32, n);
        errdefer allocator.free(sin_sliding);
        try fillRopeTable(cos_sliding, sin_sliding, cfg.head_dim, max_seq, cfg.rope_theta_sliding);

        return .{
            .allocator = allocator,
            .hf = hf,
            .max_seq = max_seq,
            .cos_full = cos_full,
            .sin_full = sin_full,
            .cos_sliding = cos_sliding,
            .sin_sliding = sin_sliding,
            .shared_tables = false,
        };
    }

    pub fn deinit(self: *RopeTables) void {
        self.allocator.free(self.cos_full);
        self.allocator.free(self.sin_full);
        if (!self.shared_tables) {
            self.allocator.free(self.cos_sliding);
            self.allocator.free(self.sin_sliding);
        }
    }

    fn fillRopeTable(cos_buf: []f32, sin_buf: []f32, head_dim: u32, max_seq: u32, theta: f64) !void {
        const hf: usize = head_dim / 2;
        const dim_f: f64 = @floatFromInt(head_dim);
        var inv_freq_buf: [256]f64 = undefined;
        if (hf > inv_freq_buf.len) return error.InvalidModernBertConfig;
        for (0..hf) |k| {
            const exp_v = @as(f64, @floatFromInt(2 * k)) / dim_f;
            inv_freq_buf[k] = 1.0 / std.math.pow(f64, theta, exp_v);
        }
        for (0..max_seq) |pos| {
            const pf: f64 = @floatFromInt(pos);
            const base = pos * hf;
            for (0..hf) |k| {
                const ang = pf * inv_freq_buf[k];
                cos_buf[base + k] = @floatCast(@cos(ang));
                sin_buf[base + k] = @floatCast(@sin(ang));
            }
        }
    }
};

inline fn loadVec(ptr: [*]const f32) VecF32 {
    return ptr[0..SIMD_W].*;
}

inline fn storeVec(ptr: [*]f32, v: VecF32) void {
    ptr[0..SIMD_W].* = v;
}

inline fn geluScalar(x: f32) f32 {
    return 0.5 * x * (1.0 + erff(x * INV_SQRT2));
}

pub fn dotF32(a: [*]const f32, b: [*]const f32, n: usize) f32 {
    var acc0: VecF32 = @splat(0.0);
    var acc1: VecF32 = @splat(0.0);
    var i: usize = 0;
    while (i + 2 * SIMD_W <= n) : (i += 2 * SIMD_W) {
        acc0 = @mulAdd(VecF32, loadVec(a + i), loadVec(b + i), acc0);
        acc1 = @mulAdd(VecF32, loadVec(a + i + SIMD_W), loadVec(b + i + SIMD_W), acc1);
    }
    if (i + SIMD_W <= n) {
        acc0 = @mulAdd(VecF32, loadVec(a + i), loadVec(b + i), acc0);
        i += SIMD_W;
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (i < n) : (i += 1) {
        sum = @mulAdd(f32, a[i], b[i], sum);
    }
    return sum;
}

pub fn axpyF32(dst: [*]f32, src: [*]const f32, scale: f32, n: usize) void {
    const vscale: VecF32 = @splat(scale);
    var i: usize = 0;
    while (i + SIMD_W <= n) : (i += SIMD_W) {
        storeVec(dst + i, @mulAdd(VecF32, vscale, loadVec(src + i), loadVec(dst + i)));
    }
    while (i < n) : (i += 1) {
        dst[i] = @mulAdd(f32, scale, src[i], dst[i]);
    }
}

pub fn scaleF32(dst: [*]f32, scale: f32, n: usize) void {
    const vscale: VecF32 = @splat(scale);
    var i: usize = 0;
    while (i + SIMD_W <= n) : (i += SIMD_W) {
        storeVec(dst + i, loadVec(dst + i) * vscale);
    }
    while (i < n) : (i += 1) {
        dst[i] *= scale;
    }
}

pub fn layerNormRows(
    pool: *cpu_pool.ThreadPool,
    x: []const f32,
    w: []const f32,
    b: ?[]const f32,
    out: []f32,
    seq_len: usize,
    dim: usize,
    eps: f32,
) void {
    const Ctx = struct {
        x: []const f32,
        w: []const f32,
        b: ?[]const f32,
        out: []f32,
        dim: usize,
        eps: f32,
    };
    const runRow = struct {
        fn work(ctx: Ctx, start: usize, end: usize) void {
            const dim_f: f32 = @floatFromInt(ctx.dim);
            for (start..end) |t| {
                const row_in = ctx.x[t * ctx.dim ..][0..ctx.dim];
                const row_out = ctx.out[t * ctx.dim ..][0..ctx.dim];

                var sum_v: VecF32 = @splat(0.0);
                var i: usize = 0;
                while (i + SIMD_W <= ctx.dim) : (i += SIMD_W) {
                    sum_v += loadVec(row_in.ptr + i);
                }
                var sum = @reduce(.Add, sum_v);
                while (i < ctx.dim) : (i += 1) sum += row_in[i];
                const mean = sum / dim_f;
                const vmean: VecF32 = @splat(mean);

                var sq_v: VecF32 = @splat(0.0);
                i = 0;
                while (i + SIMD_W <= ctx.dim) : (i += SIMD_W) {
                    const d = loadVec(row_in.ptr + i) - vmean;
                    sq_v = @mulAdd(VecF32, d, d, sq_v);
                }
                var sq = @reduce(.Add, sq_v);
                while (i < ctx.dim) : (i += 1) {
                    const d = row_in[i] - mean;
                    sq += d * d;
                }
                const inv_std = 1.0 / @sqrt(sq / dim_f + ctx.eps);
                const vinv: VecF32 = @splat(inv_std);

                i = 0;
                if (ctx.b) |bp| {
                    while (i + SIMD_W <= ctx.dim) : (i += SIMD_W) {
                        const norm = (loadVec(row_in.ptr + i) - vmean) * vinv;
                        storeVec(row_out.ptr + i, @mulAdd(VecF32, norm, loadVec(ctx.w.ptr + i), loadVec(bp.ptr + i)));
                    }
                    while (i < ctx.dim) : (i += 1) {
                        row_out[i] = (row_in[i] - mean) * inv_std * ctx.w[i] + bp[i];
                    }
                } else {
                    while (i + SIMD_W <= ctx.dim) : (i += SIMD_W) {
                        const norm = (loadVec(row_in.ptr + i) - vmean) * vinv;
                        storeVec(row_out.ptr + i, norm * loadVec(ctx.w.ptr + i));
                    }
                    while (i < ctx.dim) : (i += 1) {
                        row_out[i] = (row_in[i] - mean) * inv_std * ctx.w[i];
                    }
                }
            }
        }
    }.work;
    const ctx = Ctx{ .x = x, .w = w, .b = b, .out = out, .dim = dim, .eps = eps };
    if (seq_len >= 64) {
        pool.parallelForStatic(seq_len, ctx, runRow);
    } else {
        runRow(ctx, 0, seq_len);
    }
}

fn gemmRowRange(
    x: [*]const f32,
    w: [*]const f32,
    bias: ?[*]const f32,
    out: [*]f32,
    m: usize,
    n_start: usize,
    n_end: usize,
    k: usize,
    ldo: usize,
) void {
    if (m == 0 or n_start >= n_end) return;
    if (m == 1) {
        var r = n_start;
        while (r + 4 <= n_end) : (r += 4) {
            const w0 = w + (r + 0) * k;
            const w1 = w + (r + 1) * k;
            const w2 = w + (r + 2) * k;
            const w3 = w + (r + 3) * k;
            var a0: VecF32 = @splat(0.0);
            var a1: VecF32 = @splat(0.0);
            var a2: VecF32 = @splat(0.0);
            var a3: VecF32 = @splat(0.0);
            var j: usize = 0;
            while (j + SIMD_W <= k) : (j += SIMD_W) {
                const vx = loadVec(x + j);
                a0 = @mulAdd(VecF32, vx, loadVec(w0 + j), a0);
                a1 = @mulAdd(VecF32, vx, loadVec(w1 + j), a1);
                a2 = @mulAdd(VecF32, vx, loadVec(w2 + j), a2);
                a3 = @mulAdd(VecF32, vx, loadVec(w3 + j), a3);
            }
            var s0 = @reduce(.Add, a0);
            var s1 = @reduce(.Add, a1);
            var s2 = @reduce(.Add, a2);
            var s3 = @reduce(.Add, a3);
            while (j < k) : (j += 1) {
                const xv = x[j];
                s0 = @mulAdd(f32, xv, w0[j], s0);
                s1 = @mulAdd(f32, xv, w1[j], s1);
                s2 = @mulAdd(f32, xv, w2[j], s2);
                s3 = @mulAdd(f32, xv, w3[j], s3);
            }
            if (bias) |bp| {
                s0 += bp[r + 0];
                s1 += bp[r + 1];
                s2 += bp[r + 2];
                s3 += bp[r + 3];
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        while (r < n_end) : (r += 1) {
            var s = dotF32(x, w + r * k, k);
            if (bias) |bp| s += bp[r];
            out[r] = s;
        }
        return;
    }

    const MC: usize = 32;
    const NC: usize = 32;
    const KC: usize = 256;
    const MR: usize = 4;
    const NR: usize = 4;
    var c_buf: [MC * NC]f32 align(64) = undefined;

    var mc0: usize = 0;
    while (mc0 < m) : (mc0 += MC) {
        const mc: usize = @min(MC, m - mc0);
        var nc0: usize = n_start;
        while (nc0 < n_end) : (nc0 += NC) {
            const nc: usize = @min(NC, n_end - nc0);
            const c_len: usize = mc * nc;
            for (c_buf[0..c_len]) |*cv| cv.* = 0.0;

            var kc0: usize = 0;
            while (kc0 < k) : (kc0 += KC) {
                const kc = @min(KC, k - kc0);
                var r: usize = 0;
                while (r + NR <= nc) : (r += NR) {
                    const ws = [NR][*]const f32{
                        w + (nc0 + r + 0) * k + kc0,
                        w + (nc0 + r + 1) * k + kc0,
                        w + (nc0 + r + 2) * k + kc0,
                        w + (nc0 + r + 3) * k + kc0,
                    };
                    var t: usize = 0;
                    while (t + MR <= mc) : (t += MR) {
                        const xs = [MR][*]const f32{
                            x + (mc0 + t + 0) * k + kc0,
                            x + (mc0 + t + 1) * k + kc0,
                            x + (mc0 + t + 2) * k + kc0,
                            x + (mc0 + t + 3) * k + kc0,
                        };
                        var acc: [MR][NR]VecF32 = @splat(@splat(@as(VecF32, @splat(0.0))));
                        var j: usize = 0;
                        while (j + SIMD_W <= kc) : (j += SIMD_W) {
                            var vw: [NR]VecF32 = undefined;
                            inline for (0..NR) |nr| vw[nr] = loadVec(ws[nr] + j);
                            inline for (0..MR) |mr| {
                                const vx = loadVec(xs[mr] + j);
                                inline for (0..NR) |nr| {
                                    acc[mr][nr] = @mulAdd(VecF32, vx, vw[nr], acc[mr][nr]);
                                }
                            }
                        }
                        var s: [MR][NR]f32 = undefined;
                        inline for (0..MR) |mr| {
                            inline for (0..NR) |nr| s[mr][nr] = @reduce(.Add, acc[mr][nr]);
                        }
                        while (j < kc) : (j += 1) {
                            var fw: [NR]f32 = undefined;
                            inline for (0..NR) |nr| fw[nr] = ws[nr][j];
                            inline for (0..MR) |mr| {
                                const xv = xs[mr][j];
                                inline for (0..NR) |nr| s[mr][nr] = @mulAdd(f32, xv, fw[nr], s[mr][nr]);
                            }
                        }
                        inline for (0..MR) |mr| {
                            inline for (0..NR) |nr| c_buf[(t + mr) * nc + (r + nr)] += s[mr][nr];
                        }
                    }
                    while (t < mc) : (t += 1) {
                        const xp = x + (mc0 + t) * k + kc0;
                        var acc: [NR]VecF32 = @splat(@splat(0.0));
                        var j: usize = 0;
                        while (j + SIMD_W <= kc) : (j += SIMD_W) {
                            const vx = loadVec(xp + j);
                            inline for (0..NR) |nr| acc[nr] = @mulAdd(VecF32, vx, loadVec(ws[nr] + j), acc[nr]);
                        }
                        var s: [NR]f32 = undefined;
                        inline for (0..NR) |nr| s[nr] = @reduce(.Add, acc[nr]);
                        while (j < kc) : (j += 1) {
                            const xv = xp[j];
                            inline for (0..NR) |nr| s[nr] = @mulAdd(f32, xv, ws[nr][j], s[nr]);
                        }
                        inline for (0..NR) |nr| c_buf[t * nc + (r + nr)] += s[nr];
                    }
                }
                while (r < nc) : (r += 1) {
                    const wp = w + (nc0 + r) * k + kc0;
                    for (0..mc) |t| {
                        c_buf[t * nc + r] += dotF32(x + (mc0 + t) * k + kc0, wp, kc);
                    }
                }
            }

            for (0..mc) |t| {
                const dst = out + (mc0 + t) * ldo + nc0;
                if (bias) |bp| {
                    for (0..nc) |r| dst[r] = c_buf[t * nc + r] + bp[nc0 + r];
                } else {
                    for (0..nc) |r| dst[r] = c_buf[t * nc + r];
                }
            }
        }
    }
}

pub fn gemmF32(
    pool: *cpu_pool.ThreadPool,
    x: []const f32,
    w: []const f32,
    bias: ?[]const f32,
    out: []f32,
    m: usize,
    n: usize,
    k: usize,
) void {
    const Ctx = struct {
        x: [*]const f32,
        w: [*]const f32,
        bias: ?[*]const f32,
        out: [*]f32,
        m: usize,
        n: usize,
        k: usize,
    };
    const run = struct {
        fn work(ctx: Ctx, start: usize, end: usize) void {
            gemmRowRange(ctx.x, ctx.w, ctx.bias, ctx.out, ctx.m, start, end, ctx.k, ctx.n);
        }
    }.work;
    const ctx = Ctx{
        .x = x.ptr,
        .w = w.ptr,
        .bias = if (bias) |b| b.ptr else null,
        .out = out.ptr,
        .m = m,
        .n = n,
        .k = k,
    };
    if (m >= 256 and m * n * k >= 131_072) {
        const TILE_M: usize = 128;
        const tile_n: usize = if (n >= 64) 64 else n;
        const m_tiles = (m + TILE_M - 1) / TILE_M;
        const n_tiles = (n + tile_n - 1) / tile_n;
        const Ctx2D = struct {
            x: [*]const f32,
            w: [*]const f32,
            bias: ?[*]const f32,
            out: [*]f32,
            m: usize,
            n: usize,
            k: usize,
            n_tiles: usize,
            tile_m: usize,
            tile_n: usize,
        };
        const run2d = struct {
            fn work(c: Ctx2D, start: usize, end: usize) void {
                for (start..end) |tile_idx| {
                    const mt = tile_idx / c.n_tiles;
                    const nt = tile_idx % c.n_tiles;
                    const m_start = mt * c.tile_m;
                    const mc = @min(c.tile_m, c.m - m_start);
                    const n_start = nt * c.tile_n;
                    const n_end = @min(c.n, n_start + c.tile_n);
                    gemmRowRange(
                        c.x + m_start * c.k,
                        c.w,
                        c.bias,
                        c.out + m_start * c.n,
                        mc,
                        n_start,
                        n_end,
                        c.k,
                        c.n,
                    );
                }
            }
        }.work;
        pool.parallelFor(m_tiles * n_tiles, 1, Ctx2D{
            .x = x.ptr,
            .w = w.ptr,
            .bias = if (bias) |b| b.ptr else null,
            .out = out.ptr,
            .m = m,
            .n = n,
            .k = k,
            .n_tiles = n_tiles,
            .tile_m = TILE_M,
            .tile_n = tile_n,
        }, run2d);
    } else if (m * n * k >= 131_072 and n >= 16) {
        pool.parallelForStatic(n, ctx, run);
    } else {
        gemmRowRange(ctx.x, ctx.w, ctx.bias, ctx.out, m, 0, n, k, n);
    }
}

/// HF `rotate_half` RoPE (`q_embed = q * cos + rotate_half(q) * sin`):
/// `out[d] = x[d] * cos - x[d + hf] * sin`, `out[d + hf] = x[d + hf] * cos + x[d] * sin`.
pub fn applyRopeRotateHalf(vec: []f32, cos_row: []const f32, sin_row: []const f32) void {
    const hf = vec.len / 2;
    var d: usize = 0;
    while (d + SIMD_W <= hf) : (d += SIMD_W) {
        const va = loadVec(vec.ptr + d);
        const vb = loadVec(vec.ptr + d + hf);
        const vc = loadVec(cos_row.ptr + d);
        const vs = loadVec(sin_row.ptr + d);
        storeVec(vec.ptr + d, va * vc - vb * vs);
        storeVec(vec.ptr + d + hf, vb * vc + va * vs);
    }
    while (d < hf) : (d += 1) {
        const a = vec[d];
        const b = vec[d + hf];
        const c = cos_row[d];
        const s = sin_row[d];
        vec[d] = a * c - b * s;
        vec[d + hf] = b * c + a * s;
    }
}

pub const CpuSimdExecutor = struct {
    allocator: std.mem.Allocator,
    cfg: cfg_mod.ModernBertConfig,
    weights: *const loader_mod.ModernBertWeights,
    pool: *cpu_pool.ThreadPool,
    rope: RopeTables,

    // Scratch buffers (resized lazily up to max_seq seen).
    scratch_seq_cap: usize = 0,
    x: []f32 = &.{},
    x_norm: []f32 = &.{},
    qkv: []f32 = &.{},
    q_packed: []f32 = &.{},
    k_packed: []f32 = &.{},
    v_packed: []f32 = &.{},
    attn_out: []f32 = &.{},
    tmp_h: []f32 = &.{},
    mlp_wi: []f32 = &.{},
    mlp_act: []f32 = &.{},
    logits: []f32 = &.{},

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: cfg_mod.ModernBertConfig,
        weights: *const loader_mod.ModernBertWeights,
        num_threads: usize,
    ) !CpuSimdExecutor {
        try cfg.validate();
        const pool = try cpu_pool.ThreadPool.init(allocator, num_threads);
        errdefer pool.deinit();

        var rope = try RopeTables.init(allocator, &cfg, cfg.max_position_embeddings);
        errdefer rope.deinit();

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .weights = weights,
            .pool = pool,
            .rope = rope,
        };
    }

    pub fn deinit(self: *CpuSimdExecutor) void {
        self.freeScratch();
        self.rope.deinit();
        self.pool.deinit();
    }

    pub fn executor(self: *CpuSimdExecutor) ComputeExecutor {
        return ComputeExecutor.from(CpuSimdExecutor, self);
    }

    fn freeScratch(self: *CpuSimdExecutor) void {
        inline for (.{
            &self.x,
            &self.x_norm,
            &self.qkv,
            &self.q_packed,
            &self.k_packed,
            &self.v_packed,
            &self.attn_out,
            &self.tmp_h,
            &self.mlp_wi,
            &self.mlp_act,
            &self.logits,
        }) |buf_ptr| {
            if (buf_ptr.*.len > 0) self.allocator.free(buf_ptr.*);
            buf_ptr.* = &.{};
        }
        self.scratch_seq_cap = 0;
    }

    fn ensureScratch(self: *CpuSimdExecutor, seq_len: usize) !void {
        if (seq_len <= self.scratch_seq_cap) return;
        self.freeScratch();
        const h: usize = self.cfg.hidden_size;
        const inter: usize = self.cfg.intermediate_size;
        const labels: usize = self.cfg.num_labels;

        self.x = try self.allocator.alloc(f32, seq_len * h);
        errdefer self.freeScratch();
        self.x_norm = try self.allocator.alloc(f32, seq_len * h);
        self.qkv = try self.allocator.alloc(f32, seq_len * 3 * h);
        self.q_packed = try self.allocator.alloc(f32, seq_len * h);
        self.k_packed = try self.allocator.alloc(f32, seq_len * h);
        self.v_packed = try self.allocator.alloc(f32, seq_len * h);
        self.attn_out = try self.allocator.alloc(f32, seq_len * h);
        self.tmp_h = try self.allocator.alloc(f32, seq_len * h);
        self.mlp_wi = try self.allocator.alloc(f32, seq_len * 2 * inter);
        self.mlp_act = try self.allocator.alloc(f32, seq_len * inter);
        self.logits = try self.allocator.alloc(f32, seq_len * labels);
        self.scratch_seq_cap = seq_len;
    }

    pub fn forwardWindow(self: *CpuSimdExecutor, tokens: []const u32, out_probs: []f32) !void {
        if (tokens.len == 0 or tokens.len > self.cfg.max_position_embeddings) {
            return error.InvalidSequenceLength;
        }
        if (out_probs.len != tokens.len) return error.LengthMismatch;

        const seq_len = tokens.len;
        const h: usize = self.cfg.hidden_size;
        const inter: usize = self.cfg.intermediate_size;
        const n_heads: usize = self.cfg.num_attention_heads;
        const head_dim: usize = self.cfg.head_dim;
        const hf: usize = head_dim / 2;
        const eps = self.cfg.norm_eps;
        const w = self.weights;

        try self.ensureScratch(seq_len);
        const x = self.x[0 .. seq_len * h];
        const x_norm = self.x_norm[0 .. seq_len * h];
        const qkv = self.qkv[0 .. seq_len * 3 * h];
        const q_packed = self.q_packed[0 .. seq_len * h];
        const k_packed = self.k_packed[0 .. seq_len * h];
        const v_packed = self.v_packed[0 .. seq_len * h];
        const attn_out = self.attn_out[0 .. seq_len * h];
        const tmp_h = self.tmp_h[0 .. seq_len * h];
        const mlp_wi = self.mlp_wi[0 .. seq_len * 2 * inter];
        const mlp_act = self.mlp_act[0 .. seq_len * inter];
        const logits = self.logits[0 .. seq_len * self.cfg.num_labels];

        // 1. Token embeddings + embedding LayerNorm
        for (tokens, 0..) |tid, t| {
            if (tid >= self.cfg.vocab_size) return error.TokenIdOutOfRange;
            const src = w.tok_embeddings[@as(usize, tid) * h ..][0..h];
            @memcpy(tmp_h[t * h ..][0..h], src);
        }
        layerNormRows(self.pool, tmp_h, w.emb_norm_w, w.emb_norm_b, x, seq_len, h, eps);

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

        // 2. Encoder layers
        for (w.layers, 0..) |*lw, li| {
            const is_full = self.cfg.isFullLayer(@intCast(li));
            const cos_tab = if (is_full) self.rope.cos_full else self.rope.cos_sliding;
            const sin_tab = if (is_full) self.rope.sin_full else self.rope.sin_sliding;

            const attn_in: []const f32 = if (lw.attn_norm_w) |anw| blk: {
                layerNormRows(self.pool, x, anw, lw.attn_norm_b, x_norm, seq_len, h, eps);
                break :blk x_norm;
            } else x;

            gemmF32(self.pool, attn_in, lw.wqkv_w, lw.wqkv_b, qkv, seq_len, 3 * h, h);

            // Apply RoPE to Q and K and pack Q, K, V into head-major [n_heads, seq_len, head_dim]
            {
                const RopeCtx = struct {
                    qkv: []f32,
                    q_packed: []f32,
                    k_packed: []f32,
                    v_packed: []f32,
                    cos_tab: []const f32,
                    sin_tab: []const f32,
                    seq_len: usize,
                    h: usize,
                    n_heads: usize,
                    head_dim: usize,
                    hf: usize,
                };
                const runRope = struct {
                    fn work(ctx: RopeCtx, start: usize, end: usize) void {
                        const head_stride = ctx.seq_len * ctx.head_dim;
                        for (start..end) |t| {
                            const cos_row = ctx.cos_tab[t * ctx.hf ..][0..ctx.hf];
                            const sin_row = ctx.sin_tab[t * ctx.hf ..][0..ctx.hf];
                            const tok_qkv = ctx.qkv[t * 3 * ctx.h ..][0 .. 3 * ctx.h];
                            const dst_t_off = t * ctx.head_dim;
                            for (0..ctx.n_heads) |hd| {
                                const q_src = tok_qkv[hd * ctx.head_dim ..][0..ctx.head_dim];
                                const k_src = tok_qkv[ctx.h + hd * ctx.head_dim ..][0..ctx.head_dim];
                                const v_src = tok_qkv[2 * ctx.h + hd * ctx.head_dim ..][0..ctx.head_dim];
                                applyRopeRotateHalf(q_src, cos_row, sin_row);
                                applyRopeRotateHalf(k_src, cos_row, sin_row);
                                const dst_off = hd * head_stride + dst_t_off;
                                @memcpy(ctx.q_packed[dst_off..][0..ctx.head_dim], q_src);
                                @memcpy(ctx.k_packed[dst_off..][0..ctx.head_dim], k_src);
                                @memcpy(ctx.v_packed[dst_off..][0..ctx.head_dim], v_src);
                            }
                        }
                    }
                }.work;
                const rctx = RopeCtx{
                    .qkv = qkv,
                    .q_packed = q_packed,
                    .k_packed = k_packed,
                    .v_packed = v_packed,
                    .cos_tab = cos_tab,
                    .sin_tab = sin_tab,
                    .seq_len = seq_len,
                    .h = h,
                    .n_heads = n_heads,
                    .head_dim = head_dim,
                    .hf = hf,
                };
                if (seq_len >= 64) {
                    self.pool.parallelForStatic(seq_len, rctx, runRope);
                } else {
                    runRope(rctx, 0, seq_len);
                }
            }

            // Bidirectional self-attention (full or symmetric sliding window |q - kv| <= window_half)
            // Uses head-major packed Q/K/V and 64-key tiled online softmax (4-query blocked for full attn).
            const window_half_opt: ?usize = if (is_full) null else @as(usize, self.cfg.slidingWindowHalf());
            if (window_half_opt == null) {
                const QB: usize = 4;
                const TK: usize = 64;
                const q_blocks_per_head = (seq_len + QB - 1) / QB;
                const total_blocks = n_heads * q_blocks_per_head;
                const FullAttnCtx = struct {
                    q_packed: []const f32,
                    k_packed: []const f32,
                    v_packed: []const f32,
                    attn_out: []f32,
                    seq_len: usize,
                    h: usize,
                    head_dim: usize,
                    q_blocks_per_head: usize,
                    scale: f32,
                };
                const runFullAttn = struct {
                    fn work(ctx: FullAttnCtx, start: usize, end: usize) void {
                        var acc: [QB][256]f32 = undefined;
                        var scores: [QB][TK]f32 = undefined;
                        var p_buf: [QB][TK]f32 = undefined;
                        var q_ptrs: [QB][*]const f32 = undefined;
                        std.debug.assert(ctx.head_dim <= 256);
                        const head_stride = ctx.seq_len * ctx.head_dim;

                        for (start..end) |blk_idx| {
                            const hd = blk_idx / ctx.q_blocks_per_head;
                            const qb_idx = blk_idx % ctx.q_blocks_per_head;
                            const q0 = qb_idx * QB;
                            const qb = @min(QB, ctx.seq_len - q0);

                            const head_base = hd * head_stride;
                            const q_head = ctx.q_packed.ptr + head_base;
                            const k_head = ctx.k_packed.ptr + head_base;
                            const v_head = ctx.v_packed.ptr + head_base;

                            var m_max: [QB]f32 = @splat(-std.math.inf(f32));
                            var l_sum: [QB]f32 = @splat(0.0);
                            for (0..qb) |qi| {
                                q_ptrs[qi] = q_head + (q0 + qi) * ctx.head_dim;
                                @memset(acc[qi][0..ctx.head_dim], 0.0);
                            }

                            var k0: usize = 0;
                            while (k0 < ctx.seq_len) : (k0 += TK) {
                                const tile_len = @min(TK, ctx.seq_len - k0);
                                if (qb == QB) {
                                    for (0..tile_len) |j| {
                                        const k_ptr = k_head + (k0 + j) * ctx.head_dim;
                                        inline for (0..QB) |qi| {
                                            scores[qi][j] = dotF32(q_ptrs[qi], k_ptr, ctx.head_dim) * ctx.scale;
                                        }
                                    }
                                } else {
                                    for (0..tile_len) |j| {
                                        const k_ptr = k_head + (k0 + j) * ctx.head_dim;
                                        for (0..qb) |qi| {
                                            scores[qi][j] = dotF32(q_ptrs[qi], k_ptr, ctx.head_dim) * ctx.scale;
                                        }
                                    }
                                }

                                for (0..qb) |qi| {
                                    var tile_m: f32 = -std.math.inf(f32);
                                    for (0..tile_len) |j| tile_m = @max(tile_m, scores[qi][j]);
                                    const m_new = @max(m_max[qi], tile_m);
                                    if (l_sum[qi] > 0.0) {
                                        const alpha = @exp(m_max[qi] - m_new);
                                        scaleF32(&acc[qi], alpha, ctx.head_dim);
                                        l_sum[qi] *= alpha;
                                    }
                                    var tile_l: f32 = 0.0;
                                    for (0..tile_len) |j| {
                                        const p = @exp(scores[qi][j] - m_new);
                                        p_buf[qi][j] = p;
                                        tile_l += p;
                                    }
                                    l_sum[qi] += tile_l;
                                    m_max[qi] = m_new;
                                }

                                if (qb == QB) {
                                    for (0..tile_len) |j| {
                                        const v_ptr = v_head + (k0 + j) * ctx.head_dim;
                                        inline for (0..QB) |qi| {
                                            axpyF32(&acc[qi], v_ptr, p_buf[qi][j], ctx.head_dim);
                                        }
                                    }
                                } else {
                                    for (0..tile_len) |j| {
                                        const v_ptr = v_head + (k0 + j) * ctx.head_dim;
                                        for (0..qb) |qi| {
                                            axpyF32(&acc[qi], v_ptr, p_buf[qi][j], ctx.head_dim);
                                        }
                                    }
                                }
                            }

                            const hd_off = hd * ctx.head_dim;
                            for (0..qb) |qi| {
                                const inv_l: f32 = if (l_sum[qi] > 0.0) (1.0 / l_sum[qi]) else 0.0;
                                const out_slice = ctx.attn_out[(q0 + qi) * ctx.h + hd_off ..][0..ctx.head_dim];
                                for (0..ctx.head_dim) |d| {
                                    out_slice[d] = acc[qi][d] * inv_l;
                                }
                            }
                        }
                    }
                }.work;

                const fctx = FullAttnCtx{
                    .q_packed = q_packed,
                    .k_packed = k_packed,
                    .v_packed = v_packed,
                    .attn_out = attn_out,
                    .seq_len = seq_len,
                    .h = h,
                    .head_dim = head_dim,
                    .q_blocks_per_head = q_blocks_per_head,
                    .scale = attn_scale,
                };
                if (total_blocks >= 16 and seq_len >= 64) {
                    self.pool.parallelFor(total_blocks, 1, fctx, runFullAttn);
                } else {
                    runFullAttn(fctx, 0, total_blocks);
                }
            } else {
                const TK: usize = 64;
                const AttnCtx = struct {
                    q_packed: []const f32,
                    k_packed: []const f32,
                    v_packed: []const f32,
                    attn_out: []f32,
                    seq_len: usize,
                    h: usize,
                    n_heads: usize,
                    head_dim: usize,
                    window_half: usize,
                    scale: f32,
                };
                const runSlidingAttn = struct {
                    fn work(ctx: AttnCtx, start: usize, end: usize) void {
                        var acc_buf: [256]f32 = undefined;
                        var scores: [TK]f32 = undefined;
                        var p_buf: [TK]f32 = undefined;
                        std.debug.assert(ctx.head_dim <= acc_buf.len);
                        const acc = acc_buf[0..ctx.head_dim];
                        const head_stride = ctx.seq_len * ctx.head_dim;

                        for (start..end) |qh| {
                            const q_idx = qh / ctx.n_heads;
                            const hd = qh % ctx.n_heads;
                            const head_base = hd * head_stride;
                            const q_ptr = ctx.q_packed.ptr + head_base + q_idx * ctx.head_dim;
                            const k_head = ctx.k_packed.ptr + head_base;
                            const v_head = ctx.v_packed.ptr + head_base;

                            const kv_start: usize = q_idx -| ctx.window_half;
                            const kv_end: usize = @min(ctx.seq_len, q_idx + ctx.window_half + 1);

                            @memset(acc, 0.0);
                            var m_max: f32 = -std.math.inf(f32);
                            var l_sum: f32 = 0.0;

                            var k0 = kv_start;
                            while (k0 < kv_end) : (k0 += TK) {
                                const tile_len = @min(TK, kv_end - k0);
                                var tile_m: f32 = -std.math.inf(f32);
                                for (0..tile_len) |j| {
                                    const s = dotF32(q_ptr, k_head + (k0 + j) * ctx.head_dim, ctx.head_dim) * ctx.scale;
                                    scores[j] = s;
                                    tile_m = @max(tile_m, s);
                                }
                                const m_new = @max(m_max, tile_m);
                                if (l_sum > 0.0) {
                                    const alpha = @exp(m_max - m_new);
                                    scaleF32(acc.ptr, alpha, ctx.head_dim);
                                    l_sum *= alpha;
                                }
                                var tile_l: f32 = 0.0;
                                for (0..tile_len) |j| {
                                    const p = @exp(scores[j] - m_new);
                                    p_buf[j] = p;
                                    tile_l += p;
                                }
                                l_sum += tile_l;
                                m_max = m_new;
                                for (0..tile_len) |j| {
                                    axpyF32(acc.ptr, v_head + (k0 + j) * ctx.head_dim, p_buf[j], ctx.head_dim);
                                }
                            }

                            const inv_l: f32 = if (l_sum > 0.0) (1.0 / l_sum) else 0.0;
                            const out_slice = ctx.attn_out[q_idx * ctx.h + hd * ctx.head_dim ..][0..ctx.head_dim];
                            for (0..ctx.head_dim) |d| {
                                out_slice[d] = acc[d] * inv_l;
                            }
                        }
                    }
                }.work;

                const actx = AttnCtx{
                    .q_packed = q_packed,
                    .k_packed = k_packed,
                    .v_packed = v_packed,
                    .attn_out = attn_out,
                    .seq_len = seq_len,
                    .h = h,
                    .n_heads = n_heads,
                    .head_dim = head_dim,
                    .window_half = window_half_opt.?,
                    .scale = attn_scale,
                };
                const total_qh = seq_len * n_heads;
                if (total_qh >= 64) {
                    self.pool.parallelFor(total_qh, 8, actx, runSlidingAttn);
                } else {
                    runSlidingAttn(actx, 0, total_qh);
                }
            }

            // Wo + residual add
            gemmF32(self.pool, attn_out, lw.wo_w, lw.wo_b, tmp_h, seq_len, h, h);
            for (0..seq_len * h) |i| x[i] += tmp_h[i];

            // MLP norm + Wi + GeGLU + Wo + residual add
            layerNormRows(self.pool, x, lw.mlp_norm_w, lw.mlp_norm_b, x_norm, seq_len, h, eps);
            gemmF32(self.pool, x_norm, lw.wi_w, lw.wi_b, mlp_wi, seq_len, 2 * inter, h);

            {
                const GegluCtx = struct {
                    wi: []const f32,
                    act: []f32,
                    inter: usize,
                };
                const runGeglu = struct {
                    fn work(ctx: GegluCtx, start: usize, end: usize) void {
                        for (start..end) |t| {
                            const in_row = ctx.wi[t * 2 * ctx.inter ..][0 .. 2 * ctx.inter];
                            const out_row = ctx.act[t * ctx.inter ..][0..ctx.inter];
                            for (0..ctx.inter) |j| {
                                out_row[j] = geluScalar(in_row[j]) * in_row[ctx.inter + j];
                            }
                        }
                    }
                }.work;
                const gctx = GegluCtx{ .wi = mlp_wi, .act = mlp_act, .inter = inter };
                if (seq_len >= 64) {
                    self.pool.parallelForStatic(seq_len, gctx, runGeglu);
                } else {
                    runGeglu(gctx, 0, seq_len);
                }
            }

            gemmF32(self.pool, mlp_act, lw.wo_mlp_w, lw.wo_mlp_b, tmp_h, seq_len, h, inter);
            for (0..seq_len * h) |i| x[i] += tmp_h[i];
        }

        // 3. Final norm + Prediction head (dense -> gelu -> norm) + Classifier
        layerNormRows(self.pool, x, w.final_norm_w, w.final_norm_b, x_norm, seq_len, h, eps);
        gemmF32(self.pool, x_norm, w.head_dense_w, w.head_dense_b, tmp_h, seq_len, h, h);
        for (tmp_h) |*v| v.* = geluScalar(v.*);
        layerNormRows(self.pool, tmp_h, w.head_norm_w, w.head_norm_b, x_norm, seq_len, h, eps);
        gemmF32(self.pool, x_norm, w.classifier_w, w.classifier_b, logits, seq_len, self.cfg.num_labels, h);

        // 4. Softmax -> P(keep)
        const n_lab: usize = self.cfg.num_labels;
        const keep_idx: usize = self.cfg.keep_label_id;
        for (0..seq_len) |t| {
            const row = logits[t * n_lab ..][0..n_lab];
            var max_l: f32 = -std.math.inf(f32);
            for (row) |lv| {
                if (lv > max_l) max_l = lv;
            }
            var sum_e: f32 = 0.0;
            var keep_e: f32 = 0.0;
            for (row, 0..) |lv, li| {
                const e = @exp(lv - max_l);
                sum_e += e;
                if (li == keep_idx) keep_e = e;
            }
            out_probs[t] = if (sum_e > 0.0) (keep_e / sum_e) else 0.0;
        }
    }
};

pub const ChunkConfig = struct {
    max_window: usize = 8192,
    overlap: usize = 1024,
    wrap_bos_eos: bool = false,
};

pub const ItemAggregation = enum {
    mean,
    max,
};

pub const StencilScoringMode = enum {
    joint_context,
    per_item_probe,
};

pub const StencilRequest = struct {
    state: ?[]const u8 = null,
    source: ?[]const u8 = null,
    probe: []const u8,
    items: []const []const u8,
    mode: StencilScoringMode = .joint_context,
    aggregation: ItemAggregation = .mean,
    threshold: f32 = 0.5,
    top_k: usize = 0,
    sort_by_score: bool = false,
    chunk_overlap: usize = 1024,
};

pub const StencilItemScore = struct {
    index: usize,
    score: f32,
    keep: bool,
    token_count: usize,
};

pub const StencilResult = struct {
    scores: []StencilItemScore,
    total_tokens: usize,
    chunks_evaluated: usize,

    pub fn deinit(self: *StencilResult, allocator: std.mem.Allocator) void {
        if (self.scores.len > 0) allocator.free(self.scores);
        self.* = .{ .scores = &.{}, .total_tokens = 0, .chunks_evaluated = 0 };
    }
};

pub const ModernBertEngine = struct {
    allocator: std.mem.Allocator,
    cfg: cfg_mod.ModernBertConfig,
    weights: loader_mod.ModernBertWeights,
    cpu_exec: ?CpuSimdExecutor,
    exec: ComputeExecutor,
    executor_kind: ExecutorKind,

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: cfg_mod.ModernBertConfig,
        weights: loader_mod.ModernBertWeights,
        num_threads: usize,
    ) !*ModernBertEngine {
        const self = try allocator.create(ModernBertEngine);
        errdefer allocator.destroy(self);

        self.* = .{
            .allocator = allocator,
            .cfg = cfg,
            .weights = weights,
            .cpu_exec = try CpuSimdExecutor.init(allocator, cfg, &self.weights, num_threads),
            .exec = undefined,
            .executor_kind = .cpu_simd,
        };
        errdefer if (self.cpu_exec) |*ce| ce.deinit();
        if (self.cpu_exec) |*ce| {
            self.exec = ce.executor();
        }
        return self;
    }

    pub fn initWithExternalExecutor(
        allocator: std.mem.Allocator,
        cfg: cfg_mod.ModernBertConfig,
        weights: loader_mod.ModernBertWeights,
        exec: ComputeExecutor,
        kind: ExecutorKind,
    ) !*ModernBertEngine {
        try cfg.validate();
        const self = try allocator.create(ModernBertEngine);
        self.* = .{
            .allocator = allocator,
            .cfg = cfg,
            .weights = weights,
            .cpu_exec = null,
            .exec = exec,
            .executor_kind = kind,
        };
        return self;
    }

    pub fn initFromDir(
        allocator: std.mem.Allocator,
        io: std.Io,
        dir_path: []const u8,
        num_threads: usize,
    ) !*ModernBertEngine {
        const cfg = try cfg_mod.ModernBertConfig.loadFromDir(allocator, io, dir_path);
        var weights = try loader_mod.loadFromDir(allocator, io, dir_path, &cfg);
        errdefer weights.deinit();
        return try init(allocator, cfg, weights, num_threads);
    }

    pub fn deinit(self: *ModernBertEngine) void {
        if (self.cpu_exec) |*ce| ce.deinit();
        self.weights.deinit();
        self.allocator.destroy(self);
    }

    /// Scores `tokens` with overlapping sliding-window chunking when `tokens.len > max_window`,
    /// keeping center predictions across overlaps. Returns `chunks_evaluated`.
    pub fn scoreTokens(
        self: *ModernBertEngine,
        allocator: std.mem.Allocator,
        tokens: []const u32,
        out_probs: []f32,
        chunk_cfg: ChunkConfig,
    ) !usize {
        if (tokens.len == 0 or out_probs.len != tokens.len) return error.LengthMismatch;
        const max_w = @min(chunk_cfg.max_window, @as(usize, self.cfg.max_position_embeddings));
        if (max_w < 4) return error.InvalidChunkConfig;

        if (!chunk_cfg.wrap_bos_eos and tokens.len <= max_w) {
            try self.exec.forwardWindow(tokens, out_probs);
            return 1;
        }
        if (chunk_cfg.wrap_bos_eos and tokens.len + 2 <= max_w) {
            const wrapped = try allocator.alloc(u32, tokens.len + 2);
            defer allocator.free(wrapped);
            const wrapped_probs = try allocator.alloc(f32, tokens.len + 2);
            defer allocator.free(wrapped_probs);
            wrapped[0] = self.cfg.bos_token_id;
            @memcpy(wrapped[1 .. 1 + tokens.len], tokens);
            wrapped[1 + tokens.len] = self.cfg.eos_token_id;
            try self.exec.forwardWindow(wrapped, wrapped_probs);
            @memcpy(out_probs, wrapped_probs[1 .. 1 + tokens.len]);
            return 1;
        }

        const inner_cap = if (chunk_cfg.wrap_bos_eos) max_w - 2 else max_w;
        const eff_overlap = @min(chunk_cfg.overlap, inner_cap / 2);
        const stride = @max(@as(usize, 1), inner_cap - eff_overlap);

        const win_probs = try allocator.alloc(f32, max_w);
        defer allocator.free(win_probs);
        const wrapped_buf: ?[]u32 = if (chunk_cfg.wrap_bos_eos) try allocator.alloc(u32, max_w) else null;
        defer if (wrapped_buf) |wb| allocator.free(wb);

        var chunks: usize = 0;
        var start: usize = 0;
        var kept_until: usize = 0;

        while (true) {
            const end = @min(tokens.len, start + inner_cap);
            const is_last = (end == tokens.len);

            if (chunk_cfg.wrap_bos_eos) {
                const wb = wrapped_buf.?;
                const wlen = end - start;
                wb[0] = self.cfg.bos_token_id;
                @memcpy(wb[1 .. 1 + wlen], tokens[start..end]);
                wb[1 + wlen] = self.cfg.eos_token_id;
                try self.exec.forwardWindow(wb[0 .. wlen + 2], win_probs[0 .. wlen + 2]);

                const keep_end: usize = if (is_last)
                    tokens.len
                else blk: {
                    const next_start = @min(tokens.len - inner_cap, start + stride);
                    break :blk (next_start + end) / 2;
                };
                if (keep_end > kept_until) {
                    const rel_s = kept_until - start;
                    const rel_e = keep_end - start;
                    @memcpy(out_probs[kept_until..keep_end], win_probs[1 + rel_s .. 1 + rel_e]);
                    kept_until = keep_end;
                }
            } else {
                const wlen = end - start;
                try self.exec.forwardWindow(tokens[start..end], win_probs[0..wlen]);
                const keep_end: usize = if (is_last)
                    tokens.len
                else blk: {
                    const next_start = @min(tokens.len - inner_cap, start + stride);
                    break :blk (next_start + end) / 2;
                };
                if (keep_end > kept_until) {
                    const rel_s = kept_until - start;
                    const rel_e = keep_end - start;
                    @memcpy(out_probs[kept_until..keep_end], win_probs[rel_s..rel_e]);
                    kept_until = keep_end;
                }
            }

            chunks += 1;
            if (is_last) break;
            start = @min(tokens.len - inner_cap, start + stride);
        }
        return chunks;
    }

    /// Stencil `/v1/spotlight` scoring helper: computes per-token `P(keep)` in `[0, 1]` and aggregates
    /// over non-special tokens of each `items[i]` without fragmenting identifiers.
    pub fn scoreStencilItems(
        self: *ModernBertEngine,
        allocator: std.mem.Allocator,
        tok: *const tokenizer_mod.BpeTokenizer,
        req: StencilRequest,
    ) !StencilResult {
        const scores = try allocator.alloc(StencilItemScore, req.items.len);
        errdefer allocator.free(scores);

        if (req.items.len == 0) {
            return .{ .scores = scores, .total_tokens = 0, .chunks_evaluated = 0 };
        }

        var total_tokens: usize = 0;
        var total_chunks: usize = 0;

        switch (req.mode) {
            .joint_context => {
                var text_buf = std.ArrayList(u8).empty;
                defer text_buf.deinit(allocator);
                const ItemSpan = struct { start: usize, end: usize };
                const item_spans = try allocator.alloc(ItemSpan, req.items.len);
                defer allocator.free(item_spans);

                if (req.state) |st| if (st.len > 0) {
                    try text_buf.appendSlice(allocator, st);
                    try text_buf.append(allocator, '\n');
                };
                if (req.source) |src| if (src.len > 0) {
                    try text_buf.appendSlice(allocator, src);
                    try text_buf.append(allocator, '\n');
                };
                if (req.probe.len > 0) {
                    try text_buf.appendSlice(allocator, req.probe);
                    try text_buf.append(allocator, '\n');
                }
                for (req.items, 0..) |item, i| {
                    if (i > 0) try text_buf.append(allocator, '\n');
                    const s = text_buf.items.len;
                    try text_buf.appendSlice(allocator, item);
                    const e = text_buf.items.len;
                    item_spans[i] = .{ .start = s, .end = e };
                }

                const tspans = try tok.encodeWithSpans(allocator, text_buf.items, false);
                defer allocator.free(tspans);
                if (tspans.len == 0) {
                    for (scores, 0..) |*sc, i| {
                        sc.* = .{ .index = i, .score = 0.0, .keep = false, .token_count = 0 };
                    }
                    return .{ .scores = scores, .total_tokens = 0, .chunks_evaluated = 0 };
                }

                const ids = try allocator.alloc(u32, tspans.len);
                defer allocator.free(ids);
                for (tspans, 0..) |sp, idx| ids[idx] = sp.id;

                const probs = try allocator.alloc(f32, tspans.len);
                defer allocator.free(probs);

                total_chunks = try self.scoreTokens(allocator, ids, probs, .{
                    .max_window = self.cfg.max_position_embeddings,
                    .overlap = req.chunk_overlap,
                    .wrap_bos_eos = true,
                });
                total_tokens = tspans.len;

                var tok_cursor: usize = 0;
                for (item_spans, 0..) |isp, i| {
                    while (tok_cursor < tspans.len and tspans[tok_cursor].end <= isp.start) {
                        tok_cursor += 1;
                    }
                    var j = tok_cursor;
                    while (j > 0 and tspans[j - 1].end > isp.start) : (j -= 1) {}
                    const agg = aggregateSpanScores(tok, tspans, probs, j, isp.start, isp.end, req.aggregation);
                    scores[i] = .{
                        .index = i,
                        .score = agg.score,
                        .keep = agg.score >= req.threshold,
                        .token_count = agg.count,
                    };
                }
            },
            .per_item_probe => {
                var buf = std.ArrayList(u8).empty;
                defer buf.deinit(allocator);
                for (req.items, 0..) |item, i| {
                    buf.clearRetainingCapacity();
                    if (req.probe.len > 0) {
                        try buf.appendSlice(allocator, req.probe);
                        try buf.append(allocator, '\n');
                    }
                    const item_start = buf.items.len;
                    try buf.appendSlice(allocator, item);
                    const item_end = buf.items.len;

                    const tspans = try tok.encodeWithSpans(allocator, buf.items, false);
                    defer allocator.free(tspans);
                    if (tspans.len == 0) {
                        scores[i] = .{ .index = i, .score = 0.0, .keep = false, .token_count = 0 };
                        continue;
                    }

                    const ids = try allocator.alloc(u32, tspans.len);
                    defer allocator.free(ids);
                    for (tspans, 0..) |sp, idx| ids[idx] = sp.id;

                    const probs = try allocator.alloc(f32, tspans.len);
                    defer allocator.free(probs);

                    total_chunks += try self.scoreTokens(allocator, ids, probs, .{
                        .max_window = self.cfg.max_position_embeddings,
                        .overlap = req.chunk_overlap,
                        .wrap_bos_eos = true,
                    });
                    total_tokens += tspans.len;

                    const agg = aggregateSpanScores(tok, tspans, probs, 0, item_start, item_end, req.aggregation);
                    scores[i] = .{
                        .index = i,
                        .score = agg.score,
                        .keep = agg.score >= req.threshold,
                        .token_count = agg.count,
                    };
                }
            },
        }

        if (req.sort_by_score) {
            std.mem.sort(StencilItemScore, scores, {}, struct {
                fn lessThan(_: void, a: StencilItemScore, b: StencilItemScore) bool {
                    if (a.score != b.score) return a.score > b.score;
                    return a.index < b.index;
                }
            }.lessThan);
        }
        if (req.top_k > 0 and req.top_k < scores.len) {
            const trimmed = try allocator.realloc(scores, req.top_k);
            return .{ .scores = trimmed, .total_tokens = total_tokens, .chunks_evaluated = total_chunks };
        }
        return .{ .scores = scores, .total_tokens = total_tokens, .chunks_evaluated = total_chunks };
    }

    // -----------------------------------------------------------------------
    // Spotlight `/v1/spotlight` interface (matches Option A `SpotlightRequest`/`SpotlightResult`)
    // -----------------------------------------------------------------------

    pub fn supportsSpotlight(_: *const ModernBertEngine) bool {
        return true;
    }

    pub fn spotlightScore(
        self: *ModernBertEngine,
        allocator: std.mem.Allocator,
        req: spotlight_types.SpotlightRequest,
    ) anyerror!spotlight_types.SpotlightResult {
        if (req.prefix_tokens.len == 0 or
            req.ctx_tok_end <= req.ctx_tok_start or
            req.ctx_tok_end > req.prefix_tokens.len or
            req.queries.len == 0)
        {
            return error.InvalidSpotlightRequest;
        }

        const n_ctx = req.ctx_tok_end - req.ctx_tok_start;
        const has_bos = req.prefix_tokens[0] == self.cfg.bos_token_id;
        const max_w: usize = @intCast(self.cfg.max_position_embeddings);
        if (max_w < 8) return error.InvalidChunkConfig;
        const single_cap: usize = if (has_bos) max_w else (max_w -| 2);
        const chunk_cap: usize = max_w -| 2;

        const q_scores = try allocator.alloc(spotlight_types.SpotlightQueryScores, req.queries.len);
        var done: usize = 0;
        errdefer {
            for (q_scores[0..done]) |qs| allocator.free(qs.token_scores);
            allocator.free(q_scores);
        }

        var combined = std.ArrayList(u32).empty;
        defer combined.deinit(allocator);
        var all_probs = std.ArrayList(f32).empty;
        defer all_probs.deinit(allocator);

        const ctx_tokens = req.prefix_tokens[req.ctx_tok_start..req.ctx_tok_end];
        const hdr_start: usize = if (has_bos and req.ctx_tok_start > 0) 1 else 0;
        const hdr_raw = req.prefix_tokens[hdr_start..req.ctx_tok_start];

        for (req.queries, 0..) |q_slice, qi| {
            const total_len = req.prefix_tokens.len + q_slice.tokens.len;
            const ctx_scores = try allocator.alloc(f32, n_ctx);
            errdefer allocator.free(ctx_scores);

            if (total_len <= single_cap) {
                try combined.resize(allocator, total_len);
                @memcpy(combined.items[0..req.prefix_tokens.len], req.prefix_tokens);
                if (q_slice.tokens.len > 0) {
                    @memcpy(combined.items[req.prefix_tokens.len..], q_slice.tokens);
                }
                try all_probs.resize(allocator, total_len);

                _ = try self.scoreTokens(allocator, combined.items, all_probs.items, .{
                    .max_window = self.cfg.max_position_embeddings,
                    .overlap = 0,
                    .wrap_bos_eos = !has_bos,
                });
                @memcpy(ctx_scores, all_probs.items[req.ctx_tok_start..req.ctx_tok_end]);
            } else {
                // Keep header + query suffix inside every sliding window so earlier >8K chunks
                // remain bidirectionally conditioned on the active query.
                const max_q = @max(@as(usize, 1), chunk_cap / 2);
                const q_eff: []const u32 = if (q_slice.tokens.len <= max_q)
                    q_slice.tokens
                else blk: {
                    const pe = @min(q_slice.resolvedEnd(), q_slice.tokens.len);
                    const ps = @min(q_slice.probe_start, pe);
                    if (pe > ps and pe - ps <= max_q) break :blk q_slice.tokens[ps..pe];
                    const tail_s = q_slice.tokens.len - max_q;
                    break :blk q_slice.tokens[tail_s..];
                };
                const hdr_keep: []const u32 = if (hdr_raw.len + q_eff.len + 4 <= chunk_cap) hdr_raw else &.{};
                const ctx_win_cap = chunk_cap - hdr_keep.len - q_eff.len;
                const overlap = @min(@as(usize, 1024), ctx_win_cap / 2);
                const stride = @max(@as(usize, 1), ctx_win_cap - overlap);

                var c_start: usize = 0;
                var kept_until: usize = 0;
                while (c_start < n_ctx) {
                    const c_end = @min(n_ctx, c_start + ctx_win_cap);
                    const c_len = c_end - c_start;
                    const win_len = hdr_keep.len + c_len + q_eff.len;

                    try combined.resize(allocator, win_len);
                    if (hdr_keep.len > 0) @memcpy(combined.items[0..hdr_keep.len], hdr_keep);
                    @memcpy(combined.items[hdr_keep.len..][0..c_len], ctx_tokens[c_start..c_end]);
                    if (q_eff.len > 0) @memcpy(combined.items[hdr_keep.len + c_len ..], q_eff);
                    try all_probs.resize(allocator, win_len);

                    _ = try self.scoreTokens(allocator, combined.items, all_probs.items, .{
                        .max_window = self.cfg.max_position_embeddings,
                        .overlap = 0,
                        .wrap_bos_eos = true,
                    });

                    const is_last = (c_end == n_ctx);
                    const keep_end: usize = if (is_last) n_ctx else blk: {
                        const next_start = @min(n_ctx - ctx_win_cap, c_start + stride);
                        break :blk (next_start + c_end) / 2;
                    };
                    if (keep_end > kept_until) {
                        const rel_s = kept_until - c_start;
                        const rel_e = keep_end - c_start;
                        @memcpy(ctx_scores[kept_until..keep_end], all_probs.items[hdr_keep.len + rel_s .. hdr_keep.len + rel_e]);
                        kept_until = keep_end;
                    }
                    if (is_last) break;
                    c_start = @min(n_ctx - ctx_win_cap, c_start + stride);
                }
            }

            q_scores[qi] = .{
                .token_scores = ctx_scores,
                .scores_are_probabilities = true,
            };
            done += 1;
        }

        return .{ .query_scores = q_scores };
    }
};

fn isSpecialId(tok: *const tokenizer_mod.BpeTokenizer, id: u32) bool {
    if (id < tok.id_is_special.len and tok.id_is_special[id]) return true;
    return false;
}

fn aggregateSpanScores(
    tok: *const tokenizer_mod.BpeTokenizer,
    tspans: []const tokenizer_mod.TokenSpan,
    probs: []const f32,
    start_idx: usize,
    byte_start: usize,
    byte_end: usize,
    agg: ItemAggregation,
) struct { score: f32, count: usize } {
    var sum: f64 = 0.0;
    var max_v: f32 = 0.0;
    var count: usize = 0;

    var j = start_idx;
    while (j < tspans.len and tspans[j].start < byte_end) : (j += 1) {
        const sp = tspans[j];
        if (sp.end <= byte_start) continue;
        if (sp.start == sp.end) continue; // zero-width synthetic token
        if (isSpecialId(tok, sp.id)) continue;
        const p = probs[j];
        if (!std.math.isFinite(p)) continue;
        if (count == 0 or p > max_v) max_v = p;
        sum += @as(f64, p);
        count += 1;
    }
    if (count == 0) return .{ .score = 0.0, .count = 0 };
    return .{
        .score = switch (agg) {
            .mean => @floatCast(sum / @as(f64, @floatFromInt(count))),
            .max => max_v,
        },
        .count = count,
    };
}

pub fn formatStencilScoresJson(
    allocator: std.mem.Allocator,
    model_name: []const u8,
    req: *const StencilRequest,
    res: *const StencilResult,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);

    try out.appendSlice(allocator, "{\"object\":\"stencil.spotlight\",\"model\":");
    try appendJsonStr(allocator, &out, model_name);
    const meta = try std.fmt.allocPrint(
        allocator,
        ",\"mode\":\"{s}\",\"aggregation\":\"{s}\",\"total_tokens\":{d},\"chunks_evaluated\":{d},\"results\":[",
        .{ @tagName(req.mode), @tagName(req.aggregation), res.total_tokens, res.chunks_evaluated },
    );
    defer allocator.free(meta);
    try out.appendSlice(allocator, meta);

    var num_buf: [128]u8 = undefined;
    for (res.scores, 0..) |it, i| {
        if (i > 0) try out.append(allocator, ',');
        const entry = try std.fmt.bufPrint(&num_buf, "{{\"index\":{d},\"score\":{d:.6},\"keep\":{},\"token_count\":{d}}}", .{
            it.index, it.score, it.keep, it.token_count,
        });
        try out.appendSlice(allocator, entry);
    }
    try out.appendSlice(allocator, "]}\n");
    return try out.toOwnedSlice(allocator);
}

fn appendJsonStr(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => try out.append(allocator, c),
        }
    }
    try out.append(allocator, '"');
}
