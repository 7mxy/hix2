const std = @import("std");
const abi = @import("abi");
const isa = @import("isa.zig");
const kernels_isa = @import("kernels_isa.zig");
const codebooks = kernels_isa.codebooks;
const pool_mod = @import("pool.zig");
const kir = @import("../quantizer/kir_compute.zig");
const hi2_v5 = @import("../loader/hi2_v5.zig");

pub const ThreadPool = pool_mod.ThreadPool;
pub const KernelVTable = isa.KernelVTable;
pub const HASH_MUL: u32 = 2654435761;
pub const SEED_COL: u32 = 0x12345678;
pub const SEED_ROW: u32 = 0x9E3779B9;

const ROW_GRAIN: usize = 32;
const FWHT_PARALLEL_THRESH_ELEMS: usize = 32768;

inline fn f16BitsToF32(b: u16) f32 {
    return @floatCast(@as(f16, @bitCast(b)));
}

inline fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn fwht128TilesF16(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    src_f16: [*]const u16,
    dst_f16: [*]u16,
    n: usize,
) void {
    std.debug.assert((n % 128) == 0);
    const n_tiles = n / 128;
    const Ctx = struct {
        vt: *const KernelVTable,
        src: [*]const u16,
        dst: [*]u16,
    };
    const work = struct {
        fn run(ctx: Ctx, t_start: usize, t_end: usize) void {
            var tile: [128]f32 = undefined;
            for (t_start..t_end) |t| {
                const off = t * 128;
                for (0..128) |j| tile[j] = f16BitsToF32(ctx.src[off + j]);
                ctx.vt.fwht128_f32(&tile, 1.0);
                for (0..128) |j| ctx.dst[off + j] = f32ToF16Bits(tile[j]);
            }
        }
    }.run;
    const ctx = Ctx{ .vt = vt, .src = src_f16, .dst = dst_f16 };
    if (n < FWHT_PARALLEL_THRESH_ELEMS) {
        work(ctx, 0, n_tiles);
    } else {
        pool.parallelFor(n_tiles, 16, ctx, work);
    }
}

fn fwht128QuantI8Tiles(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    src_f16: [*]const u16,
    dst_i8: [*]i8,
    dst_scales: [*]f32,
    n: usize,
) void {
    std.debug.assert((n % 128) == 0);
    const n_tiles = n / 128;
    const Ctx = struct {
        vt: *const KernelVTable,
        src: [*]const u16,
        dst_i8: [*]i8,
        dst_scales: [*]f32,
    };
    const work = struct {
        fn run(ctx: Ctx, t_start: usize, t_end: usize) void {
            var tile: [128]f32 = undefined;
            for (t_start..t_end) |t| {
                const off = t * 128;
                for (0..128) |j| tile[j] = f16BitsToF32(ctx.src[off + j]);
                ctx.vt.fwht128_f32(&tile, 1.0);
                var amax: f32 = 0.0;
                for (tile) |v| {
                    const av = @abs(v);
                    if (av > amax) amax = av;
                }
                ctx.dst_scales[t] = amax / 127.0;
                const inv: f32 = if (amax > 0.0) (127.0 / amax) else 0.0;
                for (0..128) |j| {
                    const qf = std.math.clamp(@round(tile[j] * inv), -127.0, 127.0);
                    ctx.dst_i8[off + j] = @intFromFloat(qf);
                }
            }
        }
    }.run;
    const ctx = Ctx{
        .vt = vt,
        .src = src_f16,
        .dst_i8 = dst_i8,
        .dst_scales = dst_scales,
    };
    if (n < FWHT_PARALLEL_THRESH_ELEMS) {
        work(ctx, 0, n_tiles);
    } else {
        pool.parallelFor(n_tiles, 16, ctx, work);
    }
}

/// Computes a RAM-resident dense FP16 cold MoE expert (`down(silu(gate(x)) * up(x))`).
/// `gate_up_w_f16` is `[2 * inter, hidden]`, `down_w_f16` is `[hidden, inter]`.
/// Requires `scratch_f16.len >= inter` and `scratch_f32.len >= 2 * inter`.
pub fn computeColdExpertDenseF16(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    x_f16: [*]const u16,
    gate_up_w_f16: [*]const u16,
    down_w_f16: [*]const u16,
    hidden: usize,
    inter: usize,
    out_f32: [*]f32,
    scratch_f16: []u16,
    scratch_f32: []f32,
) void {
    std.debug.assert(scratch_f16.len >= inter);
    std.debug.assert(scratch_f32.len >= 2 * inter);

    const GemmCtx = struct {
        vt: *const KernelVTable,
        x: [*]const u16,
        w: [*]const u16,
        out: [*]f32,
        k: usize,
        ldo: usize,
    };
    const gemm_work = struct {
        fn run(ctx: GemmCtx, n_start: usize, n_end: usize) void {
            ctx.vt.gemm_f16_row_range(ctx.x, ctx.w, null, ctx.out, 1, ctx.k, ctx.k, ctx.ldo, n_start, n_end);
        }
    }.run;

    pool.parallelFor(2 * inter, ROW_GRAIN, GemmCtx{
        .vt = vt,
        .x = x_f16,
        .w = gate_up_w_f16,
        .out = scratch_f32.ptr,
        .k = hidden,
        .ldo = 2 * inter,
    }, gemm_work);

    vt.swiglu_softcap_f16(scratch_f32.ptr, scratch_f32.ptr + inter, scratch_f16.ptr, inter, 0.0, 0.0);

    pool.parallelFor(hidden, ROW_GRAIN, GemmCtx{
        .vt = vt,
        .x = scratch_f16.ptr,
        .w = down_w_f16,
        .out = out_f32,
        .k = inter,
        .ldo = hidden,
    }, gemm_work);
}

/// Computes a RAM-resident HI2 v4.1 cold MoE expert using FWHT-128 + `hi2_v4_gemv_rows` + softcapped SwiGLU.
/// `hidden` and `inter` must be multiples of 128; `bpw` must be 2, 3, or 4.
/// Requires `scratch_f16.len >= @max(hidden, inter)` and `scratch_f32.len >= 2 * inter`.
pub fn computeColdExpertHi2V4(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    x_f16: [*]const u16,
    gate_up_packed_w: [*]const u8,
    gate_up_scales_f16: [*]const u16,
    gate_up_bpw: u32,
    down_packed_w: [*]const u8,
    down_scales_f16: [*]const u16,
    down_bpw: u32,
    hidden: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
    out_f32: [*]f32,
    scratch_f16: []u16,
    scratch_f32: []f32,
) void {
    std.debug.assert((hidden % 128) == 0 and (inter % 128) == 0);
    std.debug.assert(scratch_f16.len >= @max(hidden, inter));
    std.debug.assert(scratch_f32.len >= 2 * inter);

    fwht128TilesF16(pool, vt, x_f16, scratch_f16.ptr, hidden);

    const Hi2V4Ctx = struct {
        vt: *const KernelVTable,
        x: [*]const u16,
        w: [*]const u8,
        scales: [*]const u16,
        out: [*]f32,
        k: usize,
        bpw: u32,
    };
    const v4_work = struct {
        fn run(ctx: Hi2V4Ctx, r_start: usize, r_end: usize) void {
            ctx.vt.hi2_v4_gemv_rows(ctx.x, ctx.w, ctx.scales, ctx.out, ctx.k, ctx.bpw, r_start, r_end);
        }
    }.run;

    pool.parallelFor(2 * inter, ROW_GRAIN, Hi2V4Ctx{
        .vt = vt,
        .x = scratch_f16.ptr,
        .w = gate_up_packed_w,
        .scales = gate_up_scales_f16,
        .out = scratch_f32.ptr,
        .k = hidden,
        .bpw = gate_up_bpw,
    }, v4_work);

    vt.swiglu_softcap_f16(scratch_f32.ptr, scratch_f32.ptr + inter, scratch_f16.ptr, inter, gate_cap, up_cap);
    fwht128TilesF16(pool, vt, scratch_f16.ptr, scratch_f16.ptr, inter);

    pool.parallelFor(hidden, ROW_GRAIN, Hi2V4Ctx{
        .vt = vt,
        .x = scratch_f16.ptr,
        .w = down_packed_w,
        .scales = down_scales_f16,
        .out = out_f32,
        .k = inter,
        .bpw = down_bpw,
    }, v4_work);
}

/// Computes a RAM-resident HI2 v5.0 cold MoE expert using FWHT-128 + per-128 symmetric int8
/// activation quantization + `hi2_v5_gemv_i8_rows` + softcapped SwiGLU.
/// `hidden` and `inter` must be multiples of 128; weights are 4-bit HI2 v5.0 byte-lane-interleaved.
/// Requires `scratch_f16.len >= inter`, `scratch_i8.len >= @max(hidden, inter)`,
/// and `scratch_f32.len >= 2 * inter + @max(hidden, inter) / 128`.
pub fn computeColdExpertHi2V5(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    x_f16: [*]const u16,
    gate_up_packed_w: [*]const u8,
    gate_up_scales_f16: [*]const u16,
    down_packed_w: [*]const u8,
    down_scales_f16: [*]const u16,
    hidden: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
    out_f32: [*]f32,
    scratch_f16: []u16,
    scratch_f32: []f32,
    scratch_i8: []i8,
) void {
    std.debug.assert((hidden % 128) == 0 and (inter % 128) == 0);
    std.debug.assert(scratch_f16.len >= inter);
    std.debug.assert(scratch_i8.len >= @max(hidden, inter));
    std.debug.assert(scratch_f32.len >= 2 * inter + @max(hidden, inter) / 128);

    const x_scales = scratch_f32.ptr + 2 * inter;
    fwht128QuantI8Tiles(pool, vt, x_f16, scratch_i8.ptr, x_scales, hidden);

    const Hi2V5Ctx = struct {
        vt: *const KernelVTable,
        x_i8: [*]const i8,
        x_scales: [*]const f32,
        w: [*]const u8,
        w_scales: [*]const u16,
        out: [*]f32,
        k: usize,
    };
    const v5_work = struct {
        fn run(ctx: Hi2V5Ctx, r_start: usize, r_end: usize) void {
            ctx.vt.hi2_v5_gemv_i8_rows(ctx.x_i8, ctx.x_scales, ctx.w, ctx.w_scales, ctx.out, ctx.k, r_start, r_end);
        }
    }.run;

    pool.parallelFor(2 * inter, ROW_GRAIN, Hi2V5Ctx{
        .vt = vt,
        .x_i8 = scratch_i8.ptr,
        .x_scales = x_scales,
        .w = gate_up_packed_w,
        .w_scales = gate_up_scales_f16,
        .out = scratch_f32.ptr,
        .k = hidden,
    }, v5_work);

    vt.swiglu_softcap_f16(scratch_f32.ptr, scratch_f32.ptr + inter, scratch_f16.ptr, inter, gate_cap, up_cap);
    fwht128QuantI8Tiles(pool, vt, scratch_f16.ptr, scratch_i8.ptr, x_scales, inter);

    pool.parallelFor(hidden, ROW_GRAIN, Hi2V5Ctx{
        .vt = vt,
        .x_i8 = scratch_i8.ptr,
        .x_scales = x_scales,
        .w = down_packed_w,
        .w_scales = down_scales_f16,
        .out = out_f32,
        .k = inter,
    }, v5_work);
}

pub const ColdKFirstExpertSpec = struct {
    d13: abi.Hix2Hi2V5Desc,
    d2: abi.Hix2Hi2V5Desc,
};

pub const ColdKFirstWorkspace = struct {
    allocator: std.mem.Allocator,
    max_cold: usize,
    hidden: usize,
    inter: usize,
    x13_i8: []i8,
    x13_sc: []f32,
    tmp_f32: []f32,
    gu_f32: []f32,
    act_f16: []u16,
    x2_i8: []i8,
    x2_sc: []f32,

    pub fn init(allocator: std.mem.Allocator, max_cold: usize, hidden: usize, inter: usize) !ColdKFirstWorkspace {
        const cap_cold = @max(max_cold, 1);
        const x13_i8 = try allocator.alloc(i8, cap_cold * hidden);
        errdefer allocator.free(x13_i8);
        const x13_sc = try allocator.alloc(f32, cap_cold);
        errdefer allocator.free(x13_sc);
        const tmp_f32 = try allocator.alloc(f32, @max(hidden, inter));
        errdefer allocator.free(tmp_f32);
        const gu_f32 = try allocator.alloc(f32, cap_cold * 2 * inter);
        errdefer allocator.free(gu_f32);
        const act_f16 = try allocator.alloc(u16, inter);
        errdefer allocator.free(act_f16);
        const x2_i8 = try allocator.alloc(i8, cap_cold * inter);
        errdefer allocator.free(x2_i8);
        const x2_sc = try allocator.alloc(f32, cap_cold);
        return .{
            .allocator = allocator,
            .max_cold = max_cold,
            .hidden = hidden,
            .inter = inter,
            .x13_i8 = x13_i8,
            .x13_sc = x13_sc,
            .tmp_f32 = tmp_f32,
            .gu_f32 = gu_f32,
            .act_f16 = act_f16,
            .x2_i8 = x2_i8,
            .x2_sc = x2_sc,
        };
    }

    pub fn deinit(self: *ColdKFirstWorkspace) void {
        self.allocator.free(self.x2_sc);
        self.allocator.free(self.x2_i8);
        self.allocator.free(self.act_f16);
        self.allocator.free(self.gu_f32);
        self.allocator.free(self.tmp_f32);
        self.allocator.free(self.x13_sc);
        self.allocator.free(self.x13_i8);
    }
};

/// Applies optional inverse-column scale, HIX2-KIR column sign (`kir.colSign`),
/// normalized FWHT (`vt.fwht128_f32` + cross-tile butterfly when `rot_in > 128`),
/// and symmetric whole-row int8 quantization matching `hix2_v5_fwht_quant_rot128_fast`.
pub fn rotFwhtQuantI8Global(
    vt: *const KernelVTable,
    src_f16: [*]const u16,
    inv_col_scale: ?[*]const u16,
    n: usize,
    rot_in: u16,
    col_off: u32,
    col_seed: u32,
    dst_i8: [*]i8,
    tmp_f32: []f32,
) f32 {
    std.debug.assert((n % 128) == 0 and tmp_f32.len >= n);
    const n_tiles = n / 128;

    for (0..n) |i| {
        var v = f16BitsToF32(src_f16[i]);
        if (inv_col_scale) |ics| {
            v *= f16BitsToF32(ics[i]);
        }
        tmp_f32[i] = v * kir.colSign(col_seed, col_off +% @as(u32, @intCast(i)));
    }

    for (0..n_tiles) |t| {
        vt.fwht128_f32(tmp_f32.ptr + t * 128, 1.0);
    }
    if (rot_in == 256 or rot_in == 512) {
        const tiles_per_rot: usize = @as(usize, rot_in) / 128;
        const norm: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(tiles_per_rot)));
        var g: usize = 0;
        while (g + tiles_per_rot <= n_tiles) : (g += tiles_per_rot) {
            var span: usize = 128;
            while (span < rot_in) : (span *= 2) {
                var base: usize = g * 128;
                const end = (g + tiles_per_rot) * 128;
                while (base < end) : (base += span * 2) {
                    for (0..span) |j| {
                        const a = tmp_f32[base + j];
                        const b = tmp_f32[base + span + j];
                        tmp_f32[base + j] = a + b;
                        tmp_f32[base + span + j] = a - b;
                    }
                }
            }
            for (tmp_f32[g * 128 .. (g + tiles_per_rot) * 128]) |*v| v.* *= norm;
        }
    }

    var amax: f32 = 0.0;
    for (tmp_f32[0..n]) |v| {
        const av = @abs(v);
        if (av > amax) amax = av;
    }
    const scale = amax / kir.I8_MAX;
    const inv: f32 = if (amax > 0.0) kir.I8_MAX / amax else 0.0;
    for (0..n) |i| {
        const s = tmp_f32[i] * inv;
        const r = if (@abs(s) >= 8388608.0) s else blk: {
            const c: f32 = if (s >= 0.0) 8388608.0 else -8388608.0;
            break :blk (s + c) - c;
        };
        dst_i8[i] = @intFromFloat(std.math.clamp(r, -127.0, 127.0));
    }
    return scale;
}

/// Evaluates `specs.len` RAM-resident HI2 v5.0 K-first cold MoE experts in parallel across
/// `pool` worker threads, writing `[specs.len, hidden]` FP16 results to `out_f16`.
/// Quantizes `x_f16` once (shared across all cold experts) and executes all blocks in
/// 2 parallel barriers (`w13`, then `w2`).
pub fn computeColdExpertsHi2V5KFirst(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    x_f16: [*]const u16,
    specs: []const ColdKFirstExpertSpec,
    ws: *ColdKFirstWorkspace,
    out_f16: [*]u16,
) void {
    const n_cold = specs.len;
    if (n_cold == 0) return;
    std.debug.assert(n_cold <= ws.max_cold);
    const hidden = ws.hidden;
    const inter = ws.inter;

    const d13_0 = specs[0].d13;
    const ics13_0: ?[*]const u16 = if (d13_0.inv_col_scale_va != 0) @ptrFromInt(d13_0.inv_col_scale_va) else null;
    ws.x13_sc[0] = rotFwhtQuantI8Global(
        vt,
        x_f16,
        ics13_0,
        hidden,
        d13_0.rot_in,
        d13_0.col_off,
        kir.SEED_COL,
        ws.x13_i8.ptr,
        ws.tmp_f32,
    );
    var x13_slot_idx: [16]usize = @splat(0);
    for (1..n_cold) |ci| {
        const d13_i = specs[ci].d13;
        if (d13_i.inv_col_scale_va == d13_0.inv_col_scale_va and
            d13_i.col_off == d13_0.col_off and
            d13_i.rot_in == d13_0.rot_in)
        {
            x13_slot_idx[ci] = 0;
        } else {
            const ics_i: ?[*]const u16 = if (d13_i.inv_col_scale_va != 0) @ptrFromInt(d13_i.inv_col_scale_va) else null;
            ws.x13_sc[ci] = rotFwhtQuantI8Global(
                vt,
                x_f16,
                ics_i,
                hidden,
                d13_i.rot_in,
                d13_i.col_off,
                kir.SEED_COL,
                ws.x13_i8.ptr + ci * hidden,
                ws.tmp_f32,
            );
            x13_slot_idx[ci] = ci;
        }
    }

    const blks13: usize = (2 * inter + 63) / 64;
    const Ctx13 = struct {
        vt: *const KernelVTable,
        x_i8_base: [*]const i8,
        x_sc: []const f32,
        x_idx: []const usize,
        specs: []const ColdKFirstExpertSpec,
        gu_f32: [*]f32,
        blks_per_exp: usize,
        r_total: usize,
        k_cols: usize,
    };
    const work13 = struct {
        fn run(ctx: Ctx13, start: usize, end: usize) void {
            var pos = start;
            while (pos < end) {
                const ci = pos / ctx.blks_per_exp;
                const b_lo = pos % ctx.blks_per_exp;
                const b_hi = @min(ctx.blks_per_exp, b_lo + (end - pos));
                const d = &ctx.specs[ci].d13;
                const xi = ctx.x_idx[ci];
                ctx.vt.hi2_v5_kfirst_gemv_i8_rows(
                    ctx.x_i8_base + xi * ctx.k_cols,
                    ctx.x_sc[xi],
                    @ptrFromInt(d.codes_va),
                    @ptrFromInt(d.block_off_va),
                    @ptrFromInt(d.block_nbits_va),
                    @ptrFromInt(d.row_scale_va),
                    &d.cb4_i8,
                    d.cb3_i8_pos,
                    d.cb3_i8_neg,
                    d.cb2_i8,
                    ctx.gu_f32 + ci * ctx.r_total,
                    null,
                    ctx.r_total,
                    ctx.k_cols,
                    b_lo,
                    b_hi,
                );
                pos += (b_hi - b_lo);
            }
        }
    }.run;
    pool.parallelFor(n_cold * blks13, 2, Ctx13{
        .vt = vt,
        .x_i8_base = ws.x13_i8.ptr,
        .x_sc = ws.x13_sc[0..n_cold],
        .x_idx = x13_slot_idx[0..n_cold],
        .specs = specs,
        .gu_f32 = ws.gu_f32.ptr,
        .blks_per_exp = blks13,
        .r_total = 2 * inter,
        .k_cols = hidden,
    }, work13);

    for (0..n_cold) |ci| {
        const gu_p = ws.gu_f32.ptr + ci * 2 * inter;
        for (0..2 * inter) |gi| {
            gu_p[gi] = f16BitsToF32(f32ToF16Bits(gu_p[gi]));
        }
        vt.swiglu_softcap_f16(gu_p, gu_p + inter, ws.act_f16.ptr, inter, 0.0, 0.0);
        const d2 = specs[ci].d2;
        const ics2: ?[*]const u16 = if (d2.inv_col_scale_va != 0) @ptrFromInt(d2.inv_col_scale_va) else null;
        ws.x2_sc[ci] = rotFwhtQuantI8Global(
            vt,
            ws.act_f16.ptr,
            ics2,
            inter,
            d2.rot_in,
            d2.col_off,
            kir.SEED_COL,
            ws.x2_i8.ptr + ci * inter,
            ws.tmp_f32,
        );
    }

    const blks2: usize = (hidden + 63) / 64;
    const Ctx2 = struct {
        vt: *const KernelVTable,
        x_i8_base: [*]const i8,
        x_sc: []const f32,
        specs: []const ColdKFirstExpertSpec,
        out_f16: [*]u16,
        blks_per_exp: usize,
        r_total: usize,
        k_cols: usize,
    };
    const work2 = struct {
        fn run(ctx: Ctx2, start: usize, end: usize) void {
            var pos = start;
            while (pos < end) {
                const ci = pos / ctx.blks_per_exp;
                const b_lo = pos % ctx.blks_per_exp;
                const b_hi = @min(ctx.blks_per_exp, b_lo + (end - pos));
                const d = &ctx.specs[ci].d2;
                ctx.vt.hi2_v5_kfirst_gemv_i8_rows(
                    ctx.x_i8_base + ci * ctx.k_cols,
                    ctx.x_sc[ci],
                    @ptrFromInt(d.codes_va),
                    @ptrFromInt(d.block_off_va),
                    @ptrFromInt(d.block_nbits_va),
                    @ptrFromInt(d.row_scale_va),
                    &d.cb4_i8,
                    d.cb3_i8_pos,
                    d.cb3_i8_neg,
                    d.cb2_i8,
                    null,
                    ctx.out_f16 + ci * ctx.r_total,
                    ctx.r_total,
                    ctx.k_cols,
                    b_lo,
                    b_hi,
                );
                pos += (b_hi - b_lo);
            }
        }
    }.run;
    pool.parallelFor(n_cold * blks2, 2, Ctx2{
        .vt = vt,
        .x_i8_base = ws.x2_i8.ptr,
        .x_sc = ws.x2_sc[0..n_cold],
        .specs = specs,
        .out_f16 = out_f16,
        .blks_per_exp = blks2,
        .r_total = hidden,
        .k_cols = inter,
    }, work2);
}

// ---------------------------------------------------------------------------
// Host Unit Tests (W=4 vs W=8 vs W=16 & FP64 Reference Oracle)
// ---------------------------------------------------------------------------

fn xs32(state: *u32) u32 {
    var s = state.*;
    if (s == 0) s = 1;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    state.* = s;
    return s;
}

fn f16BitsToF64(b: u16) f64 {
    return @floatCast(@as(f16, @bitCast(b)));
}

fn f64ToF16Bits(v: f64) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn fwht128InplaceF64(tile: *[128]f64) void {
    const inv_sqrt128: f64 = 1.0 / @sqrt(128.0);
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            for (0..step) |k| {
                const a = tile[i + k];
                const b = tile[i + k + step];
                tile[i + k] = a + b;
                tile[i + k + step] = a - b;
            }
        }
    }
    for (tile) |*v| v.* *= inv_sqrt128;
}

fn swigluSoftcapF64(g_in: f64, u_in: f64, gate_cap: f64, up_cap: f64) f64 {
    const g = if (gate_cap > 0.0) std.math.tanh(g_in / gate_cap) * gate_cap else g_in;
    const u = if (up_cap > 0.0) std.math.tanh(u_in / up_cap) * up_cap else u_in;
    return (g / (1.0 + @exp(-g))) * u;
}

fn packV4CodesToBytes(codes: []const u8, bpw: u32, out_bytes: []u8) void {
    @memset(out_bytes, 0);
    switch (bpw) {
        2 => {
            for (0..(codes.len / 16)) |wi| {
                var w: u32 = 0;
                for (0..16) |i| w |= @as(u32, codes[wi * 16 + i]) << @intCast(2 * i);
                std.mem.writeInt(u32, out_bytes[wi * 4 ..][0..4], w, .little);
            }
        },
        4 => {
            for (0..(codes.len / 8)) |wi| {
                var w: u32 = 0;
                for (0..8) |i| w |= @as(u32, codes[wi * 8 + i]) << @intCast(4 * i);
                std.mem.writeInt(u32, out_bytes[wi * 4 ..][0..4], w, .little);
            }
        },
        3 => {
            for (0..(codes.len / 32)) |g| {
                const base = g * 32;
                var w0: u32 = 0;
                var w1: u32 = 0;
                var w2: u32 = 0;
                for (0..32) |i| {
                    const c = codes[base + i];
                    const neg = c < 4;
                    const sign: u32 = if (neg) 1 else 0;
                    const mag: u32 = if (neg) @as(u32, 3 - c) else @as(u32, c - 4);
                    if (i < 16) {
                        w0 |= mag << @intCast(2 * i);
                    } else {
                        w1 |= mag << @intCast(2 * (i - 16));
                    }
                    w2 |= sign << @intCast(i);
                }
                std.mem.writeInt(u32, out_bytes[g * 12 + 0 ..][0..4], w0, .little);
                std.mem.writeInt(u32, out_bytes[g * 12 + 4 ..][0..4], w1, .little);
                std.mem.writeInt(u32, out_bytes[g * 12 + 8 ..][0..4], w2, .little);
            }
        },
        else => unreachable,
    }
}

fn packV5I4CodesToBytes(codes: []const u8, out_bytes: []u8) void {
    for (0..(codes.len / 8)) |g| {
        const base = g * 8;
        var w: u32 = 0;
        for (0..4) |b| {
            const c0 = codes[base + b];
            const c1 = codes[base + 4 + b];
            const byte_val: u32 = @as(u32, c0) | (@as(u32, c1) << 4);
            w |= byte_val << @intCast(b * 8);
        }
        std.mem.writeInt(u32, out_bytes[g * 4 ..][0..4], w, .little);
    }
}

/// Rademacher sign PRNG matching `hix2_rademacher_sign(seed, idx)` in HIP kernels.
pub inline fn colSign(seed: u32, idx: u32) f32 {
    const h = (seed ^ idx) *% HASH_MUL;
    return if ((h >> 31) != 0) -1.0 else 1.0;
}

/// Applies normalized FWHT of width `rot_n in {128, 256, 512}` in-place on `buf`.
pub fn fwhtBlockInplace(vt: *const KernelVTable, buf: [*]f32, n: usize, rot_n: u16) void {
    std.debug.assert(rot_n == 128 or rot_n == 256 or rot_n == 512);
    std.debug.assert((n % rot_n) == 0);
    if (rot_n == 128) {
        var off: usize = 0;
        while (off < n) : (off += 128) {
            // `fwht128_f32` multiplies by `scale * (1 / sqrt(128))`.
            vt.fwht128_f32(buf + off, 1.0);
        }
        return;
    }
    const outer_scale: f32 = if (rot_n == 256) @as(f32, 0.7071067811865475) else @as(f32, 0.5);
    var off: usize = 0;
    while (off < n) : (off += rot_n) {
        var sub: usize = 0;
        while (sub < rot_n) : (sub += 128) {
            vt.fwht128_f32(buf + off + sub, 1.0);
        }
        for (0..128) |j| {
            const a = buf[off + j];
            const b = buf[off + 128 + j];
            buf[off + j] = a + b;
            buf[off + 128 + j] = a - b;
        }
        if (rot_n == 512) {
            for (0..128) |j| {
                const a = buf[off + 256 + j];
                const b = buf[off + 384 + j];
                buf[off + 256 + j] = a + b;
                buf[off + 384 + j] = a - b;
            }
            for (0..256) |j| {
                const a = buf[off + j];
                const b = buf[off + 256 + j];
                buf[off + j] = (a + b) * outer_scale;
                buf[off + 256 + j] = (a - b) * outer_scale;
            }
        } else {
            for (0..256) |j| buf[off + j] *= outer_scale;
        }
    }
}

/// Sign-flips, rotates (`rot_in in {128, 256, 512}`), and quantizes `buf` into global-scaled `dst_i8`.
pub fn fwhtRotInBufferQuantI8(
    vt: *const KernelVTable,
    buf: []f32,
    inv_col_scale: ?[*]const u16,
    col_seed: u32,
    col_off: u32,
    rot_in: u16,
    dst_i8: [*]i8,
) f32 {
    const k = buf.len;
    for (0..k) |c| {
        var v = buf[c];
        if (inv_col_scale) |ics| v *= f16BitsToF32(ics[c]);
        buf[c] = v * colSign(col_seed, col_off + @as(u32, @intCast(c)));
    }
    fwhtBlockInplace(vt, buf.ptr, k, rot_in);
    var amax: f32 = 0.0;
    for (buf) |v| amax = @max(amax, @abs(v));
    const sc = amax / 127.0;
    const inv: f32 = if (amax > 0.0) (127.0 / amax) else 0.0;
    for (buf, 0..) |v, c| {
        dst_i8[c] = @intFromFloat(std.math.clamp(@round(v * inv), -127.0, 127.0));
    }
    return sc;
}

/// Converts f16 input row `[k]`, rotates with `(col_seed, col_off, rot_in)` and quantizes to `dst_i8`.
pub fn rotFwhtQuantF16ToI8Global(
    vt: *const KernelVTable,
    src_f16: [*]const u16,
    tmp_f32: []f32,
    inv_col_scale: ?[*]const u16,
    col_seed: u32,
    col_off: u32,
    rot_in: u16,
    dst_i8: [*]i8,
) f32 {
    for (0..tmp_f32.len) |c| tmp_f32[c] = f16BitsToF32(src_f16[c]);
    return fwhtRotInBufferQuantI8(vt, tmp_f32, inv_col_scale, col_seed, col_off, rot_in, dst_i8);
}

/// Unrotates (`rot_out == 128` + `row_seed`), optionally applies `row_scale`, and writes f16/f32.
pub fn unrotOutAndScale(
    vt: *const KernelVTable,
    buf_f32: []f32,
    row_scale: ?[*]const f32,
    row_seed: u32,
    row_off: u32,
    rot_out: u16,
    apply_rs: bool,
    out_f16: ?[*]u16,
) void {
    const n = buf_f32.len;
    if (rot_out > 1) {
        fwhtBlockInplace(vt, buf_f32.ptr, n, rot_out);
        for (0..n) |c| {
            buf_f32[c] *= colSign(row_seed, row_off + @as(u32, @intCast(c)));
        }
    }
    if (!apply_rs) {
        if (row_scale) |rs| {
            for (0..n) |c| buf_f32[c] *= rs[c];
        }
    }
    if (out_f16) |dst| {
        for (0..n) |c| dst[c] = f32ToF16Bits(buf_f32[c]);
    }
}

pub const Hi2V5KFirstExpertJob = struct {
    w13_codes: [*]const u32,
    w13_block_off: [*]const u32,
    w13_block_nbits: [*]const u8,
    w13_row_scale: [*]const f32,
    w13_inv_col_scale: ?[*]const u16,
    w13_cb2_i8: u32,
    w13_cb3_pos_i8: u32,
    w13_cb3_neg_i8: u32,
    w13_cb4_i8: [4]u32,
    w13_rot_in: u16,
    w13_rot_out: u16,
    w13_col_off: u32,
    w13_row_off: u32,
    w13_col_seed: u32 = SEED_COL,
    w13_row_seed: u32 = SEED_ROW,

    w2_codes: [*]const u32,
    w2_block_off: [*]const u32,
    w2_block_nbits: [*]const u8,
    w2_row_scale: [*]const f32,
    w2_inv_col_scale: ?[*]const u16,
    w2_cb2_i8: u32,
    w2_cb3_pos_i8: u32,
    w2_cb3_neg_i8: u32,
    w2_cb4_i8: [4]u32,
    w2_rot_in: u16,
    w2_rot_out: u16,
    w2_col_off: u32,
    w2_row_off: u32,
    w2_col_seed: u32 = SEED_COL,
    w2_row_seed: u32 = SEED_ROW,

    row_off_gate: u32,
    row_off_up: u32,
    token_idx: u32 = 0,
};

pub const Hi2V6ExpertJob = struct {
    w13_codes: [*]const u32,
    w13_tile_off: ?[*]const u32,
    w13_tile_cid: ?[*]const u8,
    w13_row_scale: [*]const f32,
    w13_blk_scale: ?[*]const u16,
    w13_cb3_a_words: [2]u32,
    w13_cb3_b_words: [2]u32,
    w13_uniform_cid: i32,
    w13_n_words: u32,
    w13_rot_in: u16,
    w13_rot_out: u16,
    w13_flags: u32,
    w13_col_off: u32,
    w13_row_off: u32,
    w13_col_seed: u32,
    w13_row_seed: u32,
    w13_blk_k: u32,

    w2_codes: [*]const u32,
    w2_tile_off: ?[*]const u32,
    w2_tile_cid: ?[*]const u8,
    w2_row_scale: [*]const f32,
    w2_blk_scale: ?[*]const u16,
    w2_cb3_a_words: [2]u32,
    w2_cb3_b_words: [2]u32,
    w2_uniform_cid: i32,
    w2_n_words: u32,
    w2_rot_in: u16,
    w2_rot_out: u16,
    w2_flags: u32,
    w2_col_off: u32,
    w2_row_off: u32,
    w2_col_seed: u32,
    w2_row_seed: u32,
    w2_blk_k: u32,

    row_off_gate: u32,
    row_off_up: u32,
    token_idx: u32 = 0,
};

pub const Hi2V4ExpertJob = struct {
    w13_packed: [*]const u8,
    w13_scales: [*]const u16,
    w2_packed: [*]const u8,
    w2_scales: [*]const u16,
    bpw13: u32 = 4,
    bpw2: u32 = 4,
    gate_cap: f32 = 0.0,
    up_cap: f32 = 0.0,
    token_idx: u32 = 0,
};

/// Pre-allocated scratch buffers shared across layers so hot-path cold expert evaluation never allocates.
pub const CpuTailWorkspace = struct {
    allocator: std.mem.Allocator,
    max_pairs: usize,
    hidden: usize,
    inter: usize,
    x_i8: []i8,
    x_sc: []f32,
    gu_f32: []f32,
    act_i8: []i8,
    act_sc: []f32,
    out_f32: []f32,
    tmp_f32: []f32,

    pub fn init(allocator: std.mem.Allocator, max_m: usize, max_pairs: usize, hidden: usize, inter: usize) !CpuTailWorkspace {
        const eff_slots = @max(max_m, max_pairs);
        const x_i8 = try allocator.alloc(i8, eff_slots * hidden);
        errdefer allocator.free(x_i8);
        const x_sc = try allocator.alloc(f32, eff_slots);
        errdefer allocator.free(x_sc);
        const gu_f32 = try allocator.alloc(f32, max_pairs * 2 * inter);
        errdefer allocator.free(gu_f32);
        const act_i8 = try allocator.alloc(i8, max_pairs * inter);
        errdefer allocator.free(act_i8);
        const act_sc = try allocator.alloc(f32, max_pairs);
        errdefer allocator.free(act_sc);
        const out_f32 = try allocator.alloc(f32, max_pairs * hidden);
        errdefer allocator.free(out_f32);
        const tmp_f32 = try allocator.alloc(f32, eff_slots * @max(hidden, inter));
        return .{
            .allocator = allocator,
            .max_pairs = max_pairs,
            .hidden = hidden,
            .inter = inter,
            .x_i8 = x_i8,
            .x_sc = x_sc,
            .gu_f32 = gu_f32,
            .act_i8 = act_i8,
            .act_sc = act_sc,
            .out_f32 = out_f32,
            .tmp_f32 = tmp_f32,
        };
    }

    pub fn deinit(self: *CpuTailWorkspace) void {
        self.allocator.free(self.x_i8);
        self.allocator.free(self.x_sc);
        self.allocator.free(self.gu_f32);
        self.allocator.free(self.act_i8);
        self.allocator.free(self.act_sc);
        self.allocator.free(self.out_f32);
        self.allocator.free(self.tmp_f32);
        self.* = undefined;
    }
};

fn computeSwigluActTile(
    vt: *const KernelVTable,
    gu_row: []f32,
    w13_rs: ?[*]const f32,
    w13_rot_out: u16,
    w13_apply_rs: bool,
    w13_row_seed: u32,
    row_off_gate: u32,
    row_off_up: u32,
    w2_ics: ?[*]const u16,
    w2_col_seed: u32,
    w2_col_off: u32,
    w2_rot_in: u16,
    inter: usize,
    tmp_act: []f32,
    dst_i8: [*]i8,
) f32 {
    const gate = gu_row[0..inter];
    const up = gu_row[inter .. 2 * inter];
    if (w13_rot_out > 1) {
        fwhtBlockInplace(vt, gate.ptr, inter, w13_rot_out);
        fwhtBlockInplace(vt, up.ptr, inter, w13_rot_out);
        for (0..inter) |c| {
            gate[c] *= colSign(w13_row_seed, row_off_gate + @as(u32, @intCast(c)));
            up[c] *= colSign(w13_row_seed, row_off_up + @as(u32, @intCast(c)));
        }
    }
    if (!w13_apply_rs) {
        if (w13_rs) |rs| {
            for (0..inter) |c| {
                gate[c] *= rs[c];
                up[c] *= rs[inter + c];
            }
        }
    }
    for (0..inter) |c| {
        const gf = f16BitsToF32(f32ToF16Bits(gate[c]));
        const uf = f16BitsToF32(f32ToF16Bits(up[c]));
        const sig = 1.0 / (1.0 + @exp(-gf));
        tmp_act[c] = f16BitsToF32(f32ToF16Bits((gf * sig) * uf));
    }
    return fwhtRotInBufferQuantI8(vt, tmp_act[0..inter], w2_ics, w2_col_seed, w2_col_off, w2_rot_in, dst_i8);
}

/// Evaluates a batch of HI2 v5.0 K-first cold experts concurrently across `pool` workers.
pub fn computeColdExpertsHi2V5KFirstBatch(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    ws: *CpuTailWorkspace,
    x_f16: [*]const u16,
    x_stride: usize,
    jobs: []const Hi2V5KFirstExpertJob,
    out_f16: [*]u16,
    out_stride: usize,
    hidden: usize,
    inter: usize,
) void {
    const n_jobs = jobs.len;
    if (n_jobs == 0) return;
    std.debug.assert(n_jobs <= ws.max_pairs and hidden <= ws.hidden and inter <= ws.inter);

    const PrepCtx = struct {
        vt: *const KernelVTable,
        x_f16: [*]const u16,
        x_stride: usize,
        jobs: []const Hi2V5KFirstExpertJob,
        ws: *CpuTailWorkspace,
        hidden: usize,
    };
    pool.parallelFor(n_jobs, 1, PrepCtx{
        .vt = vt,
        .x_f16 = x_f16,
        .x_stride = x_stride,
        .jobs = jobs,
        .ws = ws,
        .hidden = hidden,
    }, struct {
        fn run(ctx: PrepCtx, lo: usize, hi: usize) void {
            for (lo..hi) |p| {
                const j = ctx.jobs[p];
                const tmp = ctx.ws.tmp_f32[p * ctx.hidden ..][0..ctx.hidden];
                ctx.ws.x_sc[p] = rotFwhtQuantF16ToI8Global(
                    ctx.vt,
                    ctx.x_f16 + @as(usize, j.token_idx) * ctx.x_stride,
                    tmp,
                    j.w13_inv_col_scale,
                    j.w13_col_seed,
                    j.w13_col_off,
                    j.w13_rot_in,
                    ctx.ws.x_i8.ptr + p * ctx.hidden,
                );
            }
        }
    }.run);

    const w13_rows = 2 * inter;
    const w13_grps = (w13_rows + 63) / 64;
    const W13Ctx = struct {
        vt: *const KernelVTable,
        jobs: []const Hi2V5KFirstExpertJob,
        ws: *CpuTailWorkspace,
        hidden: usize,
        w13_rows: usize,
        w13_grps: usize,
    };
    pool.parallelFor(n_jobs * w13_grps, 1, W13Ctx{
        .vt = vt,
        .jobs = jobs,
        .ws = ws,
        .hidden = hidden,
        .w13_rows = w13_rows,
        .w13_grps = w13_grps,
    }, struct {
        fn run(ctx: W13Ctx, lo: usize, hi: usize) void {
            for (lo..hi) |item| {
                const p = item / ctx.w13_grps;
                const g = item - p * ctx.w13_grps;
                const j = ctx.jobs[p];
                const r0 = g * 64;
                const r1 = @min(ctx.w13_rows, r0 + 64);
                const gargs = codebooks.Hi2V5KFirstGemvArgs{
                    .x_i8 = ctx.ws.x_i8.ptr + p * ctx.hidden,
                    .x_scale = ctx.ws.x_sc[p],
                    .cb2_i8 = j.w13_cb2_i8,
                    .cb3_pos_i8 = j.w13_cb3_pos_i8,
                    .cb3_neg_i8 = j.w13_cb3_neg_i8,
                    .cb4_i8 = j.w13_cb4_i8,
                    .codes = j.w13_codes,
                    .block_off = j.w13_block_off,
                    .block_nbits = j.w13_block_nbits,
                    .row_scale = j.w13_row_scale,
                    .out_f32 = ctx.ws.gu_f32.ptr + p * ctx.w13_rows,
                    .r_total = @intCast(ctx.w13_rows),
                    .k_cols = @intCast(ctx.hidden),
                };
                ctx.vt.hi2_v5_kfirst_row_gemv_i8_rows(&gargs, r0, r1);
            }
        }
    }.run);

    const SwiCtx = struct {
        vt: *const KernelVTable,
        jobs: []const Hi2V5KFirstExpertJob,
        ws: *CpuTailWorkspace,
        inter: usize,
        w13_rows: usize,
    };
    pool.parallelFor(n_jobs, 1, SwiCtx{
        .vt = vt,
        .jobs = jobs,
        .ws = ws,
        .inter = inter,
        .w13_rows = w13_rows,
    }, struct {
        fn run(ctx: SwiCtx, lo: usize, hi: usize) void {
            for (lo..hi) |p| {
                const j = ctx.jobs[p];
                ctx.ws.act_sc[p] = computeSwigluActTile(
                    ctx.vt,
                    ctx.ws.gu_f32[p * ctx.w13_rows ..][0..ctx.w13_rows],
                    null,
                    j.w13_rot_out,
                    true,
                    j.w13_row_seed,
                    j.row_off_gate,
                    j.row_off_up,
                    j.w2_inv_col_scale,
                    j.w2_col_seed,
                    j.w2_col_off,
                    j.w2_rot_in,
                    ctx.inter,
                    ctx.ws.tmp_f32[p * ctx.inter ..][0..ctx.inter],
                    ctx.ws.act_i8.ptr + p * ctx.inter,
                );
            }
        }
    }.run);

    const w2_grps = (hidden + 63) / 64;
    const W2Ctx = struct {
        vt: *const KernelVTable,
        jobs: []const Hi2V5KFirstExpertJob,
        ws: *CpuTailWorkspace,
        hidden: usize,
        inter: usize,
        w2_grps: usize,
    };
    pool.parallelFor(n_jobs * w2_grps, 1, W2Ctx{
        .vt = vt,
        .jobs = jobs,
        .ws = ws,
        .hidden = hidden,
        .inter = inter,
        .w2_grps = w2_grps,
    }, struct {
        fn run(ctx: W2Ctx, lo: usize, hi: usize) void {
            for (lo..hi) |item| {
                const p = item / ctx.w2_grps;
                const g = item - p * ctx.w2_grps;
                const j = ctx.jobs[p];
                const r0 = g * 64;
                const r1 = @min(ctx.hidden, r0 + 64);
                const gargs = codebooks.Hi2V5KFirstGemvArgs{
                    .x_i8 = ctx.ws.act_i8.ptr + p * ctx.inter,
                    .x_scale = ctx.ws.act_sc[p],
                    .cb2_i8 = j.w2_cb2_i8,
                    .cb3_pos_i8 = j.w2_cb3_pos_i8,
                    .cb3_neg_i8 = j.w2_cb3_neg_i8,
                    .cb4_i8 = j.w2_cb4_i8,
                    .codes = j.w2_codes,
                    .block_off = j.w2_block_off,
                    .block_nbits = j.w2_block_nbits,
                    .row_scale = j.w2_row_scale,
                    .out_f32 = ctx.ws.out_f32.ptr + p * ctx.hidden,
                    .r_total = @intCast(ctx.hidden),
                    .k_cols = @intCast(ctx.inter),
                };
                ctx.vt.hi2_v5_kfirst_row_gemv_i8_rows(&gargs, r0, r1);
            }
        }
    }.run);

    const PostCtx = struct {
        vt: *const KernelVTable,
        jobs: []const Hi2V5KFirstExpertJob,
        ws: *CpuTailWorkspace,
        out_f16: [*]u16,
        out_stride: usize,
        hidden: usize,
    };
    pool.parallelFor(n_jobs, 1, PostCtx{
        .vt = vt,
        .jobs = jobs,
        .ws = ws,
        .out_f16 = out_f16,
        .out_stride = out_stride,
        .hidden = hidden,
    }, struct {
        fn run(ctx: PostCtx, lo: usize, hi: usize) void {
            for (lo..hi) |p| {
                const j = ctx.jobs[p];
                unrotOutAndScale(
                    ctx.vt,
                    ctx.ws.out_f32[p * ctx.hidden ..][0..ctx.hidden],
                    null,
                    j.w2_row_seed,
                    j.w2_row_off,
                    j.w2_rot_out,
                    true,
                    ctx.out_f16 + p * ctx.out_stride,
                );
            }
        }
    }.run);
}

/// Convenience wrapper for evaluating a single HI2 v5.0 K-first cold expert into `out_f16`.
pub fn computeColdExpertHi2V5KFirst(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    ws: *CpuTailWorkspace,
    x_f16: [*]const u16,
    job: Hi2V5KFirstExpertJob,
    out_f16: [*]u16,
    hidden: usize,
    inter: usize,
) void {
    var single = [1]Hi2V5KFirstExpertJob{job};
    computeColdExpertsHi2V5KFirstBatch(pool, vt, ws, x_f16, hidden, &single, out_f16, hidden, hidden, inter);
}

/// Evaluates a batch of HI2 v6.0/v6.1 cold experts concurrently across `pool` workers.
pub fn computeColdExpertsHi2V6Batch(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    ws: *CpuTailWorkspace,
    x_f16: [*]const u16,
    x_stride: usize,
    jobs: []const Hi2V6ExpertJob,
    out_f16: [*]u16,
    out_stride: usize,
    hidden: usize,
    inter: usize,
) void {
    const n_jobs = jobs.len;
    if (n_jobs == 0) return;
    std.debug.assert(n_jobs <= ws.max_pairs and hidden <= ws.hidden and inter <= ws.inter);

    const PrepCtx = struct {
        vt: *const KernelVTable,
        x_f16: [*]const u16,
        x_stride: usize,
        jobs: []const Hi2V6ExpertJob,
        ws: *CpuTailWorkspace,
        hidden: usize,
    };
    pool.parallelFor(n_jobs, 1, PrepCtx{
        .vt = vt,
        .x_f16 = x_f16,
        .x_stride = x_stride,
        .jobs = jobs,
        .ws = ws,
        .hidden = hidden,
    }, struct {
        fn run(ctx: PrepCtx, lo: usize, hi: usize) void {
            for (lo..hi) |p| {
                const j = ctx.jobs[p];
                const tmp = ctx.ws.tmp_f32[p * ctx.hidden ..][0..ctx.hidden];
                ctx.ws.x_sc[p] = rotFwhtQuantF16ToI8Global(
                    ctx.vt,
                    ctx.x_f16 + @as(usize, j.token_idx) * ctx.x_stride,
                    tmp,
                    null,
                    j.w13_col_seed,
                    j.w13_col_off,
                    j.w13_rot_in,
                    ctx.ws.x_i8.ptr + p * ctx.hidden,
                );
            }
        }
    }.run);

    const w13_rows = 2 * inter;
    const w13_grps = (w13_rows + 31) / 32;
    const W13Ctx = struct {
        vt: *const KernelVTable,
        jobs: []const Hi2V6ExpertJob,
        ws: *CpuTailWorkspace,
        hidden: usize,
        w13_rows: usize,
        w13_grps: usize,
    };
    pool.parallelFor(n_jobs * w13_grps, 1, W13Ctx{
        .vt = vt,
        .jobs = jobs,
        .ws = ws,
        .hidden = hidden,
        .w13_rows = w13_rows,
        .w13_grps = w13_grps,
    }, struct {
        fn run(ctx: W13Ctx, lo: usize, hi: usize) void {
            for (lo..hi) |item| {
                const p = item / ctx.w13_grps;
                const g = item - p * ctx.w13_grps;
                const j = ctx.jobs[p];
                const r0 = g * 32;
                const r1 = @min(ctx.w13_rows, r0 + 32);
                const gargs = codebooks.Hi2V6GemvArgs{
                    .x_i8 = ctx.ws.x_i8.ptr + p * ctx.hidden,
                    .x_scale = ctx.ws.x_sc[p],
                    .codes = j.w13_codes,
                    .tile_off = j.w13_tile_off,
                    .tile_cid = j.w13_tile_cid,
                    .row_scale = j.w13_row_scale,
                    .blk_scale = j.w13_blk_scale,
                    .out_f32 = ctx.ws.gu_f32.ptr + p * ctx.w13_rows,
                    .cb3_a_words = j.w13_cb3_a_words,
                    .cb3_b_words = j.w13_cb3_b_words,
                    .r_total = @intCast(ctx.w13_rows),
                    .k_cols = @intCast(ctx.hidden),
                    .uniform_cid = j.w13_uniform_cid,
                    .n_words = j.w13_n_words,
                    .blk_k = j.w13_blk_k,
                    .flags = j.w13_flags,
                };
                ctx.vt.hi2_v6_gemv_i8_rows(&gargs, r0, r1);
            }
        }
    }.run);

    const SwiCtx = struct {
        vt: *const KernelVTable,
        jobs: []const Hi2V6ExpertJob,
        ws: *CpuTailWorkspace,
        inter: usize,
        w13_rows: usize,
    };
    pool.parallelFor(n_jobs, 1, SwiCtx{
        .vt = vt,
        .jobs = jobs,
        .ws = ws,
        .inter = inter,
        .w13_rows = w13_rows,
    }, struct {
        fn run(ctx: SwiCtx, lo: usize, hi: usize) void {
            for (lo..hi) |p| {
                const j = ctx.jobs[p];
                const apply_rs = (j.w13_flags & 8) != 0;
                ctx.ws.act_sc[p] = computeSwigluActTile(
                    ctx.vt,
                    ctx.ws.gu_f32[p * ctx.w13_rows ..][0..ctx.w13_rows],
                    j.w13_row_scale,
                    j.w13_rot_out,
                    apply_rs,
                    j.w13_row_seed,
                    j.row_off_gate,
                    j.row_off_up,
                    null,
                    j.w2_col_seed,
                    j.w2_col_off,
                    j.w2_rot_in,
                    ctx.inter,
                    ctx.ws.tmp_f32[p * ctx.inter ..][0..ctx.inter],
                    ctx.ws.act_i8.ptr + p * ctx.inter,
                );
            }
        }
    }.run);

    const w2_grps = (hidden + 31) / 32;
    const W2Ctx = struct {
        vt: *const KernelVTable,
        jobs: []const Hi2V6ExpertJob,
        ws: *CpuTailWorkspace,
        hidden: usize,
        inter: usize,
        w2_grps: usize,
    };
    pool.parallelFor(n_jobs * w2_grps, 1, W2Ctx{
        .vt = vt,
        .jobs = jobs,
        .ws = ws,
        .hidden = hidden,
        .inter = inter,
        .w2_grps = w2_grps,
    }, struct {
        fn run(ctx: W2Ctx, lo: usize, hi: usize) void {
            for (lo..hi) |item| {
                const p = item / ctx.w2_grps;
                const g = item - p * ctx.w2_grps;
                const j = ctx.jobs[p];
                const r0 = g * 32;
                const r1 = @min(ctx.hidden, r0 + 32);
                const gargs = codebooks.Hi2V6GemvArgs{
                    .x_i8 = ctx.ws.act_i8.ptr + p * ctx.inter,
                    .x_scale = ctx.ws.act_sc[p],
                    .codes = j.w2_codes,
                    .tile_off = j.w2_tile_off,
                    .tile_cid = j.w2_tile_cid,
                    .row_scale = j.w2_row_scale,
                    .blk_scale = j.w2_blk_scale,
                    .out_f32 = ctx.ws.out_f32.ptr + p * ctx.hidden,
                    .cb3_a_words = j.w2_cb3_a_words,
                    .cb3_b_words = j.w2_cb3_b_words,
                    .r_total = @intCast(ctx.hidden),
                    .k_cols = @intCast(ctx.inter),
                    .uniform_cid = j.w2_uniform_cid,
                    .n_words = j.w2_n_words,
                    .blk_k = j.w2_blk_k,
                    .flags = j.w2_flags,
                };
                ctx.vt.hi2_v6_gemv_i8_rows(&gargs, r0, r1);
            }
        }
    }.run);

    const PostCtx = struct {
        vt: *const KernelVTable,
        jobs: []const Hi2V6ExpertJob,
        ws: *CpuTailWorkspace,
        out_f16: [*]u16,
        out_stride: usize,
        hidden: usize,
    };
    pool.parallelFor(n_jobs, 1, PostCtx{
        .vt = vt,
        .jobs = jobs,
        .ws = ws,
        .out_f16 = out_f16,
        .out_stride = out_stride,
        .hidden = hidden,
    }, struct {
        fn run(ctx: PostCtx, lo: usize, hi: usize) void {
            for (lo..hi) |p| {
                const j = ctx.jobs[p];
                const apply_rs = (j.w2_flags & 8) != 0;
                unrotOutAndScale(
                    ctx.vt,
                    ctx.ws.out_f32[p * ctx.hidden ..][0..ctx.hidden],
                    j.w2_row_scale,
                    j.w2_row_seed,
                    j.w2_row_off,
                    j.w2_rot_out,
                    apply_rs,
                    ctx.out_f16 + p * ctx.out_stride,
                );
            }
        }
    }.run);
}

/// Convenience wrapper for evaluating a single HI2 v6.0/v6.1 cold expert into `out_f16`.
pub fn computeColdExpertHi2V6(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    ws: *CpuTailWorkspace,
    x_f16: [*]const u16,
    job: Hi2V6ExpertJob,
    out_f16: [*]u16,
    hidden: usize,
    inter: usize,
) void {
    var single = [1]Hi2V6ExpertJob{job};
    computeColdExpertsHi2V6Batch(pool, vt, ws, x_f16, hidden, &single, out_f16, hidden, hidden, inter);
}

/// Evaluates a batch of HI2 v4.1 cold experts concurrently across `pool` workers into `out_f16`.
pub fn computeColdExpertsHi2V4Batch(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    ws: *CpuTailWorkspace,
    x_f16: [*]const u16,
    x_stride: usize,
    jobs: []const Hi2V4ExpertJob,
    out_f16: [*]u16,
    out_stride: usize,
    hidden: usize,
    inter: usize,
) void {
    const scratch_f16: []u16 = @as([*]u16, @ptrCast(ws.tmp_f32.ptr))[0..@max(hidden, inter)];
    for (jobs, 0..) |j, p| {
        const dst_f32 = ws.out_f32[p * hidden ..][0..hidden];
        computeColdExpertHi2V4(
            pool,
            vt,
            x_f16 + @as(usize, j.token_idx) * x_stride,
            j.w13_packed,
            j.w13_scales,
            j.bpw13,
            j.w2_packed,
            j.w2_scales,
            j.bpw2,
            hidden,
            inter,
            j.gate_cap,
            j.up_cap,
            dst_f32.ptr,
            scratch_f16,
            ws.gu_f32[0 .. 2 * inter],
        );
        const dst_f16 = out_f16 + p * out_stride;
        for (0..hidden) |c| dst_f16[c] = f32ToF16Bits(dst_f32[c]);
    }
}

fn relL2(got: []const f32, ref: []const f64) f64 {
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (got, ref) |g, r| {
        const d = @as(f64, g) - r;
        diff_sq += d * d;
        ref_sq += r * r;
    }
    return if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else @sqrt(diff_sq);
}

test "kernels_isa parity across W=4, 8, 16 against FP64 reference" {
    const allocator = std.testing.allocator;
    const vts = [3]KernelVTable{
        kernels_isa.makeVtable(4),
        kernels_isa.makeVtable(8),
        kernels_isa.makeVtable(16),
    };

    var rng: u32 = 0x13579BDF;
    const n: usize = 139;
    const x16 = try allocator.alloc(u16, n);
    defer allocator.free(x16);
    const y16 = try allocator.alloc(u16, n);
    defer allocator.free(y16);
    const x32 = try allocator.alloc(f32, n);
    defer allocator.free(x32);
    const y32 = try allocator.alloc(f32, n);
    defer allocator.free(y32);
    const b32 = try allocator.alloc(f32, n);
    defer allocator.free(b32);
    const b16 = try allocator.alloc(u16, n);
    defer allocator.free(b16);

    for (0..n) |i| {
        const vx = (@as(f64, @floatFromInt(xs32(&rng) % 401)) - 200.0) * 0.01;
        const vy = (@as(f64, @floatFromInt(xs32(&rng) % 401)) - 200.0) * 0.01;
        const vb = (@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.01;
        x32[i] = @floatCast(vx);
        y32[i] = @floatCast(vy);
        b32[i] = @floatCast(vb);
        x16[i] = f64ToF16Bits(vx);
        y16[i] = f64ToF16Bits(vy);
        b16[i] = f64ToF16Bits(vb);
    }

    var dot16_ref: f64 = 0.0;
    var dot32_16_ref: f64 = 0.0;
    var dot32_ref: f64 = 0.0;
    for (0..n) |i| {
        dot16_ref += f16BitsToF64(x16[i]) * f16BitsToF64(y16[i]);
        dot32_16_ref += @as(f64, x32[i]) * f16BitsToF64(y16[i]);
        dot32_ref += @as(f64, x32[i]) * @as(f64, y32[i]);
    }

    const out16 = try allocator.alloc(u16, n);
    defer allocator.free(out16);
    const out32 = try allocator.alloc(f32, n);
    defer allocator.free(out32);

    // RMSNorm & LayerNorm FP64 refs
    var sq_ref: f64 = 0.0;
    var mean16_ref: f64 = 0.0;
    var mean32_ref: f64 = 0.0;
    for (0..n) |i| {
        const vx16 = f16BitsToF64(x16[i]);
        sq_ref += vx16 * vx16;
        mean16_ref += vx16;
        mean32_ref += @as(f64, x32[i]);
    }
    const eps: f32 = 1e-5;
    const inv_rms = 1.0 / @sqrt(sq_ref / @as(f64, @floatFromInt(n)) + eps);
    mean16_ref /= @as(f64, @floatFromInt(n));
    mean32_ref /= @as(f64, @floatFromInt(n));
    var var16_ref: f64 = 0.0;
    var var32_ref: f64 = 0.0;
    for (0..n) |i| {
        const d16 = f16BitsToF64(x16[i]) - mean16_ref;
        const d32 = @as(f64, x32[i]) - mean32_ref;
        var16_ref += d16 * d16;
        var32_ref += d32 * d32;
    }
    const inv_ln16 = 1.0 / @sqrt(var16_ref / @as(f64, @floatFromInt(n)) + eps);
    const inv_ln32 = 1.0 / @sqrt(var32_ref / @as(f64, @floatFromInt(n)) + eps);

    // FWHT128 ref
    var fwht_ref: [128]f64 = undefined;
    for (0..128) |i| fwht_ref[i] = @as(f64, x32[i]);
    fwht128InplaceF64(&fwht_ref);
    for (&fwht_ref) |*v| v.* *= 1.5;

    for (vts) |vt| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(dot16_ref)), vt.dot_f16_f32(x16.ptr, y16.ptr, n), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(dot32_16_ref)), vt.dot_f32_f16(x32.ptr, y16.ptr, n), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(dot32_ref)), vt.dot_f32_f32(x32.ptr, y32.ptr, n), 1e-3);

        @memcpy(out32, x32);
        vt.axpy_f32(out32.ptr, y32.ptr, 0.25, n);
        for (0..n) |i| try std.testing.expectApproxEqAbs(x32[i] + 0.25 * y32[i], out32[i], 1e-5);

        @memcpy(out32, x32);
        vt.axpy_f16_to_f32(out32.ptr, y16.ptr, -0.5, n);
        for (0..n) |i| try std.testing.expectApproxEqAbs(x32[i] - 0.5 * f16BitsToF32(y16[i]), out32[i], 1e-5);

        vt.rmsnorm_f16_row(x16.ptr, y16.ptr, b16.ptr, out16.ptr, n, eps);
        for (0..n) |i| {
            const nr = f16BitsToF64(f64ToF16Bits(f16BitsToF64(x16[i]) * inv_rms));
            const yr = f16BitsToF64(f64ToF16Bits(nr * f16BitsToF64(y16[i]))) + f16BitsToF64(b16[i]);
            try std.testing.expectApproxEqAbs(f16BitsToF64(f64ToF16Bits(yr)), f16BitsToF64(out16[i]), 5e-3);
        }

        vt.layernorm_f16_row(x16.ptr, y16.ptr, b16.ptr, out16.ptr, n, eps);
        for (0..n) |i| {
            const ref_v = (f16BitsToF64(x16[i]) - mean16_ref) * inv_ln16 * f16BitsToF64(y16[i]) + f16BitsToF64(b16[i]);
            try std.testing.expectApproxEqAbs(ref_v, f16BitsToF64(out16[i]), 5e-3);
        }

        vt.layernorm_f32_row(x32.ptr, y32.ptr, b32.ptr, out32.ptr, n, eps);
        for (0..n) |i| {
            const ref_v = (@as(f64, x32[i]) - mean32_ref) * inv_ln32 * @as(f64, y32[i]) + @as(f64, b32[i]);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_v)), out32[i], 1e-4);
        }

        vt.swiglu_f16(x16.ptr, y16.ptr, out16.ptr, n);
        for (0..n) |i| {
            const ref_v = swigluSoftcapF64(f16BitsToF64(x16[i]), f16BitsToF64(y16[i]), 0.0, 0.0);
            try std.testing.expectApproxEqAbs(ref_v, f16BitsToF64(out16[i]), 5e-3);
        }

        vt.swiglu_f32(x32.ptr, y32.ptr, out32.ptr, n);
        for (0..n) |i| {
            const ref_v = swigluSoftcapF64(@as(f64, x32[i]), @as(f64, y32[i]), 0.0, 0.0);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_v)), out32[i], 1e-5);
        }

        vt.add_f16(x16.ptr, y16.ptr, out16.ptr, n);
        for (0..n) |i| {
            const ref_v = f16BitsToF64(x16[i]) + f16BitsToF64(y16[i]);
            try std.testing.expectApproxEqAbs(ref_v, f16BitsToF64(out16[i]), 5e-3);
        }

        var fwht_buf: [128]f32 = undefined;
        @memcpy(&fwht_buf, x32[0..128]);
        vt.fwht128_f32(&fwht_buf, 1.5);
        for (0..128) |i| {
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(fwht_ref[i])), fwht_buf[i], 1e-5);
        }
    }

    // gemm_f32_f16w_row_range with M=3, N=11, K=37 (non-multiples)
    const m_dim: usize = 3;
    const n_dim: usize = 11;
    const k_dim: usize = 37;
    const gx = try allocator.alloc(f32, m_dim * k_dim);
    defer allocator.free(gx);
    const gw = try allocator.alloc(u16, n_dim * k_dim);
    defer allocator.free(gw);
    const gbias = try allocator.alloc(f32, n_dim);
    defer allocator.free(gbias);
    const gout = try allocator.alloc(f32, m_dim * n_dim);
    defer allocator.free(gout);

    for (gx) |*v| v.* = @floatCast((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.02);
    for (gw) |*v| v.* = f64ToF16Bits((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.02);
    for (gbias) |*v| v.* = @floatCast((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.05);

    for (vts) |vt| {
        vt.gemm_f32_f16w_row_range(gx.ptr, gw.ptr, gbias.ptr, gout.ptr, m_dim, k_dim, k_dim, n_dim, 0, n_dim);
        for (0..m_dim) |t| {
            for (0..n_dim) |row| {
                var ref_acc: f64 = @floatCast(gbias[row]);
                for (0..k_dim) |j| {
                    ref_acc += @as(f64, gx[t * k_dim + j]) * f16BitsToF64(gw[row * k_dim + j]);
                }
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_acc)), gout[t * n_dim + row], 1e-4);
            }
        }
    }

    // Verify swiglu_softcap_f16 SIMD polynomial expVec/tanhVec/siluVec parity against FP64 oracle
    const sc_gate = try allocator.alloc(f32, n);
    defer allocator.free(sc_gate);
    const sc_up = try allocator.alloc(f32, n);
    defer allocator.free(sc_up);
    for (0..n) |i| {
        sc_gate[i] = @floatCast((@as(f64, @floatFromInt(xs32(&rng) % 401)) - 200.0) * 0.08);
        sc_up[i] = @floatCast((@as(f64, @floatFromInt(xs32(&rng) % 401)) - 200.0) * 0.05);
    }
    for (vts) |vt| {
        vt.swiglu_softcap_f16(sc_gate.ptr, sc_up.ptr, out16.ptr, n, 7.0, 7.0);
        for (0..n) |i| {
            const ref_v = swigluSoftcapF64(sc_gate[i], sc_up[i], 7.0, 7.0);
            try std.testing.expectApproxEqAbs(f16BitsToF64(f64ToF16Bits(ref_v)), f16BitsToF64(out16[i]), 5e-3);
        }
    }

    // Verify MCxKC prefill blocking (m>=8), m=1 decode, and w8a16_gemm_row_range across W=4, 8, 16
    const pm: usize = 37;
    const pn: usize = 41;
    const pk: usize = 291;
    const px16 = try allocator.alloc(u16, pm * pk);
    defer allocator.free(px16);
    const px32 = try allocator.alloc(f32, pm * pk);
    defer allocator.free(px32);
    const pw16 = try allocator.alloc(u16, pn * pk);
    defer allocator.free(pw16);
    const pwu8 = try allocator.alloc(u8, pn * pk);
    defer allocator.free(pwu8);
    const pwsc = try allocator.alloc(f32, pn);
    defer allocator.free(pwsc);
    const pbias = try allocator.alloc(f32, pn);
    defer allocator.free(pbias);
    const po32 = try allocator.alloc(f32, pm * pn);
    defer allocator.free(po32);
    const po16 = try allocator.alloc(u16, pm * pn);
    defer allocator.free(po16);

    for (px16, 0..) |*v, i| {
        const fv = (@as(f64, @floatFromInt(xs32(&rng) % 101)) - 50.0) * 0.02;
        v.* = f64ToF16Bits(fv);
        px32[i] = @floatCast(fv);
    }
    for (pw16, 0..) |*v, i| {
        v.* = f64ToF16Bits((@as(f64, @floatFromInt(xs32(&rng) % 101)) - 50.0) * 0.02);
        pwu8[i] = @intCast(128 + @as(i32, @intCast(xs32(&rng) % 31)) - 15);
    }
    for (0..pn) |r| {
        pwsc[r] = @floatCast(0.25 + @as(f64, @floatFromInt(r % 7)) * 0.1);
        pbias[r] = @floatCast((@as(f64, @floatFromInt(r % 11)) - 5.0) * 0.05);
    }

    for (vts) |vt| {
        vt.gemm_f16_row_range(px16.ptr, pw16.ptr, po16.ptr, po32.ptr, pm, pk, pk, pn, 0, pn);
        for (0..pm) |t| {
            for (0..pn) |r| {
                var acc_ref: f64 = 0.0;
                for (0..pk) |j| acc_ref += f16BitsToF64(px16[t * pk + j]) * f16BitsToF64(pw16[r * pk + j]);
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc_ref)), po32[t * pn + r], 2e-3);
            }
        }
        vt.gemm_f32_f16w_row_range(px32.ptr, pw16.ptr, pbias.ptr, po32.ptr, pm, pk, pk, pn, 0, pn);
        for (0..pm) |t| {
            for (0..pn) |r| {
                var acc_ref: f64 = pbias[r];
                for (0..pk) |j| acc_ref += @as(f64, px32[t * pk + j]) * f16BitsToF64(pw16[r * pk + j]);
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc_ref)), po32[t * pn + r], 2e-3);
            }
        }
        vt.w8a16_gemm_row_range(px16.ptr, pwu8.ptr, pwsc.ptr, null, po32.ptr, pm, pk, pk, pn, 0, pn);
        for (0..pm) |t| {
            for (0..pn) |r| {
                var acc_ref: f64 = 0.0;
                for (0..pk) |j| acc_ref += f16BitsToF64(px16[t * pk + j]) * (@as(f64, @floatFromInt(pwu8[r * pk + j])) - 128.0);
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc_ref * pwsc[r])), po32[t * pn + r], 2e-3);
            }
        }
        // m=1 decode for w8a16 and gemm_f16
        vt.w8a16_gemm_row_range(px16.ptr, pwu8.ptr, pwsc.ptr, null, po32.ptr, 1, pk, pk, pn, 0, pn);
        for (0..pn) |r| {
            var acc_ref: f64 = 0.0;
            for (0..pk) |j| acc_ref += f16BitsToF64(px16[j]) * (@as(f64, @floatFromInt(pwu8[r * pk + j])) - 128.0);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc_ref * pwsc[r])), po32[r], 2e-3);
        }
    }
}

test "computeColdExpertDenseF16 matches across W=4, 8, 16 and FP64 reference" {
    const allocator = std.testing.allocator;
    const hidden: usize = 139;
    const inter: usize = 73;

    var rng: u32 = 0xCAFEBABE;
    const x_f16 = try allocator.alloc(u16, hidden);
    defer allocator.free(x_f16);
    const gate_up_w = try allocator.alloc(u16, 2 * inter * hidden);
    defer allocator.free(gate_up_w);
    const down_w = try allocator.alloc(u16, hidden * inter);
    defer allocator.free(down_w);

    for (x_f16) |*v| v.* = f64ToF16Bits((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.01);
    for (gate_up_w) |*v| v.* = f64ToF16Bits((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.01);
    for (down_w) |*v| v.* = f64ToF16Bits((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.01);

    // FP64 reference
    const gu_ref = try allocator.alloc(f64, 2 * inter);
    defer allocator.free(gu_ref);
    for (0..(2 * inter)) |r| {
        var acc: f64 = 0.0;
        for (0..hidden) |j| acc += f16BitsToF64(x_f16[j]) * f16BitsToF64(gate_up_w[r * hidden + j]);
        gu_ref[r] = acc;
    }
    const mid_ref = try allocator.alloc(f64, inter);
    defer allocator.free(mid_ref);
    for (0..inter) |i| {
        mid_ref[i] = f16BitsToF64(f64ToF16Bits(swigluSoftcapF64(gu_ref[i], gu_ref[inter + i], 0.0, 0.0)));
    }
    const out_ref = try allocator.alloc(f64, hidden);
    defer allocator.free(out_ref);
    for (0..hidden) |r| {
        var acc: f64 = 0.0;
        for (0..inter) |j| acc += mid_ref[j] * f16BitsToF64(down_w[r * inter + j]);
        out_ref[r] = acc;
    }

    const scratch_f16 = try allocator.alloc(u16, inter);
    defer allocator.free(scratch_f16);
    const scratch_f32 = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(scratch_f32);
    const out_f32 = try allocator.alloc(f32, hidden);
    defer allocator.free(out_f32);

    const p1 = try ThreadPool.init(allocator, 1);
    defer p1.deinit();
    const p4 = try ThreadPool.init(allocator, 4);
    defer p4.deinit();

    for ([_]*ThreadPool{ p1, p4 }) |pool| {
        inline for ([_]comptime_int{ 4, 8, 16 }) |W| {
            const vt = kernels_isa.makeVtable(W);
            computeColdExpertDenseF16(pool, &vt, x_f16.ptr, gate_up_w.ptr, down_w.ptr, hidden, inter, out_f32.ptr, scratch_f16, scratch_f32);
            try std.testing.expect(relL2(out_f32, out_ref) < 2e-3);
        }
    }
}

test "computeColdExpertHi2V4 matches across W=4, 8, 16 and FP64 reference (bpw=2,3,4)" {
    const allocator = std.testing.allocator;
    const hidden: usize = 256;
    const inter: usize = 128;

    var rng: u32 = 0xA1B2C3D4;
    const x_f16 = try allocator.alloc(u16, hidden);
    defer allocator.free(x_f16);
    for (x_f16) |*v| v.* = f64ToF16Bits((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.01);

    const scratch_f16 = try allocator.alloc(u16, @max(hidden, inter));
    defer allocator.free(scratch_f16);
    const scratch_f32 = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(scratch_f32);
    const out_f32 = try allocator.alloc(f32, hidden);
    defer allocator.free(out_f32);

    const p1 = try ThreadPool.init(allocator, 1);
    defer p1.deinit();
    const p4 = try ThreadPool.init(allocator, 4);
    defer p4.deinit();

    for ([_]u32{ 2, 3, 4 }) |bpw| {
        const mod: u8 = @as(u8, 1) << @intCast(bpw);
        const gu_row_bytes = (hidden * bpw) / 8;
        const dn_row_bytes = (inter * bpw) / 8;

        const gu_packed = try allocator.alloc(u8, 2 * inter * gu_row_bytes);
        defer allocator.free(gu_packed);
        const gu_scales = try allocator.alloc(u16, 2 * inter);
        defer allocator.free(gu_scales);
        const dn_packed = try allocator.alloc(u8, hidden * dn_row_bytes);
        defer allocator.free(dn_packed);
        const dn_scales = try allocator.alloc(u16, hidden);
        defer allocator.free(dn_scales);

        const gu_codes = try allocator.alloc(u8, 2 * inter * hidden);
        defer allocator.free(gu_codes);
        const dn_codes = try allocator.alloc(u8, hidden * inter);
        defer allocator.free(dn_codes);

        for (0..(2 * inter)) |r| {
            const sign: f64 = if ((r % 2) == 0) 1.0 else -1.0;
            gu_scales[r] = f64ToF16Bits(sign * (0.04 + 0.002 * @as(f64, @floatFromInt(r % 17))));
            for (0..hidden) |j| gu_codes[r * hidden + j] = @intCast(xs32(&rng) % mod);
            packV4CodesToBytes(gu_codes[r * hidden ..][0..hidden], bpw, gu_packed[r * gu_row_bytes ..][0..gu_row_bytes]);
        }
        for (0..hidden) |r| {
            const sign: f64 = if ((r % 3) == 0) -1.0 else 1.0;
            dn_scales[r] = f64ToF16Bits(sign * (0.04 + 0.002 * @as(f64, @floatFromInt(r % 13))));
            for (0..inter) |j| dn_codes[r * inter + j] = @intCast(xs32(&rng) % mod);
            packV4CodesToBytes(dn_codes[r * inter ..][0..inter], bpw, dn_packed[r * dn_row_bytes ..][0..dn_row_bytes]);
        }

        // FP64 reference oracle
        const x_rot_ref = try allocator.alloc(f64, hidden);
        defer allocator.free(x_rot_ref);
        for (0..(hidden / 128)) |t| {
            var tile: [128]f64 = undefined;
            for (0..128) |j| tile[j] = f16BitsToF64(x_f16[t * 128 + j]);
            fwht128InplaceF64(&tile);
            for (0..128) |j| x_rot_ref[t * 128 + j] = f16BitsToF64(f64ToF16Bits(tile[j]));
        }

        const gu_ref = try allocator.alloc(f64, 2 * inter);
        defer allocator.free(gu_ref);
        for (0..(2 * inter)) |r| {
            var acc: f64 = 0.0;
            for (0..hidden) |j| {
                const c = gu_codes[r * hidden + j];
                const w_bits: u16 = switch (bpw) {
                    2 => kernels_isa.GAUSS_LM_2[c],
                    3 => kernels_isa.GAUSS_LM_3[c],
                    4 => kernels_isa.GAUSS_LM_4[c],
                    else => unreachable,
                };
                acc += f16BitsToF64(w_bits) * x_rot_ref[j];
            }
            gu_ref[r] = acc * f16BitsToF64(gu_scales[r]);
        }

        const mid_rot_ref = try allocator.alloc(f64, inter);
        defer allocator.free(mid_rot_ref);
        for (0..(inter / 128)) |t| {
            var tile: [128]f64 = undefined;
            for (0..128) |j| {
                const idx = t * 128 + j;
                tile[j] = f16BitsToF64(f64ToF16Bits(swigluSoftcapF64(gu_ref[idx], gu_ref[inter + idx], 7.0, 7.0)));
            }
            fwht128InplaceF64(&tile);
            for (0..128) |j| mid_rot_ref[t * 128 + j] = f16BitsToF64(f64ToF16Bits(tile[j]));
        }

        const out_ref = try allocator.alloc(f64, hidden);
        defer allocator.free(out_ref);
        for (0..hidden) |r| {
            var acc: f64 = 0.0;
            for (0..inter) |j| {
                const c = dn_codes[r * inter + j];
                const w_bits: u16 = switch (bpw) {
                    2 => kernels_isa.GAUSS_LM_2[c],
                    3 => kernels_isa.GAUSS_LM_3[c],
                    4 => kernels_isa.GAUSS_LM_4[c],
                    else => unreachable,
                };
                acc += f16BitsToF64(w_bits) * mid_rot_ref[j];
            }
            out_ref[r] = acc * f16BitsToF64(dn_scales[r]);
        }

        var baseline: ?[]f32 = null;
        defer if (baseline) |b| allocator.free(b);

        for ([_]*ThreadPool{ p1, p4 }) |pool| {
            inline for ([_]comptime_int{ 4, 8, 16 }) |W| {
                const vt = kernels_isa.makeVtable(W);
                computeColdExpertHi2V4(
                    pool,
                    &vt,
                    x_f16.ptr,
                    gu_packed.ptr,
                    gu_scales.ptr,
                    bpw,
                    dn_packed.ptr,
                    dn_scales.ptr,
                    bpw,
                    hidden,
                    inter,
                    7.0,
                    7.0,
                    out_f32.ptr,
                    scratch_f16,
                    scratch_f32,
                );
                try std.testing.expect(relL2(out_f32, out_ref) < 2e-3);
                if (baseline == null) {
                    baseline = try allocator.dupe(f32, out_f32);
                } else {
                    for (baseline.?, out_f32) |bv, ov| {
                        try std.testing.expectApproxEqAbs(bv, ov, 1e-4);
                    }
                }
            }
        }
    }
}

test "computeColdExpertHi2V5 matches across W=4, 8, 16 and FP64 reference" {
    const allocator = std.testing.allocator;
    const hidden: usize = 256;
    const inter: usize = 128;

    var rng: u32 = 0x55AA33CC;
    const x_f16 = try allocator.alloc(u16, hidden);
    defer allocator.free(x_f16);
    for (x_f16) |*v| v.* = f64ToF16Bits((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.01);

    const gu_row_bytes = hidden / 2;
    const dn_row_bytes = inter / 2;
    const gu_packed = try allocator.alloc(u8, 2 * inter * gu_row_bytes);
    defer allocator.free(gu_packed);
    const gu_scales = try allocator.alloc(u16, 2 * inter);
    defer allocator.free(gu_scales);
    const dn_packed = try allocator.alloc(u8, hidden * dn_row_bytes);
    defer allocator.free(dn_packed);
    const dn_scales = try allocator.alloc(u16, hidden);
    defer allocator.free(dn_scales);

    const gu_codes = try allocator.alloc(u8, 2 * inter * hidden);
    defer allocator.free(gu_codes);
    const dn_codes = try allocator.alloc(u8, hidden * inter);
    defer allocator.free(dn_codes);

    for (0..(2 * inter)) |r| {
        const sign: f64 = if ((r % 2) == 0) 1.0 else -1.0;
        gu_scales[r] = f64ToF16Bits(sign * (0.002 + 0.0002 * @as(f64, @floatFromInt(r % 19))));
        for (0..hidden) |j| gu_codes[r * hidden + j] = @intCast(xs32(&rng) % 16);
        packV5I4CodesToBytes(gu_codes[r * hidden ..][0..hidden], gu_packed[r * gu_row_bytes ..][0..gu_row_bytes]);
    }
    for (0..hidden) |r| {
        const sign: f64 = if ((r % 3) == 0) -1.0 else 1.0;
        dn_scales[r] = f64ToF16Bits(sign * (0.002 + 0.0002 * @as(f64, @floatFromInt(r % 15))));
        for (0..inter) |j| dn_codes[r * inter + j] = @intCast(xs32(&rng) % 16);
        packV5I4CodesToBytes(dn_codes[r * inter ..][0..inter], dn_packed[r * dn_row_bytes ..][0..dn_row_bytes]);
    }

    // FP64 reference oracle (with exact per-128 i8 quantization)
    const x_i8_ref = try allocator.alloc(i8, hidden);
    defer allocator.free(x_i8_ref);
    var x_sc_ref: [hidden / 128]f64 = undefined;
    for (0..(hidden / 128)) |t| {
        var tile: [128]f64 = undefined;
        for (0..128) |j| tile[j] = f16BitsToF64(x_f16[t * 128 + j]);
        fwht128InplaceF64(&tile);
        var amax: f64 = 0.0;
        for (tile) |v| amax = @max(amax, @abs(v));
        x_sc_ref[t] = amax / 127.0;
        const inv = if (amax > 0.0) (127.0 / amax) else 0.0;
        for (0..128) |j| {
            x_i8_ref[t * 128 + j] = @intFromFloat(std.math.clamp(@round(tile[j] * inv), -127.0, 127.0));
        }
    }

    const gu_ref = try allocator.alloc(f64, 2 * inter);
    defer allocator.free(gu_ref);
    for (0..(2 * inter)) |r| {
        var row_acc: f64 = 0.0;
        for (0..(hidden / 128)) |t| {
            var tile_i64: i64 = 0;
            for (0..128) |j| {
                const idx = t * 128 + j;
                const w_i8 = kernels_isa.GAUSS_LM_I8_4[gu_codes[r * hidden + idx]];
                tile_i64 += @as(i64, x_i8_ref[idx]) * @as(i64, w_i8);
            }
            row_acc += @as(f64, @floatFromInt(tile_i64)) * x_sc_ref[t];
        }
        gu_ref[r] = row_acc * f16BitsToF64(gu_scales[r]);
    }

    const mid_i8_ref = try allocator.alloc(i8, inter);
    defer allocator.free(mid_i8_ref);
    var mid_sc_ref: [inter / 128]f64 = undefined;
    for (0..(inter / 128)) |t| {
        var tile: [128]f64 = undefined;
        for (0..128) |j| {
            const idx = t * 128 + j;
            tile[j] = f16BitsToF64(f64ToF16Bits(swigluSoftcapF64(gu_ref[idx], gu_ref[inter + idx], 7.0, 7.0)));
        }
        fwht128InplaceF64(&tile);
        var amax: f64 = 0.0;
        for (tile) |v| amax = @max(amax, @abs(v));
        mid_sc_ref[t] = amax / 127.0;
        const inv = if (amax > 0.0) (127.0 / amax) else 0.0;
        for (0..128) |j| {
            mid_i8_ref[t * 128 + j] = @intFromFloat(std.math.clamp(@round(tile[j] * inv), -127.0, 127.0));
        }
    }

    const out_ref = try allocator.alloc(f64, hidden);
    defer allocator.free(out_ref);
    for (0..hidden) |r| {
        var row_acc: f64 = 0.0;
        for (0..(inter / 128)) |t| {
            var tile_i64: i64 = 0;
            for (0..128) |j| {
                const idx = t * 128 + j;
                const w_i8 = kernels_isa.GAUSS_LM_I8_4[dn_codes[r * inter + idx]];
                tile_i64 += @as(i64, mid_i8_ref[idx]) * @as(i64, w_i8);
            }
            row_acc += @as(f64, @floatFromInt(tile_i64)) * mid_sc_ref[t];
        }
        out_ref[r] = row_acc * f16BitsToF64(dn_scales[r]);
    }

    const scratch_f16 = try allocator.alloc(u16, inter);
    defer allocator.free(scratch_f16);
    const scratch_f32 = try allocator.alloc(f32, 2 * inter + @max(hidden, inter) / 128);
    defer allocator.free(scratch_f32);
    const scratch_i8 = try allocator.alloc(i8, @max(hidden, inter));
    defer allocator.free(scratch_i8);
    const out_f32 = try allocator.alloc(f32, hidden);
    defer allocator.free(out_f32);

    const p1 = try ThreadPool.init(allocator, 1);
    defer p1.deinit();
    const p4 = try ThreadPool.init(allocator, 4);
    defer p4.deinit();

    var baseline: ?[]f32 = null;
    defer if (baseline) |b| allocator.free(b);

    for ([_]*ThreadPool{ p1, p4 }) |pool| {
        inline for ([_]comptime_int{ 4, 8, 16 }) |W| {
            const vt = kernels_isa.makeVtable(W);
            computeColdExpertHi2V5(
                pool,
                &vt,
                x_f16.ptr,
                gu_packed.ptr,
                gu_scales.ptr,
                dn_packed.ptr,
                dn_scales.ptr,
                hidden,
                inter,
                7.0,
                7.0,
                out_f32.ptr,
                scratch_f16,
                scratch_f32,
                scratch_i8,
            );
            try std.testing.expect(relL2(out_f32, out_ref) < 2e-3);
            if (baseline == null) {
                baseline = try allocator.dupe(f32, out_f32);
            } else {
                for (baseline.?, out_f32) |bv, ov| {
                    try std.testing.expectApproxEqAbs(bv, ov, 1e-4);
                }
            }
        }
    }
}

test "HI2 v5.0 K-first cold MoE batch parity across W=4, 8, 16 vs FP64 reference" {
    const allocator = std.testing.allocator;
    const hidden: usize = 256;
    const inter: usize = 128;
    const n_cold: usize = 2;

    var rng: u32 = 0xCAFE_BABE;
    const x_f16 = try allocator.alloc(u16, hidden);
    defer allocator.free(x_f16);
    for (x_f16) |*x| x.* = f32ToF16Bits((@as(f32, @floatFromInt(xs32(&rng) % 200)) - 100.0) * 0.015);

    var sl13: [n_cold]hi2_v5.RepackedV5Slice = undefined;
    var sl2: [n_cold]hi2_v5.RepackedV5Slice = undefined;
    var specs: [n_cold]ColdKFirstExpertSpec = undefined;
    var ref16 = try allocator.alloc(u16, n_cold * hidden);
    defer allocator.free(ref16);
    var ref_f64 = try allocator.alloc(f64, hidden);
    defer allocator.free(ref_f64);

    for (0..n_cold) |ci| {
        const g13 = (2 * inter) / hi2_v5.ROW_GROUP;
        const wr13 = try hi2_v5.rowWordsV5(hidden, 4);
        const bo13 = try allocator.alloc(u32, g13 + 1);
        defer allocator.free(bo13);
        const nb13 = try allocator.alloc(u8, g13);
        defer allocator.free(nb13);
        @memset(nb13, 4);
        for (0..g13 + 1) |gi| bo13[gi] = @intCast(gi * hi2_v5.ROW_GROUP * wr13);
        const codes13 = try allocator.alloc(u32, bo13[g13]);
        defer allocator.free(codes13);
        for (codes13) |*c| c.* = xs32(&rng);
        const rs13 = try allocator.alloc(f32, 2 * inter);
        defer allocator.free(rs13);
        for (rs13) |*r| r.* = (@as(f32, @floatFromInt(xs32(&rng) % 40 + 1))) * 0.0001;
        sl13[ci] = try hi2_v5.repackHi2V5Slice(allocator, .{
            .r_total = @intCast(2 * inter),
            .k_cols = @intCast(hidden),
            .rot_in = 128,
            .rot_out = 1,
            .codes = codes13,
            .block_off = bo13,
            .block_nbits = nb13,
            .row_scale = rs13,
        });

        const g2 = hidden / hi2_v5.ROW_GROUP;
        const wr2 = try hi2_v5.rowWordsV5(inter, 4);
        const bo2 = try allocator.alloc(u32, g2 + 1);
        defer allocator.free(bo2);
        const nb2 = try allocator.alloc(u8, g2);
        defer allocator.free(nb2);
        @memset(nb2, 4);
        for (0..g2 + 1) |gi| bo2[gi] = @intCast(gi * hi2_v5.ROW_GROUP * wr2);
        const codes2 = try allocator.alloc(u32, bo2[g2]);
        defer allocator.free(codes2);
        for (codes2) |*c| c.* = xs32(&rng);
        const rs2 = try allocator.alloc(f32, hidden);
        defer allocator.free(rs2);
        for (rs2) |*r| r.* = (@as(f32, @floatFromInt(xs32(&rng) % 40 + 1))) * 0.0002;
        const ics2 = try allocator.alloc(u16, inter);
        defer allocator.free(ics2);
        for (ics2) |*iv| iv.* = f32ToF16Bits(0.5 + @as(f32, @floatFromInt(xs32(&rng) % 20)) * 0.05);
        sl2[ci] = try hi2_v5.repackHi2V5Slice(allocator, .{
            .r_total = @intCast(hidden),
            .k_cols = @intCast(inter),
            .rot_in = 128,
            .rot_out = 1,
            .codes = codes2,
            .block_off = bo2,
            .block_nbits = nb2,
            .row_scale = rs2,
            .col_scale = ics2,
        });

        specs[ci] = .{
            .d13 = sl13[ci].toDesc(.{
                .codes_va = @intFromPtr(sl13[ci].kfirst_codes.ptr),
                .block_off_va = @intFromPtr(sl13[ci].kfirst_block_off.ptr),
                .block_nbits_va = @intFromPtr(sl13[ci].block_nbits.ptr),
                .row_scale_va = @intFromPtr(sl13[ci].row_scale.ptr),
                .inv_col_scale_va = 0,
            }),
            .d2 = sl2[ci].toDesc(.{
                .codes_va = @intFromPtr(sl2[ci].kfirst_codes.ptr),
                .block_off_va = @intFromPtr(sl2[ci].kfirst_block_off.ptr),
                .block_nbits_va = @intFromPtr(sl2[ci].block_nbits.ptr),
                .row_scale_va = @intFromPtr(sl2[ci].row_scale.ptr),
                .inv_col_scale_va = @intFromPtr(sl2[ci].inv_col_scale.?.ptr),
            }),
        };

        // Independent scalar FP64 dequant reference for expert ci.
        const x13_ref = try allocator.alloc(f64, hidden);
        defer allocator.free(x13_ref);
        for (0..hidden) |j| x13_ref[j] = f16BitsToF64(x_f16[j]);
        var t13: usize = 0;
        while (t13 < hidden) : (t13 += 128) {
            var blk: [128]f32 = undefined;
            for (0..128) |j| blk[j] = @floatCast(x13_ref[t13 + j]);
            kir.rotate128Inplace(&blk, @intCast(t13), kir.SEED_COL);
            for (0..128) |j| x13_ref[t13 + j] = blk[j];
        }
        const cb13_b: *const [16]i8 = @ptrCast(&specs[ci].d13.cb4_i8);
        const gu_ref = try allocator.alloc(f64, 2 * inter);
        defer allocator.free(gu_ref);
        for (0..2 * inter) |r| {
            const g_idx = r / hi2_v5.ROW_GROUP;
            const lr = r % hi2_v5.ROW_GROUP;
            const wb = sl13[ci].kfirst_codes.ptr + sl13[ci].kfirst_block_off[g_idx];
            var acc: f64 = 0.0;
            for (0..hidden / 8) |wi| {
                const w = wb[wi * 64 + lr];
                inline for (0..4) |b| {
                    const bv = (w >> @intCast(b * 8)) & 0xFF;
                    acc += @as(f64, @floatFromInt(cb13_b[bv & 0xF])) * x13_ref[wi * 8 + b];
                    acc += @as(f64, @floatFromInt(cb13_b[(bv >> 4) & 0xF])) * x13_ref[wi * 8 + 4 + b];
                }
            }
            gu_ref[r] = acc * @as(f64, sl13[ci].row_scale[r]) / 127.0 * blk_scale: {
                var am: f64 = 0.0;
                for (x13_ref) |xv| am = @max(am, @abs(xv));
                break :blk_scale am;
            };
        }
        // Normalize gu_ref by noting we folded x13_ref scale cleanly -> wait: x13_ref unquantized dot * cb_i8/127 != row_scale exact unless unquantized.
        // Instead compute exact unscaled ref without quant noise:
        for (0..2 * inter) |r| {
            const g_idx = r / hi2_v5.ROW_GROUP;
            const lr = r % hi2_v5.ROW_GROUP;
            const wb = sl13[ci].kfirst_codes.ptr + sl13[ci].kfirst_block_off[g_idx];
            var acc: f64 = 0.0;
            for (0..hidden / 8) |wi| {
                const w = wb[wi * 64 + lr];
                inline for (0..4) |b| {
                    const bv = (w >> @intCast(b * 8)) & 0xFF;
                    acc += @as(f64, @floatFromInt(cb13_b[bv & 0xF])) * x13_ref[wi * 8 + b];
                    acc += @as(f64, @floatFromInt(cb13_b[(bv >> 4) & 0xF])) * x13_ref[wi * 8 + 4 + b];
                }
            }
            gu_ref[r] = acc * @as(f64, sl13[ci].row_scale[r]);
        }
        const act_ref = try allocator.alloc(f64, inter);
        defer allocator.free(act_ref);
        for (0..inter) |j| {
            const g = gu_ref[j];
            const u = gu_ref[inter + j];
            const silu_u = (g / (1.0 + @exp(-g))) * u;
            act_ref[j] = silu_u * f16BitsToF64(sl2[ci].inv_col_scale.?[j]);
        }
        var blk2: [128]f32 = undefined;
        for (0..128) |j| blk2[j] = @floatCast(act_ref[j]);
        kir.rotate128Inplace(&blk2, 0, kir.SEED_COL);
        const cb2_b: *const [16]i8 = @ptrCast(&specs[ci].d2.cb4_i8);
        for (0..hidden) |r| {
            const g_idx = r / hi2_v5.ROW_GROUP;
            const lr = r % hi2_v5.ROW_GROUP;
            const wb = sl2[ci].kfirst_codes.ptr + sl2[ci].kfirst_block_off[g_idx];
            var acc: f64 = 0.0;
            for (0..inter / 8) |wi| {
                const w = wb[wi * 64 + lr];
                inline for (0..4) |b| {
                    const bv = (w >> @intCast(b * 8)) & 0xFF;
                    acc += @as(f64, @floatFromInt(cb2_b[bv & 0xF])) * blk2[wi * 8 + b];
                    acc += @as(f64, @floatFromInt(cb2_b[(bv >> 4) & 0xF])) * blk2[wi * 8 + 4 + b];
                }
            }
            ref_f64[r] = acc * @as(f64, sl2[ci].row_scale[r]);
            ref16[ci * hidden + r] = f32ToF16Bits(@floatCast(ref_f64[r]));
        }
    }
    defer for (0..n_cold) |ci| {
        sl13[ci].deinit();
        sl2[ci].deinit();
    };

    var ws = try ColdKFirstWorkspace.init(allocator, n_cold, hidden, inter);
    defer ws.deinit();
    const out_f16 = try allocator.alloc(u16, n_cold * hidden);
    defer allocator.free(out_f16);
    var out_f32_arr = try allocator.alloc(f32, n_cold * hidden);
    defer allocator.free(out_f32_arr);
    var ref_f64_arr = try allocator.alloc(f64, n_cold * hidden);
    defer allocator.free(ref_f64_arr);
    for (0..n_cold * hidden) |i| ref_f64_arr[i] = f16BitsToF64(ref16[i]);

    const p1 = try ThreadPool.init(allocator, 1);
    defer p1.deinit();
    const p4 = try ThreadPool.init(allocator, 4);
    defer p4.deinit();

    var base_out: ?[]u16 = null;
    defer if (base_out) |bo| allocator.free(bo);

    for ([_]*ThreadPool{ p1, p4 }) |pool| {
        inline for ([_]comptime_int{ 4, 8, 16 }) |W| {
            const vt = kernels_isa.makeVtable(W);
            computeColdExpertsHi2V5KFirst(pool, &vt, x_f16.ptr, &specs, &ws, out_f16.ptr);
            for (0..n_cold * hidden) |i| out_f32_arr[i] = f16BitsToF32(out_f16[i]);
            try std.testing.expect(relL2(out_f32_arr, ref_f64_arr) < 0.08);
            if (base_out == null) {
                base_out = try allocator.dupe(u16, out_f16);
            } else {
                for (base_out.?, out_f16) |bv, ov| {
                    const diff = @abs(f16BitsToF32(bv) - f16BitsToF32(ov));
                    try std.testing.expect(diff < 1e-3);
                }
            }
        }
    }
}

test "hi2_v5_kfirst_gemv_i8_rows handles -128 codebook entries identically across W=4, 8, 16" {
    const allocator = std.testing.allocator;
    const r_total: usize = 64;
    const k_cols: usize = 64;
    const nw: usize = k_cols / 8;

    const cb4_bytes = [16]i8{ -128, -96, -64, -48, -32, -16, -8, -1, 0, 1, 8, 16, 32, 48, 64, 127 };
    const cb4_i8: [4]u32 = @bitCast(cb4_bytes);

    var codes = try allocator.alloc(u32, nw * 64);
    defer allocator.free(codes);
    for (0..nw) |wi| {
        for (0..64) |r| {
            // Mix code 0 (-128) with other indices across low and high nibbles.
            const c0: u32 = @intCast((wi + r) % 4);
            const c1: u32 = 0; // explicitly force -128 codebook lookup
            codes[wi * 64 + r] = c0 | (c1 << 4) | (c0 << 8) | (c1 << 12) | (c1 << 16) | (c0 << 20) | (c0 << 24) | (c1 << 28);
        }
    }
    const block_off = [_]u32{0};
    const block_nbits = [_]u8{4};
    var row_scale: [64]f32 = undefined;
    for (0..64) |r| row_scale[r] = 0.25 + @as(f32, @floatFromInt(r)) * 0.01;

    var x_i8: [64]i8 = undefined;
    for (0..64) |j| {
        x_i8[j] = switch (j % 4) {
            0 => -1,
            1 => -128,
            2 => 127,
            else => -7,
        };
    }

    var expected: [64]f32 = @splat(0.0);
    for (0..nw) |wi| {
        const xp = x_i8[wi * 8 ..][0..8];
        for (0..64) |r| {
            const w = codes[wi * 64 + r];
            var s: i32 = 0;
            for (0..4) |b| {
                const bv = (w >> @intCast(b * 8)) & 0xFF;
                s += @as(i32, cb4_bytes[bv & 0xF]) * @as(i32, xp[b]);
                s += @as(i32, cb4_bytes[(bv >> 4) & 0xF]) * @as(i32, xp[4 + b]);
            }
            expected[r] += @as(f32, @floatFromInt(s));
        }
    }
    const x_scale: f32 = 0.5;
    for (0..64) |r| expected[r] *= row_scale[r] * x_scale;

    inline for ([_]comptime_int{ 4, 8, 16 }) |W| {
        const vt = kernels_isa.makeVtable(W);
        var out_f32: [64]f32 = @splat(0.0);
        vt.hi2_v5_kfirst_gemv_i8_rows(
            &x_i8,
            x_scale,
            codes.ptr,
            &block_off,
            &block_nbits,
            &row_scale,
            &cb4_i8,
            0,
            0,
            0,
            &out_f32,
            null,
            r_total,
            k_cols,
            0,
            1,
        );
        for (0..64) |r| {
            try std.testing.expectEqual(expected[r], out_f32[r]);
        }
    }
}

test "hi2_v5_kfirst_gemv_i8_rows decodes 3-bit cb3_neg and cb3_pos against packCodesV5 reference across W=4, 8, 16" {
    const allocator = std.testing.allocator;
    const r_total: usize = 64;
    const k_cols: usize = 64;
    const ng: usize = k_cols / 32; // 2 groups of 32 columns, 3 words/group -> 6 words/row

    const cb3 = [8]i8{ -101, -63, -29, -7, 11, 31, 67, 109 };
    const p3 = hi2_v5.packCb3I8(cb3);

    var asc_codes = try allocator.alloc(u8, r_total * k_cols);
    defer allocator.free(asc_codes);
    var row_words: [ng * 3]u32 = undefined;
    var kfirst_codes = try allocator.alloc(u32, ng * 3 * 64);
    defer allocator.free(kfirst_codes);

    for (0..r_total) |r| {
        const row_c = asc_codes[r * k_cols ..][0..k_cols];
        for (0..k_cols) |k| {
            row_c[k] = @intCast((r * 3 + k) % 8);
        }
        try hi2_v5.packCodesV5(row_c, 3, &row_words);
        for (0..ng * 3) |wi| {
            kfirst_codes[wi * 64 + r] = row_words[wi];
        }
    }

    const block_off = [_]u32{0};
    const block_nbits = [_]u8{3};
    var row_scale: [64]f32 = undefined;
    for (0..64) |r| row_scale[r] = 0.125 + @as(f32, @floatFromInt(r)) * 0.01;

    var x_i8: [64]i8 = undefined;
    for (0..64) |k| {
        x_i8[k] = @as(i8, @intCast(@as(i32, @intCast((k * 13) % 91)) - 45));
    }

    const x_scale: f32 = 0.75;
    var expected: [64]f32 = undefined;
    for (0..r_total) |r| {
        var acc: i32 = 0;
        for (0..k_cols) |k| {
            acc += @as(i32, cb3[asc_codes[r * k_cols + k]]) * @as(i32, x_i8[k]);
        }
        expected[r] = @as(f32, @floatFromInt(acc)) * (row_scale[r] * x_scale);
    }

    const dummy_cb4: [4]u32 = @splat(0);
    inline for ([_]comptime_int{ 4, 8, 16 }) |W| {
        const vt = kernels_isa.makeVtable(W);
        var out_f32: [64]f32 = @splat(0.0);
        vt.hi2_v5_kfirst_gemv_i8_rows(
            &x_i8,
            x_scale,
            kfirst_codes.ptr,
            &block_off,
            &block_nbits,
            &row_scale,
            &dummy_cb4,
            p3.pos,
            p3.neg,
            0,
            &out_f32,
            null,
            r_total,
            k_cols,
            0,
            1,
        );
        for (0..r_total) |r| {
            try std.testing.expectEqual(expected[r], out_f32[r]);
        }
    }
}

fn testPackV5KFirst4b(
    allocator: std.mem.Allocator,
    codes_rm: []const u8,
    rows: usize,
    cols: usize,
) !struct { codes: []u32, block_off: []u32, block_nbits: []u8 } {
    const gr = (rows + 63) / 64;
    const wr = cols / 8;
    const codes = try allocator.alloc(u32, gr * wr * 64);
    @memset(codes, 0);
    const block_off = try allocator.alloc(u32, gr + 1);
    const block_nbits = try allocator.alloc(u8, gr);
    for (0..gr) |g| {
        block_off[g] = @intCast(g * wr * 64);
        block_nbits[g] = 4;
        for (0..64) |r_in_g| {
            const r = g * 64 + r_in_g;
            if (r >= rows) continue;
            for (0..wr) |wi| {
                const base = wi * 8;
                var w: u32 = 0;
                for (0..4) |b| {
                    const c0: u32 = codes_rm[r * cols + base + b];
                    const c1: u32 = codes_rm[r * cols + base + 4 + b];
                    w |= ((c0 | (c1 << 4)) << @intCast(b * 8));
                }
                codes[block_off[g] + wi * 64 + r_in_g] = w;
            }
        }
    }
    block_off[gr] = @intCast(gr * wr * 64);
    return .{ .codes = codes, .block_off = block_off, .block_nbits = block_nbits };
}

fn testQuantF64Global(
    allocator: std.mem.Allocator,
    src: []const f64,
    col_seed: u32,
    col_off: u32,
    rot_in: u16,
    dst_i8: []i8,
) !f64 {
    const buf = try allocator.alloc(f64, src.len);
    defer allocator.free(buf);
    for (src, 0..) |v, c| buf[c] = v * @as(f64, colSign(col_seed, col_off + @as(u32, @intCast(c))));
    const inv_s = 1.0 / @sqrt(@as(f64, @floatFromInt(rot_in)));
    var off: usize = 0;
    while (off < src.len) : (off += rot_in) {
        var step: usize = 1;
        while (step < rot_in) : (step *= 2) {
            var i: usize = 0;
            while (i < rot_in) : (i += 2 * step) {
                for (0..step) |j| {
                    const a = buf[off + i + j];
                    const b = buf[off + i + step + j];
                    buf[off + i + j] = a + b;
                    buf[off + i + step + j] = a - b;
                }
            }
        }
        for (0..rot_in) |j| buf[off + j] *= inv_s;
    }
    var amax: f64 = 0.0;
    for (buf) |v| amax = @max(amax, @abs(v));
    const sc = amax / 127.0;
    const inv = if (amax > 0.0) (127.0 / amax) else 0.0;
    for (buf, 0..) |v, c| {
        dst_i8[c] = @intFromFloat(std.math.clamp(@round(v * inv), -127.0, 127.0));
    }
    return sc;
}

test "computeColdExpertHi2V5KFirst parity vs FP64 oracle across W=4,8,16" {
    const allocator = std.testing.allocator;
    const hidden: usize = 256;
    const inter: usize = 128;

    var prng = std.Random.DefaultPrng.init(0x55AA1234);
    const rng = prng.random();

    const x_f16 = try allocator.alloc(u16, hidden);
    defer allocator.free(x_f16);
    for (x_f16) |*p| p.* = f32ToF16Bits((rng.float(f32) - 0.5) * 2.0);

    const gu_codes = try allocator.alloc(u8, 2 * inter * hidden);
    defer allocator.free(gu_codes);
    for (gu_codes) |*p| p.* = rng.intRangeLessThan(u8, 0, 16);

    const dn_codes = try allocator.alloc(u8, hidden * inter);
    defer allocator.free(dn_codes);
    for (dn_codes) |*p| p.* = rng.intRangeLessThan(u8, 0, 16);

    const gu_rs = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(gu_rs);
    for (gu_rs) |*p| p.* = 0.01 + rng.float(f32) * 0.04;

    const dn_rs = try allocator.alloc(f32, hidden);
    defer allocator.free(dn_rs);
    for (dn_rs) |*p| p.* = 0.01 + rng.float(f32) * 0.04;

    const pk13 = try testPackV5KFirst4b(allocator, gu_codes, 2 * inter, hidden);
    defer allocator.free(pk13.codes);
    defer allocator.free(pk13.block_off);
    defer allocator.free(pk13.block_nbits);

    const pk2 = try testPackV5KFirst4b(allocator, dn_codes, hidden, inter);
    defer allocator.free(pk2.codes);
    defer allocator.free(pk2.block_off);
    defer allocator.free(pk2.block_nbits);

    const x_f64 = try allocator.alloc(f64, hidden);
    defer allocator.free(x_f64);
    for (x_f16, 0..) |h, i| x_f64[i] = f16BitsToF64(h);
    const x_i8 = try allocator.alloc(i8, hidden);
    defer allocator.free(x_i8);
    const x_sc = try testQuantF64Global(allocator, x_f64, SEED_COL, 0, 256, x_i8);

    const gu_ref = try allocator.alloc(f64, 2 * inter);
    defer allocator.free(gu_ref);
    for (0..(2 * inter)) |r| {
        var acc: i64 = 0;
        for (0..hidden) |c| {
            acc += @as(i64, x_i8[c]) * @as(i64, kernels_isa.GAUSS_LM_I8_4[gu_codes[r * hidden + c]]);
        }
        gu_ref[r] = @as(f64, @floatFromInt(acc)) * x_sc * @as(f64, gu_rs[r]);
    }

    const swi_ref = try allocator.alloc(f64, inter);
    defer allocator.free(swi_ref);
    for (0..inter) |c| {
        const g = f16BitsToF64(f64ToF16Bits(gu_ref[c]));
        const u = f16BitsToF64(f64ToF16Bits(gu_ref[inter + c]));
        const s = 1.0 / (1.0 + @exp(-g));
        swi_ref[c] = f16BitsToF64(f64ToF16Bits((g * s) * u));
    }
    const act_i8 = try allocator.alloc(i8, inter);
    defer allocator.free(act_i8);
    const act_sc = try testQuantF64Global(allocator, swi_ref, SEED_COL, 64, 128, act_i8);

    const out_ref = try allocator.alloc(f64, hidden);
    defer allocator.free(out_ref);
    for (0..hidden) |r| {
        var acc: i64 = 0;
        for (0..inter) |c| {
            acc += @as(i64, act_i8[c]) * @as(i64, kernels_isa.GAUSS_LM_I8_4[dn_codes[r * inter + c]]);
        }
        out_ref[r] = @as(f64, @floatFromInt(acc)) * act_sc * @as(f64, dn_rs[r]);
    }

    var ws = try CpuTailWorkspace.init(allocator, 2, 2, hidden, inter);
    defer ws.deinit();
    const out_f16 = try allocator.alloc(u16, hidden);
    defer allocator.free(out_f16);
    const out_f32 = try allocator.alloc(f32, hidden);
    defer allocator.free(out_f32);

    var cb4: [4]u32 = @splat(0);
    for (0..4) |wi| {
        for (0..4) |bi| {
            const b: u8 = @bitCast(kernels_isa.GAUSS_LM_I8_4[wi * 4 + bi]);
            cb4[wi] |= @as(u32, b) << @intCast(bi * 8);
        }
    }

    const pool = try ThreadPool.init(allocator, 4);
    defer pool.deinit();

    const job = Hi2V5KFirstExpertJob{
        .w13_codes = pk13.codes.ptr,
        .w13_block_off = pk13.block_off.ptr,
        .w13_block_nbits = pk13.block_nbits.ptr,
        .w13_row_scale = gu_rs.ptr,
        .w13_inv_col_scale = null,
        .w13_cb2_i8 = 0,
        .w13_cb3_pos_i8 = 0,
        .w13_cb3_neg_i8 = 0,
        .w13_cb4_i8 = cb4,
        .w13_rot_in = 256,
        .w13_rot_out = 1,
        .w13_col_off = 0,
        .w13_row_off = 0,
        .w2_codes = pk2.codes.ptr,
        .w2_block_off = pk2.block_off.ptr,
        .w2_block_nbits = pk2.block_nbits.ptr,
        .w2_row_scale = dn_rs.ptr,
        .w2_inv_col_scale = null,
        .w2_cb2_i8 = 0,
        .w2_cb3_pos_i8 = 0,
        .w2_cb3_neg_i8 = 0,
        .w2_cb4_i8 = cb4,
        .w2_rot_in = 128,
        .w2_rot_out = 1,
        .w2_col_off = 64,
        .w2_row_off = 0,
        .row_off_gate = 0,
        .row_off_up = inter,
        .token_idx = 0,
    };

    inline for ([_]comptime_int{ 4, 8, 16 }) |W| {
        const vt = kernels_isa.makeVtable(W);
        computeColdExpertHi2V5KFirst(pool, &vt, &ws, x_f16.ptr, job, out_f16.ptr, hidden, inter);
        for (0..hidden) |i| out_f32[i] = f16BitsToF32(out_f16[i]);
        try std.testing.expect(relL2(out_f32, out_ref) < 2e-3);
    }
}

test "computeColdExpertsHi2V6Batch parity vs FP64 oracle (SoA plain8 + outer_svh rot_out)" {
    const allocator = std.testing.allocator;
    const hidden: usize = 128;
    const inter: usize = 128;
    const cid: u8 = codebooks.PLAIN8_CODE_ID;

    var prng = std.Random.DefaultPrng.init(0xC0DED006);
    const rng = prng.random();

    const x_f16 = try allocator.alloc(u16, 2 * hidden);
    defer allocator.free(x_f16);
    for (x_f16) |*p| p.* = f32ToF16Bits((rng.float(f32) - 0.5) * 2.0);

    const w13_n_rt = (2 * inter) / 16;
    const w13_n_kt = hidden / 16;
    const w13_i8 = try allocator.alloc(i8, 2 * inter * hidden);
    defer allocator.free(w13_i8);
    for (w13_i8) |*p| p.* = @intCast(rng.intRangeAtMost(i32, -64, 64));

    const w13_soa = try allocator.alloc(u32, w13_n_rt * 64 * w13_n_kt);
    defer allocator.free(w13_soa);
    for (0..w13_n_rt) |rt| {
        for (0..w13_n_kt) |kt| {
            for (0..64) |wi| {
                const tr = wi / 4;
                const tc = (wi % 4) * 4;
                const row = rt * 16 + tr;
                const col = kt * 16 + tc;
                var w: u32 = 0;
                for (0..4) |b| {
                    const byte: u8 = @bitCast(w13_i8[row * hidden + col + b]);
                    w |= @as(u32, byte) << @intCast(b * 8);
                }
                w13_soa[(rt * 64 + wi) * w13_n_kt + kt] = w;
            }
        }
    }

    const w13_rs = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(w13_rs);
    for (w13_rs) |*p| p.* = 0.02 + rng.float(f32) * 0.03;

    const w2_n_rt = hidden / 16;
    const w2_n_kt = inter / 16;
    const w2_i8 = try allocator.alloc(i8, hidden * inter);
    defer allocator.free(w2_i8);
    for (w2_i8) |*p| p.* = @intCast(rng.intRangeAtMost(i32, -64, 64));

    const w2_soa = try allocator.alloc(u32, w2_n_rt * 64 * w2_n_kt);
    defer allocator.free(w2_soa);
    for (0..w2_n_rt) |rt| {
        for (0..w2_n_kt) |kt| {
            for (0..64) |wi| {
                const tr = wi / 4;
                const tc = (wi % 4) * 4;
                const row = rt * 16 + tr;
                const col = kt * 16 + tc;
                var w: u32 = 0;
                for (0..4) |b| {
                    const byte: u8 = @bitCast(w2_i8[row * inter + col + b]);
                    w |= @as(u32, byte) << @intCast(b * 8);
                }
                w2_soa[(rt * 64 + wi) * w2_n_kt + kt] = w;
            }
        }
    }

    const w2_rs = try allocator.alloc(f32, hidden);
    defer allocator.free(w2_rs);
    for (w2_rs) |*p| p.* = 0.02 + rng.float(f32) * 0.03;

    const x1_f64 = try allocator.alloc(f64, hidden);
    defer allocator.free(x1_f64);
    for (0..hidden) |i| x1_f64[i] = f16BitsToF64(x_f16[hidden + i]);
    const x1_i8 = try allocator.alloc(i8, hidden);
    defer allocator.free(x1_i8);
    const x1_sc = try testQuantF64Global(allocator, x1_f64, SEED_COL, 16, 128, x1_i8);

    const gu_ref = try allocator.alloc(f64, 2 * inter);
    defer allocator.free(gu_ref);
    for (0..(2 * inter)) |r| {
        var acc: i64 = 0;
        for (0..hidden) |c| acc += @as(i64, x1_i8[c]) * @as(i64, w13_i8[r * hidden + c]);
        gu_ref[r] = @as(f64, @floatFromInt(acc)) * x1_sc * @as(f64, w13_rs[r]);
    }
    const swi_ref = try allocator.alloc(f64, inter);
    defer allocator.free(swi_ref);
    for (0..inter) |c| {
        const g = f16BitsToF64(f64ToF16Bits(gu_ref[c]));
        const u = f16BitsToF64(f64ToF16Bits(gu_ref[inter + c]));
        swi_ref[c] = f16BitsToF64(f64ToF16Bits((g / (1.0 + @exp(-g))) * u));
    }
    const act_i8 = try allocator.alloc(i8, inter);
    defer allocator.free(act_i8);
    const act_sc = try testQuantF64Global(allocator, swi_ref, SEED_COL, 32, 128, act_i8);

    const out_pre = try allocator.alloc(f64, hidden);
    defer allocator.free(out_pre);
    for (0..hidden) |r| {
        var acc: i64 = 0;
        for (0..inter) |c| acc += @as(i64, act_i8[c]) * @as(i64, w2_i8[r * inter + c]);
        out_pre[r] = @as(f64, @floatFromInt(acc)) * act_sc;
    }
    fwht128InplaceF64(out_pre[0..128]);
    const out_ref = try allocator.alloc(f64, hidden);
    defer allocator.free(out_ref);
    for (0..hidden) |r| {
        out_ref[r] = out_pre[r] * @as(f64, colSign(SEED_ROW, @intCast(r))) * @as(f64, w2_rs[r]);
    }

    var ws = try CpuTailWorkspace.init(allocator, 2, 4, hidden, inter);
    defer ws.deinit();
    const out_f16 = try allocator.alloc(u16, 2 * hidden);
    defer allocator.free(out_f16);
    const out_f32 = try allocator.alloc(f32, hidden);
    defer allocator.free(out_f32);

    const pool = try ThreadPool.init(allocator, 4);
    defer pool.deinit();

    const base_job = Hi2V6ExpertJob{
        .w13_codes = w13_soa.ptr,
        .w13_tile_off = null,
        .w13_tile_cid = null,
        .w13_row_scale = w13_rs.ptr,
        .w13_blk_scale = null,
        .w13_cb3_a_words = .{ 0, 0 },
        .w13_cb3_b_words = .{ 0, 0 },
        .w13_uniform_cid = cid,
        .w13_n_words = 64,
        .w13_rot_in = 128,
        .w13_rot_out = 1,
        .w13_flags = 1 | 8,
        .w13_col_off = 16,
        .w13_row_off = 0,
        .w13_col_seed = SEED_COL,
        .w13_row_seed = SEED_ROW,
        .w13_blk_k = 0,
        .w2_codes = w2_soa.ptr,
        .w2_tile_off = null,
        .w2_tile_cid = null,
        .w2_row_scale = w2_rs.ptr,
        .w2_blk_scale = null,
        .w2_cb3_a_words = .{ 0, 0 },
        .w2_cb3_b_words = .{ 0, 0 },
        .w2_uniform_cid = cid,
        .w2_n_words = 64,
        .w2_rot_in = 128,
        .w2_rot_out = 128,
        .w2_flags = 1 | 4,
        .w2_col_off = 32,
        .w2_row_off = 0,
        .w2_col_seed = SEED_COL,
        .w2_row_seed = SEED_ROW,
        .w2_blk_k = 0,
        .row_off_gate = 0,
        .row_off_up = inter,
        .token_idx = 0,
    };
    var job1 = base_job;
    job1.token_idx = 1;
    const jobs = [_]Hi2V6ExpertJob{ base_job, job1 };

    inline for ([_]comptime_int{ 4, 8, 16 }) |W| {
        const vt = kernels_isa.makeVtable(W);
        computeColdExpertsHi2V6Batch(pool, &vt, &ws, x_f16.ptr, hidden, &jobs, out_f16.ptr, hidden, hidden, inter);
        for (0..hidden) |i| out_f32[i] = f16BitsToF32(out_f16[hidden + i]);
        try std.testing.expect(relL2(out_f32, out_ref) < 2e-3);
    }
}
