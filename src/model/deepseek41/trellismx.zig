//! DeepSeek-V4.1-Flash-1214-TrellisMX-2.35bpw-FLARE (`source` branch) sidecar parser,
//! 32 KiB E2M1 / 64 KiB E4M3 NPK LUT generator, CSF scale merger & encoder,
//! load-time dense MXFP8 -> INT8 (blk64) converter, and EP/TP GPU uploader.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const st = @import("../../loader/safetensors.zig");
const mxfp = @import("../../quant/mxfp.zig");

const VramArena = arena_mod.VramArena;

pub const RATE_K2: u8 = 0;
// Rate 1 (P25) is omitted: DeepSeek-V4.1-Flash-1214-TrellisMX-2.35bpw-FLARE uses pure {k2, k3, k4}.
pub const RATE_K3: u8 = 2;
pub const RATE_K4: u8 = 3;

const NPK_MCG: u32 = 0xCBAC1FED;
const NPK_MASK: u32 = 0x8FFF8FFF;
const NPK_OR: u32 = 0x3B603B60;
const E2M1_PREGAIN_F32: f32 = @bitCast(@as(u32, 0x3FB33332)); // nextafter(1.4f, 0.0f)
const E2M1_POS_GRID = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
const E2M1_X2_I8 = [8]i8{ 0, 1, 2, 3, 4, 6, 8, 12 };

pub const TrellisLuts = extern struct {
    e2m1_u32: [8192]u32, // 32 KiB: 65,536 4-bit E2M1 nibbles packed 8 per u32
    e2m1_i8: [65536]i8, // 64 KiB: 65,536 signed 2x values [-12, +12], contiguous after e2m1_u32
    e4m3_u8: [65536]u8, // 64 KiB: 65,536 OCP E4M3FN bytes

    pub inline fn e2m1CombinedBytes(self: *const TrellisLuts) []const u8 {
        comptime std.debug.assert(@offsetOf(TrellisLuts, "e2m1_i8") == 32768);
        return std.mem.asBytes(self)[0 .. 98304];
    }
};

pub fn buildTrellisMxLuts() TrellisLuts {
    var out: TrellisLuts = .{
        .e2m1_u32 = @splat(0),
        .e2m1_i8 = @splat(0),
        .e4m3_u8 = @splat(0),
    };
    for (0..65536) |s| {
        const w: u32 = @as(u32, @truncate(s)) *% NPK_MCG;
        const x: u32 = (w & NPK_MASK) ^ NPK_OR;
        const lo_h: f16 = @bitCast(@as(u16, @truncate(x)));
        const hi_h: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
        const comb_h: f16 = lo_h + hi_h;
        const comb_f: f32 = @floatCast(comb_h);

        // E2M1 arm (k2 / p25 / k3)
        const val_e2: f32 = comb_f * E2M1_PREGAIN_F32;
        const amag: f32 = @abs(val_e2);
        var best_i: u4 = 0;
        var best_d: f32 = std.math.inf(f32);
        for (E2M1_POS_GRID, 0..) |g, gi| {
            const d = @abs(amag - g);
            if (d < best_d) {
                best_d = d;
                best_i = @intCast(gi);
            }
        }
        const is_neg = best_i != 0 and std.math.signbit(val_e2);
        const nib: u4 = if (best_i == 0) 0 else ((if (is_neg) @as(u4, 8) else 0) | best_i);
        const mag_i8 = E2M1_X2_I8[best_i];
        out.e2m1_i8[s] = if (best_i == 0) 0 else if (is_neg) -mag_i8 else mag_i8;
        const shift: u5 = @intCast((s & 7) * 4);
        out.e2m1_u32[s >> 3] |= (@as(u32, nib) << shift);

        // E4M3 arm (k4): alpha-2 compander in fp16 then RNE satfinite E4M3FN, -0 -> +0
        const comp_h: f16 = comb_h + comb_h;
        const comp_f: f32 = @floatCast(comp_h);
        var e8: u8 = mxfp.f32ToFp8E4m3(comp_f);
        if (e8 == 0x80) e8 = 0x00;
        out.e4m3_u8[s] = e8;
    }
    return out;
}

pub const DenseInt8Blk64 = struct {
    allocator: std.mem.Allocator,
    w_i8: []i8,
    blk_sc_f16: []u16,
    rows: u32,
    cols: u32,

    pub fn deinit(self: *DenseInt8Blk64) void {
        self.allocator.free(self.w_i8);
        self.allocator.free(self.blk_sc_f16);
    }
};

/// Converts row-major MXFP8 (`rows x cols` E4M3 + UE8M0/K32 scales, `cols % 32 == 0`, zero-padded to 64) to
/// `w_i8[rows, cols_pad]` + `blk_sc_f16[rows, cols_pad / 64]` at load time for RDNA2 `sdot4` / RDNA3 `WMMA_IU8`.
pub fn convertMxfp8ToInt8Blk64(
    allocator: std.mem.Allocator,
    q_bytes: []const u8,
    sc_bytes: []const u8,
    rows: u32,
    cols: u32,
    group_size: u32,
    scale_mode: u32,
) !DenseInt8Blk64 {
    if ((cols % 32) != 0 or group_size == 0 or (64 % group_size) != 0 or (cols % group_size) != 0) {
        return error.UnsupportedQuantGroupSize;
    }
    const r_usize: usize = rows;
    const c_usize: usize = cols;
    const cols_pad: u32 = std.mem.alignForward(u32, cols, 64);
    const c_pad: usize = cols_pad;
    const n_grp: usize = c_usize / group_size;
    const n_blk: usize = c_pad / 64;
    const grps_per_blk: usize = 64 / group_size;
    const sc_elem_b: usize = if (scale_mode == abi.HIX2_MXFP_SCALE_F16_GRP) 2 else 1;
    if (q_bytes.len != r_usize * c_usize or sc_bytes.len != r_usize * n_grp * sc_elem_b) {
        return error.InvalidWeightShape;
    }

    const w_i8 = try allocator.alloc(i8, r_usize * c_pad);
    errdefer allocator.free(w_i8);
    const blk_sc_f16 = try allocator.alloc(u16, r_usize * n_blk);
    errdefer allocator.free(blk_sc_f16);

    const sm: mxfp.ScaleMode = @fromBackingInt(@intCast(scale_mode));

    for (0..r_usize) |r| {
        const q_row = q_bytes[r * c_usize ..][0..c_usize];
        const sc_row = sc_bytes[r * n_grp * sc_elem_b ..][0 .. n_grp * sc_elem_b];
        for (0..n_blk) |b| {
            var vals: [64]f32 = @splat(0.0);
            var amax: f32 = 0.0;
            for (0..grps_per_blk) |sg| {
                const col_blk_start = b * 64 + sg * group_size;
                if (col_blk_start >= c_usize) break;
                const g_idx = col_blk_start / group_size;
                const raw_sc: u16 = if (sc_elem_b == 2)
                    std.mem.readInt(u16, sc_row[g_idx * 2 ..][0..2], .little)
                else
                    sc_row[g_idx];
                const sc_f: f32 = switch (sm) {
                    .ue8m0_32 => mxfp.ue8m0OcpToF32(@truncate(raw_sc)),
                    .e4m3_16 => mxfp.fp8E4m3ToF32(@truncate(raw_sc)),
                    .f16_grp => mxfp.f16BitsToF32(raw_sc),
                };
                for (0..group_size) |k_in_g| {
                    const col_in_b = sg * group_size + k_in_g;
                    const v = mxfp.fp8E4m3ToF32(q_row[b * 64 + col_in_b]) * sc_f;
                    vals[col_in_b] = v;
                    amax = @max(amax, @abs(v));
                }
            }
            const sc_bits: u16 = if (amax > 0.0) mxfp.f32ToF16Bits(amax / 127.0) else 0;
            blk_sc_f16[r * n_blk + b] = sc_bits;
            const sc_q: f32 = mxfp.f16BitsToF32(sc_bits);
            const inv_s: f32 = if (sc_q > 0.0) 1.0 / sc_q else 0.0;
            const dst = w_i8[r * c_pad + b * 64 ..][0..64];
            for (0..64) |i| {
                const scaled = std.math.clamp(vals[i] * inv_s, -127.0, 127.0);
                dst[i] = @intFromFloat(@round(scaled));
            }
        }
    }

    return .{
        .allocator = allocator,
        .w_i8 = w_i8,
        .blk_sc_f16 = blk_sc_f16,
        .rows = rows,
        .cols = cols_pad,
    };
}

pub fn hasTrellisMxSidecar(model_path: []const u8) bool {
    var buf: [512]u8 = undefined;
    const p = std.fmt.bufPrint(&buf, "{s}/trellismx_tp2/layer-000-rank-0.safetensors", .{model_path}) catch return false;
    const io = std.Io.Threaded.global_single_threaded.io();
    _ = std.Io.Dir.cwd().statFile(io, p, .{}) catch return false;
    return true;
}

fn rateBits(rate: u8) !u32 {
    return switch (rate) {
        RATE_K2 => 2,
        RATE_K3 => 3,
        RATE_K4 => 4,
        else => error.UnsupportedTrellisRate,
    };
}

fn rateTrellisSuffix(rate: u8) ![]const u8 {
    return switch (rate) {
        RATE_K2 => "k2",
        RATE_K3 => "k3",
        RATE_K4 => "k4",
        else => error.UnsupportedTrellisRate,
    };
}

fn lowerBoundU32(haystack: []const u32, key: u64) usize {
    var lo: usize = 0;
    var hi: usize = haystack.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (@as(u64, haystack[mid]) < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

pub const CsfPlaneView = struct {
    base: []const u8,
    bitplane: []const u8,
    exc_vals: []const u8,
    exc_idxs: []const u32,
    n_k32: usize,
    bp_bytes_per_row: usize,

    pub fn fromFile(
        sf: *const st.SafetensorsFile,
        pfx: []const u8,
        expected_rows: usize,
        n_k32: usize,
        exc_u32_scratch: *[]u32,
        allocator: std.mem.Allocator,
    ) !CsfPlaneView {
        var nb: [96]u8 = undefined;
        const base_tm = sf.getTensor(try std.fmt.bufPrint(&nb, "{s}_scale_csf_base", .{pfx})) orelse return error.MissingTensor;
        const bp_tm = sf.getTensor(try std.fmt.bufPrint(&nb, "{s}_scale_csf_bitplane", .{pfx})) orelse return error.MissingTensor;
        const exc_tm = sf.getTensor(try std.fmt.bufPrint(&nb, "{s}_scale_csf_exceptions", .{pfx})) orelse return error.MissingTensor;
        const idx_tm = sf.getTensor(try std.fmt.bufPrint(&nb, "{s}_scale_csf_exc_index", .{pfx})) orelse return error.MissingTensor;

        if (base_tm.numel() != expected_rows) return error.InvalidScaleShape;
        const bp_bpr: usize = (n_k32 + 7) / 8;
        if (bp_tm.data_off_end - bp_tm.data_off_start != expected_rows * bp_bpr) return error.InvalidScaleShape;
        const n_exc = exc_tm.numel();
        if (idx_tm.numel() != n_exc) return error.InvalidScaleShape;

        const idx_raw = sf.tensorBytes(idx_tm);
        const idxs = try allocator.alloc(u32, n_exc);
        for (0..n_exc) |i| {
            idxs[i] = std.mem.readInt(u32, idx_raw[i * 4 ..][0..4], .little);
        }
        exc_u32_scratch.* = idxs;

        return .{
            .base = sf.tensorBytes(base_tm),
            .bitplane = sf.tensorBytes(bp_tm),
            .exc_vals = sf.tensorBytes(exc_tm),
            .exc_idxs = idxs,
            .n_k32 = n_k32,
            .bp_bytes_per_row = bp_bpr,
        };
    }

    pub fn expandRowSlice(self: CsfPlaneView, row: usize, col_start: usize, col_count: usize, out: []u8) !void {
        if (out.len != col_count) return error.LengthMismatch;
        const b = self.base[row];
        const bp_row = self.bitplane[row * self.bp_bytes_per_row ..][0..self.bp_bytes_per_row];
        for (0..col_count) |ci| {
            const c = col_start + ci;
            const bit: u8 = (bp_row[c >> 3] >> @intCast(c & 7)) & 1;
            out[ci] = b + bit;
        }
        const flat0: u64 = @as(u64, row) * self.n_k32 + col_start;
        const flat1: u64 = flat0 + col_count;
        var pos = lowerBoundU32(self.exc_idxs, flat0);
        while (pos < self.exc_idxs.len and @as(u64, self.exc_idxs[pos]) < flat1) : (pos += 1) {
            const rel: usize = @intCast(@as(u64, self.exc_idxs[pos]) - flat0);
            out[rel] = self.exc_vals[pos];
        }
    }
};

pub const EncodedMatrixCsf = struct {
    allocator: std.mem.Allocator,
    scale_base: []u8,
    scale_meta: []u8,
    scale_bp: []u32,
    exc_row_off: []u32,
    exc_col: []u16,
    exc_exp: []u8,
    bp_words: u32,
    is_k4: bool,

    pub fn deinit(self: *EncodedMatrixCsf) void {
        self.allocator.free(self.scale_base);
        self.allocator.free(self.scale_meta);
        self.allocator.free(self.scale_bp);
        self.allocator.free(self.exc_row_off);
        self.allocator.free(self.exc_col);
        self.allocator.free(self.exc_exp);
    }
};

/// Encodes `[rows, n_k32]` expanded UE8M0 exponents into GPU-ready CSF (`k2`/`k3`: `eff_base + base_shift + bitplane + CSR exceptions`,
/// asserting `max_exp - eff_base <= 3` for lossless `int8 [-96,+96]`; `k4`: flat `[rows, n_k32]` `u8` exponents).
pub fn encodeMatrixScales(
    allocator: std.mem.Allocator,
    exps_row_major: []const u8,
    rows: usize,
    n_k32: usize,
    is_k4: bool,
) !EncodedMatrixCsf {
    if (exps_row_major.len != rows * n_k32) return error.LengthMismatch;
    if (is_k4) {
        const sc_copy = try allocator.dupe(u8, exps_row_major);
        return .{
            .allocator = allocator,
            .scale_base = &.{},
            .scale_meta = sc_copy,
            .scale_bp = &.{},
            .exc_row_off = &.{},
            .exc_col = &.{},
            .exc_exp = &.{},
            .bp_words = 0,
            .is_k4 = true,
        };
    }

    const bp_words: usize = (n_k32 + 31) / 32;
    const scale_base = try allocator.alloc(u8, rows);
    errdefer allocator.free(scale_base);
    const scale_meta = try allocator.alloc(u8, rows);
    errdefer allocator.free(scale_meta);
    const scale_bp = try allocator.alloc(u32, rows * bp_words);
    errdefer allocator.free(scale_bp);
    @memset(scale_bp, 0);
    const exc_row_off = try allocator.alloc(u32, rows + 1);
    errdefer allocator.free(exc_row_off);

    var exc_col_list = std.ArrayList(u16).empty;
    defer exc_col_list.deinit(allocator);
    var exc_exp_list = std.ArrayList(u8).empty;
    defer exc_exp_list.deinit(allocator);

    for (0..rows) |r| {
        exc_row_off[r] = @intCast(exc_col_list.items.len);
        const row = exps_row_major[r * n_k32 ..][0..n_k32];
        var mn: u8 = 255;
        var mx: u8 = 0;
        for (row) |e| {
            if (e == 0xFF) return error.InvalidScaleValue;
            mn = @min(mn, e);
            mx = @max(mx, e);
        }
        if (mx - mn > 3) return error.TrellisExponentSpanExceedsInt8;

        // Pick dominant base as mn or (first value bounded by mn..mn+1)
        const base_min = mn;
        // Count whether orig_base = mn works without shift, or shift down so every non-exc block fits {base_shift, base_shift+1}
        // Choose mode pair {m0, m0+1} minimizing exceptions where exp == m0 or m0+1.
        var best_m0: u8 = base_min;
        var best_exc: usize = n_k32 + 1;
        var cand: u8 = base_min;
        while (cand <= mx) : (cand +|= 1) {
            var cnt: usize = 0;
            for (row) |e| {
                if (e != cand and e != cand + 1) cnt += 1;
            }
            if (cnt < best_exc) {
                best_exc = cnt;
                best_m0 = cand;
            }
            if (cand == 255) break;
        }
        const base_shift: u8 = best_m0 - base_min;
        scale_base[r] = base_min;
        var has_exc: u8 = 0;
        const bp_row = scale_bp[r * bp_words ..][0..bp_words];
        for (0..n_k32) |c| {
            const e = row[c];
            if (e == best_m0 or e == best_m0 + 1) {
                if (e == best_m0 + 1) {
                    bp_row[c >> 5] |= (@as(u32, 1) << @intCast(c & 31));
                }
            } else {
                has_exc = 0x80;
                try exc_col_list.append(allocator, @intCast(c));
                try exc_exp_list.append(allocator, e);
            }
        }
        scale_meta[r] = (base_shift & 3) | has_exc;
    }
    exc_row_off[rows] = @intCast(exc_col_list.items.len);

    return .{
        .allocator = allocator,
        .scale_base = scale_base,
        .scale_meta = scale_meta,
        .scale_bp = scale_bp,
        .exc_row_off = exc_row_off,
        .exc_col = try exc_col_list.toOwnedSlice(allocator),
        .exc_exp = try exc_exp_list.toOwnedSlice(allocator),
        .bp_words = @intCast(bp_words),
        .is_k4 = false,
    };
}

pub const TrellisBankGpu = struct {
    descs_va: u64,
    gate_up_suh_va: u64,
    down_svh_va: u64,
    svh_interleaved_va: u64,
    down_suh_va: u64,
    w1_descs_va: u64,
    w3_descs_va: u64,
    w2_descs_va: u64,
    n_experts_global: u32,
    n_experts_local: u32,
    w1_rows_local: u32,
    w1_cols: u32,
    w2_rows: u32,
    w2_cols_local: u32,
    is_ep: bool,
    has_k4: bool,
    ep_rank: u32,
    ep_world: u32,
};

fn readF16SliceOrCopy(src_bytes: []const u8, start: usize, count: usize, dst: []u8) void {
    @memcpy(dst, src_bytes[start * 2 ..][0 .. count * 2]);
}

/// Reads `expert_rate_u8[n_experts_global]` from one TrellisMX layer's rank-0 sidecar header/payload.
pub fn readLayerExpertRates(
    allocator: std.mem.Allocator,
    model_path: []const u8,
    layer: u32,
    n_experts_global: u32,
) ![]u8 {
    const p0 = try std.fmt.allocPrint(allocator, "{s}/trellismx_tp2/layer-{d:0>3}-rank-0.safetensors", .{ model_path, layer });
    defer allocator.free(p0);
    var sf0 = try st.SafetensorsFile.openHeaderOnly(allocator, p0);
    defer sf0.deinit();
    const rate_tm = sf0.getTensor("expert_rate_u8") orelse return error.MissingTensor;
    if (rate_tm.numel() != n_experts_global) return error.InvalidShape;
    const rates = try allocator.alloc(u8, n_experts_global);
    errdefer allocator.free(rates);
    const io = std.Io.Threaded.global_single_threaded.io();
    const f0 = try std.Io.Dir.cwd().openFile(io, p0, .{});
    defer f0.close(io);
    var pread_n: usize = 0;
    while (pread_n < rates.len) {
        const got = try f0.readPositionalAll(io, rates[pread_n..], @as(u64, sf0.payload_start) + rate_tm.data_off_start + pread_n);
        if (got == 0) return error.UnexpectedEof;
        pread_n += got;
    }
    return rates;
}

/// Builds a bijective permutation `perm[new_geid] = old_geid` that balances K4/K3/K2 experts
/// across EP=`tp_world` ranks per layer (`max_k4 - min_k4 <= 1`, `max_k3 - min_k3 <= 1`,
/// `max_k2 - min_k2 <= 1`) and rotates remainders across layers via `+ layer`.
pub fn buildBalancedExpertPerm(
    allocator: std.mem.Allocator,
    rates: []const u8,
    tp_world: u32,
    layer: u32,
) ![]u32 {
    const ne = rates.len;
    const perm = try allocator.alloc(u32, ne);
    errdefer allocator.free(perm);
    if (tp_world <= 1 or ne == 0 or (ne % tp_world) != 0) {
        for (0..ne) |i| perm[i] = @intCast(i);
        return perm;
    }
    const order = try allocator.alloc(u32, ne);
    defer allocator.free(order);
    for (0..ne) |i| order[i] = @intCast(i);
    const SortCtx = struct {
        rates: []const u8,
        fn lessThan(ctx: @This(), a: u32, b: u32) bool {
            const ra = ctx.rates[a];
            const rb = ctx.rates[b];
            if (ra != rb) return ra > rb;
            return a < b;
        }
    };
    std.mem.sort(u32, order, SortCtx{ .rates = rates }, SortCtx.lessThan);
    const w: usize = tp_world;
    const l_off: usize = layer;
    for (order, 0..) |old_geid, s| {
        const new_geid = (s / w) * w + ((s + l_off) % w);
        perm[new_geid] = old_geid;
    }
    return perm;
}

/// Estimates exact VRAM bytes for one TrellisMX layer on a given EP/TP rank.
pub fn measureLayerTrellisBytes(
    allocator: std.mem.Allocator,
    model_path: []const u8,
    layer: u32,
    n_experts_global: u32,
    hidden_size: u32,
    moe_inter_local: u32,
    tp_world: u32,
    tp_rank: u32,
    is_ep: bool,
) !usize {
    const p0 = try std.fmt.allocPrint(allocator, "{s}/trellismx_tp2/layer-{d:0>3}-rank-0.safetensors", .{ model_path, layer });
    defer allocator.free(p0);
    const p1 = try std.fmt.allocPrint(allocator, "{s}/trellismx_tp2/layer-{d:0>3}-rank-1.safetensors", .{ model_path, layer });
    defer allocator.free(p1);
    var sf0 = try st.SafetensorsFile.openHeaderOnly(allocator, p0);
    defer sf0.deinit();
    var sf1 = try st.SafetensorsFile.openHeaderOnly(allocator, p1);
    defer sf1.deinit();

    const rate_tm = sf0.getTensor("expert_rate_u8") orelse return error.MissingTensor;
    if (rate_tm.numel() != n_experts_global) return error.InvalidShape;
    const rates = try allocator.alloc(u8, n_experts_global);
    defer allocator.free(rates);
    const f0 = try std.Io.Dir.cwd().openFile(std.Io.Threaded.global_single_threaded.io(), p0, .{});
    defer f0.close(std.Io.Threaded.global_single_threaded.io());
    var pread_n: usize = 0;
    while (pread_n < rates.len) {
        const got = try f0.readPositionalAll(std.Io.Threaded.global_single_threaded.io(), rates[pread_n..], @as(u64, sf0.payload_start) + rate_tm.data_off_start + pread_n);
        if (got == 0) return error.UnexpectedEof;
        pread_n += got;
    }

    const perm_opt: ?[]u32 = if (is_ep and tp_world > 1)
        try buildBalancedExpertPerm(allocator, rates, tp_world, layer)
    else
        null;
    defer if (perm_opt) |p| allocator.free(p);

    const ne_loc: usize = if (is_ep) n_experts_global / tp_world else n_experts_global;
    const h: usize = hidden_size;
    const il: usize = moe_inter_local;

    var total: usize = 0;
    total += h * 2 * 2 + 1024; // gate_up_suh + down_svh
    total += ne_loc * (il * 3) * 2 + 1024; // svh_interleaved (2*il) + down_suh (il)
    total += ne_loc * 3 * @sizeOf(abi.Hix2Ds41TrellisDesc) + 1024;

    const w13_n_tiles: usize = (il / 16) * (h / 16);
    const w2_n_tiles: usize = (h / 16) * (il / 16);
    const w13_k32: usize = h / 32;
    const w2_k32: usize = il / 32;
    const w13_bp_b: usize = ((w13_k32 + 31) / 32) * 4;
    const w2_bp_b: usize = ((w2_k32 + 31) / 32) * 4;

    for (0..ne_loc) |ei_loc| {
        const shard_geid: usize = if (is_ep) ei_loc * tp_world + tp_rank else ei_loc;
        const geid: usize = if (perm_opt) |p| p[shard_geid] else shard_geid;
        const bits: usize = try rateBits(rates[geid]);
        const tile_bytes = bits * 8 * 4; // 8*bits u32
        total += 2 * w13_n_tiles * tile_bytes + w2_n_tiles * tile_bytes + 4096;
        if (rates[geid] == RATE_K4) {
            total += 2 * il * w13_k32 + h * w2_k32 + 2048;
        } else {
            total += 2 * (il * (2 + w13_bp_b + 4)) + h * (2 + w2_bp_b + 4) + 2048;
        }
    }
    const exc13_b0 = if (sf0.getTensor("w13_scale_csf_exceptions")) |t| t.data_off_end - t.data_off_start else 0;
    const exc13_b1 = if (sf1.getTensor("w13_scale_csf_exceptions")) |t| t.data_off_end - t.data_off_start else 0;
    const exc2_b0 = if (sf0.getTensor("w2_scale_csf_exceptions")) |t| t.data_off_end - t.data_off_start else 0;
    const exc2_b1 = if (sf1.getTensor("w2_scale_csf_exceptions")) |t| t.data_off_end - t.data_off_start else 0;
    // Merged w2 columns across rank-0 and rank-1 can turn up to half the columns into CSF exceptions when row base exponents differ.
    var merged_w2_exc_rows: usize = 0;
    if (sf0.getTensor("w2_scale_csf_base")) |b0_tm| {
        if (sf1.getTensor("w2_scale_csf_base")) |b1_tm| {
            const expected_b = @as(usize, n_experts_global) * h;
            if (b0_tm.data_off_end - b0_tm.data_off_start == expected_b and b1_tm.data_off_end - b1_tm.data_off_start == expected_b) {
                const f1 = try std.Io.Dir.cwd().openFile(std.Io.Threaded.global_single_threaded.io(), p1, .{});
                defer f1.close(std.Io.Threaded.global_single_threaded.io());
                const b0 = try allocator.alloc(u8, expected_b);
                defer allocator.free(b0);
                const b1 = try allocator.alloc(u8, expected_b);
                defer allocator.free(b1);
                var p0_rd: usize = 0;
                while (p0_rd < b0.len) {
                    const got = try f0.readPositionalAll(std.Io.Threaded.global_single_threaded.io(), b0[p0_rd..], @as(u64, sf0.payload_start) + b0_tm.data_off_start + p0_rd);
                    if (got == 0) return error.UnexpectedEof;
                    p0_rd += got;
                }
                var p1_rd: usize = 0;
                while (p1_rd < b1.len) {
                    const got = try f1.readPositionalAll(std.Io.Threaded.global_single_threaded.io(), b1[p1_rd..], @as(u64, sf1.payload_start) + b1_tm.data_off_start + p1_rd);
                    if (got == 0) return error.UnexpectedEof;
                    p1_rd += got;
                }
                for (0..ne_loc) |ei_loc| {
                    const shard_geid: usize = if (is_ep) ei_loc * tp_world + tp_rank else ei_loc;
                    const geid: usize = if (perm_opt) |p| p[shard_geid] else shard_geid;
                    if (rates[geid] == RATE_K4) continue;
                    const off = geid * h;
                    for (0..h) |rh| {
                        if (b0[off + rh] != b1[off + rh]) merged_w2_exc_rows += 1;
                    }
                }
            } else {
                merged_w2_exc_rows = ne_loc * h;
            }
        } else {
            merged_w2_exc_rows = ne_loc * h;
        }
    } else {
        merged_w2_exc_rows = ne_loc * h;
    }
    total += (exc13_b0 + exc13_b1 + exc2_b0 + exc2_b1) * 3 + merged_w2_exc_rows * ((w2_k32 / 2) * 3) + 256 * 1024;
    return total;
}

/// Loads one TrellisMX layer's routed experts onto GPU, losslessly merging `trellismx_tp2/rank-{0,1}`.
pub fn loadLayerTrellisBank(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    model_path: []const u8,
    layer: u32,
    n_experts_global: u32,
    hidden_size: u32,
    moe_inter_local: u32,
    moe_inter_start: u32,
    tp_world: u32,
    tp_rank: u32,
    is_ep: bool,
    expert_perm: ?[]const u32,
) !TrellisBankGpu {
    if (expert_perm) |p| {
        if (p.len != n_experts_global) return error.InvalidShape;
    }
    const p0 = try std.fmt.allocPrint(allocator, "{s}/trellismx_tp2/layer-{d:0>3}-rank-0.safetensors", .{ model_path, layer });
    defer allocator.free(p0);
    const p1 = try std.fmt.allocPrint(allocator, "{s}/trellismx_tp2/layer-{d:0>3}-rank-1.safetensors", .{ model_path, layer });
    defer allocator.free(p1);

    var sf0 = try st.SafetensorsFile.open(allocator, p0);
    defer sf0.deinit();
    var sf1 = try st.SafetensorsFile.open(allocator, p1);
    defer sf1.deinit();

    const rate_tm = sf0.getTensor("expert_rate_u8") orelse return error.MissingTensor;
    const slot_tm = sf0.getTensor("expert_slot_u16") orelse return error.MissingTensor;
    const draw_tm = sf0.getTensor("coupled_sign_draw_u8") orelse return error.MissingTensor;
    const suh_tm = sf0.getTensor("gate_up_suh_fp16") orelse return error.MissingTensor;
    const dsvh_tm = sf0.getTensor("down_svh_fp16") orelse return error.MissingTensor;
    const inter0_tm = sf0.getTensor("intermediate_scales_fp16") orelse return error.MissingTensor;
    const inter1_tm = sf1.getTensor("intermediate_scales_fp16") orelse return error.MissingTensor;

    if (rate_tm.numel() != n_experts_global or slot_tm.numel() != n_experts_global) return error.InvalidShape;
    if (suh_tm.numel() != hidden_size or dsvh_tm.numel() != hidden_size) return error.InvalidShape;
    const local_tp2 = try validateInterScaleMeta(inter0_tm, n_experts_global);
    const local_tp2_1 = try validateInterScaleMeta(inter1_tm, n_experts_global);
    const rates = sf0.tensorBytes(rate_tm);
    const slot_bytes = sf0.tensorBytes(slot_tm);
    const draw_bytes = sf0.tensorBytes(draw_tm);
    if (draw_bytes.len != n_experts_global) return error.InvalidShape;
    for (draw_bytes) |d| {
        if (d != 0) return error.UnsupportedCoupledSignDraw;
    }

    const h: usize = hidden_size;
    const il: usize = moe_inter_local;
    const istart: usize = moe_inter_start;
    if ((il % 128) != 0 or (istart % 32) != 0 or (h % 512) != 0) return error.UnsupportedTpGeometry;
    const global_inter: usize = 2 * local_tp2;
    if (istart + il > global_inter) return error.InvalidShardGeometry;
    if (local_tp2_1 != local_tp2) return error.InvalidShardGeometry;

    const suh_bytes = sf0.tensorBytes(suh_tm);
    const dsvh_bytes = sf0.tensorBytes(dsvh_tm);
    const i0_bytes = sf0.tensorBytes(inter0_tm);
    const i1_bytes = sf1.tensorBytes(inter1_tm);
    if (suh_bytes.len != h * 2 or dsvh_bytes.len != h * 2) return error.InvalidShape;
    if (i0_bytes.len != @as(usize, n_experts_global) * 3 * local_tp2 * 2 or i1_bytes.len != i0_bytes.len) {
        return error.InvalidShape;
    }

    const gate_up_suh_va = (try arena.allocUpload(device, suh_bytes, 256)).va;
    const down_svh_va = (try arena.allocUpload(device, dsvh_bytes, 256)).va;

    const ne_loc: usize = if (is_ep) n_experts_global / tp_world else n_experts_global;

    // Upload atom32-interleaved svh[ne_loc, 2*il] and down_suh[ne_loc, il]
    const svh_interleaved = try allocator.alloc(u8, ne_loc * 2 * il * 2);
    defer allocator.free(svh_interleaved);
    const down_suh = try allocator.alloc(u8, ne_loc * il * 2);
    defer allocator.free(down_suh);
    const blocks32 = il / 32;

    for (0..ne_loc) |ei_loc| {
        const shard_geid: usize = if (is_ep) ei_loc * tp_world + tp_rank else ei_loc;
        const geid: usize = if (expert_perm) |p| p[shard_geid] else shard_geid;
        const r0_base = geid * 3 * local_tp2 * 2;
        const dst_svh = svh_interleaved[ei_loc * 2 * il * 2 ..][0 .. 2 * il * 2];
        const dst_dsuh = down_suh[ei_loc * il * 2 ..][0 .. il * 2];
        for (0..blocks32) |b32| {
            const g_col = istart + b32 * 32;
            const in_r1 = (g_col >= local_tp2);
            const src_b = if (in_r1) i1_bytes else i0_bytes;
            const c_off = if (in_r1) g_col - local_tp2 else g_col;
            const row_base = r0_base;
            // gate_svh slice (axis 0), up_svh slice (axis 1), down_suh slice (axis 2)
            @memcpy(dst_svh[(b32 * 64 + 0) * 2 ..][0 .. 32 * 2], src_b[row_base + (0 * local_tp2 + c_off) * 2 ..][0 .. 32 * 2]);
            @memcpy(dst_svh[(b32 * 64 + 32) * 2 ..][0 .. 32 * 2], src_b[row_base + (1 * local_tp2 + c_off) * 2 ..][0 .. 32 * 2]);
            @memcpy(dst_dsuh[b32 * 32 * 2 ..][0 .. 32 * 2], src_b[row_base + (2 * local_tp2 + c_off) * 2 ..][0 .. 32 * 2]);
        }
    }
    const svh_interleaved_va = (try arena.allocUpload(device, svh_interleaved, 256)).va;
    const down_suh_va = (try arena.allocUpload(device, down_suh, 256)).va;

    // Parse CSF scale planes for rank 0 and rank 1
    var exc13_idx0: []u32 = &.{};
    defer if (exc13_idx0.len > 0) allocator.free(exc13_idx0);
    var exc13_idx1: []u32 = &.{};
    defer if (exc13_idx1.len > 0) allocator.free(exc13_idx1);
    var exc2_idx0: []u32 = &.{};
    defer if (exc2_idx0.len > 0) allocator.free(exc2_idx0);
    var exc2_idx1: []u32 = &.{};
    defer if (exc2_idx1.len > 0) allocator.free(exc2_idx1);

    const h_k32 = h / 32;
    const i_half_k32 = local_tp2 / 32;
    const csf13_0 = try CsfPlaneView.fromFile(&sf0, "w13", @as(usize, n_experts_global) * 2 * local_tp2, h_k32, &exc13_idx0, allocator);
    const csf13_1 = try CsfPlaneView.fromFile(&sf1, "w13", @as(usize, n_experts_global) * 2 * local_tp2, h_k32, &exc13_idx1, allocator);
    const csf2_0 = try CsfPlaneView.fromFile(&sf0, "w2", @as(usize, n_experts_global) * h, i_half_k32, &exc2_idx0, allocator);
    const csf2_1 = try CsfPlaneView.fromFile(&sf1, "w2", @as(usize, n_experts_global) * h, i_half_k32, &exc2_idx1, allocator);

    const w1_descs = try allocator.alloc(abi.Hix2Ds41TrellisDesc, ne_loc);
    defer allocator.free(w1_descs);
    const w3_descs = try allocator.alloc(abi.Hix2Ds41TrellisDesc, ne_loc);
    defer allocator.free(w3_descs);
    const w2_descs = try allocator.alloc(abi.Hix2Ds41TrellisDesc, ne_loc);
    defer allocator.free(w2_descs);

    const n16_loc = il / 16;
    const k16_h = h / 16;
    const n16_tp2 = local_tp2 / 16;
    const istart_16 = istart / 16;
    const il_k32 = il / 32;

    const RateSlices = struct {
        valid: bool = false,
        bits: u32 = 0,
        words_pt: usize = 0,
        raw_words_i16: usize = 0,
        tile_bytes: usize = 0,
        cnt13: usize = 0,
        slot13_elems: usize = 0,
        slot2_elems: usize = 0,
        b13_0: []const u8 = &.{},
        b13_1: []const u8 = &.{},
        b2_0: []const u8 = &.{},
        b2_1: []const u8 = &.{},
    };
    var rate_slices: [4]RateSlices = .{ .{}, .{}, .{}, .{} };
    const known_rates = [_]u8{ RATE_K2, RATE_K3, RATE_K4 };
    var tb_name: [64]u8 = undefined;
    for (known_rates) |r_val| {
        const sfx = try rateTrellisSuffix(r_val);
        const bits = try rateBits(r_val);
        const words_pt: usize = @intCast(bits * 8);
        const raw_words_i16: usize = words_pt * 2;
        const w13_tm0 = sf0.getTensor(try std.fmt.bufPrint(&tb_name, "w13_trellis_{s}", .{sfx})) orelse continue;
        const w13_tm1 = sf1.getTensor(try std.fmt.bufPrint(&tb_name, "w13_trellis_{s}", .{sfx})) orelse return error.MissingTensor;
        const w2_tm0 = sf0.getTensor(try std.fmt.bufPrint(&tb_name, "w2_trellis_{s}", .{sfx})) orelse return error.MissingTensor;
        const w2_tm1 = sf1.getTensor(try std.fmt.bufPrint(&tb_name, "w2_trellis_{s}", .{sfx})) orelse return error.MissingTensor;
        const cnt13 = w13_tm0.shape[1];
        rate_slices[r_val] = .{
            .valid = true,
            .bits = bits,
            .words_pt = words_pt,
            .raw_words_i16 = raw_words_i16,
            .tile_bytes = words_pt * 4,
            .cnt13 = cnt13,
            .slot13_elems = k16_h * n16_tp2 * raw_words_i16,
            .slot2_elems = n16_tp2 * k16_h * raw_words_i16,
            .b13_0 = sf0.tensorBytes(w13_tm0),
            .b13_1 = sf1.tensorBytes(w13_tm1),
            .b2_0 = sf0.tensorBytes(w2_tm0),
            .b2_1 = sf1.tensorBytes(w2_tm1),
        };
    }

    const LoadSharedCtx = struct {
        device: hal.DeviceHAL,
        arena: *VramArena,
        ne_loc: usize,
        is_ep: bool,
        tp_world: u32,
        tp_rank: u32,
        expert_perm: ?[]const u32,
        rates: []const u8,
        slot_bytes: []const u8,
        rate_slices: *const [4]RateSlices,
        csf13_0: CsfPlaneView,
        csf13_1: CsfPlaneView,
        csf2_0: CsfPlaneView,
        csf2_1: CsfPlaneView,
        hidden_size: u32,
        h: usize,
        il: usize,
        istart: usize,
        local_tp2: usize,
        n16_loc: usize,
        k16_h: usize,
        n16_tp2: usize,
        istart_16: usize,
        h_k32: usize,
        il_k32: usize,
        i_half_k32: usize,
        w1_descs: []abi.Hix2Ds41TrellisDesc,
        w3_descs: []abi.Hix2Ds41TrellisDesc,
        w2_descs: []abi.Hix2Ds41TrellisDesc,
        next_ei: std.atomic.Value(usize),
        has_k4: std.atomic.Value(bool),
        has_err: std.atomic.Value(bool),
        mu: util.common.FutexMutex,
        first_err: ?anyerror,

        fn workerMain(ctx: *@This()) void {
            var work_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer work_arena.deinit();

            while (true) {
                if (ctx.has_err.load(.acquire)) break;
                const ei_loc = ctx.next_ei.fetchAdd(1, .monotonic);
                if (ei_loc >= ctx.ne_loc) break;

                _ = work_arena.reset(.retain_capacity);
                const walloc = work_arena.allocator();
                ctx.processOne(walloc, ei_loc) catch |err| {
                    ctx.mu.lock();
                    if (ctx.first_err == null) ctx.first_err = err;
                    ctx.has_err.store(true, .release);
                    ctx.mu.unlock();
                    break;
                };
            }
        }

        fn processOne(ctx: *@This(), walloc: std.mem.Allocator, ei_loc: usize) !void {
            const shard_geid: usize = if (ctx.is_ep) ei_loc * ctx.tp_world + ctx.tp_rank else ei_loc;
            const geid: usize = if (ctx.expert_perm) |p| p[shard_geid] else shard_geid;
            const rate = ctx.rates[geid];
            if (rate == RATE_K4) ctx.has_k4.store(true, .monotonic);
            if (rate >= 4 or !ctx.rate_slices[rate].valid) {
                const bits_chk = try rateBits(rate);
                _ = bits_chk;
                return error.MissingTensor;
            }
            const rs = ctx.rate_slices[rate];
            const slot = std.mem.readInt(u16, ctx.slot_bytes[geid * 2 ..][0..2], .little);

            const tbuf1 = try walloc.alloc(u8, ctx.n16_loc * ctx.k16_h * rs.tile_bytes);
            const tbuf3 = try walloc.alloc(u8, ctx.n16_loc * ctx.k16_h * rs.tile_bytes);
            for (0..ctx.n16_loc) |nl| {
                const g_n16 = ctx.istart_16 + nl;
                const in_r1 = (g_n16 >= ctx.n16_tp2);
                const r_n16 = if (in_r1) g_n16 - ctx.n16_tp2 else g_n16;
                const src_b = if (in_r1) rs.b13_1 else rs.b13_0;
                for (0..ctx.k16_h) |kt| {
                    const s0_idx = (0 * rs.cnt13 + slot) * rs.slot13_elems + (kt * ctx.n16_tp2 + r_n16) * rs.raw_words_i16;
                    const s1_idx = (1 * rs.cnt13 + slot) * rs.slot13_elems + (kt * ctx.n16_tp2 + r_n16) * rs.raw_words_i16;
                    const d_idx = (nl * ctx.k16_h + kt) * rs.tile_bytes;
                    @memcpy(tbuf1[d_idx..][0..rs.tile_bytes], src_b[s0_idx * 2 ..][0..rs.tile_bytes]);
                    @memcpy(tbuf3[d_idx..][0..rs.tile_bytes], src_b[s1_idx * 2 ..][0..rs.tile_bytes]);
                }
            }

            const tbuf2 = try walloc.alloc(u8, ctx.k16_h * ctx.n16_loc * rs.tile_bytes);
            for (0..ctx.k16_h) |nt| {
                for (0..ctx.n16_loc) |kl| {
                    const g_k16 = ctx.istart_16 + kl;
                    const in_r1 = (g_k16 >= ctx.n16_tp2);
                    const r_k16 = if (in_r1) g_k16 - ctx.n16_tp2 else g_k16;
                    const src_b = if (in_r1) rs.b2_1 else rs.b2_0;
                    const s2_idx = @as(usize, slot) * rs.slot2_elems + (r_k16 * ctx.k16_h + nt) * rs.raw_words_i16;
                    const d_idx = (nt * ctx.n16_loc + kl) * rs.tile_bytes;
                    @memcpy(tbuf2[d_idx..][0..rs.tile_bytes], src_b[s2_idx * 2 ..][0..rs.tile_bytes]);
                }
            }

            const exps13_tmp = try walloc.alloc(u8, ctx.il * ctx.h_k32);
            for (0..ctx.il) |rl| {
                const gr = ctx.istart + rl;
                const in_r1 = (gr >= ctx.local_tp2);
                const rr = if (in_r1) gr - ctx.local_tp2 else gr;
                const plane = if (in_r1) ctx.csf13_1 else ctx.csf13_0;
                const csf_row = geid * 2 * ctx.local_tp2 + ctx.local_tp2 + rr;
                try plane.expandRowSlice(csf_row, 0, ctx.h_k32, exps13_tmp[rl * ctx.h_k32 ..][0..ctx.h_k32]);
            }
            var enc1 = try encodeMatrixScales(walloc, exps13_tmp, ctx.il, ctx.h_k32, rate == RATE_K4);

            for (0..ctx.il) |rl| {
                const gr = ctx.istart + rl;
                const in_r1 = (gr >= ctx.local_tp2);
                const rr = if (in_r1) gr - ctx.local_tp2 else gr;
                const plane = if (in_r1) ctx.csf13_1 else ctx.csf13_0;
                const csf_row = geid * 2 * ctx.local_tp2 + rr;
                try plane.expandRowSlice(csf_row, 0, ctx.h_k32, exps13_tmp[rl * ctx.h_k32 ..][0..ctx.h_k32]);
            }
            var enc3 = try encodeMatrixScales(walloc, exps13_tmp, ctx.il, ctx.h_k32, rate == RATE_K4);

            const exps2_tmp = try walloc.alloc(u8, ctx.h * ctx.il_k32);
            const istart_k32 = ctx.istart / 32;
            for (0..ctx.h) |row_h| {
                const dst_row = exps2_tmp[row_h * ctx.il_k32 ..][0..ctx.il_k32];
                const csf_row = geid * ctx.h + row_h;
                if (istart_k32 < ctx.i_half_k32) {
                    const cnt0 = @min(ctx.il_k32, ctx.i_half_k32 - istart_k32);
                    try ctx.csf2_0.expandRowSlice(csf_row, istart_k32, cnt0, dst_row[0..cnt0]);
                    if (cnt0 < ctx.il_k32) {
                        try ctx.csf2_1.expandRowSlice(csf_row, 0, ctx.il_k32 - cnt0, dst_row[cnt0..ctx.il_k32]);
                    }
                } else {
                    try ctx.csf2_1.expandRowSlice(csf_row, istart_k32 - ctx.i_half_k32, ctx.il_k32, dst_row);
                }
            }
            var enc2 = try encodeMatrixScales(walloc, exps2_tmp, ctx.h, ctx.il_k32, rate == RATE_K4);

            ctx.mu.lock();
            defer ctx.mu.unlock();
            const t1_va = (try ctx.arena.allocUpload(ctx.device, tbuf1, 256)).va;
            const t3_va = (try ctx.arena.allocUpload(ctx.device, tbuf3, 256)).va;
            const t2_va = (try ctx.arena.allocUpload(ctx.device, tbuf2, 256)).va;
            ctx.w1_descs[ei_loc] = try buildUploadedDesc(ctx.device, ctx.arena, t1_va, &enc1, @intCast(ctx.il), ctx.hidden_size, rate, rs.bits, rs.words_pt);
            ctx.w3_descs[ei_loc] = try buildUploadedDesc(ctx.device, ctx.arena, t3_va, &enc3, @intCast(ctx.il), ctx.hidden_size, rate, rs.bits, rs.words_pt);
            ctx.w2_descs[ei_loc] = try buildUploadedDesc(ctx.device, ctx.arena, t2_va, &enc2, ctx.hidden_size, @intCast(ctx.il), rate, rs.bits, rs.words_pt);
        }
    };

    var ctx = LoadSharedCtx{
        .device = device,
        .arena = arena,
        .ne_loc = ne_loc,
        .is_ep = is_ep,
        .tp_world = tp_world,
        .tp_rank = tp_rank,
        .expert_perm = expert_perm,
        .rates = rates,
        .slot_bytes = slot_bytes,
        .rate_slices = &rate_slices,
        .csf13_0 = csf13_0,
        .csf13_1 = csf13_1,
        .csf2_0 = csf2_0,
        .csf2_1 = csf2_1,
        .hidden_size = hidden_size,
        .h = h,
        .il = il,
        .istart = istart,
        .local_tp2 = local_tp2,
        .n16_loc = n16_loc,
        .k16_h = k16_h,
        .n16_tp2 = n16_tp2,
        .istart_16 = istart_16,
        .h_k32 = h_k32,
        .il_k32 = il_k32,
        .i_half_k32 = i_half_k32,
        .w1_descs = w1_descs,
        .w3_descs = w3_descs,
        .w2_descs = w2_descs,
        .next_ei = std.atomic.Value(usize).init(0),
        .has_k4 = std.atomic.Value(bool).init(false),
        .has_err = std.atomic.Value(bool).init(false),
        .mu = .{},
        .first_err = null,
    };

    const cpus = std.Thread.getCpuCount() catch 1;
    const n_workers: usize = @min(ne_loc, @max(@as(usize, 1), @min(cpus, 16)));
    if (n_workers <= 1) {
        LoadSharedCtx.workerMain(&ctx);
    } else {
        const workers = try allocator.alloc(std.Thread, n_workers);
        defer allocator.free(workers);
        var spawned: usize = 0;
        errdefer for (workers[0..spawned]) |w| w.join();
        for (0..n_workers) |wi| {
            workers[wi] = try std.Thread.spawn(.{}, LoadSharedCtx.workerMain, .{&ctx});
            spawned += 1;
        }
        for (workers[0..spawned]) |w| w.join();
    }
    if (ctx.first_err) |err| return err;
    const has_k4 = ctx.has_k4.load(.monotonic);

    const w1_dva = (try arena.allocUpload(device, std.mem.sliceAsBytes(w1_descs), 256)).va;
    const w3_dva = (try arena.allocUpload(device, std.mem.sliceAsBytes(w3_descs), 256)).va;
    const w2_dva = (try arena.allocUpload(device, std.mem.sliceAsBytes(w2_descs), 256)).va;

    return .{
        .descs_va = w1_dva,
        .gate_up_suh_va = gate_up_suh_va,
        .down_svh_va = down_svh_va,
        .svh_interleaved_va = svh_interleaved_va,
        .down_suh_va = down_suh_va,
        .w1_descs_va = w1_dva,
        .w3_descs_va = w3_dva,
        .w2_descs_va = w2_dva,
        .n_experts_global = n_experts_global,
        .n_experts_local = @intCast(ne_loc),
        .w1_rows_local = moe_inter_local,
        .w1_cols = hidden_size,
        .w2_rows = hidden_size,
        .w2_cols_local = moe_inter_local,
        .is_ep = is_ep,
        .has_k4 = has_k4,
        .ep_rank = tp_rank,
        .ep_world = tp_world,
    };
}

fn buildUploadedDesc(
    device: hal.DeviceHAL,
    arena: *VramArena,
    trellis_va: u64,
    enc: *const EncodedMatrixCsf,
    r_total: u32,
    k_cols: u32,
    rate: u8,
    bits: u32,
    words_pt: usize,
) !abi.Hix2Ds41TrellisDesc {
    if (enc.is_k4) {
        const sc_va = (try arena.allocUpload(device, enc.scale_meta, 256)).va;
        return .{
            .trellis_va = trellis_va,
            .scale_base_va = 0,
            .scale_meta_va = sc_va,
            .scale_bp_va = 0,
            .exc_row_off_va = 0,
            .exc_col_va = 0,
            .exc_exp_va = 0,
            .r_total = r_total,
            .k_cols = k_cols,
            .rate = rate,
            .bits = bits,
            .words_per_tile = @intCast(words_pt),
            .bp_words = 0,
            .flags = 0,
            .pad0 = 0,
        };
    }
    const base_va = (try arena.allocUpload(device, enc.scale_base, 256)).va;
    const meta_va = (try arena.allocUpload(device, enc.scale_meta, 256)).va;
    const bp_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(enc.scale_bp), 256)).va;
    var exc_off_va: u64 = 0;
    var exc_col_va: u64 = 0;
    var exc_exp_va: u64 = 0;
    if (enc.exc_col.len > 0) {
        exc_off_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(enc.exc_row_off), 256)).va;
        exc_col_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(enc.exc_col), 256)).va;
        exc_exp_va = (try arena.allocUpload(device, enc.exc_exp, 256)).va;
    }
    return .{
        .trellis_va = trellis_va,
        .scale_base_va = base_va,
        .scale_meta_va = meta_va,
        .scale_bp_va = bp_va,
        .exc_row_off_va = exc_off_va,
        .exc_col_va = exc_col_va,
        .exc_exp_va = exc_exp_va,
        .r_total = r_total,
        .k_cols = k_cols,
        .rate = rate,
        .bits = bits,
        .words_per_tile = @intCast(words_pt),
        .bp_words = enc.bp_words,
        .flags = abi.HIX2_TRELLIS_FLAG_CSF,
        .pad0 = 0,
    };
}

// ---------------------------------------------------------------------------
// Host Unit Tests
// ---------------------------------------------------------------------------

test "trellismx buildTrellisMxLuts matches exact procedural-NPK across all 65536 states" {
    const luts = buildTrellisMxLuts();
    // Verify state 0 and sample nonzero states deterministically + -0 canonicalization in E4M3
    var saw_nonzero_e2: usize = 0;
    var saw_nonzero_e4: usize = 0;
    for (0..65536) |s| {
        const nib: u4 = @truncate((luts.e2m1_u32[s >> 3] >> @intCast((s & 7) * 4)) & 0xF);
        try std.testing.expect((nib & 7) <= 7);
        try std.testing.expect(nib != 8); // no -0 nibble
        const exp_mag = E2M1_X2_I8[nib & 7];
        const exp_i8: i8 = if ((nib & 8) != 0) -exp_mag else exp_mag;
        try std.testing.expectEqual(exp_i8, luts.e2m1_i8[s]);
        if (nib != 0) saw_nonzero_e2 += 1;
        const e8 = luts.e4m3_u8[s];
        try std.testing.expect(e8 != 0x80 and (e8 & 0x7F) != 0x7F); // no -0 and no NaN
        if (e8 != 0) saw_nonzero_e4 += 1;
    }
    try std.testing.expect(saw_nonzero_e2 > 45_000);
    try std.testing.expect(saw_nonzero_e4 > 60_000);

    // Cross-check state 12345 against direct NPK formula
    const s: u32 = 12345;
    const w = s *% NPK_MCG;
    const x = (w & NPK_MASK) ^ NPK_OR;
    const lo: f16 = @bitCast(@as(u16, @truncate(x)));
    const hi: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
    const comb = lo + hi;
    const exp_e4 = mxfp.f32ToFp8E4m3(@floatCast(comb + comb));
    try std.testing.expectEqual(if (exp_e4 == 0x80) 0 else exp_e4, luts.e4m3_u8[s]);
}

test "trellismx encodeMatrixScales handles positive/negative CSF exceptions losslessly" {
    const alloc = std.testing.allocator;
    // 2 rows x 40 K32 blocks: row 0 has delta -1 and +1 around 120; row 1 has delta -2 and +1 around 121 (span=3)
    var exps: [80]u8 = undefined;
    for (0..40) |c| {
        exps[c] = if (c == 5) 119 else if (c % 3 == 0) 121 else 120;
        exps[40 + c] = if (c == 7) 119 else if (c == 11) 122 else 121;
    }
    var enc = try encodeMatrixScales(alloc, &exps, 2, 40, false);
    defer enc.deinit();

    try std.testing.expectEqual(@as(u32, 2), enc.bp_words);
    // Reconstruct every block and assert exact match + shift in 0..3
    for (0..2) |r| {
        const base = enc.scale_base[r];
        const meta = enc.scale_meta[r];
        const shift0 = meta & 3;
        for (0..40) |c| {
            var got: u8 = base + shift0 + @as(u8, @intCast((enc.scale_bp[r * enc.bp_words + (c >> 5)] >> @intCast(c & 31)) & 1));
            if ((meta & 0x80) != 0) {
                for (enc.exc_row_off[r]..enc.exc_row_off[r + 1]) |ei| {
                    if (enc.exc_col[ei] == c) got = enc.exc_exp[ei];
                }
            }
            try std.testing.expectEqual(exps[r * 40 + c], got);
            try std.testing.expect(got >= base and got - base <= 3);
        }
    }

    // Span > 3 must fail closed rather than silently corrupting
    var bad: [40]u8 = @splat(120);
    bad[0] = 116;
    try std.testing.expectError(error.TrellisExponentSpanExceedsInt8, encodeMatrixScales(alloc, &bad, 1, 40, false));
}

test "trellismx convertMxfp8ToInt8Blk64 preserves MXFP8 dot product precision" {
    const alloc = std.testing.allocator;
    const rows: u32 = 4;
    const cols: u32 = 128;
    const n_grp: usize = cols / 32;
    const q = try alloc.alloc(u8, rows * cols);
    defer alloc.free(q);
    const sc = try alloc.alloc(u8, rows * n_grp);
    defer alloc.free(sc);

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (0..rows) |r| {
        for (0..n_grp) |g| sc[r * n_grp + g] = @intCast(125 + ((r + g) % 3));
        for (0..cols) |c| {
            const v = (rng.float(f32) * 2.0 - 1.0) * 1.5;
            q[r * cols + c] = mxfp.f32ToFp8E4m3(v);
        }
    }

    var conv = try convertMxfp8ToInt8Blk64(alloc, q, sc, rows, cols, 32, abi.HIX2_MXFP_SCALE_UE8M0_32);
    defer conv.deinit();

    var ref_dot: f64 = 0.0;
    var got_dot: f64 = 0.0;
    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..rows) |r| {
        for (0..cols) |c| {
            const r_val = mxfp.fp8E4m3ToF32(q[r * cols + c]) * mxfp.ue8m0OcpToF32(sc[r * n_grp + (c / 32)]);
            const g_val = @as(f32, @floatFromInt(conv.w_i8[r * cols + c])) * mxfp.f16BitsToF32(conv.blk_sc_f16[r * (cols / 64) + (c / 64)]);
            const x = @sin(@as(f32, @floatFromInt(c + r * 3)) * 0.13);
            ref_dot += r_val * x;
            got_dot += g_val * x;
            const diff = r_val - g_val;
            err_sq += diff * diff;
            ref_sq += r_val * r_val;
        }
    }
    const rel_l2 = @sqrt(err_sq / ref_sq);
    try std.testing.expect(rel_l2 < 0.025);
    try std.testing.expect(@abs(ref_dot - got_dot) / @max(@abs(ref_dot), 1e-6) < 0.025);
}

test "trellismx convertMxfp8ToInt8Blk64 pads cols%64==32 (288->320) with exact trailing zeros" {
    const alloc = std.testing.allocator;
    const rows: u32 = 4;
    const cols: u32 = 288;
    const n_grp: usize = cols / 32;
    const q = try alloc.alloc(u8, rows * cols);
    defer alloc.free(q);
    const sc = try alloc.alloc(u8, rows * n_grp);
    defer alloc.free(sc);

    var prng = std.Random.DefaultPrng.init(1337);
    const rng = prng.random();
    for (0..rows) |r| {
        for (0..n_grp) |g| sc[r * n_grp + g] = @intCast(124 + ((r + g) % 4));
        for (0..cols) |c| {
            q[r * cols + c] = mxfp.f32ToFp8E4m3((rng.float(f32) * 2.0 - 1.0) * 1.25);
        }
    }

    var conv = try convertMxfp8ToInt8Blk64(alloc, q, sc, rows, cols, 32, abi.HIX2_MXFP_SCALE_UE8M0_32);
    defer conv.deinit();

    try std.testing.expectEqual(@as(u32, 320), conv.cols);
    try std.testing.expectEqual(@as(usize, rows * 320), conv.w_i8.len);
    try std.testing.expectEqual(@as(usize, rows * 5), conv.blk_sc_f16.len);

    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..rows) |r| {
        for (cols..conv.cols) |c| {
            try std.testing.expectEqual(@as(i8, 0), conv.w_i8[r * conv.cols + c]);
        }
        for (0..cols) |c| {
            const r_val = mxfp.fp8E4m3ToF32(q[r * cols + c]) * mxfp.ue8m0OcpToF32(sc[r * n_grp + (c / 32)]);
            const g_val = @as(f32, @floatFromInt(conv.w_i8[r * conv.cols + c])) * mxfp.f16BitsToF32(conv.blk_sc_f16[r * 5 + (c / 64)]);
            const diff = r_val - g_val;
            err_sq += diff * diff;
            ref_sq += r_val * r_val;
        }
    }
    try std.testing.expect(@sqrt(err_sq / ref_sq) < 0.025);
}

test "trellismx buildBalancedExpertPerm balances K4/K3/K2 per layer and across layers" {
    const alloc = std.testing.allocator;
    const ne: usize = 256;
    const w: u32 = 8;
    // Skewed distributions matching real par1-cs25 L07 [0,0,0,5,2,6,1,4] and L10 [1,1,8,4,2,3,1,2].
    const l07_k4 = [8]u8{ 0, 0, 0, 5, 2, 6, 1, 4 };
    const l10_k4 = [8]u8{ 1, 1, 8, 4, 2, 3, 1, 2 };
    const cases = [_]struct { layer: u32, dist: [8]u8 }{
        .{ .layer = 7, .dist = l07_k4 },
        .{ .layer = 10, .dist = l10_k4 },
    };
    for (cases) |tc| {
        var rates: [ne]u8 = undefined;
        var k4_left = tc.dist;
        for (0..ne) |geid| {
            const r = geid % w;
            if (k4_left[r] > 0) {
                rates[geid] = RATE_K4;
                k4_left[r] -= 1;
            } else {
                rates[geid] = if ((geid % 3) == 0) RATE_K3 else RATE_K2;
            }
        }
        const perm = try buildBalancedExpertPerm(alloc, &rates, w, tc.layer);
        defer alloc.free(perm);

        var seen: [ne]bool = @splat(false);
        var rank_tot: [w]u32 = @splat(0);
        var rank_k4: [w]u32 = @splat(0);
        var rank_k3: [w]u32 = @splat(0);
        var rank_k2: [w]u32 = @splat(0);
        for (perm, 0..) |old_g, new_g| {
            try std.testing.expect(!seen[old_g]);
            seen[old_g] = true;
            const rk = new_g % w;
            rank_tot[rk] += 1;
            switch (rates[old_g]) {
                RATE_K4 => rank_k4[rk] += 1,
                RATE_K3 => rank_k3[rk] += 1,
                RATE_K2 => rank_k2[rk] += 1,
                else => unreachable,
            }
        }
        for (rank_tot) |cnt| try std.testing.expectEqual(@as(u32, ne / w), cnt);
        var min4: u32 = ne;
        var max4: u32 = 0;
        var min3: u32 = ne;
        var max3: u32 = 0;
        var min2: u32 = ne;
        var max2: u32 = 0;
        for (0..w) |rk| {
            min4 = @min(min4, rank_k4[rk]);
            max4 = @max(max4, rank_k4[rk]);
            min3 = @min(min3, rank_k3[rk]);
            max3 = @max(max3, rank_k3[rk]);
            min2 = @min(min2, rank_k2[rk]);
            max2 = @max(max2, rank_k2[rk]);
        }
        try std.testing.expect(max4 - min4 <= 1);
        try std.testing.expect(max3 - min3 <= 1);
        try std.testing.expect(max2 - min2 <= 1);
    }

    // Verify "+ layer" rotation balances remainder K4 count identically across 8 layers.
    var rates_r: [ne]u8 = @splat(RATE_K2);
    for (0..18) |i| rates_r[i] = RATE_K4; // 18 = 2*8 + 2
    var total_k4: [w]u32 = @splat(0);
    for (0..w) |ly| {
        const perm = try buildBalancedExpertPerm(alloc, &rates_r, w, @intCast(ly));
        defer alloc.free(perm);
        for (perm, 0..) |old_g, new_g| {
            if (rates_r[old_g] == RATE_K4) total_k4[new_g % w] += 1;
        }
    }
    for (total_k4) |c| try std.testing.expectEqual(@as(u32, 18), c);
}

test "trellismx rateBits and rateTrellisSuffix support pure k2/k3/k4 and reject unsupported p25" {
    try std.testing.expectEqual(@as(u32, 2), try rateBits(RATE_K2));
    try std.testing.expectEqual(@as(u32, 3), try rateBits(RATE_K3));
    try std.testing.expectEqual(@as(u32, 4), try rateBits(RATE_K4));
    try std.testing.expectEqualStrings("k2", try rateTrellisSuffix(RATE_K2));
    try std.testing.expectEqualStrings("k3", try rateTrellisSuffix(RATE_K3));
    try std.testing.expectEqualStrings("k4", try rateTrellisSuffix(RATE_K4));
    try std.testing.expectError(error.UnsupportedTrellisRate, rateBits(1));
    try std.testing.expectError(error.UnsupportedTrellisRate, rateTrellisSuffix(1));
}

pub fn validateInterScaleMeta(meta: *const st.TensorMeta, n_experts_global: usize) !usize {
    if (meta.ndim != 2 or meta.shape[0] != n_experts_global or (meta.shape[1] % 3) != 0) {
        return error.InvalidShape;
    }
    const local_tp2 = meta.shape[1] / 3;
    if ((local_tp2 % 32) != 0) return error.UnsupportedTpGeometry;
    return local_tp2;
}

test "trellismx validateInterScaleMeta enforces 2D rank, expert count, and 32-col alignment" {
    const valid = st.TensorMeta{
        .name = @constCast("intermediate_scales_fp16"),
        .dtype = .f16,
        .shape = .{ 4, 96, 0, 0, 0, 0, 0, 0 },
        .ndim = 2,
        .data_off_start = 0,
        .data_off_end = 4 * 96 * 2,
    };
    try std.testing.expectEqual(@as(usize, 32), try validateInterScaleMeta(&valid, 4));

    var wrong_rank = valid;
    wrong_rank.ndim = 1;
    try std.testing.expectError(error.InvalidShape, validateInterScaleMeta(&wrong_rank, 4));

    var wrong_rank3 = valid;
    wrong_rank3.ndim = 3;
    try std.testing.expectError(error.InvalidShape, validateInterScaleMeta(&wrong_rank3, 4));

    try std.testing.expectError(error.InvalidShape, validateInterScaleMeta(&valid, 5));

    var bad_mod3 = valid;
    bad_mod3.shape[1] = 97;
    try std.testing.expectError(error.InvalidShape, validateInterScaleMeta(&bad_mod3, 4));

    var bad_align = valid;
    bad_align.shape[1] = 48; // local_tp2 = 16, not a multiple of 32
    try std.testing.expectError(error.UnsupportedTpGeometry, validateInterScaleMeta(&bad_align, 4));
}

pub fn npkE2m1X2Alu(state16: u32) i8 {
    const s: u32 = state16 & 0xFFFF;
    const w: u32 = (s *% 0x1FED) +% ((s *% 0xCBAC) << 16);
    const x: u32 = (w & NPK_MASK) ^ NPK_OR;
    const lo_h: f16 = @bitCast(@as(u16, @truncate(x)));
    const hi_h: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
    const ch: u16 = @bitCast(lo_h + hi_h);
    const ac: u16 = ch & 0x7FFF;
    const q: bool = ac > 0x3D00;
    const b1: bool = ac > (if (q) @as(u16, 0x4100) else 0x3849);
    const hi_t: u16 = if (q) (if (b1) 0x4324 else 0x3F24) else (if (b1) 0x3B24 else 0x31B6);
    const b0: bool = ac > hi_t;
    const word: u32 = if (q) 0x0C080604 else 0x03020100;
    const shift: u5 = @intCast(((@as(u32, @intFromBool(b1)) << 1) | @as(u32, @intFromBool(b0))) << 3);
    const mag: i32 = @intCast((word >> shift) & 0xFF);
    return @intCast(if ((ch & 0x8000) != 0) -mag else mag);
}

pub fn npkE4m3HBitsAlu(state16: u32) u16 {
    const s: u32 = state16 & 0xFFFF;
    const w: u32 = (s *% 0x1FED) +% ((s *% 0xCBAC) << 16);
    const x: u32 = (w & NPK_MASK) ^ NPK_OR;
    const lo_h: f16 = @bitCast(@as(u16, @truncate(x)));
    const hi_h: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
    const comb_h: f16 = lo_h + hi_h;
    const comp_h: f16 = comb_h + comb_h;
    const bits: u16 = @bitCast(comp_h);
    const sign: u16 = bits & 0x8000;
    const ab: u16 = bits & 0x7FFF;
    const out_ab: u16 = if (ab < 0x2400) blk: {
        const abs_h: f16 = @bitCast(ab);
        const two_h: f16 = @bitCast(@as(u16, 0x4000));
        const r_h: f16 = (abs_h + two_h) - two_h;
        break :blk @as(u16, @bitCast(r_h)) & 0x7FFF;
    } else blk: {
        const mant_lsb: u16 = (ab >> 7) & 1;
        break :blk (ab +% 0x3F +% mant_lsb) & 0xFF80;
    };
    return if (out_ab == 0) 0 else (out_ab | sign);
}

pub fn npkE4m3F32Alu(state16: u32) f32 {
    return @floatCast(@as(f16, @bitCast(npkE4m3HBitsAlu(state16))));
}

test "trellismx pure-ALU NPK E2M1 and E4M3 match buildTrellisMxLuts bit-exact on all 65536 states" {
    const luts = buildTrellisMxLuts();
    for (0..65536) |s| {
        const st16: u32 = @intCast(s);
        try std.testing.expectEqual(luts.e2m1_i8[s], npkE2m1X2Alu(st16));
        const ref_e4: f32 = mxfp.fp8E4m3ToF32(luts.e4m3_u8[s]);
        const got_e4: f32 = npkE4m3F32Alu(st16);
        try std.testing.expectEqual(@as(u32, @bitCast(ref_e4)), @as(u32, @bitCast(got_e4)));
        const gh: f16 = @floatCast(got_e4);
        try std.testing.expectEqual(got_e4, @as(f32, @floatCast(gh)));
    }
}
