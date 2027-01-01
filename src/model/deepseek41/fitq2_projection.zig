//! Native packed FITQ2 projection for DeepSeek activations. The descriptor's
//! payload addresses may point to VRAM or GPU-visible host RAM.

const std = @import("std");
const util = @import("util");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const fitq = @import("../../loader/fitq_loader_common.zig");
const fitq2_twopass = @import("../fitq2_twopass.zig");

/// Returns whether ordered greedy verification supports `tokens` rows.
/// Remains capped at `8` until Wave PR C `.hip` lifts `entries > 8u` and
/// `verify_bytes` `m_tokens > 8u` caps (at which point `wide_ordered_cap = true`
/// enables `2..16`).
pub fn supportsOrderedVerifyRows(tokens: u32, wide_ordered_cap: bool) bool {
    const cap: u32 = if (wide_ordered_cap) 16 else 8;
    return tokens >= 2 and tokens <= cap;
}

test "supportsOrderedVerifyRows preserves m<=8 default and unlocks m=2..16 when enabled" {
    const t = std.testing;
    try t.expect(!supportsOrderedVerifyRows(0, false));
    try t.expect(!supportsOrderedVerifyRows(1, false));
    try t.expect(supportsOrderedVerifyRows(8, false));
    try t.expect(!supportsOrderedVerifyRows(9, false));
    try t.expect(!supportsOrderedVerifyRows(16, false));
    try t.expect(!supportsOrderedVerifyRows(1, true));
    try t.expect(supportsOrderedVerifyRows(2, true));
    try t.expect(supportsOrderedVerifyRows(9, true));
    try t.expect(supportsOrderedVerifyRows(16, true));
    try t.expect(!supportsOrderedVerifyRows(17, true));
}

// Plain8 scalar decode uses eight split-K waves. Each blockIdx.y owns
// one token, so ordered verification can preserve that same reduction.
fn plain8R8Grid(code: u32, k: u32, n: u32, tokens: u32, ordered: bool, available: bool) ?[3]u32 {
    if (code != abi.HIX2_FITQ_CODE_V2_PLAIN8 or !available) return null;
    if (tokens != 1 and !ordered) return null;
    if (k < 512 or (k & 15) != 0 or (n & 15) != 0) return null;
    return .{ (n + 7) / 8, tokens, 1 };
}

test "Plain8 ordered verification uses the scalar R8 grid for every token" {
    const plain8 = abi.HIX2_FITQ_CODE_V2_PLAIN8;
    try std.testing.expectEqual([3]u32{ 800, 1, 1 }, plain8R8Grid(plain8, 6144, 6400, 1, false, true).?);
    for (2..17) |m| {
        const rows: u32 = @intCast(m);
        const ordered = supportsOrderedVerifyRows(rows, true);
        try std.testing.expectEqual([3]u32{ 800, rows, 1 }, plain8R8Grid(plain8, 6144, 6400, rows, ordered, true).?);
        try std.testing.expect(plain8R8Grid(plain8, 6144, 6400, rows, false, true) == null);
    }
    try std.testing.expect(plain8R8Grid(plain8, 6144, 6400, 8, true, false) == null);
    try std.testing.expect(plain8R8Grid(plain8, 256, 6400, 8, true, true) == null);
    try std.testing.expect(plain8R8Grid(plain8, 513, 6400, 8, true, true) == null);
    try std.testing.expect(plain8R8Grid(plain8, 512, 6401, 8, true, true) == null);
    try std.testing.expect(plain8R8Grid(abi.HIX2_FITQ_CODE_FQ4, 512, 6400, 8, true, true) == null);
}

pub fn multiRowGemv(kernels: fitq.Fitq2CodeKernels, tokens: u32, enabled: bool) ?hal.KernelDesc {
    if (!enabled or !kernels.has_m4_m8 or tokens < 2 or tokens > 8) return null;
    return if (tokens <= 4) kernels.gemv_a8_m4 else kernels.gemv_a8_m8;
}

// A workgroup covers 32 output channels, up to four tokens and concurrent K blocks.
// The scalar path remains available for single-token decode (m=1).
pub fn verifyTile(kernels: fitq.Fitq2CodeKernels, tokens: u32, cols: u32, rows: u32, enabled: bool) ?hal.KernelDesc {
    if (!enabled or tokens < 2 or tokens > 24 or cols == 0 or cols % 128 != 0 or rows == 0 or rows % 32 != 0) return null;
    return kernels.verify_tile;
}

pub const Scratch = struct {
    activation: arena_mod.VramSlice,
    scales: arena_mod.VramSlice,
    sums: arena_mod.VramSlice,

    pub fn alloc(arena: *arena_mod.VramArena, tokens: u32, cols: u32) !Scratch {
        const blocks = @as(usize, tokens) * ((@as(usize, cols) + 127) / 128);
        return .{
            .activation = try arena.alloc(@as(usize, tokens) * cols, 128),
            .scales = try arena.alloc(blocks * @sizeOf(f32), 64),
            .sums = try arena.alloc(blocks * @sizeOf(i32), 64),
        };
    }
};

/// Opt-in dense prefill path for uniform TP4 gfx1030 groups. Reuse
/// the existing FITQ2 BM64 BN128 kernel where the codec provides it.
pub const Prefill = enum {
    base,
    wide,

    pub fn select(request: []const u8, world: usize, gfx1030: bool) Prefill {
        if (world == 4 and gfx1030 and std.mem.eql(u8, request, "64x128")) return .wide;
        return .base;
    }

    pub fn supported(self: Prefill, m: u32, k: u32, n: u32, available: bool) bool {
        return self == .wide and available and m >= 128 and k > 0 and k % 128 == 0 and n > 0 and n % 16 == 0;
    }

    const Launch = struct { kernel: hal.KernelDesc, grid: [3]u32, block: [3]u32 };

    pub fn launch(self: Prefill, kernels: fitq.Fitq2CodeKernels, m: u32, k: u32, n: u32) Launch {
        if (self.supported(m, k, n, kernels.has_bm64_bn128))
            return .{ .kernel = kernels.gemm_a8_bm64_bn128, .grid = .{ (m + 63) / 64, (n + 127) / 128, 1 }, .block = .{ 256, 1, 1 } };
        return .{ .kernel = kernels.gemm_a8, .grid = .{ (m + 31) / 32, (n + 63) / 64, 1 }, .block = .{ 128, 1, 1 } };
    }
};

test "deepseek41 FITQ2 wide prefill only for compatible gfx1030 TP4 matrices" {
    const t = std.testing;
    const kernels = fitq.Fitq2CodeKernels{ .has_bm64_bn128 = true };
    for ([_]usize{ 1, 2, 3, 8 }) |world| try t.expectEqual(Prefill.base, Prefill.select("64x128", world, true));
    try t.expectEqual(Prefill.base, Prefill.select("", 4, true));
    try t.expectEqual(Prefill.base, Prefill.select("64x128", 4, false));
    const mode = Prefill.select("64x128", 4, true);
    try t.expect(mode.supported(128, 128, 128, true));
    try t.expect(!mode.supported(127, 128, 128, true));
    try t.expect(!mode.supported(193, 128, 128, false));
    try t.expect(!mode.supported(193, 64, 128, true));
    try t.expect(!mode.supported(193, 128, 184, true));
    try t.expect(mode.supported(193, 128, 192, true));
    try t.expect(mode.supported(1216, 5120, 576, true));
    const wide = mode.launch(kernels, 193, 5120, 1280);
    try t.expectEqual([3]u32{ 4, 10, 1 }, wide.grid);
    try t.expectEqual([3]u32{ 256, 1, 1 }, wide.block);
    const wide_wkv = mode.launch(kernels, 1216, 5120, 576);
    try t.expectEqual([3]u32{ 19, 5, 1 }, wide_wkv.grid);
    try t.expectEqual([3]u32{ 256, 1, 1 }, wide_wkv.block);
    const fallback = mode.launch(.{}, 193, 5120, 1280);
    try t.expectEqual([3]u32{ 7, 20, 1 }, fallback.grid);
    try t.expectEqual([3]u32{ 128, 1, 1 }, fallback.block);
}

pub const SubmitOpts = struct {
    skip_quant: bool = false,
    skip_unrot: bool = false,
    barrier: bool = true,
    unrot_barrier: bool = true,
};

pub const PrefillTile = enum {
    base,
    m16,
    m64,
    wide,

    pub fn select(request: []const u8, world: usize, rdna2: bool) PrefillTile {
        if (world != 4 or !rdna2) return .base;
        if (std.mem.eql(u8, request, "32x64") or std.mem.eql(u8, request, "base")) return .base;
        if (std.mem.eql(u8, request, "16x128")) return .m16;
        if (std.mem.eql(u8, request, "64x64")) return .m64;
        if (std.mem.eql(u8, request, "64x128")) return .wide;
        return .wide;
    }

    pub fn eligible(self: PrefillTile, m: u32, k: u32, n: u32, wide: bool) PrefillTile {
        if (m < 128 or k == 0 or k % 128 != 0 or n == 0 or n % 16 != 0) return .base;
        if (self == .wide and !wide) return .base;
        return self;
    }

    pub const PrefillLaunch = struct {
        kernel: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
    };

    pub fn launch(self: PrefillTile, kernels: fitq.Fitq2CodeKernels, m: u32, k: u32, n: u32) PrefillLaunch {
        const tile = self.eligible(m, k, n, kernels.has_bm64_bn128);
        const bm: u32 = switch (tile) {
            .base => 32,
            .m16 => 16,
            else => 64,
        };
        const bn: u32 = switch (tile) {
            .base, .m64 => 64,
            else => 128,
        };
        return .{
            .kernel = switch (tile) {
                .base => kernels.gemm_a8,
                .m16 => kernels.gemm_a8_bm16,
                .m64 => kernels.gemm_a8_bm64,
                .wide => kernels.gemm_a8_bm64_bn128,
            },
            .grid = .{ (m + bm - 1) / bm, (n + bn - 1) / bn, 1 },
            .block = .{ if (bm == 64) @as(u32, 256) else 128, 1, 1 },
        };
    }
};

test "deepseek41 FITQ2 prefill tiles default wide on TP4 gfx1030 with explicit overrides" {
    for ([_]usize{ 1, 2, 3, 4, 8, 16 }) |world| {
        const mode = PrefillTile.select("64x128", world, true);
        try std.testing.expectEqual(if (world == 4) PrefillTile.wide else PrefillTile.base, mode);
        try std.testing.expectEqual(PrefillTile.base, PrefillTile.select("64x64", world, false));
        try std.testing.expectEqual(if (world == 4) PrefillTile.wide else PrefillTile.base, PrefillTile.select("", world, true));
        try std.testing.expectEqual(PrefillTile.base, PrefillTile.select("32x64", world, true));
    }
    for ([_]PrefillTile{ .m16, .m64, .wide }) |tile| {
        try std.testing.expectEqual(PrefillTile.base, tile.eligible(16, 5120, 1280, true));
        try std.testing.expectEqual(PrefillTile.base, tile.eligible(2048, 5121, 1280, true));
        try std.testing.expectEqual(PrefillTile.base, tile.eligible(2048, 5120, 60, true));
        try std.testing.expectEqual(tile, tile.eligible(2048, 5120, 64, true));
        try std.testing.expectEqual(tile, tile.eligible(2048, 5120, 576, true));
        try std.testing.expectEqual(tile, tile.eligible(193, 5120, 1280, true));
    }
    try std.testing.expectEqual(PrefillTile.base, PrefillTile.wide.eligible(2048, 5120, 1280, false));
    const fake = std.mem.zeroes(fitq.Fitq2CodeKernels);
    const cfg = PrefillTile.m64.launch(fake, 193, 5120, 1280);
    try std.testing.expectEqual([3]u32{ 4, 20, 1 }, cfg.grid);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, cfg.block);

    // Ensure non-128 plain8 width (e.g. wkv n=576) maps cleanly to wide 64x128 tiles.
    var wide_k = fake;
    wide_k.has_bm64_bn128 = true;
    const wkv_wide = PrefillTile.wide.launch(wide_k, 1216, 5120, 576);
    try std.testing.expectEqual([3]u32{ 19, 5, 1 }, wkv_wide.grid);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, wkv_wide.block);

    // Ensure legacy Prefill.wide remains active when prefill_tile stays .base.
    const legacy = Prefill.wide.launch(wide_k, 193, 5120, 1280);
    try std.testing.expectEqual([3]u32{ 4, 10, 1 }, legacy.grid);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, legacy.block);
}

/// Measured TP4 verifier choices. Unknown widths and codecs keep the caller's path.
pub const RowDispatch = enum {
    unchanged,
    reuse8,
    wide,

    pub fn select(request: bool, world: usize, gfx1030: bool, expanded: bool, code: u32, m: u32, k: u32, n: u32) RowDispatch {
        if (!request or world != 4 or !gfx1030 or expanded) return .unchanged;
        const large = switch (m) {
            5, 6, 7, 8 => false,
            10, 12, 14, 16 => true,
            else => return .unchanged,
        };
        if (code == abi.HIX2_FITQ_CODE_FQ6) {
            if (k == 4096 and n == 1024) return .reuse8;
            if (k == 1280 and n == 8192) {
                if (large) return .wide;
                if (m == 8) return .reuse8;
            }
        }
        if (code == abi.HIX2_FITQ_CODE_FQ4) {
            if (k == 5120 and n == 640) return .reuse8;
            if (k == 640 and n == 5120) {
                if (large) return .wide;
                if (m == 5) return .reuse8;
            }
        }
        if (code == abi.HIX2_FITQ_CODE_FQ5P5 and k == 2048 and n == 5120) return switch (m) {
            12, 16 => .wide,
            8 => .unchanged,
            else => .reuse8,
        };
        return .unchanged;
    }

    pub fn useWide(self: RowDispatch, kernels: fitq.Fitq2CodeKernels) bool {
        return self == .wide and kernels.has_bm64_bn128;
    }

    pub fn launchWide(kernels: fitq.Fitq2CodeKernels, n: u32) PrefillTile.PrefillLaunch {
        return .{ .kernel = kernels.gemm_a8_bm64_bn128, .grid = .{ 1, n / 128, 1 }, .block = .{ 256, 1, 1 } };
    }
};

test "FITQ2 batch row dispatch preserves TP8, Plain8, byte cache and unknown shapes" {
    const fq6 = abi.HIX2_FITQ_CODE_FQ6;
    for (0..26) |i| {
        const m: u32 = @intCast(i);
        const expected: RowDispatch = switch (m) {
            8 => .reuse8,
            10, 12, 14, 16 => .wide,
            else => .unchanged,
        };
        try std.testing.expectEqual(expected, RowDispatch.select(true, 4, true, false, fq6, m, 1280, 8192));
        try std.testing.expectEqual(.unchanged, RowDispatch.select(true, 8, true, false, fq6, m, 1280, 8192));
        try std.testing.expectEqual(.unchanged, RowDispatch.select(true, 4, false, false, fq6, m, 1280, 8192));
        try std.testing.expectEqual(.unchanged, RowDispatch.select(true, 4, true, true, fq6, m, 1280, 8192));
        try std.testing.expectEqual(.unchanged, RowDispatch.select(false, 4, true, false, fq6, m, 1280, 8192));
        try std.testing.expectEqual(.unchanged, RowDispatch.select(true, 4, true, false, fq6, m, 1280, 4096));
        try std.testing.expectEqual(.unchanged, RowDispatch.select(true, 4, true, false, abi.HIX2_FITQ_CODE_V2_PLAIN8, m, 1280, 8192));
    }
    const fake = std.mem.zeroes(fitq.Fitq2CodeKernels);
    try std.testing.expect(!RowDispatch.wide.useWide(fake));
    try std.testing.expectEqual([3]u32{ 1, 40, 1 }, RowDispatch.launchWide(fake, 5120).grid);
}

pub const Projection = struct {
    prefill: Prefill = .base,
    prefill_tile: PrefillTile = .base,
    twopass_va: u64 = 0,
    twopass_bytes: u64 = 0,
    twopass_skip_decode: bool = false,
    desc: abi.Hix2FitqDesc,
    desc_va: u64,
    multi_row_gemv: bool = false,
    // Match this projection's single-row CTA-SK4 reduction. Unsupported
    // tiles use the one-row kernel with a separate workgroup per token.
    greedy_order: bool = false,
    reuse8: bool = false,
    grid24: bool = false,
    row_select_world: usize = 0,
    byte_desc_va: u64 = 0,

    // Preserve the packed descriptor for prefill and as the oracle. The copy
    // is valid only with the expanded kernel and for the scratch arena lifetime.
    pub fn expand(self: Projection, device: hal.DeviceHAL, q: hal.QueueHandle, sig: *hal.Signal, arena: *arena_mod.VramArena, kernels: *const fitq.Fitq2Kernels) !u64 {
        const matmul = kernels.forCode(self.desc.code);
        const op = matmul.expand_tile orelse return 0;
        const n = self.desc.r_total;
        const k = self.desc.k_cols;
        if (verifyTile(matmul, 4, k, n, true) == null or matmul.verify_bytes == null) return 0;
        var copy = self.desc;
        copy.qdata_va = (try arena.alloc(@as(usize, n) * k, 256)).va;
        const copy_va = (try arena.allocUpload(device, std.mem.asBytes(&copy), 64)).va;
        var args = std.mem.zeroes(abi.Hix2FitqGemvA8Args);
        args.desc_va = self.desc_va;
        args.out_va = copy.qdata_va;
        try device.submitKernelEx(q, op, .{ n / 32, k / 128, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, .{});
        try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
        try device.waitSignal(q, sig, 10_000_000_000);
        return copy_va;
    }

    pub fn submit(
        self: Projection,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        kernels: *const fitq.Fitq2Kernels,
        scratch: Scratch,
        x_va: u64,
        x_stride: u32,
        out_va: u64,
        out_stride: u32,
        tokens: u32,
        opts: hal.DispatchOpts,
    ) !void {
        return self.submitWithOpts(device, q, kernels, scratch, x_va, x_stride, out_va, out_stride, tokens, opts, .{});
    }

    pub fn submitWithOpts(
        self: Projection,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        kernels: *const fitq.Fitq2Kernels,
        scratch: Scratch,
        x_va: u64,
        x_stride: u32,
        out_va: u64,
        out_stride: u32,
        tokens: u32,
        opts: hal.DispatchOpts,
        sopts: SubmitOpts,
    ) !void {
        if (tokens == 0) return;
        if (!kernels.loaded) return error.MissingFitq2Kernels;
        const k = self.desc.k_cols;
        const n = self.desc.r_total;
        if (k == 0 or n == 0 or x_stride < k or out_stride < n) return error.InvalidFitq2ProjectionShape;
        const blocks = @as(usize, tokens) * ((@as(usize, k) + 127) / 128);
        if (scratch.activation.size < @as(usize, tokens) * k or
            scratch.scales.size < blocks * @sizeOf(f32) or scratch.sums.size < blocks * @sizeOf(i32))
        {
            return error.InsufficientFitq2ProjectionScratch;
        }

        if (!sopts.skip_quant) {
            try self.submitQuant(device, q, kernels, scratch, x_va, x_stride, tokens, opts);
        }
        var mm_opts = opts;
        if (sopts.skip_quant and !sopts.barrier) mm_opts.barrier = false;
        const want_unrot = !sopts.skip_unrot and self.desc.rot_out > 1;
        const did_fused_unrot = try self.submitMatmulOrTwoPass(device, q, kernels, scratch, out_va, out_stride, tokens, want_unrot, mm_opts);
        if (want_unrot and !did_fused_unrot) {
            var u_opts = opts;
            if (!sopts.unrot_barrier) u_opts.barrier = false;
            try self.submitUnrot(device, q, kernels, out_va, out_stride, tokens, u_opts);
        }
    }

    pub fn submitQuant(
        self: Projection,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        kernels: *const fitq.Fitq2Kernels,
        scratch: Scratch,
        x_va: u64,
        x_stride: u32,
        tokens: u32,
        opts: hal.DispatchOpts,
    ) !void {
        const k = self.desc.k_cols;
        const quant = abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_va,
            .sign_in_va = self.desc.sign_in_va,
            .out_i8_va = scratch.activation.va,
            .out_sc_va = scratch.scales.va,
            .out_sum_va = scratch.sums.va,
            .n_rows = tokens,
            .k_cols = k,
            .rot_in = self.desc.rot_in,
            .x_stride = x_stride,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        };
        const ql = kernels.selectQuantA8Blk128(tokens, k, self.desc.rot_in);
        try device.submitKernelEx(q, ql.kd, ql.grid, ql.block, ql.lds, std.mem.asBytes(&quant), null, opts);
    }

    pub fn submitMatmul(
        self: Projection,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        kernels: *const fitq.Fitq2Kernels,
        scratch: Scratch,
        out_va: u64,
        out_stride: u32,
        tokens: u32,
        opts: hal.DispatchOpts,
    ) !void {
        _ = try self.submitMatmulOrTwoPass(device, q, kernels, scratch, out_va, out_stride, tokens, false, opts);
    }

    /// Runs `decode_to_i8` + pure signed `int8 x int8` `i8_gemm_a8_bm64_bn128` when eligible,
    /// returning `true` if `unrot_out` was fused inline into the matmul.
    pub fn submitMatmulOrTwoPass(
        self: Projection,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        kernels: *const fitq.Fitq2Kernels,
        scratch: Scratch,
        out_va: u64,
        out_stride: u32,
        tokens: u32,
        apply_unrot: bool,
        opts: hal.DispatchOpts,
    ) !bool {
        const k = self.desc.k_cols;
        const n = self.desc.r_total;
        if (tokens > 4 and self.twopass_va != 0 and self.twopass_bytes > 0 and kernels.has_twopass) {
            if (kernels.forCodeDecodeToI8(self.desc.code)) |dec_kern| {
                if (fitq2_twopass.planTwoPass(.{
                    .min_m = fitq2_twopass.DEFAULT_MIN_M,
                    .min_code = abi.HIX2_FITQ_CODE_FQ0P5,
                    .m_tokens = tokens,
                    .r_total = n,
                    .k_total = k,
                    .out_stride = out_stride,
                    .code = self.desc.code,
                    .rot_out = self.desc.rot_out,
                    .apply_unrot = apply_unrot and self.desc.rot_out > 1,
                    .unit_bits = self.desc.pad[0],
                    .eff_scale_va = self.desc.eff_scale_va,
                    .out_signs_va = self.desc.out_signs_va,
                    .scratch_bytes = self.twopass_bytes,
                })) |tp| {
                    var r0: u32 = 0;
                    while (r0 < tp.r_total) : (r0 += tp.n_chunk) {
                        const ns = fitq2_twopass.chunkRowCount(tp, r0);
                        const sk = tp.split_k;
                        const fuse_u = tp.canFuseUnrot();
                        const da = abi.Hix2Fitq2DecodeToI8Args{
                            .desc_va = self.desc_va,
                            .out_i8_va = self.twopass_va,
                            .r0 = r0,
                            .ns = ns,
                            .n_kt = tp.n_kt,
                            ._pad = 0,
                        };
                        const skip_dec = (self.twopass_skip_decode and tp.n_chunk == tp.r_total and sk == 1);
                        if (!skip_dec) {
                            const dec_opts = if (r0 == 0) opts else hal.DispatchOpts{ .flush_doorbell = false, .barrier = true };
                            try device.submitKernelEx(q, dec_kern, .{ fitq2_twopass.decodeGridX(ns, tp.n_kt), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&da), null, dec_opts);
                        }
                        const mm2 = abi.Hix2Fitq2I8GemmA8Args{
                            .x_i8_va = scratch.activation.va,
                            .x_sc_va = scratch.scales.va,
                            .x_sum_va = scratch.sums.va,
                            .w_i8_va = self.twopass_va,
                            .eff_scale_va = fitq2_twopass.effScaleVa(self.desc.eff_scale_va, r0),
                            .out_signs_va = if (fuse_u) fitq2_twopass.outSignsVa(self.desc.out_signs_va, r0) else 0,
                            .out_va = if (sk > 1) self.twopass_va + tp.partial_off_bytes else fitq2_twopass.outVaOffset(out_va, r0, false),
                            .M = tokens,
                            .ns = ns,
                            .K = tp.k_total,
                            .out_stride = if (sk > 1) ns else out_stride,
                            .shift_c = tp.shift_c,
                            .unit = tp.unit,
                            .flags = if (fuse_u) abi.HIX2_FITQ2_I8_GEMM_FLAG_UNROT else 0,
                            .split_k = sk,
                        };
                        const p2_k = if (sk > 1) kernels.i8_gemm_a8_bm64_bn128_splitk else kernels.i8_gemm_a8_bm64_bn128;
                        const p2_opts: hal.DispatchOpts = if (skip_dec) opts else .{ .flush_doorbell = false, .barrier = true };
                        try device.submitKernelEx(q, p2_k, .{ fitq2_twopass.gemmGridX(tokens), fitq2_twopass.gemmGridY(ns), sk }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm2), null, p2_opts);
                        if (sk > 1) {
                            if (tp.fuse_unrot) {
                                const ur_args = abi.Hix2FitqSplitKReduceUnrotArgs{
                                    .partial_va = self.twopass_va + tp.partial_off_bytes,
                                    .eff_scale_va = fitq2_twopass.effScaleVa(self.desc.eff_scale_va, r0),
                                    .out_signs_va = fitq2_twopass.outSignsVa(self.desc.out_signs_va, r0),
                                    .out_va = fitq2_twopass.outVaOffset(out_va, r0, false),
                                    .m_tokens = tokens,
                                    .r_total = ns,
                                    .out_stride = out_stride,
                                    .split_k = sk,
                                    .rot_out = self.desc.rot_out,
                                    .out_f32 = 0,
                                };
                                try device.submitKernelEx(q, kernels.splitk_reduce_unrot, .{ (ns + 511) / 512, tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ur_args), null, .{ .flush_doorbell = false, .barrier = true });
                            } else {
                                const red_args = abi.Hix2V5SplitKReduceArgs{
                                    .partial_va = self.twopass_va + tp.partial_off_bytes,
                                    .row_scale_va = fitq2_twopass.effScaleVa(self.desc.eff_scale_va, r0),
                                    .x_sc_va = 0,
                                    .out_va = fitq2_twopass.outVaOffset(out_va, r0, false),
                                    .m_tokens = tokens,
                                    .r_total = ns,
                                    .out_stride = out_stride,
                                    .split_k = sk,
                                    .out_f32 = 0,
                                    .pad = 0,
                                };
                                try device.submitKernelEx(q, kernels.splitk_reduce, .{ (ns + 255) / 256, tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&red_args), null, .{ .flush_doorbell = false, .barrier = true });
                            }
                        }
                    }
                    return tp.fuse_unrot;
                }
            }
        }
        const matmul = kernels.forCode(self.desc.code);
        const ordered = self.greedy_order and supportsOrderedVerifyRows(tokens, true);
        const tile = verifyTile(matmul, tokens, k, n, self.multi_row_gemv and !ordered);
        const multi = multiRowGemv(matmul, tokens, self.multi_row_gemv and !ordered);
        const dispatch = if (self.row_select_world != 0 and tile != null) RowDispatch.select(true, self.row_select_world, device.gfxTarget(0) == hal.parseGfxTarget("gfx1030"), self.byte_desc_va != 0, self.desc.code, tokens, k, n) else RowDispatch.unchanged;
        if (!dispatch.useWide(matmul) and (tokens <= 4 or ordered or multi != null or tile != null)) {
            const gemv = abi.Hix2FitqGemvA8Args{
                .x_i8_va = scratch.activation.va,
                .x_sc_va = scratch.scales.va,
                .x_sum_va = scratch.sums.va,
                .desc_va = self.desc_va,
                .router_ids_va = 0,
                .out_va = out_va,
                .m_tokens = tokens,
                .out_stride = out_stride,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = 0,
                .use_slc = 0,
            };
            if (ordered and tokens >= 4 and k >= 512 and k % 128 == 0 and n % 32 == 0 and
                matmul.tile_sk4 != null and matmul.gemv_a8_cta_sk4.symbol_ptr != 0)
            {
                try device.submitKernelEx(q, matmul.tile_sk4.?, .{ n / 32, (tokens + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gemv), null, opts);
            } else if (tile != null and self.byte_desc_va != 0) {
                var byte_args = gemv;
                byte_args.desc_va = self.byte_desc_va;
                try submitTiles(device, q, matmul.verify_bytes.?, byte_args, n, k, true, null, false, null, opts);
            } else if (tile) |kernel| {
                try submitTiles(device, q, kernel, gemv, n, k, false, if (self.reuse8 or dispatch == .reuse8) matmul.verify_reuse8 else null, self.desc.code == abi.HIX2_FITQ_CODE_V2_PLAIN8, if (self.grid24) matmul.verify_grid24 else null, opts);
            } else if (multi) |mk| {
                try device.submitKernelEx(q, mk, .{ (n + 63) / 64, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gemv), null, opts);
            } else if (plain8R8Grid(self.desc.code, k, n, tokens, ordered, matmul.gemv_a8_r8_sk8 != null)) |grid| {
                try device.submitKernelEx(
                    q,
                    matmul.gemv_a8_r8_sk8.?,
                    grid,
                    .{ 256, 1, 1 },
                    0,
                    std.mem.asBytes(&gemv),
                    null,
                    opts,
                );
            } else {
                const use_sk4 = (k >= 512 and matmul.gemv_a8_cta_sk4.symbol_ptr != 0);
                try device.submitKernelEx(
                    q,
                    if (use_sk4) matmul.gemv_a8_cta_sk4 else matmul.gemv_a8,
                    .{ (n + 63) / 64, tokens, 1 },
                    .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&gemv),
                    null,
                    opts,
                );
            }
            return false;
        } else {
            const gemm = abi.Hix2FitqGemmA8Args{
                .x_i8_va = scratch.activation.va,
                .x_sc_va = scratch.scales.va,
                .x_sum_va = scratch.sums.va,
                .sorted_ids_va = 0,
                .cta_info_va = 0,
                .num_ctas_va = 0,
                .descs_va = self.desc_va,
                .out_va = out_va,
                .pairs = tokens,
                .x_src_div = 1,
                .out_stride = out_stride,
                .expert_mod = 1,
                .out_f32 = 0,
                .split_k = 0,
            };
            if (dispatch.useWide(matmul)) {
                const cfg = RowDispatch.launchWide(matmul, n);
                try device.submitKernelEx(q, cfg.kernel, cfg.grid, cfg.block, 0, std.mem.asBytes(&gemm), null, opts);
            } else if (self.prefill_tile != .base) {
                const cfg = self.prefill_tile.launch(matmul, tokens, k, n);
                try device.submitKernelEx(q, cfg.kernel, cfg.grid, cfg.block, 0, std.mem.asBytes(&gemm), null, opts);
            } else {
                const cfg = self.prefill.launch(matmul, tokens, k, n);
                try device.submitKernelEx(q, cfg.kernel, cfg.grid, cfg.block, 0, std.mem.asBytes(&gemm), null, opts);
            }
            return false;
        }
    }

    pub fn submitUnrot(
        self: Projection,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        kernels: *const fitq.Fitq2Kernels,
        out_va: u64,
        out_stride: u32,
        tokens: u32,
        opts: hal.DispatchOpts,
    ) !void {
        if (self.desc.rot_out <= 1) return;
        const n = self.desc.r_total;
        const unrot = abi.Hix2FitqUnrotOutArgs{
            .y_va = out_va,
            .out_signs_va = self.desc.out_signs_va,
            .descs_va = 0,
            .eids_va = 0,
            .n_rows = tokens,
            .n_cols = n,
            .rot_out = self.desc.rot_out,
            .out_stride = out_stride,
            .expert_mod = 0,
            .is_f32 = 0,
        };
        try device.submitKernelEx(q, kernels.unrot_out, .{ (n + 511) / 512, tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&unrot), null, opts);
    }
};

// Keep the M4-M8 kernel contracts unchanged. Up to three contiguous launches
// cover up to twenty-four rows with no partial launch smaller than four.
pub fn firstTileRows(total: u32) u32 {
    std.debug.assert(total >= 2 and total <= 24);
    return if (total <= 8) total else if (total <= 12) 4 else 8;
}

pub fn reuseEnabled(requested: bool, ranks: usize, expanded: bool) bool {
    return requested and ranks == 4 and !expanded;
}

const TileLaunch = struct { threads: u32, groups: u32, single: bool };

fn tileLaunch(m: u32, expanded: bool, reuse: bool, plain8: bool) TileLaunch {
    std.debug.assert(m >= 2 and m <= 8);
    const single = reuse and !expanded and m > 4;
    return .{
        .threads = if (expanded or (single and !plain8)) 256 else 128,
        .groups = if (single) 1 else (m + 3) / 4,
        .single = single,
    };
}

test "FITQ2 batch reuse preserves TP8 and four row dispatch" {
    try std.testing.expect(!reuseEnabled(true, 8, false));
    try std.testing.expect(!reuseEnabled(false, 4, false));
    try std.testing.expect(!reuseEnabled(true, 4, true));
    try std.testing.expect(reuseEnabled(true, 4, false));
    for (4..25) |total| {
        var n: u32 = @intCast(total);
        while (n > 0) {
            const m = firstTileRows(n);
            const plain = tileLaunch(m, false, true, true);
            const quantized = tileLaunch(m, false, true, false);
            const old = tileLaunch(m, false, false, false);
            const bytes = tileLaunch(m, true, true, false);
            try std.testing.expect(plain.groups == 1 and plain.threads == 128);
            try std.testing.expect(quantized.groups == 1 and quantized.threads == (if (m > 4) @as(u32, 256) else 128));
            try std.testing.expect(old.groups == (m + 3) / 4 and old.threads == 128);
            try std.testing.expect(!bytes.single and bytes.groups == old.groups and bytes.threads == 256);
            n -= m;
        }
    }
}

pub fn useGrid24(enabled: bool, world: usize, tokens: u32, expanded: bool, reuse: bool) bool {
    return enabled and world == 4 and tokens >= 2 and tokens <= 24 and !expanded and !reuse;
}

test "FITQ2 batch grid covers every output row once and excludes TP8" {
    for (0..26) |n| {
        const m: u32 = @intCast(n);
        try std.testing.expect(!useGrid24(true, 8, m, false, false));
        try std.testing.expect(!useGrid24(false, 4, m, false, false));
        try std.testing.expect(!useGrid24(true, 4, m, true, false));
        try std.testing.expect(!useGrid24(true, 4, m, false, true));
        try std.testing.expectEqual(n >= 2 and n <= 24, useGrid24(true, 4, m, false, false));
        if (n < 2 or n > 24) continue;
        var seen: [24]u8 = @splat(0);
        for (0..(n + 3) / 4) |group| {
            for (0..4) |wave| {
                const row = 4 * group + wave;
                if (row < n) seen[row] += 1;
            }
        }
        for (seen, 0..) |count, row| try std.testing.expectEqual(@as(u8, @intFromBool(row < n)), count);
    }
}

pub const TilePatchHook = struct {
    ctx: *anyopaque,
    on_tile: *const fn (ctx: *anyopaque, row_off: u32) anyerror!void,
};

pub fn submitTiles(device: hal.DeviceHAL, queue: hal.QueueHandle, kernel: hal.KernelDesc, args: abi.Hix2FitqGemvA8Args, n: u32, k: u32, wide: bool, reuse: ?hal.KernelDesc, plain8: bool, grid24: ?hal.KernelDesc, opts: hal.DispatchOpts) !void {
    return submitTilesWithHook(device, queue, kernel, args, n, k, wide, reuse, plain8, grid24, opts, null);
}

pub fn submitTilesWithHook(device: hal.DeviceHAL, queue: hal.QueueHandle, kernel: hal.KernelDesc, args: abi.Hix2FitqGemvA8Args, n: u32, k: u32, wide: bool, reuse: ?hal.KernelDesc, plain8: bool, grid24: ?hal.KernelDesc, opts: hal.DispatchOpts, hook: ?TilePatchHook) !void {
    const total = args.m_tokens;
    if (total < 2 or (wide and total < 4) or total > 24 or k % 128 != 0 or n % 32 != 0 or args.out_stride < n or args.out_f32 != 0)
        return error.InvalidFitq2ProjectionShape;
    if (grid24) |grid| {
        if (!wide and reuse == null) {
            try device.submitKernelEx(queue, grid, .{ n / 32, (total + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
            if (hook) |h| try h.on_tile(h.ctx, 0);
            return;
        }
    }
    var off: u32 = 0;
    while (off < total) {
        var sub = args;
        sub.m_tokens = firstTileRows(total - off);
        sub.out_va += @as(u64, off) * args.out_stride * 2;
        sub.x_i8_va += @as(u64, off) * k;
        sub.x_sc_va += @as(u64, off) * (k / 128) * 4;
        sub.x_sum_va += @as(u64, off) * (k / 128) * 4;
        const launch = tileLaunch(sub.m_tokens, wide, reuse != null, plain8);
        try device.submitKernelEx(queue, if (launch.single) reuse.? else kernel, .{ n / 32, launch.groups, 1 }, .{ launch.threads, 1, 1 }, 0, std.mem.asBytes(&sub), null, opts);
        if (hook) |h| try h.on_tile(h.ctx, off);
        off += sub.m_tokens;
    }
}

test "FITQ2 batch split covers contiguous verification rows without scalar tails" {
    for (4..25) |size| {
        const n: u32 = @intCast(size);
        var off: u32 = 0;
        var calls: usize = 0;
        while (off < n) {
            const count = firstTileRows(n - off);
            try std.testing.expect(count >= 4 and count <= 8);
            off += count;
            calls += 1;
        }
        try std.testing.expectEqual(n, off);
        try std.testing.expectEqual(@as(usize, (n + 7) / 8), calls);
    }
}

// Keep each quantizer's mutable bytes private until both multiplies finish.
// Each plane is sliced separately because its block count and alignment differ.
pub fn pairScratch(s: Scratch, tokens: u32, k: u32) ?Scratch {
    if (tokens < 2 or tokens > 24 or k == 0 or k % 128 != 0) return null;
    const bytes = @as(usize, tokens) * k;
    const sc = bytes / 128 * 4;
    return .{
        .activation = tail(s.activation, bytes) orelse return null,
        .scales = tail(s.scales, sc) orelse return null,
        .sums = tail(s.sums, sc) orelse return null,
    };
}

fn tail(plane: arena_mod.VramSlice, used: usize) ?arena_mod.VramSlice {
    const start = std.mem.alignForward(usize, used, 128);
    if (plane.size < start + used) return null;
    return .{ .va = plane.va + start, .offset = plane.offset + start, .size = used };
}

test "FITQ2 batch pair scratch covers the narrow query projection" {
    const act = arena_mod.VramSlice{ .va = 4096, .offset = 0, .size = 1280 * 12 };
    const old = arena_mod.VramSlice{ .va = 32768, .offset = 0, .size = 360 };
    var scratch = Scratch{ .activation = act, .scales = old, .sums = old };
    try std.testing.expect(pairScratch(scratch, 4, 1280) == null);
    scratch.scales.size = 416;
    scratch.sums.size = 416;
    const b = pairScratch(scratch, 4, 1280).?;
    try std.testing.expectEqual(@as(usize, 256), b.scales.offset);
    try std.testing.expectEqual(@as(usize, 160), b.scales.size);
}

test "FITQ2 batch pair scratch isolates all activation planes including ragged blocks" {
    const plane = arena_mod.VramSlice{ .va = 4096, .offset = 128, .size = 245760 };
    var s = Scratch{ .activation = plane, .scales = plane, .sums = plane };
    for (4..25) |n| {
        const b = pairScratch(s, @intCast(n), 5120).?;
        try std.testing.expectEqual(n * 5120, b.activation.size);
        try std.testing.expectEqual(n * 160, b.scales.size);
        for ([_]arena_mod.VramSlice{ b.activation, b.scales, b.sums }) |q| {
            try std.testing.expect(q.va % 128 == 0 and q.offset - plane.offset == q.va - plane.va);
            try std.testing.expect(plane.va + q.size <= q.va and q.va + q.size <= plane.va + plane.size);
        }
    }
    try std.testing.expect(pairScratch(s, 1, 5120) == null);
    try std.testing.expect(pairScratch(s, 2, 5120) != null);
    try std.testing.expect(pairScratch(s, 3, 5120) != null);
    try std.testing.expect(pairScratch(s, 25, 5120) == null);
    try std.testing.expect(pairScratch(s, 6, 5152) == null);
    s.sums.size = 1983;
    try std.testing.expect(pairScratch(s, 6, 5120) == null);
}

test "FITQ2 batch paired projection scale planes fit across all TP4 verification widths" {
    for ([_]u32{ 1280, 5120 }) |k| {
        for (4..25) |m| {
            const bytes = m * k;
            const scales = bytes / 32;
            const aligned = std.mem.alignForward(usize, scales, 128);
            const plane = arena_mod.VramSlice{ .va = 4096, .offset = 0, .size = aligned + scales };
            var s = Scratch{ .activation = .{ .va = 8192, .offset = 0, .size = bytes * 2 }, .scales = plane, .sums = plane };
            const b = pairScratch(s, @intCast(m), k).?;
            try std.testing.expectEqual(aligned, b.scales.offset);
            s.sums.size -= 1;
            try std.testing.expect(pairScratch(s, @intCast(m), k) == null);
        }
    }
}
