//! Native packed FITQ2 projection for DeepSeek activations. The descriptor's
//! payload addresses may point to VRAM or GPU-visible host RAM.

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const fitq = @import("../../loader/fitq_loader_common.zig");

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
        return self == .wide and available and m >= 128 and k > 0 and k % 128 == 0 and n > 0 and n % 128 == 0;
    }

    const Launch = struct { kernel: hal.KernelDesc, grid: [3]u32, block: [3]u32 };

    pub fn launch(self: Prefill, kernels: fitq.Fitq2CodeKernels, m: u32, k: u32, n: u32) Launch {
        if (self.supported(m, k, n, kernels.has_bm64_bn128))
            return .{ .kernel = kernels.gemm_a8_bm64_bn128, .grid = .{ (m + 63) / 64, n / 128, 1 }, .block = .{ 256, 1, 1 } };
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
    try t.expect(!mode.supported(193, 128, 192, true));
    const wide = mode.launch(kernels, 193, 5120, 1280);
    try t.expectEqual([3]u32{ 4, 10, 1 }, wide.grid);
    try t.expectEqual([3]u32{ 256, 1, 1 }, wide.block);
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

pub const Projection = struct {
    prefill: Prefill = .base,
    desc: abi.Hix2FitqDesc,
    desc_va: u64,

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
        try self.submitMatmul(device, q, kernels, scratch, out_va, out_stride, tokens, mm_opts);
        if (!sopts.skip_unrot and self.desc.rot_out > 1) {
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
        const lds: u32 = if (self.desc.rot_in > 1024) 16384 else 0;
        try device.submitKernelEx(q, kernels.quant_a8_blk128, .{ tokens, 1, 1 }, .{ 256, 1, 1 }, lds, std.mem.asBytes(&quant), null, opts);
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
        const k = self.desc.k_cols;
        const n = self.desc.r_total;
        const matmul = kernels.forCode(self.desc.code);
        if (tokens <= 4) {
            const use_sk4 = (k >= 512 and matmul.gemv_a8_cta_sk4.symbol_ptr != 0);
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
            const launch = self.prefill.launch(matmul, tokens, k, n);
            try device.submitKernelEx(q, launch.kernel, launch.grid, launch.block, 0, std.mem.asBytes(&gemm), null, opts);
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
