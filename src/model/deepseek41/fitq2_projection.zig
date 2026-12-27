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

pub const Projection = struct {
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

        const matmul = kernels.forCode(self.desc.code);
        if (tokens <= 4) {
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
            try device.submitKernelEx(q, matmul.gemv_a8, .{ (n + 63) / 64, tokens, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gemv), null, opts);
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
            try device.submitKernelEx(q, matmul.gemm_a8, .{ (tokens + 31) / 32, (n + 63) / 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gemm), null, opts);
        }

        if (self.desc.rot_out > 1) {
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
    }
};
