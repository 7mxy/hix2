//! Shared launchers for the LFM block ops used by every encoder stack (vision tower, audio encoder): RMSNorm, residual
//! add, SwiGLU, LayerNorm, bias + activation, the tiled dense GEMM and the SwiGLU MLP block.
const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const kernel_bundle = @import("../../hal/kernel_bundle.zig");
const dense_gemm = @import("../dense_gemm.zig");
const runner = @import("runner.zig");

pub const Act = enum(u32) { none = 0, gelu = 1, silu = 2 };
pub const Seg = struct { w: u64, out: u64, n: u32 };

pub const BlockOps = struct {
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    rmsnorm: hal.KernelDesc,
    swiglu_k: hal.KernelDesc,
    add_k: hal.KernelDesc,
    layernorm: hal.KernelDesc,
    bias_act: hal.KernelDesc,
    dense_multi: hal.KernelDesc,
    gemv_f16_multi: hal.KernelDesc,
    gemm_k: dense_gemm.Kernels,

    pub fn load(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, q: hal.QueueHandle, sig: *hal.Signal, hsaco_dir: []const u8) !BlockOps {
        const blk = try runner.loadModule(allocator, io, device, hsaco_dir, "lfm3_block");
        const gemm_mod = try runner.loadModule(allocator, io, device, hsaco_dir, "dense_gemm");
        const common = try runner.loadModule(allocator, io, device, hsaco_dir, "common_ops");
        var ops: BlockOps = .{
            .device = device,
            .q = q,
            .sig = sig,
            .rmsnorm = undefined,
            .swiglu_k = undefined,
            .add_k = undefined,
            .layernorm = undefined,
            .bias_act = undefined,
            .dense_multi = undefined,
            .gemv_f16_multi = undefined,
            .gemm_k = try dense_gemm.Kernels.load(device, gemm_mod),
        };
        try kernel_bundle.loadRequiredInto(&ops, device, blk, .{
            .rmsnorm = "hix2_lfm3_rmsnorm_f16",
            .swiglu_k = "hix2_lfm3_swiglu_f16",
            .add_k = "hix2_lfm3_add_f16",
            .layernorm = "hix2_lfm3_layernorm_f16",
            .bias_act = "hix2_lfm3_bias_act_f16",
        });
        try kernel_bundle.loadRequiredInto(&ops, device, common, .{
            .dense_multi = "hix2_batched_dense_multi",
            .gemv_f16_multi = "hix2_gemv_f16_multi",
        });
        return ops;
    }

    pub fn sync(self: *const BlockOps) !void {
        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 30_000_000_000);
    }

    /// Small-M GEMV keeping weights in L2/Infinity Cache when reusable across CTAs/tokens,
    /// streaming SLC/DLC via `arch_spec` only when footprint exceeds cache limits.
    pub fn multiGemv(self: *const BlockOps, m: u32, k_cols: u32, segs: []const abi.Hix2BatchedDenseSeg) !void {
        try dense_gemm.submitBatchedMultiForArch(
            self.device,
            self.q,
            self.dense_multi,
            self.gemv_f16_multi,
            m,
            k_cols,
            segs,
            null,
            .{},
        );
    }

    /// out[m, seg.n] = x[m, k_cols] * W^T: GEMV for small M (K % 8 == 0), tiled GEMM at/above `gemm_min_m`.
    pub fn gemm(self: *const BlockOps, x: u64, m: u32, k_cols: u32, segs_in: []const Seg) !void {
        if (m < runner.gemm_min_m and (k_cols & 7) == 0 and segs_in.len <= abi.HIX2_BATCHED_DENSE_MAX_SEGS) {
            var gsegs: [abi.HIX2_BATCHED_DENSE_MAX_SEGS]abi.Hix2BatchedDenseSeg = undefined;
            for (segs_in, 0..) |s, i| {
                gsegs[i] = .{ .x_va = x, .w_va = s.w, .w_scale_va = 0, .out_va = s.out, .n_rows = s.n, .ldx = k_cols, .ldo = s.n, .out_f32 = 0 };
            }
            return self.multiGemv(m, k_cols, gsegs[0..segs_in.len]);
        }
        var segs: [abi.HIX2_PREFILL_MAX_GEMM_SEG]abi.Hix2DenseGemmSeg = undefined;
        for (segs_in, 0..) |s, i| segs[i] = .{ .x_va = x, .w_va = s.w, .out_va = s.out, .g_begin = 0, .g_end = 0, .n_rows = s.n, .ldx = k_cols, .ldo = s.n, .out_f32 = 0 };
        try dense_gemm.submit(self.device, self.q, self.gemm_k, m, k_cols, segs[0..segs_in.len], false);
    }

    pub fn rmsResid(self: *const BlockOps, x: u64, w: u64, resid: u64, out: u64, m: u32, hidden: u32, eps: f32) !void {
        const a = abi.Hix2Lfm3RmsNormArgs{ .x_va = x, .w_va = w, .resid_va = resid, .out_va = out, .hidden = hidden, .eps = eps };
        try self.device.submitKernel(self.q, self.rmsnorm, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a), null);
    }

    pub fn rms(self: *const BlockOps, x: u64, w: u64, out: u64, m: u32, hidden: u32, eps: f32) !void {
        return self.rmsResid(x, w, 0, out, m, hidden, eps);
    }

    /// a += b (f16 rounded), n elements.
    pub fn add(self: *const BlockOps, a_va: u64, b_va: u64, n: u64) !void {
        const a = abi.Hix2Lfm3AddArgs{ .a_va = a_va, .b_va = b_va, .out_va = a_va, .n = n };
        try self.device.submitKernel(self.q, self.add_k, .{ @intCast((n + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a), null);
    }

    pub fn swiglu(self: *const BlockOps, a_va: u64, b_va: u64, out_va: u64, n: u64) !void {
        const a = abi.Hix2Lfm3SwigluArgs{ .a_va = a_va, .b_va = b_va, .out_va = out_va, .n = n };
        try self.device.submitKernel(self.q, self.swiglu_k, .{ @intCast((n + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a), null);
    }

    pub fn layerNorm(self: *const BlockOps, x: u64, w: u64, b: u64, out: u64, rows: u32, width: u32, eps: f32) !void {
        const a = abi.Hix2Lfm3LayerNormArgs{ .x_va = x, .w_va = w, .b_va = b, .out_va = out, .width = width, .eps = eps };
        try self.device.submitKernel(self.q, self.layernorm, .{ rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a), null);
    }

    /// x = act(x + bias) in place, [rows, width].
    pub fn biasAct(self: *const BlockOps, x: u64, bias: u64, rows: u32, width: u32, act: Act) !void {
        const n: u64 = @as(u64, rows) * width;
        const a = abi.Hix2Lfm3BiasActArgs{ .x_va = x, .bias_va = bias, .out_va = x, .n = n, .width = width, .act = @backingInt(act) };
        try self.device.submitKernel(self.q, self.bias_act, .{ @intCast((n + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a), null);
    }

    pub const MlpW = struct { ffn_norm: u64, w1: u64, w3: u64, w2: u64 };
    pub const MlpBuf = struct { n: u64, ma: u64, mb: u64, ms: u64, t: u64 };

    /// h += [post_norm](w2(silu(w1 n) * w3 n)), n = rms(h, ffn_norm). `post_norm` is the sandwich norm of the codec decoder.
    pub fn mlp(self: *const BlockOps, h: u64, w: MlpW, b: MlpBuf, m: u32, hidden: u32, inter: u32, eps: f32) !void {
        return self.mlpPost(h, w, 0, b, m, hidden, inter, eps);
    }

    pub fn mlpPost(self: *const BlockOps, h: u64, w: MlpW, post_norm: u64, b: MlpBuf, m: u32, hidden: u32, inter: u32, eps: f32) !void {
        try self.rms(h, w.ffn_norm, b.n, m, hidden, eps);
        try self.gemm(b.n, m, hidden, &.{ .{ .w = w.w1, .out = b.ma, .n = inter }, .{ .w = w.w3, .out = b.mb, .n = inter } });
        try self.swiglu(b.ma, b.mb, b.ms, @as(u64, m) * inter);
        try self.gemm(b.ms, m, inter, &.{.{ .w = w.w2, .out = b.t, .n = hidden }});
        if (post_norm != 0) {
            try self.rmsResid(b.t, post_norm, h, h, m, hidden, eps);
        } else {
            try self.add(h, b.t, @as(u64, m) * hidden);
        }
    }
};
