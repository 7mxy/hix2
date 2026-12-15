// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! KFD/AQL-backed `BatchEncoder` for the V620 (gfx1030) quantizer path.
//!
//! `KfdBatchRuntime` opens the GPU through the existing `kfd_backend.Backend`,
//! loads the offline-compiled `fwht128.hsaco` and Viterbi HSACOs with
//! `Backend.loadKernelsFromDir` plus `DeviceHAL.loadHsacoFile`, and keeps
//! reusable device buffers for one batch of 16x16 (256-float) target tiles.
//!
//! `hi2_v62` applies the FWHT-128 input rotation and row scaling on the CPU
//! before filling `BatchEncoder` targets (the same prepared-target contract the
//! Metal batch path uses). The batch callback therefore dispatches only the
//! Viterbi kernel; re-running FWHT-128 over the 16x16 tiles would double-rotate
//! and mix rows, changing the HI2 format semantics. Both `fwht128.hsaco` and
//! `viterbi_u24_k2p5.hsaco` are still loaded by `Backend.loadKernelsFromDir` so
//! the backend verifies the complete quantizer kernel pair.
//!
//! `kir_plan` supplies each codec's `(ks, nw, fine-bit)` geometry, dispatch
//! chunking (`tiles_per_dispatch`), and launch bounds; this file maps cid to the
//! matching compiled KFD kernel:
//!   2  -> kir_hip_viterbi_u24_k2p5 (existing backend path)
//!   5  -> kir_hip_viterbi_u24_f1_k2p75
//!   8  -> kir_hip_viterbi_u24_k3
//!   11 -> kir_hip_viterbi_u24_ih4s_k3p5_d3
//!   12 -> kir_hip_viterbi_u24_ih4s_k3p5
//!   15 -> kir_hip_viterbi_u24_p3sum_k2p75

const std = @import("std");
const kfd_backend = @import("kfd_backend");
const hi2_v62 = @import("hi2_v62");
const kir_plan = @import("kir_plan");

/// HI2 codec 2 (`u24_tri_k2p5`, ks=10, nw=20) keeps the original backend
/// kernel `kir_hip_viterbi_u24_k2p5`.
pub const KFD_CODEC_ID: u8 = 2;

const TARGET_ARCH_SPEC = kir_plan.specFor(.gfx1030);
const TILE_ELEMS: usize = @intCast(kir_plan.TILE_ELEMS);

const K3_HSACO_FILE: []const u8 = "viterbi_u24_k3.hsaco";
const K3_KERNEL_NAME: [:0]const u8 = "kir_hip_viterbi_u24_k3";
const F1_HSACO_FILE: []const u8 = "viterbi_u24_f1.hsaco";
const F1_KERNEL_NAME: [:0]const u8 = "kir_hip_viterbi_u24_f1_k2p75";
const GENERIC_HSACO_FILE: []const u8 = "viterbi_u24_generic.hsaco";
const IH4S_D3_KERNEL_NAME: [:0]const u8 = "kir_hip_viterbi_u24_ih4s_k3p5_d3";
const IH4S_KERNEL_NAME: [:0]const u8 = "kir_hip_viterbi_u24_ih4s_k3p5";
const P3SUM_KERNEL_NAME: [:0]const u8 = "kir_hip_viterbi_u24_p3sum_k2p75";

const ViterbiKernelArgs = extern struct {
    src_va: u64 = 0,
    qout_va: u64 = 0,
    words_va: u64 = 0,
    num_tiles: u32 = 0,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(ViterbiKernelArgs) != 32) @compileError("ViterbiKernelArgs must be 32 bytes");
    if (@offsetOf(ViterbiKernelArgs, "src_va") != 0) @compileError("ViterbiKernelArgs.src_va offset");
    if (@offsetOf(ViterbiKernelArgs, "qout_va") != 8) @compileError("ViterbiKernelArgs.qout_va offset");
    if (@offsetOf(ViterbiKernelArgs, "words_va") != 16) @compileError("ViterbiKernelArgs.words_va offset");
    if (@offsetOf(ViterbiKernelArgs, "num_tiles") != 24) @compileError("ViterbiKernelArgs.num_tiles offset");
}

fn checkKernelDescriptor(kernel: kfd_backend.KernelDesc) !kfd_backend.KernelDesc {
    if (kernel.wavefront_size != TARGET_ARCH_SPEC.wave_size) return error.UnsupportedWavefront;
    if (kernel.private_segment_size != 0) return error.ScratchNotZero;
    return kernel;
}

fn loadViterbiKernel(
    backend: *kfd_backend.Backend,
    allocator: std.mem.Allocator,
    io: std.Io,
    hsaco_dir: []const u8,
    filename: []const u8,
    symbol: [:0]const u8,
) !kfd_backend.KernelDesc {
    const module = try backend.device.loadHsacoFile(
        allocator,
        io,
        backend.dev_idx,
        hsaco_dir,
        filename,
    );
    return checkKernelDescriptor(try backend.device.getKernel(module, symbol));
}

/// Owns the KFD backend, loaded kernels, and reusable device buffers for
/// batched Viterbi encoding. Dispatches are synchronous on the backend queue.
pub const KfdBatchRuntime = struct {
    backend: kfd_backend.Backend,
    src_buf: ?kfd_backend.GpuBuf = null,
    q_buf: ?kfd_backend.GpuBuf = null,
    words_buf: ?kfd_backend.GpuBuf = null,
    live_num_cus: u32,
    k2p5_kernel: kfd_backend.KernelDesc,
    k3_kernel: kfd_backend.KernelDesc,
    f1_kernel: kfd_backend.KernelDesc,
    ih4s_d3_kernel: kfd_backend.KernelDesc,
    ih4s_kernel: kfd_backend.KernelDesc,
    p3sum_kernel: kfd_backend.KernelDesc,

    /// Initializes the KFD device/queue and loads the quantizer HSACOs from
    /// `hsaco_dir` (`<dir>/<gfx>/<file>` or `<dir>/<file>`).
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        hsaco_dir: []const u8,
    ) !KfdBatchRuntime {
        var backend = try kfd_backend.Backend.init(allocator, .{
            .arch_filter = "gfx1030",
        });
        errdefer backend.deinit();
        try backend.loadKernelsFromDir(allocator, io, hsaco_dir);
        const k2p5_kernel = backend.viterbi_kernel orelse return error.KernelNotLoaded;
        const k3_kernel = try loadViterbiKernel(
            &backend,
            allocator,
            io,
            hsaco_dir,
            K3_HSACO_FILE,
            K3_KERNEL_NAME,
        );
        const f1_kernel = try loadViterbiKernel(
            &backend,
            allocator,
            io,
            hsaco_dir,
            F1_HSACO_FILE,
            F1_KERNEL_NAME,
        );
        const generic_module = try backend.device.loadHsacoFile(
            allocator,
            io,
            backend.dev_idx,
            hsaco_dir,
            GENERIC_HSACO_FILE,
        );
        const ih4s_d3_kernel = try checkKernelDescriptor(
            try backend.device.getKernel(generic_module, IH4S_D3_KERNEL_NAME),
        );
        const ih4s_kernel = try checkKernelDescriptor(
            try backend.device.getKernel(generic_module, IH4S_KERNEL_NAME),
        );
        const p3sum_kernel = try checkKernelDescriptor(
            try backend.device.getKernel(generic_module, P3SUM_KERNEL_NAME),
        );
        const gpu = backend.topo.gpus[0];
        const simd_per_cu = @max(@as(u32, 1), gpu.simd_per_cu);
        const live_num_cus = @max(@as(u32, 1), gpu.simd_count / simd_per_cu);
        return .{
            .backend = backend,
            .live_num_cus = live_num_cus,
            .k2p5_kernel = k2p5_kernel,
            .k3_kernel = k3_kernel,
            .f1_kernel = f1_kernel,
            .ih4s_d3_kernel = ih4s_d3_kernel,
            .ih4s_kernel = ih4s_kernel,
            .p3sum_kernel = p3sum_kernel,
        };
    }

    pub fn deinit(self: *KfdBatchRuntime) void {
        if (self.src_buf) |buf| self.backend.freeMem(buf);
        if (self.q_buf) |buf| self.backend.freeMem(buf);
        if (self.words_buf) |buf| self.backend.freeMem(buf);
        self.src_buf = null;
        self.q_buf = null;
        self.words_buf = null;
        self.backend.deinit();
        self.* = undefined;
    }

    pub fn encoder(self: *KfdBatchRuntime) hi2_v62.BatchEncoder {
        return .{
            .ctx = @ptrCast(self),
            .encode_fn = encodeBatch,
        };
    }

    fn kernelFor(self: *const KfdBatchRuntime, cid: u8) ?kfd_backend.KernelDesc {
        return switch (cid) {
            KFD_CODEC_ID => self.k2p5_kernel,
            5 => self.f1_kernel,
            8 => self.k3_kernel,
            11 => self.ih4s_d3_kernel,
            12 => self.ih4s_kernel,
            15 => self.p3sum_kernel,
            else => null,
        };
    }

    /// BatchEncoder only exposes the flattened tile count; encode it as a
    /// 16-row x (16 * n_tiles)-column matrix so `kir_plan` applies the same
    /// 16x16 tile geometry and LLC/occupancy dispatch plan.
    fn planFor(self: *const KfdBatchRuntime, cid: u8, n_tiles: u32) !kir_plan.EncodePlan {
        if (n_tiles == 0 or n_tiles > std.math.maxInt(u32) / kir_plan.TILE_W) {
            return error.InvalidKfdBatchShape;
        }
        return kir_plan.planEncodeLive(
            TARGET_ARCH_SPEC,
            self.live_num_cus,
            cid,
            kir_plan.TILE_H,
            n_tiles * kir_plan.TILE_W,
        );
    }

    /// Returns a device buffer of at least `bytes` bytes, growing the cached
    /// slot when a larger batch needs it. `host_pinned` (GTT, host-mapped)
    /// avoids the blit kernel dependency that the quantizer module does not
    /// embed.
    fn ensureBuffer(
        self: *KfdBatchRuntime,
        slot: *?kfd_backend.GpuBuf,
        bytes: usize,
    ) !kfd_backend.GpuBuf {
        if (slot.*) |buf| {
            if (buf.size >= bytes) return buf;
        }
        const new_buf = try self.backend.allocMem(bytes, .host_pinned);
        if (slot.*) |old| self.backend.freeMem(old);
        slot.* = new_buf;
        return new_buf;
    }

    fn dispatchViterbi(
        self: *KfdBatchRuntime,
        kernel: kfd_backend.KernelDesc,
        threads_per_block: u32,
        src_va: u64,
        qout_va: u64,
        words_va: u64,
        num_tiles: u32,
    ) !void {
        if (num_tiles == 0) return;
        if (threads_per_block != kfd_backend.VITERBI_THREADS) return error.LaunchBoundsMismatch;
        const args = ViterbiKernelArgs{
            .src_va = src_va,
            .qout_va = qout_va,
            .words_va = words_va,
            .num_tiles = num_tiles,
        };
        try self.backend.device.submitKernel(
            self.backend.queue,
            kernel,
            .{ num_tiles, 1, 1 },
            .{ threads_per_block, 1, 1 },
            0,
            std.mem.asBytes(&args),
            &self.backend.signal,
        );
        try self.backend.device.waitSignal(
            self.backend.queue,
            &self.backend.signal,
            kfd_backend.DEFAULT_TIMEOUT_NS,
        );
    }

    /// `BatchEncoder.encode_fn`: encodes `targets` (`[n_tiles, 256]` f32,
    /// already FWHT-rotated and row-scaled by `hi2_v62`) into `q_tiles`
    /// (`[n_tiles, 256]` i8) and `words` (`[n_tiles, nw]` u32).
    pub fn encodeBatch(
        ctx: ?*anyopaque,
        cid: u8,
        targets: []const f32,
        q_tiles: []i8,
        words: []u32,
    ) anyerror!void {
        const self: *KfdBatchRuntime = @ptrCast(@alignCast(ctx orelse return error.MissingKfdContext));
        const kernel = self.kernelFor(cid) orelse return error.UnsupportedKfdCodec;
        if (targets.len == 0 or targets.len % TILE_ELEMS != 0) return error.InvalidKfdBatchShape;
        const n_tiles_usize = targets.len / TILE_ELEMS;
        if (n_tiles_usize > std.math.maxInt(u32)) return error.InvalidKfdBatchShape;
        const n_tiles: u32 = @intCast(n_tiles_usize);
        const plan = self.planFor(cid, n_tiles) catch |err| switch (err) {
            error.UnsupportedCodec => return error.UnsupportedKfdCodec,
            error.InvalidShape => return error.InvalidKfdBatchShape,
            else => return err,
        };
        if (q_tiles.len != targets.len) return error.InvalidKfdBatchShape;
        if (words.len != n_tiles_usize * @as(usize, plan.nw)) return error.InvalidKfdBatchShape;
        if (plan.cid != cid or plan.ks == 0) return error.PlanDispatchMismatch;
        if (kernel.wavefront_size != plan.launch_bounds.wave_size) return error.UnsupportedWavefront;
        if (kernel.vgpr_count > plan.launch_bounds.max_vgprs) return error.VgprBudgetExceeded;
        if (kernel.group_segment_size > plan.launch_bounds.lds_bytes) return error.LdsBudgetExceeded;
        if (plan.tiles_per_dispatch == 0) return error.PlanDispatchMismatch;

        const src_bytes = targets.len * @sizeOf(f32);
        const q_bytes = q_tiles.len * @sizeOf(i8);
        const words_bytes = words.len * @sizeOf(u32);

        const src_buf = try self.ensureBuffer(&self.src_buf, src_bytes);
        const q_buf = try self.ensureBuffer(&self.q_buf, q_bytes);
        const words_buf = try self.ensureBuffer(&self.words_buf, words_bytes);

        try self.backend.copyH2D(src_buf, 0, std.mem.sliceAsBytes(targets));
        const src_tile_bytes: u64 = @as(u64, @intCast(TILE_ELEMS)) * @sizeOf(f32);
        const q_tile_bytes: u64 = @as(u64, @intCast(TILE_ELEMS)) * @sizeOf(i8);
        const words_tile_bytes: u64 = @as(u64, plan.nw) * @sizeOf(u32);
        var tile_base: u32 = 0;
        var dispatch_count: u32 = 0;
        while (tile_base < n_tiles) {
            const remaining = n_tiles - tile_base;
            const tile_count = @min(plan.tiles_per_dispatch, remaining);
            try self.dispatchViterbi(
                kernel,
                plan.launch_bounds.threads_per_block,
                src_buf.va + @as(u64, tile_base) * src_tile_bytes,
                q_buf.va + @as(u64, tile_base) * q_tile_bytes,
                words_buf.va + @as(u64, tile_base) * words_tile_bytes,
                tile_count,
            );
            tile_base += tile_count;
            dispatch_count += 1;
        }
        if (dispatch_count != plan.num_dispatches) return error.PlanDispatchMismatch;
        try self.backend.copyD2H(q_buf, 0, std.mem.sliceAsBytes(q_tiles));
        try self.backend.copyD2H(words_buf, 0, std.mem.sliceAsBytes(words));
    }
};
