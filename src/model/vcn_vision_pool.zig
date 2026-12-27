//! Shared double-buffered VCN hardware JPEG decode slot + KFD PRIME DMA-BUF import pool.
//! Used by Inkling2, LFM3-Omni, and Qwen4 vision pipelines.
const std = @import("std");
const hal = @import("../hal/hal.zig");
const vcn = @import("../hal/vcn.zig");
const mm = @import("../server/multimodal_decode.zig");

pub const DecodedJpeg = union(enum) {
    nv12: Nv12Frame,
    rgb: mm.DecodedImage,

    pub fn deinit(self: *DecodedJpeg) void {
        switch (self.*) {
            .nv12 => {},
            .rgb => |*d| d.deinit(),
        }
    }
};

/// Submit + finish a baseline JPEG on VCN, falling back to CPU decoding if VCN is
/// unavailable or fails at runtime (submit/wait/import error).
pub fn decodeJpegWithCpuFallback(
    allocator: std.mem.Allocator,
    pool_opt: ?*VcnVisionPool,
    vctx_opt: ?*vcn.VcnContext,
    q_opt: ?hal.QueueHandle,
    slot_idx: usize,
    jpeg_bytes: []const u8,
) !DecodedJpeg {
    if (pool_opt) |pool| {
        if (vctx_opt) |vc| {
            if (q_opt) |q| {
                if (vc.hasHardwareJpeg()) {
                    const hw_frame = pool.submitJpeg(vc, q, slot_idx, jpeg_bytes) catch |err| blk: {
                        std.log.warn("vcn: JPEG submit failed ({s}); retrying on CPU", .{@errorName(err)});
                        break :blk null;
                    };
                    if (hw_frame) |job| {
                        const frame = pool.finishJpeg(vc, job) catch |err| blk: {
                            std.log.warn("vcn: JPEG finish failed ({s}); retrying on CPU", .{@errorName(err)});
                            break :blk null;
                        };
                        if (frame) |f| return .{ .nv12 = f };
                    }
                }
            }
        }
    }
    return .{ .rgb = try mm.decodeBaselineJpegRgb(allocator, jpeg_bytes) };
}

pub const Nv12Frame = struct {
    y_va: u64,
    uv_va: u64,
    y_pitch: u32,
    uv_pitch: u32,
    width: u32,
    height: u32,
    is_gray: bool,
};

pub const VcnJob = struct {
    slot: usize,
    view: vcn.DecodedFrameView,
};

pub const VcnVisionPool = struct {
    pub const NUM_SLOTS: usize = 2;
    pub const INITIAL_SLOT_BYTES: u64 = 4 * 1024 * 1024;
    pub const MAX_SLOT_BYTES: u64 = @as(u64, vcn.MAX_JPEG_DST_BYTES);

    fn clampSlotBytes(nv12_bytes: u64) u64 {
        const aligned = std.mem.alignForward(u64, nv12_bytes, @as(u64, vcn.SLOT_DST_ALIGN));
        return @min(@max(aligned, INITIAL_SLOT_BYTES), MAX_SLOT_BYTES);
    }

    /// Conservative VRAM reservation for `VcnVisionPool` NV12 decode slots given a model's
    /// maximum image dimensions. Each `VcnSlot.dst_bo` allocates on demand starting at
    /// `INITIAL_SLOT_BYTES` (4 MiB), aligns Y pitch to 256 B, height to 16 px, BO size to
    /// `vcn.SLOT_DST_ALIGN` (64 KiB), and is capped at `MAX_SLOT_BYTES` (256 MiB/slot).
    pub fn estimatedSlotsBytes(max_w: u32, max_h: u32) u64 {
        const y_pitch: u64 = std.mem.alignForward(u64, @max(@as(u64, max_w), 1), 256);
        const aligned_h: u64 = std.mem.alignForward(u64, @max(@as(u64, max_h), 1), 16);
        const nv12_bytes: u64 = y_pitch * aligned_h + y_pitch * (aligned_h / 2);
        return @as(u64, NUM_SLOTS) * clampSlotBytes(nv12_bytes);
    }

    /// Per-slot VRAM cap matching `estimatedSlotsBytesForBudget(max_dim, max_pixels)`.
    pub fn maxSlotDstBytesForBudget(max_dim: u32, max_pixels: u64) u64 {
        const d: u64 = @max(@as(u64, max_dim), 1);
        const worst_y: u64 = max_pixels + 255 * d + 15 * d + 255 * 15;
        const nv12_bytes: u64 = (worst_y * 3 + 1) / 2;
        return clampSlotBytes(nv12_bytes);
    }

    /// Worst-case VRAM reservation for `VcnVisionPool` NV12 decode slots given an image stage
    /// bound `(max_dim, max_pixels)`. Because VCN decodes the original JPEG before resizing,
    /// each slot must hold any accepted `w <= max_dim`, `h <= max_dim`, `w * h <= max_pixels`
    /// surface after 256 B pitch, 16 px height, and 64 KiB BO alignment.
    pub fn estimatedSlotsBytesForBudget(max_dim: u32, max_pixels: u64) u64 {
        return @as(u64, NUM_SLOTS) * maxSlotDstBytesForBudget(max_dim, max_pixels);
    }

    /// Enforce a per-slot VRAM cap so geometric growth in `vcn.ensureSlotCapacity` never
    /// exceeds the budget returned by `estimatedSlotsBytesForBudget`.
    pub fn setMaxSlotDstBytes(self: *VcnVisionPool, max_bytes: u64) void {
        const capped: usize = @intCast(@min(max_bytes, MAX_SLOT_BYTES));
        for (&self.vcn_slots) |*slot| {
            slot.max_dst_bytes = capped;
        }
    }

    device: hal.DeviceHAL,
    dev_idx: u32,
    vcn_slots: [NUM_SLOTS]vcn.VcnSlot = .{ .{}, .{} },
    kfd_bufs: [NUM_SLOTS]?hal.GpuBuf = .{ null, null },
    kfd_gens: [NUM_SLOTS]u64 = .{ 0, 0 },
    q1_sigs: [NUM_SLOTS]hal.Signal,
    q1_pending: [NUM_SLOTS]bool = .{ false, false },
    rgb_stage: ?hal.GpuBuf = null,
    rgb_sig: hal.Signal,
    rgb_pending: bool = false,

    pub fn init(device: hal.DeviceHAL, dev_idx: u32) !VcnVisionPool {
        const sig0 = try device.allocSignal(dev_idx);
        errdefer device.freeSignal(dev_idx, sig0);
        const sig1 = try device.allocSignal(dev_idx);
        errdefer device.freeSignal(dev_idx, sig1);
        const rsig = try device.allocSignal(dev_idx);
        return .{
            .device = device,
            .dev_idx = dev_idx,
            .q1_sigs = .{ sig0, sig1 },
            .rgb_sig = rsig,
        };
    }

    pub fn waitSlotGpu(self: *VcnVisionPool, q: hal.QueueHandle, s: usize) !void {
        if (self.q1_pending[s]) {
            try self.device.waitSignal(q, &self.q1_sigs[s], 5_000_000_000);
            self.q1_pending[s] = false;
        }
    }

    pub fn waitPending(self: *VcnVisionPool, q1: hal.QueueHandle) !void {
        for (0..NUM_SLOTS) |s| try self.waitSlotGpu(q1, s);
        if (self.rgb_pending) {
            try self.device.waitSignal(q1, &self.rgb_sig, 5_000_000_000);
            self.rgb_pending = false;
        }
    }

    pub fn deinit(self: *VcnVisionPool, vctx: ?*vcn.VcnContext, q1: ?hal.QueueHandle) void {
        if (q1) |queue| {
            self.waitPending(queue) catch {};
        }
        for (0..NUM_SLOTS) |s| {
            if (self.kfd_bufs[s]) |buf| {
                self.device.freeMem(buf);
                self.kfd_bufs[s] = null;
            }
            if (vctx) |vc| {
                vc.deinitSlot(&self.vcn_slots[s]);
            }
            self.device.freeSignal(self.dev_idx, self.q1_sigs[s]);
        }
        if (self.rgb_stage) |st| {
            self.device.freeMem(st);
            self.rgb_stage = null;
        }
        self.device.freeSignal(self.dev_idx, self.rgb_sig);
    }

    pub fn ensureKfdImport(self: *VcnVisionPool, s: usize, view: vcn.DecodedFrameView) !hal.GpuBuf {
        if (self.kfd_bufs[s]) |buf| {
            if (self.kfd_gens[s] == view.dst_generation) return buf;
            self.device.freeMem(buf);
            self.kfd_bufs[s] = null;
        }
        const imported = try self.device.importDmabuf(self.dev_idx, view.dmabuf_fd, view.bo_size);
        self.kfd_bufs[s] = imported;
        self.kfd_gens[s] = view.dst_generation;
        return imported;
    }

    pub fn ensureRgbStage(self: *VcnVisionPool, need: usize) !hal.GpuBuf {
        if (self.rgb_stage) |st| {
            if (st.size >= need) return st;
            self.device.freeMem(st);
            self.rgb_stage = null;
        }
        const alloc_sz = @max(need, 4 * 1024 * 1024);
        const st = try self.device.allocMem(self.dev_idx, alloc_sz, .host_pinned);
        self.rgb_stage = st;
        return st;
    }

    pub fn submitJpeg(
        self: *VcnVisionPool,
        vctx_opt: ?*vcn.VcnContext,
        q: hal.QueueHandle,
        slot_idx: usize,
        jpeg_bytes: []const u8,
    ) !VcnJob {
        const vc = vctx_opt orelse return error.UnsupportedImageFormat;
        try self.waitSlotGpu(q, slot_idx);
        const view = try vc.submitJpegToSlot(&self.vcn_slots[slot_idx], jpeg_bytes);
        return .{ .slot = slot_idx, .view = view };
    }

    pub fn finishJpeg(
        self: *VcnVisionPool,
        vctx_opt: ?*vcn.VcnContext,
        job: VcnJob,
    ) !Nv12Frame {
        const vc = vctx_opt orelse return error.UnsupportedImageFormat;
        try vc.waitSlot(&self.vcn_slots[job.slot]);
        const buf = try self.ensureKfdImport(job.slot, job.view);
        return .{
            .y_va = buf.va,
            .uv_va = buf.va + job.view.uv_offset,
            .y_pitch = job.view.y_pitch,
            .uv_pitch = job.view.uv_pitch,
            .width = job.view.width,
            .height = job.view.height,
            .is_gray = job.view.is_gray,
        };
    }

    pub fn slotDoneSignal(self: *VcnVisionPool, slot_idx: usize) *hal.Signal {
        return &self.q1_sigs[slot_idx];
    }

    pub fn noteSlotGpuSubmitted(self: *VcnVisionPool, slot_idx: usize) void {
        self.q1_pending[slot_idx] = true;
    }

    pub fn markSlotGpuBusy(self: *VcnVisionPool, q: hal.QueueHandle, slot_idx: usize) !void {
        try self.device.submitBarrier(q, &.{}, &self.q1_sigs[slot_idx]);
        self.q1_pending[slot_idx] = true;
    }
};

test "estimatedSlotsBytes scales dynamically from image dimensions" {
    // 1540x1540 NV12 = 1792 * 1552 * 1.5 = 4,171,776 B -> 4 MiB/slot * 2 = 8 MiB
    try std.testing.expectEqual(@as(u64, 2 * 4 * 1024 * 1024), VcnVisionPool.estimatedSlotsBytes(1540, 1540));
    // 3840x2160 NV12 = 3840 * 2160 * 1.5 = 12,441,600 B -> aligned 64 KiB * 2 slots
    const uhd_per_slot = std.mem.alignForward(u64, 3840 * 2160 + 3840 * 1080, vcn.SLOT_DST_ALIGN);
    try std.testing.expectEqual(@as(u64, 2 * uhd_per_slot), VcnVisionPool.estimatedSlotsBytes(3840, 2160));
    // Clamped at MAX_SLOT_BYTES (256 MiB/slot) for oversized dimensions
    try std.testing.expectEqual(@as(u64, 2 * VcnVisionPool.MAX_SLOT_BYTES), VcnVisionPool.estimatedSlotsBytes(16384, 16384));
    // Stage-bounded 16384 max dim / 64M pixels covers 16000x4000, 4096x16384, and 16384x4080->4096 growth.
    const per_slot_cap = VcnVisionPool.maxSlotDstBytesForBudget(16_384, 64 * 1024 * 1024);
    const budgeted = VcnVisionPool.estimatedSlotsBytesForBudget(16_384, 64 * 1024 * 1024);
    try std.testing.expectEqual(@as(u64, VcnVisionPool.NUM_SLOTS) * per_slot_cap, budgeted);
    try std.testing.expect(budgeted >= VcnVisionPool.estimatedSlotsBytes(16_000, 4_000));
    try std.testing.expect(budgeted >= VcnVisionPool.estimatedSlotsBytes(4_096, 16_384));
    try std.testing.expect(budgeted < 2 * VcnVisionPool.MAX_SLOT_BYTES);
    const grew_from_4080 = vcn.nextSlotDstBytes(
        vcn.nextSlotDstBytes(0, 16_384 * 4_080 * 3 / 2, @intCast(per_slot_cap)),
        16_384 * 4_096 * 3 / 2,
        @intCast(per_slot_cap),
    );
    try std.testing.expect(@as(u64, VcnVisionPool.NUM_SLOTS) * @as(u64, grew_from_4080) <= budgeted);
}

test "decodeJpegWithCpuFallback falls back cleanly when VCN unavailable" {
    var dec = try decodeJpegWithCpuFallback(std.testing.allocator, null, null, null, 0, &vcn.TEST_JPEG_64X64);
    defer dec.deinit();
    switch (dec) {
        .rgb => |img| {
            try std.testing.expectEqual(@as(u32, 64), img.width);
            try std.testing.expectEqual(@as(u32, 64), img.height);
        },
        .nv12 => return error.TestUnexpectedResult,
    }
}
