//! Native Apple Silicon Metal HAL (`hix2-kir-metal`) backed by Objective-C Metal bridge.
//! Uses `MTLResourceStorageModeShared` unified memory so `GpuBuf.va == MTLBuffer.gpuAddress`
//! and `GpuBuf.host_ptr == MTLBuffer.contents` with zero ABI changes across all HIX2 kernels.
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const has_metal_bridge = builtin.os.tag == .macos and build_options.build_metal;
const abi = @import("abi");
const hal = @import("hal.zig");
const aql_graph = @import("aql_graph.zig");
const metal_arch = @import("../gpu/metal_arch.zig");

const c = struct {
    pub const Hix2MetalContext = opaque {};

    pub const Hix2MetalDeviceInfo = extern struct {
        name: [128]u8,
        arch_name: [64]u8,
        recommended_working_set_bytes: u64,
        physical_memory_bytes: u64,
        max_buffer_length: u64,
        max_tg_memory_bytes: u32,
        max_tg_threads: u32,
        gpu_cores: u32,
        has_unified_memory: u32,
        has_apple9: u32,
        has_apple10: u32,
        has_metal4: u32,
        has_nax: u32,
    };

    pub const Hix2MetalBuffer = extern struct {
        gpu_va: u64,
        size: u64,
        handle: u64,
        host_ptr: ?*anyopaque,
    };

    pub const Hix2MetalKernelInfo = extern struct {
        handle: u64,
        max_tg_threads: u32,
        simd_width: u32,
    };

    pub const Hix2MetalReplayOp = extern struct {
        kind: u32,
        pad0: u32,
        kernel_handle: u64,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        ka_len: u32,
        ka_off: u64,
        dst_va: u64,
        src_va: u64,
        copy_bytes: u64,
    };

    extern "c" fn hix2_metal_create(out_info: *Hix2MetalDeviceInfo) ?*Hix2MetalContext;
    extern "c" fn hix2_metal_destroy(ctx: *Hix2MetalContext) void;
    extern "c" fn hix2_metal_get_device(ctx: *Hix2MetalContext) ?*anyopaque;
    extern "c" fn hix2_metal_alloc_buffer(ctx: *Hix2MetalContext, bytes: u64, out_buf: *Hix2MetalBuffer) i32;
    extern "c" fn hix2_metal_free_buffer(ctx: *Hix2MetalContext, handle: u64) void;
    extern "c" fn hix2_metal_load_library(ctx: *Hix2MetalContext, data: [*]const u8, len: usize, out_mod_handle: *u64) i32;
    extern "c" fn hix2_metal_get_kernel(ctx: *Hix2MetalContext, mod_handle: u64, name: [*:0]const u8, out_kern: *Hix2MetalKernelInfo) i32;
    extern "c" fn hix2_metal_create_queue(ctx: *Hix2MetalContext, priority: u32, out_q_handle: *u64) i32;
    extern "c" fn hix2_metal_destroy_queue(ctx: *Hix2MetalContext, q_handle: u64) void;
    extern "c" fn hix2_metal_alloc_signal(ctx: *Hix2MetalContext, out_sig_handle: *u64) i32;
    extern "c" fn hix2_metal_free_signal(ctx: *Hix2MetalContext, sig_handle: u64) void;
    extern "c" fn hix2_metal_poll_signal(ctx: *Hix2MetalContext, sig_handle: u64) i32;
    extern "c" fn hix2_metal_wait_signal(ctx: *Hix2MetalContext, q_handle: u64, sig_handle: u64, timeout_ns: u64) i32;
    extern "c" fn hix2_metal_submit_kernel(
        ctx: *Hix2MetalContext,
        q_handle: u64,
        kern_handle: u64,
        grid: *const [3]u32,
        block: *const [3]u32,
        lds_bytes: u32,
        kernargs: ?*const anyopaque,
        kernarg_len: usize,
        sig_handle: u64,
    ) i32;
    extern "c" fn hix2_metal_submit_kernel_textures(
        ctx: *Hix2MetalContext,
        q_handle: u64,
        kern_handle: u64,
        grid: *const [3]u32,
        block: *const [3]u32,
        lds_bytes: u32,
        kernargs: ?*const anyopaque,
        kernarg_len: usize,
        tex_refs: ?[*]const ?*const anyopaque,
        num_textures: u32,
        retain_refs: ?[*]const ?*const anyopaque,
        num_retains: u32,
        sig_handle: u64,
    ) i32;
    extern "c" fn hix2_metal_submit_copy(ctx: *Hix2MetalContext, q_handle: u64, dst_va: u64, src_va: u64, nbytes: u64, sig_handle: u64) i32;
    extern "c" fn hix2_metal_submit_copy_batch(ctx: *Hix2MetalContext, q_handle: u64, descs_va: u64, count_va: u64, max_descs: u32, sig_handle: u64) i32;
    extern "c" fn hix2_metal_flush_queue(ctx: *Hix2MetalContext, q_handle: u64, sig_handle: u64) i32;
    extern "c" fn hix2_metal_sync_all(ctx: *Hix2MetalContext, q_handle: u64) i32;
    extern "c" fn hix2_metal_replay_ops(
        ctx: *Hix2MetalContext,
        q_handle: u64,
        kernarg_base: ?[*]const u8,
        ops: [*]const Hix2MetalReplayOp,
        num_ops: usize,
        sig_handle: u64,
    ) i32;
};

pub const MetalHal = struct {
    allocator: std.mem.Allocator,
    ctx: ?*anyopaque = null,
    info: hal.GpuInfo = undefined,
    caps: metal_arch.MetalCapabilities = .{},
    device_name_buf: [128]u8 = @splat(0),
    device_name_len: usize = 0,
    arch_name_buf: [64]u8 = @splat(0),
    arch_name_len: usize = 0,
    queues: std.ArrayList(u64) = std.ArrayList(u64).empty,
    capture_graphs: std.ArrayList(?*aql_graph.AqlGraph) = std.ArrayList(?*aql_graph.AqlGraph).empty,
    kernel_names: std.ArrayList([]u8) = std.ArrayList([]u8).empty,
    replay_scratch: std.ArrayList(c_types.ReplayOp) = std.ArrayList(c_types.ReplayOp).empty,
    blit_copy_k: ?hal.KernelDesc = null,
    blit_batch_k: ?hal.KernelDesc = null,

    const c_types = struct {
        const ReplayOp = c.Hix2MetalReplayOp;
    };

    pub fn create(allocator: std.mem.Allocator) hal.Error!*MetalHal {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = allocator.create(MetalHal) catch return error.OutOfMemory;
        errdefer allocator.destroy(self);

        var dev_info: c.Hix2MetalDeviceInfo = std.mem.zeroes(c.Hix2MetalDeviceInfo);
        const mctx = c.hix2_metal_create(&dev_info) orelse return error.InvalidGpu;

        const name_slice = std.mem.sliceTo(&dev_info.name, 0);
        const arch_slice = std.mem.sliceTo(&dev_info.arch_name, 0);
        const cores = if (dev_info.gpu_cores > 0) dev_info.gpu_cores else metal_arch.inferGpuCoresFromName(name_slice);
        const vram_bytes: u64 = if (dev_info.recommended_working_set_bytes > 0)
            dev_info.recommended_working_set_bytes
        else
            dev_info.physical_memory_bytes * 3 / 4;

        self.* = .{
            .allocator = allocator,
            .ctx = mctx,
            .device_name_len = @min(name_slice.len, 128),
            .arch_name_len = @min(arch_slice.len, 64),
            .info = .{
                .dev_idx = 0,
                .gpu_id = 0,
                .drm_render_minor = 0,
                .simd_count = cores * 2, // cu_count = simd_count / 2 == gpu_cores
                .gfx_target = hal.METAL_GFX_TARGET,
                .location_id = 0,
                .vram_bytes = vram_bytes,
                .simd_per_cu = 2,
                .max_waves_per_simd = 16,
                .lds_size_bytes = if (dev_info.max_tg_memory_bytes > 0) dev_info.max_tg_memory_bytes else 32 * 1024,
                .wave_size = 32,
                .has_nax = dev_info.has_nax != 0,
            },
            .caps = .{
                .gpu_cores = cores,
                .simd_width = 32,
                .max_tg_threads = if (dev_info.max_tg_threads > 0) dev_info.max_tg_threads else 1024,
                .max_tg_mem_bytes = if (dev_info.max_tg_memory_bytes > 0) dev_info.max_tg_memory_bytes else 32 * 1024,
                .recommended_working_set_bytes = vram_bytes,
                .physical_memory_bytes = dev_info.physical_memory_bytes,
                .unified_memory = dev_info.has_unified_memory != 0,
                .has_metal4 = dev_info.has_metal4 != 0,
                .has_tensor_ops = dev_info.has_metal4 != 0,
                .has_nax = dev_info.has_nax != 0,
                .family = if (dev_info.has_apple10 != 0) .apple10 else if (dev_info.has_apple9 != 0) .apple9 else .apple8,
            },
        };
        @memcpy(self.device_name_buf[0..self.device_name_len], name_slice[0..self.device_name_len]);
        @memcpy(self.arch_name_buf[0..self.arch_name_len], arch_slice[0..self.arch_name_len]);
        return self;
    }

    pub fn deviceName(self: *const MetalHal) []const u8 {
        return self.device_name_buf[0..self.device_name_len];
    }

    pub fn archName(self: *const MetalHal) []const u8 {
        return self.arch_name_buf[0..self.arch_name_len];
    }

    pub fn halHandle(self: *MetalHal) hal.DeviceHAL {
        return .{ .ctx = self, .vtable = &vtable };
    }

    pub fn metalDeviceRef(self: *const MetalHal) ?*anyopaque {
        if (comptime !has_metal_bridge) return null;
        if (self.ctx == null) return null;
        return c.hix2_metal_get_device(self.bridgeCtx());
    }

    pub fn submitKernelWithTextures(
        self: *MetalHal,
        q: hal.QueueHandle,
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernargs: []const u8,
        tex_refs: []const ?*const anyopaque,
        retain_refs: []const ?*const anyopaque,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        if (comptime !has_metal_bridge) return error.Unsupported;
        if (q.idx >= self.queues.items.len or self.queues.items[q.idx] == 0) return error.InvalidGpu;
        if (self.capture_graphs.items[q.idx] != null) return error.Unsupported;
        const sig_h: u64 = if (signal) |s| s.handle_va else 0;
        const rc = c.hix2_metal_submit_kernel_textures(
            self.bridgeCtx(),
            self.queues.items[q.idx],
            k.symbol_ptr,
            &grid,
            &block,
            lds_bytes,
            if (kernargs.len > 0) kernargs.ptr else null,
            kernargs.len,
            if (tex_refs.len > 0) tex_refs.ptr else null,
            @intCast(tex_refs.len),
            if (retain_refs.len > 0) retain_refs.ptr else null,
            @intCast(retain_refs.len),
            sig_h,
        );
        if (rc != 0) return error.HipError;
    }

    fn fromCtx(ctx: *anyopaque) *MetalHal {
        return @ptrCast(@alignCast(ctx));
    }

    fn bridgeCtx(self: *const MetalHal) *c.Hix2MetalContext {
        return @ptrCast(@alignCast(self.ctx.?));
    }

    fn initDevices(ctx: *anyopaque, gpu_indices: []const u32) hal.Error!hal.TopologyInfo {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = fromCtx(ctx);
        if (gpu_indices.len > 1) return error.Unsupported;
        if (gpu_indices.len == 1 and gpu_indices[0] != 0) return error.InvalidGpu;
        var topo: hal.TopologyInfo = .{
            .backend = .metal,
            .num_gpus = 1,
            .gpus = undefined,
        };
        @memset(&topo.gpus, std.mem.zeroes(hal.GpuInfo));
        topo.gpus[0] = self.info;
        return topo;
    }

    fn deinit(ctx: *anyopaque) void {
        const self = fromCtx(ctx);
        if (comptime has_metal_bridge) {
            if (self.ctx != null) {
                c.hix2_metal_destroy(self.bridgeCtx());
                self.ctx = null;
            }
        }
        for (self.kernel_names.items) |nm| self.allocator.free(nm);
        self.kernel_names.deinit(self.allocator);
        self.queues.deinit(self.allocator);
        self.capture_graphs.deinit(self.allocator);
        self.replay_scratch.deinit(self.allocator);
        self.allocator.destroy(self);
    }

    fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = fromCtx(ctx);
        if (dev != 0) return error.InvalidGpu;
        var out: c.Hix2MetalBuffer = undefined;
        if (c.hix2_metal_alloc_buffer(self.bridgeCtx(), @intCast(bytes), &out) != 0) {
            return error.OutOfMemory;
        }
        return .{
            .va = out.gpu_va,
            .size = out.size,
            .handle = out.handle,
            .host_ptr = @ptrCast(out.host_ptr),
            .kind = kind,
            .dev_idx = dev,
        };
    }

    fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
        return error.Unsupported;
    }

    fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
        if (comptime !has_metal_bridge) return;
        const self = fromCtx(ctx);
        if (buf.handle != 0) {
            c.hix2_metal_free_buffer(self.bridgeCtx(), buf.handle);
        }
    }

    fn enablePeerAccess(_: *anyopaque, src_dev: u32, dst_dev: u32, buf: hal.GpuBuf) hal.Error!u64 {
        if (src_dev == 0 and dst_dev == 0) return buf.va;
        return error.Unsupported;
    }

    fn canAccessPeer(_: *anyopaque, src_dev: u32, dst_dev: u32) bool {
        return src_dev == 0 and dst_dev == 0;
    }

    fn loadHsaco(ctx: *anyopaque, dev: u32, elf_bytes: []const u8) hal.Error!hal.ModuleHandle {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = fromCtx(ctx);
        if (dev != 0) return error.InvalidGpu;
        if (elf_bytes.len == 0) return error.InvalidElf;
        var mod_handle: u64 = 0;
        if (c.hix2_metal_load_library(self.bridgeCtx(), elf_bytes.ptr, elf_bytes.len, &mod_handle) != 0) {
            return error.InvalidElf;
        }
        return .{ .dev_idx = dev, .idx = @intCast(mod_handle) };
    }

    fn getKernel(ctx: *anyopaque, mod: hal.ModuleHandle, symbol: [:0]const u8) hal.Error!hal.KernelDesc {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = fromCtx(ctx);
        var ki: c.Hix2MetalKernelInfo = undefined;
        if (c.hix2_metal_get_kernel(self.bridgeCtx(), @intCast(mod.idx), symbol.ptr, &ki) != 0) {
            return error.KernelNotFound;
        }
        const owned_name = self.allocator.dupe(u8, symbol) catch return error.OutOfMemory;
        self.kernel_names.append(self.allocator, owned_name) catch {
            self.allocator.free(owned_name);
            return error.OutOfMemory;
        };
        const kd = hal.KernelDesc{
            .module_idx = mod.idx,
            .symbol_ptr = ki.handle,
            .kernarg_size = 0,
            .group_segment_size = 0,
            .private_segment_size = 0,
            .hidden_offset = null,
            .vgpr_count = 0,
            .kd_vgprs = 0,
            .sgpr_count = 0,
            .wavefront_size = if (ki.simd_width > 0) ki.simd_width else 32,
        };
        if (std.mem.eql(u8, symbol, "hix2_blit_copy")) self.blit_copy_k = kd;
        if (std.mem.eql(u8, symbol, "hix2_blit_batch")) self.blit_batch_k = kd;
        return kd;
    }

    fn createQueue(ctx: *anyopaque, dev: u32, priority: hal.QueuePriority) hal.Error!hal.QueueHandle {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = fromCtx(ctx);
        if (dev != 0) return error.InvalidGpu;
        self.queues.ensureUnusedCapacity(self.allocator, 1) catch return error.OutOfMemory;
        self.capture_graphs.ensureUnusedCapacity(self.allocator, 1) catch return error.OutOfMemory;
        var qh: u64 = 0;
        if (c.hix2_metal_create_queue(self.bridgeCtx(), @intFromEnum(priority), &qh) != 0) {
            return error.HipError;
        }
        const q_idx = self.queues.items.len;
        self.queues.appendAssumeCapacity(qh);
        self.capture_graphs.appendAssumeCapacity(null);
        return .{ .dev_idx = dev, .idx = q_idx };
    }

    fn destroyQueue(ctx: *anyopaque, q: hal.QueueHandle) void {
        if (comptime !has_metal_bridge) return;
        const self = fromCtx(ctx);
        if (q.idx < self.queues.items.len and self.queues.items[q.idx] != 0) {
            c.hix2_metal_destroy_queue(self.bridgeCtx(), self.queues.items[q.idx]);
            self.queues.items[q.idx] = 0;
        }
        if (q.idx < self.capture_graphs.items.len) {
            self.capture_graphs.items[q.idx] = null;
        }
    }

    fn submitKernel(
        ctx: *anyopaque,
        q: hal.QueueHandle,
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        return submitKernelEx(ctx, q, k, grid, block, lds_bytes, kernarg_bytes, signal, .{});
    }

    fn submitKernelEx(
        ctx: *anyopaque,
        q: hal.QueueHandle,
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*hal.Signal,
        opts: hal.DispatchOpts,
    ) hal.Error!void {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = fromCtx(ctx);
        if (q.idx >= self.queues.items.len or self.queues.items[q.idx] == 0) return error.InvalidGpu;

        if (q.idx < self.capture_graphs.items.len) {
            if (self.capture_graphs.items[q.idx]) |g| {
                const ka_len = kernarg_bytes.len;
                const ka_off = try g.allocKernarg(@max(ka_len, 64));
                const hp = g.kernarg_buf.host_ptr orelse return error.OutOfMemory;
                if (ka_len > 0) @memcpy(hp[ka_off..][0..ka_len], kernarg_bytes);
                g.last_ka_off = @intCast(ka_off);
                g.fallback_ops.append(g.allocator, .{ .kernel = .{
                    .k = k,
                    .grid = grid,
                    .block = block,
                    .lds_bytes = lds_bytes,
                    .ka_off = @intCast(ka_off),
                    .ka_len = @intCast(ka_len),
                    .opts = opts,
                } }) catch return error.OutOfMemory;
                return;
            }
        }

        const sig_h: u64 = if (signal) |s| s.handle_va else 0;
        const ka_ptr: ?*const anyopaque = if (kernarg_bytes.len > 0) kernarg_bytes.ptr else null;
        if (c.hix2_metal_submit_kernel(
            self.bridgeCtx(),
            self.queues.items[q.idx],
            k.symbol_ptr,
            &grid,
            &block,
            lds_bytes,
            ka_ptr,
            kernarg_bytes.len,
            sig_h,
        ) != 0) {
            return error.HipError;
        }
    }

    fn flushQueue(ctx: *anyopaque, q: hal.QueueHandle) void {
        if (comptime !has_metal_bridge) return;
        const self = fromCtx(ctx);
        if (q.idx < self.queues.items.len and self.queues.items[q.idx] != 0) {
            _ = c.hix2_metal_flush_queue(self.bridgeCtx(), self.queues.items[q.idx], 0);
        }
    }

    fn submitBarrier(ctx: *anyopaque, q: hal.QueueHandle, deps: []const hal.Signal, signal: ?*hal.Signal) hal.Error!void {
        return submitBarrierEx(ctx, q, deps, signal, .{});
    }

    fn submitBarrierEx(ctx: *anyopaque, q: hal.QueueHandle, deps: []const hal.Signal, signal: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = fromCtx(ctx);
        if (q.idx >= self.queues.items.len or self.queues.items[q.idx] == 0) return error.InvalidGpu;

        if (q.idx < self.capture_graphs.items.len) {
            if (self.capture_graphs.items[q.idx]) |g| {
                var deps_arr: [5]hal.Signal = undefined;
                const dc = @min(deps.len, 5);
                for (0..dc) |i| deps_arr[i] = deps[i];
                g.fallback_ops.append(g.allocator, .{ .barrier = .{
                    .dep_count = @intCast(dc),
                    .deps = deps_arr,
                } }) catch return error.OutOfMemory;
                return;
            }
        }
        // Single-device queues synchronize cross-queue deps when needed before continuing.
        for (deps) |dep| {
            if (!pollSignal(ctx, &dep)) {
                try waitSignal(ctx, q, @constCast(&dep), hal.DEFAULT_WAIT_TIMEOUT_NS);
            }
        }
        if (signal) |s| {
            if (c.hix2_metal_flush_queue(self.bridgeCtx(), self.queues.items[q.idx], s.handle_va) != 0) {
                return error.HipError;
            }
        }
    }

    fn waitSignal(ctx: *anyopaque, q: hal.QueueHandle, sig: *hal.Signal, timeout_ns: u64) hal.Error!void {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = fromCtx(ctx);
        const qh: u64 = if (q.idx < self.queues.items.len) self.queues.items[q.idx] else 0;
        const rc = c.hix2_metal_wait_signal(self.bridgeCtx(), qh, sig.handle_va, timeout_ns);
        if (rc == -3) return error.Timeout;
        if (rc != 0) return error.HipError;
    }

    fn pollSignal(ctx: *anyopaque, sig: *const hal.Signal) bool {
        if (comptime !has_metal_bridge) return true;
        const self = fromCtx(ctx);
        if (sig.handle_va == 0) return true;
        return c.hix2_metal_poll_signal(self.bridgeCtx(), sig.handle_va) != 0;
    }

    fn submitCopyAsync(
        ctx: *anyopaque,
        q: hal.QueueHandle,
        dst_va: u64,
        src_va: u64,
        nbytes: usize,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = fromCtx(ctx);
        if (q.idx >= self.queues.items.len or self.queues.items[q.idx] == 0) return error.InvalidGpu;

        if (q.idx < self.capture_graphs.items.len) {
            if (self.capture_graphs.items[q.idx]) |g| {
                g.fallback_ops.append(g.allocator, .{ .copy = .{
                    .dst_va = dst_va,
                    .src_va = src_va,
                    .nbytes = nbytes,
                } }) catch return error.OutOfMemory;
                return;
            }
        }
        const sig_h: u64 = if (signal) |s| s.handle_va else 0;
        if (c.hix2_metal_submit_copy(self.bridgeCtx(), self.queues.items[q.idx], dst_va, src_va, @intCast(nbytes), sig_h) != 0) {
            return error.HipError;
        }
    }

    fn submitCopyBatchAsync(
        ctx: *anyopaque,
        q: hal.QueueHandle,
        descs_va: u64,
        count_va: u64,
        max_descs: u32,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = fromCtx(ctx);
        if (q.idx >= self.queues.items.len or self.queues.items[q.idx] == 0) return error.InvalidGpu;
        if (max_descs == 0 or descs_va == 0) {
            if (signal != null) try submitBarrier(ctx, q, &.{}, signal);
            return;
        }
        if (self.blit_batch_k) |bk| {
            const args = abi.Hix2BlitBatchArgs{
                .descs_va = descs_va,
                .count_va = count_va,
                .max_descs = max_descs,
                .pad = 0,
            };
            const blocks: u32 = @min(max_descs, 256);
            try submitKernel(ctx, q, bk, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), signal);
            return;
        }
        if (q.idx < self.capture_graphs.items.len and self.capture_graphs.items[q.idx] != null) {
            return error.KernelNotFound;
        }
        const sig_h: u64 = if (signal) |s| s.handle_va else 0;
        if (c.hix2_metal_submit_copy_batch(self.bridgeCtx(), self.queues.items[q.idx], descs_va, count_va, max_descs, sig_h) != 0) {
            return error.HipError;
        }
    }

    fn copyH2D(ctx: *anyopaque, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = fromCtx(ctx);
        if (offset + src.len > buf.size) return error.OutOfMemory;
        if (self.queues.items.len > 0 and self.queues.items[0] != 0) {
            _ = c.hix2_metal_sync_all(self.bridgeCtx(), self.queues.items[0]);
        }
        if (buf.host_ptr) |hp| {
            if (src.len > 0) @memcpy(hp[offset..][0..src.len], src);
        } else return error.InvalidGpu;
    }

    fn copyD2H(ctx: *anyopaque, dst: []u8, buf: hal.GpuBuf, offset: usize) hal.Error!void {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = fromCtx(ctx);
        if (offset + dst.len > buf.size) return error.OutOfMemory;
        if (self.queues.items.len > 0 and self.queues.items[0] != 0) {
            if (c.hix2_metal_sync_all(self.bridgeCtx(), self.queues.items[0]) != 0) return error.Timeout;
        }
        if (buf.host_ptr) |hp| {
            if (dst.len > 0) @memcpy(dst, hp[offset..][0..dst.len]);
        } else return error.InvalidGpu;
    }

    fn allocSignal(ctx: *anyopaque, dev: u32) hal.Error!hal.Signal {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = fromCtx(ctx);
        if (dev != 0) return error.InvalidGpu;
        var sh: u64 = 0;
        if (c.hix2_metal_alloc_signal(self.bridgeCtx(), &sh) != 0) return error.OutOfMemory;
        return .{ .handle_va = sh, .host_ptr = null, .hip_event = null };
    }

    fn freeSignal(ctx: *anyopaque, _: u32, sig: hal.Signal) void {
        if (comptime !has_metal_bridge) return;
        const self = fromCtx(ctx);
        if (sig.handle_va != 0) c.hix2_metal_free_signal(self.bridgeCtx(), sig.handle_va);
    }

    fn simdCount(ctx: *anyopaque, _: u32) u32 {
        return fromCtx(ctx).info.simd_count;
    }

    fn gfxTarget(_: *anyopaque, _: u32) u32 {
        return hal.METAL_GFX_TARGET;
    }

    fn gpuInfo(ctx: *anyopaque, _: u32) hal.GpuInfo {
        return fromCtx(ctx).info;
    }

    fn beginGraphCapture(ctx: *anyopaque, q: hal.QueueHandle, graph: *aql_graph.AqlGraph) hal.Error!void {
        const self = fromCtx(ctx);
        if (q.idx >= self.capture_graphs.items.len) return error.InvalidGpu;
        self.capture_graphs.items[q.idx] = graph;
    }

    fn endGraphCapture(ctx: *anyopaque, q: hal.QueueHandle) hal.Error!void {
        const self = fromCtx(ctx);
        if (q.idx >= self.capture_graphs.items.len) return error.InvalidGpu;
        self.capture_graphs.items[q.idx] = null;
    }

    fn isCapturingQueue(ctx: *anyopaque, q: hal.QueueHandle) bool {
        const self = fromCtx(ctx);
        if (q.idx >= self.capture_graphs.items.len) return false;
        return self.capture_graphs.items[q.idx] != null;
    }

    fn replayGraph(ctx: *anyopaque, q: hal.QueueHandle, graph: *const aql_graph.AqlGraph, signal: ?*hal.Signal) hal.Error!void {
        if (comptime !has_metal_bridge) return error.Unsupported;
        const self = fromCtx(ctx);
        if (q.idx >= self.queues.items.len or self.queues.items[q.idx] == 0) return error.InvalidGpu;
        const ops = graph.fallback_ops.items;
        const hp: ?[*]const u8 = graph.kernarg_buf.host_ptr;
        const sig_h: u64 = if (signal) |s| s.handle_va else 0;
        if (ops.len == 0) {
            if (c.hix2_metal_flush_queue(self.bridgeCtx(), self.queues.items[q.idx], sig_h) != 0) return error.HipError;
            return;
        }
        self.replay_scratch.clearRetainingCapacity();
        self.replay_scratch.ensureTotalCapacity(self.allocator, ops.len) catch return error.OutOfMemory;
        for (ops) |op| {
            switch (op) {
                .kernel => |ko| {
                    self.replay_scratch.appendAssumeCapacity(.{
                        .kind = 0,
                        .pad0 = if (ko.opts.barrier) 1 else 0,
                        .kernel_handle = ko.k.symbol_ptr,
                        .grid = ko.grid,
                        .block = ko.block,
                        .lds_bytes = ko.lds_bytes,
                        .ka_len = ko.ka_len,
                        .ka_off = ko.ka_off,
                        .dst_va = 0,
                        .src_va = 0,
                        .copy_bytes = 0,
                    });
                },
                .copy => |co| {
                    self.replay_scratch.appendAssumeCapacity(.{
                        .kind = 1,
                        .pad0 = 0,
                        .kernel_handle = 0,
                        .grid = .{ 0, 0, 0 },
                        .block = .{ 0, 0, 0 },
                        .lds_bytes = 0,
                        .ka_len = 0,
                        .ka_off = 0,
                        .dst_va = co.dst_va,
                        .src_va = co.src_va,
                        .copy_bytes = @intCast(co.nbytes),
                    });
                },
                .barrier => {
                    self.replay_scratch.appendAssumeCapacity(.{
                        .kind = 2,
                        .pad0 = 0,
                        .kernel_handle = 0,
                        .grid = .{ 0, 0, 0 },
                        .block = .{ 0, 0, 0 },
                        .lds_bytes = 0,
                        .ka_len = 0,
                        .ka_off = 0,
                        .dst_va = 0,
                        .src_va = 0,
                        .copy_bytes = 0,
                    });
                },
            }
        }
        const ka_ptr: ?[*]const u8 = hp;
        if (c.hix2_metal_replay_ops(
            self.bridgeCtx(),
            self.queues.items[q.idx],
            ka_ptr,
            self.replay_scratch.items.ptr,
            self.replay_scratch.items.len,
            sig_h,
        ) != 0) {
            return error.HipError;
        }
    }

    fn resolveKernelName(ctx: *anyopaque, _: u32, symbol_ptr: u64) []const u8 {
        const self = fromCtx(ctx);
        if (symbol_ptr == 0 or symbol_ptr > self.kernel_names.items.len) return "metal_kernel";
        return self.kernel_names.items[symbol_ptr - 1];
    }

    pub const vtable = hal.DeviceHAL.VTable{
        .initDevices = initDevices,
        .deinit = deinit,
        .allocMem = allocMem,
        .importDmabuf = importDmabuf,
        .freeMem = freeMem,
        .enablePeerAccess = enablePeerAccess,
        .canAccessPeer = canAccessPeer,
        .loadHsaco = loadHsaco,
        .getKernel = getKernel,
        .createQueue = createQueue,
        .destroyQueue = destroyQueue,
        .submitKernel = submitKernel,
        .submitKernelEx = submitKernelEx,
        .flushQueue = flushQueue,
        .submitBarrier = submitBarrier,
        .submitBarrierEx = submitBarrierEx,
        .waitSignal = waitSignal,
        .pollSignal = pollSignal,
        .submitCopyAsync = submitCopyAsync,
        .submitCopyBatchAsync = submitCopyBatchAsync,
        .copyH2D = copyH2D,
        .copyD2H = copyD2H,
        .allocSignal = allocSignal,
        .freeSignal = freeSignal,
        .simdCount = simdCount,
        .gfxTarget = gfxTarget,
        .gpuInfo = gpuInfo,
        .beginGraphCapture = beginGraphCapture,
        .endGraphCapture = endGraphCapture,
        .isCapturingQueue = isCapturingQueue,
        .replayGraph = replayGraph,
        .resolveKernelName = resolveKernelName,
    };
};

test "metal_hal compiles and instantiates on macOS" {
    if (comptime !has_metal_bridge) return error.SkipZigTest;
    const m = try MetalHal.create(std.testing.allocator);
    const dev = m.halHandle();
    defer dev.deinit();
    const topo = try dev.initDevices(&.{0});
    try std.testing.expectEqual(hal.BackendKind.metal, topo.backend);
    try std.testing.expectEqual(@as(u32, 1), topo.num_gpus);
    try std.testing.expect(topo.gpus[0].vram_bytes > 0);
    const q = try dev.createQueue(0, .high);
    defer dev.destroyQueue(q);
    var sig = try dev.allocSignal(0);
    defer dev.freeSignal(0, sig);
    const buf = try dev.allocMem(0, 4096, .device_cached);
    defer dev.freeMem(buf);
    try std.testing.expect(buf.va != 0);
    try std.testing.expect(buf.host_ptr != null);
    try dev.submitBarrier(q, &.{}, &sig);
    try dev.waitSignal(q, &sig, hal.DEFAULT_WAIT_TIMEOUT_NS);
    try std.testing.expect(dev.pollSignal(&sig));
    try std.testing.expectError(error.InvalidGpu, dev.initDevices(&.{1}));
}

test "metal_hal submitCopyBatchAsync copies descriptors with and without count_va" {
    if (comptime !has_metal_bridge) return error.SkipZigTest;
    const m = try MetalHal.create(std.testing.allocator);
    const dev = m.halHandle();
    defer dev.deinit();
    _ = try dev.initDevices(&.{0});
    const q = try dev.createQueue(0, .high);
    defer dev.destroyQueue(q);
    var sig = try dev.allocSignal(0);
    defer dev.freeSignal(0, sig);

    const src = try dev.allocMem(0, 4096, .device_cached);
    defer dev.freeMem(src);
    const dst = try dev.allocMem(0, 4096, .device_cached);
    defer dev.freeMem(dst);
    const descs_buf = try dev.allocMem(0, @sizeOf(abi.Hix2BlitDesc) * 3, .device_cached);
    defer dev.freeMem(descs_buf);
    const count_buf = try dev.allocMem(0, @sizeOf(u32), .device_cached);
    defer dev.freeMem(count_buf);

    var src_bytes: [256]u8 = undefined;
    for (&src_bytes, 0..) |*b, i| b.* = @intCast((i * 7 + 13) & 0xff);
    try dev.copyH2D(src, 0, &src_bytes);
    const zeros: [256]u8 = @splat(0);
    try dev.copyH2D(dst, 0, &zeros);

    const descs = [_]abi.Hix2BlitDesc{
        .{ .dst_va = dst.va + 16, .src_va = src.va + 32, .nbytes = 48, .flags = 0 },
        .{ .dst_va = dst.va + 128, .src_va = src.va + 64, .nbytes = 0, .flags = 0 },
        .{ .dst_va = dst.va + 160, .src_va = src.va + 192, .nbytes = 32, .flags = 0 },
    };
    try dev.copyH2D(descs_buf, 0, std.mem.sliceAsBytes(&descs));
    const cnt_limit: u32 = 1;
    try dev.copyH2D(count_buf, 0, std.mem.asBytes(&cnt_limit));

    // Dynamic count_va = 1 should copy only descriptor 0 and leave descriptor 2 zeroed.
    try dev.submitCopyBatchAsync(q, descs_buf.va, count_buf.va, 3, &sig);
    try dev.waitSignal(q, &sig, hal.DEFAULT_WAIT_TIMEOUT_NS);
    var out: [256]u8 = undefined;
    try dev.copyD2H(&out, dst, 0);
    try std.testing.expectEqualSlices(u8, src_bytes[32..80], out[16..64]);
    try std.testing.expectEqualSlices(u8, zeros[160..192], out[160..192]);

    // Fixed max_descs (count_va = 0) should copy all 3 descriptors including descriptor 2.
    try dev.submitCopyBatchAsync(q, descs_buf.va, 0, 3, &sig);
    try dev.waitSignal(q, &sig, hal.DEFAULT_WAIT_TIMEOUT_NS);
    try dev.copyD2H(&out, dst, 0);
    try std.testing.expectEqualSlices(u8, src_bytes[32..80], out[16..64]);
    try std.testing.expectEqualSlices(u8, src_bytes[192..224], out[160..192]);
}
