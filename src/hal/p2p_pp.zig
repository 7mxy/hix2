const std = @import("std");
const abi = @import("abi");
const hal = @import("hal.zig");
const pp_plan = @import("../sched/pp_plan.zig");

comptime {
    if (@sizeOf(abi.Hix2PpHandoffArgs) != 80) @compileError("Hix2PpHandoffArgs size mismatch");
}

pub const DEFAULT_MICRO_CHUNK: u32 = 512;
pub const FLAG_PAGE_BYTES: usize = 4096;

pub const TransportKind = enum(u8) {
    p2p_bar = 0,
    host_pinned = 1,
};

pub const PpHandoffKernels = struct {
    push_act: hal.KernelDesc,
    wait_recv: hal.KernelDesc,
    token_writeback: hal.KernelDesc,

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
    ) !PpHandoffKernels {
        const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "p2p_pp_handoff.hsaco");
        return .{
            .push_act = try device.getKernel(mod, "hix2_pp_push_act"),
            .wait_recv = try device.getKernel(mod, "hix2_pp_wait_recv"),
            .token_writeback = try device.getKernel(mod, "hix2_pp_token_writeback"),
        };
    }
};

/// Zero-eager, AqlGraph-compatible point-to-point stage handoff channel between
/// producer `src_dev` (stage `stage_idx`) and consumer `dst_dev` (stage `next_stage_idx`).
///
/// Uses direct P2P BAR writes + release/acquire doorbell flags when supported by
/// the topology, and automatically falls back to coherent host-pinned staging
/// (usable by both `submitPushAct` and SDMA `submitSdmaFallbackCopy`) when P2P
/// access is unavailable.
pub const StageChannel = struct {
    device: hal.DeviceHAL,
    src_dev: u32,
    dst_dev: u32,
    stage_idx: u32,
    next_stage_idx: u32,
    slot_bytes: usize,
    n_slots: u32 = abi.HIX2_PP_MAX_SLOTS,
    transport: TransportKind,
    peer_mapped: bool,
    stage_buf: hal.GpuBuf,
    dst_stage_va: u64,
    flag_buf: hal.GpuBuf,
    dst_flag_va: u64,
    arrive_buf: hal.GpuBuf,
    wait_wake_buf: hal.GpuBuf,
    push_kernel: hal.KernelDesc,
    wait_kernel: hal.KernelDesc,
    tok_wb_kernel: hal.KernelDesc,
    p2p_state_va: u64 = 0,
    wait_ticks: u64 = 0,

    pub fn pickBlocks(n_bytes: u32) u32 {
        if (n_bytes <= 16 * 1024) return 1;
        if (n_bytes <= 64 * 1024) return 4;
        if (n_bytes <= 256 * 1024) return 8;
        if (n_bytes <= 1024 * 1024) return 16;
        return 32;
    }

    pub fn init(
        device: hal.DeviceHAL,
        src_dev: u32,
        dst_dev: u32,
        stage_idx: u32,
        next_stage_idx: u32,
        slot_bytes_in: usize,
        p2p_stage_kind: hal.MemKind,
        kernels: PpHandoffKernels,
        force_host_fallback: bool,
    ) !StageChannel {
        const slot_bytes = std.mem.alignForward(usize, @max(slot_bytes_in, 4096), 256);
        const total_stage_bytes = slot_bytes * @as(usize, abi.HIX2_PP_MAX_SLOTS);

        var transport: TransportKind = .host_pinned;
        var peer_mapped = false;
        var stage_buf: hal.GpuBuf = undefined;
        var flag_buf: hal.GpuBuf = undefined;
        var dst_stage_va: u64 = 0;
        var dst_flag_va: u64 = 0;
        var alloced_stage_and_flag = false;

        const try_p2p = !force_host_fallback and (src_dev == dst_dev or device.canAccessPeer(src_dev, dst_dev));
        if (try_p2p) {
            if (device.allocMem(dst_dev, total_stage_bytes, p2p_stage_kind)) |sb| {
                if (device.allocMem(dst_dev, FLAG_PAGE_BYTES, p2p_stage_kind)) |fb| {
                    if (src_dev == dst_dev) {
                        stage_buf = sb;
                        flag_buf = fb;
                        dst_stage_va = sb.va;
                        dst_flag_va = fb.va;
                        transport = .p2p_bar;
                        peer_mapped = true;
                        alloced_stage_and_flag = true;
                    } else if (device.enablePeerAccess(dst_dev, src_dev, sb)) |s_va| {
                        if (device.enablePeerAccess(dst_dev, src_dev, fb)) |f_va| {
                            stage_buf = sb;
                            flag_buf = fb;
                            dst_stage_va = s_va;
                            dst_flag_va = f_va;
                            transport = .p2p_bar;
                            peer_mapped = true;
                            alloced_stage_and_flag = true;
                        } else |_| {
                            device.freeMem(fb);
                            device.freeMem(sb);
                        }
                    } else |_| {
                        device.freeMem(fb);
                        device.freeMem(sb);
                    }
                } else |_| {
                    device.freeMem(sb);
                }
            } else |_| {}
        }

        if (!alloced_stage_and_flag) {
            stage_buf = try device.allocMem(dst_dev, total_stage_bytes, .host_pinned);
            errdefer device.freeMem(stage_buf);
            flag_buf = try device.allocMem(dst_dev, FLAG_PAGE_BYTES, .host_pinned);
            errdefer device.freeMem(flag_buf);
            transport = .host_pinned;
            if (src_dev == dst_dev) {
                dst_stage_va = stage_buf.va;
                dst_flag_va = flag_buf.va;
                peer_mapped = true;
            } else if (device.enablePeerAccess(dst_dev, src_dev, stage_buf)) |s_va| {
                if (device.enablePeerAccess(dst_dev, src_dev, flag_buf)) |f_va| {
                    dst_stage_va = s_va;
                    dst_flag_va = f_va;
                    peer_mapped = true;
                } else |_| {
                    // Truly isolated address space: keep VAs zero so producer GPU never writes a foreign VA.
                    dst_stage_va = 0;
                    dst_flag_va = 0;
                    peer_mapped = false;
                }
            } else |_| {
                dst_stage_va = 0;
                dst_flag_va = 0;
                peer_mapped = false;
            }
        }
        errdefer {
            device.freeMem(flag_buf);
            device.freeMem(stage_buf);
        }

        const arrive_buf = try device.allocMem(src_dev, FLAG_PAGE_BYTES, .device_cached);
        errdefer device.freeMem(arrive_buf);
        // Host-pinned so the host can observe timeout/abort word `32 + slot` directly
        // even when `p2p_state_va == 0`.
        const wait_wake_buf = try device.allocMem(dst_dev, FLAG_PAGE_BYTES, .host_pinned);
        errdefer device.freeMem(wait_wake_buf);

        const zeros: [FLAG_PAGE_BYTES]u8 = @splat(0);
        try device.copyH2D(flag_buf, 0, &zeros);
        try device.copyH2D(arrive_buf, 0, &zeros);
        try device.copyH2D(wait_wake_buf, 0, &zeros);

        return .{
            .device = device,
            .src_dev = src_dev,
            .dst_dev = dst_dev,
            .stage_idx = stage_idx,
            .next_stage_idx = next_stage_idx,
            .slot_bytes = slot_bytes,
            .transport = transport,
            .peer_mapped = peer_mapped,
            .stage_buf = stage_buf,
            .dst_stage_va = dst_stage_va,
            .flag_buf = flag_buf,
            .dst_flag_va = dst_flag_va,
            .arrive_buf = arrive_buf,
            .wait_wake_buf = wait_wake_buf,
            .push_kernel = kernels.push_act,
            .wait_kernel = kernels.wait_recv,
            .tok_wb_kernel = kernels.token_writeback,
        };
    }

    pub fn deinit(self: *StageChannel) void {
        self.device.freeMem(self.wait_wake_buf);
        self.device.freeMem(self.arrive_buf);
        self.device.freeMem(self.flag_buf);
        self.device.freeMem(self.stage_buf);
        self.* = undefined;
    }

    pub fn slotIndex(self: *const StageChannel, seq: u32) u32 {
        return seq % self.n_slots;
    }

    pub fn slotOffset(self: *const StageChannel, seq: u32) usize {
        return @as(usize, self.slotIndex(seq)) * self.slot_bytes;
    }

    pub fn stageSlotVaLocal(self: *const StageChannel, seq: u32) u64 {
        return self.stage_buf.va + self.slotOffset(seq);
    }

    pub fn stageSlotVaRemote(self: *const StageChannel, seq: u32) u64 {
        if (!self.peer_mapped or self.dst_stage_va == 0) return 0;
        return self.dst_stage_va + self.slotOffset(seq);
    }

    fn flagOffset(self: *const StageChannel, seq: u32) u64 {
        return @as(u64, self.slotIndex(seq)) * 64;
    }

    pub fn flagVaLocal(self: *const StageChannel, seq: u32) u64 {
        return self.flag_buf.va + self.flagOffset(seq);
    }

    pub fn flagVaRemote(self: *const StageChannel, seq: u32) u64 {
        if (!self.peer_mapped or self.dst_flag_va == 0) return 0;
        return self.dst_flag_va + self.flagOffset(seq);
    }

    pub fn buildPushArgs(self: *const StageChannel, seq: u32, src_va: u64, n_bytes: u32) !abi.Hix2PpHandoffArgs {
        if (!self.peer_mapped or self.dst_stage_va == 0 or self.dst_flag_va == 0) return error.Unsupported;
        if (n_bytes > self.slot_bytes) return error.BufferTooSmall;
        const slot = self.slotIndex(seq);
        const dst_va = self.stageSlotVaRemote(seq);
        if ((n_bytes & 3) != 0 or ((src_va | dst_va) & 3) != 0) return error.InvalidArgs;
        const n_blocks = pickBlocks(n_bytes);
        var flags: u32 = if (self.transport == .host_pinned) abi.HIX2_PP_FLAG_HOST_FALLBACK else abi.HIX2_PP_FLAG_NONE;
        if (self.transport == .p2p_bar and ((src_va | dst_va) & 15) == 0 and n_bytes >= 4096) {
            flags |= abi.HIX2_PP_FLAG_STREAM_NT;
        }
        return .{
            .src_va = src_va,
            .dst_stage_va = dst_va,
            .dst_flag_va = self.dst_flag_va + self.flagOffset(seq),
            .local_flag_va = 0,
            .local_arrive_va = self.arrive_buf.va,
            .p2p_state_va = self.p2p_state_va,
            .wait_ticks = self.wait_ticks,
            .n_bytes = n_bytes,
            .seq = seq,
            .slot = slot,
            .n_blocks = n_blocks,
            .flags = flags,
            .pad = 0,
        };
    }

    pub fn buildWaitArgs(self: *const StageChannel, seq: u32, dst_va: u64, n_bytes: u32) !abi.Hix2PpHandoffArgs {
        if (dst_va != 0 and n_bytes > self.slot_bytes) return error.BufferTooSmall;
        const src_va = self.stageSlotVaLocal(seq);
        if (dst_va != 0 and ((n_bytes & 3) != 0 or ((src_va | dst_va) & 3) != 0)) return error.InvalidArgs;
        const slot = self.slotIndex(seq);
        const n_blocks: u32 = if (dst_va == 0) 1 else pickBlocks(n_bytes);
        const flags: u32 = if (self.transport == .host_pinned) abi.HIX2_PP_FLAG_HOST_FALLBACK else abi.HIX2_PP_FLAG_NONE;
        return .{
            .src_va = self.stageSlotVaLocal(seq),
            .dst_stage_va = dst_va,
            .dst_flag_va = 0,
            .local_flag_va = self.flag_buf.va + self.flagOffset(seq),
            .local_arrive_va = self.wait_wake_buf.va,
            .p2p_state_va = self.p2p_state_va,
            .wait_ticks = self.wait_ticks,
            .n_bytes = n_bytes,
            .seq = seq,
            .slot = slot,
            .n_blocks = n_blocks,
            .flags = flags,
            .pad = 0,
        };
    }

    pub fn buildTokenWritebackArgs(self: *const StageChannel, seq: u32, src_tok_va: u64, n_tokens: u32) !abi.Hix2PpHandoffArgs {
        if (!self.peer_mapped or self.dst_stage_va == 0 or self.dst_flag_va == 0) return error.Unsupported;
        const n_bytes = std.math.mul(u32, n_tokens, @sizeOf(u32)) catch return error.BufferTooSmall;
        if (n_bytes > self.slot_bytes) return error.BufferTooSmall;
        const slot = self.slotIndex(seq);
        var flags: u32 = abi.HIX2_PP_FLAG_TOKEN_RETURN;
        if (self.transport == .host_pinned) flags |= abi.HIX2_PP_FLAG_HOST_FALLBACK;
        return .{
            .src_va = src_tok_va,
            .dst_stage_va = self.stageSlotVaRemote(seq),
            .dst_flag_va = self.dst_flag_va + self.flagOffset(seq),
            .local_flag_va = 0,
            .local_arrive_va = 0,
            .p2p_state_va = self.p2p_state_va,
            .wait_ticks = self.wait_ticks,
            .n_bytes = n_bytes,
            .seq = seq,
            .slot = slot,
            .n_blocks = 1,
            .flags = flags,
            .pad = 0,
        };
    }

    /// Zero-eager AqlGraph-recordable push of `[M, H]` activations to next stage,
    /// dispatching through `device` so stage-local `StageDeviceView` queue handles
    /// are remapped to their global device queue before reaching the parent HAL.
    pub fn submitPushActOn(
        self: *const StageChannel,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        seq: u32,
        src_va: u64,
        n_bytes: u32,
        opts: hal.DispatchOpts,
    ) !void {
        const args = try self.buildPushArgs(seq, src_va, n_bytes);
        try device.submitKernelEx(q, self.push_kernel, .{ args.n_blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }

    /// Zero-eager AqlGraph-recordable push of `[M, H]` activations to next stage.
    pub fn submitPushAct(
        self: *const StageChannel,
        q: hal.QueueHandle,
        seq: u32,
        src_va: u64,
        n_bytes: u32,
        opts: hal.DispatchOpts,
    ) !void {
        return self.submitPushActOn(self.device, q, seq, src_va, n_bytes, opts);
    }

    /// Zero-eager AqlGraph-recordable acquire wait (and optional unpack copy when `dst_va != 0`),
    /// dispatching through `device` so stage-local `StageDeviceView` queue handles
    /// are remapped to their global device queue before reaching the parent HAL.
    pub fn submitWaitRecvOn(
        self: *const StageChannel,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        seq: u32,
        dst_va: u64,
        n_bytes: u32,
        opts: hal.DispatchOpts,
    ) !void {
        const args = try self.buildWaitArgs(seq, dst_va, n_bytes);
        try device.submitKernelEx(q, self.wait_kernel, .{ args.n_blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }

    /// Zero-eager AqlGraph-recordable acquire wait (and optional unpack copy when `dst_va != 0`).
    pub fn submitWaitRecv(
        self: *const StageChannel,
        q: hal.QueueHandle,
        seq: u32,
        dst_va: u64,
        n_bytes: u32,
        opts: hal.DispatchOpts,
    ) !void {
        return self.submitWaitRecvOn(self.device, q, seq, dst_va, n_bytes, opts);
    }

    /// Zero-eager single-wave token-ID writeback from final stage (`PP-1`) back to Stage 0,
    /// dispatching through `device` so stage-local queue handles are remapped.
    pub fn submitTokenWritebackOn(
        self: *const StageChannel,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        seq: u32,
        src_tok_va: u64,
        n_tokens: u32,
        opts: hal.DispatchOpts,
    ) !void {
        const args = try self.buildTokenWritebackArgs(seq, src_tok_va, n_tokens);
        try device.submitKernelEx(q, self.tok_wb_kernel, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }

    /// Zero-eager single-wave token-ID writeback from final stage (`PP-1`) back to Stage 0.
    pub fn submitTokenWriteback(
        self: *const StageChannel,
        q: hal.QueueHandle,
        seq: u32,
        src_tok_va: u64,
        n_tokens: u32,
        opts: hal.DispatchOpts,
    ) !void {
        return self.submitTokenWritebackOn(self.device, q, seq, src_tok_va, n_tokens, opts);
    }

    /// Host-pinned / SDMA async copy helper for environments preferring DMA engine transfer
    /// over shader P2P stores, dispatching through `device`.
    pub fn submitSdmaFallbackCopyOn(
        self: *const StageChannel,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        seq: u32,
        src_va: u64,
        n_bytes: usize,
        sig: ?*hal.Signal,
    ) !void {
        if (!self.peer_mapped or self.dst_stage_va == 0) return error.Unsupported;
        if (n_bytes > self.slot_bytes) return error.BufferTooSmall;
        try device.submitCopyAsync(q, self.stageSlotVaRemote(seq), src_va, n_bytes, sig);
    }

    /// Host-pinned / SDMA async copy helper for environments preferring DMA engine transfer
    /// over shader P2P stores.
    pub fn submitSdmaFallbackCopy(
        self: *const StageChannel,
        q: hal.QueueHandle,
        seq: u32,
        src_va: u64,
        n_bytes: usize,
        sig: ?*hal.Signal,
    ) !void {
        return self.submitSdmaFallbackCopyOn(self.device, q, seq, src_va, n_bytes, sig);
    }

    /// Checks whether `hix2_pp_wait_recv` recorded a timeout/abort for `seq`
    /// in coherent `wait_wake_buf[32 + slot]`.
    pub fn checkWaitTimeout(self: *const StageChannel, seq: u32) hal.Error!void {
        const wake_hp = self.wait_wake_buf.host_ptr orelse return;
        const idx: usize = 32 + @as(usize, self.slotIndex(seq));
        const word_ptr: *const u32 = @ptrCast(@alignCast(wake_hp + idx * @sizeOf(u32)));
        const got = @atomicLoad(u32, word_ptr, .acquire);
        if (got != 0 and @as(i32, @bitCast(got -% seq)) >= 0) {
            return error.Timeout;
        }
    }

    /// Host-bounce copy path used when the producer GPU cannot map destination memory
    /// at all (`!peer_mapped`). Reads `src_buf` through `device` so stage-local
    /// `StageDeviceView` buffer handles are remapped to their global device index.
    pub fn copyViaHostStagingOn(
        self: *const StageChannel,
        device: hal.DeviceHAL,
        seq: u32,
        src_buf: hal.GpuBuf,
        src_offset: usize,
        n_bytes: usize,
    ) !void {
        if (n_bytes > self.slot_bytes) return error.BufferTooSmall;
        const stage_hp = self.stage_buf.host_ptr orelse return error.Unsupported;
        const flag_hp = self.flag_buf.host_ptr orelse return error.Unsupported;
        const off = self.slotOffset(seq);
        try device.copyD2H(stage_hp[off .. off + n_bytes], src_buf, src_offset);
        const foff: usize = @intCast(self.flagOffset(seq));
        const flag_ptr: *u32 = @ptrCast(@alignCast(flag_hp + foff));
        @atomicStore(u32, flag_ptr, seq, .release);
    }

    /// Host-bounce copy path used when the producer GPU cannot map destination memory
    /// at all (`!peer_mapped`). Copies from `src_buf` into coherent host-pinned staging
    /// on the destination side via D2H and releases the doorbell word from the CPU.
    pub fn copyViaHostStaging(
        self: *const StageChannel,
        seq: u32,
        src_buf: hal.GpuBuf,
        src_offset: usize,
        n_bytes: usize,
    ) !void {
        return self.copyViaHostStagingOn(self.device, seq, src_buf, src_offset, n_bytes);
    }
};

// ---------------------------------------------------------------------------
// Micro-Batch Prefill Scheduler (K >= PP overlapped pipeline fill/steady/drain)
// ---------------------------------------------------------------------------

pub const MicroBatchChunk = struct {
    chunk_idx: u32,
    tok_start: u32,
    tok_end: u32,
    slot: u32,

    pub fn len(self: MicroBatchChunk) u32 {
        return self.tok_end - self.tok_start;
    }
};

pub const MicroBatchStep = struct {
    tick: u32,
    stage_idx: u32,
    chunk_idx: u32,
    slot: u32,
};

pub const MicroBatchScheduler = struct {
    total_tokens: u32,
    pp_world: u32,
    chunk_tokens: u32,
    num_chunks: u32,
    n_slots: u32 = abi.HIX2_PP_MAX_SLOTS,

    /// Initializes a micro-batch prefill schedule across `pp_world` stages.
    ///
    /// When `requested_micro_chunk == 0`, selects `DEFAULT_MICRO_CHUNK` (512)
    /// and scales down as needed so `num_chunks >= pp_world` whenever
    /// `total_tokens >= pp_world`.
    pub fn init(total_tokens: u32, pp_world: u32, requested_micro_chunk: u32) !MicroBatchScheduler {
        if (pp_world == 0 or pp_world > pp_plan.MAX_PP_WORLD) return error.InvalidPpWorld;
        if (total_tokens == 0) return error.InvalidPromptLength;

        const chunk_tok: u32 = if (requested_micro_chunk > 0)
            requested_micro_chunk
        else blk: {
            if (total_tokens >= pp_world * DEFAULT_MICRO_CHUNK) break :blk DEFAULT_MICRO_CHUNK;
            if (total_tokens >= pp_world) {
                const target = total_tokens / pp_world;
                break :blk @max(@as(u32, 1), @min(DEFAULT_MICRO_CHUNK, target));
            }
            break :blk total_tokens;
        };

        const n_chunks = (total_tokens + chunk_tok - 1) / chunk_tok;
        return .{
            .total_tokens = total_tokens,
            .pp_world = pp_world,
            .chunk_tokens = chunk_tok,
            .num_chunks = n_chunks,
        };
    }

    pub fn numTicks(self: MicroBatchScheduler) u32 {
        return self.num_chunks + self.pp_world - 1;
    }

    pub fn peakActiveStages(self: MicroBatchScheduler) u32 {
        return @min(self.pp_world, self.num_chunks);
    }

    pub fn bubbleFraction(self: MicroBatchScheduler) f64 {
        const ticks = self.numTicks();
        if (ticks == 0 or self.pp_world <= 1) return 0.0;
        const ideal_slots = @as(f64, @floatFromInt(ticks)) * @as(f64, @floatFromInt(self.pp_world));
        const busy_slots = @as(f64, @floatFromInt(self.num_chunks)) * @as(f64, @floatFromInt(self.pp_world));
        return (ideal_slots - busy_slots) / ideal_slots;
    }

    pub fn chunk(self: MicroBatchScheduler, chunk_idx: u32) MicroBatchChunk {
        const start = chunk_idx * self.chunk_tokens;
        const end = @min(self.total_tokens, start + self.chunk_tokens);
        return .{
            .chunk_idx = chunk_idx,
            .tok_start = start,
            .tok_end = end,
            .slot = chunk_idx % self.n_slots,
        };
    }

    /// Writes all `(stage_idx, chunk_idx, slot)` pairs executing concurrently on
    /// pipeline `tick` into `out`, returning the number of steps written.
    pub fn collectTickSteps(self: MicroBatchScheduler, tick: u32, out: []MicroBatchStep) usize {
        var n: usize = 0;
        for (0..self.pp_world) |s| {
            const su: u32 = @intCast(s);
            if (tick < su) continue;
            const c = tick - su;
            if (c >= self.num_chunks) continue;
            if (n >= out.len) break;
            out[n] = .{
                .tick = tick,
                .stage_idx = su,
                .chunk_idx = c,
                .slot = c % self.n_slots,
            };
            n += 1;
        }
        return n;
    }

    pub fn emitScheduleAlloc(self: MicroBatchScheduler, allocator: std.mem.Allocator) ![]MicroBatchStep {
        const total_steps: usize = @as(usize, self.num_chunks) * @as(usize, self.pp_world);
        const steps = try allocator.alloc(MicroBatchStep, total_steps);
        var pos: usize = 0;
        for (0..self.numTicks()) |t| {
            pos += self.collectTickSteps(@intCast(t), steps[pos..]);
        }
        std.debug.assert(pos == total_steps);
        return steps;
    }
};

// ---------------------------------------------------------------------------
// Host unit tests
// ---------------------------------------------------------------------------

test "MicroBatchScheduler enforces stage overlap ordering and exact token conservation" {
    const t = std.testing;
    const alloc = t.allocator;

    const cases = [_]struct { total: u32, pp: u32, req_chunk: u32 }{
        .{ .total = 2048, .pp = 1, .req_chunk = 512 },
        .{ .total = 2048, .pp = 2, .req_chunk = 512 },
        .{ .total = 1536, .pp = 3, .req_chunk = 512 },
        .{ .total = 2048, .pp = 3, .req_chunk = 512 },
        .{ .total = 65536, .pp = 3, .req_chunk = 512 },
        .{ .total = 1000, .pp = 3, .req_chunk = 512 },
        .{ .total = 1000, .pp = 3, .req_chunk = 0 }, // auto ensures K >= PP
        .{ .total = 4096, .pp = 4, .req_chunk = 0 },
        .{ .total = 10, .pp = 6, .req_chunk = 0 }, // floor ensures num_chunks >= pp_world
        .{ .total = 2, .pp = 3, .req_chunk = 0 }, // prompt shorter than PP
    };

    for (cases) |tc| {
        const sched = try MicroBatchScheduler.init(tc.total, tc.pp, tc.req_chunk);
        if (tc.req_chunk == 0 and tc.total >= tc.pp) {
            try t.expect(sched.num_chunks >= tc.pp);
        }

        // Exact token conservation and contiguous non-overlapping coverage.
        var cursor: u32 = 0;
        var sum_toks: u32 = 0;
        for (0..sched.num_chunks) |ci| {
            const ch = sched.chunk(@intCast(ci));
            try t.expectEqual(cursor, ch.tok_start);
            try t.expect(ch.len() > 0);
            cursor = ch.tok_end;
            sum_toks += ch.len();
        }
        try t.expectEqual(tc.total, sum_toks);
        try t.expectEqual(tc.total, cursor);

        // Emit schedule matrix and validate strict causal + FIFO ordering.
        const steps = try sched.emitScheduleAlloc(alloc);
        defer alloc.free(steps);
        try t.expectEqual(@as(usize, sched.num_chunks) * @as(usize, tc.pp), steps.len);

        const ticks_mat = try alloc.alloc(u32, @as(usize, tc.pp) * @as(usize, sched.num_chunks));
        defer alloc.free(ticks_mat);
        const seen = try alloc.alloc(bool, ticks_mat.len);
        defer alloc.free(seen);
        @memset(seen, false);

        var max_concurrent: u32 = 0;
        var prev_tick: u32 = 0;
        var cur_tick_cnt: u32 = 0;
        for (steps, 0..) |st, idx| {
            try t.expect(st.stage_idx < tc.pp);
            try t.expect(st.chunk_idx < sched.num_chunks);
            try t.expect(st.slot < abi.HIX2_PP_MAX_SLOTS);
            const flat = @as(usize, st.stage_idx) * @as(usize, sched.num_chunks) + @as(usize, st.chunk_idx);
            try t.expect(!seen[flat]);
            seen[flat] = true;
            ticks_mat[flat] = st.tick;
            if (idx == 0 or st.tick != prev_tick) {
                if (cur_tick_cnt > max_concurrent) max_concurrent = cur_tick_cnt;
                prev_tick = st.tick;
                cur_tick_cnt = 1;
            } else {
                cur_tick_cnt += 1;
            }
        }
        if (cur_tick_cnt > max_concurrent) max_concurrent = cur_tick_cnt;
        try t.expectEqual(sched.peakActiveStages(), max_concurrent);

        // Causal handoff ordering: stage s finishes chunk c strictly before stage s+1 runs chunk c.
        for (0..sched.num_chunks) |ci| {
            for (0..tc.pp - 1) |si| {
                const t_cur = ticks_mat[si * sched.num_chunks + ci];
                const t_nxt = ticks_mat[(si + 1) * sched.num_chunks + ci];
                try t.expectEqual(t_cur + 1, t_nxt);
            }
        }
        // FIFO ordering within each stage.
        for (0..tc.pp) |si| {
            for (0..sched.num_chunks - 1) |ci| {
                const t_cur = ticks_mat[si * sched.num_chunks + ci];
                const t_nxt = ticks_mat[si * sched.num_chunks + ci + 1];
                try t.expectEqual(t_cur + 1, t_nxt);
            }
        }
    }

    // Bubble fraction shrinks as K grows relative to PP=3.
    const s_small = try MicroBatchScheduler.init(1536, 3, 512); // K=3, bubble = 2/5 = 0.4
    const s_large = try MicroBatchScheduler.init(65536, 3, 512); // K=128, bubble = 2/130
    try t.expectApproxEqAbs(@as(f64, 0.4), s_small.bubbleFraction(), 1e-9);
    try t.expect(s_large.bubbleFraction() < 0.02);
    try t.expectError(error.InvalidPpWorld, MicroBatchScheduler.init(128, 0, 64));
    try t.expectError(error.InvalidPromptLength, MicroBatchScheduler.init(0, 3, 64));
}

const MockPpHalCtx = struct {
    allow_p2p: bool = true,
    fail_enable_peer_bar: bool = false,
    fail_enable_peer_host: bool = false,
    next_va: u64 = 0x1000_0000,
    alloc_count: usize = 0,
    free_count: usize = 0,
    kernel_submits: usize = 0,
    copy_submits: usize = 0,
    d2h_copies: usize = 0,
    last_kernel_sym: u64 = 0,
    last_flags: u32 = 0,
    last_dst_stage_va: u64 = 0,
    last_grid_x: u32 = 0,
    last_block_x: u32 = 0,
    host_stage_mem: [128 * 1024]u8 align(16) = @splat(0),
    host_flag_mem: [FLAG_PAGE_BYTES]u8 align(16) = @splat(0),

    fn asHal(self: *MockPpHalCtx) hal.DeviceHAL {
        return .{ .ctx = self, .vtable = &vtable };
    }

    const vtable = hal.DeviceHAL.VTable{
        .initDevices = initDevices,
        .deinit = noopCtx,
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
        .flushQueue = noopQ,
        .submitBarrier = submitBarrier,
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
        .beginGraphCapture = beginGraphCapture,
        .endGraphCapture = endGraphCapture,
        .replayGraph = replayGraph,
    };

    fn selfOf(ctx: *anyopaque) *MockPpHalCtx {
        return @ptrCast(@alignCast(ctx));
    }
    fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
        return .{ .backend = .kfd_aql, .num_gpus = 2, .gpus = undefined };
    }
    fn noopCtx(_: *anyopaque) void {}
    fn noopQ(_: *anyopaque, _: hal.QueueHandle) void {}
    fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        const self = selfOf(ctx);
        const va = self.next_va;
        self.next_va += std.mem.alignForward(usize, bytes, 4096);
        self.alloc_count += 1;
        const hp: ?[*]u8 = if (kind == .host_pinned)
            (if (bytes == FLAG_PAGE_BYTES) &self.host_flag_mem else if (bytes <= self.host_stage_mem.len) &self.host_stage_mem else null)
        else
            null;
        return .{ .va = va, .size = bytes, .handle = va, .host_ptr = hp, .kind = kind, .dev_idx = dev };
    }
    fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
        return error.Unsupported;
    }
    fn freeMem(ctx: *anyopaque, _: hal.GpuBuf) void {
        selfOf(ctx).free_count += 1;
    }
    fn enablePeerAccess(ctx: *anyopaque, _: u32, _: u32, buf: hal.GpuBuf) hal.Error!u64 {
        const self = selfOf(ctx);
        if (buf.kind == .host_pinned) {
            if (self.fail_enable_peer_host) return error.Unsupported;
        } else {
            if (self.fail_enable_peer_bar) return error.Unsupported;
        }
        return buf.va + 0x100_0000;
    }
    fn canAccessPeer(ctx: *anyopaque, _: u32, _: u32) bool {
        return selfOf(ctx).allow_p2p;
    }
    fn loadHsaco(_: *anyopaque, dev: u32, _: []const u8) hal.Error!hal.ModuleHandle {
        return .{ .dev_idx = dev, .idx = 1 };
    }
    fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
        return .{ .module_idx = 1, .symbol_ptr = 1, .kernarg_size = 80, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null };
    }
    fn createQueue(_: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
        return .{ .dev_idx = dev, .idx = 1 };
    }
    fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
    fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
    fn submitKernelEx(ctx: *anyopaque, _: hal.QueueHandle, k: hal.KernelDesc, grid: [3]u32, block: [3]u32, _: u32, ka: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
        const self = selfOf(ctx);
        self.kernel_submits += 1;
        self.last_kernel_sym = k.symbol_ptr;
        self.last_grid_x = grid[0];
        self.last_block_x = block[0];
        if (ka.len == @sizeOf(abi.Hix2PpHandoffArgs)) {
            const args = std.mem.bytesToValue(abi.Hix2PpHandoffArgs, ka[0..@sizeOf(abi.Hix2PpHandoffArgs)]);
            self.last_flags = args.flags;
            self.last_dst_stage_va = args.dst_stage_va;
        }
    }
    fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
    fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
    fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
        return true;
    }
    fn submitCopyAsync(ctx: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {
        selfOf(ctx).copy_submits += 1;
    }
    fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
    fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
    fn copyD2H(ctx: *anyopaque, dst: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {
        selfOf(ctx).d2h_copies += 1;
        @memset(dst, 0x5A);
    }
    fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
        return .{ .handle_va = 1, .host_ptr = null };
    }
    fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
    fn simdCount(_: *anyopaque, _: u32) u32 {
        return 144;
    }
    fn gfxTarget(_: *anyopaque, _: u32) u32 {
        return 100300;
    }
    fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
    fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
    fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}
};

test "StageChannel uses P2P BAR when available and auto-falls back to host-pinned/SDMA" {
    const t = std.testing;
    const ks = PpHandoffKernels{
        .push_act = .{ .module_idx = 0, .symbol_ptr = 11, .kernarg_size = 80, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null },
        .wait_recv = .{ .module_idx = 0, .symbol_ptr = 22, .kernarg_size = 80, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null },
        .token_writeback = .{ .module_idx = 0, .symbol_ptr = 33, .kernarg_size = 80, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null },
    };
    const q = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };
    const opts = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };

    // 1. P2P BAR fast path.
    {
        var mock = MockPpHalCtx{ .allow_p2p = true };
        var ch = try StageChannel.init(mock.asHal(), 0, 1, 0, 1, 65536, .device_uncached, ks, false);
        try t.expectEqual(TransportKind.p2p_bar, ch.transport);
        try t.expectEqual(ch.stage_buf.va + 0x100_0000, ch.dst_stage_va);
        try ch.submitPushAct(q, 1, 0x2000_0000, 16384, opts);
        try t.expectEqual(@as(u64, 11), mock.last_kernel_sym);
        try t.expect((mock.last_flags & abi.HIX2_PP_FLAG_STREAM_NT) != 0);
        try t.expect((mock.last_flags & abi.HIX2_PP_FLAG_HOST_FALLBACK) == 0);
        try ch.submitWaitRecv(q, 1, 0x3000_0000, 16384, opts);
        try t.expectEqual(@as(u64, 22), mock.last_kernel_sym);
        try t.expectError(error.InvalidArgs, ch.submitPushAct(q, 1, 0x2000_0000, 18, opts));
        try t.expectError(error.InvalidArgs, ch.submitPushAct(q, 1, 0x2000_0002, 16, opts));
        try t.expectError(error.InvalidArgs, ch.submitWaitRecv(q, 1, 0x3000_0000, 18, opts));
        try t.expectError(error.InvalidArgs, ch.submitWaitRecv(q, 1, 0x3000_0002, 16, opts));
        try ch.submitWaitRecv(q, 1, 0, 0, opts);
        try ch.submitTokenWriteback(q, 1, 0x4000_0000, 8, opts);
        try t.expectEqual(@as(u64, 33), mock.last_kernel_sym);
        try t.expectEqual(@as(u32, 32), mock.last_block_x);
        try t.expect((mock.last_flags & abi.HIX2_PP_FLAG_TOKEN_RETURN) != 0);
        ch.deinit();
        try t.expectEqual(mock.alloc_count, mock.free_count);
    }

    // 2. Host-pinned peer-mapped fallback when canAccessPeer() == false:
    //    producer writes to peer-mapped host VA (never raw foreign dst VA).
    {
        var mock = MockPpHalCtx{ .allow_p2p = false };
        var ch = try StageChannel.init(mock.asHal(), 0, 1, 0, 1, 65536, .device_uncached, ks, false);
        try t.expectEqual(TransportKind.host_pinned, ch.transport);
        try t.expect(ch.peer_mapped);
        try t.expectEqual(hal.MemKind.host_pinned, ch.stage_buf.kind);
        try t.expectEqual(ch.stage_buf.va + 0x100_0000, ch.dst_stage_va);
        try ch.submitPushAct(q, 2, 0x2000_0000, 8192, opts);
        try t.expect((mock.last_flags & abi.HIX2_PP_FLAG_HOST_FALLBACK) != 0);
        try t.expectEqual(ch.stageSlotVaRemote(2), mock.last_dst_stage_va);
        try t.expect(mock.last_dst_stage_va != ch.stageSlotVaLocal(2));
        try ch.submitSdmaFallbackCopy(q, 2, 0x2000_0000, 8192, null);
        try t.expectEqual(@as(usize, 1), mock.copy_submits);
        ch.deinit();
        try t.expectEqual(mock.alloc_count, mock.free_count);
    }

    // 3. Host-pinned peer-mapped fallback when BAR enablePeerAccess() fails dynamically.
    {
        var mock = MockPpHalCtx{ .allow_p2p = true, .fail_enable_peer_bar = true };
        var ch = try StageChannel.init(mock.asHal(), 0, 1, 0, 1, 65536, .device_uncached, ks, false);
        try t.expectEqual(TransportKind.host_pinned, ch.transport);
        try t.expect(ch.peer_mapped);
        try t.expectEqual(ch.stage_buf.va + 0x100_0000, ch.dst_stage_va);
        ch.deinit();
        try t.expectEqual(mock.alloc_count, mock.free_count);
    }

    // 4. Isolated address space (both BAR and host-pinned peer mapping fail):
    //    never exposes a foreign dst VA to the producer GPU; must bounce through host RAM.
    {
        var mock = MockPpHalCtx{ .allow_p2p = false, .fail_enable_peer_bar = true, .fail_enable_peer_host = true };
        var ch = try StageChannel.init(mock.asHal(), 0, 1, 0, 1, 65536, .device_uncached, ks, false);
        try t.expectEqual(TransportKind.host_pinned, ch.transport);
        try t.expect(!ch.peer_mapped);
        try t.expectEqual(@as(u64, 0), ch.dst_stage_va);
        try t.expectEqual(@as(u64, 0), ch.dst_flag_va);
        try t.expectError(error.Unsupported, ch.submitPushAct(q, 3, 0x2000_0000, 8192, opts));
        try t.expectError(error.Unsupported, ch.submitTokenWriteback(q, 3, 0x4000_0000, 4, opts));
        try t.expectError(error.Unsupported, ch.submitSdmaFallbackCopy(q, 3, 0x2000_0000, 8192, null));
        const src_buf = hal.GpuBuf{ .va = 0x2000_0000, .size = 8192, .handle = 99, .host_ptr = null, .kind = .device_cached, .dev_idx = 0 };
        try ch.copyViaHostStaging(3, src_buf, 0, 128);
        try t.expectEqual(@as(usize, 1), mock.d2h_copies);
        try t.expectEqual(@as(u8, 0x5A), mock.host_stage_mem[ch.slotOffset(3)]);
        const fptr: *const u32 = @ptrCast(@alignCast(&mock.host_flag_mem[ch.flagOffset(3)]));
        try t.expectEqual(@as(u32, 3), fptr.*);
        // Clean wait_wake_buf reports no timeout; abort sentinel seq triggers error.Timeout.
        try ch.checkWaitTimeout(3);
        const abort_ptr: *u32 = @ptrCast(@alignCast(&mock.host_flag_mem[(32 + ch.slotIndex(3)) * @sizeOf(u32)]));
        abort_ptr.* = 3;
        try t.expectError(error.Timeout, ch.checkWaitTimeout(3));
        abort_ptr.* = 0;
        ch.deinit();
        try t.expectEqual(mock.alloc_count, mock.free_count);
    }
}
